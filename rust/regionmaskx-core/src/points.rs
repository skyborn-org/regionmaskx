//! High-speed station, trajectory, and swath point-in-region tagging with exact spherical
//! great-circle (and projected planar) coastal nearest-region boundary snapping.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::f64::consts::PI;

use rayon::prelude::*;
use rstar::{ParentNode, RTreeNode};

use crate::scanline::{compute_region_ranks, point_in_part};
use crate::spatial::{Edge2D, IndexedPart, PreparedPart, RegionSpatialIndex, SphericalEdgeArc};
use crate::{BBox, CoreError, MaskOptions, PoleMode, PreparedRegions};

/// Mean spherical Earth radius in kilometers (IUGG / WGS84 volumetric mean radius).
pub const EARTH_RADIUS_KM: f64 = 6_371.008_8;

const DEG2RAD: f64 = PI / 180.0;
const POINT_CHUNK: usize = 256;
const PAR_POINT_THRESHOLD: usize = 2_048;

#[inline]
fn to_unit_vec(lon_deg: f64, lat_deg: f64) -> [f64; 3] {
    let phi = lat_deg.clamp(-90.0, 90.0) * DEG2RAD;
    let lam = lon_deg * DEG2RAD;
    let cphi = phi.cos();
    [cphi * lam.cos(), cphi * lam.sin(), phi.sin()]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn chord_dist2(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn chord_angle_rad(a: [f64; 3], b: [f64; 3]) -> f64 {
    let chord_half = 0.5 * chord_dist2(a, b).sqrt();
    2.0 * chord_half.clamp(0.0, 1.0).asin()
}

#[inline]
fn spherical_point_to_arc_km(p: [f64; 3], arc: &SphericalEdgeArc) -> f64 {
    if arc.degenerate {
        return chord_angle_rad(p, arc.a) * EARTH_RADIUS_KM;
    }
    let s1 = dot3(arc.w_a, p);
    let s2 = dot3(arc.w_b, p);
    if s1 >= 0.0 && s2 >= 0.0 {
        dot3(p, arc.n_hat).abs().clamp(0.0, 1.0).asin() * EARTH_RADIUS_KM
    } else {
        let min_d2 = chord_dist2(p, arc.a).min(chord_dist2(p, arc.b));
        let chord_half = 0.5 * min_d2.sqrt();
        2.0 * chord_half.clamp(0.0, 1.0).asin() * EARTH_RADIUS_KM
    }
}

/// Exact spherical great-circle distance in kilometers from `(lon, lat)` to minor great-circle arc `(x0, y0) -> (x1, y1)`.
#[inline]
pub fn spherical_point_to_segment_km(
    lon: f64,
    lat: f64,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
) -> f64 {
    let p = to_unit_vec(lon, lat);
    let a = to_unit_vec(x0, y0);
    let b = to_unit_vec(x1, y1);
    let n = cross3(a, b);
    let n_norm2 = dot3(n, n);
    if n_norm2 < 1e-24 {
        return chord_angle_rad(p, a) * EARTH_RADIUS_KM;
    }
    let inv_n = 1.0 / n_norm2.sqrt();
    let n_hat = [n[0] * inv_n, n[1] * inv_n, n[2] * inv_n];
    // Minor great-circle arc test: P lies inside wedge between normals to A and B along N.
    let s1 = dot3(cross3(n_hat, a), p);
    let s2 = dot3(cross3(b, n_hat), p);
    if s1 >= 0.0 && s2 >= 0.0 {
        dot3(p, n_hat).abs().clamp(0.0, 1.0).asin() * EARTH_RADIUS_KM
    } else {
        chord_angle_rad(p, a).min(chord_angle_rad(p, b)) * EARTH_RADIUS_KM
    }
}

/// Exact Euclidean distance from `(px, py)` to planar line segment `(x0, y0) -> (x1, y1)`.
#[inline]
pub fn planar_point_to_segment_dist(px: f64, py: f64, x0: f64, y0: f64, x1: f64, y1: f64) -> f64 {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len2 = dx * dx + dy * dy;
    let t = if len2 > 0.0 {
        (((px - x0) * dx + (py - y0) * dy) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let proj_x = x0 + t * dx;
    let proj_y = y0 + t * dy;
    (px - proj_x).hypot(py - proj_y)
}

#[inline]
fn wrap_abs_dlon_180(a: f64, b: f64) -> f64 {
    let d = (a - b).abs();
    if d <= 180.0 {
        d
    } else if d <= 360.0 {
        360.0 - d
    } else {
        ((a - b + 180.0).rem_euclid(360.0) - 180.0).abs()
    }
}

#[inline]
fn bbox_lower_bound_spherical_km_with_clat(
    lon: f64,
    lat: f64,
    c_lat: f64,
    bbox: BBox,
    wrap_lon: bool,
) -> f64 {
    let min_dlat = if lat < bbox.min_lat {
        bbox.min_lat - lat
    } else if lat > bbox.max_lat {
        lat - bbox.max_lat
    } else {
        0.0
    };

    let span_lon = bbox.max_lon - bbox.min_lon;
    let min_dlon = if wrap_lon {
        if span_lon >= 360.0 {
            0.0
        } else {
            let center = 0.5 * (bbox.min_lon + bbox.max_lon);
            let half = 0.5 * span_lon;
            let d = wrap_abs_dlon_180(lon, center);
            (d - half).clamp(0.0, 180.0)
        }
    } else if lon < bbox.min_lon {
        (bbox.min_lon - lon).min(180.0)
    } else if lon > bbox.max_lon {
        (lon - bbox.max_lon).min(180.0)
    } else {
        0.0
    };

    if min_dlat == 0.0 && min_dlon == 0.0 {
        return 0.0;
    }

    let sin_half_dlat = (0.5 * min_dlat * DEG2RAD).sin();
    let sin_half_dlon = (0.5 * min_dlon * DEG2RAD).sin();
    let c_box = (bbox.min_lat * DEG2RAD)
        .cos()
        .min((bbox.max_lat * DEG2RAD).cos())
        .max(0.0);
    let hav = sin_half_dlat * sin_half_dlat + c_lat * c_box * sin_half_dlon * sin_half_dlon;
    2.0 * hav.clamp(0.0, 1.0).sqrt().asin() * EARTH_RADIUS_KM
}

#[inline]
fn bbox_lower_bound_planar(px: f64, py: f64, bbox: BBox) -> f64 {
    let dx = if px < bbox.min_lon {
        bbox.min_lon - px
    } else if px > bbox.max_lon {
        px - bbox.max_lon
    } else {
        0.0
    };
    let dy = if py < bbox.min_lat {
        bbox.min_lat - py
    } else if py > bbox.max_lat {
        py - bbox.max_lat
    } else {
        0.0
    };
    dx.hypot(dy)
}

#[inline]
fn eval_part_containment(
    spatial: &RegionSpatialIndex,
    ranks: &[u32],
    px: f64,
    py: f64,
    opts: MaskOptions,
    candidates: &mut Vec<u32>,
    ranked: &mut Vec<(u32, u32)>,
) -> Option<u32> {
    spatial.query_candidates_into(px, py, px, py, opts.wrap_lon, candidates);
    if candidates.is_empty() {
        return None;
    }
    let parts = spatial.parts();
    ranked.clear();
    ranked.reserve(candidates.len());
    for &p_idx in candidates.iter() {
        let r_idx = parts[p_idx as usize].region_idx as usize;
        ranked.push((ranks[r_idx], p_idx));
    }
    ranked.sort_unstable();

    for &(_, p_idx) in ranked.iter() {
        let part = &parts[p_idx as usize];
        if point_in_part(spatial, part, px, py, opts) {
            return Some(part.region_idx);
        }
    }
    None
}

#[inline]
fn lat_band_lower_bound_spherical_km(lat: f64, min_lat: f64, max_lat: f64) -> f64 {
    let min_dlat = if lat < min_lat {
        min_lat - lat
    } else if lat > max_lat {
        lat - max_lat
    } else {
        0.0
    };
    min_dlat * (DEG2RAD * EARTH_RADIUS_KM)
}

#[inline]
fn edge_bbox_can_prune_planar(px: f64, py: f64, e: &Edge2D, thresh: f64) -> bool {
    if !thresh.is_finite() {
        return false;
    }
    let dx = if px < e.x_min {
        e.x_min - px
    } else if px > e.x_max {
        px - e.x_max
    } else {
        0.0
    };
    if dx > thresh {
        return true;
    }
    let dy = if py < e.y_min {
        e.y_min - py
    } else if py > e.y_max {
        py - e.y_max
    } else {
        0.0
    };
    if dy > thresh {
        return true;
    }
    dx * dx + dy * dy > thresh * thresh
}

#[inline]
fn edge_bbox_can_prune_spherical(
    px: f64,
    py: f64,
    e: &Edge2D,
    wrap_lon: bool,
    c_lat_c_part: f64,
    thresh_km: f64,
    hav_thresh: f64,
) -> bool {
    if !thresh_km.is_finite() {
        return false;
    }
    let min_dlat = if py < e.y_min {
        e.y_min - py
    } else if py > e.y_max {
        py - e.y_max
    } else {
        0.0
    };
    if min_dlat * (DEG2RAD * EARTH_RADIUS_KM) > thresh_km {
        return true;
    }
    let min_dlon = if wrap_lon {
        let span = e.x_max - e.x_min;
        if span >= 360.0 {
            0.0
        } else {
            let center = 0.5 * (e.x_min + e.x_max);
            let half = 0.5 * span;
            let d = wrap_abs_dlon_180(px, center);
            (d - half).clamp(0.0, 180.0)
        }
    } else if px < e.x_min {
        (e.x_min - px).min(180.0)
    } else if px > e.x_max {
        (px - e.x_max).min(180.0)
    } else {
        0.0
    };
    if min_dlat == 0.0 && min_dlon == 0.0 {
        return false;
    }
    // Zero-trig strict lower bound: on [0, pi/2], 0 <= u - u^3/6 <= sin(u), and asin(x) >= x.
    let v = 0.5 * min_dlat * DEG2RAD;
    let u = 0.5 * min_dlon * DEG2RAD;
    let sv = v - v * v * v * (1.0 / 6.0);
    let su = u - u * u * u * (1.0 / 6.0);
    let hav_lb = sv * sv + c_lat_c_part * su * su;
    hav_lb > hav_thresh
}

#[inline]
fn update_best(d: f64, reg_idx: i32, best_dist: &mut f64, best_region: &mut i32) -> bool {
    if d < *best_dist - 1e-12 {
        *best_dist = d;
        *best_region = reg_idx;
        true
    } else if (d - *best_dist).abs() <= 1e-12 {
        let improved_dist = d < *best_dist;
        if improved_dist {
            *best_dist = d;
        }
        if *best_region < 0 || reg_idx < *best_region {
            *best_region = reg_idx;
            true
        } else {
            improved_dist
        }
    } else {
        false
    }
}

#[inline]
fn prune_limit_for(best_dist: f64, max_distance: Option<f64>) -> f64 {
    match max_distance {
        Some(lim) => best_dist.min(lim),
        None => best_dist,
    }
}

#[inline]
fn hav_thresh_for_km(thresh_km: f64) -> f64 {
    if !thresh_km.is_finite() {
        return f64::INFINITY;
    }
    let ratio = thresh_km / (2.0 * EARTH_RADIUS_KM);
    ratio * ratio
}

struct PlanarPartQuery {
    px: f64,
    py: f64,
    max_distance: Option<f64>,
}

fn eval_part_planar(
    spatial: &RegionSpatialIndex,
    part: &PreparedPart,
    q: &PlanarPartQuery,
    best_dist: &mut f64,
    best_region: &mut i32,
) {
    let px = q.px;
    let py = q.py;
    let max_distance = q.max_distance;
    let reg_idx = part.region_idx as i32;
    let all_edges = spatial.all_edges();
    let mut thresh = prune_limit_for(*best_dist, max_distance) + 1e-9;

    let test_edge = |e: &Edge2D, best_dist: &mut f64, best_region: &mut i32, thresh: &mut f64| {
        if edge_bbox_can_prune_planar(px, py, e, *thresh) {
            return;
        }
        let d = planar_point_to_segment_dist(px, py, e.x0, e.y0, e.x1, e.y1);
        if update_best(d, reg_idx, best_dist, best_region) {
            *thresh = prune_limit_for(*best_dist, max_distance) + 1e-9;
        }
    };

    if part.slab_count == 0 {
        for e in spatial.part_edges(part) {
            test_edge(e, best_dist, best_region, &mut thresh);
        }
        return;
    }

    let slab_count = part.slab_count as usize;
    let slab_h = 1.0 / part.slab_inv_height;
    let s0 = (((py - part.slab_lat_min) * part.slab_inv_height).floor() as isize)
        .clamp(0, (slab_count - 1) as isize) as usize;

    for &e_idx in spatial.slab_edge_ids(part, s0) {
        test_edge(
            &all_edges[e_idx as usize],
            best_dist,
            best_region,
            &mut thresh,
        );
    }

    let mut down_active = s0 > 0;
    let mut up_active = s0 + 1 < slab_count;
    let mut offset = 1usize;

    while down_active || up_active {
        if down_active {
            let s_down = s0 - offset;
            let slab_y_max = part.slab_lat_min + ((s_down + 1) as f64) * slab_h;
            let dy = (py - slab_y_max).max(0.0);
            if dy > thresh {
                down_active = false;
            } else {
                for &e_idx in spatial.slab_edge_ids(part, s_down) {
                    test_edge(
                        &all_edges[e_idx as usize],
                        best_dist,
                        best_region,
                        &mut thresh,
                    );
                }
                if s_down == 0 {
                    down_active = false;
                }
            }
        }
        if up_active {
            let s_up = s0 + offset;
            let slab_y_min = part.slab_lat_min + (s_up as f64) * slab_h;
            let dy = (slab_y_min - py).max(0.0);
            if dy > thresh {
                up_active = false;
            } else {
                for &e_idx in spatial.slab_edge_ids(part, s_up) {
                    test_edge(
                        &all_edges[e_idx as usize],
                        best_dist,
                        best_region,
                        &mut thresh,
                    );
                }
                if s_up + 1 >= slab_count {
                    up_active = false;
                }
            }
        }
        offset += 1;
    }
}

struct SphericalPartQuery<'a> {
    px: f64,
    py: f64,
    p_unit: [f64; 3],
    c_lat: f64,
    wrap_lon: bool,
    max_distance: Option<f64>,
    spherical_edges: &'a [SphericalEdgeArc],
}

fn eval_part_spherical(
    spatial: &RegionSpatialIndex,
    part: &PreparedPart,
    q: &SphericalPartQuery<'_>,
    best_dist: &mut f64,
    best_region: &mut i32,
) {
    let px = q.px;
    let py = q.py;
    let max_distance = q.max_distance;
    let reg_idx = part.region_idx as i32;
    let all_edges = spatial.all_edges();
    let edge_wrap = q.wrap_lon || part.pole_mode != PoleMode::None;
    let c_part = (part.bbox.min_lat * DEG2RAD)
        .cos()
        .min((part.bbox.max_lat * DEG2RAD).cos())
        .max(0.0);
    let c_lat_c_part = q.c_lat * c_part;
    let mut thresh = prune_limit_for(*best_dist, max_distance) + 1e-9;
    let mut hav_thresh = hav_thresh_for_km(thresh);

    let test_edge = |e_idx: usize,
                     best_dist: &mut f64,
                     best_region: &mut i32,
                     thresh: &mut f64,
                     hav_thresh: &mut f64| {
        let e = &all_edges[e_idx];
        if edge_bbox_can_prune_spherical(px, py, e, edge_wrap, c_lat_c_part, *thresh, *hav_thresh) {
            return;
        }
        let d = spherical_point_to_arc_km(q.p_unit, &q.spherical_edges[e_idx]);
        if update_best(d, reg_idx, best_dist, best_region) {
            *thresh = prune_limit_for(*best_dist, max_distance) + 1e-9;
            *hav_thresh = hav_thresh_for_km(*thresh);
        }
    };

    if part.slab_count == 0 {
        let start = part.edge_start as usize;
        let end = start + part.edge_len as usize;
        for e_idx in start..end {
            test_edge(e_idx, best_dist, best_region, &mut thresh, &mut hav_thresh);
        }
        return;
    }

    let slab_count = part.slab_count as usize;
    let slab_h = 1.0 / part.slab_inv_height;
    let s0 = (((py - part.slab_lat_min) * part.slab_inv_height).floor() as isize)
        .clamp(0, (slab_count - 1) as isize) as usize;

    for &e_idx in spatial.slab_edge_ids(part, s0) {
        test_edge(
            e_idx as usize,
            best_dist,
            best_region,
            &mut thresh,
            &mut hav_thresh,
        );
    }

    let mut down_active = s0 > 0;
    let mut up_active = s0 + 1 < slab_count;
    let mut offset = 1usize;

    while down_active || up_active {
        if down_active {
            let s_down = s0 - offset;
            let slab_y_max = part.slab_lat_min + ((s_down + 1) as f64) * slab_h;
            let dy_km = (py - slab_y_max).max(0.0) * (DEG2RAD * EARTH_RADIUS_KM);
            if dy_km > thresh {
                down_active = false;
            } else {
                for &e_idx in spatial.slab_edge_ids(part, s_down) {
                    test_edge(
                        e_idx as usize,
                        best_dist,
                        best_region,
                        &mut thresh,
                        &mut hav_thresh,
                    );
                }
                if s_down == 0 {
                    down_active = false;
                }
            }
        }
        if up_active {
            let s_up = s0 + offset;
            let slab_y_min = part.slab_lat_min + (s_up as f64) * slab_h;
            let dy_km = (slab_y_min - py).max(0.0) * (DEG2RAD * EARTH_RADIUS_KM);
            if dy_km > thresh {
                up_active = false;
            } else {
                for &e_idx in spatial.slab_edge_ids(part, s_up) {
                    test_edge(
                        e_idx as usize,
                        best_dist,
                        best_region,
                        &mut thresh,
                        &mut hav_thresh,
                    );
                }
                if s_up + 1 >= slab_count {
                    up_active = false;
                }
            }
        }
        offset += 1;
    }
}

enum BnbItem<'a> {
    Parent(&'a ParentNode<IndexedPart>),
    Part(u32),
}

struct BnbEntry<'a> {
    lower_bound: f64,
    item: BnbItem<'a>,
}

impl Eq for BnbEntry<'_> {}

impl PartialEq for BnbEntry<'_> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.lower_bound.total_cmp(&other.lower_bound) == Ordering::Equal
    }
}

impl Ord for BnbEntry<'_> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by lower_bound: smaller lower_bound pops first.
        other.lower_bound.total_cmp(&self.lower_bound)
    }
}

impl PartialOrd for BnbEntry<'_> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[allow(clippy::too_many_arguments)]
fn find_nearest_boundary<'a>(
    spatial: &'a RegionSpatialIndex,
    px: f64,
    py: f64,
    nearest: bool,
    max_distance: Option<f64>,
    planar_metric: bool,
    wrap_lon: bool,
    queue: &mut BinaryHeap<BnbEntry<'a>>,
) -> (i32, f64) {
    if let Some(limit) = max_distance {
        if limit == 0.0 {
            return (-1, f64::NAN);
        }
    }
    if !nearest && max_distance.is_none() {
        return (-1, f64::NAN);
    }

    let parts = spatial.parts();
    if parts.is_empty() {
        return (-1, f64::NAN);
    }

    queue.clear();

    let init_limit = max_distance.unwrap_or(f64::INFINITY);
    let c_lat = if planar_metric {
        0.0
    } else {
        (py.clamp(-90.0, 90.0) * DEG2RAD).cos().max(0.0)
    };
    let root = spatial.tree_root();
    if !root.children().is_empty() {
        let env = root.envelope();
        let lo = env.lower();
        let hi = env.upper();
        let root_bbox = BBox::new(lo[0], lo[1], hi[0], hi[1]);
        let root_lb = if planar_metric {
            bbox_lower_bound_planar(px, py, root_bbox)
        } else {
            bbox_lower_bound_spherical_km_with_clat(px, py, c_lat, root_bbox, wrap_lon)
        };
        if root_lb <= init_limit + 1e-9 {
            queue.push(BnbEntry {
                lower_bound: root_lb,
                item: BnbItem::Parent(root),
            });
        }
    }

    if !planar_metric {
        for &p_idx in spatial.polar_part_indices() {
            let part = &parts[p_idx as usize];
            let lb = lat_band_lower_bound_spherical_km(py, part.bbox.min_lat, part.bbox.max_lat);
            if lb <= init_limit + 1e-9 {
                queue.push(BnbEntry {
                    lower_bound: lb,
                    item: BnbItem::Part(p_idx),
                });
            }
        }
    }

    if queue.is_empty() {
        return (-1, f64::NAN);
    }

    let planar_query = PlanarPartQuery {
        px,
        py,
        max_distance,
    };
    let spherical_query = if planar_metric {
        None
    } else {
        Some(SphericalPartQuery {
            px,
            py,
            p_unit: to_unit_vec(px, py),
            c_lat,
            wrap_lon,
            max_distance,
            spherical_edges: spatial.spherical_edges(),
        })
    };

    let mut best_dist = f64::INFINITY;
    let mut best_region: i32 = -1;

    while let Some(entry) = queue.pop() {
        let prune_limit = prune_limit_for(best_dist, max_distance);
        if entry.lower_bound > prune_limit + 1e-9 {
            break;
        }
        match entry.item {
            BnbItem::Parent(parent) => {
                for child in parent.children() {
                    match child {
                        RTreeNode::Parent(child_parent) => {
                            let env = child_parent.envelope();
                            let lo = env.lower();
                            let hi = env.upper();
                            let bbox = BBox::new(lo[0], lo[1], hi[0], hi[1]);
                            let lb = if planar_metric {
                                bbox_lower_bound_planar(px, py, bbox)
                            } else {
                                bbox_lower_bound_spherical_km_with_clat(
                                    px, py, c_lat, bbox, wrap_lon,
                                )
                            };
                            if lb <= prune_limit + 1e-9 {
                                queue.push(BnbEntry {
                                    lower_bound: lb,
                                    item: BnbItem::Parent(child_parent),
                                });
                            }
                        }
                        RTreeNode::Leaf(item) => {
                            let part = &parts[item.part_idx as usize];
                            if !planar_metric && part.pole_mode != PoleMode::None {
                                continue;
                            }
                            let lb = if planar_metric {
                                bbox_lower_bound_planar(px, py, part.bbox)
                            } else {
                                bbox_lower_bound_spherical_km_with_clat(
                                    px, py, c_lat, part.bbox, wrap_lon,
                                )
                            };
                            if lb <= prune_limit + 1e-9 {
                                queue.push(BnbEntry {
                                    lower_bound: lb,
                                    item: BnbItem::Part(item.part_idx),
                                });
                            }
                        }
                    }
                }
            }
            BnbItem::Part(p_idx) => {
                let part = &parts[p_idx as usize];
                if planar_metric {
                    eval_part_planar(
                        spatial,
                        part,
                        &planar_query,
                        &mut best_dist,
                        &mut best_region,
                    );
                } else if let Some(ref sq) = spherical_query {
                    eval_part_spherical(spatial, part, sq, &mut best_dist, &mut best_region);
                }
            }
        }
    }

    if best_region < 0 {
        return (-1, f64::NAN);
    }
    if let Some(lim) = max_distance {
        if best_dist > lim {
            return (-1, f64::NAN);
        }
    }
    (best_region, best_dist)
}

#[derive(Default)]
struct PointNearestScratch<'a> {
    candidates: Vec<u32>,
    ranked: Vec<(u32, u32)>,
    queue: BinaryHeap<BnbEntry<'a>>,
}

/// Evaluates point-in-region containment and optional nearest-boundary snapping for `(lons, lats)`.
///
/// Returns `(region_indices, distances)`:
/// - Points inside a region receive `(region_idx, 0.0)`.
/// - Points outside with snapping enabled receive `(nearest_region_idx, dist)` (in kilometers for
///   geographic spherical distance, or coordinate units when `planar_metric == true`).
/// - Unmatched or non-finite points receive `(-1, f64::NAN)`.
#[allow(clippy::too_many_arguments)]
pub fn mask_points_i32_with_distance<'a>(
    prepared: &'a PreparedRegions,
    lons: &[f64],
    lats: &[f64],
    nearest: bool,
    max_distance: Option<f64>,
    planar_metric: bool,
    opts: MaskOptions,
) -> Result<(Vec<i32>, Vec<f64>), CoreError> {
    if lons.len() != lats.len() {
        return Err(CoreError::InvalidGrid(format!(
            "point lon ({}) and lat ({}) lengths differ",
            lons.len(),
            lats.len()
        )));
    }
    if let Some(lim) = max_distance {
        if !lim.is_finite() || lim < 0.0 {
            return Err(CoreError::InvalidGrid(format!(
                "max_distance ({lim}) must be finite and >= 0"
            )));
        }
    }
    let n = lons.len();
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut out_idx = vec![-1i32; n];
    let mut out_dist = vec![f64::NAN; n];
    if prepared.is_empty() {
        return Ok((out_idx, out_dist));
    }

    let spatial = prepared.spatial_index();
    let ranks = compute_region_ranks(prepared, opts);
    let snap = nearest || max_distance.is_some();
    let eff_wrap = opts.wrap_lon && !planar_metric;
    let eff_opts = MaskOptions {
        wrap_lon: eff_wrap,
        ..opts
    };

    let eval_chunk = |chunk_idx: usize,
                      idx_chunk: &mut [i32],
                      dist_chunk: &mut [f64],
                      scratch: &mut PointNearestScratch<'a>| {
        let base = chunk_idx * POINT_CHUNK;
        for k in 0..idx_chunk.len() {
            let px = lons[base + k];
            let py = lats[base + k];
            if !px.is_finite() || !py.is_finite() {
                continue;
            }
            if let Some(hit) = eval_part_containment(
                spatial,
                &ranks,
                px,
                py,
                eff_opts,
                &mut scratch.candidates,
                &mut scratch.ranked,
            ) {
                idx_chunk[k] = hit as i32;
                dist_chunk[k] = 0.0;
            } else if snap {
                let (reg_i, d) = find_nearest_boundary(
                    spatial,
                    px,
                    py,
                    nearest,
                    max_distance,
                    planar_metric,
                    eff_wrap,
                    &mut scratch.queue,
                );
                idx_chunk[k] = reg_i;
                dist_chunk[k] = d;
            }
        }
    };

    if opts.parallel && n >= PAR_POINT_THRESHOLD && rayon::current_num_threads() > 1 {
        out_idx
            .par_chunks_mut(POINT_CHUNK)
            .zip(out_dist.par_chunks_mut(POINT_CHUNK))
            .enumerate()
            .for_each_init(
                PointNearestScratch::default,
                |scratch, (chunk_idx, (i_c, d_c))| {
                    eval_chunk(chunk_idx, i_c, d_c, scratch);
                },
            );
    } else {
        let mut scratch = PointNearestScratch::default();
        for (chunk_idx, (i_c, d_c)) in out_idx
            .chunks_mut(POINT_CHUNK)
            .zip(out_dist.chunks_mut(POINT_CHUNK))
            .enumerate()
        {
            eval_chunk(chunk_idx, i_c, d_c, &mut scratch);
        }
    }

    Ok((out_idx, out_dist))
}
