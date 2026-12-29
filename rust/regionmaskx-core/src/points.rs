//! High-speed station, trajectory, and swath point-in-region tagging with exact spherical
//! great-circle (and projected planar) coastal nearest-region boundary snapping.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::f64::consts::PI;

use rayon::prelude::*;
use rstar::{ParentNode, RTreeNode};

use crate::geometry::{
    chord_angle_rad, chord_dist2, chord_dist2_to_angle_rad, cross3, dot3, lon_lat_to_unit,
    unit_arc_cross, DEGENERATE_CROSS_NORM2_EPS,
};
use crate::scanline::{compute_region_ranks, point_in_part};
use crate::spatial::{
    Edge2D, IndexedPart, PreparedPart, RegionSpatialIndex, SphericalBvhNode, SphericalEdgeArc,
    SphericalIndex, SPHERICAL_EDGE_BLOCK_SIZE,
};
use crate::{BBox, CoreError, MaskOptions, PreparedRegions};

/// Mean spherical Earth radius in kilometers (IUGG / WGS84 volumetric mean radius).
pub const EARTH_RADIUS_KM: f64 = 6_371.008_8;

const POINT_CHUNK: usize = 256;
const PAR_POINT_THRESHOLD: usize = 2_048;
/// Tie-breaking tolerance for comparing candidate boundary distances.
const DIST_TIE_EPS: f64 = 1e-12;
/// Additive pruning slack (coordinate units for planar, km for spherical),
/// kept strictly above `DIST_TIE_EPS` so tied regions are never pruned prematurely.
const PRUNE_DIST_EPS: f64 = 1e-9;
/// Relative safety margin applied to distance and squared-chord pruning thresholds
/// so large-magnitude coordinates (e.g. Web Mercator meters) preserve ULP slack.
const PRUNE_REL_EPS: f64 = 1e-12;
/// Absolute safety margin applied to squared chord-distance pruning thresholds
/// to absorb unit-sphere floating-point rounding near zero distance.
const PRUNE_CHORD2_ABS_EPS: f64 = 1e-26;

#[inline]
fn spherical_point_to_arc_km(p: [f64; 3], arc: &SphericalEdgeArc) -> f64 {
    if arc.degenerate {
        return chord_angle_rad(p, arc.a).min(chord_angle_rad(p, arc.b)) * EARTH_RADIUS_KM;
    }
    let s1 = dot3(arc.w_a, p);
    let s2 = dot3(arc.w_b, p);
    if s1 >= 0.0 && s2 >= 0.0 {
        dot3(p, arc.n_hat).abs().clamp(0.0, 1.0).asin() * EARTH_RADIUS_KM
    } else {
        let min_d2 = chord_dist2(p, arc.a).min(chord_dist2(p, arc.b));
        chord_dist2_to_angle_rad(min_d2) * EARTH_RADIUS_KM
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
    let p = lon_lat_to_unit(lon, lat);
    let a = lon_lat_to_unit(x0, y0);
    let b = lon_lat_to_unit(x1, y1);
    let n = unit_arc_cross(a, b);
    let n_norm2 = dot3(n, n);
    if n_norm2 < DEGENERATE_CROSS_NORM2_EPS {
        return chord_angle_rad(p, a).min(chord_angle_rad(p, b)) * EARTH_RADIUS_KM;
    }
    let inv_n = 1.0 / n_norm2.sqrt();
    let n_hat = [n[0] * inv_n, n[1] * inv_n, n[2] * inv_n];
    // Minor great-circle arc test: P lies inside wedge between normals to A and B along N.
    let s1 = dot3(cross3(n_hat, a), p);
    let s2 = dot3(cross3(b, n_hat), p);
    if s1 >= 0.0 && s2 >= 0.0 {
        dot3(p, n_hat).abs().clamp(0.0, 1.0).asin() * EARTH_RADIUS_KM
    } else {
        let min_d2 = chord_dist2(p, a).min(chord_dist2(p, b));
        chord_dist2_to_angle_rad(min_d2) * EARTH_RADIUS_KM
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
fn update_best(d: f64, reg_idx: i32, best_dist: &mut f64, best_region: &mut i32) -> bool {
    if d < *best_dist - DIST_TIE_EPS {
        *best_dist = d;
        *best_region = reg_idx;
        true
    } else if (d - *best_dist).abs() <= DIST_TIE_EPS {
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
fn finalize_nearest_result(
    best_region: i32,
    best_dist: f64,
    max_distance: Option<f64>,
) -> (i32, f64) {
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

#[inline]
fn planar_prune_thresh(best_dist: f64, max_distance: Option<f64>) -> f64 {
    let limit = prune_limit_for(best_dist, max_distance);
    if !limit.is_finite() {
        return f64::INFINITY;
    }
    limit * (1.0 + PRUNE_REL_EPS) + PRUNE_DIST_EPS
}

#[inline]
fn chord_dist2_thresh_for_km(thresh_km: f64) -> f64 {
    if !thresh_km.is_finite() {
        return f64::INFINITY;
    }
    let angle = thresh_km / EARTH_RADIUS_KM;
    if angle >= PI {
        return f64::INFINITY;
    }
    let c = 2.0 * (0.5 * angle).sin();
    c * c * (1.0 + PRUNE_REL_EPS) + PRUNE_CHORD2_ABS_EPS
}

#[inline]
fn spherical_prune_chord2(best_dist: f64, max_distance: Option<f64>) -> f64 {
    let limit = prune_limit_for(best_dist, max_distance);
    if !limit.is_finite() {
        return f64::INFINITY;
    }
    chord_dist2_thresh_for_km(limit + PRUNE_DIST_EPS)
}

struct NearestQuery {
    px: f64,
    py: f64,
    nearest: bool,
    max_distance: Option<f64>,
}

struct PlanarSearchState {
    px: f64,
    py: f64,
    max_distance: Option<f64>,
    best_dist: f64,
    best_region: i32,
    thresh: f64,
}

impl PlanarSearchState {
    #[inline]
    fn new(px: f64, py: f64, max_distance: Option<f64>) -> Self {
        let thresh = planar_prune_thresh(f64::INFINITY, max_distance);
        Self {
            px,
            py,
            max_distance,
            best_dist: f64::INFINITY,
            best_region: -1,
            thresh,
        }
    }

    #[inline]
    fn test_edge(&mut self, e: &Edge2D, reg_idx: i32) {
        if edge_bbox_can_prune_planar(self.px, self.py, e, self.thresh) {
            return;
        }
        let d = planar_point_to_segment_dist(self.px, self.py, e.x0, e.y0, e.x1, e.y1);
        if update_best(d, reg_idx, &mut self.best_dist, &mut self.best_region) {
            self.thresh = planar_prune_thresh(self.best_dist, self.max_distance);
        }
    }

    fn eval_part(&mut self, spatial: &RegionSpatialIndex, part: &PreparedPart) {
        let reg_idx = part.region_idx as i32;
        if part.slab_count == 0 {
            for e in spatial.part_edges(part) {
                self.test_edge(e, reg_idx);
            }
            return;
        }

        let all_edges = spatial.all_edges();
        let slab_count = part.slab_count as usize;
        let slab_h = 1.0 / part.slab_inv_height;
        let s0 = (((self.py - part.slab_lat_min) * part.slab_inv_height).floor() as isize)
            .clamp(0, (slab_count - 1) as isize) as usize;

        for &e_idx in spatial.slab_edge_ids(part, s0) {
            self.test_edge(&all_edges[e_idx as usize], reg_idx);
        }

        let mut down_active = s0 > 0;
        let mut up_active = s0 + 1 < slab_count;
        let mut offset = 1usize;

        while down_active || up_active {
            if down_active {
                let s_down = s0 - offset;
                let slab_y_max = part.slab_lat_min + ((s_down + 1) as f64) * slab_h;
                let dy = (self.py - slab_y_max).max(0.0);
                if dy > self.thresh {
                    down_active = false;
                } else {
                    for &e_idx in spatial.slab_edge_ids(part, s_down) {
                        self.test_edge(&all_edges[e_idx as usize], reg_idx);
                    }
                    if s_down == 0 {
                        down_active = false;
                    }
                }
            }
            if up_active {
                let s_up = s0 + offset;
                let slab_y_min = part.slab_lat_min + (s_up as f64) * slab_h;
                let dy = (slab_y_min - self.py).max(0.0);
                if dy > self.thresh {
                    up_active = false;
                } else {
                    for &e_idx in spatial.slab_edge_ids(part, s_up) {
                        self.test_edge(&all_edges[e_idx as usize], reg_idx);
                    }
                    if s_up + 1 >= slab_count {
                        up_active = false;
                    }
                }
            }
            offset += 1;
        }
    }
}

struct SphericalSearchState {
    p_unit: [f64; 3],
    max_distance: Option<f64>,
    best_dist: f64,
    best_region: i32,
    thresh_chord2: f64,
}

impl SphericalSearchState {
    #[inline]
    fn new(px: f64, py: f64, max_distance: Option<f64>) -> Self {
        let thresh_chord2 = spherical_prune_chord2(f64::INFINITY, max_distance);
        Self {
            p_unit: lon_lat_to_unit(px, py),
            max_distance,
            best_dist: f64::INFINITY,
            best_region: -1,
            thresh_chord2,
        }
    }

    #[inline]
    fn test_edge(&mut self, arc: &SphericalEdgeArc, reg_idx: i32) {
        if arc.aabb.min_chord_dist2(self.p_unit) > self.thresh_chord2 {
            return;
        }
        let d = spherical_point_to_arc_km(self.p_unit, arc);
        if update_best(d, reg_idx, &mut self.best_dist, &mut self.best_region) {
            self.thresh_chord2 = spherical_prune_chord2(self.best_dist, self.max_distance);
        }
    }

    #[inline]
    fn eval_block(&mut self, edges: &[SphericalEdgeArc], reg_idx: i32) {
        for arc in edges {
            self.test_edge(arc, reg_idx);
        }
    }

    fn eval_part(&mut self, part_idx: usize, part: &PreparedPart, sph_index: &SphericalIndex) {
        let reg_idx = part.region_idx as i32;
        let edge_start = part.edge_start as usize;
        let edge_end = edge_start + (part.edge_len as usize);
        let blocks = sph_index.part_block_aabbs(part_idx);

        if blocks.is_empty() {
            self.eval_block(&sph_index.edges[edge_start..edge_end], reg_idx);
            return;
        }

        // Seed with the block having the smallest 3D chord lower bound first so `thresh_chord2`
        // tightens immediately before scanning remaining blocks (zero heap allocation).
        let mut best_block = 0usize;
        let mut best_block_d2 = f64::INFINITY;
        for (b_idx, b_aabb) in blocks.iter().enumerate() {
            let d2 = b_aabb.min_chord_dist2(self.p_unit);
            if d2 < best_block_d2 {
                best_block_d2 = d2;
                best_block = b_idx;
            }
        }
        if best_block_d2 > self.thresh_chord2 {
            return;
        }

        let b0_start = edge_start + best_block * SPHERICAL_EDGE_BLOCK_SIZE;
        let b0_end = (b0_start + SPHERICAL_EDGE_BLOCK_SIZE).min(edge_end);
        self.eval_block(&sph_index.edges[b0_start..b0_end], reg_idx);

        for (b_idx, b_aabb) in blocks.iter().enumerate() {
            if b_idx == best_block {
                continue;
            }
            if b_aabb.min_chord_dist2(self.p_unit) <= self.thresh_chord2 {
                let b_start = edge_start + b_idx * SPHERICAL_EDGE_BLOCK_SIZE;
                let b_end = (b_start + SPHERICAL_EDGE_BLOCK_SIZE).min(edge_end);
                self.eval_block(&sph_index.edges[b_start..b_end], reg_idx);
            }
        }
    }
}

enum PlanarBnbItem<'a> {
    Parent(&'a ParentNode<IndexedPart>),
    Part(u32),
}

struct BnbEntry<T> {
    lower_bound: f64,
    item: T,
}

impl<T> Eq for BnbEntry<T> {}

impl<T> PartialEq for BnbEntry<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.lower_bound.total_cmp(&other.lower_bound) == Ordering::Equal
    }
}

impl<T> Ord for BnbEntry<T> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by lower_bound: smaller lower_bound pops first.
        other.lower_bound.total_cmp(&self.lower_bound)
    }
}

impl<T> PartialOrd for BnbEntry<T> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn find_nearest_boundary_planar<'a>(
    spatial: &'a RegionSpatialIndex,
    q: &NearestQuery,
    queue: &mut BinaryHeap<BnbEntry<PlanarBnbItem<'a>>>,
) -> (i32, f64) {
    let root = spatial.tree_root();
    if root.children().is_empty() {
        return (-1, f64::NAN);
    }

    queue.clear();
    let mut state = PlanarSearchState::new(q.px, q.py, q.max_distance);
    let env = root.envelope();
    let lo = env.lower();
    let hi = env.upper();
    let root_lb = bbox_lower_bound_planar(q.px, q.py, BBox::new(lo[0], lo[1], hi[0], hi[1]));
    if root_lb <= state.thresh {
        queue.push(BnbEntry {
            lower_bound: root_lb,
            item: PlanarBnbItem::Parent(root),
        });
    }

    let parts = spatial.parts();
    while let Some(entry) = queue.pop() {
        if entry.lower_bound > state.thresh {
            break;
        }
        match entry.item {
            PlanarBnbItem::Parent(parent) => {
                for child in parent.children() {
                    match child {
                        RTreeNode::Parent(child_parent) => {
                            let c_env = child_parent.envelope();
                            let c_lo = c_env.lower();
                            let c_hi = c_env.upper();
                            let lb = bbox_lower_bound_planar(
                                q.px,
                                q.py,
                                BBox::new(c_lo[0], c_lo[1], c_hi[0], c_hi[1]),
                            );
                            if lb <= state.thresh {
                                queue.push(BnbEntry {
                                    lower_bound: lb,
                                    item: PlanarBnbItem::Parent(child_parent),
                                });
                            }
                        }
                        RTreeNode::Leaf(item) => {
                            let part = &parts[item.part_idx as usize];
                            let lb = bbox_lower_bound_planar(q.px, q.py, part.bbox);
                            if lb <= state.thresh {
                                queue.push(BnbEntry {
                                    lower_bound: lb,
                                    item: PlanarBnbItem::Part(item.part_idx),
                                });
                            }
                        }
                    }
                }
            }
            PlanarBnbItem::Part(p_idx) => {
                state.eval_part(spatial, &parts[p_idx as usize]);
            }
        }
    }

    finalize_nearest_result(state.best_region, state.best_dist, q.max_distance)
}

fn find_nearest_boundary_spherical(
    spatial: &RegionSpatialIndex,
    q: &NearestQuery,
    queue: &mut BinaryHeap<BnbEntry<u32>>,
) -> (i32, f64) {
    let sph_index = spatial.spherical_index();
    if sph_index.bvh_nodes.is_empty() {
        return (-1, f64::NAN);
    }

    queue.clear();
    let mut state = SphericalSearchState::new(q.px, q.py, q.max_distance);
    let root_d2 = sph_index.bvh_nodes[0].aabb().min_chord_dist2(state.p_unit);
    if root_d2 <= state.thresh_chord2 {
        queue.push(BnbEntry {
            lower_bound: root_d2,
            item: 0,
        });
    }

    let parts = spatial.parts();
    while let Some(entry) = queue.pop() {
        if entry.lower_bound > state.thresh_chord2 {
            break;
        }
        match sph_index.bvh_nodes[entry.item as usize] {
            SphericalBvhNode::Internal {
                child_start,
                child_len,
                ..
            } => {
                let start = child_start as usize;
                let end = start + (child_len as usize);
                for (offset, child) in sph_index.bvh_nodes[start..end].iter().enumerate() {
                    let child_d2 = child.aabb().min_chord_dist2(state.p_unit);
                    if child_d2 <= state.thresh_chord2 {
                        queue.push(BnbEntry {
                            lower_bound: child_d2,
                            item: child_start + (offset as u32),
                        });
                    }
                }
            }
            SphericalBvhNode::Leaf { part_idx, .. } => {
                let part = &parts[part_idx as usize];
                state.eval_part(part_idx as usize, part, sph_index);
            }
        }
    }

    finalize_nearest_result(state.best_region, state.best_dist, q.max_distance)
}

fn find_nearest_boundary<'a>(
    spatial: &'a RegionSpatialIndex,
    q: &NearestQuery,
    planar_metric: bool,
    scratch: &mut PointNearestScratch<'a>,
) -> (i32, f64) {
    if let Some(limit) = q.max_distance {
        if limit == 0.0 {
            return (-1, f64::NAN);
        }
    }
    if !q.nearest && q.max_distance.is_none() {
        return (-1, f64::NAN);
    }
    if spatial.parts().is_empty() {
        return (-1, f64::NAN);
    }

    if planar_metric {
        find_nearest_boundary_planar(spatial, q, &mut scratch.planar_queue)
    } else {
        find_nearest_boundary_spherical(spatial, q, &mut scratch.spherical_queue)
    }
}

#[derive(Default)]
struct PointNearestScratch<'a> {
    candidates: Vec<u32>,
    ranked: Vec<(u32, u32)>,
    planar_queue: BinaryHeap<BnbEntry<PlanarBnbItem<'a>>>,
    spherical_queue: BinaryHeap<BnbEntry<u32>>,
}

/// Evaluates point-in-region containment and optional nearest-boundary snapping for `(lons, lats)`.
///
/// Returns `(region_indices, distances)`:
/// - Points inside a region receive `(region_idx, 0.0)`.
/// - Points outside with snapping enabled receive `(nearest_region_idx, dist)` (in kilometers for
///   geographic spherical distance, or coordinate units when `planar_metric == true`).
/// - Unmatched or non-finite points receive `(-1, f64::NAN)`.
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
                let query = NearestQuery {
                    px,
                    py,
                    nearest,
                    max_distance,
                };
                let (reg_i, d) = find_nearest_boundary(spatial, &query, planar_metric, scratch);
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
