//! Exact 2D polygon-interior overlap detection over [`RegionSpatialIndex`].
//!
//! Uses the R-tree spatial index and per-part Y-slabs to prune candidate part pairs,
//! exiting early on the first confirmed positive-area overlap between distinct regions.
//! Handles interior holes, `360°` geographic longitude wrapping, and polar-cap topology.

use crate::geometry::lon_wrap_shift_range;
use crate::scanline::{edge_x_at_y, point_in_part};
use crate::spatial::{Edge2D, PreparedPart, PreparedRing, RegionSpatialIndex};
use crate::{BBox, EdgeRule, MaskOptions, PoleMode};

/// Threshold longitude span above which a polar edge is treated as a full-circle seam jump.
pub(crate) const FULL_CIRCLE_SEAM_DEG: f64 = 359.999;
/// Latitude threshold identifying exact `±90°` polar-cap closure edges.
const POLE_CLOSURE_LAT_DEG: f64 = 89.999;
/// Longitude tolerance (degrees) for matching paired vertical polar cut-seam edges.
const SEAM_MERIDIAN_EPS_DEG: f64 = 1e-6;
/// Parametric margin along an edge `[0, 1]` for isolating interior split vertices.
const SPLIT_PARAM_EPS: f64 = 1e-9;
/// Relative coordinate tolerance for point-on-segment and proper-crossing predicates.
const COORD_REL_EPS: f64 = 1e-12;
/// Latitude margin (degrees) when slab-pruning geographic boundary checks on polar parts.
const GEO_BOUNDARY_LAT_EPS: f64 = 1e-9;
/// Floor for segment length products in proper-crossing orientation tolerances.
const CROSS_AREA_FLOOR: f64 = 1e-24;

/// Returns `true` if any two polygon parts belonging to **different** regions have a
/// non-empty 2D interior intersection (positive-area overlap), exiting early on the first hit.
pub(crate) fn has_overlap(spatial: &RegionSpatialIndex, n_regions: usize) -> bool {
    let parts = spatial.parts();
    if n_regions <= 1 || parts.len() <= 1 {
        return false;
    }
    let Some(gb) = spatial.global_bbox() else {
        return false;
    };
    let wrap_lon = !spatial.is_projected();
    let mut candidates: Vec<u32> = Vec::new();
    let mut crossings: Vec<f64> = Vec::new();
    let mut splits: Vec<f64> = Vec::new();

    for (part_a_idx, part_a) in parts.iter().enumerate() {
        if part_a.edge_len == 0 {
            continue;
        }
        if part_a.pole_mode != PoleMode::None {
            spatial.query_candidates_into(
                gb.min_lon,
                part_a.bbox.min_lat,
                gb.max_lon,
                part_a.bbox.max_lat,
                false,
                &mut candidates,
            );
        } else {
            spatial.query_candidates_into(
                part_a.bbox.min_lon,
                part_a.bbox.min_lat,
                part_a.bbox.max_lon,
                part_a.bbox.max_lat,
                wrap_lon,
                &mut candidates,
            );
        }
        candidates.retain(|&idx| {
            let b_idx = idx as usize;
            b_idx > part_a_idx && parts[b_idx].region_idx != part_a.region_idx
        });

        for &part_b_idx in &candidates {
            let part_b = &parts[part_b_idx as usize];
            if part_b.edge_len == 0 {
                continue;
            }
            if parts_have_interior_overlap(
                spatial,
                part_a,
                part_b,
                wrap_lon,
                &mut crossings,
                &mut splits,
            ) {
                return true;
            }
        }
    }
    false
}

#[inline]
fn part_uses_periodic_geo_overlap(spatial: &RegionSpatialIndex, part: &PreparedPart) -> bool {
    if part.pole_mode != PoleMode::None {
        return true;
    }
    if spatial.is_projected()
        || (!part.has_seam_crossing_hole
            && part.bbox.max_lon - part.bbox.min_lon < FULL_CIRCLE_SEAM_DEG)
    {
        return false;
    }
    part.has_seam_crossing_hole
        || spatial.part_rings(part).iter().any(|ring| {
            !ring.is_hole && ring.bbox.max_lon - ring.bbox.min_lon >= FULL_CIRCLE_SEAM_DEG
        })
}

fn parts_have_interior_overlap(
    spatial: &RegionSpatialIndex,
    part_a: &PreparedPart,
    part_b: &PreparedPart,
    wrap_lon: bool,
    crossings: &mut Vec<f64>,
    splits: &mut Vec<f64>,
) -> bool {
    let ov_min_y = part_a.bbox.min_lat.max(part_b.bbox.min_lat);
    let ov_max_y = part_a.bbox.max_lat.min(part_b.bbox.max_lat);
    if ov_min_y >= ov_max_y {
        return false;
    }

    if part_uses_periodic_geo_overlap(spatial, part_a)
        || part_uses_periodic_geo_overlap(spatial, part_b)
    {
        return geo_periodic_parts_have_interior_overlap(
            spatial, part_a, part_b, ov_min_y, ov_max_y, crossings, splits,
        );
    }

    let shifts = lon_wrap_shift_range(
        part_b.bbox.min_lon,
        part_b.bbox.max_lon,
        part_a.bbox.min_lon,
        part_a.bbox.max_lon,
        wrap_lon,
    );
    for k in shifts {
        let delta = (k as f64) * 360.0;
        let b_min_x = part_b.bbox.min_lon + delta;
        let b_max_x = part_b.bbox.max_lon + delta;
        let ov_min_x = part_a.bbox.min_lon.max(b_min_x);
        let ov_max_x = part_a.bbox.max_lon.min(b_max_x);
        if ov_min_x >= ov_max_x {
            continue;
        }
        if part_a.is_simple_rect && part_b.is_simple_rect {
            return true;
        }
        let ov_bbox = BBox::new(ov_min_x, ov_min_y, ov_max_x, ov_max_y);
        if nonpolar_parts_overlap_unwrapped(
            spatial, part_a, part_b, delta, ov_bbox, crossings, splits,
        ) {
            return true;
        }
    }
    false
}

fn nonpolar_parts_overlap_unwrapped(
    spatial: &RegionSpatialIndex,
    part_a: &PreparedPart,
    part_b: &PreparedPart,
    delta: f64,
    ov_bbox: BBox,
    crossings: &mut Vec<f64>,
    splits: &mut Vec<f64>,
) -> bool {
    // 1. Proper edge-edge crossings (pruned by overlap bbox and Y-slabs).
    if any_proper_edge_crossing(spatial, part_a, part_b, delta, ov_bbox) {
        return true;
    }

    // 2. Any vertex or split sub-segment interior of A inside B, or symmetrically B inside A.
    if part_boundary_enters_nonpolar(spatial, part_a, 0.0, part_b, delta, ov_bbox, splits)
        || part_boundary_enters_nonpolar(spatial, part_b, delta, part_a, 0.0, ov_bbox, splits)
    {
        return true;
    }

    // 3. Interior witness points (handles identical polygons and boundary-coincident containment).
    let Some(y_scan) =
        pick_scanline_y_pair(spatial, part_a, part_b, ov_bbox.min_lat, ov_bbox.max_lat)
    else {
        return false;
    };
    has_nonpolar_interior_witness(
        spatial, part_a, 0.0, part_b, delta, ov_bbox, y_scan, crossings,
    ) || has_nonpolar_interior_witness(
        spatial, part_b, delta, part_a, 0.0, ov_bbox, y_scan, crossings,
    )
}

fn part_boundary_enters_nonpolar(
    spatial: &RegionSpatialIndex,
    src: &PreparedPart,
    src_shift: f64,
    dst: &PreparedPart,
    dst_shift: f64,
    ov_bbox: BBox,
    splits: &mut Vec<f64>,
) -> bool {
    for e in spatial.part_edges(src) {
        let sx_min = e.x_min + src_shift;
        let sx_max = e.x_max + src_shift;
        if sx_max < ov_bbox.min_lon
            || sx_min > ov_bbox.max_lon
            || e.y_max < ov_bbox.min_lat
            || e.y_min > ov_bbox.max_lat
        {
            continue;
        }
        let sx0 = e.x0 + src_shift;
        if ov_bbox.contains_point(sx0, e.y0)
            && point_strictly_in_nonpolar_part(spatial, dst, sx0 - dst_shift, e.y0)
        {
            return true;
        }
        if edge_has_interior_point_in_nonpolar_part(spatial, e, src_shift, dst, dst_shift, splits) {
            return true;
        }
    }
    false
}

fn geo_periodic_parts_have_interior_overlap(
    spatial: &RegionSpatialIndex,
    part_a: &PreparedPart,
    part_b: &PreparedPart,
    ov_min_y: f64,
    ov_max_y: f64,
    crossings: &mut Vec<f64>,
    splits: &mut Vec<f64>,
) -> bool {
    // 1. Fast pole-cap band check when both parts enclose the same pole and edges stop short of ±90°.
    let both_south = matches!(part_a.pole_mode, PoleMode::South | PoleMode::Both)
        && matches!(part_b.pole_mode, PoleMode::South | PoleMode::Both);
    if both_south {
        let min_edge_y = part_a.edge_min_lat.min(part_b.edge_min_lat);
        if min_edge_y > -90.0 {
            let py = 0.5 * (-90.0 + min_edge_y);
            if point_strictly_in_part_geo(spatial, part_a, 0.0, py)
                && point_strictly_in_part_geo(spatial, part_b, 0.0, py)
            {
                return true;
            }
        }
    }
    let both_north = matches!(part_a.pole_mode, PoleMode::North | PoleMode::Both)
        && matches!(part_b.pole_mode, PoleMode::North | PoleMode::Both);
    if both_north {
        let max_edge_y = part_a.edge_max_lat.max(part_b.edge_max_lat);
        if max_edge_y < 90.0 {
            let py = 0.5 * (max_edge_y + 90.0);
            if point_strictly_in_part_geo(spatial, part_a, 0.0, py)
                && point_strictly_in_part_geo(spatial, part_b, 0.0, py)
            {
                return true;
            }
        }
    }

    // 2. Proper edge crossings across relevant 360° shifts.
    let k_start = ((part_a.bbox.min_lon - part_b.bbox.max_lon) / 360.0).floor() as i32 - 1;
    let k_end = ((part_a.bbox.max_lon - part_b.bbox.min_lon) / 360.0).ceil() as i32 + 1;
    let ov_y_bbox = BBox::new(f64::NEG_INFINITY, ov_min_y, f64::INFINITY, ov_max_y);
    for k in k_start..=k_end {
        let delta = (k as f64) * 360.0;
        if any_proper_edge_crossing(spatial, part_a, part_b, delta, ov_y_bbox) {
            return true;
        }
    }

    // 3. Vertices and vertex-split sub-segment interiors of A strictly inside B, and vice versa.
    if part_boundary_enters_geo(spatial, part_a, part_b, ov_min_y, ov_max_y, splits)
        || part_boundary_enters_geo(spatial, part_b, part_a, ov_min_y, ov_max_y, splits)
    {
        return true;
    }

    // 4. Exact coastal/hole scanline-interval witness extraction at a joint non-vertex latitude.
    if let Some(y_scan) = pick_scanline_y_pair(spatial, part_a, part_b, ov_min_y, ov_max_y) {
        crossings.clear();
        crossings.push(0.0);
        crossings.push(360.0);
        collect_geo_scanline_crossings(spatial, part_a, y_scan, crossings);
        collect_geo_scanline_crossings(spatial, part_b, y_scan, crossings);
        crossings.sort_unstable_by(f64::total_cmp);
        for pair in crossings.windows(2) {
            let wx = 0.5 * (pair[0] + pair[1]);
            if wx > pair[0]
                && wx < pair[1]
                && point_strictly_in_part_geo(spatial, part_a, wx, y_scan)
                && point_strictly_in_part_geo(spatial, part_b, wx, y_scan)
            {
                return true;
            }
        }
    }

    false
}

fn part_boundary_enters_geo(
    spatial: &RegionSpatialIndex,
    src: &PreparedPart,
    dst: &PreparedPart,
    ov_min_y: f64,
    ov_max_y: f64,
    splits: &mut Vec<f64>,
) -> bool {
    for e in spatial.part_edges(src) {
        if e.y_max < ov_min_y || e.y_min > ov_max_y {
            continue;
        }
        if (e.x1 - e.x0).abs() >= FULL_CIRCLE_SEAM_DEG && e.y0 != e.y1 {
            continue;
        }
        if !is_artificial_geo_seam_at_y(spatial, src, e, e.y0)
            && point_strictly_in_part_geo(spatial, dst, e.x0, e.y0)
        {
            return true;
        }
        if edge_has_interior_point_in_geo_part(spatial, src, e, dst, splits) {
            return true;
        }
    }
    false
}

fn any_proper_edge_crossing(
    spatial: &RegionSpatialIndex,
    part_a: &PreparedPart,
    part_b: &PreparedPart,
    delta: f64,
    ov_bbox: BBox,
) -> bool {
    let check_geo_seams = part_uses_periodic_geo_overlap(spatial, part_a)
        || part_uses_periodic_geo_overlap(spatial, part_b);
    for e_a in spatial.part_edges(part_a) {
        if e_a.x_max < ov_bbox.min_lon
            || e_a.x_min > ov_bbox.max_lon
            || e_a.y_max < ov_bbox.min_lat
            || e_a.y_min > ov_bbox.max_lat
        {
            continue;
        }
        let crossed = spatial.for_each_part_edge_in_y_range(part_b, e_a.y_min, e_a.y_max, |e_b| {
            if e_a.y_max < e_b.y_min
                || e_a.y_min > e_b.y_max
                || e_a.x_max < e_b.x_min + delta
                || e_a.x_min > e_b.x_max + delta
            {
                return false;
            }
            let bx0 = e_b.x0 + delta;
            let bx1 = e_b.x1 + delta;
            if !segments_properly_cross(e_a, bx0, e_b.y0, bx1, e_b.y1) {
                return false;
            }
            if !check_geo_seams {
                return true;
            }
            let y_int = crossing_y_along_a(e_a, bx0, e_b.y0, bx1, e_b.y1);
            !is_artificial_geo_seam_at_y(spatial, part_a, e_a, y_int)
                && !is_artificial_geo_seam_at_y(spatial, part_b, e_b, y_int)
        });
        if crossed {
            return true;
        }
    }
    false
}

/// Tests whether any point in the open interior of `edge` (shifted by `edge_shift`) lies
/// strictly inside `target` (shifted by `target_shift`). Splits `edge` at any vertex of
/// `target` that touches `edge`'s interior so touching vertices cannot mask an interior sub-segment.
fn edge_has_interior_point_in_nonpolar_part(
    spatial: &RegionSpatialIndex,
    edge: &Edge2D,
    edge_shift: f64,
    target: &PreparedPart,
    target_shift: f64,
    splits: &mut Vec<f64>,
) -> bool {
    let rel = edge_shift - target_shift;
    let ax0 = edge.x0 + rel;
    let ay0 = edge.y0;
    let ax1 = edge.x1 + rel;
    let ay1 = edge.y1;
    let dx = ax1 - ax0;
    let dy = ay1 - ay0;
    let len_sq = dx * dx + dy * dy;
    if len_sq == 0.0 {
        return false;
    }

    // Fast check: test the edge midpoint first.
    if point_strictly_in_nonpolar_part(spatial, target, 0.5 * (ax0 + ax1), 0.5 * (ay0 + ay1)) {
        return true;
    }

    // Collect any vertices of `target` lying strictly on the open segment `(a0, a1)`.
    splits.clear();
    let ex_min = ax0.min(ax1);
    let ex_max = ax0.max(ax1);
    let ey_min = ay0.min(ay1);
    let ey_max = ay0.max(ay1);
    let eps = segment_coord_eps(ax0, ay0, ax1, ay1);

    spatial.for_each_part_edge_in_y_range(target, ey_min - eps, ey_max + eps, |te| {
        if point_on_segment_coords(
            te.x0, te.y0, ax0, ay0, ax1, ay1, ex_min, ex_max, ey_min, ey_max,
        ) {
            let t = ((te.x0 - ax0) * dx + (te.y0 - ay0) * dy) / len_sq;
            if t > SPLIT_PARAM_EPS && t < 1.0 - SPLIT_PARAM_EPS {
                splits.push(t);
            }
        }
        false
    });

    test_split_subsegments(splits, |tm| {
        point_strictly_in_nonpolar_part(spatial, target, ax0 + tm * dx, ay0 + tm * dy)
    })
}

/// Geographic variant of [`edge_has_interior_point_in_nonpolar_part`] for polar/non-polar pairs,
/// splitting `edge` at any `360°`-wrapped vertex of `target` touching `edge`'s open interior.
fn edge_has_interior_point_in_geo_part(
    spatial: &RegionSpatialIndex,
    src: &PreparedPart,
    edge: &Edge2D,
    target: &PreparedPart,
    splits: &mut Vec<f64>,
) -> bool {
    let dx = edge.x1 - edge.x0;
    let dy = edge.y1 - edge.y0;
    let len_sq = dx * dx + dy * dy;
    if len_sq == 0.0 || edge.y_max < target.bbox.min_lat || edge.y_min > target.bbox.max_lat {
        return false;
    }

    let mid_y = 0.5 * (edge.y0 + edge.y1);
    if !is_artificial_geo_seam_at_y(spatial, src, edge, mid_y)
        && point_strictly_in_part_geo(spatial, target, 0.5 * (edge.x0 + edge.x1), mid_y)
    {
        return true;
    }

    splits.clear();
    let eps = segment_coord_eps(edge.x0, edge.y0, edge.x1, edge.y1);
    spatial.for_each_part_edge_in_y_range(target, edge.y_min - eps, edge.y_max + eps, |te| {
        if te.y0 < edge.y_min - eps || te.y0 > edge.y_max + eps {
            return false;
        }
        let shifts = lon_wrap_shift_range(te.x0, te.x0, edge.x_min - eps, edge.x_max + eps, true);
        for k in shifts {
            let vx = te.x0 + (k as f64) * 360.0;
            if point_on_segment_coords(
                vx, te.y0, edge.x0, edge.y0, edge.x1, edge.y1, edge.x_min, edge.x_max, edge.y_min,
                edge.y_max,
            ) {
                let t = ((vx - edge.x0) * dx + (te.y0 - edge.y0) * dy) / len_sq;
                if t > SPLIT_PARAM_EPS && t < 1.0 - SPLIT_PARAM_EPS {
                    splits.push(t);
                }
            }
        }
        false
    });

    test_split_subsegments(splits, |tm| {
        let py = edge.y0 + tm * dy;
        !is_artificial_geo_seam_at_y(spatial, src, edge, py)
            && point_strictly_in_part_geo(spatial, target, edge.x0 + tm * dx, py)
    })
}

fn test_split_subsegments<F>(splits: &mut [f64], mut test_midpoint: F) -> bool
where
    F: FnMut(f64) -> bool,
{
    if splits.is_empty() {
        return false;
    }
    splits.sort_unstable_by(f64::total_cmp);

    let mut prev_t = 0.0_f64;
    for &t in splits.iter() {
        if t - prev_t > SPLIT_PARAM_EPS && test_midpoint(0.5 * (prev_t + t)) {
            return true;
        }
        prev_t = t;
    }
    1.0 - prev_t > SPLIT_PARAM_EPS && test_midpoint(0.5 * (prev_t + 1.0))
}

#[expect(
    clippy::too_many_arguments,
    reason = "scanline interior witness probe passes explicit part pair, periodic shifts, overlap bbox, and scratch crossings buffer"
)]
fn has_nonpolar_interior_witness(
    spatial: &RegionSpatialIndex,
    src: &PreparedPart,
    src_shift: f64,
    dst: &PreparedPart,
    dst_shift: f64,
    ov_bbox: BBox,
    y_scan: f64,
    crossings: &mut Vec<f64>,
) -> bool {
    collect_nonpolar_scanline_crossings(spatial, src, src_shift, y_scan, crossings);
    for pair in crossings.as_chunks::<2>().0 {
        let lo = pair[0].max(ov_bbox.min_lon);
        let hi = pair[1].min(ov_bbox.max_lon);
        if hi > lo {
            let wx = 0.5 * (lo + hi);
            if point_strictly_in_nonpolar_part(spatial, dst, wx - dst_shift, y_scan) {
                return true;
            }
        }
    }
    false
}

/// Selects a latitude strictly inside `(min_y, max_y)` that does not coincide with any vertex
/// latitude of either `part_a` or `part_b`, ensuring clean transversal scanline crossings.
fn pick_scanline_y_pair(
    spatial: &RegionSpatialIndex,
    part_a: &PreparedPart,
    part_b: &PreparedPart,
    min_y: f64,
    max_y: f64,
) -> Option<f64> {
    if !min_y.is_finite() || !max_y.is_finite() || min_y >= max_y {
        return None;
    }
    let mut y_lo = min_y;
    let mut y_hi = max_y;

    // Prefer a bracket spanned by an actual non-horizontal edge of either part inside (min_y, max_y).
    'find_bracket: for part in [part_a, part_b] {
        for e in spatial.part_edges(part) {
            if e.y_min < max_y && e.y_max > min_y && e.y_max > e.y_min {
                let ey0 = e.y_min.max(min_y);
                let ey1 = e.y_max.min(max_y);
                if ey1 > ey0 {
                    y_lo = ey0;
                    y_hi = ey1;
                    break 'find_bracket;
                }
            }
        }
    }

    // Narrow `(y_lo, y_hi)` so no vertex latitude of either part falls strictly inside it.
    for part in [part_a, part_b] {
        for e in spatial.part_edges(part) {
            for vy in [e.y0, e.y1] {
                if vy > y_lo && vy < y_hi {
                    if vy - y_lo >= y_hi - vy {
                        y_hi = vy;
                    } else {
                        y_lo = vy;
                    }
                }
            }
        }
    }

    let y_mid = 0.5 * (y_lo + y_hi);
    if y_mid > y_lo && y_mid < y_hi {
        Some(y_mid)
    } else {
        None
    }
}

fn collect_nonpolar_scanline_crossings(
    spatial: &RegionSpatialIndex,
    part: &PreparedPart,
    shift_x: f64,
    y: f64,
    crossings: &mut Vec<f64>,
) {
    crossings.clear();
    spatial.for_each_part_edge_in_y_range(part, y, y, |e| {
        if (e.y0 > y) != (e.y1 > y) {
            crossings.push(edge_x_at_y(e, y) + shift_x);
        }
        false
    });
    crossings.sort_unstable_by(f64::total_cmp);
}

fn collect_geo_scanline_crossings(
    spatial: &RegionSpatialIndex,
    part: &PreparedPart,
    y: f64,
    crossings: &mut Vec<f64>,
) {
    spatial.for_each_part_edge_in_y_range(part, y, y, |e| {
        if (e.x1 - e.x0).abs() < FULL_CIRCLE_SEAM_DEG && (e.y0 > y) != (e.y1 > y) {
            crossings.push(edge_x_at_y(e, y).rem_euclid(360.0));
        }
        false
    });
}

/// Returns `true` iff `(px, py)` lies strictly inside `part` (not on any exterior or hole edge)
/// in unwrapped coordinates.
fn point_strictly_in_nonpolar_part(
    spatial: &RegionSpatialIndex,
    part: &PreparedPart,
    px: f64,
    py: f64,
) -> bool {
    if px <= part.bbox.min_lon
        || px >= part.bbox.max_lon
        || py <= part.bbox.min_lat
        || py >= part.bbox.max_lat
    {
        return false;
    }
    let mut inside = false;
    let on_boundary = spatial.for_each_part_edge_in_y_range(part, py, py, |e| {
        if point_on_edge(px, py, e) {
            return true;
        }
        if (e.y0 > py) != (e.y1 > py) && px < edge_x_at_y(e, py) {
            inside = !inside;
        }
        false
    });
    !on_boundary && inside
}

/// Geographic strict point-in-part test supporting both polar and non-polar parts with `360°`
/// longitude wrapping.
fn point_strictly_in_part_geo(
    spatial: &RegionSpatialIndex,
    part: &PreparedPart,
    px: f64,
    py: f64,
) -> bool {
    if !px.is_finite() || !py.is_finite() || py <= part.bbox.min_lat || py >= part.bbox.max_lat {
        return false;
    }
    if !part_uses_periodic_geo_overlap(spatial, part) {
        let shifts = lon_wrap_shift_range(part.bbox.min_lon, part.bbox.max_lon, px, px, true);
        for k in shifts {
            let qx = px - (k as f64) * 360.0;
            if point_strictly_in_nonpolar_part(spatial, part, qx, py) {
                return true;
            }
        }
        return false;
    }

    // Reject points lying directly on any physical edge of the periodic part (under 360° wrapping),
    // ignoring paired artificial exterior cut-seam edges that cancel on the periodic meridian.
    let on_edge = spatial.for_each_part_edge_in_y_range(
        part,
        py - GEO_BOUNDARY_LAT_EPS,
        py + GEO_BOUNDARY_LAT_EPS,
        |e| {
            if py < e.y_min - GEO_BOUNDARY_LAT_EPS || py > e.y_max + GEO_BOUNDARY_LAT_EPS {
                return false;
            }
            if is_artificial_geo_seam_at_y(spatial, part, e, py) {
                return false;
            }
            let shifts = lon_wrap_shift_range(e.x_min, e.x_max, px, px, true);
            for k in shifts {
                let qx = px - (k as f64) * 360.0;
                if point_on_edge(qx, py, e) {
                    return true;
                }
            }
            false
        },
    );
    if on_edge {
        return false;
    }

    let opts = MaskOptions {
        edge_rule: EdgeRule::Regionmask,
        wrap_lon: true,
        ..Default::default()
    };
    point_in_part(spatial, part, px, py, opts)
}

#[inline]
fn matches_pole_lat(pole_mode: PoleMode, y0: f64, y1: f64) -> bool {
    match pole_mode {
        PoleMode::South => y0 <= -POLE_CLOSURE_LAT_DEG && y1 <= -POLE_CLOSURE_LAT_DEG,
        PoleMode::North => y0 >= POLE_CLOSURE_LAT_DEG && y1 >= POLE_CLOSURE_LAT_DEG,
        PoleMode::Both => {
            (y0 <= -POLE_CLOSURE_LAT_DEG && y1 <= -POLE_CLOSURE_LAT_DEG)
                || (y0 >= POLE_CLOSURE_LAT_DEG && y1 >= POLE_CLOSURE_LAT_DEG)
        }
        PoleMode::None => false,
    }
}

#[inline]
fn is_polar_artificial_edge(pole_mode: PoleMode, edge: &Edge2D) -> bool {
    if pole_mode == PoleMode::None {
        return false;
    }
    matches_pole_lat(pole_mode, edge.y0, edge.y1)
        || ((edge.x1 - edge.x0).abs() >= FULL_CIRCLE_SEAM_DEG && edge.y0 != edge.y1)
}

#[inline]
fn opposite_vertical_seam_x(ring: &PreparedRing, edge: &Edge2D) -> Option<f64> {
    if ring.is_hole || (edge.x1 - edge.x0).abs() > SPLIT_PARAM_EPS {
        return None;
    }
    let span = ring.bbox.max_lon - ring.bbox.min_lon;
    if span < FULL_CIRCLE_SEAM_DEG || (span - 360.0).abs() > 360.0 - FULL_CIRCLE_SEAM_DEG {
        return None;
    }
    if (edge.x0 - ring.bbox.min_lon).abs() <= SEAM_MERIDIAN_EPS_DEG {
        Some(ring.bbox.max_lon)
    } else if (edge.x0 - ring.bbox.max_lon).abs() <= SEAM_MERIDIAN_EPS_DEG {
        Some(ring.bbox.min_lon)
    } else {
        None
    }
}

fn for_each_unpaired_seam_subinterval<F>(
    ring_edges: &[Edge2D],
    edge: &Edge2D,
    opposite_x: f64,
    mut visit_y: F,
) -> bool
where
    F: FnMut(f64, f64) -> bool,
{
    let y_lo = edge.y_min;
    let y_hi = edge.y_max;
    let mut any_overlap = false;
    for oe in ring_edges {
        if oe.y_max - oe.y_min <= GEO_BOUNDARY_LAT_EPS
            || (oe.x1 - oe.x0).abs() > SPLIT_PARAM_EPS
            || (oe.x0 - opposite_x).abs() > SEAM_MERIDIAN_EPS_DEG
        {
            continue;
        }
        if oe.y_min <= y_lo + GEO_BOUNDARY_LAT_EPS && oe.y_max >= y_hi - GEO_BOUNDARY_LAT_EPS {
            return false;
        }
        if oe.y_max >= y_lo - GEO_BOUNDARY_LAT_EPS && oe.y_min <= y_hi + GEO_BOUNDARY_LAT_EPS {
            any_overlap = true;
        }
    }
    if !any_overlap {
        return visit_y(y_lo, y_hi);
    }

    let mut covered: Vec<(f64, f64)> = Vec::new();
    for oe in ring_edges {
        if oe.y_max - oe.y_min <= GEO_BOUNDARY_LAT_EPS
            || (oe.x1 - oe.x0).abs() > SPLIT_PARAM_EPS
            || (oe.x0 - opposite_x).abs() > SEAM_MERIDIAN_EPS_DEG
        {
            continue;
        }
        let clo = oe.y_min.max(y_lo);
        let chi = oe.y_max.min(y_hi);
        if chi >= clo - GEO_BOUNDARY_LAT_EPS {
            covered.push((clo, chi));
        }
    }
    covered.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

    let mut cursor = y_lo;
    for (clo, chi) in covered {
        if clo > cursor + GEO_BOUNDARY_LAT_EPS && visit_y(cursor, clo) {
            return true;
        }
        if chi > cursor {
            cursor = chi;
        }
    }
    if y_hi > cursor + GEO_BOUNDARY_LAT_EPS {
        return visit_y(cursor, y_hi);
    }
    false
}

/// Returns `true` if `edge` belongs to a full-`360°` geographic exterior ring of `part` and is
/// a polar `±90°` closure edge, a sloped `360°` polar seam jump, or a vertical cut-seam meridian
/// edge (`min_lon`/`max_lon`) paired with an opposite-side vertical seam edge covering latitude `y`.
///
/// Hole edges always return `false`, and unpaired vertical coastline cliffs return `false`.
pub(crate) fn is_artificial_geo_seam_at_y(
    spatial: &RegionSpatialIndex,
    part: &PreparedPart,
    edge: &Edge2D,
    y: f64,
) -> bool {
    if spatial.is_projected() {
        return false;
    }
    if part.pole_mode == PoleMode::None
        && part.bbox.max_lon - part.bbox.min_lon < FULL_CIRCLE_SEAM_DEG
    {
        return false;
    }
    let is_vertical = (edge.x1 - edge.x0).abs() <= SPLIT_PARAM_EPS;
    let is_polar_art = is_polar_artificial_edge(part.pole_mode, edge);
    if !is_vertical && !is_polar_art {
        return false;
    }

    let edge_ptr = edge as *const Edge2D;
    for ring in spatial.part_rings(part) {
        if ring.is_hole {
            continue;
        }
        let ring_edges = spatial.ring_edges(ring);
        if !ring_edges.as_ptr_range().contains(&edge_ptr) {
            continue;
        }
        if is_polar_artificial_edge(ring.pole_mode, edge) {
            return true;
        }
        let Some(opposite_x) = opposite_vertical_seam_x(ring, edge) else {
            return false;
        };
        for oe in ring_edges {
            if oe.y_max - oe.y_min > GEO_BOUNDARY_LAT_EPS
                && (oe.x1 - oe.x0).abs() <= SPLIT_PARAM_EPS
                && (oe.x0 - opposite_x).abs() <= SEAM_MERIDIAN_EPS_DEG
                && y >= oe.y_min - GEO_BOUNDARY_LAT_EPS
                && y <= oe.y_max + GEO_BOUNDARY_LAT_EPS
            {
                return true;
            }
        }
        return false;
    }
    false
}

/// Visits every physical (non-artificial) edge segment `(x0, y0, x1, y1)` of `part`,
/// skipping paired artificial vertical cut-seam sub-intervals (`min_lon`/`max_lon` on
/// full-`360°` geographic exterior rings), polar `±90°` closure edges, and sloped `360°`
/// polar seam jumps, while preserving all hole walls, real coastlines, and unpaired cliffs.
///
/// Stops early and returns `true` if `visit` returns `true`.
pub(crate) fn for_each_physical_part_segment<F>(
    spatial: &RegionSpatialIndex,
    part: &PreparedPart,
    wrap: bool,
    mut visit: F,
) -> bool
where
    F: FnMut(f64, f64, f64, f64) -> bool,
{
    if !wrap
        || spatial.is_projected()
        || (part.pole_mode == PoleMode::None
            && part.bbox.max_lon - part.bbox.min_lon < FULL_CIRCLE_SEAM_DEG)
    {
        for e in spatial.part_edges(part) {
            if visit(e.x0, e.y0, e.x1, e.y1) {
                return true;
            }
        }
        return false;
    }

    for ring in spatial.part_rings(part) {
        let ring_edges = spatial.ring_edges(ring);
        if ring.is_hole
            || (ring.pole_mode == PoleMode::None
                && ring.bbox.max_lon - ring.bbox.min_lon < FULL_CIRCLE_SEAM_DEG)
        {
            for e in ring_edges {
                if visit(e.x0, e.y0, e.x1, e.y1) {
                    return true;
                }
            }
            continue;
        }
        for e in ring_edges {
            if is_polar_artificial_edge(ring.pole_mode, e) {
                continue;
            }
            if let Some(opposite_x) = opposite_vertical_seam_x(ring, e) {
                if for_each_unpaired_seam_subinterval(ring_edges, e, opposite_x, |y0, y1| {
                    visit(e.x0, y0, e.x0, y1)
                }) {
                    return true;
                }
            } else if visit(e.x0, e.y0, e.x1, e.y1) {
                return true;
            }
        }
    }
    false
}

/// Computes the exact latitude of the proper intersection between `a` and `(bx0, by0) -> (bx1, by1)`.
#[inline]
fn crossing_y_along_a(a: &Edge2D, bx0: f64, by0: f64, bx1: f64, by1: f64) -> f64 {
    let o1 = orient_2d(bx0, by0, bx1, by1, a.x0, a.y0);
    let o2 = orient_2d(bx0, by0, bx1, by1, a.x1, a.y1);
    let denom = o1 - o2;
    let t = if denom != 0.0 {
        (o1 / denom).clamp(0.0, 1.0)
    } else {
        0.5
    };
    a.y0 + t * (a.y1 - a.y0)
}

#[inline]
fn orient_2d(px: f64, py: f64, qx: f64, qy: f64, rx: f64, ry: f64) -> f64 {
    (qx - px) * (ry - py) - (qy - py) * (rx - px)
}

/// Returns `true` iff segment `a` and segment `(bx0, by0) -> (bx1, by1)` properly cross at a single
/// point strictly interior to both segments (excluding shared endpoints, T-junctions, and
/// collinear overlaps).
#[inline]
fn segments_properly_cross(a: &Edge2D, bx0: f64, by0: f64, bx1: f64, by1: f64) -> bool {
    let len_a = (a.x1 - a.x0).hypot(a.y1 - a.y0);
    let len_b = (bx1 - bx0).hypot(by1 - by0);
    if len_a == 0.0 || len_b == 0.0 {
        return false;
    }
    let tol = COORD_REL_EPS * (len_a * len_b).max(CROSS_AREA_FLOOR);

    let o1 = orient_2d(a.x0, a.y0, a.x1, a.y1, bx0, by0);
    let o2 = orient_2d(a.x0, a.y0, a.x1, a.y1, bx1, by1);
    let straddles_a = (o1 > tol && o2 < -tol) || (o1 < -tol && o2 > tol);
    if !straddles_a {
        return false;
    }

    let o3 = orient_2d(bx0, by0, bx1, by1, a.x0, a.y0);
    let o4 = orient_2d(bx0, by0, bx1, by1, a.x1, a.y1);
    (o3 > tol && o4 < -tol) || (o3 < -tol && o4 > tol)
}

#[inline]
fn segment_coord_eps(x0: f64, y0: f64, x1: f64, y1: f64) -> f64 {
    let scale = 1.0_f64
        .max(x0.abs())
        .max(y0.abs())
        .max(x1.abs())
        .max(y1.abs());
    COORD_REL_EPS * scale
}

#[inline]
fn point_on_edge(px: f64, py: f64, e: &Edge2D) -> bool {
    point_on_segment_coords(
        px, py, e.x0, e.y0, e.x1, e.y1, e.x_min, e.x_max, e.y_min, e.y_max,
    )
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "inline geometric primitive taking precomputed segment bounds"
)]
fn point_on_segment_coords(
    px: f64,
    py: f64,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
) -> bool {
    let eps = segment_coord_eps(x0, y0, x1, y1);
    if px < x_min - eps || px > x_max + eps || py < y_min - eps || py > y_max + eps {
        return false;
    }
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len_sq = dx * dx + dy * dy;
    if len_sq == 0.0 {
        return (px - x0).hypot(py - y0) <= eps;
    }
    let cross = (px - x0) * dy - (py - y0) * dx;
    if cross * cross > eps * eps * len_sq {
        return false;
    }
    let dot = (px - x0) * dx + (py - y0) * dy;
    let margin = eps * len_sq.sqrt();
    dot >= -margin && dot <= len_sq + margin
}
