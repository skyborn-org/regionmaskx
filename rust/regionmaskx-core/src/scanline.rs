//! Scanline (Active Edge Table) rasterization for 1D rectilinear grids
//! and shared exact point-in-polygon primitives.

use rayon::prelude::*;

use crate::geometry::{infer_cell_edges, infer_lat_edges, inspect_1d_coords, lon_wrap_shift_range};
use crate::spatial::{Edge2D, PreparedPart, RegionSpatialIndex};
use crate::{CoreError, EdgeRule, MaskOptions, PoleMode, PreparedRegions, SparseMask3D};

/// Minimum number of rows before engaging `rayon` parallel scanline execution.
pub const PAR_ROW_THRESHOLD: usize = 64;
/// Minimum total cell work before engaging `rayon` for mid-sized grids (`n_rows >= 32`).
pub const PAR_WORK_THRESHOLD: usize = 4096;

/// Returns whether a scanline job should execute in parallel via `rayon` (zero-dispatch check).
#[inline]
pub fn should_parallelize(n_rows: usize, opts: MaskOptions) -> bool {
    opts.parallel && n_rows >= PAR_ROW_THRESHOLD && rayon::current_num_threads() > 1
}

/// Returns whether a grid job with `(n_rows, work)` should execute in parallel via `rayon`.
#[inline]
pub fn should_parallelize_work(n_rows: usize, work: usize, opts: MaskOptions) -> bool {
    opts.parallel && n_rows >= 32 && work >= PAR_WORK_THRESHOLD && rayon::current_num_threads() > 1
}

/// Fast 1D longitude column lookup helper (supports ascending, descending, or unsorted 1D `lon`).
enum LonAxis<'a> {
    Ascending(&'a [f64]),
    Descending(&'a [f64]),
    General { sorted: Vec<(f64, usize)> },
}

impl<'a> LonAxis<'a> {
    fn new(lon: &'a [f64], asc: bool, desc: bool) -> Self {
        if asc {
            Self::Ascending(lon)
        } else if desc {
            Self::Descending(lon)
        } else {
            let mut sorted: Vec<(f64, usize)> = lon
                .iter()
                .copied()
                .enumerate()
                .map(|(i, x)| (x, i))
                .collect();
            sorted.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            Self::General { sorted }
        }
    }

    #[inline]
    fn fill_half_open<F: FnMut(usize)>(&self, lo_excl: f64, hi_incl: f64, mut f: F) {
        if lo_excl >= hi_incl {
            return;
        }
        match self {
            Self::Ascending(lon) => {
                let start = lon.partition_point(|&x| x <= lo_excl);
                let end = lon.partition_point(|&x| x <= hi_incl);
                for c in start..end {
                    f(c);
                }
            }
            Self::Descending(lon) => {
                let start = lon.partition_point(|&x| x > hi_incl);
                let end = lon.partition_point(|&x| x > lo_excl);
                for c in start..end {
                    f(c);
                }
            }
            Self::General { sorted } => {
                let start = sorted.partition_point(|&(x, _)| x <= lo_excl);
                let end = sorted.partition_point(|&(x, _)| x <= hi_incl);
                for &(_, c) in &sorted[start..end] {
                    f(c);
                }
            }
        }
    }

    #[inline]
    fn fill_closed<F: FnMut(usize)>(&self, lo_incl: f64, hi_incl: f64, mut f: F) {
        if lo_incl > hi_incl {
            return;
        }
        match self {
            Self::Ascending(lon) => {
                let start = lon.partition_point(|&x| x < lo_incl);
                let end = lon.partition_point(|&x| x <= hi_incl);
                for c in start..end {
                    f(c);
                }
            }
            Self::Descending(lon) => {
                let start = lon.partition_point(|&x| x > hi_incl);
                let end = lon.partition_point(|&x| x >= lo_incl);
                for c in start..end {
                    f(c);
                }
            }
            Self::General { sorted } => {
                let start = sorted.partition_point(|&(x, _)| x < lo_incl);
                let end = sorted.partition_point(|&(x, _)| x <= hi_incl);
                for &(_, c) in &sorted[start..end] {
                    f(c);
                }
            }
        }
    }

    #[inline]
    fn has_half_open(&self, lo_excl: f64, hi_incl: f64) -> bool {
        if lo_excl >= hi_incl {
            return false;
        }
        match self {
            Self::Ascending(lon) => {
                lon.partition_point(|&x| x <= lo_excl) < lon.partition_point(|&x| x <= hi_incl)
            }
            Self::Descending(lon) => {
                lon.partition_point(|&x| x > hi_incl) < lon.partition_point(|&x| x > lo_excl)
            }
            Self::General { sorted } => {
                sorted.partition_point(|&(x, _)| x <= lo_excl)
                    < sorted.partition_point(|&(x, _)| x <= hi_incl)
            }
        }
    }

    #[inline]
    fn has_closed(&self, lo_incl: f64, hi_incl: f64) -> bool {
        if lo_incl > hi_incl {
            return false;
        }
        match self {
            Self::Ascending(lon) => {
                lon.partition_point(|&x| x < lo_incl) < lon.partition_point(|&x| x <= hi_incl)
            }
            Self::Descending(lon) => {
                lon.partition_point(|&x| x > hi_incl) < lon.partition_point(|&x| x >= lo_incl)
            }
            Self::General { sorted } => {
                sorted.partition_point(|&(x, _)| x < lo_incl)
                    < sorted.partition_point(|&(x, _)| x <= hi_incl)
            }
        }
    }
}

/// Reusable per-thread scratch buffers for scanline evaluation (zero inner-loop allocations).
#[derive(Default)]
struct ScanlineScratch {
    candidates: Vec<u32>,
    crossings: Vec<f64>,
    hole_crossings: Vec<f64>,
    part_bits: Vec<u8>,
}

#[inline]
fn sort_and_dedup_tail(vec: &mut Vec<u32>, start: usize) {
    let tail = &vec[start..];
    if tail.len() <= 1 || tail.windows(2).all(|w| w[0] < w[1]) {
        return;
    }
    vec[start..].sort_unstable();
    let mut write = start + 1;
    for read in (start + 1)..vec.len() {
        if vec[read] != vec[write - 1] {
            vec[write] = vec[read];
            write += 1;
        }
    }
    vec.truncate(write);
}

/// Exact Liang–Barsky segment-AABB intersection test against closed box `[x0, x1] × [y0, y1]`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn segment_intersects_aabb(
    ax: f64,
    ay: f64,
    bx: f64,
    by: f64,
    rx0: f64,
    ry0: f64,
    rx1: f64,
    ry1: f64,
) -> bool {
    let dx = bx - ax;
    let dy = by - ay;
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;

    let tests = [
        (-dx, ax - rx0),
        (dx, rx1 - ax),
        (-dy, ay - ry0),
        (dy, ry1 - ay),
    ];
    for (p, q) in tests {
        if p == 0.0 {
            if q < 0.0 {
                return false;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return false;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return false;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }
    t0 <= t1
}

/// Exact `x` intersection along edge `e` at scanline latitude `y`, avoiding division error at endpoints.
/// Canonicalizes endpoint ordering by latitude so shared twin edges traversed in opposite directions
/// compute bit-for-bit identical `x` intersections.
#[inline]
pub(crate) fn edge_x_at_y(e: &Edge2D, y: f64) -> f64 {
    if e.x0 == e.x1 {
        return e.x0;
    }
    let (ax, ay, bx, by) = if e.y0 <= e.y1 {
        (e.x0, e.y0, e.x1, e.y1)
    } else {
        (e.x1, e.y1, e.x0, e.y0)
    };
    if y == ay {
        ax
    } else if y == by {
        bx
    } else {
        (ax + (y - ay) * (bx - ax) / (by - ay)).clamp(e.x_min, e.x_max)
    }
}

/// Evaluates whether a single `(px, py)` point lies inside `part` under `opts.edge_rule` and
/// `opts.wrap_lon`, using the part's Y-slab edge index and zero heap allocations.
#[inline]
pub(crate) fn point_in_part(
    spatial: &RegionSpatialIndex,
    part: &PreparedPart,
    px: f64,
    py: f64,
    opts: MaskOptions,
) -> bool {
    if !px.is_finite() || !py.is_finite() || py < part.bbox.min_lat || py > part.bbox.max_lat {
        return false;
    }
    if part.pole_mode != PoleMode::None {
        return point_in_polar_part(spatial, part, px, py, opts);
    }
    if opts.wrap_lon && part.has_seam_crossing_hole {
        return point_in_periodic_nonpolar_part(spatial, part, px, py, opts.edge_rule);
    }

    let shifts = lon_wrap_shift_range(part.bbox.min_lon, part.bbox.max_lon, px, px, opts.wrap_lon);
    for k in shifts {
        let qx = px - (k as f64) * 360.0;
        if qx < part.bbox.min_lon || qx > part.bbox.max_lon {
            continue;
        }
        if point_in_nonpolar_part_unwrapped(spatial, part, qx, py, opts.edge_rule) {
            return true;
        }
    }
    false
}

#[inline]
pub(crate) fn point_in_nonpolar_part_unwrapped(
    spatial: &RegionSpatialIndex,
    part: &PreparedPart,
    px: f64,
    py: f64,
    rule: EdgeRule,
) -> bool {
    let mut inside = false;
    let all_edges = spatial.all_edges();

    let slab_ids = spatial.slab_edge_ids_for_lat(part, py);
    match slab_ids {
        Some(ids) => {
            for &e_idx in ids {
                let e = &all_edges[e_idx as usize];
                if evaluate_point_edge(e, px, py, rule, &mut inside) {
                    return true;
                }
            }
        }
        None => {
            for e in spatial.part_edges(part) {
                if evaluate_point_edge(e, px, py, rule, &mut inside) {
                    return true;
                }
            }
        }
    }
    inside
}

/// Updates even-odd crossing state `inside` for point `(px, py)` and edge `e`.
/// Returns `Some(true)` early (represented by returning `true`) when `rule` is `Inclusive`/`AllTouched`
/// and `(px, py)` lies directly on the closed edge `e`.
#[inline]
fn evaluate_point_edge(e: &Edge2D, px: f64, py: f64, rule: EdgeRule, inside: &mut bool) -> bool {
    if rule != EdgeRule::Regionmask
        && py >= e.y_min
        && py <= e.y_max
        && px >= e.x_min
        && px <= e.x_max
    {
        if e.y0 == e.y1 {
            if py == e.y0 {
                return true;
            }
        } else if e.x0 == e.x1 {
            if px == e.x0 {
                return true;
            }
        } else {
            let x_int = edge_x_at_y(e, py);
            if px == x_int {
                return true;
            }
        }
    }

    if (e.y0 < py) != (e.y1 < py) {
        // Exact half-open crossing test without float offset:
        // upward/downward edge intersection px <= x_int.
        if px <= e.x_max {
            if px < e.x_min {
                *inside = !*inside;
            } else if e.x0 == e.x1 {
                if px <= e.x0 {
                    *inside = !*inside;
                }
            } else {
                let x_int = edge_x_at_y(e, py);
                if px <= x_int {
                    *inside = !*inside;
                }
            }
        }
    }
    false
}

fn apply_periodic_holes_point(
    spatial: &RegionSpatialIndex,
    part: &PreparedPart,
    px: f64,
    py: f64,
    rule: EdgeRule,
    in_exterior: bool,
) -> bool {
    if !in_exterior {
        return false;
    }
    for ring in spatial.part_rings(part) {
        if !ring.is_hole || py < ring.bbox.min_lat || py > ring.bbox.max_lat {
            continue;
        }
        let shifts = lon_wrap_shift_range(ring.bbox.min_lon, ring.bbox.max_lon, px, px, true);
        for k in shifts {
            let qx = px - (k as f64) * 360.0;
            if qx < ring.bbox.min_lon || qx > ring.bbox.max_lon {
                continue;
            }
            let mut in_hole = false;
            for e in spatial.ring_edges(ring) {
                if evaluate_point_edge(e, qx, py, rule, &mut in_hole) {
                    // Boundary of a hole belongs to the closed polygon under Inclusive/AllTouched.
                    return true;
                }
            }
            if in_hole {
                return false;
            }
        }
    }
    true
}

fn point_in_periodic_nonpolar_part(
    spatial: &RegionSpatialIndex,
    part: &PreparedPart,
    px: f64,
    py: f64,
    rule: EdgeRule,
) -> bool {
    let mut in_exterior = false;
    'ext: for ring in spatial.part_rings(part) {
        if ring.is_hole || py < ring.bbox.min_lat || py > ring.bbox.max_lat {
            continue;
        }
        let shifts = lon_wrap_shift_range(ring.bbox.min_lon, ring.bbox.max_lon, px, px, true);
        for k in shifts {
            let qx = px - (k as f64) * 360.0;
            if qx < ring.bbox.min_lon || qx > ring.bbox.max_lon {
                continue;
            }
            let mut inside = false;
            for e in spatial.ring_edges(ring) {
                if evaluate_point_edge(e, qx, py, rule, &mut inside) {
                    in_exterior = true;
                    break 'ext;
                }
            }
            if inside {
                in_exterior = true;
                break 'ext;
            }
        }
    }
    apply_periodic_holes_point(spatial, part, px, py, rule, in_exterior)
}

fn point_in_polar_part(
    spatial: &RegionSpatialIndex,
    part: &PreparedPart,
    px: f64,
    py: f64,
    opts: MaskOptions,
) -> bool {
    let in_exterior = match part.pole_mode {
        PoleMode::South if py == -90.0 => true,
        PoleMode::North if py == 90.0 => true,
        PoleMode::Both if py == -90.0 || py == 90.0 => true,
        _ => {
            let mut inside = spatial.polar_initial_inside_at_zero_plus(part, py, opts.edge_rule);
            let mut ux = px.rem_euclid(360.0);
            if ux == 0.0 {
                ux = 360.0;
            }
            for ring in spatial.part_rings(part) {
                if ring.is_hole {
                    continue;
                }
                for e in spatial.ring_edges(ring) {
                    if (e.x1 - e.x0).abs() >= 359.999 {
                        continue;
                    }
                    if opts.edge_rule != EdgeRule::Regionmask && py >= e.y_min && py <= e.y_max {
                        let cx_lo = e.x_min.rem_euclid(360.0);
                        let cx_hi = e.x_max.rem_euclid(360.0);
                        if e.y0 == e.y1 && py == e.y0 {
                            let dx = e.x_max - e.x_min;
                            let d_from_lo = (px - e.x_min).rem_euclid(360.0);
                            if d_from_lo <= dx || (cx_lo == cx_hi && ux == cx_lo) {
                                return true;
                            }
                        } else if e.y0 != e.y1
                            && ((e.y0 < py) != (e.y1 < py) || py == e.y0 || py == e.y1)
                        {
                            let mut cx = edge_x_at_y(e, py).rem_euclid(360.0);
                            if cx == 0.0 {
                                cx = 360.0;
                            }
                            if ux == cx {
                                return true;
                            }
                        }
                    }
                    if (e.y0 < py) != (e.y1 < py) {
                        let mut cx = edge_x_at_y(e, py).rem_euclid(360.0);
                        if cx == 0.0 {
                            cx = 360.0;
                        }
                        if ux <= cx {
                            inside = !inside;
                        }
                    }
                }
            }
            inside
        }
    };

    apply_periodic_holes_point(spatial, part, px, py, opts.edge_rule, in_exterior)
}

/// Computes static region priority ranks (`0` = highest priority).
pub(crate) fn compute_region_ranks(regions: &PreparedRegions, opts: MaskOptions) -> Vec<u32> {
    let n = regions.len();
    if n == 0 {
        return Vec::new();
    }
    if !opts.use_overlap_resolution {
        return (0..n as u32).collect();
    }
    let mut order: Vec<(f64, usize)> = regions
        .arena()
        .regions
        .iter()
        .enumerate()
        .map(|(i, rec)| (rec.bbox.area(), i))
        .collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut ranks = vec![0u32; n];
    for (rank, &(_, region_idx)) in order.iter().enumerate() {
        ranks[region_idx] = rank as u32;
    }
    ranks
}

/// Evaluates scanline hits for a single `part` on latitude row `y`, invoking `mark_col(col)`
/// for every matching column on `lon_axis`. Uses zero heap allocations inside the call.
#[allow(clippy::too_many_arguments)]
fn scanline_row_part<F: FnMut(usize)>(
    spatial: &RegionSpatialIndex,
    part: &PreparedPart,
    y: f64,
    lon_axis: &LonAxis<'_>,
    lon_min: f64,
    lon_max: f64,
    n_lon: usize,
    opts: MaskOptions,
    scratch: &mut ScanlineScratch,
    mut mark_col: F,
) {
    if y < part.bbox.min_lat || y > part.bbox.max_lat {
        return;
    }
    let rule = opts.edge_rule;
    scratch.crossings.clear();

    if part.pole_mode == PoleMode::None {
        if opts.wrap_lon && part.has_seam_crossing_hole {
            scratch.part_bits.resize(n_lon, 0);
            scratch.part_bits.fill(0);
            for ring in spatial.part_rings(part) {
                if ring.is_hole || y < ring.bbox.min_lat || y > ring.bbox.max_lat {
                    continue;
                }
                scratch.crossings.clear();
                for e in spatial.ring_edges(ring) {
                    if (e.y0 < y) != (e.y1 < y) {
                        scratch.crossings.push(edge_x_at_y(e, y));
                    }
                }
                scratch.crossings.sort_unstable_by(f64::total_cmp);
                let shifts = lon_wrap_shift_range(
                    ring.bbox.min_lon,
                    ring.bbox.max_lon,
                    lon_min,
                    lon_max,
                    true,
                );
                for k in shifts {
                    let delta = (k as f64) * 360.0;
                    for &[x_left, x_right] in scratch.crossings.as_chunks::<2>().0 {
                        lon_axis.fill_half_open(x_left + delta, x_right + delta, |c| {
                            scratch.part_bits[c] = 1;
                        });
                    }
                    if rule == EdgeRule::Inclusive {
                        for &x_int in &scratch.crossings {
                            let x = x_int + delta;
                            lon_axis.fill_closed(x, x, |c| scratch.part_bits[c] = 1);
                        }
                        for e in spatial.ring_edges(ring) {
                            if e.y0 == e.y1 && e.y0 == y {
                                lon_axis.fill_closed(e.x_min + delta, e.x_max + delta, |c| {
                                    scratch.part_bits[c] = 1;
                                });
                            } else if y == e.y0 || y == e.y1 {
                                let xv = if y == e.y0 { e.x0 } else { e.x1 } + delta;
                                lon_axis.fill_closed(xv, xv, |c| scratch.part_bits[c] = 1);
                            }
                        }
                    }
                }
            }
            apply_periodic_holes_scanline(
                spatial, part, y, lon_axis, lon_min, lon_max, rule, scratch,
            );
            for (c, &bit) in scratch.part_bits.iter().enumerate() {
                if bit != 0 {
                    mark_col(c);
                }
            }
            return;
        }

        let all_edges = spatial.all_edges();
        if let Some(ids) = spatial.slab_edge_ids_for_lat(part, y) {
            for &e_idx in ids {
                let e = &all_edges[e_idx as usize];
                if (e.y0 < y) != (e.y1 < y) {
                    scratch.crossings.push(edge_x_at_y(e, y));
                }
            }
        } else {
            for e in spatial.part_edges(part) {
                if (e.y0 < y) != (e.y1 < y) {
                    scratch.crossings.push(edge_x_at_y(e, y));
                }
            }
        }

        let shifts = lon_wrap_shift_range(
            part.bbox.min_lon,
            part.bbox.max_lon,
            lon_min,
            lon_max,
            opts.wrap_lon,
        );

        if !scratch.crossings.is_empty() {
            scratch.crossings.sort_unstable_by(f64::total_cmp);
            for k in shifts.clone() {
                let delta = (k as f64) * 360.0;
                for &[x_left, x_right] in scratch.crossings.as_chunks::<2>().0 {
                    lon_axis.fill_half_open(x_left + delta, x_right + delta, &mut mark_col);
                }
            }
        }

        if rule == EdgeRule::Inclusive {
            for k in shifts {
                let delta = (k as f64) * 360.0;
                for &x_int in &scratch.crossings {
                    let x = x_int + delta;
                    lon_axis.fill_closed(x, x, &mut mark_col);
                }
                if let Some(ids) = spatial.slab_edge_ids_for_lat(part, y) {
                    for &e_idx in ids {
                        let e = &all_edges[e_idx as usize];
                        if e.y0 == e.y1 && e.y0 == y {
                            lon_axis.fill_closed(e.x_min + delta, e.x_max + delta, &mut mark_col);
                        } else if y == e.y0 || y == e.y1 {
                            let xv = if y == e.y0 { e.x0 } else { e.x1 } + delta;
                            lon_axis.fill_closed(xv, xv, &mut mark_col);
                        }
                    }
                } else {
                    for e in spatial.part_edges(part) {
                        if e.y0 == e.y1 && e.y0 == y {
                            lon_axis.fill_closed(e.x_min + delta, e.x_max + delta, &mut mark_col);
                        } else if y == e.y0 || y == e.y1 {
                            let xv = if y == e.y0 { e.x0 } else { e.x1 } + delta;
                            lon_axis.fill_closed(xv, xv, &mut mark_col);
                        }
                    }
                }
            }
        }
        return;
    }

    // Polar cap handling (`PoleMode::{North, South, Both}`).
    let is_exact_pole = match part.pole_mode {
        PoleMode::South => y == -90.0,
        PoleMode::North => y == 90.0,
        PoleMode::Both => y == -90.0 || y == 90.0,
        PoleMode::None => false,
    };

    let has_holes = part.ring_len > 1;
    if !has_holes {
        if is_exact_pole {
            for c in 0..n_lon {
                mark_col(c);
            }
            return;
        }
        let initial_inside = spatial.polar_initial_inside_at_zero_plus(part, y, rule);
        for ring in spatial.part_rings(part) {
            if ring.is_hole {
                continue;
            }
            for e in spatial.ring_edges(ring) {
                if (e.x1 - e.x0).abs() >= 359.999 {
                    continue;
                }
                if (e.y0 < y) != (e.y1 < y) {
                    let mut cx = edge_x_at_y(e, y).rem_euclid(360.0);
                    if cx == 0.0 {
                        cx = 360.0;
                    }
                    scratch.crossings.push(cx);
                }
            }
        }
        scratch.crossings.sort_unstable_by(f64::total_cmp);

        if initial_inside && scratch.crossings.is_empty() {
            for c in 0..n_lon {
                mark_col(c);
            }
            return;
        }

        let shifts = lon_wrap_shift_range(0.0, 360.0, lon_min, lon_max, true);
        if !initial_inside {
            for k in shifts.clone() {
                let delta = (k as f64) * 360.0;
                for &[x_left, x_right] in scratch.crossings.as_chunks::<2>().0 {
                    lon_axis.fill_half_open(x_left + delta, x_right + delta, &mut mark_col);
                }
            }
        } else {
            let m = scratch.crossings.len();
            let first = scratch.crossings[0];
            let last = scratch.crossings[m - 1];
            for k in shifts.clone() {
                let delta = (k as f64) * 360.0;
                lon_axis.fill_half_open(delta, first + delta, &mut mark_col);
                for &[x_left, x_right] in scratch.crossings[1..(m - 1)].as_chunks::<2>().0 {
                    lon_axis.fill_half_open(x_left + delta, x_right + delta, &mut mark_col);
                }
                lon_axis.fill_half_open(last + delta, 360.0 + delta, &mut mark_col);
            }
        }

        if rule == EdgeRule::Inclusive {
            for k in shifts {
                let delta = (k as f64) * 360.0;
                for &cx in &scratch.crossings {
                    lon_axis.fill_closed(cx + delta, cx + delta, &mut mark_col);
                }
                for ring in spatial.part_rings(part) {
                    if ring.is_hole {
                        continue;
                    }
                    for e in spatial.ring_edges(ring) {
                        if e.y0 == e.y1 && e.y0 == y {
                            if (e.x1 - e.x0).abs() >= 359.999 {
                                for c in 0..n_lon {
                                    mark_col(c);
                                }
                                return;
                            }
                            let x0w = e.x_min.rem_euclid(360.0);
                            let x1w = x0w + (e.x_max - e.x_min);
                            lon_axis.fill_closed(x0w + delta, x1w + delta, &mut mark_col);
                        } else if (y == e.y0 || y == e.y1) && (e.x1 - e.x0).abs() < 359.999 {
                            let mut xv = (if y == e.y0 { e.x0 } else { e.x1 }).rem_euclid(360.0);
                            if xv == 0.0 {
                                xv = 360.0;
                            }
                            lon_axis.fill_closed(xv + delta, xv + delta, &mut mark_col);
                        }
                    }
                }
            }
        }
        return;
    }

    // Polar cap WITH holes: compose exterior + holes in reusable `scratch.part_bits`.
    scratch.part_bits.resize(n_lon, 0);
    scratch.part_bits.fill(0);
    if is_exact_pole {
        scratch.part_bits.fill(1);
    } else {
        let initial_inside = spatial.polar_initial_inside_at_zero_plus(part, y, rule);
        for ring in spatial.part_rings(part) {
            if ring.is_hole {
                continue;
            }
            for e in spatial.ring_edges(ring) {
                if (e.x1 - e.x0).abs() >= 359.999 {
                    continue;
                }
                if (e.y0 < y) != (e.y1 < y) {
                    let mut cx = edge_x_at_y(e, y).rem_euclid(360.0);
                    if cx == 0.0 {
                        cx = 360.0;
                    }
                    scratch.crossings.push(cx);
                }
            }
        }
        scratch.crossings.sort_unstable_by(f64::total_cmp);
        let shifts = lon_wrap_shift_range(0.0, 360.0, lon_min, lon_max, true);
        if initial_inside && scratch.crossings.is_empty() {
            scratch.part_bits.fill(1);
        } else if !initial_inside {
            for k in shifts {
                let delta = (k as f64) * 360.0;
                for &[x_left, x_right] in scratch.crossings.as_chunks::<2>().0 {
                    lon_axis.fill_half_open(x_left + delta, x_right + delta, |c| {
                        scratch.part_bits[c] = 1;
                    });
                }
            }
        } else {
            let m = scratch.crossings.len();
            let first = scratch.crossings[0];
            let last = scratch.crossings[m - 1];
            for k in shifts {
                let delta = (k as f64) * 360.0;
                lon_axis.fill_half_open(delta, first + delta, |c| {
                    scratch.part_bits[c] = 1;
                });
                for &[x_left, x_right] in scratch.crossings[1..(m - 1)].as_chunks::<2>().0 {
                    lon_axis.fill_half_open(x_left + delta, x_right + delta, |c| {
                        scratch.part_bits[c] = 1;
                    });
                }
                lon_axis.fill_half_open(last + delta, 360.0 + delta, |c| {
                    scratch.part_bits[c] = 1;
                });
            }
        }
    }

    apply_periodic_holes_scanline(spatial, part, y, lon_axis, lon_min, lon_max, rule, scratch);

    for (c, &bit) in scratch.part_bits.iter().enumerate() {
        if bit != 0 {
            mark_col(c);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_periodic_holes_scanline(
    spatial: &RegionSpatialIndex,
    part: &PreparedPart,
    y: f64,
    lon_axis: &LonAxis<'_>,
    lon_min: f64,
    lon_max: f64,
    rule: EdgeRule,
    scratch: &mut ScanlineScratch,
) {
    for ring in spatial.part_rings(part) {
        if !ring.is_hole || y < ring.bbox.min_lat || y > ring.bbox.max_lat {
            continue;
        }
        scratch.hole_crossings.clear();
        for e in spatial.ring_edges(ring) {
            if (e.y0 < y) != (e.y1 < y) {
                scratch.hole_crossings.push(edge_x_at_y(e, y));
            }
        }
        scratch.hole_crossings.sort_unstable_by(f64::total_cmp);
        let shifts =
            lon_wrap_shift_range(ring.bbox.min_lon, ring.bbox.max_lon, lon_min, lon_max, true);
        for k in shifts {
            let delta = (k as f64) * 360.0;
            for &[x_left, x_right] in scratch.hole_crossings.as_chunks::<2>().0 {
                lon_axis.fill_half_open(x_left + delta, x_right + delta, |c| {
                    scratch.part_bits[c] = 0;
                });
            }
            if rule == EdgeRule::Inclusive {
                for &x_int in &scratch.hole_crossings {
                    let x = x_int + delta;
                    lon_axis.fill_closed(x, x, |c| scratch.part_bits[c] = 1);
                }
                for e in spatial.ring_edges(ring) {
                    if e.y0 == e.y1 && e.y0 == y {
                        lon_axis.fill_closed(e.x_min + delta, e.x_max + delta, |c| {
                            scratch.part_bits[c] = 1;
                        });
                    } else if y == e.y0 || y == e.y1 {
                        let xv = if y == e.y0 { e.x0 } else { e.x1 } + delta;
                        lon_axis.fill_closed(xv, xv, |c| scratch.part_bits[c] = 1);
                    }
                }
            }
        }
    }
}

/// Marks cells touched by any edge of `part` for `EdgeRule::AllTouched` on a rectilinear grid.
#[allow(clippy::too_many_arguments)]
fn mark_all_touched_part_edges<F: FnMut(usize, usize)>(
    spatial: &RegionSpatialIndex,
    part: &PreparedPart,
    lon_edges: &[(f64, f64)],
    lat_edges: &[(f64, f64)],
    lon_asc: bool,
    lat_asc: bool,
    grid_lon_min: f64,
    grid_lon_max: f64,
    opts: MaskOptions,
    mut mark_cell: F,
) {
    let wrap = opts.wrap_lon || part.pole_mode != PoleMode::None;
    let shifts = lon_wrap_shift_range(
        part.bbox.min_lon,
        part.bbox.max_lon,
        grid_lon_min,
        grid_lon_max,
        wrap,
    );

    for e in spatial.part_edges(part) {
        if part.pole_mode != PoleMode::None && (e.x1 - e.x0).abs() >= 359.999 {
            continue;
        }
        let (r0, r1) = overlapping_cell_range(lat_edges, e.y_min, e.y_max, lat_asc);
        if r0 >= r1 {
            continue;
        }
        for k in shifts.clone() {
            let delta = (k as f64) * 360.0;
            let ex0 = e.x0 + delta;
            let ex1 = e.x1 + delta;
            let (ex_min, ex_max) = if ex0 <= ex1 { (ex0, ex1) } else { (ex1, ex0) };
            let (c0, c1) = overlapping_cell_range(lon_edges, ex_min, ex_max, lon_asc);
            if c0 >= c1 {
                continue;
            }
            for (r, &(cy0, cy1)) in lat_edges.iter().enumerate().take(r1).skip(r0) {
                for (c, &(cx0, cx1)) in lon_edges.iter().enumerate().take(c1).skip(c0) {
                    if segment_intersects_aabb(ex0, e.y0, ex1, e.y1, cx0, cy0, cx1, cy1) {
                        mark_cell(r, c);
                    }
                }
            }
        }
    }
}

/// Finds half-open index range `start..end` of monotonic cell `(min, max)` bounds overlapping `[q_min, q_max]`.
#[inline]
pub(crate) fn overlapping_cell_range(
    cell_bounds: &[(f64, f64)],
    q_min: f64,
    q_max: f64,
    ascending: bool,
) -> (usize, usize) {
    if cell_bounds.is_empty() || q_min > q_max {
        return (0, 0);
    }
    if ascending {
        let start = cell_bounds.partition_point(|&(_, hi)| hi < q_min);
        let end = cell_bounds.partition_point(|&(lo, _)| lo <= q_max);
        if start >= end {
            (0, 0)
        } else {
            (start, end)
        }
    } else {
        let start = cell_bounds.partition_point(|&(lo, _)| lo > q_max);
        let end = cell_bounds.partition_point(|&(_, hi)| hi >= q_min);
        if start >= end {
            (0, 0)
        } else {
            (start, end)
        }
    }
}

/// Rasterizes a 2D `i32` region-index mask (`-1` outside all regions) over 1D rectilinear `lon`/`lat`.
pub fn mask_rectilinear_i32(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
) -> Result<Vec<i32>, CoreError> {
    let total = lat
        .len()
        .checked_mul(lon.len())
        .ok_or_else(|| CoreError::InvalidGrid("grid size overflow".to_string()))?;
    let mut out = vec![-1i32; total];
    mask_rectilinear_i32_into(regions, lon, lat, opts, &mut out)?;
    Ok(out)
}

/// Rasterizes a 2D `i32` region-index mask (`-1` outside all regions) directly into caller `out`.
pub fn mask_rectilinear_i32_into(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
    out: &mut [i32],
) -> Result<(), CoreError> {
    let n_lat = lat.len();
    let n_lon = lon.len();
    let total = n_lat
        .checked_mul(n_lon)
        .ok_or_else(|| CoreError::InvalidGrid("grid size overflow".to_string()))?;
    if out.len() != total {
        return Err(CoreError::InvalidGrid(format!(
            "output slice length ({}) does not match n_lat * n_lon ({})",
            out.len(),
            total
        )));
    }
    let (lon_min, lon_max, lon_asc, lon_desc) = inspect_1d_coords(lon)?;
    let (_, _, _, _) = inspect_1d_coords(lat)?;

    if total == 0 {
        return Ok(());
    }
    out.fill(-1);
    if regions.is_empty() {
        return Ok(());
    }

    let lon_axis = LonAxis::new(lon, lon_asc, lon_desc);
    let spatial = regions.spatial_index();
    let ranks = compute_region_ranks(regions, opts);

    let eval_row = |row_idx: usize,
                    row_out: &mut [i32],
                    scratch: &mut ScanlineScratch,
                    best_rank: &mut Vec<u32>| {
        let y = lat[row_idx];
        spatial.query_candidates_into(
            lon_min,
            y,
            lon_max,
            y,
            opts.wrap_lon,
            &mut scratch.candidates,
        );
        if scratch.candidates.is_empty() {
            return;
        }
        best_rank.resize(n_lon, u32::MAX);
        best_rank.fill(u32::MAX);

        for idx in 0..scratch.candidates.len() {
            let p_idx = scratch.candidates[idx] as usize;
            let part = &spatial.parts()[p_idx];
            let reg_idx = part.region_idx as usize;
            let rank = ranks[reg_idx];
            let reg_i32 = part.region_idx as i32;
            scanline_row_part(
                spatial,
                part,
                y,
                &lon_axis,
                lon_min,
                lon_max,
                n_lon,
                opts,
                scratch,
                |c| {
                    if rank < best_rank[c] {
                        best_rank[c] = rank;
                        row_out[c] = reg_i32;
                    }
                },
            );
        }
    };

    if opts.edge_rule == EdgeRule::AllTouched {
        // Need monotonic bounds for AllTouched edge-cell intersection.
        let lon_edges = infer_cell_edges(lon, None)?;
        let lat_edges = infer_lat_edges(lat)?;
        let lat_asc = n_lat < 2 || lat[1] > lat[0];

        // Pass 1: interior scanline.
        let mut best_ranks = vec![u32::MAX; total];
        let mut scratch = ScanlineScratch::default();
        for (row_idx, (row_out, row_rank)) in out
            .chunks_exact_mut(n_lon)
            .zip(best_ranks.chunks_exact_mut(n_lon))
            .enumerate()
        {
            let y = lat[row_idx];
            spatial.query_candidates_into(
                lon_min,
                y,
                lon_max,
                y,
                opts.wrap_lon,
                &mut scratch.candidates,
            );
            for idx in 0..scratch.candidates.len() {
                let p_idx = scratch.candidates[idx] as usize;
                let part = &spatial.parts()[p_idx];
                let rank = ranks[part.region_idx as usize];
                let reg_i32 = part.region_idx as i32;
                scanline_row_part(
                    spatial,
                    part,
                    y,
                    &lon_axis,
                    lon_min,
                    lon_max,
                    n_lon,
                    opts,
                    &mut scratch,
                    |c| {
                        if rank < row_rank[c] {
                            row_rank[c] = rank;
                            row_out[c] = reg_i32;
                        }
                    },
                );
            }
        }
        // Pass 2: boundary cell edges.
        for part in spatial.parts() {
            let rank = ranks[part.region_idx as usize];
            let reg_i32 = part.region_idx as i32;
            mark_all_touched_part_edges(
                spatial,
                part,
                &lon_edges,
                &lat_edges,
                lon_asc,
                lat_asc,
                lon_min,
                lon_max,
                opts,
                |r, c| {
                    let idx = r * n_lon + c;
                    if rank < best_ranks[idx] {
                        best_ranks[idx] = rank;
                        out[idx] = reg_i32;
                    }
                },
            );
        }
        return Ok(());
    }

    if should_parallelize_work(n_lat, total, opts) {
        out.par_chunks_exact_mut(n_lon).enumerate().for_each_init(
            || (ScanlineScratch::default(), Vec::new()),
            |(scratch, best_rank), (row_idx, row_out)| {
                eval_row(row_idx, row_out, scratch, best_rank);
            },
        );
    } else {
        let mut scratch = ScanlineScratch::default();
        let mut best_rank = Vec::new();
        for (row_idx, row_out) in out.chunks_exact_mut(n_lon).enumerate() {
            eval_row(row_idx, row_out, &mut scratch, &mut best_rank);
        }
    }

    Ok(())
}

/// Rasterizes a dense 3D `(region, lat, lon)` boolean (`0`/`1` `u8`) mask over 1D rectilinear `lon`/`lat`.
pub fn mask_rectilinear_3d_bool(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
) -> Result<Vec<u8>, CoreError> {
    let plane = lat
        .len()
        .checked_mul(lon.len())
        .ok_or_else(|| CoreError::InvalidGrid("grid plane size overflow".to_string()))?;
    let total = regions
        .len()
        .checked_mul(plane)
        .ok_or_else(|| CoreError::InvalidGrid("3D mask size overflow".to_string()))?;
    let mut out = vec![0u8; total];
    mask_rectilinear_3d_bool_into(regions, lon, lat, opts, &mut out)?;
    Ok(out)
}

/// Returns `true` if any polygon part of `reg_idx` may intersect the axis-aligned grid box
/// `[grid_lon_min, grid_lon_max] × [grid_lat_min, grid_lat_max]`, accounting for `wrap_lon`
/// and polar-cap topology.
#[inline]
pub(crate) fn region_may_intersect_grid(
    regions: &PreparedRegions,
    reg_idx: usize,
    grid_lon_min: f64,
    grid_lon_max: f64,
    grid_lat_min: f64,
    grid_lat_max: f64,
    wrap_lon: bool,
) -> bool {
    let rec = &regions.arena().regions[reg_idx];
    let p_start = rec.part_start as usize;
    let p_end = p_start + rec.part_count as usize;
    let parts = regions.spatial_index().parts();
    for part in &parts[p_start..p_end] {
        if part.bbox.max_lat < grid_lat_min || part.bbox.min_lat > grid_lat_max {
            continue;
        }
        if part.pole_mode != PoleMode::None {
            return true;
        }
        if !lon_wrap_shift_range(
            part.bbox.min_lon,
            part.bbox.max_lon,
            grid_lon_min,
            grid_lon_max,
            wrap_lon,
        )
        .is_empty()
        {
            return true;
        }
    }
    false
}

/// Zeroes a single plane buffer in parallel via `par_chunks_mut` when large enough,
/// avoiding single-threaded full-buffer `fill(0)`.
#[inline]
fn zero_slice_u8(buf: &mut [u8], chunk_hint: usize, parallel: bool) {
    if parallel && buf.len() >= PAR_WORK_THRESHOLD && rayon::current_num_threads() > 1 {
        let chunk = chunk_hint.max(4096);
        buf.par_chunks_mut(chunk).for_each(|c| c.fill(0));
    } else {
        buf.fill(0);
    }
}

/// Rasterizes a dense 3D `(region, lat, lon)` boolean (`0`/`1` `u8`) mask directly into caller `out`.
pub fn mask_rectilinear_3d_bool_into(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
    out: &mut [u8],
) -> Result<(), CoreError> {
    mask_rectilinear_3d_bool_planes_into(regions, lon, lat, opts, None, out)
}

/// Rasterizes only the specified `active_indices` regions directly into caller-allocated `out`
/// of shape `(active_indices.len(), n_lat, n_lon)` (`0`/`1` `u8`), with zero intermediate plane
/// allocations.
pub fn mask_rectilinear_3d_bool_subset_into(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
    active_indices: &[usize],
    out: &mut [u8],
) -> Result<(), CoreError> {
    mask_rectilinear_3d_bool_planes_into(regions, lon, lat, opts, Some(active_indices), out)
}

fn mask_rectilinear_3d_bool_planes_into(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
    subset: Option<&[usize]>,
    out: &mut [u8],
) -> Result<(), CoreError> {
    let n_total_regions = regions.len();
    if let Some(indices) = subset {
        for &r in indices {
            if r >= n_total_regions {
                return Err(CoreError::InvalidGrid(format!(
                    "region index {r} out of bounds for {n_total_regions} regions"
                )));
            }
        }
    }
    let out_regions = subset.map_or(n_total_regions, |s| s.len());
    let n_lat = lat.len();
    let n_lon = lon.len();
    let plane = n_lat
        .checked_mul(n_lon)
        .ok_or_else(|| CoreError::InvalidGrid("grid plane size overflow".to_string()))?;
    let total = out_regions
        .checked_mul(plane)
        .ok_or_else(|| CoreError::InvalidGrid("3D mask size overflow".to_string()))?;
    if out.len() != total {
        return Err(CoreError::InvalidGrid(format!(
            "output slice length ({}) does not match out_regions * n_lat * n_lon ({})",
            out.len(),
            total
        )));
    }

    let (lon_min, lon_max, lon_asc, lon_desc) = inspect_1d_coords(lon)?;
    let (lat_min, lat_max, _, _) = inspect_1d_coords(lat)?;

    if total == 0 {
        return Ok(());
    }

    let lon_axis = LonAxis::new(lon, lon_asc, lon_desc);
    let spatial = regions.spatial_index();
    let arena = regions.arena();
    let region_at = |plane_idx: usize| -> usize { subset.map_or(plane_idx, |s| s[plane_idx]) };

    if opts.edge_rule == EdgeRule::AllTouched {
        let lon_edges = infer_cell_edges(lon, None)?;
        let lat_edges = infer_lat_edges(lat)?;
        let lat_asc = n_lat < 2 || lat[1] > lat[0];

        let fill_region = |reg_idx: usize, plane_out: &mut [u8], scratch: &mut ScanlineScratch| {
            let rec = &arena.regions[reg_idx];
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            for p_idx in p_start..p_end {
                let part = &spatial.parts()[p_idx];
                for (row_idx, row_out) in plane_out.chunks_exact_mut(n_lon).enumerate() {
                    let y = lat[row_idx];
                    scanline_row_part(
                        spatial,
                        part,
                        y,
                        &lon_axis,
                        lon_min,
                        lon_max,
                        n_lon,
                        opts,
                        scratch,
                        |c| row_out[c] = 1,
                    );
                }
                mark_all_touched_part_edges(
                    spatial,
                    part,
                    &lon_edges,
                    &lat_edges,
                    lon_asc,
                    lat_asc,
                    lon_min,
                    lon_max,
                    opts,
                    |r, c| plane_out[r * n_lon + c] = 1,
                );
            }
        };

        if opts.parallel && out_regions >= 4 && should_parallelize(out_regions * n_lat, opts) {
            out.par_chunks_exact_mut(plane).enumerate().for_each_init(
                ScanlineScratch::default,
                |scratch, (plane_idx, plane_out)| {
                    plane_out.fill(0);
                    fill_region(region_at(plane_idx), plane_out, scratch);
                },
            );
        } else {
            let mut scratch = ScanlineScratch::default();
            for (plane_idx, plane_out) in out.chunks_exact_mut(plane).enumerate() {
                zero_slice_u8(plane_out, n_lon, opts.parallel);
                fill_region(region_at(plane_idx), plane_out, &mut scratch);
            }
        }
        return Ok(());
    }

    if opts.parallel && out_regions >= 8 {
        out.par_chunks_exact_mut(plane).enumerate().for_each_init(
            ScanlineScratch::default,
            |scratch, (plane_idx, plane_out)| {
                let reg_idx = region_at(plane_idx);
                plane_out.fill(0);
                if !region_may_intersect_grid(
                    regions,
                    reg_idx,
                    lon_min,
                    lon_max,
                    lat_min,
                    lat_max,
                    opts.wrap_lon,
                ) {
                    return;
                }
                let rec = &arena.regions[reg_idx];
                let p_start = rec.part_start as usize;
                let p_end = p_start + rec.part_count as usize;
                for p_idx in p_start..p_end {
                    let part = &spatial.parts()[p_idx];
                    for (row_idx, row_out) in plane_out.chunks_exact_mut(n_lon).enumerate() {
                        let y = lat[row_idx];
                        if y < part.bbox.min_lat || y > part.bbox.max_lat {
                            continue;
                        }
                        scanline_row_part(
                            spatial,
                            part,
                            y,
                            &lon_axis,
                            lon_min,
                            lon_max,
                            n_lon,
                            opts,
                            scratch,
                            |c| row_out[c] = 1,
                        );
                    }
                }
            },
        );
    } else if should_parallelize_work(n_lat, plane, opts) {
        for (plane_idx, plane_out) in out.chunks_exact_mut(plane).enumerate() {
            let reg_idx = region_at(plane_idx);
            if !region_may_intersect_grid(
                regions,
                reg_idx,
                lon_min,
                lon_max,
                lat_min,
                lat_max,
                opts.wrap_lon,
            ) {
                zero_slice_u8(plane_out, n_lon, true);
                continue;
            }
            let rec = &arena.regions[reg_idx];
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            plane_out
                .par_chunks_exact_mut(n_lon)
                .enumerate()
                .for_each_init(ScanlineScratch::default, |scratch, (row_idx, row_out)| {
                    row_out.fill(0);
                    let y = lat[row_idx];
                    for p_idx in p_start..p_end {
                        let part = &spatial.parts()[p_idx];
                        if y < part.bbox.min_lat || y > part.bbox.max_lat {
                            continue;
                        }
                        scanline_row_part(
                            spatial,
                            part,
                            y,
                            &lon_axis,
                            lon_min,
                            lon_max,
                            n_lon,
                            opts,
                            scratch,
                            |c| row_out[c] = 1,
                        );
                    }
                });
        }
    } else {
        let mut scratch = ScanlineScratch::default();
        for (plane_idx, plane_out) in out.chunks_exact_mut(plane).enumerate() {
            let reg_idx = region_at(plane_idx);
            plane_out.fill(0);
            if !region_may_intersect_grid(
                regions,
                reg_idx,
                lon_min,
                lon_max,
                lat_min,
                lat_max,
                opts.wrap_lon,
            ) {
                continue;
            }
            let rec = &arena.regions[reg_idx];
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            for p_idx in p_start..p_end {
                let part = &spatial.parts()[p_idx];
                for (row_idx, row_out) in plane_out.chunks_exact_mut(n_lon).enumerate() {
                    let y = lat[row_idx];
                    if y < part.bbox.min_lat || y > part.bbox.max_lat {
                        continue;
                    }
                    scanline_row_part(
                        spatial,
                        part,
                        y,
                        &lon_axis,
                        lon_min,
                        lon_max,
                        n_lon,
                        opts,
                        &mut scratch,
                        |c| row_out[c] = 1,
                    );
                }
            }
        }
    }

    Ok(())
}

struct AllTouchedGrid {
    lon_edges: Vec<(f64, f64)>,
    lat_edges: Vec<(f64, f64)>,
    lon_asc: bool,
    lat_asc: bool,
}

#[allow(clippy::too_many_arguments)]
fn scanline_row_part_hits_any(
    spatial: &RegionSpatialIndex,
    part: &PreparedPart,
    y: f64,
    lon_axis: &LonAxis<'_>,
    lon_min: f64,
    lon_max: f64,
    n_lon: usize,
    opts: MaskOptions,
    scratch: &mut ScanlineScratch,
) -> bool {
    if y < part.bbox.min_lat || y > part.bbox.max_lat {
        return false;
    }
    if part.pole_mode == PoleMode::None && part.ring_len <= 1 {
        let rule = opts.edge_rule;
        scratch.crossings.clear();
        let all_edges = spatial.all_edges();
        if let Some(ids) = spatial.slab_edge_ids_for_lat(part, y) {
            for &e_idx in ids {
                let e = &all_edges[e_idx as usize];
                if (e.y0 < y) != (e.y1 < y) {
                    scratch.crossings.push(edge_x_at_y(e, y));
                }
            }
        } else {
            for e in spatial.part_edges(part) {
                if (e.y0 < y) != (e.y1 < y) {
                    scratch.crossings.push(edge_x_at_y(e, y));
                }
            }
        }
        let shifts = lon_wrap_shift_range(
            part.bbox.min_lon,
            part.bbox.max_lon,
            lon_min,
            lon_max,
            opts.wrap_lon,
        );
        if !scratch.crossings.is_empty() {
            scratch.crossings.sort_unstable_by(f64::total_cmp);
            for k in shifts.clone() {
                let delta = (k as f64) * 360.0;
                for &[x_left, x_right] in scratch.crossings.as_chunks::<2>().0 {
                    if lon_axis.has_half_open(x_left + delta, x_right + delta) {
                        return true;
                    }
                }
            }
        }
        if rule == EdgeRule::Inclusive {
            for k in shifts {
                let delta = (k as f64) * 360.0;
                for &x_int in &scratch.crossings {
                    let x = x_int + delta;
                    if lon_axis.has_closed(x, x) {
                        return true;
                    }
                }
                if let Some(ids) = spatial.slab_edge_ids_for_lat(part, y) {
                    for &e_idx in ids {
                        let e = &all_edges[e_idx as usize];
                        if e.y0 == e.y1 && e.y0 == y {
                            if lon_axis.has_closed(e.x_min + delta, e.x_max + delta) {
                                return true;
                            }
                        } else if y == e.y0 || y == e.y1 {
                            let xv = if y == e.y0 { e.x0 } else { e.x1 } + delta;
                            if lon_axis.has_closed(xv, xv) {
                                return true;
                            }
                        }
                    }
                } else {
                    for e in spatial.part_edges(part) {
                        if e.y0 == e.y1 && e.y0 == y {
                            if lon_axis.has_closed(e.x_min + delta, e.x_max + delta) {
                                return true;
                            }
                        } else if y == e.y0 || y == e.y1 {
                            let xv = if y == e.y0 { e.x0 } else { e.x1 } + delta;
                            if lon_axis.has_closed(xv, xv) {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        return false;
    }

    let mut hit = false;
    scanline_row_part(
        spatial,
        part,
        y,
        lon_axis,
        lon_min,
        lon_max,
        n_lon,
        opts,
        scratch,
        |_| hit = true,
    );
    hit
}

#[allow(clippy::too_many_arguments)]
fn all_touched_part_hits_any(
    spatial: &RegionSpatialIndex,
    part: &PreparedPart,
    at: &AllTouchedGrid,
    grid_lon_min: f64,
    grid_lon_max: f64,
    opts: MaskOptions,
) -> bool {
    let wrap = opts.wrap_lon || part.pole_mode != PoleMode::None;
    let shifts = lon_wrap_shift_range(
        part.bbox.min_lon,
        part.bbox.max_lon,
        grid_lon_min,
        grid_lon_max,
        wrap,
    );
    for e in spatial.part_edges(part) {
        if part.pole_mode != PoleMode::None && (e.x1 - e.x0).abs() >= 359.999 {
            continue;
        }
        let (r0, r1) = overlapping_cell_range(&at.lat_edges, e.y_min, e.y_max, at.lat_asc);
        if r0 >= r1 {
            continue;
        }
        for k in shifts.clone() {
            let delta = (k as f64) * 360.0;
            let ex0 = e.x0 + delta;
            let ex1 = e.x1 + delta;
            let (ex_min, ex_max) = if ex0 <= ex1 { (ex0, ex1) } else { (ex1, ex0) };
            let (c0, c1) = overlapping_cell_range(&at.lon_edges, ex_min, ex_max, at.lon_asc);
            if c0 >= c1 {
                continue;
            }
            for &(cy0, cy1) in &at.lat_edges[r0..r1] {
                for &(cx0, cx1) in &at.lon_edges[c0..c1] {
                    if segment_intersects_aabb(ex0, e.y0, ex1, e.y1, cx0, cy0, cx1, cy1) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

#[inline]
fn lat_row_range_for_part(
    lat: &[f64],
    lat_asc: bool,
    lat_desc: bool,
    min_lat: f64,
    max_lat: f64,
) -> (usize, usize) {
    if lat_asc {
        let lo = lat.partition_point(|&y| y < min_lat);
        let hi = lat.partition_point(|&y| y <= max_lat);
        (lo, hi)
    } else if lat_desc {
        let lo = lat.partition_point(|&y| y > max_lat);
        let hi = lat.partition_point(|&y| y >= min_lat);
        (lo, hi)
    } else {
        (0, lat.len())
    }
}

/// Fast early-exit detection of active (non-empty) region indices over a 1D rectilinear
/// `(lon, lat)` grid with zero dense-plane allocation.
pub fn active_rectilinear_regions(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
) -> Result<Vec<usize>, CoreError> {
    let n_regions = regions.len();
    let n_lat = lat.len();
    let n_lon = lon.len();
    let plane = n_lat
        .checked_mul(n_lon)
        .ok_or_else(|| CoreError::InvalidGrid("grid plane size overflow".to_string()))?;
    let (lon_min, lon_max, lon_asc, lon_desc) = inspect_1d_coords(lon)?;
    let (lat_min, lat_max, lat_asc, lat_desc) = inspect_1d_coords(lat)?;

    let all_touched = if opts.edge_rule == EdgeRule::AllTouched {
        let lon_edges = infer_cell_edges(lon, None)?;
        let lat_edges = infer_lat_edges(lat)?;
        Some(AllTouchedGrid {
            lon_edges,
            lat_edges,
            lon_asc,
            lat_asc,
        })
    } else {
        None
    };

    if n_regions == 0 || plane == 0 {
        return Ok(Vec::new());
    }

    let (q_lon_min, q_lon_max, q_lat_min, q_lat_max) = if let Some(ref at) = all_touched {
        let (x0, x1) = if at.lon_asc {
            (at.lon_edges[0].0, at.lon_edges[n_lon - 1].1)
        } else {
            (at.lon_edges[n_lon - 1].0, at.lon_edges[0].1)
        };
        let (y0, y1) = if at.lat_asc {
            (at.lat_edges[0].0, at.lat_edges[n_lat - 1].1)
        } else {
            (at.lat_edges[n_lat - 1].0, at.lat_edges[0].1)
        };
        (x0, x1, y0, y1)
    } else {
        (lon_min, lon_max, lat_min, lat_max)
    };

    let candidate_regions: Vec<usize> = (0..n_regions)
        .filter(|&r| {
            region_may_intersect_grid(
                regions,
                r,
                q_lon_min,
                q_lon_max,
                q_lat_min,
                q_lat_max,
                opts.wrap_lon,
            )
        })
        .collect();
    if candidate_regions.is_empty() {
        return Ok(Vec::new());
    }

    let lon_axis = LonAxis::new(lon, lon_asc, lon_desc);
    let spatial = regions.spatial_index();
    let arena = regions.arena();

    let is_region_active = |reg_idx: usize, scratch: &mut ScanlineScratch| -> bool {
        let rec = &arena.regions[reg_idx];
        let p_start = rec.part_start as usize;
        let p_end = p_start + rec.part_count as usize;
        for p_idx in p_start..p_end {
            let part = &spatial.parts()[p_idx];
            let (r_lo, r_hi) = lat_row_range_for_part(
                lat,
                lat_asc,
                lat_desc,
                part.bbox.min_lat,
                part.bbox.max_lat,
            );
            if r_lo < r_hi {
                let mid = r_lo + (r_hi - r_lo) / 2;
                if scanline_row_part_hits_any(
                    spatial, part, lat[mid], &lon_axis, lon_min, lon_max, n_lon, opts, scratch,
                ) {
                    return true;
                }
                for (row_idx, &y) in lat.iter().enumerate().take(r_hi).skip(r_lo) {
                    if row_idx == mid {
                        continue;
                    }
                    if scanline_row_part_hits_any(
                        spatial, part, y, &lon_axis, lon_min, lon_max, n_lon, opts, scratch,
                    ) {
                        return true;
                    }
                }
            }
            if let Some(ref at) = all_touched {
                if all_touched_part_hits_any(spatial, part, at, lon_min, lon_max, opts) {
                    return true;
                }
            }
        }
        false
    };

    if opts.parallel && candidate_regions.len() >= 8 {
        Ok(candidate_regions
            .par_iter()
            .map_init(ScanlineScratch::default, |scratch, &reg_idx| {
                if is_region_active(reg_idx, scratch) {
                    Some(reg_idx)
                } else {
                    None
                }
            })
            .flatten()
            .collect())
    } else {
        let mut scratch = ScanlineScratch::default();
        Ok(candidate_regions
            .into_iter()
            .filter(|&reg_idx| is_region_active(reg_idx, &mut scratch))
            .collect())
    }
}

/// Rasterizes only active (non-empty) regions over 1D rectilinear `lon`/`lat` (`drop=True` native fast-path),
/// returning `(active_region_indices, packed_planes)` without allocating dense planes for empty regions.
pub fn mask_rectilinear_3d_bool_active(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
) -> Result<(Vec<usize>, Vec<u8>), CoreError> {
    let active = active_rectilinear_regions(regions, lon, lat, opts)?;
    if active.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let plane = lat
        .len()
        .checked_mul(lon.len())
        .ok_or_else(|| CoreError::InvalidGrid("grid plane size overflow".to_string()))?;
    let total = active
        .len()
        .checked_mul(plane)
        .ok_or_else(|| CoreError::InvalidGrid("3D active mask size overflow".to_string()))?;
    let mut out = vec![0u8; total];
    mask_rectilinear_3d_bool_subset_into(regions, lon, lat, opts, &active, &mut out)?;
    Ok((active, out))
}

/// Rasterizes packed 1-bit `(ceil(out_regions / 8), n_lat, n_lon)` bitfields directly into `out`
/// (`LSB-first` per byte) without allocating intermediate dense `bool` planes.
pub fn mask_rectilinear_3d_bitpacked_subset_into(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
    subset: Option<&[usize]>,
    out: &mut [u8],
) -> Result<(), CoreError> {
    let n_total_regions = regions.len();
    if let Some(indices) = subset {
        for &r in indices {
            if r >= n_total_regions {
                return Err(CoreError::InvalidGrid(format!(
                    "region index {r} out of bounds for {n_total_regions} regions"
                )));
            }
        }
    }
    let out_regions = subset.map_or(n_total_regions, |s| s.len());
    let n_bytes = out_regions.div_ceil(8);
    let n_lat = lat.len();
    let n_lon = lon.len();
    let plane = n_lat
        .checked_mul(n_lon)
        .ok_or_else(|| CoreError::InvalidGrid("grid plane size overflow".to_string()))?;
    let total = n_bytes
        .checked_mul(plane)
        .ok_or_else(|| CoreError::InvalidGrid("bitpacked 3D mask size overflow".to_string()))?;
    if out.len() != total {
        return Err(CoreError::InvalidGrid(format!(
            "output slice length ({}) does not match n_bytes * plane ({total})",
            out.len()
        )));
    }

    let (lon_min, lon_max, lon_asc, lon_desc) = inspect_1d_coords(lon)?;
    let (lat_min, lat_max, _, _) = inspect_1d_coords(lat)?;
    if total == 0 {
        return Ok(());
    }

    out.fill(0);
    let lon_axis = LonAxis::new(lon, lon_asc, lon_desc);
    let spatial = regions.spatial_index();
    let arena = regions.arena();
    let region_at = |pos: usize| -> usize { subset.map_or(pos, |s| s[pos]) };

    if opts.edge_rule == EdgeRule::AllTouched {
        let lon_edges = infer_cell_edges(lon, None)?;
        let lat_edges = infer_lat_edges(lat)?;
        let lat_asc = n_lat < 2 || lat[1] > lat[0];

        let fill_byte_plane =
            |byte_idx: usize, byte_plane: &mut [u8], scratch: &mut ScanlineScratch| {
                let pos_start = byte_idx * 8;
                let pos_end = (pos_start + 8).min(out_regions);
                for pos in pos_start..pos_end {
                    let reg_idx = region_at(pos);
                    let bit_mask = 1u8 << (pos & 7);
                    if !region_may_intersect_grid(
                        regions,
                        reg_idx,
                        lon_min,
                        lon_max,
                        lat_min,
                        lat_max,
                        opts.wrap_lon,
                    ) {
                        continue;
                    }
                    let rec = &arena.regions[reg_idx];
                    let p_start = rec.part_start as usize;
                    let p_end = p_start + rec.part_count as usize;
                    for p_idx in p_start..p_end {
                        let part = &spatial.parts()[p_idx];
                        for (row_idx, row_out) in byte_plane.chunks_exact_mut(n_lon).enumerate() {
                            let y = lat[row_idx];
                            scanline_row_part(
                                spatial,
                                part,
                                y,
                                &lon_axis,
                                lon_min,
                                lon_max,
                                n_lon,
                                opts,
                                scratch,
                                |c| row_out[c] |= bit_mask,
                            );
                        }
                        mark_all_touched_part_edges(
                            spatial,
                            part,
                            &lon_edges,
                            &lat_edges,
                            lon_asc,
                            lat_asc,
                            lon_min,
                            lon_max,
                            opts,
                            |r, c| byte_plane[r * n_lon + c] |= bit_mask,
                        );
                    }
                }
            };

        if opts.parallel && n_bytes >= 8 && should_parallelize(n_bytes * n_lat, opts) {
            out.par_chunks_exact_mut(plane).enumerate().for_each_init(
                ScanlineScratch::default,
                |scratch, (byte_idx, byte_plane)| {
                    fill_byte_plane(byte_idx, byte_plane, scratch);
                },
            );
        } else {
            let mut scratch = ScanlineScratch::default();
            for (byte_idx, byte_plane) in out.chunks_exact_mut(plane).enumerate() {
                fill_byte_plane(byte_idx, byte_plane, &mut scratch);
            }
        }
        return Ok(());
    }

    let eval_byte_plane = |byte_idx: usize, byte_plane: &mut [u8]| {
        let pos_start = byte_idx * 8;
        let pos_end = (pos_start + 8).min(out_regions);
        let active_slots: Vec<(usize, u8)> = (pos_start..pos_end)
            .filter_map(|pos| {
                let reg_idx = region_at(pos);
                if region_may_intersect_grid(
                    regions,
                    reg_idx,
                    lon_min,
                    lon_max,
                    lat_min,
                    lat_max,
                    opts.wrap_lon,
                ) {
                    Some((reg_idx, 1u8 << (pos & 7)))
                } else {
                    None
                }
            })
            .collect();
        if active_slots.is_empty() {
            return;
        }
        let mut scratch = ScanlineScratch::default();
        for &(reg_idx, bit_mask) in &active_slots {
            let rec = &arena.regions[reg_idx];
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            for p_idx in p_start..p_end {
                let part = &spatial.parts()[p_idx];
                for (row_idx, row_out) in byte_plane.chunks_exact_mut(n_lon).enumerate() {
                    let y = lat[row_idx];
                    if y < part.bbox.min_lat || y > part.bbox.max_lat {
                        continue;
                    }
                    scanline_row_part(
                        spatial,
                        part,
                        y,
                        &lon_axis,
                        lon_min,
                        lon_max,
                        n_lon,
                        opts,
                        &mut scratch,
                        |c| row_out[c] |= bit_mask,
                    );
                }
            }
        }
    };

    if opts.parallel && n_bytes >= 8 && rayon::current_num_threads() > 1 {
        out.par_chunks_exact_mut(plane)
            .enumerate()
            .for_each(|(byte_idx, byte_plane)| eval_byte_plane(byte_idx, byte_plane));
    } else if should_parallelize_work(n_lat, plane, opts) {
        for (byte_idx, byte_plane) in out.chunks_exact_mut(plane).enumerate() {
            let pos_start = byte_idx * 8;
            let pos_end = (pos_start + 8).min(out_regions);
            let active_slots: Vec<(usize, u8)> = (pos_start..pos_end)
                .filter_map(|pos| {
                    let reg_idx = region_at(pos);
                    if region_may_intersect_grid(
                        regions,
                        reg_idx,
                        lon_min,
                        lon_max,
                        lat_min,
                        lat_max,
                        opts.wrap_lon,
                    ) {
                        Some((reg_idx, 1u8 << (pos & 7)))
                    } else {
                        None
                    }
                })
                .collect();
            if active_slots.is_empty() {
                continue;
            }
            byte_plane
                .par_chunks_exact_mut(n_lon)
                .enumerate()
                .for_each_init(ScanlineScratch::default, |scratch, (row_idx, row_out)| {
                    let y = lat[row_idx];
                    for &(reg_idx, bit_mask) in &active_slots {
                        let rec = &arena.regions[reg_idx];
                        let p_start = rec.part_start as usize;
                        let p_end = p_start + rec.part_count as usize;
                        for p_idx in p_start..p_end {
                            let part = &spatial.parts()[p_idx];
                            if y < part.bbox.min_lat || y > part.bbox.max_lat {
                                continue;
                            }
                            scanline_row_part(
                                spatial,
                                part,
                                y,
                                &lon_axis,
                                lon_min,
                                lon_max,
                                n_lon,
                                opts,
                                scratch,
                                |c| row_out[c] |= bit_mask,
                            );
                        }
                    }
                });
        }
    } else {
        for (byte_idx, byte_plane) in out.chunks_exact_mut(plane).enumerate() {
            eval_byte_plane(byte_idx, byte_plane);
        }
    }

    Ok(())
}

/// Rasterizes a CSR sparse 3D boolean mask over 1D rectilinear `lon`/`lat`.
pub fn mask_rectilinear_3d_sparse_bool(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
) -> Result<SparseMask3D, CoreError> {
    let n_regions = regions.len();
    let n_lat = lat.len();
    let n_lon = lon.len();
    let plane = n_lat
        .checked_mul(n_lon)
        .ok_or_else(|| CoreError::InvalidGrid("grid plane size overflow".to_string()))?;
    if plane > u32::MAX as usize {
        return Err(CoreError::InvalidGrid(
            "grid cell count exceeds u32::MAX for SparseMask3D".to_string(),
        ));
    }

    let (lon_min, lon_max, lon_asc, lon_desc) = inspect_1d_coords(lon)?;
    let (_, _, _, _) = inspect_1d_coords(lat)?;

    if n_regions == 0 || plane == 0 {
        return Ok(SparseMask3D::empty(n_regions, n_lat, n_lon, false));
    }

    let lon_axis = LonAxis::new(lon, lon_asc, lon_desc);
    let spatial = regions.spatial_index();
    let arena = regions.arena();

    let all_touched_edges = if opts.edge_rule == EdgeRule::AllTouched {
        let le = infer_cell_edges(lon, None)?;
        let lae = infer_lat_edges(lat)?;
        let la = n_lat < 2 || lat[1] > lat[0];
        Some((le, lae, la))
    } else {
        None
    };

    let build_region_cells = |reg_idx: usize, scratch: &mut ScanlineScratch| -> Vec<u32> {
        let rec = &arena.regions[reg_idx];
        let p_start = rec.part_start as usize;
        let p_end = p_start + rec.part_count as usize;
        let mut cells = Vec::new();

        if let Some((ref lon_edges, ref lat_edges, lat_asc)) = all_touched_edges {
            // Use bitmask over grid plane only when region has multiple parts or AllTouched.
            let mut hit = vec![0u8; plane];
            for p_idx in p_start..p_end {
                let part = &spatial.parts()[p_idx];
                for (row_idx, row_hit) in hit.chunks_exact_mut(n_lon).enumerate() {
                    let y = lat[row_idx];
                    scanline_row_part(
                        spatial,
                        part,
                        y,
                        &lon_axis,
                        lon_min,
                        lon_max,
                        n_lon,
                        opts,
                        scratch,
                        |c| row_hit[c] = 1,
                    );
                }
                mark_all_touched_part_edges(
                    spatial,
                    part,
                    lon_edges,
                    lat_edges,
                    lon_asc,
                    lat_asc,
                    lon_min,
                    lon_max,
                    opts,
                    |r, c| hit[r * n_lon + c] = 1,
                );
            }
            for (idx, &v) in hit.iter().enumerate() {
                if v != 0 {
                    cells.push(idx as u32);
                }
            }
            return cells;
        }

        // Row-by-row sorted collection (zero plane-size allocation for single-part regions).
        let multi_part = (p_end - p_start) > 1;
        let mut row_bits = if multi_part {
            vec![0u8; n_lon]
        } else {
            Vec::new()
        };
        for (row_idx, &y) in lat.iter().enumerate() {
            let row_base = row_idx * n_lon;
            if !multi_part {
                let part = &spatial.parts()[p_start];
                if y < part.bbox.min_lat || y > part.bbox.max_lat {
                    continue;
                }
                let before = cells.len();
                scanline_row_part(
                    spatial,
                    part,
                    y,
                    &lon_axis,
                    lon_min,
                    lon_max,
                    n_lon,
                    opts,
                    scratch,
                    |c| cells.push((row_base + c) as u32),
                );
                sort_and_dedup_tail(&mut cells, before);
            } else {
                row_bits.fill(0);
                let mut any = false;
                for p_idx in p_start..p_end {
                    let part = &spatial.parts()[p_idx];
                    if y < part.bbox.min_lat || y > part.bbox.max_lat {
                        continue;
                    }
                    scanline_row_part(
                        spatial,
                        part,
                        y,
                        &lon_axis,
                        lon_min,
                        lon_max,
                        n_lon,
                        opts,
                        scratch,
                        |c| {
                            row_bits[c] = 1;
                            any = true;
                        },
                    );
                }
                if any {
                    for (c, &b) in row_bits.iter().enumerate() {
                        if b != 0 {
                            cells.push((row_base + c) as u32);
                        }
                    }
                }
            }
        }
        cells
    };

    let per_region: Vec<Vec<u32>> = if opts.parallel && n_regions >= 4 {
        (0..n_regions)
            .into_par_iter()
            .map_init(ScanlineScratch::default, |scratch, reg_idx| {
                build_region_cells(reg_idx, scratch)
            })
            .collect()
    } else {
        let mut scratch = ScanlineScratch::default();
        (0..n_regions)
            .map(|reg_idx| build_region_cells(reg_idx, &mut scratch))
            .collect()
    };

    let total_nnz: usize = per_region.iter().map(|v| v.len()).sum();
    let mut indptr = Vec::with_capacity(n_regions + 1);
    let mut cell_indices = Vec::with_capacity(total_nnz);
    indptr.push(0);
    for v in per_region {
        cell_indices.extend_from_slice(&v);
        indptr.push(cell_indices.len());
    }

    Ok(SparseMask3D {
        n_regions,
        n_lat,
        n_lon,
        indptr,
        cell_indices,
        weights: None,
    })
}
