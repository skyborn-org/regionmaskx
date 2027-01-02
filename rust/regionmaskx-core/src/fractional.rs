//! Exact analytical cell-polygon fractional overlap via Sutherland–Hodgman clipping
//! for `AreaMode::Planar` and `AreaMode::Spherical` (`y = sin(lat)` area preservation).

use std::f64::consts::PI;

use crate::parallel;

use crate::geometry::{
    infer_cell_edges, infer_lat_edges, lon_wrap_shift_range, wrap_delta_lon_180,
};
use crate::scanline::{
    compute_region_ranks, edge_x_at_y, overlapping_cell_range, point_in_nonpolar_part_unwrapped,
    point_in_part, region_may_intersect_grid, should_parallelize_work, PAR_WORK_THRESHOLD,
};
use crate::spatial::{Edge2D, PreparedPart, PreparedRing, RegionSpatialIndex};
use crate::unstructured::{
    classify_tile_vs_part, dispatch_curvilinear_3d_strips, find_active_curvilinear_regions,
    tile_strictly_inside_part, CurvilinearTileBox, CurvilinearTileGrid, TileContainment, TILE_DIM,
};
use crate::{
    AreaMode, BBox, CoreError, EdgeRule, MaskOptions, PoleMode, PreparedRegions, SparseMask3D,
};

/// Output scalar trait (`f32` or `f64`) for generic zero-duplication fractional mask kernels.
pub trait FracFloat: Copy + Default + Send + Sync {
    fn from_f64(v: f64) -> Self;
    fn zero() -> Self;
    fn is_pos(self) -> bool;
}

impl FracFloat for f32 {
    #[inline]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    #[inline]
    fn zero() -> Self {
        0.0
    }
    #[inline]
    fn is_pos(self) -> bool {
        self > 0.0
    }
}

impl FracFloat for f64 {
    #[inline]
    fn from_f64(v: f64) -> Self {
        v
    }
    #[inline]
    fn zero() -> Self {
        0.0
    }
    #[inline]
    fn is_pos(self) -> bool {
        self > 0.0
    }
}

#[inline]
pub(crate) fn validate_min_frac(min_frac: f64) -> Result<(), CoreError> {
    if !min_frac.is_finite() || !(0.0..=1.0).contains(&min_frac) {
        return Err(CoreError::InvalidGrid(format!(
            "min_frac ({min_frac}) must be finite and within [0.0, 1.0]"
        )));
    }
    Ok(())
}

/// Validates explicit 1D cell bounds of length `n_cells + 1` (shared edges) or `n_cells * 2` (`(lo, hi)` pairs).
pub fn validate_explicit_1d_bounds(
    bounds: &[f64],
    n_cells: usize,
    is_lat: bool,
) -> Result<Vec<(f64, f64)>, CoreError> {
    let axis_name = if is_lat { "lat_b" } else { "lon_b" };
    if n_cells == 0 {
        if bounds.is_empty() || bounds.len() == 1 {
            return Ok(Vec::new());
        }
        return Err(CoreError::InvalidGrid(format!(
            "{axis_name} length ({}) incompatible with 0 cells",
            bounds.len()
        )));
    }
    if !bounds.iter().all(|v| v.is_finite()) {
        return Err(CoreError::InvalidGrid(format!(
            "{axis_name} contains non-finite values"
        )));
    }
    let clamp_edge = |v: f64| -> f64 {
        if is_lat {
            v.clamp(-90.0, 90.0)
        } else {
            v
        }
    };
    if bounds.len() == n_cells + 1 {
        let mut edges = Vec::with_capacity(n_cells);
        for w in bounds.windows(2) {
            let a = clamp_edge(w[0]);
            let b = clamp_edge(w[1]);
            edges.push(if a <= b { (a, b) } else { (b, a) });
        }
        return Ok(edges);
    }
    if bounds.len() == n_cells * 2 {
        let mut edges = Vec::with_capacity(n_cells);
        for chunk in bounds.as_chunks::<2>().0 {
            let a = clamp_edge(chunk[0]);
            let b = clamp_edge(chunk[1]);
            edges.push(if a <= b { (a, b) } else { (b, a) });
        }
        return Ok(edges);
    }
    Err(CoreError::InvalidGrid(format!(
        "{axis_name} length ({}) must be n+1 ({}) or n*2 ({})",
        bounds.len(),
        n_cells + 1,
        n_cells * 2
    )))
}

pub(crate) type RectilinearEdgePair = (Vec<(f64, f64)>, Vec<(f64, f64)>);

#[inline]
pub(crate) fn resolve_rectilinear_edges(
    lon: &[f64],
    lat: &[f64],
    lon_b: Option<&[f64]>,
    lat_b: Option<&[f64]>,
) -> Result<RectilinearEdgePair, CoreError> {
    let lon_edges = if let Some(lb) = lon_b {
        validate_explicit_1d_bounds(lb, lon.len(), false)?
    } else {
        infer_cell_edges(lon, None)?
    };
    let lat_edges = if let Some(pb) = lat_b {
        validate_explicit_1d_bounds(pb, lat.len(), true)?
    } else {
        infer_lat_edges(lat)?
    };
    Ok((lon_edges, lat_edges))
}

#[inline]
fn min_frac_passes(val: f64, min_frac: f64) -> bool {
    if min_frac <= 0.0 {
        val > 0.0
    } else {
        val >= min_frac - 1e-12
    }
}

trait FracRowTarget<Out: Copy + Send + Sync>: Copy + Sync {
    fn zero(self) -> Out;
    fn convert(self, val: f64) -> Out;
    fn passes(self, val: f64) -> bool;
}

#[derive(Clone, Copy)]
struct FracScalarTarget;

impl<T: FracFloat> FracRowTarget<T> for FracScalarTarget {
    #[inline]
    fn zero(self) -> T {
        T::zero()
    }
    #[inline]
    fn convert(self, val: f64) -> T {
        T::from_f64(val)
    }
    #[inline]
    fn passes(self, val: f64) -> bool {
        T::from_f64(val).is_pos()
    }
}

#[derive(Clone, Copy)]
struct MinFracBoolTarget(f64);

impl FracRowTarget<u8> for MinFracBoolTarget {
    #[inline]
    fn zero(self) -> u8 {
        0
    }
    #[inline]
    fn convert(self, val: f64) -> u8 {
        u8::from(min_frac_passes(val, self.0))
    }
    #[inline]
    fn passes(self, val: f64) -> bool {
        min_frac_passes(val, self.0)
    }
}

const DEG2RAD: f64 = PI / 180.0;

/// Reusable per-thread scratch buffers for zero-allocation fractional clipping and slab evaluation.
#[derive(Default)]
struct FracScratch {
    row_poly: Vec<(f64, f64)>,
    clip_a: Vec<(f64, f64)>,
    clip_b: Vec<(f64, f64)>,
    crossings: Vec<f64>,
    edge_ids: Vec<u32>,
    col_touched: Vec<u8>,
    part_frac: Vec<f64>,
    region_frac: Vec<f64>,
    part_lon_spans: Vec<(usize, usize)>,
    row_spans: Vec<(usize, usize)>,
    region_lon_spans: Vec<(usize, usize)>,
}

/// Sorts and merges half-open index intervals `[start, end)` in-place into disjoint,
/// strictly ascending non-empty spans.
#[inline]
fn merge_index_spans(spans: &mut Vec<(usize, usize)>) {
    if spans.len() <= 1 {
        return;
    }
    spans.sort_unstable_by_key(|&(start, _)| start);
    let mut write = 0usize;
    for read in 1..spans.len() {
        let (s, e) = spans[read];
        if s <= spans[write].1 {
            if e > spans[write].1 {
                spans[write].1 = e;
            }
        } else {
            write += 1;
            spans[write] = (s, e);
        }
    }
    spans.truncate(write + 1);
}

/// Appends active longitude column spans for `part` across periodic `shifts`.
/// Falls back to `0..n_lon` for polar parts and seam-crossing holes when wrapped.
#[inline]
fn push_part_lon_spans(
    part: &PreparedPart,
    lon_edges: &[(f64, f64)],
    lon_asc: bool,
    shifts: std::ops::RangeInclusive<i32>,
    wrap: bool,
    out: &mut Vec<(usize, usize)>,
) {
    let n_lon = lon_edges.len();
    if n_lon == 0 || shifts.is_empty() {
        return;
    }
    if part.pole_mode != PoleMode::None || (wrap && part.has_seam_crossing_hole) {
        out.push((0, n_lon));
        return;
    }
    for k in shifts {
        let delta = (k as f64) * 360.0;
        let (c0, c1) = overlapping_cell_range(
            lon_edges,
            part.bbox.min_lon + delta,
            part.bbox.max_lon + delta,
            lon_asc,
        );
        if c0 < c1 {
            out.push((c0, c1));
        }
    }
}

#[cfg(test)]
mod test_scan_stats {
    use std::cell::Cell;

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(super) struct ScanStats {
        pub(super) regions_evaluated: usize,
        pub(super) rows_evaluated: usize,
        pub(super) region_cols_scanned: usize,
        pub(super) part_cols_scanned: usize,
    }

    thread_local! {
        static STATS: Cell<ScanStats> = const { Cell::new(ScanStats {
            regions_evaluated: 0,
            rows_evaluated: 0,
            region_cols_scanned: 0,
            part_cols_scanned: 0,
        }) };
    }

    pub(super) fn reset() {
        STATS.with(|s| s.set(ScanStats::default()));
    }

    pub(super) fn snapshot() -> ScanStats {
        STATS.with(Cell::get)
    }

    #[inline]
    pub(super) fn record_region() {
        STATS.with(|s| {
            let mut v = s.get();
            v.regions_evaluated += 1;
            s.set(v);
        });
    }

    #[inline]
    pub(super) fn record_row() {
        STATS.with(|s| {
            let mut v = s.get();
            v.rows_evaluated += 1;
            s.set(v);
        });
    }

    #[inline]
    pub(super) fn record_region_cols(n: usize) {
        STATS.with(|s| {
            let mut v = s.get();
            v.region_cols_scanned += n;
            s.set(v);
        });
    }

    #[inline]
    pub(super) fn record_part_cols(n: usize) {
        STATS.with(|s| {
            let mut v = s.get();
            v.part_cols_scanned += n;
            s.set(v);
        });
    }
}

/// Clips polygon `input` against a single half-plane and writes the result into `output`
/// (reusing `output`'s buffer with zero heap allocations once warmed up).
#[inline]
fn clip_half_plane<Inside, Intersect>(
    input: &[(f64, f64)],
    output: &mut Vec<(f64, f64)>,
    inside: Inside,
    intersect: Intersect,
) where
    Inside: Fn((f64, f64)) -> bool,
    Intersect: Fn((f64, f64), (f64, f64)) -> (f64, f64),
{
    output.clear();
    let n = input.len();
    if n < 3 {
        return;
    }
    let mut prev = input[n - 1];
    let mut prev_in = inside(prev);
    for &curr in input {
        let curr_in = inside(curr);
        if curr_in {
            if !prev_in {
                output.push(intersect(prev, curr));
            }
            output.push(curr);
        } else if prev_in {
            output.push(intersect(prev, curr));
        }
        prev = curr;
        prev_in = curr_in;
    }
}

/// Clips `(xs, ys)` polygon against horizontal strip `y_min <= y <= y_max` into `out`
/// using `tmp` as intermediate scratch buffer.
fn clip_horizontal_strip(
    xs: &[f64],
    ys: &[f64],
    y_min: f64,
    y_max: f64,
    tmp: &mut Vec<(f64, f64)>,
    out: &mut Vec<(f64, f64)>,
) {
    out.clear();
    if xs.len() < 3 || xs.len() != ys.len() {
        return;
    }
    tmp.clear();
    tmp.extend(xs.iter().copied().zip(ys.iter().copied()));

    // Plane 1: y >= y_min
    clip_half_plane(
        tmp,
        out,
        |p| p.1 >= y_min,
        |a, b| {
            let dy = b.1 - a.1;
            if dy == 0.0 {
                (a.0, y_min)
            } else {
                let t = (y_min - a.1) / dy;
                (a.0 + t * (b.0 - a.0), y_min)
            }
        },
    );
    if out.len() < 3 {
        out.clear();
        return;
    }

    // Plane 2: y <= y_max (clip out -> tmp, then swap back into out)
    clip_half_plane(
        out,
        tmp,
        |p| p.1 <= y_max,
        |a, b| {
            let dy = b.1 - a.1;
            if dy == 0.0 {
                (a.0, y_max)
            } else {
                let t = (y_max - a.1) / dy;
                (a.0 + t * (b.0 - a.0), y_max)
            }
        },
    );
    std::mem::swap(out, tmp);
    if out.len() < 3 {
        out.clear();
    }
}

/// Clips an already Y-stripped polygon `row_poly` against vertical strip `x_min <= x <= x_max`.
/// Returns slice inside `buf_b` (or empty slice if disjoint).
#[inline]
fn clip_vertical_strip<'a>(
    row_poly: &[(f64, f64)],
    x_min: f64,
    x_max: f64,
    buf_a: &'a mut Vec<(f64, f64)>,
    buf_b: &'a mut Vec<(f64, f64)>,
) -> &'a [(f64, f64)] {
    if row_poly.len() < 3 {
        return &[];
    }
    clip_half_plane(
        row_poly,
        buf_a,
        |p| p.0 >= x_min,
        |a, b| {
            let dx = b.0 - a.0;
            if dx == 0.0 {
                (x_min, a.1)
            } else {
                let t = (x_min - a.0) / dx;
                (x_min, a.1 + t * (b.1 - a.1))
            }
        },
    );
    if buf_a.len() < 3 {
        return &[];
    }
    clip_half_plane(
        buf_a,
        buf_b,
        |p| p.0 <= x_max,
        |a, b| {
            let dx = b.0 - a.0;
            if dx == 0.0 {
                (x_max, a.1)
            } else {
                let t = (x_max - a.0) / dx;
                (x_max, a.1 + t * (b.1 - a.1))
            }
        },
    );
    if buf_b.len() < 3 {
        &[]
    } else {
        buf_b.as_slice()
    }
}

/// Computes signed planar area (`> 0` CCW, `< 0` CW) of a closed vertex slice `(x, y)`.
#[inline]
fn polygon_planar_signed_area(pts: &[(f64, f64)]) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    let ox = pts[0].0;
    let oy = pts[0].1;
    let mut acc = 0.0;
    let n = pts.len();
    for i in 0..n {
        let j = if i + 1 == n { 0 } else { i + 1 };
        let ax = pts[i].0 - ox;
        let ay = pts[i].1 - oy;
        let bx = pts[j].0 - ox;
        let by = pts[j].1 - oy;
        acc += ax * by - bx * ay;
    }
    0.5 * acc
}

/// Computes unsigned planar area of a closed vertex slice `(x, y)` using origin shift for precision.
#[inline]
fn polygon_planar_area(pts: &[(f64, f64)]) -> f64 {
    polygon_planar_signed_area(pts).abs()
}

/// Computes signed exact spherical area (`> 0` CCW, `< 0` CW, in radians²) for a closed
/// polygon with straight edges in `(lon_deg, lat_deg)`.
#[inline]
fn polygon_spherical_signed_area(pts: &[(f64, f64)]) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    let mut acc = 0.0;
    let n = pts.len();
    for i in 0..n {
        let j = if i + 1 == n { 0 } else { i + 1 };
        let dlon = (pts[j].0 - pts[i].0) * DEG2RAD;
        if dlon == 0.0 {
            continue;
        }
        let phi0 = (pts[i].1.clamp(-90.0, 90.0)) * DEG2RAD;
        let phi1 = (pts[j].1.clamp(-90.0, 90.0)) * DEG2RAD;
        let mid_phi = 0.5 * (phi0 + phi1);
        let half_dphi = 0.5 * (phi1 - phi0);
        let sinc = if half_dphi.abs() < 1e-6 {
            let h2 = half_dphi * half_dphi;
            1.0 - h2 / 6.0 + (h2 * h2) / 120.0
        } else {
            half_dphi.sin() / half_dphi
        };
        acc += dlon * mid_phi.sin() * sinc;
    }
    -acc
}

/// Computes unsigned exact spherical area (`|∮ sin(lat) dlon|`, in radians²) for a closed
/// polygon with straight edges in `(lon_deg, lat_deg)`.
#[inline]
fn polygon_spherical_area(pts: &[(f64, f64)]) -> f64 {
    polygon_spherical_signed_area(pts).abs()
}

#[inline]
fn clipped_poly_signed_area(pts: &[(f64, f64)], mode: AreaMode) -> f64 {
    match mode {
        AreaMode::Planar => polygon_planar_signed_area(pts),
        AreaMode::Spherical => polygon_spherical_signed_area(pts),
    }
}

#[inline]
fn cell_area(cx0: f64, cx1: f64, cy0: f64, cy1: f64, mode: AreaMode) -> f64 {
    let dx = cx1 - cx0;
    if dx <= 0.0 || cy1 <= cy0 {
        return 0.0;
    }
    match mode {
        AreaMode::Planar => dx * (cy1 - cy0),
        AreaMode::Spherical => {
            let s0 = (cy0.clamp(-90.0, 90.0) * DEG2RAD).sin();
            let s1 = (cy1.clamp(-90.0, 90.0) * DEG2RAD).sin();
            (dx * DEG2RAD) * (s1 - s0).max(0.0)
        }
    }
}

#[inline]
fn clipped_poly_area(pts: &[(f64, f64)], mode: AreaMode) -> f64 {
    match mode {
        AreaMode::Planar => polygon_planar_area(pts),
        AreaMode::Spherical => polygon_spherical_area(pts),
    }
}

/// Returns the signed area multiplier `(if is_hole { -1.0 } else { 1.0 }) * orient_sign`
/// for the ring owning global edge `e_idx` within `part_rings`.
#[inline]
fn ring_area_sign_for_edge(part_rings: &[PreparedRing], e_idx: u32) -> f64 {
    let ring = if part_rings.len() == 1 {
        part_rings.first()
    } else {
        let idx = part_rings.partition_point(|r| r.edge_start + r.edge_len <= e_idx);
        part_rings.get(idx)
    };
    match ring {
        Some(r) => {
            if r.is_hole {
                -r.orient_sign
            } else {
                r.orient_sign
            }
        }
        None => 0.0,
    }
}

/// Computes the exact Green's theorem line integral of a directed segment `(x0, y0) -> (x1, y1)`
/// shifted to vanish identically on the row bottom `y = cy0`:
/// - `AreaMode::Planar`: `-(x1 - x0) * (0.5 * (y0 + y1) - cy0)`
/// - `AreaMode::Spherical`: `-dlon * (mid_phi.sin() * sinc(half_dphi) - sin_cy0)`
///
/// Vertical segments (`x0 == x1`) and bottom-line segments (`y0 == y1 == cy0`) contribute `0.0`.
#[inline]
fn edge_green_integral(
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    cy0: f64,
    sin_cy0: f64,
    mode: AreaMode,
) -> f64 {
    match mode {
        AreaMode::Planar => -(x1 - x0) * (0.5 * (y0 + y1) - cy0),
        AreaMode::Spherical => {
            let dlon = (x1 - x0) * DEG2RAD;
            if dlon == 0.0 {
                return 0.0;
            }
            let phi0 = y0.clamp(-90.0, 90.0) * DEG2RAD;
            let phi1 = y1.clamp(-90.0, 90.0) * DEG2RAD;
            let mid_phi = 0.5 * (phi0 + phi1);
            let half_dphi = 0.5 * (phi1 - phi0);
            let sinc = if half_dphi.abs() < 1e-6 {
                let h2 = half_dphi * half_dphi;
                1.0 - h2 / 6.0 + (h2 * h2) / 120.0
            } else {
                half_dphi.sin() / half_dphi
            };
            -dlon * (mid_phi.sin() * sinc - sin_cy0)
        }
    }
}

/// Clips a directed edge `e` to the horizontal strip `[cy0, cy1]`, then accumulates its signed
/// Green's theorem integral into every touched column `c` that it overlaps across `shifts`.
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "hot-path Green's theorem edge accumulator passes strip bounds, area mode, lon edges, wrap shifts, touched mask, and output buffer"
)]
fn accumulate_edge_green_to_touched_cols(
    e: &Edge2D,
    ring_sign: f64,
    cy0: f64,
    cy1: f64,
    sin_cy0: f64,
    mode: AreaMode,
    lon_edges: &[(f64, f64)],
    lon_asc: bool,
    shifts: std::ops::RangeInclusive<i32>,
    col_touched: &[u8],
    part_area: &mut [f64],
) {
    if e.y_max <= cy0 || e.y_min >= cy1 || e.x0 == e.x1 {
        return;
    }

    // Clip edge to [cy0, cy1] preserving direction (x0, y0) -> (x1, y1), using edge_x_at_y
    // so intersections at y = cy1 match the top-closure scanline bit-for-bit.
    let (ax, ay, bx, by) = if e.y0 == e.y1 {
        (e.x0, e.y0, e.x1, e.y1)
    } else {
        let (ax, ay) = if e.y0 < cy0 {
            (edge_x_at_y(e, cy0), cy0)
        } else if e.y0 > cy1 {
            (edge_x_at_y(e, cy1), cy1)
        } else {
            (e.x0, e.y0)
        };
        let (bx, by) = if e.y1 < cy0 {
            (edge_x_at_y(e, cy0), cy0)
        } else if e.y1 > cy1 {
            (edge_x_at_y(e, cy1), cy1)
        } else {
            (e.x1, e.y1)
        };
        (ax, ay, bx, by)
    };

    let dx = bx - ax;
    if dx == 0.0 {
        return;
    }
    let dy = by - ay;
    let (sx_min, sx_max) = if ax <= bx { (ax, bx) } else { (bx, ax) };

    for k in shifts {
        let delta = (k as f64) * 360.0;
        let (c0, c1) = overlapping_cell_range(lon_edges, sx_min + delta, sx_max + delta, lon_asc);
        if c0 >= c1 {
            continue;
        }
        for c in c0..c1 {
            if col_touched[c] == 0 {
                continue;
            }
            let (cx0, cx1) = lon_edges[c];
            let x_l = cx0 - delta;
            let x_r = cx1 - delta;
            if dx > 0.0 {
                if bx <= x_l || ax >= x_r {
                    continue;
                }
                let (px0, py0) = if ax < x_l {
                    (x_l, (ay + (x_l - ax) * dy / dx).clamp(cy0, cy1))
                } else {
                    (ax, ay)
                };
                let (px1, py1) = if bx > x_r {
                    (x_r, (ay + (x_r - ax) * dy / dx).clamp(cy0, cy1))
                } else {
                    (bx, by)
                };
                part_area[c] +=
                    ring_sign * edge_green_integral(px0, py0, px1, py1, cy0, sin_cy0, mode);
            } else {
                if ax <= x_l || bx >= x_r {
                    continue;
                }
                let (px0, py0) = if ax > x_r {
                    (x_r, (ay + (x_r - ax) * dy / dx).clamp(cy0, cy1))
                } else {
                    (ax, ay)
                };
                let (px1, py1) = if bx < x_l {
                    (x_l, (ay + (x_l - ax) * dy / dx).clamp(cy0, cy1))
                } else {
                    (bx, by)
                };
                part_area[c] +=
                    ring_sign * edge_green_integral(px0, py0, px1, py1, cy0, sin_cy0, mode);
            }
        }
    }
}

/// Computes exact boundary-cell fractions for a non-polar, slab-indexed part without
/// seam-crossing holes using Green's theorem over deduplicated slab edges plus the
/// `y = cy1^-` top-closure scanline.
#[expect(
    clippy::too_many_arguments,
    reason = "Y-slab Green's theorem fractional evaluator passes spatial index, part, slab range, row bounds, lon edges, shifts, area mode, and scratch"
)]
fn eval_part_row_frac_slabs_step3(
    spatial: &RegionSpatialIndex,
    part: &PreparedPart,
    slab_range: std::ops::RangeInclusive<usize>,
    cy0: f64,
    cy1: f64,
    lon_edges: &[(f64, f64)],
    lon_asc: bool,
    shifts: std::ops::RangeInclusive<i32>,
    area_mode: AreaMode,
    scratch: &mut FracScratch,
) {
    let (sin_cy0, top_factor) = match area_mode {
        AreaMode::Planar => (0.0, cy1 - cy0),
        AreaMode::Spherical => {
            let s0 = (cy0.clamp(-90.0, 90.0) * DEG2RAD).sin();
            let s1 = (cy1.clamp(-90.0, 90.0) * DEG2RAD).sin();
            (s0, DEG2RAD * (s1 - s0).max(0.0))
        }
    };
    if top_factor <= 0.0 {
        return;
    }

    let all_edges = spatial.all_edges();
    let part_rings = spatial.part_rings(part);
    let s0 = *slab_range.start();
    let s1 = *slab_range.end();

    // 1. Accumulate Green's theorem edge integrals for all unique edges overlapping (cy0, cy1).
    if s0 == s1 {
        for &e_idx in spatial.slab_edge_ids(part, s0) {
            let e = &all_edges[e_idx as usize];
            if e.y_max <= cy0 || e.y_min >= cy1 || e.x0 == e.x1 {
                continue;
            }
            let ring_sign = ring_area_sign_for_edge(part_rings, e_idx);
            accumulate_edge_green_to_touched_cols(
                e,
                ring_sign,
                cy0,
                cy1,
                sin_cy0,
                area_mode,
                lon_edges,
                lon_asc,
                shifts.clone(),
                &scratch.col_touched,
                &mut scratch.part_frac,
            );
        }
    } else {
        scratch.edge_ids.clear();
        for s in s0..=s1 {
            for &e_idx in spatial.slab_edge_ids(part, s) {
                let e = &all_edges[e_idx as usize];
                if e.y_max > cy0 && e.y_min < cy1 && e.x0 != e.x1 {
                    scratch.edge_ids.push(e_idx);
                }
            }
        }
        scratch.edge_ids.sort_unstable();
        scratch.edge_ids.dedup();
        for &e_idx in &scratch.edge_ids {
            let e = &all_edges[e_idx as usize];
            let ring_sign = ring_area_sign_for_edge(part_rings, e_idx);
            accumulate_edge_green_to_touched_cols(
                e,
                ring_sign,
                cy0,
                cy1,
                sin_cy0,
                area_mode,
                lon_edges,
                lon_asc,
                shifts.clone(),
                &scratch.col_touched,
                &mut scratch.part_frac,
            );
        }
    }

    // 2. Add top-row closure intervals along y = cy1^- using the half-open predicate
    // `(e.y0 < cy1) != (e.y1 < cy1)`. Bottom-row closure along y = cy0 vanishes identically
    // because the shifted potential F(cy0) == 0.
    scratch.crossings.clear();
    if let Some(ids) = spatial.slab_edge_ids_for_lat(part, cy1) {
        for &e_idx in ids {
            let e = &all_edges[e_idx as usize];
            if (e.y0 < cy1) != (e.y1 < cy1) {
                scratch.crossings.push(edge_x_at_y(e, cy1));
            }
        }
    }
    if !scratch.crossings.is_empty() {
        scratch.crossings.sort_unstable_by(f64::total_cmp);
        for k in shifts {
            let delta = (k as f64) * 360.0;
            for &[x_left, x_right] in scratch.crossings.as_chunks::<2>().0 {
                if x_right <= x_left {
                    continue;
                }
                let xl = x_left + delta;
                let xr = x_right + delta;
                let (c0, c1) = overlapping_cell_range(lon_edges, xl, xr, lon_asc);
                for c in c0..c1 {
                    if scratch.col_touched[c] == 0 {
                        continue;
                    }
                    let (cx0, cx1) = lon_edges[c];
                    let u = cx0.max(xl);
                    let v = cx1.min(xr);
                    if v > u {
                        scratch.part_frac[c] += (v - u) * top_factor;
                    }
                }
            }
        }
    }

    // 3. Convert accumulated boundary-cell areas into fractions over active column spans.
    for &(s0, s1) in &scratch.part_lon_spans {
        for c in s0..s1 {
            if scratch.col_touched[c] != 0 {
                let (cx0, cx1) = lon_edges[c];
                let c_area = (cx1 - cx0) * top_factor;
                scratch.part_frac[c] = if c_area > 0.0 {
                    scratch.part_frac[c] / c_area
                } else {
                    0.0
                };
            }
        }
    }
}

/// Evaluates fractional overlap of a single `part` across all columns of row `row_idx`
/// (`[cy0, cy1]`), adding into `scratch.region_frac[0..n_lon]`. Zero heap allocations.
#[expect(
    clippy::too_many_arguments,
    reason = "rectilinear fractional row kernel passes explicit part, row bounds, cell edges, periodic shifts, and scratch buffers"
)]
fn eval_part_row_frac(
    regions: &PreparedRegions,
    part: &PreparedPart,
    cy0: f64,
    cy1: f64,
    lon_edges: &[(f64, f64)],
    lon_asc: bool,
    grid_lon_min: f64,
    grid_lon_max: f64,
    opts: MaskOptions,
    scratch: &mut FracScratch,
) {
    let n_lon = lon_edges.len();
    if n_lon == 0 || cy1 <= cy0 || part.bbox.max_lat < cy0 || part.bbox.min_lat > cy1 {
        return;
    }

    let spatial = regions.spatial_index();
    let wrap = opts.wrap_lon || part.pole_mode != PoleMode::None;
    let shifts = lon_wrap_shift_range(
        part.bbox.min_lon,
        part.bbox.max_lon,
        grid_lon_min,
        grid_lon_max,
        wrap,
    );
    if shifts.is_empty() {
        return;
    }

    scratch.part_lon_spans.clear();
    push_part_lon_spans(
        part,
        lon_edges,
        lon_asc,
        shifts.clone(),
        wrap,
        &mut scratch.part_lon_spans,
    );
    merge_index_spans(&mut scratch.part_lon_spans);
    if scratch.part_lon_spans.is_empty() {
        return;
    }

    // Step 1: Mark columns touched by ANY ring edge overlapping (cy0, cy1).
    // Any untouched column cannot intersect ∂(part), so its fraction is strictly 0.0 or 1.0!
    // `col_touched` and `part_frac` are kept strictly zeroed outside active spans between calls.
    if scratch.col_touched.len() < n_lon {
        scratch.col_touched.resize(n_lon, 0);
    }
    if scratch.part_frac.len() < n_lon {
        scratch.part_frac.resize(n_lon, 0.0);
    }

    let slab_range = if part.pole_mode == PoleMode::None {
        spatial.slab_range_for_lat_band(part, cy0, cy1)
    } else {
        None
    };

    let mut any_touched = false;
    if let Some(ref range) = slab_range {
        let all_edges = spatial.all_edges();
        for s in range.clone() {
            for &e_idx in spatial.slab_edge_ids(part, s) {
                let e = &all_edges[e_idx as usize];
                if e.y_max <= cy0 || e.y_min >= cy1 {
                    continue;
                }
                let (sx_min, sx_max) = if e.y0 == e.y1 {
                    (e.x_min, e.x_max)
                } else {
                    let t_lo = ((cy0 - e.y0) / (e.y1 - e.y0)).clamp(0.0, 1.0);
                    let t_hi = ((cy1 - e.y0) / (e.y1 - e.y0)).clamp(0.0, 1.0);
                    let xa = (e.x0 + t_lo * (e.x1 - e.x0)).clamp(e.x_min, e.x_max);
                    let xb = (e.x0 + t_hi * (e.x1 - e.x0)).clamp(e.x_min, e.x_max);
                    if xa <= xb {
                        (xa, xb)
                    } else {
                        (xb, xa)
                    }
                };
                for k in shifts.clone() {
                    let delta = (k as f64) * 360.0;
                    let (c0, c1) =
                        overlapping_cell_range(lon_edges, sx_min + delta, sx_max + delta, lon_asc);
                    if c0 < c1 {
                        scratch.col_touched[c0..c1].fill(1);
                        any_touched = true;
                    }
                }
            }
        }
    } else {
        for ring in spatial.part_rings(part) {
            if ring.bbox.max_lat < cy0 || ring.bbox.min_lat > cy1 {
                continue;
            }
            let (r_lons, r_lats) = spatial.ring_clip_coords(ring);
            let nv = r_lons.len();
            if nv < 3 {
                continue;
            }
            for i in 0..nv {
                let j = if i + 1 == nv { 0 } else { i + 1 };
                let x0 = r_lons[i];
                let y0 = r_lats[i];
                let x1 = r_lons[j];
                let y1 = r_lats[j];
                let (ey_min, ey_max) = if y0 <= y1 { (y0, y1) } else { (y1, y0) };
                if ey_max <= cy0 || ey_min >= cy1 {
                    continue;
                }
                // Compute x-interval of segment clamped to [cy0, cy1].
                let (ex_min, ex_max) = if x0 <= x1 { (x0, x1) } else { (x1, x0) };
                let (sx_min, sx_max) = if y0 == y1 {
                    (ex_min, ex_max)
                } else {
                    let t_lo = ((cy0 - y0) / (y1 - y0)).clamp(0.0, 1.0);
                    let t_hi = ((cy1 - y0) / (y1 - y0)).clamp(0.0, 1.0);
                    let xa = (x0 + t_lo * (x1 - x0)).clamp(ex_min, ex_max);
                    let xb = (x0 + t_hi * (x1 - x0)).clamp(ex_min, ex_max);
                    if xa <= xb {
                        (xa, xb)
                    } else {
                        (xb, xa)
                    }
                };
                for k in shifts.clone() {
                    let delta = (k as f64) * 360.0;
                    let (c0, c1) =
                        overlapping_cell_range(lon_edges, sx_min + delta, sx_max + delta, lon_asc);
                    if c0 < c1 {
                        scratch.col_touched[c0..c1].fill(1);
                        any_touched = true;
                    }
                }
            }
        }
    }

    // Step 2: Interior fast-path (1.0) via 1D scanline at y_mid for untouched columns.
    let y_mid = 0.5 * (cy0 + cy1);
    if wrap && part.has_seam_crossing_hole {
        let interior_opts = MaskOptions {
            edge_rule: EdgeRule::Regionmask,
            wrap_lon: true,
            ..opts
        };
        for (c, &(cx0, cx1)) in lon_edges.iter().enumerate() {
            if scratch.col_touched[c] == 0 {
                let x_mid = 0.5 * (cx0 + cx1);
                if point_in_part(spatial, part, x_mid, y_mid, interior_opts) {
                    scratch.part_frac[c] = 1.0;
                }
            }
        }
    } else {
        scratch.crossings.clear();
        if part.pole_mode == PoleMode::None {
            if let Some(ids) = spatial.slab_edge_ids_for_lat(part, y_mid) {
                let all_edges = spatial.all_edges();
                for &e_idx in ids {
                    let e = &all_edges[e_idx as usize];
                    if (e.y0 < y_mid) != (e.y1 < y_mid) {
                        scratch.crossings.push(edge_x_at_y(e, y_mid));
                    }
                }
            } else {
                for e in spatial.part_edges(part) {
                    if (e.y0 < y_mid) != (e.y1 < y_mid) {
                        scratch.crossings.push(edge_x_at_y(e, y_mid));
                    }
                }
            }
        } else {
            for ring in spatial.part_rings(part) {
                if ring.bbox.max_lat < y_mid || ring.bbox.min_lat > y_mid {
                    continue;
                }
                let (r_lons, r_lats) = spatial.ring_clip_coords(ring);
                let nv = r_lons.len();
                for i in 0..nv {
                    let j = if i + 1 == nv { 0 } else { i + 1 };
                    let y0 = r_lats[i];
                    let y1 = r_lats[j];
                    if (y0 < y_mid) != (y1 < y_mid) {
                        let x0 = r_lons[i];
                        let x1 = r_lons[j];
                        let x_int = if x0 == x1 {
                            x0
                        } else {
                            x0 + (y_mid - y0) * (x1 - x0) / (y1 - y0)
                        };
                        scratch.crossings.push(x_int);
                    }
                }
            }
        }
        if !scratch.crossings.is_empty() {
            scratch.crossings.sort_unstable_by(f64::total_cmp);
            for k in shifts.clone() {
                let delta = (k as f64) * 360.0;
                for &[x_left, x_right] in scratch.crossings.as_chunks::<2>().0 {
                    let (c0, c1) =
                        overlapping_cell_range(lon_edges, x_left + delta, x_right + delta, lon_asc);
                    for c in c0..c1 {
                        if scratch.col_touched[c] == 0 {
                            let (cx0, cx1) = lon_edges[c];
                            let x_mid = 0.5 * (cx0 + cx1);
                            if x_mid > x_left + delta && x_mid <= x_right + delta {
                                scratch.part_frac[c] = 1.0;
                            }
                        }
                    }
                }
            }
        }
    }

    // Interior-only or empty row: no boundary cells need Step 3.
    if !any_touched {
        for &(s0, s1) in &scratch.part_lon_spans {
            #[cfg(test)]
            test_scan_stats::record_part_cols(s1 - s0);
            for c in s0..s1 {
                let pf = scratch.part_frac[c];
                if pf > 0.0 {
                    scratch.region_frac[c] = (scratch.region_frac[c] + pf).clamp(0.0, 1.0);
                }
                scratch.part_frac[c] = 0.0;
            }
        }
        return;
    }

    // Step 3: Exact boundary-cell area integration ONLY for touched columns (`col_touched[c] == 1`).
    if let Some(range) = slab_range {
        if !part.has_seam_crossing_hole {
            eval_part_row_frac_slabs_step3(
                spatial,
                part,
                range,
                cy0,
                cy1,
                lon_edges,
                lon_asc,
                shifts,
                opts.area_mode,
                scratch,
            );
        } else {
            eval_part_row_frac_sutherland_hodgman_step3(
                spatial,
                part,
                cy0,
                cy1,
                lon_edges,
                lon_asc,
                shifts,
                opts.area_mode,
                scratch,
            );
        }
    } else {
        eval_part_row_frac_sutherland_hodgman_step3(
            spatial,
            part,
            cy0,
            cy1,
            lon_edges,
            lon_asc,
            shifts,
            opts.area_mode,
            scratch,
        );
    }

    for &(s0, s1) in &scratch.part_lon_spans {
        #[cfg(test)]
        test_scan_stats::record_part_cols(s1 - s0);
        for c in s0..s1 {
            let pf = scratch.part_frac[c].clamp(0.0, 1.0);
            if pf > 0.0 {
                scratch.region_frac[c] = (scratch.region_frac[c] + pf).clamp(0.0, 1.0);
            }
            scratch.part_frac[c] = 0.0;
            scratch.col_touched[c] = 0;
        }
    }
}

/// Sutherland–Hodgman fallback for Step 3 (used for polar parts, small parts without Y-slabs,
/// and parts with seam-crossing holes).
#[expect(
    clippy::too_many_arguments,
    reason = "Sutherland-Hodgman fractional fallback passes spatial index, part, row bounds, lon edges, wrap shifts, area mode, and scratch"
)]
fn eval_part_row_frac_sutherland_hodgman_step3(
    spatial: &RegionSpatialIndex,
    part: &PreparedPart,
    cy0: f64,
    cy1: f64,
    lon_edges: &[(f64, f64)],
    lon_asc: bool,
    shifts: std::ops::RangeInclusive<i32>,
    area_mode: AreaMode,
    scratch: &mut FracScratch,
) {
    for ring in spatial.part_rings(part) {
        if ring.bbox.max_lat < cy0 || ring.bbox.min_lat > cy1 {
            continue;
        }
        let (r_lons, r_lats) = spatial.ring_clip_coords(ring);
        clip_horizontal_strip(
            r_lons,
            r_lats,
            cy0,
            cy1,
            &mut scratch.clip_a,
            &mut scratch.row_poly,
        );
        if scratch.row_poly.len() < 3 {
            continue;
        }
        let mut rx_min = f64::INFINITY;
        let mut rx_max = f64::NEG_INFINITY;
        for &(x, _) in &scratch.row_poly {
            if x < rx_min {
                rx_min = x;
            }
            if x > rx_max {
                rx_max = x;
            }
        }
        let sign = if ring.is_hole { -1.0 } else { 1.0 };

        for k in shifts.clone() {
            let delta = (k as f64) * 360.0;
            let (c0, c1) =
                overlapping_cell_range(lon_edges, rx_min + delta, rx_max + delta, lon_asc);
            if c0 >= c1 {
                continue;
            }
            for c in c0..c1 {
                if scratch.col_touched[c] == 0 {
                    continue;
                }
                let (cx0, cx1) = lon_edges[c];
                let c_area = cell_area(cx0, cx1, cy0, cy1, area_mode);
                if c_area <= 0.0 {
                    continue;
                }
                let clipped = clip_vertical_strip(
                    &scratch.row_poly,
                    cx0 - delta,
                    cx1 - delta,
                    &mut scratch.clip_a,
                    &mut scratch.clip_b,
                );
                if clipped.len() >= 3 {
                    let area = if ring.pole_mode != PoleMode::None {
                        ring.orient_sign * clipped_poly_signed_area(clipped, area_mode)
                    } else {
                        clipped_poly_area(clipped, area_mode)
                    };
                    if area != 0.0 {
                        scratch.part_frac[c] += sign * (area / c_area);
                    }
                }
            }
        }
    }
}

/// Computes dense 3D `(region, lat, lon)` analytical fractional overlap weights (`f32`) with optional 1D bounds.
pub fn mask_rectilinear_3d_frac_with_bounds(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    lon_b: Option<&[f64]>,
    lat_b: Option<&[f64]>,
    opts: MaskOptions,
) -> Result<Vec<f32>, CoreError> {
    mask_rectilinear_3d_frac_generic_bounds::<f32>(regions, lon, lat, lon_b, lat_b, opts)
}

/// Computes `f32` fractional overlap weights directly into `out` with optional explicit 1D bounds.
pub fn mask_rectilinear_3d_frac_into_with_bounds(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    lon_b: Option<&[f64]>,
    lat_b: Option<&[f64]>,
    opts: MaskOptions,
    out: &mut [f32],
) -> Result<(), CoreError> {
    mask_rectilinear_3d_frac_planes_into_generic_bounds::<f32>(
        regions, lon, lat, lon_b, lat_b, opts, None, out,
    )
}

/// Computes `f32` fractional overlap weights ONLY for `active_indices` with optional explicit 1D bounds.
#[expect(
    clippy::too_many_arguments,
    reason = "public f32 rectilinear fractional subset API preserves flat grid, optional bounds, active indices, and output slice"
)]
pub fn mask_rectilinear_3d_frac_subset_into_with_bounds(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    lon_b: Option<&[f64]>,
    lat_b: Option<&[f64]>,
    opts: MaskOptions,
    active_indices: &[usize],
    out: &mut [f32],
) -> Result<(), CoreError> {
    mask_rectilinear_3d_frac_planes_into_generic_bounds::<f32>(
        regions,
        lon,
        lat,
        lon_b,
        lat_b,
        opts,
        Some(active_indices),
        out,
    )
}

/// Active region indices (`f32`) with optional explicit 1D bounds.
pub fn active_rectilinear_frac_regions_with_bounds(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    lon_b: Option<&[f64]>,
    lat_b: Option<&[f64]>,
    opts: MaskOptions,
) -> Result<Vec<usize>, CoreError> {
    active_rectilinear_frac_regions_generic_bounds::<f32>(regions, lon, lat, lon_b, lat_b, opts)
}

/// Active region indices (`f64`) with optional explicit 1D bounds.
pub fn active_rectilinear_frac_f64_regions_with_bounds(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    lon_b: Option<&[f64]>,
    lat_b: Option<&[f64]>,
    opts: MaskOptions,
) -> Result<Vec<usize>, CoreError> {
    active_rectilinear_frac_regions_generic_bounds::<f64>(regions, lon, lat, lon_b, lat_b, opts)
}

/// Computes dense `f64` fractional overlap weights with optional explicit 1D bounds.
pub fn mask_rectilinear_3d_frac_f64_with_bounds(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    lon_b: Option<&[f64]>,
    lat_b: Option<&[f64]>,
    opts: MaskOptions,
) -> Result<Vec<f64>, CoreError> {
    mask_rectilinear_3d_frac_generic_bounds::<f64>(regions, lon, lat, lon_b, lat_b, opts)
}

/// Computes `f64` fractional overlap weights directly into `out` with optional explicit 1D bounds.
pub fn mask_rectilinear_3d_frac_f64_into_with_bounds(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    lon_b: Option<&[f64]>,
    lat_b: Option<&[f64]>,
    opts: MaskOptions,
    out: &mut [f64],
) -> Result<(), CoreError> {
    mask_rectilinear_3d_frac_planes_into_generic_bounds::<f64>(
        regions, lon, lat, lon_b, lat_b, opts, None, out,
    )
}

/// Computes `f64` fractional overlap weights ONLY for `active_indices` with optional explicit 1D bounds.
#[expect(
    clippy::too_many_arguments,
    reason = "public f64 rectilinear fractional subset API preserves flat grid, optional bounds, active indices, and output slice"
)]
pub fn mask_rectilinear_3d_frac_f64_subset_into_with_bounds(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    lon_b: Option<&[f64]>,
    lat_b: Option<&[f64]>,
    opts: MaskOptions,
    active_indices: &[usize],
    out: &mut [f64],
) -> Result<(), CoreError> {
    mask_rectilinear_3d_frac_planes_into_generic_bounds::<f64>(
        regions,
        lon,
        lat,
        lon_b,
        lat_b,
        opts,
        Some(active_indices),
        out,
    )
}

/// Computes dense 3D `(region, lat, lon)` analytical fractional overlap weights (`f32`) in `[0.0, 1.0]`.
pub fn mask_rectilinear_3d_frac(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
) -> Result<Vec<f32>, CoreError> {
    mask_rectilinear_3d_frac_generic::<f32>(regions, lon, lat, opts)
}

/// Computes dense 3D `(region, lat, lon)` analytical fractional overlap weights (`f32`) directly into `out`.
pub fn mask_rectilinear_3d_frac_into(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
    out: &mut [f32],
) -> Result<(), CoreError> {
    mask_rectilinear_3d_frac_planes_into_generic::<f32>(regions, lon, lat, opts, None, out)
}

/// Computes `f32` analytical fractional overlap weights ONLY for `active_indices`, writing directly
/// into caller-allocated `out` of shape `(active_indices.len(), n_lat, n_lon)`.
pub fn mask_rectilinear_3d_frac_subset_into(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
    active_indices: &[usize],
    out: &mut [f32],
) -> Result<(), CoreError> {
    mask_rectilinear_3d_frac_planes_into_generic::<f32>(
        regions,
        lon,
        lat,
        opts,
        Some(active_indices),
        out,
    )
}

/// Fast early-exit detection of active (non-zero `f32` fractional overlap) region indices over a
/// 1D rectilinear `(lon, lat)` grid with zero dense-plane allocation.
pub fn active_rectilinear_frac_regions(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
) -> Result<Vec<usize>, CoreError> {
    active_rectilinear_frac_regions_generic::<f32>(regions, lon, lat, opts)
}

/// Fast early-exit detection of active (non-zero `f64` fractional overlap) region indices over a
/// 1D rectilinear `(lon, lat)` grid with zero dense-plane allocation.
pub fn active_rectilinear_frac_f64_regions(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
) -> Result<Vec<usize>, CoreError> {
    active_rectilinear_frac_regions_generic::<f64>(regions, lon, lat, opts)
}

/// Computes analytical 3D `(active_region, lat, lon)` fractional overlap weights (`f32`) for non-empty
/// regions (`drop=True` native fast-path), returning `(active_region_indices, packed_planes)`.
pub fn mask_rectilinear_3d_frac_active(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
) -> Result<(Vec<usize>, Vec<f32>), CoreError> {
    mask_rectilinear_3d_frac_active_generic::<f32>(regions, lon, lat, opts)
}

/// Computes native `f64` dense 3D `(region, lat, lon)` analytical fractional overlap weights in `[0.0, 1.0]`
/// without `f32` truncation (`< 1e-14` area conservation).
pub fn mask_rectilinear_3d_frac_f64(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
) -> Result<Vec<f64>, CoreError> {
    mask_rectilinear_3d_frac_generic::<f64>(regions, lon, lat, opts)
}

/// Computes native `f64` dense 3D `(region, lat, lon)` analytical fractional overlap weights directly into `out`.
pub fn mask_rectilinear_3d_frac_f64_into(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
    out: &mut [f64],
) -> Result<(), CoreError> {
    mask_rectilinear_3d_frac_planes_into_generic::<f64>(regions, lon, lat, opts, None, out)
}

/// Computes native `f64` analytical fractional overlap weights ONLY for `active_indices`, writing
/// directly into caller-allocated `out` of shape `(active_indices.len(), n_lat, n_lon)`.
pub fn mask_rectilinear_3d_frac_f64_subset_into(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
    active_indices: &[usize],
    out: &mut [f64],
) -> Result<(), CoreError> {
    mask_rectilinear_3d_frac_planes_into_generic::<f64>(
        regions,
        lon,
        lat,
        opts,
        Some(active_indices),
        out,
    )
}

/// Computes native `f64` analytical 3D `(active_region, lat, lon)` fractional overlap weights
/// (`drop=True` fast-path), returning `(active_region_indices, packed_planes)`.
pub fn mask_rectilinear_3d_frac_f64_active(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
) -> Result<(Vec<usize>, Vec<f64>), CoreError> {
    mask_rectilinear_3d_frac_active_generic::<f64>(regions, lon, lat, opts)
}

/// Computes dense 2D `i32` region-index mask (`-1` sentinel) over 1D rectilinear `(lon, lat)`
/// selecting only cells whose analytical overlap fraction satisfies `min_frac`.
pub fn mask_rectilinear_i32_min_frac(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    min_frac: f64,
    opts: MaskOptions,
) -> Result<Vec<i32>, CoreError> {
    validate_min_frac(min_frac)?;
    let total = lat
        .len()
        .checked_mul(lon.len())
        .ok_or_else(|| CoreError::InvalidGrid("grid size overflow".to_string()))?;
    let mut out = vec![-1i32; total];
    mask_rectilinear_i32_min_frac_into(regions, lon, lat, min_frac, opts, &mut out)?;
    Ok(out)
}

/// Computes dense 2D `i32` region-index mask (`-1` sentinel) directly into `out` using `min_frac`.
pub fn mask_rectilinear_i32_min_frac_into(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    min_frac: f64,
    opts: MaskOptions,
    out: &mut [i32],
) -> Result<(), CoreError> {
    validate_min_frac(min_frac)?;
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
    let lon_edges = infer_cell_edges(lon, None)?;
    let lat_edges = infer_lat_edges(lat)?;
    if total == 0 {
        return Ok(());
    }
    out.fill(-1);
    if regions.is_empty() {
        return Ok(());
    }

    let lon_asc = n_lon < 2 || lon[1] > lon[0];
    let (grid_lon_min, grid_lon_max) = if lon_asc {
        (lon_edges[0].0, lon_edges[n_lon - 1].1)
    } else {
        (lon_edges[n_lon - 1].0, lon_edges[0].1)
    };

    let spatial = regions.spatial_index();
    let parts = spatial.parts();
    let ranks = compute_region_ranks(regions, opts);

    let eval_row = |row_idx: usize,
                    row_out: &mut [i32],
                    scratch: &mut FracScratch,
                    candidates: &mut Vec<u32>,
                    reg_parts: &mut Vec<(u32, u32)>,
                    best_rank: &mut Vec<u32>| {
        let (cy0, cy1) = lat_edges[row_idx];
        spatial.query_candidates_into(
            grid_lon_min,
            cy0,
            grid_lon_max,
            cy1,
            opts.wrap_lon,
            candidates,
        );
        if candidates.is_empty() {
            return;
        }
        reg_parts.clear();
        for &p_idx in candidates.iter() {
            reg_parts.push((parts[p_idx as usize].region_idx, p_idx));
        }
        reg_parts.sort_unstable();

        best_rank.resize(n_lon, u32::MAX);
        best_rank.fill(u32::MAX);
        scratch.region_frac.resize(n_lon, 0.0);

        let mut i = 0usize;
        while i < reg_parts.len() {
            let reg_idx = reg_parts[i].0 as usize;
            let rank = ranks[reg_idx];
            let reg_i32 = reg_idx as i32;
            scratch.region_frac.fill(0.0);
            while i < reg_parts.len() && reg_parts[i].0 as usize == reg_idx {
                let part = &parts[reg_parts[i].1 as usize];
                eval_part_row_frac(
                    regions,
                    part,
                    cy0,
                    cy1,
                    &lon_edges,
                    lon_asc,
                    grid_lon_min,
                    grid_lon_max,
                    opts,
                    scratch,
                );
                i += 1;
            }
            for (c, &val) in scratch.region_frac.iter().enumerate() {
                if min_frac_passes(val, min_frac) && rank < best_rank[c] {
                    best_rank[c] = rank;
                    row_out[c] = reg_i32;
                }
            }
        }
    };

    if should_parallelize_work(n_lat, total, opts) {
        parallel::par_for_each_chunk_mut_with_init(
            out,
            n_lon,
            || {
                (
                    FracScratch::default(),
                    Vec::<u32>::new(),
                    Vec::<(u32, u32)>::new(),
                    Vec::<u32>::new(),
                )
            },
            |(scratch, candidates, reg_parts, best_rank), row_idx, row_out| {
                eval_row(row_idx, row_out, scratch, candidates, reg_parts, best_rank);
            },
        );
    } else {
        let mut scratch = FracScratch::default();
        let mut candidates = Vec::new();
        let mut reg_parts = Vec::new();
        let mut best_rank = Vec::new();
        for (row_idx, row_out) in out.chunks_exact_mut(n_lon).enumerate() {
            eval_row(
                row_idx,
                row_out,
                &mut scratch,
                &mut candidates,
                &mut reg_parts,
                &mut best_rank,
            );
        }
    }

    Ok(())
}

/// Computes dense 3D `(region, lat, lon)` boolean (`0`/`1` `u8`) mask over 1D rectilinear `(lon, lat)`
/// selecting only cells whose analytical overlap fraction satisfies `min_frac`.
pub fn mask_rectilinear_3d_bool_min_frac(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    min_frac: f64,
    opts: MaskOptions,
) -> Result<Vec<u8>, CoreError> {
    validate_min_frac(min_frac)?;
    let plane = lat
        .len()
        .checked_mul(lon.len())
        .ok_or_else(|| CoreError::InvalidGrid("grid plane size overflow".to_string()))?;
    let total = regions
        .len()
        .checked_mul(plane)
        .ok_or_else(|| CoreError::InvalidGrid("3D min_frac mask size overflow".to_string()))?;
    let mut out = vec![0u8; total];
    mask_rectilinear_3d_bool_min_frac_into(regions, lon, lat, min_frac, opts, &mut out)?;
    Ok(out)
}

/// Computes dense 3D `(region, lat, lon)` boolean (`0`/`1` `u8`) mask directly into `out` using `min_frac`.
pub fn mask_rectilinear_3d_bool_min_frac_into(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    min_frac: f64,
    opts: MaskOptions,
    out: &mut [u8],
) -> Result<(), CoreError> {
    validate_min_frac(min_frac)?;
    mask_rectilinear_3d_frac_planes_into_target(
        regions,
        lon,
        lat,
        None,
        None,
        opts,
        None,
        out,
        MinFracBoolTarget(min_frac),
    )
}

/// Computes `0`/`1` `u8` `min_frac`-filtered masks ONLY for `active_indices` directly into `out`.
pub fn mask_rectilinear_3d_bool_min_frac_subset_into(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    min_frac: f64,
    opts: MaskOptions,
    active_indices: &[usize],
    out: &mut [u8],
) -> Result<(), CoreError> {
    validate_min_frac(min_frac)?;
    mask_rectilinear_3d_frac_planes_into_target(
        regions,
        lon,
        lat,
        None,
        None,
        opts,
        Some(active_indices),
        out,
        MinFracBoolTarget(min_frac),
    )
}

/// Fast early-exit detection of active region indices satisfying `min_frac` over 1D rectilinear `(lon, lat)`.
pub fn active_rectilinear_min_frac_regions(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    min_frac: f64,
    opts: MaskOptions,
) -> Result<Vec<usize>, CoreError> {
    validate_min_frac(min_frac)?;
    active_rectilinear_frac_regions_target(
        regions,
        lon,
        lat,
        None,
        None,
        opts,
        MinFracBoolTarget(min_frac),
    )
}

/// Computes packed 3D `(active_region, lat, lon)` `0`/`1` `u8` mask using `min_frac` (`drop=True` fast-path).
pub fn mask_rectilinear_3d_bool_min_frac_active(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    min_frac: f64,
    opts: MaskOptions,
) -> Result<(Vec<usize>, Vec<u8>), CoreError> {
    validate_min_frac(min_frac)?;
    let active = active_rectilinear_min_frac_regions(regions, lon, lat, min_frac, opts)?;
    if active.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let plane = lat
        .len()
        .checked_mul(lon.len())
        .ok_or_else(|| CoreError::InvalidGrid("grid plane size overflow".to_string()))?;
    let total = active.len().checked_mul(plane).ok_or_else(|| {
        CoreError::InvalidGrid("3D active min_frac mask size overflow".to_string())
    })?;
    let mut out = vec![0u8; total];
    mask_rectilinear_3d_bool_min_frac_subset_into(
        regions, lon, lat, min_frac, opts, &active, &mut out,
    )?;
    Ok((active, out))
}

fn mask_rectilinear_3d_frac_generic<T: FracFloat>(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
) -> Result<Vec<T>, CoreError> {
    mask_rectilinear_3d_frac_generic_bounds(regions, lon, lat, None, None, opts)
}

fn mask_rectilinear_3d_frac_generic_bounds<T: FracFloat>(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    lon_b: Option<&[f64]>,
    lat_b: Option<&[f64]>,
    opts: MaskOptions,
) -> Result<Vec<T>, CoreError> {
    let plane = lat
        .len()
        .checked_mul(lon.len())
        .ok_or_else(|| CoreError::InvalidGrid("grid plane size overflow".to_string()))?;
    let total = regions
        .len()
        .checked_mul(plane)
        .ok_or_else(|| CoreError::InvalidGrid("3D fractional mask size overflow".to_string()))?;
    let mut out = vec![T::zero(); total];
    mask_rectilinear_3d_frac_planes_into_generic_bounds::<T>(
        regions, lon, lat, lon_b, lat_b, opts, None, &mut out,
    )?;
    Ok(out)
}

fn mask_rectilinear_3d_frac_planes_into_generic<T: FracFloat>(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
    subset: Option<&[usize]>,
    out: &mut [T],
) -> Result<(), CoreError> {
    mask_rectilinear_3d_frac_planes_into_generic_bounds(
        regions, lon, lat, None, None, opts, subset, out,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "generic rectilinear fractional dispatcher forwards grid coordinates, optional bounds, active subset, and output buffer"
)]
fn mask_rectilinear_3d_frac_planes_into_generic_bounds<T: FracFloat>(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    lon_b: Option<&[f64]>,
    lat_b: Option<&[f64]>,
    opts: MaskOptions,
    subset: Option<&[usize]>,
    out: &mut [T],
) -> Result<(), CoreError> {
    mask_rectilinear_3d_frac_planes_into_target(
        regions,
        lon,
        lat,
        lon_b,
        lat_b,
        opts,
        subset,
        out,
        FracScalarTarget,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "rectilinear fractional target writer accepts grid coordinates, optional bounds, options, active subset, and output slice"
)]
fn mask_rectilinear_3d_frac_planes_into_target<Out, Target>(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    lon_b: Option<&[f64]>,
    lat_b: Option<&[f64]>,
    opts: MaskOptions,
    subset: Option<&[usize]>,
    out: &mut [Out],
    target: Target,
) -> Result<(), CoreError>
where
    Out: Copy + Send + Sync,
    Target: FracRowTarget<Out>,
{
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
        .ok_or_else(|| CoreError::InvalidGrid("3D fractional mask size overflow".to_string()))?;
    if out.len() != total {
        return Err(CoreError::InvalidGrid(format!(
            "output slice length ({}) does not match out_regions * n_lat * n_lon ({})",
            out.len(),
            total
        )));
    }

    let (lon_edges, lat_edges) = resolve_rectilinear_edges(lon, lat, lon_b, lat_b)?;

    if total == 0 {
        return Ok(());
    }

    let lon_asc = n_lon < 2 || lon_edges[1].0 >= lon_edges[0].0;
    let lat_asc = n_lat < 2 || lat_edges[1].0 >= lat_edges[0].0;
    let (grid_lon_min, grid_lon_max) = if lon_asc {
        (lon_edges[0].0, lon_edges[n_lon - 1].1)
    } else {
        (lon_edges[n_lon - 1].0, lon_edges[0].1)
    };
    let (grid_lat_min, grid_lat_max) = if lat_asc {
        (lat_edges[0].0, lat_edges[n_lat - 1].1)
    } else {
        (lat_edges[n_lat - 1].0, lat_edges[0].1)
    };

    let spatial = regions.spatial_index();
    let arena = regions.arena();
    let region_at = |plane_idx: usize| -> usize { subset.map_or(plane_idx, |s| s[plane_idx]) };

    if opts.parallel && out_regions >= 8 {
        parallel::par_for_each_chunk_mut_with_init(
            out,
            plane,
            FracScratch::default,
            |scratch, plane_idx, plane_out| {
                let reg_idx = region_at(plane_idx);
                if !region_may_intersect_grid(
                    regions,
                    reg_idx,
                    grid_lon_min,
                    grid_lon_max,
                    grid_lat_min,
                    grid_lat_max,
                    opts.wrap_lon,
                ) {
                    plane_out.fill(target.zero());
                    return;
                }
                let rec = &arena.regions[reg_idx];
                let p_start = rec.part_start as usize;
                let p_end = p_start + rec.part_count as usize;
                for (row_idx, row_out) in plane_out.chunks_exact_mut(n_lon).enumerate() {
                    let (cy0, cy1) = lat_edges[row_idx];
                    let row_hits_any_part = (p_start..p_end).any(|p_idx| {
                        let part = &spatial.parts()[p_idx];
                        part.bbox.max_lat >= cy0 && part.bbox.min_lat <= cy1
                    });
                    if !row_hits_any_part {
                        row_out.fill(target.zero());
                        continue;
                    }
                    scratch.region_frac.resize(n_lon, 0.0);
                    scratch.region_frac.fill(0.0);
                    for p_idx in p_start..p_end {
                        let part = &spatial.parts()[p_idx];
                        eval_part_row_frac(
                            regions,
                            part,
                            cy0,
                            cy1,
                            &lon_edges,
                            lon_asc,
                            grid_lon_min,
                            grid_lon_max,
                            opts,
                            scratch,
                        );
                    }
                    for (dst, &val) in row_out.iter_mut().zip(scratch.region_frac.iter()) {
                        *dst = target.convert(val);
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
                grid_lon_min,
                grid_lon_max,
                grid_lat_min,
                grid_lat_max,
                opts.wrap_lon,
            ) {
                let chunk = n_lon.max(4096);
                parallel::par_for_each_chunk_mut(plane_out, chunk, |_, c| c.fill(target.zero()));
                continue;
            }
            let rec = &arena.regions[reg_idx];
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            parallel::par_for_each_chunk_mut_with_init(
                plane_out,
                n_lon,
                FracScratch::default,
                |scratch, row_idx, row_out| {
                    let (cy0, cy1) = lat_edges[row_idx];
                    let row_hits_any_part = (p_start..p_end).any(|p_idx| {
                        let part = &spatial.parts()[p_idx];
                        part.bbox.max_lat >= cy0 && part.bbox.min_lat <= cy1
                    });
                    if !row_hits_any_part {
                        row_out.fill(target.zero());
                        return;
                    }
                    scratch.region_frac.resize(n_lon, 0.0);
                    scratch.region_frac.fill(0.0);
                    for p_idx in p_start..p_end {
                        let part = &spatial.parts()[p_idx];
                        eval_part_row_frac(
                            regions,
                            part,
                            cy0,
                            cy1,
                            &lon_edges,
                            lon_asc,
                            grid_lon_min,
                            grid_lon_max,
                            opts,
                            scratch,
                        );
                    }
                    for (dst, &val) in row_out.iter_mut().zip(scratch.region_frac.iter()) {
                        *dst = target.convert(val);
                    }
                },
            );
        }
    } else {
        let mut scratch = FracScratch::default();
        for (plane_idx, plane_out) in out.chunks_exact_mut(plane).enumerate() {
            let reg_idx = region_at(plane_idx);
            if !region_may_intersect_grid(
                regions,
                reg_idx,
                grid_lon_min,
                grid_lon_max,
                grid_lat_min,
                grid_lat_max,
                opts.wrap_lon,
            ) {
                plane_out.fill(target.zero());
                continue;
            }
            let rec = &arena.regions[reg_idx];
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            for (row_idx, row_out) in plane_out.chunks_exact_mut(n_lon).enumerate() {
                let (cy0, cy1) = lat_edges[row_idx];
                let row_hits_any_part = (p_start..p_end).any(|p_idx| {
                    let part = &spatial.parts()[p_idx];
                    part.bbox.max_lat >= cy0 && part.bbox.min_lat <= cy1
                });
                if !row_hits_any_part {
                    row_out.fill(target.zero());
                    continue;
                }
                scratch.region_frac.resize(n_lon, 0.0);
                scratch.region_frac.fill(0.0);
                for p_idx in p_start..p_end {
                    let part = &spatial.parts()[p_idx];
                    eval_part_row_frac(
                        regions,
                        part,
                        cy0,
                        cy1,
                        &lon_edges,
                        lon_asc,
                        grid_lon_min,
                        grid_lon_max,
                        opts,
                        &mut scratch,
                    );
                }
                for (dst, &val) in row_out.iter_mut().zip(scratch.region_frac.iter()) {
                    *dst = target.convert(val);
                }
            }
        }
    }

    Ok(())
}

fn active_rectilinear_frac_regions_generic<T: FracFloat>(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
) -> Result<Vec<usize>, CoreError> {
    active_rectilinear_frac_regions_generic_bounds::<T>(regions, lon, lat, None, None, opts)
}

fn active_rectilinear_frac_regions_generic_bounds<T: FracFloat>(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    lon_b: Option<&[f64]>,
    lat_b: Option<&[f64]>,
    opts: MaskOptions,
) -> Result<Vec<usize>, CoreError> {
    active_rectilinear_frac_regions_target::<T, FracScalarTarget>(
        regions,
        lon,
        lat,
        lon_b,
        lat_b,
        opts,
        FracScalarTarget,
    )
}

fn active_rectilinear_frac_regions_target<Out, Target>(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    lon_b: Option<&[f64]>,
    lat_b: Option<&[f64]>,
    opts: MaskOptions,
    target: Target,
) -> Result<Vec<usize>, CoreError>
where
    Out: Copy + Send + Sync,
    Target: FracRowTarget<Out>,
{
    let n_regions = regions.len();
    let n_lat = lat.len();
    let n_lon = lon.len();
    let plane = n_lat
        .checked_mul(n_lon)
        .ok_or_else(|| CoreError::InvalidGrid("grid plane size overflow".to_string()))?;

    let (lon_edges, lat_edges) = resolve_rectilinear_edges(lon, lat, lon_b, lat_b)?;

    if n_regions == 0 || plane == 0 {
        return Ok(Vec::new());
    }

    let lon_asc = n_lon < 2 || lon_edges[1].0 >= lon_edges[0].0;
    let lat_asc = n_lat < 2 || lat_edges[1].0 >= lat_edges[0].0;
    let (grid_lon_min, grid_lon_max) = if lon_asc {
        (lon_edges[0].0, lon_edges[n_lon - 1].1)
    } else {
        (lon_edges[n_lon - 1].0, lon_edges[0].1)
    };
    let (grid_lat_min, grid_lat_max) = if lat_asc {
        (lat_edges[0].0, lat_edges[n_lat - 1].1)
    } else {
        (lat_edges[n_lat - 1].0, lat_edges[0].1)
    };

    let candidate_regions: Vec<usize> = (0..n_regions)
        .filter(|&r| {
            region_may_intersect_grid(
                regions,
                r,
                grid_lon_min,
                grid_lon_max,
                grid_lat_min,
                grid_lat_max,
                opts.wrap_lon,
            )
        })
        .collect();
    if candidate_regions.is_empty() {
        return Ok(Vec::new());
    }

    let spatial = regions.spatial_index();
    let arena = regions.arena();

    let eval_row_hits =
        |p_start: usize, p_end: usize, row_idx: usize, scratch: &mut FracScratch| -> bool {
            let (cy0, cy1) = lat_edges[row_idx];
            let row_hits_any_part = (p_start..p_end).any(|p_idx| {
                let part = &spatial.parts()[p_idx];
                part.bbox.max_lat >= cy0 && part.bbox.min_lat <= cy1
            });
            if !row_hits_any_part {
                return false;
            }
            scratch.region_frac.resize(n_lon, 0.0);
            scratch.region_frac.fill(0.0);
            for p_idx in p_start..p_end {
                let part = &spatial.parts()[p_idx];
                eval_part_row_frac(
                    regions,
                    part,
                    cy0,
                    cy1,
                    &lon_edges,
                    lon_asc,
                    grid_lon_min,
                    grid_lon_max,
                    opts,
                    scratch,
                );
            }
            scratch.region_frac.iter().any(|&v| target.passes(v))
        };

    let is_region_active = |reg_idx: usize, scratch: &mut FracScratch| -> bool {
        let rec = &arena.regions[reg_idx];
        let p_start = rec.part_start as usize;
        let p_end = p_start + rec.part_count as usize;
        for p_idx in p_start..p_end {
            let part = &spatial.parts()[p_idx];
            let (r0, r1) =
                overlapping_cell_range(&lat_edges, part.bbox.min_lat, part.bbox.max_lat, lat_asc);
            if r0 < r1 {
                let mid = r0 + (r1 - r0) / 2;
                if eval_row_hits(p_start, p_end, mid, scratch) {
                    return true;
                }
                for row_idx in r0..r1 {
                    if row_idx == mid {
                        continue;
                    }
                    if eval_row_hits(p_start, p_end, row_idx, scratch) {
                        return true;
                    }
                }
            }
        }
        false
    };

    if opts.parallel && candidate_regions.len() >= 8 {
        let flags = parallel::par_map_collect_with_init(
            candidate_regions.len(),
            FracScratch::default,
            |scratch, i| is_region_active(candidate_regions[i], scratch),
        );
        Ok(candidate_regions
            .into_iter()
            .zip(flags)
            .filter_map(|(reg_idx, active)| active.then_some(reg_idx))
            .collect())
    } else {
        let mut scratch = FracScratch::default();
        Ok(candidate_regions
            .into_iter()
            .filter(|&reg_idx| is_region_active(reg_idx, &mut scratch))
            .collect())
    }
}

fn mask_rectilinear_3d_frac_active_generic<T: FracFloat>(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
) -> Result<(Vec<usize>, Vec<T>), CoreError> {
    let active = active_rectilinear_frac_regions_generic::<T>(regions, lon, lat, opts)?;
    if active.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let plane = lat
        .len()
        .checked_mul(lon.len())
        .ok_or_else(|| CoreError::InvalidGrid("grid plane size overflow".to_string()))?;
    let total = active.len().checked_mul(plane).ok_or_else(|| {
        CoreError::InvalidGrid("3D active fractional mask size overflow".to_string())
    })?;
    let mut out = vec![T::zero(); total];
    mask_rectilinear_3d_frac_planes_into_generic::<T>(
        regions,
        lon,
        lat,
        opts,
        Some(&active),
        &mut out,
    )?;
    Ok((active, out))
}

/// Computes CSR sparse 3D analytical fractional overlap weights.
pub fn mask_rectilinear_3d_sparse_frac(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
) -> Result<SparseMask3D, CoreError> {
    mask_rectilinear_3d_sparse_frac_inner(regions, lon, lat, None, None, None, opts)
}

/// Computes CSR sparse 3D analytical fractional overlap weights with optional explicit 1D bounds.
pub fn mask_rectilinear_3d_sparse_frac_with_bounds(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    lon_b: Option<&[f64]>,
    lat_b: Option<&[f64]>,
    opts: MaskOptions,
) -> Result<SparseMask3D, CoreError> {
    mask_rectilinear_3d_sparse_frac_inner(regions, lon, lat, lon_b, lat_b, None, opts)
}

/// Computes CSR sparse 3D boolean mask filtered by `min_frac` analytical overlap threshold.
pub fn mask_rectilinear_3d_sparse_min_frac(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    min_frac: f64,
    opts: MaskOptions,
) -> Result<SparseMask3D, CoreError> {
    validate_min_frac(min_frac)?;
    mask_rectilinear_3d_sparse_frac_inner(regions, lon, lat, None, None, Some(min_frac), opts)
}

fn mask_rectilinear_3d_sparse_frac_inner(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    lon_b: Option<&[f64]>,
    lat_b: Option<&[f64]>,
    min_frac: Option<f64>,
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

    let (lon_edges, lat_edges) = resolve_rectilinear_edges(lon, lat, lon_b, lat_b)?;

    if n_regions == 0 || plane == 0 {
        return Ok(SparseMask3D::empty(
            n_regions,
            n_lat,
            n_lon,
            min_frac.is_none(),
        ));
    }

    let lon_asc = n_lon < 2 || lon_edges[1].0 >= lon_edges[0].0;
    let lat_asc = n_lat < 2 || lat_edges[1].0 >= lat_edges[0].0;
    let (grid_lon_min, grid_lon_max) = if lon_asc {
        (lon_edges[0].0, lon_edges[n_lon - 1].1)
    } else {
        (lon_edges[n_lon - 1].0, lon_edges[0].1)
    };
    let (grid_lat_min, grid_lat_max) = if lat_asc {
        (lat_edges[0].0, lat_edges[n_lat - 1].1)
    } else {
        (lat_edges[n_lat - 1].0, lat_edges[0].1)
    };

    let spatial = regions.spatial_index();
    let arena = regions.arena();

    let compute_region = |reg_idx: usize, scratch: &mut FracScratch| -> (Vec<u32>, Vec<f32>) {
        if !region_may_intersect_grid(
            regions,
            reg_idx,
            grid_lon_min,
            grid_lon_max,
            grid_lat_min,
            grid_lat_max,
            opts.wrap_lon,
        ) {
            return (Vec::new(), Vec::new());
        }

        let rec = &arena.regions[reg_idx];
        let p_start = rec.part_start as usize;
        let p_end = p_start + rec.part_count as usize;

        scratch.row_spans.clear();
        scratch.region_lon_spans.clear();
        for p_idx in p_start..p_end {
            let part = &spatial.parts()[p_idx];
            let (r0, r1) =
                overlapping_cell_range(&lat_edges, part.bbox.min_lat, part.bbox.max_lat, lat_asc);
            if r0 >= r1 {
                continue;
            }
            let wrap = opts.wrap_lon || part.pole_mode != PoleMode::None;
            let shifts = lon_wrap_shift_range(
                part.bbox.min_lon,
                part.bbox.max_lon,
                grid_lon_min,
                grid_lon_max,
                wrap,
            );
            if shifts.is_empty() {
                continue;
            }
            let before_lon = scratch.region_lon_spans.len();
            push_part_lon_spans(
                part,
                &lon_edges,
                lon_asc,
                shifts,
                wrap,
                &mut scratch.region_lon_spans,
            );
            if scratch.region_lon_spans.len() > before_lon {
                scratch.row_spans.push((r0, r1));
            }
        }
        merge_index_spans(&mut scratch.row_spans);
        merge_index_spans(&mut scratch.region_lon_spans);
        if scratch.row_spans.is_empty() || scratch.region_lon_spans.is_empty() {
            return (Vec::new(), Vec::new());
        }

        #[cfg(test)]
        test_scan_stats::record_region();

        if scratch.region_frac.len() < n_lon {
            scratch.region_frac.resize(n_lon, 0.0);
        }

        let mut cells = Vec::new();
        let mut weights = Vec::new();

        for r_span_idx in 0..scratch.row_spans.len() {
            let (r0, r1) = scratch.row_spans[r_span_idx];
            for row_idx in r0..r1 {
                let (cy0, cy1) = lat_edges[row_idx];
                #[cfg(test)]
                test_scan_stats::record_row();
                for p_idx in p_start..p_end {
                    let part = &spatial.parts()[p_idx];
                    if part.bbox.max_lat < cy0 || part.bbox.min_lat > cy1 {
                        continue;
                    }
                    eval_part_row_frac(
                        regions,
                        part,
                        cy0,
                        cy1,
                        &lon_edges,
                        lon_asc,
                        grid_lon_min,
                        grid_lon_max,
                        opts,
                        scratch,
                    );
                }
                let row_base = row_idx * n_lon;
                if let Some(mf) = min_frac {
                    for &(c0, c1) in &scratch.region_lon_spans {
                        #[cfg(test)]
                        test_scan_stats::record_region_cols(c1 - c0);
                        for c in c0..c1 {
                            let w = scratch.region_frac[c];
                            scratch.region_frac[c] = 0.0;
                            if min_frac_passes(w, mf) {
                                cells.push((row_base + c) as u32);
                            }
                        }
                    }
                } else {
                    for &(c0, c1) in &scratch.region_lon_spans {
                        #[cfg(test)]
                        test_scan_stats::record_region_cols(c1 - c0);
                        for c in c0..c1 {
                            let w = scratch.region_frac[c];
                            scratch.region_frac[c] = 0.0;
                            let wf = w as f32;
                            if wf > 0.0 {
                                cells.push((row_base + c) as u32);
                                weights.push(wf);
                            }
                        }
                    }
                }
            }
        }
        (cells, weights)
    };

    let per_region: Vec<(Vec<u32>, Vec<f32>)> = if opts.parallel && n_regions >= 4 {
        parallel::par_map_collect_with_init(n_regions, FracScratch::default, |scratch, reg_idx| {
            compute_region(reg_idx, scratch)
        })
    } else {
        let mut scratch = FracScratch::default();
        (0..n_regions)
            .map(|reg_idx| compute_region(reg_idx, &mut scratch))
            .collect()
    };

    let total_nnz: usize = per_region.iter().map(|(c, _)| c.len()).sum();
    let mut indptr = Vec::with_capacity(n_regions + 1);
    let mut cell_indices = Vec::with_capacity(total_nnz);
    let mut weights = if min_frac.is_none() {
        Some(Vec::with_capacity(total_nnz))
    } else {
        None
    };
    indptr.push(0);
    for (c, w) in per_region {
        cell_indices.extend_from_slice(&c);
        if let Some(ref mut ws) = weights {
            ws.extend_from_slice(&w);
        }
        indptr.push(cell_indices.len());
    }

    Ok(SparseMask3D {
        n_regions,
        n_lat,
        n_lon,
        indptr,
        cell_indices,
        weights,
    })
}

/// Prepared quadrilateral cell decomposed into 2 CCW triangles for exact clipping.
#[derive(Clone, Copy)]
pub(crate) struct PreparedQuad {
    pub bbox: BBox,
    pub tri_a: [(f64, f64); 3],
    pub tri_b: [(f64, f64); 3],
    pub tri_a_bbox: BBox,
    pub tri_b_bbox: BBox,
    pub area_a: f64,
    pub area_b: f64,
    pub total_area: f64,
    pub interior_pt: (f64, f64),
    pub center_lat: f64,
}

#[inline]
fn tri_cross(a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> f64 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

#[inline]
fn orient_ccw(a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> [(f64, f64); 3] {
    if tri_cross(a, b, c) < 0.0 {
        [a, c, b]
    } else {
        [a, b, c]
    }
}

#[inline]
fn tri_bbox(t: [(f64, f64); 3]) -> BBox {
    BBox::new(
        t[0].0.min(t[1].0).min(t[2].0),
        t[0].1.min(t[1].1).min(t[2].1),
        t[0].0.max(t[1].0).max(t[2].0),
        t[0].1.max(t[1].1).max(t[2].1),
    )
}

#[inline]
pub(crate) fn prepare_quad(v: [(f64, f64); 4], mode: AreaMode) -> Option<PreparedQuad> {
    for &(x, y) in &v {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
    }
    // Unwrap vertices sequentially around the quad perimeter (v0 -> v1 -> v2 -> v3).
    let x0 = v[0].0;
    let y0 = v[0].1;
    let x1 = x0 + wrap_delta_lon_180(v[1].0 - x0);
    let y1 = v[1].1;
    let x2 = x1 + wrap_delta_lon_180(v[2].0 - x1);
    let y2 = v[2].1;
    let x3 = x2 + wrap_delta_lon_180(v[3].0 - x2);
    let y3 = v[3].1;
    let x_close = x3 + wrap_delta_lon_180(x0 - x3);
    if (x_close - x0).abs() > 180.0 {
        // Quad winds 360 deg around a pole and cannot close as two planar degree-space triangles.
        return None;
    }

    let p0 = (x0, y0);
    let p1 = (x1, y1);
    let p2 = (x2, y2);
    let p3 = (x3, y3);

    let c1 = tri_cross(p0, p1, p2);
    let c2 = tri_cross(p0, p2, p3);
    let (tri_a, tri_b) = if c1 * c2 >= 0.0 {
        (orient_ccw(p0, p1, p2), orient_ccw(p0, p2, p3))
    } else {
        let d1 = tri_cross(p1, p2, p3);
        let d2 = tri_cross(p1, p3, p0);
        if d1 * d2 < 0.0 {
            // Self-intersecting bowtie quad: triangles would overlap and double-count.
            return None;
        }
        (orient_ccw(p1, p2, p3), orient_ccw(p1, p3, p0))
    };

    let area_a = clipped_poly_area(&tri_a, mode);
    let area_b = clipped_poly_area(&tri_b, mode);
    let total_area = area_a + area_b;
    if !total_area.is_finite() || total_area <= 0.0 {
        return None;
    }

    let interior_pt = if area_a >= area_b {
        (
            (tri_a[0].0 + tri_a[1].0 + tri_a[2].0) / 3.0,
            (tri_a[0].1 + tri_a[1].1 + tri_a[2].1) / 3.0,
        )
    } else {
        (
            (tri_b[0].0 + tri_b[1].0 + tri_b[2].0) / 3.0,
            (tri_b[0].1 + tri_b[1].1 + tri_b[2].1) / 3.0,
        )
    };

    let bbox = BBox::new(
        x0.min(x1).min(x2).min(x3),
        y0.min(y1).min(y2).min(y3),
        x0.max(x1).max(x2).max(x3),
        y0.max(y1).max(y2).max(y3),
    );

    Some(PreparedQuad {
        bbox,
        tri_a,
        tri_b,
        tri_a_bbox: tri_bbox(tri_a),
        tri_b_bbox: tri_bbox(tri_b),
        area_a,
        area_b,
        total_area,
        interior_pt,
        center_lat: 0.25 * (y0 + y1 + y2 + y3),
    })
}

#[inline]
pub(crate) fn curvi_quad_vertices(
    lon_b: &[f64],
    lat_b: &[f64],
    b_cols: usize,
    r: usize,
    c: usize,
) -> [(f64, f64); 4] {
    let i00 = r * b_cols + c;
    let i01 = i00 + 1;
    let i10 = (r + 1) * b_cols + c;
    let i11 = i10 + 1;
    [
        (lon_b[i00], lat_b[i00]),
        (lon_b[i01], lat_b[i01]),
        (lon_b[i11], lat_b[i11]),
        (lon_b[i10], lat_b[i10]),
    ]
}

#[inline]
fn clip_ring_half_plane_raw(
    r_lons: &[f64],
    r_lats: &[f64],
    e0: (f64, f64),
    e1: (f64, f64),
    output: &mut Vec<(f64, f64)>,
) {
    output.clear();
    let n = r_lons.len();
    if n < 3 {
        return;
    }
    let dx = e1.0 - e0.0;
    let dy = e1.1 - e0.1;
    let mut prev = (r_lons[n - 1], r_lats[n - 1]);
    let mut f_prev = dx * (prev.1 - e0.1) - dy * (prev.0 - e0.0);
    for i in 0..n {
        let curr = (r_lons[i], r_lats[i]);
        let f_curr = dx * (curr.1 - e0.1) - dy * (curr.0 - e0.0);
        if f_curr >= 0.0 {
            if f_prev < 0.0 {
                let t = (f_prev / (f_prev - f_curr)).clamp(0.0, 1.0);
                output.push((
                    prev.0 + t * (curr.0 - prev.0),
                    prev.1 + t * (curr.1 - prev.1),
                ));
            }
            output.push(curr);
        } else if f_prev >= 0.0 {
            let t = (f_prev / (f_prev - f_curr)).clamp(0.0, 1.0);
            output.push((
                prev.0 + t * (curr.0 - prev.0),
                prev.1 + t * (curr.1 - prev.1),
            ));
        }
        prev = curr;
        f_prev = f_curr;
    }
}

#[inline]
fn clip_buf_half_plane(
    input: &[(f64, f64)],
    e0: (f64, f64),
    e1: (f64, f64),
    output: &mut Vec<(f64, f64)>,
) {
    output.clear();
    let n = input.len();
    if n < 3 {
        return;
    }
    let dx = e1.0 - e0.0;
    let dy = e1.1 - e0.1;
    let mut prev = input[n - 1];
    let mut f_prev = dx * (prev.1 - e0.1) - dy * (prev.0 - e0.0);
    for &curr in input {
        let f_curr = dx * (curr.1 - e0.1) - dy * (curr.0 - e0.0);
        if f_curr >= 0.0 {
            if f_prev < 0.0 {
                let t = (f_prev / (f_prev - f_curr)).clamp(0.0, 1.0);
                output.push((
                    prev.0 + t * (curr.0 - prev.0),
                    prev.1 + t * (curr.1 - prev.1),
                ));
            }
            output.push(curr);
        } else if f_prev >= 0.0 {
            let t = (f_prev / (f_prev - f_curr)).clamp(0.0, 1.0);
            output.push((
                prev.0 + t * (curr.0 - prev.0),
                prev.1 + t * (curr.1 - prev.1),
            ));
        }
        prev = curr;
        f_prev = f_curr;
    }
}

#[derive(Clone, Copy)]
enum ClipRingSource<'a> {
    Raw(&'a [f64], &'a [f64]),
    Slice(&'a [(f64, f64)]),
}

#[inline]
fn clip_against_triangle<'a>(
    source: ClipRingSource<'_>,
    tri: [(f64, f64); 3],
    delta_x: f64,
    buf_a: &'a mut Vec<(f64, f64)>,
    buf_b: &'a mut Vec<(f64, f64)>,
) -> &'a [(f64, f64)] {
    let t0 = (tri[0].0 - delta_x, tri[0].1);
    let t1 = (tri[1].0 - delta_x, tri[1].1);
    let t2 = (tri[2].0 - delta_x, tri[2].1);

    match source {
        ClipRingSource::Raw(r_lons, r_lats) => {
            clip_ring_half_plane_raw(r_lons, r_lats, t0, t1, buf_a);
        }
        ClipRingSource::Slice(ring_pts) => {
            clip_buf_half_plane(ring_pts, t0, t1, buf_a);
        }
    }
    if buf_a.len() < 3 {
        return &[];
    }
    clip_buf_half_plane(buf_a, t1, t2, buf_b);
    if buf_b.len() < 3 {
        return &[];
    }
    clip_buf_half_plane(buf_b, t2, t0, buf_a);
    if buf_a.len() < 3 {
        &[]
    } else {
        buf_a.as_slice()
    }
}

/// Small degree-space padding applied around `8x8` curvilinear tile bounding boxes before
/// pre-clipping candidate rings so edges collinear with tile boundaries are never dropped.
const TILE_CLIP_PAD: f64 = 1e-9;

#[derive(Clone, Copy)]
struct RingClipMeta {
    is_hole: bool,
    pole_mode: PoleMode,
    orient_sign: f64,
    delta: f64,
    /// Ring bounding box already shifted by `delta` into tile/quad longitude space.
    shifted_bbox: BBox,
}

/// Metadata for a single polygon ring pre-clipped to a padded `8x8` curvilinear tile bounding box
/// for a specific longitude wrap shift `delta` (`k * 360.0`).
#[derive(Clone, Copy)]
struct ClippedTileRing {
    v_start: usize,
    v_len: usize,
    meta: RingClipMeta,
}

/// Metadata for a single `PreparedPart` whose rings have been pre-clipped to a tile bounding box.
#[derive(Clone, Copy)]
struct ClippedTilePart {
    part_idx: u32,
    ring_start: usize,
    ring_len: usize,
}

/// Reusable per-thread scratch buffers for tile-level ring pre-clipping and per-cell triangle
/// clipping across `8x8` curvilinear fractional kernels.
#[derive(Default)]
pub(crate) struct CurvilinearTileClipScratch {
    buf_a: Vec<(f64, f64)>,
    buf_b: Vec<(f64, f64)>,
    row_buf: Vec<(f64, f64)>,
    verts: Vec<(f64, f64)>,
    rings: Vec<ClippedTileRing>,
    parts: Vec<ClippedTilePart>,
}

impl CurvilinearTileClipScratch {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }
    /// Pre-clips candidate `part_indices` against `tile_bbox` padded by `TILE_CLIP_PAD`.
    /// Must only be called on non-straddling tiles (`!tile.straddles_antimeridian`).
    pub(crate) fn clip_parts_to_tile(
        &mut self,
        spatial: &RegionSpatialIndex,
        part_indices: impl IntoIterator<Item = u32>,
        tile_bbox: BBox,
        opts: MaskOptions,
    ) {
        self.verts.clear();
        self.rings.clear();
        self.parts.clear();

        let tx0 = tile_bbox.min_lon - TILE_CLIP_PAD;
        let tx1 = tile_bbox.max_lon + TILE_CLIP_PAD;
        let ty0 = tile_bbox.min_lat - TILE_CLIP_PAD;
        let ty1 = tile_bbox.max_lat + TILE_CLIP_PAD;
        let all_parts = spatial.parts();

        for part_idx in part_indices {
            let part = &all_parts[part_idx as usize];
            if tile_bbox.max_lat <= part.bbox.min_lat || tile_bbox.min_lat >= part.bbox.max_lat {
                continue;
            }
            let wrap = opts.wrap_lon || part.pole_mode != PoleMode::None;
            let shifts = lon_wrap_shift_range(part.bbox.min_lon, part.bbox.max_lon, tx0, tx1, wrap);
            if shifts.is_empty() {
                continue;
            }

            let ring_start = self.rings.len();
            for ring in spatial.part_rings(part) {
                if ring.bbox.max_lat <= tile_bbox.min_lat || ring.bbox.min_lat >= tile_bbox.max_lat
                {
                    continue;
                }
                let (r_lons, r_lats) = spatial.ring_clip_coords(ring);
                if r_lons.len() < 3 {
                    continue;
                }

                // Clip once horizontally against padded tile latitude band [ty0, ty1].
                if ring.bbox.min_lat >= ty0 && ring.bbox.max_lat <= ty1 {
                    self.row_buf.clear();
                    self.row_buf
                        .extend(r_lons.iter().copied().zip(r_lats.iter().copied()));
                } else {
                    clip_horizontal_strip(
                        r_lons,
                        r_lats,
                        ty0,
                        ty1,
                        &mut self.buf_a,
                        &mut self.row_buf,
                    );
                }
                if self.row_buf.len() < 3 {
                    continue;
                }

                let mut rx_min = f64::INFINITY;
                let mut rx_max = f64::NEG_INFINITY;
                for &(x, _) in &self.row_buf {
                    if x < rx_min {
                        rx_min = x;
                    }
                    if x > rx_max {
                        rx_max = x;
                    }
                }

                for k in shifts.clone() {
                    let delta = (k as f64) * 360.0;
                    let sx0 = tx0 - delta;
                    let sx1 = tx1 - delta;
                    if rx_max < sx0 || rx_min > sx1 {
                        continue;
                    }

                    let clipped: &[(f64, f64)] = if rx_min >= sx0 && rx_max <= sx1 {
                        self.row_buf.as_slice()
                    } else {
                        clip_vertical_strip(
                            &self.row_buf,
                            sx0,
                            sx1,
                            &mut self.buf_a,
                            &mut self.buf_b,
                        )
                    };
                    if clipped.len() < 3 {
                        continue;
                    }

                    let mut c_min_x = f64::INFINITY;
                    let mut c_max_x = f64::NEG_INFINITY;
                    let mut c_min_y = f64::INFINITY;
                    let mut c_max_y = f64::NEG_INFINITY;
                    for &(x, y) in clipped {
                        if x < c_min_x {
                            c_min_x = x;
                        }
                        if x > c_max_x {
                            c_max_x = x;
                        }
                        if y < c_min_y {
                            c_min_y = y;
                        }
                        if y > c_max_y {
                            c_max_y = y;
                        }
                    }

                    let v_start = self.verts.len();
                    self.verts.extend_from_slice(clipped);
                    self.rings.push(ClippedTileRing {
                        v_start,
                        v_len: clipped.len(),
                        meta: RingClipMeta {
                            is_hole: ring.is_hole,
                            pole_mode: ring.pole_mode,
                            orient_sign: ring.orient_sign,
                            delta,
                            shifted_bbox: BBox::new(
                                c_min_x + delta,
                                c_min_y,
                                c_max_x + delta,
                                c_max_y,
                            ),
                        },
                    });
                }
            }
            let ring_len = self.rings.len() - ring_start;
            if ring_len > 0 {
                self.parts.push(ClippedTilePart {
                    part_idx,
                    ring_start,
                    ring_len,
                });
            }
        }
    }

    /// Computes exact fractional overlap (`0.0..=1.0`) between a single pre-clipped tile part
    /// and a `PreparedQuad` while preserving the interior/exterior fast-paths.
    #[inline]
    fn eval_quad_clipped_part_frac(
        &mut self,
        regions: &PreparedRegions,
        cp: ClippedTilePart,
        quad: &PreparedQuad,
        opts: MaskOptions,
    ) -> f64 {
        let spatial = regions.spatial_index();
        let part = &spatial.parts()[cp.part_idx as usize];
        let clipped_rings = &self.rings[cp.ring_start..cp.ring_start + cp.ring_len];
        if clipped_rings.is_empty() {
            return 0.0;
        }
        if let QuadPartPrecheck::Resolved(frac) =
            quad_part_interior_fast_path(spatial, part, quad, opts)
        {
            return frac;
        }

        let mut area_acc = 0.0_f64;
        for ring in clipped_rings {
            let ring_pts = &self.verts[ring.v_start..ring.v_start + ring.v_len];
            accumulate_ring_quad_area(
                ClipRingSource::Slice(ring_pts),
                ring.meta,
                quad,
                opts.area_mode,
                &mut self.buf_a,
                &mut self.buf_b,
                &mut area_acc,
            );
        }
        (area_acc / quad.total_area).clamp(0.0, 1.0)
    }

    /// Evaluates clamped total fractional overlap (`0.0..=1.0`) between `quad` and either the
    /// pre-clipped tile parts (`use_clipped == true`) or `part_indices` directly against original
    /// polygon rings (`use_clipped == false`), stopping early once `reg_f >= 1.0` or `stop(reg_f)`
    /// holds.
    #[inline]
    pub(crate) fn eval_quad_tile_parts_until(
        &mut self,
        regions: &PreparedRegions,
        use_clipped: bool,
        part_indices: impl IntoIterator<Item = u32>,
        quad: &PreparedQuad,
        opts: MaskOptions,
        stop: impl Fn(f64) -> bool,
    ) -> f64 {
        let mut reg_f = 0.0_f64;
        if use_clipped {
            for idx in 0..self.parts.len() {
                let cp = self.parts[idx];
                let pf = self.eval_quad_clipped_part_frac(regions, cp, quad, opts);
                if pf > 0.0 {
                    reg_f = (reg_f + pf).clamp(0.0, 1.0);
                    if reg_f >= 1.0 || stop(reg_f) {
                        break;
                    }
                }
            }
        } else {
            let parts = regions.spatial_index().parts();
            for p_idx in part_indices {
                let pf = eval_quad_part_frac(
                    regions,
                    &parts[p_idx as usize],
                    quad,
                    opts,
                    &mut self.buf_a,
                    &mut self.buf_b,
                );
                if pf > 0.0 {
                    reg_f = (reg_f + pf).clamp(0.0, 1.0);
                    if reg_f >= 1.0 || stop(reg_f) {
                        break;
                    }
                }
            }
        }
        reg_f
    }

    /// Evaluates clamped total fractional overlap (`0.0..=1.0`) between `quad` and either the
    /// pre-clipped tile parts (`use_clipped == true`) or `part_indices` directly against original
    /// polygon rings (`use_clipped == false`).
    #[inline]
    pub(crate) fn eval_quad_tile_parts(
        &mut self,
        regions: &PreparedRegions,
        use_clipped: bool,
        part_indices: impl IntoIterator<Item = u32>,
        quad: &PreparedQuad,
        opts: MaskOptions,
    ) -> f64 {
        self.eval_quad_tile_parts_until(regions, use_clipped, part_indices, quad, opts, |_| false)
    }
}

enum QuadPartPrecheck {
    Resolved(f64),
    NeedsClipping(std::ops::RangeInclusive<i32>),
}

/// Fast-path check for a single `PreparedPart` vs `PreparedQuad`: rejects disjoint latitude/longitude
/// bands and resolves interior/exterior cells when no polygon edge intersects the quad bounding box
/// across valid wrap shifts.
#[inline]
fn quad_part_interior_fast_path(
    spatial: &RegionSpatialIndex,
    part: &PreparedPart,
    quad: &PreparedQuad,
    opts: MaskOptions,
) -> QuadPartPrecheck {
    if quad.bbox.max_lat <= part.bbox.min_lat || quad.bbox.min_lat >= part.bbox.max_lat {
        return QuadPartPrecheck::Resolved(0.0);
    }
    let wrap = opts.wrap_lon || part.pole_mode != PoleMode::None;
    let shifts = lon_wrap_shift_range(
        part.bbox.min_lon,
        part.bbox.max_lon,
        quad.bbox.min_lon,
        quad.bbox.max_lon,
        wrap,
    );
    if shifts.is_empty() {
        return QuadPartPrecheck::Resolved(0.0);
    }

    // Fast interior/exterior check when no polygon edge intersects quad bbox across shifts.
    let mut any_edge_hits_any_shift = false;
    for k in shifts.clone() {
        let delta = (k as f64) * 360.0;
        let rx0 = quad.bbox.min_lon - delta;
        let rx1 = quad.bbox.max_lon - delta;
        if rx1 <= part.bbox.min_lon || rx0 >= part.bbox.max_lon {
            continue;
        }
        if spatial.part_any_edge_intersects_aabb(
            part,
            rx0,
            quad.bbox.min_lat,
            rx1,
            quad.bbox.max_lat,
        ) {
            any_edge_hits_any_shift = true;
            break;
        }
    }
    if !any_edge_hits_any_shift {
        if part.pole_mode == PoleMode::None && !(wrap && part.has_seam_crossing_hole) {
            for k in shifts {
                let delta = (k as f64) * 360.0;
                let qx = quad.interior_pt.0 - delta;
                if qx >= part.bbox.min_lon
                    && qx <= part.bbox.max_lon
                    && point_in_nonpolar_part_unwrapped(
                        spatial,
                        part,
                        qx,
                        quad.interior_pt.1,
                        EdgeRule::Regionmask,
                    )
                {
                    return QuadPartPrecheck::Resolved(1.0);
                }
            }
            return QuadPartPrecheck::Resolved(0.0);
        }
        let interior_opts = MaskOptions {
            edge_rule: EdgeRule::Regionmask,
            ..opts
        };
        return QuadPartPrecheck::Resolved(
            if point_in_part(
                spatial,
                part,
                quad.interior_pt.0,
                quad.interior_pt.1,
                interior_opts,
            ) {
                1.0
            } else {
                0.0
            },
        );
    }

    QuadPartPrecheck::NeedsClipping(shifts)
}

#[inline]
fn accumulate_ring_quad_area(
    source: ClipRingSource<'_>,
    meta: RingClipMeta,
    quad: &PreparedQuad,
    area_mode: AreaMode,
    buf_a: &mut Vec<(f64, f64)>,
    buf_b: &mut Vec<(f64, f64)>,
    area_acc: &mut f64,
) {
    if !meta.shifted_bbox.intersects(&quad.bbox) {
        return;
    }
    let sign = if meta.is_hole { -1.0 } else { 1.0 };
    for (tri_area, tri_bbox, tri) in [
        (quad.area_a, &quad.tri_a_bbox, quad.tri_a),
        (quad.area_b, &quad.tri_b_bbox, quad.tri_b),
    ] {
        if tri_area > 0.0 && meta.shifted_bbox.intersects(tri_bbox) {
            let clipped = clip_against_triangle(source, tri, meta.delta, buf_a, buf_b);
            if clipped.len() >= 3 {
                let a = if meta.pole_mode != PoleMode::None {
                    meta.orient_sign * clipped_poly_signed_area(clipped, area_mode)
                } else {
                    clipped_poly_area(clipped, area_mode)
                };
                *area_acc += sign * a;
            }
        }
    }
}

/// Computes exact fractional overlap (`0.0..=1.0`) between a single `PreparedPart` and a
/// `PreparedQuad` via interior fast-path and 2-triangle Sutherland–Hodgman clipping.
#[inline]
fn eval_quad_part_frac(
    regions: &PreparedRegions,
    part: &PreparedPart,
    quad: &PreparedQuad,
    opts: MaskOptions,
    buf_a: &mut Vec<(f64, f64)>,
    buf_b: &mut Vec<(f64, f64)>,
) -> f64 {
    let spatial = regions.spatial_index();
    let shifts = match quad_part_interior_fast_path(spatial, part, quad, opts) {
        QuadPartPrecheck::Resolved(frac) => return frac,
        QuadPartPrecheck::NeedsClipping(shifts) => shifts,
    };

    let mut area_acc = 0.0_f64;
    for ring in spatial.part_rings(part) {
        if ring.bbox.max_lat <= quad.bbox.min_lat || ring.bbox.min_lat >= quad.bbox.max_lat {
            continue;
        }
        let (r_lons, r_lats) = spatial.ring_clip_coords(ring);
        if r_lons.len() < 3 {
            continue;
        }
        for k in shifts.clone() {
            let delta = (k as f64) * 360.0;
            let meta = RingClipMeta {
                is_hole: ring.is_hole,
                pole_mode: ring.pole_mode,
                orient_sign: ring.orient_sign,
                delta,
                shifted_bbox: ring.bbox.shifted_lon(delta),
            };
            accumulate_ring_quad_area(
                ClipRingSource::Raw(r_lons, r_lats),
                meta,
                quad,
                opts.area_mode,
                buf_a,
                buf_b,
                &mut area_acc,
            );
        }
    }

    (area_acc / quad.total_area).clamp(0.0, 1.0)
}

#[inline]
fn quad_is_valid_non_straddling(v: [(f64, f64); 4]) -> bool {
    let (x0, y0) = v[0];
    let (x1, y1) = v[1];
    let (x2, y2) = v[2];
    let (x3, y3) = v[3];
    if !(x0.is_finite()
        && y0.is_finite()
        && x1.is_finite()
        && y1.is_finite()
        && x2.is_finite()
        && y2.is_finite()
        && x3.is_finite()
        && y3.is_finite())
    {
        return false;
    }
    let c1 = tri_cross(v[0], v[1], v[2]);
    let c2 = tri_cross(v[0], v[2], v[3]);
    if c1 * c2 >= 0.0 {
        c1 != 0.0 || c2 != 0.0
    } else {
        let d1 = tri_cross(v[1], v[2], v[3]);
        let d2 = tri_cross(v[1], v[3], v[0]);
        d1 * d2 >= 0.0 && (d1 != 0.0 || d2 != 0.0)
    }
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "curvilinear fractional tile evaluator passes flat corner bounds, tile coordinates, scratch buffers, and output strip"
)]
fn eval_curvilinear_frac_tile_for_parts_target<Out, Target>(
    regions: &PreparedRegions,
    tile_parts: &[u32],
    lon_b: &[f64],
    lat_b: &[f64],
    b_cols: usize,
    n_lon: usize,
    r0: usize,
    r1: usize,
    c0: usize,
    c1: usize,
    tile: &CurvilinearTileBox,
    opts: MaskOptions,
    clip_scratch: &mut CurvilinearTileClipScratch,
    boundary_parts: &mut Vec<u32>,
    strip_out: &mut [Out],
    target: Target,
) where
    Out: Copy + Send + Sync,
    Target: FracRowTarget<Out>,
{
    if !tile.any_finite || tile_parts.is_empty() {
        return;
    }
    let spatial = regions.spatial_index();
    let parts = spatial.parts();
    let rows_in_strip = r1 - r0;

    let fill_inside_tile = |strip_out: &mut [Out]| {
        let val = target.convert(1.0);
        let simple_non_polar = !tile.straddles_antimeridian
            && tile.bbox.min_lat > -89.99
            && tile.bbox.max_lat < 89.99
            && (tile.bbox.max_lon - tile.bbox.min_lon) < 90.0;
        for lr in 0..rows_in_strip {
            let r = r0 + lr;
            let out_base = lr * n_lon;
            for c in c0..c1 {
                let verts = curvi_quad_vertices(lon_b, lat_b, b_cols, r, c);
                let ok = if simple_non_polar {
                    quad_is_valid_non_straddling(verts)
                } else {
                    prepare_quad(verts, opts.area_mode).is_some()
                };
                if ok {
                    strip_out[out_base + c] = val;
                }
            }
        }
    };

    // O(1) open polar cap fast-fill works even when a polar tile straddles ±180°.
    for &p_idx in tile_parts {
        let part = &parts[p_idx as usize];
        if part.ring_len == 1
            && ((part.pole_mode == PoleMode::North && tile.bbox.min_lat > part.edge_max_lat)
                || (part.pole_mode == PoleMode::South && tile.bbox.max_lat < part.edge_min_lat))
        {
            fill_inside_tile(strip_out);
            return;
        }
    }

    let use_clipped = !tile.straddles_antimeridian;
    if use_clipped {
        boundary_parts.clear();
        for &p_idx in tile_parts {
            let part = &parts[p_idx as usize];
            match classify_tile_vs_part(spatial, part, tile.bbox, opts) {
                TileContainment::StrictlyInside => {
                    fill_inside_tile(strip_out);
                    return;
                }
                TileContainment::StrictlyOutside => {}
                TileContainment::Boundary => boundary_parts.push(p_idx),
            }
        }
        if boundary_parts.is_empty() {
            return;
        }
        clip_scratch.clip_parts_to_tile(spatial, boundary_parts.iter().copied(), tile.bbox, opts);
        if clip_scratch.parts.is_empty() {
            return;
        }
    }

    for lr in 0..rows_in_strip {
        let r = r0 + lr;
        let out_base = lr * n_lon;
        for c in c0..c1 {
            let verts = curvi_quad_vertices(lon_b, lat_b, b_cols, r, c);
            let Some(quad) = prepare_quad(verts, opts.area_mode) else {
                continue;
            };
            let reg_f = clip_scratch.eval_quad_tile_parts(
                regions,
                use_clipped,
                tile_parts.iter().copied(),
                &quad,
                opts,
            );
            if target.passes(reg_f) {
                strip_out[out_base + c] = target.convert(reg_f);
            }
        }
    }
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "curvilinear fractional tile hit probe passes flat corner bounds, tile indices, options, and scratch buffers"
)]
fn curvilinear_frac_tile_any_hit_target<Out, Target>(
    regions: &PreparedRegions,
    tile_parts: &[u32],
    lon_b: &[f64],
    lat_b: &[f64],
    b_cols: usize,
    r0: usize,
    r1: usize,
    c0: usize,
    c1: usize,
    tile: &CurvilinearTileBox,
    opts: MaskOptions,
    clip_scratch: &mut CurvilinearTileClipScratch,
    boundary_parts: &mut Vec<u32>,
    target: Target,
) -> bool
where
    Out: Copy + Send + Sync,
    Target: FracRowTarget<Out>,
{
    if !tile.any_finite || tile_parts.is_empty() {
        return false;
    }
    let spatial = regions.spatial_index();
    let parts = spatial.parts();

    let tile_has_valid_quad = || {
        for r in r0..r1 {
            for c in c0..c1 {
                let verts = curvi_quad_vertices(lon_b, lat_b, b_cols, r, c);
                if prepare_quad(verts, opts.area_mode).is_some() {
                    return true;
                }
            }
        }
        false
    };

    if target.passes(1.0) {
        for &p_idx in tile_parts {
            let part = &parts[p_idx as usize];
            if part.ring_len == 1
                && ((part.pole_mode == PoleMode::North && tile.bbox.min_lat > part.edge_max_lat)
                    || (part.pole_mode == PoleMode::South && tile.bbox.max_lat < part.edge_min_lat))
            {
                return tile_has_valid_quad();
            }
        }
    }

    let use_clipped = !tile.straddles_antimeridian;
    if use_clipped {
        boundary_parts.clear();
        for &p_idx in tile_parts {
            match classify_tile_vs_part(spatial, &parts[p_idx as usize], tile.bbox, opts) {
                TileContainment::StrictlyInside if target.passes(1.0) => {
                    return tile_has_valid_quad();
                }
                TileContainment::StrictlyInside | TileContainment::StrictlyOutside => {}
                TileContainment::Boundary => boundary_parts.push(p_idx),
            }
        }
        if boundary_parts.is_empty() {
            return false;
        }
        clip_scratch.clip_parts_to_tile(spatial, boundary_parts.iter().copied(), tile.bbox, opts);
        if clip_scratch.parts.is_empty() {
            return false;
        }
    }

    for r in r0..r1 {
        for c in c0..c1 {
            let verts = curvi_quad_vertices(lon_b, lat_b, b_cols, r, c);
            let Some(quad) = prepare_quad(verts, opts.area_mode) else {
                continue;
            };
            let reg_f = clip_scratch.eval_quad_tile_parts_until(
                regions,
                use_clipped,
                tile_parts.iter().copied(),
                &quad,
                opts,
                |f| target.passes(f),
            );
            if reg_f > 0.0 && target.passes(reg_f) {
                return true;
            }
        }
    }
    false
}

pub(crate) fn validate_curvilinear_bounds(
    lon_b: &[f64],
    lat_b: &[f64],
    shape: (usize, usize),
) -> Result<(usize, usize, usize, usize), CoreError> {
    let (n_lat, n_lon) = shape;
    let plane = n_lat
        .checked_mul(n_lon)
        .ok_or_else(|| CoreError::InvalidGrid("curvilinear grid size overflow".to_string()))?;
    let b_rows = n_lat + 1;
    let b_cols = n_lon + 1;
    let b_len = b_rows
        .checked_mul(b_cols)
        .ok_or_else(|| CoreError::InvalidGrid("curvilinear bounds size overflow".to_string()))?;
    if lon_b.len() != b_len || lat_b.len() != b_len {
        return Err(CoreError::InvalidGrid(format!(
            "curvilinear boundary lengths ({}, {}) do not match (n_lat+1, n_lon+1) = ({}, {})",
            lon_b.len(),
            lat_b.len(),
            b_rows,
            b_cols
        )));
    }
    Ok((n_lat, n_lon, plane, b_cols))
}

pub(crate) fn precompute_curvilinear_bound_tiles(
    lon_b: &[f64],
    lat_b: &[f64],
    n_lat: usize,
    n_lon: usize,
    b_cols: usize,
) -> (
    Vec<CurvilinearTileBox>,
    Vec<CurvilinearTileBox>,
    CurvilinearTileBox,
    usize,
) {
    let n_tile_rows = n_lat.div_ceil(TILE_DIM);
    let n_tile_cols = n_lon.div_ceil(TILE_DIM);
    let mut tile_boxes = Vec::with_capacity(n_tile_rows * n_tile_cols);
    let mut strip_boxes = Vec::with_capacity(n_tile_rows);

    for tr in 0..n_tile_rows {
        let r0 = tr * TILE_DIM;
        let r1 = (r0 + TILE_DIM).min(n_lat);
        let row_start = tile_boxes.len();
        for tc in 0..n_tile_cols {
            let c0 = tc * TILE_DIM;
            let c1 = (c0 + TILE_DIM).min(n_lon);
            tile_boxes.push(CurvilinearTileBox::compute(
                lon_b,
                lat_b,
                b_cols,
                r0,
                r1 + 1,
                c0,
                c1 + 1,
            ));
        }
        strip_boxes.push(CurvilinearTileBox::merge_slice(&tile_boxes[row_start..]));
    }

    let global_box = CurvilinearTileBox::merge_slice(&strip_boxes);
    (tile_boxes, strip_boxes, global_box, n_tile_cols)
}

fn mask_curvilinear_3d_frac_generic<T: FracFloat>(
    regions: &PreparedRegions,
    lon_b: &[f64],
    lat_b: &[f64],
    shape: (usize, usize),
    opts: MaskOptions,
) -> Result<Vec<T>, CoreError> {
    let (_, _, plane, _) = validate_curvilinear_bounds(lon_b, lat_b, shape)?;
    let total = regions.len().checked_mul(plane).ok_or_else(|| {
        CoreError::InvalidGrid("3D curvilinear fractional mask size overflow".to_string())
    })?;
    let mut out = vec![T::zero(); total];
    mask_curvilinear_3d_frac_planes_into_generic::<T>(
        regions, lon_b, lat_b, shape, opts, None, &mut out,
    )?;
    Ok(out)
}

fn mask_curvilinear_3d_frac_planes_into_generic<T: FracFloat>(
    regions: &PreparedRegions,
    lon_b: &[f64],
    lat_b: &[f64],
    shape: (usize, usize),
    opts: MaskOptions,
    subset: Option<&[usize]>,
    out: &mut [T],
) -> Result<(), CoreError> {
    mask_curvilinear_3d_frac_planes_into_target(
        regions,
        lon_b,
        lat_b,
        shape,
        opts,
        subset,
        out,
        FracScalarTarget,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "curvilinear fractional plane writer takes corner bounds, grid shape, options, active subset, and output slice"
)]
fn mask_curvilinear_3d_frac_planes_into_target<Out, Target>(
    regions: &PreparedRegions,
    lon_b: &[f64],
    lat_b: &[f64],
    shape: (usize, usize),
    opts: MaskOptions,
    subset: Option<&[usize]>,
    out: &mut [Out],
    target: Target,
) -> Result<(), CoreError>
where
    Out: Copy + Send + Sync,
    Target: FracRowTarget<Out>,
{
    let (n_lat, n_lon, plane, b_cols) = validate_curvilinear_bounds(lon_b, lat_b, shape)?;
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
    let total = out_regions.checked_mul(plane).ok_or_else(|| {
        CoreError::InvalidGrid("3D curvilinear fractional mask size overflow".to_string())
    })?;
    if out.len() != total {
        return Err(CoreError::InvalidGrid(format!(
            "output slice length ({}) does not match out_regions * n_lat * n_lon ({})",
            out.len(),
            total
        )));
    }
    if total == 0 {
        return Ok(());
    }

    let (tile_boxes, strip_boxes, global_box, n_tile_cols) =
        precompute_curvilinear_bound_tiles(lon_b, lat_b, n_lat, n_lon, b_cols);
    let grid = CurvilinearTileGrid {
        tile_boxes: &tile_boxes,
        strip_boxes: &strip_boxes,
        global_box,
        n_lat,
        n_lon,
        n_tile_cols,
    };
    dispatch_curvilinear_3d_strips(
        regions,
        &grid,
        opts,
        subset,
        out,
        target.zero(),
        PAR_WORK_THRESHOLD,
        CurvilinearTileClipScratch::default,
        |tile_parts, r0, r1, c0, c1, tile, clip_scratch, boundary_parts, strip_out| {
            eval_curvilinear_frac_tile_for_parts_target(
                regions,
                tile_parts,
                lon_b,
                lat_b,
                b_cols,
                n_lon,
                r0,
                r1,
                c0,
                c1,
                tile,
                opts,
                clip_scratch,
                boundary_parts,
                strip_out,
                target,
            );
        },
    );

    Ok(())
}

fn active_curvilinear_frac_regions_generic<T: FracFloat>(
    regions: &PreparedRegions,
    lon_b: &[f64],
    lat_b: &[f64],
    shape: (usize, usize),
    opts: MaskOptions,
) -> Result<Vec<usize>, CoreError> {
    active_curvilinear_frac_regions_target::<T, FracScalarTarget>(
        regions,
        lon_b,
        lat_b,
        shape,
        opts,
        FracScalarTarget,
    )
}

fn active_curvilinear_frac_regions_target<Out, Target>(
    regions: &PreparedRegions,
    lon_b: &[f64],
    lat_b: &[f64],
    shape: (usize, usize),
    opts: MaskOptions,
    target: Target,
) -> Result<Vec<usize>, CoreError>
where
    Out: Copy + Send + Sync,
    Target: FracRowTarget<Out>,
{
    let (n_lat, n_lon, plane, b_cols) = validate_curvilinear_bounds(lon_b, lat_b, shape)?;
    let n_regions = regions.len();
    if n_regions == 0 || plane == 0 {
        return Ok(Vec::new());
    }

    let (tile_boxes, strip_boxes, global_box, n_tile_cols) =
        precompute_curvilinear_bound_tiles(lon_b, lat_b, n_lat, n_lon, b_cols);
    let grid = CurvilinearTileGrid {
        tile_boxes: &tile_boxes,
        strip_boxes: &strip_boxes,
        global_box,
        n_lat,
        n_lon,
        n_tile_cols,
    };
    Ok(find_active_curvilinear_regions(
        regions,
        &grid,
        opts,
        PAR_WORK_THRESHOLD,
        CurvilinearTileClipScratch::default,
        |tile_parts, r0, r1, c0, c1, tile, clip_scratch, bp| {
            curvilinear_frac_tile_any_hit_target(
                regions,
                tile_parts,
                lon_b,
                lat_b,
                b_cols,
                r0,
                r1,
                c0,
                c1,
                tile,
                opts,
                clip_scratch,
                bp,
                target,
            )
        },
    ))
}

fn mask_curvilinear_3d_frac_active_generic<T: FracFloat>(
    regions: &PreparedRegions,
    lon_b: &[f64],
    lat_b: &[f64],
    shape: (usize, usize),
    opts: MaskOptions,
) -> Result<(Vec<usize>, Vec<T>), CoreError> {
    let active = active_curvilinear_frac_regions_generic::<T>(regions, lon_b, lat_b, shape, opts)?;
    if active.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let (_, _, plane, _) = validate_curvilinear_bounds(lon_b, lat_b, shape)?;
    let total = active.len().checked_mul(plane).ok_or_else(|| {
        CoreError::InvalidGrid("3D active curvilinear fractional mask size overflow".to_string())
    })?;
    let mut out = vec![T::zero(); total];
    mask_curvilinear_3d_frac_planes_into_generic::<T>(
        regions,
        lon_b,
        lat_b,
        shape,
        opts,
        Some(&active),
        &mut out,
    )?;
    Ok((active, out))
}

/// Computes dense 3D `(region, n_lat, n_lon)` `f32` analytical fractional overlap over 2D curvilinear
/// cell bounds `(lon_b, lat_b)` of shape `(n_lat + 1, n_lon + 1)`.
pub fn mask_curvilinear_3d_frac(
    regions: &PreparedRegions,
    lon_b: &[f64],
    lat_b: &[f64],
    shape: (usize, usize),
    opts: MaskOptions,
) -> Result<Vec<f32>, CoreError> {
    mask_curvilinear_3d_frac_generic::<f32>(regions, lon_b, lat_b, shape, opts)
}

/// Computes dense 3D `(region, n_lat, n_lon)` `f32` analytical fractional overlap over 2D curvilinear
/// cell bounds `(lon_b, lat_b)` directly into caller-allocated `out`.
pub fn mask_curvilinear_3d_frac_into(
    regions: &PreparedRegions,
    lon_b: &[f64],
    lat_b: &[f64],
    shape: (usize, usize),
    opts: MaskOptions,
    out: &mut [f32],
) -> Result<(), CoreError> {
    mask_curvilinear_3d_frac_planes_into_generic::<f32>(
        regions, lon_b, lat_b, shape, opts, None, out,
    )
}

/// Detects active (`f32` > 0.0 fractional overlap) region indices over 2D curvilinear bounds
/// with early-exit scanning and zero dense-plane allocation.
pub fn active_curvilinear_frac_regions(
    regions: &PreparedRegions,
    lon_b: &[f64],
    lat_b: &[f64],
    shape: (usize, usize),
    opts: MaskOptions,
) -> Result<Vec<usize>, CoreError> {
    active_curvilinear_frac_regions_generic::<f32>(regions, lon_b, lat_b, shape, opts)
}

/// Computes `f32` analytical fractional overlap weights ONLY for `active_indices` directly into
/// caller-allocated `out` of shape `(active_indices.len(), n_lat, n_lon)`.
pub fn mask_curvilinear_3d_frac_subset_into(
    regions: &PreparedRegions,
    lon_b: &[f64],
    lat_b: &[f64],
    shape: (usize, usize),
    opts: MaskOptions,
    active_indices: &[usize],
    out: &mut [f32],
) -> Result<(), CoreError> {
    mask_curvilinear_3d_frac_planes_into_generic::<f32>(
        regions,
        lon_b,
        lat_b,
        shape,
        opts,
        Some(active_indices),
        out,
    )
}

/// Computes native `f64` dense 3D `(region, n_lat, n_lon)` analytical fractional overlap over 2D
/// curvilinear cell bounds `(lon_b, lat_b)` of shape `(n_lat + 1, n_lon + 1)`.
pub fn mask_curvilinear_3d_frac_f64(
    regions: &PreparedRegions,
    lon_b: &[f64],
    lat_b: &[f64],
    shape: (usize, usize),
    opts: MaskOptions,
) -> Result<Vec<f64>, CoreError> {
    mask_curvilinear_3d_frac_generic::<f64>(regions, lon_b, lat_b, shape, opts)
}

/// Computes native `f64` dense 3D `(region, n_lat, n_lon)` analytical fractional overlap over 2D
/// curvilinear cell bounds `(lon_b, lat_b)` directly into caller-allocated `out`.
pub fn mask_curvilinear_3d_frac_f64_into(
    regions: &PreparedRegions,
    lon_b: &[f64],
    lat_b: &[f64],
    shape: (usize, usize),
    opts: MaskOptions,
    out: &mut [f64],
) -> Result<(), CoreError> {
    mask_curvilinear_3d_frac_planes_into_generic::<f64>(
        regions, lon_b, lat_b, shape, opts, None, out,
    )
}

/// Detects active (`f64` > 0.0 fractional overlap) region indices over 2D curvilinear bounds
/// with early-exit scanning and zero dense-plane allocation.
pub fn active_curvilinear_frac_f64_regions(
    regions: &PreparedRegions,
    lon_b: &[f64],
    lat_b: &[f64],
    shape: (usize, usize),
    opts: MaskOptions,
) -> Result<Vec<usize>, CoreError> {
    active_curvilinear_frac_regions_generic::<f64>(regions, lon_b, lat_b, shape, opts)
}

/// Computes native `f64` analytical fractional overlap weights ONLY for `active_indices` directly into
/// caller-allocated `out` of shape `(active_indices.len(), n_lat, n_lon)`.
pub fn mask_curvilinear_3d_frac_f64_subset_into(
    regions: &PreparedRegions,
    lon_b: &[f64],
    lat_b: &[f64],
    shape: (usize, usize),
    opts: MaskOptions,
    active_indices: &[usize],
    out: &mut [f64],
) -> Result<(), CoreError> {
    mask_curvilinear_3d_frac_planes_into_generic::<f64>(
        regions,
        lon_b,
        lat_b,
        shape,
        opts,
        Some(active_indices),
        out,
    )
}

/// Computes `f32` analytical 3D `(active_region, n_lat, n_lon)` fractional overlap over 2D
/// curvilinear cell bounds (`drop=True` fast-path).
pub fn mask_curvilinear_3d_frac_active(
    regions: &PreparedRegions,
    lon_b: &[f64],
    lat_b: &[f64],
    shape: (usize, usize),
    opts: MaskOptions,
) -> Result<(Vec<usize>, Vec<f32>), CoreError> {
    mask_curvilinear_3d_frac_active_generic::<f32>(regions, lon_b, lat_b, shape, opts)
}

/// Computes native `f64` analytical 3D `(active_region, n_lat, n_lon)` fractional overlap over 2D
/// curvilinear cell bounds (`drop=True` fast-path).
pub fn mask_curvilinear_3d_frac_f64_active(
    regions: &PreparedRegions,
    lon_b: &[f64],
    lat_b: &[f64],
    shape: (usize, usize),
    opts: MaskOptions,
) -> Result<(Vec<usize>, Vec<f64>), CoreError> {
    mask_curvilinear_3d_frac_active_generic::<f64>(regions, lon_b, lat_b, shape, opts)
}

/// Computes dense 2D `i32` region-index mask (`-1` sentinel) over 2D curvilinear cell bounds
/// selecting only cells whose analytical overlap fraction satisfies `min_frac` (zero 3D alloc).
pub fn mask_curvilinear_i32_min_frac(
    regions: &PreparedRegions,
    lon_b: &[f64],
    lat_b: &[f64],
    shape: (usize, usize),
    min_frac: f64,
    opts: MaskOptions,
) -> Result<Vec<i32>, CoreError> {
    validate_min_frac(min_frac)?;
    let (_, _, plane, _) = validate_curvilinear_bounds(lon_b, lat_b, shape)?;
    let mut out = vec![-1i32; plane];
    mask_curvilinear_i32_min_frac_into(regions, lon_b, lat_b, shape, min_frac, opts, &mut out)?;
    Ok(out)
}

/// Computes dense 2D `i32` region-index mask (`-1` sentinel) directly into `out` over 2D curvilinear
/// cell bounds using `min_frac` without materializing any full 3D `f64` array.
pub fn mask_curvilinear_i32_min_frac_into(
    regions: &PreparedRegions,
    lon_b: &[f64],
    lat_b: &[f64],
    shape: (usize, usize),
    min_frac: f64,
    opts: MaskOptions,
    out: &mut [i32],
) -> Result<(), CoreError> {
    validate_min_frac(min_frac)?;
    let (n_lat, n_lon, plane, b_cols) = validate_curvilinear_bounds(lon_b, lat_b, shape)?;
    if out.len() != plane {
        return Err(CoreError::InvalidGrid(format!(
            "output slice length ({}) does not match n_lat * n_lon ({})",
            out.len(),
            plane
        )));
    }
    if plane == 0 {
        return Ok(());
    }
    if regions.is_empty() {
        out.fill(-1);
        return Ok(());
    }

    let (tile_boxes, _strip_boxes, global_box, n_tile_cols) =
        precompute_curvilinear_bound_tiles(lon_b, lat_b, n_lat, n_lon, b_cols);
    if !global_box.any_finite {
        out.fill(-1);
        return Ok(());
    }

    let spatial = regions.spatial_index();
    let parts = spatial.parts();
    let ranks = compute_region_ranks(regions, opts);
    let strip_elems = TILE_DIM * n_lon;

    let eval_strip = |tr: usize,
                      strip_out: &mut [i32],
                      candidates: &mut Vec<u32>,
                      ranked_parts: &mut Vec<(u32, u32, u32)>,
                      clip_scratch: &mut CurvilinearTileClipScratch| {
        strip_out.fill(-1);
        let r0 = tr * TILE_DIM;
        let r1 = (r0 + TILE_DIM).min(n_lat);
        let rows_in_strip = r1 - r0;
        let tile_row_base = tr * n_tile_cols;

        for tc in 0..n_tile_cols {
            let tile = &tile_boxes[tile_row_base + tc];
            if !tile.any_finite {
                continue;
            }
            tile.query_candidates_into(spatial, opts.wrap_lon, candidates);
            if candidates.is_empty() {
                continue;
            }
            ranked_parts.clear();
            for &p_idx in candidates.iter() {
                let r_idx = parts[p_idx as usize].region_idx;
                ranked_parts.push((ranks[r_idx as usize], r_idx, p_idx));
            }
            ranked_parts.sort_unstable();

            let c0 = tc * TILE_DIM;
            let c1 = (c0 + TILE_DIM).min(n_lon);
            let cols_in_tile = c1 - c0;
            let n_tile_cells = rows_in_strip * cols_in_tile;

            let mut quads: [Option<PreparedQuad>; TILE_DIM * TILE_DIM] =
                [None; TILE_DIM * TILE_DIM];
            let mut valid_count = 0usize;
            for lr in 0..rows_in_strip {
                let r = r0 + lr;
                for lc in 0..cols_in_tile {
                    let verts = curvi_quad_vertices(lon_b, lat_b, b_cols, r, c0 + lc);
                    let q = prepare_quad(verts, opts.area_mode);
                    if q.is_some() {
                        valid_count += 1;
                    }
                    quads[lr * cols_in_tile + lc] = q;
                }
            }
            if valid_count == 0 {
                continue;
            }

            let mut resolved = [false; TILE_DIM * TILE_DIM];
            let mut resolved_count = 0usize;

            let mut i = 0usize;
            while i < ranked_parts.len() && resolved_count < valid_count {
                let (rank, r_idx, _) = ranked_parts[i];
                let reg_i32 = r_idx as i32;
                let group_start = i;
                while i < ranked_parts.len() && ranked_parts[i].0 == rank {
                    i += 1;
                }

                let mut fast_fill = false;
                if tile.can_fast_fill() {
                    for &(_, _, p_idx) in &ranked_parts[group_start..i] {
                        if tile_strictly_inside_part(
                            spatial,
                            &parts[p_idx as usize],
                            tile.bbox,
                            opts,
                        ) {
                            fast_fill = true;
                            break;
                        }
                    }
                }

                if fast_fill {
                    for idx in 0..n_tile_cells {
                        if !resolved[idx] && quads[idx].is_some() {
                            resolved[idx] = true;
                            resolved_count += 1;
                            let lr = idx / cols_in_tile;
                            let lc = idx % cols_in_tile;
                            strip_out[lr * n_lon + c0 + lc] = reg_i32;
                        }
                    }
                    continue;
                }

                let use_clipped = !tile.straddles_antimeridian;
                if use_clipped {
                    clip_scratch.clip_parts_to_tile(
                        spatial,
                        ranked_parts[group_start..i].iter().map(|&(_, _, p)| p),
                        tile.bbox,
                        opts,
                    );
                    if clip_scratch.parts.is_empty() {
                        continue;
                    }
                }
                for idx in 0..n_tile_cells {
                    if resolved[idx] {
                        continue;
                    }
                    let Some(quad) = quads[idx] else {
                        continue;
                    };
                    let reg_f = clip_scratch.eval_quad_tile_parts(
                        regions,
                        use_clipped,
                        ranked_parts[group_start..i].iter().map(|&(_, _, p)| p),
                        &quad,
                        opts,
                    );
                    if min_frac_passes(reg_f, min_frac) {
                        resolved[idx] = true;
                        resolved_count += 1;
                        let lr = idx / cols_in_tile;
                        let lc = idx % cols_in_tile;
                        strip_out[lr * n_lon + c0 + lc] = reg_i32;
                    }
                }
            }
        }
    };

    if opts.parallel && plane >= PAR_WORK_THRESHOLD && parallel::current_num_threads() > 1 {
        parallel::par_for_each_chunk_mut_with_init(
            out,
            strip_elems,
            || {
                (
                    Vec::<u32>::new(),
                    Vec::<(u32, u32, u32)>::new(),
                    CurvilinearTileClipScratch::default(),
                )
            },
            |(candidates, ranked_parts, clip_scratch), tr, strip_out| {
                eval_strip(tr, strip_out, candidates, ranked_parts, clip_scratch);
            },
        );
    } else {
        let mut candidates = Vec::new();
        let mut ranked_parts = Vec::new();
        let mut clip_scratch = CurvilinearTileClipScratch::default();
        for (tr, strip_out) in out.chunks_mut(strip_elems).enumerate() {
            eval_strip(
                tr,
                strip_out,
                &mut candidates,
                &mut ranked_parts,
                &mut clip_scratch,
            );
        }
    }

    Ok(())
}

/// Computes dense 3D `(region, n_lat, n_lon)` boolean (`0`/`1` `u8`) mask over 2D curvilinear
/// cell bounds filtered by `min_frac` without full 3D `f64` allocation.
pub fn mask_curvilinear_3d_bool_min_frac(
    regions: &PreparedRegions,
    lon_b: &[f64],
    lat_b: &[f64],
    shape: (usize, usize),
    min_frac: f64,
    opts: MaskOptions,
) -> Result<Vec<u8>, CoreError> {
    validate_min_frac(min_frac)?;
    let (_, _, plane, _) = validate_curvilinear_bounds(lon_b, lat_b, shape)?;
    let total = regions.len().checked_mul(plane).ok_or_else(|| {
        CoreError::InvalidGrid("3D curvilinear min_frac mask size overflow".to_string())
    })?;
    let mut out = vec![0u8; total];
    mask_curvilinear_3d_bool_min_frac_into(regions, lon_b, lat_b, shape, min_frac, opts, &mut out)?;
    Ok(out)
}

/// Computes dense 3D `(region, n_lat, n_lon)` boolean (`0`/`1` `u8`) mask directly into `out`
/// over 2D curvilinear cell bounds filtered by `min_frac`.
pub fn mask_curvilinear_3d_bool_min_frac_into(
    regions: &PreparedRegions,
    lon_b: &[f64],
    lat_b: &[f64],
    shape: (usize, usize),
    min_frac: f64,
    opts: MaskOptions,
    out: &mut [u8],
) -> Result<(), CoreError> {
    validate_min_frac(min_frac)?;
    mask_curvilinear_3d_frac_planes_into_target(
        regions,
        lon_b,
        lat_b,
        shape,
        opts,
        None,
        out,
        MinFracBoolTarget(min_frac),
    )
}

/// Fast early-exit detection of active region indices satisfying `min_frac` over 2D curvilinear
/// cell bounds with zero full-plane allocations.
pub fn active_curvilinear_min_frac_regions(
    regions: &PreparedRegions,
    lon_b: &[f64],
    lat_b: &[f64],
    shape: (usize, usize),
    min_frac: f64,
    opts: MaskOptions,
) -> Result<Vec<usize>, CoreError> {
    validate_min_frac(min_frac)?;
    active_curvilinear_frac_regions_target(
        regions,
        lon_b,
        lat_b,
        shape,
        opts,
        MinFracBoolTarget(min_frac),
    )
}

/// Computes `0`/`1` `u8` `min_frac`-filtered masks ONLY for `active_indices` directly into `out`.
#[expect(
    clippy::too_many_arguments,
    reason = "public curvilinear min-fraction boolean subset API preserves flat corner bounds, shape, threshold, active indices, and output slice"
)]
pub fn mask_curvilinear_3d_bool_min_frac_subset_into(
    regions: &PreparedRegions,
    lon_b: &[f64],
    lat_b: &[f64],
    shape: (usize, usize),
    min_frac: f64,
    opts: MaskOptions,
    active_indices: &[usize],
    out: &mut [u8],
) -> Result<(), CoreError> {
    validate_min_frac(min_frac)?;
    mask_curvilinear_3d_frac_planes_into_target(
        regions,
        lon_b,
        lat_b,
        shape,
        opts,
        Some(active_indices),
        out,
        MinFracBoolTarget(min_frac),
    )
}

/// Computes packed 3D `(active_region, n_lat, n_lon)` boolean (`0`/`1` `u8`) mask over 2D
/// curvilinear cell bounds filtered by `min_frac` (`drop=True`) via 2-phase zero-copy scanning.
pub fn mask_curvilinear_3d_bool_min_frac_active(
    regions: &PreparedRegions,
    lon_b: &[f64],
    lat_b: &[f64],
    shape: (usize, usize),
    min_frac: f64,
    opts: MaskOptions,
) -> Result<(Vec<usize>, Vec<u8>), CoreError> {
    validate_min_frac(min_frac)?;
    let active = active_curvilinear_min_frac_regions(regions, lon_b, lat_b, shape, min_frac, opts)?;
    if active.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let (_, _, plane, _) = validate_curvilinear_bounds(lon_b, lat_b, shape)?;
    let total = active.len().checked_mul(plane).ok_or_else(|| {
        CoreError::InvalidGrid("3D active curvilinear min_frac mask size overflow".to_string())
    })?;
    let mut out = vec![0u8; total];
    mask_curvilinear_3d_bool_min_frac_subset_into(
        regions, lon_b, lat_b, shape, min_frac, opts, &active, &mut out,
    )?;
    Ok((active, out))
}

/// Computes native `f64` analytical 2D `(region, n_cells)` fractional overlap from explicit
/// per-cell quadrilateral corners `quads` (`n_cells * 8` flat `[lon0, lat0, ..., lon3, lat3]`)
/// directly into caller-allocated `out`.
pub fn mask_quads_3d_frac_f64_into(
    regions: &PreparedRegions,
    quads: &[f64],
    n_cells: usize,
    opts: MaskOptions,
    out: &mut [f64],
) -> Result<(), CoreError> {
    let expected_quads = n_cells
        .checked_mul(8)
        .ok_or_else(|| CoreError::InvalidGrid("quads length overflow".to_string()))?;
    if quads.len() != expected_quads {
        return Err(CoreError::InvalidGrid(format!(
            "quads length ({}) does not match n_cells * 8 ({})",
            quads.len(),
            expected_quads
        )));
    }
    let n_regions = regions.len();
    let total = n_regions
        .checked_mul(n_cells)
        .ok_or_else(|| CoreError::InvalidGrid("quads fractional mask size overflow".to_string()))?;
    if out.len() != total {
        return Err(CoreError::InvalidGrid(format!(
            "output slice length ({}) does not match n_regions * n_cells ({})",
            out.len(),
            total
        )));
    }
    if total == 0 {
        return Ok(());
    }

    let spatial = regions.spatial_index();
    let arena = regions.arena();
    let eval_region = |reg_idx: usize,
                       plane_out: &mut [f64],
                       buf_a: &mut Vec<(f64, f64)>,
                       buf_b: &mut Vec<(f64, f64)>| {
        plane_out.fill(0.0);
        let rec = &arena.regions[reg_idx];
        let p_start = rec.part_start as usize;
        let p_end = p_start + rec.part_count as usize;
        let parts = spatial.parts();
        for (c, dst) in plane_out.iter_mut().enumerate().take(n_cells) {
            let base = c * 8;
            let verts = [
                (quads[base], quads[base + 1]),
                (quads[base + 2], quads[base + 3]),
                (quads[base + 4], quads[base + 5]),
                (quads[base + 6], quads[base + 7]),
            ];
            let Some(quad) = prepare_quad(verts, opts.area_mode) else {
                continue;
            };
            let mut reg_f = 0.0_f64;
            for part in &parts[p_start..p_end] {
                let pf = eval_quad_part_frac(regions, part, &quad, opts, buf_a, buf_b);
                if pf > 0.0 {
                    reg_f = (reg_f + pf).clamp(0.0, 1.0);
                    if reg_f >= 1.0 {
                        break;
                    }
                }
            }
            *dst = reg_f;
        }
    };

    if opts.parallel && n_regions >= 4 && n_cells >= 256 {
        parallel::par_for_each_chunk_mut_with_init(
            out,
            n_cells,
            || (Vec::<(f64, f64)>::new(), Vec::<(f64, f64)>::new()),
            |(buf_a, buf_b), reg_idx, plane_out| {
                eval_region(reg_idx, plane_out, buf_a, buf_b);
            },
        );
    } else {
        let mut buf_a = Vec::new();
        let mut buf_b = Vec::new();
        for (reg_idx, plane_out) in out.chunks_exact_mut(n_cells).enumerate() {
            eval_region(reg_idx, plane_out, &mut buf_a, &mut buf_b);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RegionArenaBuilder;

    /// Reference implementation using full-ring scan + Sutherland–Hodgman clipping
    /// (the pre-Y-slab algorithm) for direct row-level numerical parity verification.
    #[expect(
        clippy::too_many_arguments,
        reason = "reference Sutherland-Hodgman parity helper mirrors row evaluator signature with regions, part, row bounds, lon grid, options, and scratch"
    )]
    fn eval_part_row_frac_sutherland_hodgman_ref(
        regions: &PreparedRegions,
        part: &PreparedPart,
        cy0: f64,
        cy1: f64,
        lon_edges: &[(f64, f64)],
        lon_asc: bool,
        grid_lon_min: f64,
        grid_lon_max: f64,
        opts: MaskOptions,
        scratch: &mut FracScratch,
    ) {
        let n_lon = lon_edges.len();
        if n_lon == 0 || cy1 <= cy0 || part.bbox.max_lat < cy0 || part.bbox.min_lat > cy1 {
            return;
        }
        let spatial = regions.spatial_index();
        let wrap = opts.wrap_lon || part.pole_mode != PoleMode::None;
        let shifts = lon_wrap_shift_range(
            part.bbox.min_lon,
            part.bbox.max_lon,
            grid_lon_min,
            grid_lon_max,
            wrap,
        );
        if shifts.is_empty() {
            return;
        }

        scratch.col_touched.resize(n_lon, 0);
        scratch.col_touched.fill(0);
        scratch.part_frac.resize(n_lon, 0.0);
        scratch.part_frac.fill(0.0);

        for ring in spatial.part_rings(part) {
            if ring.bbox.max_lat < cy0 || ring.bbox.min_lat > cy1 {
                continue;
            }
            let (r_lons, r_lats) = spatial.ring_clip_coords(ring);
            let nv = r_lons.len();
            if nv < 3 {
                continue;
            }
            for i in 0..nv {
                let j = if i + 1 == nv { 0 } else { i + 1 };
                let x0 = r_lons[i];
                let y0 = r_lats[i];
                let x1 = r_lons[j];
                let y1 = r_lats[j];
                let (ey_min, ey_max) = if y0 <= y1 { (y0, y1) } else { (y1, y0) };
                if ey_max <= cy0 || ey_min >= cy1 {
                    continue;
                }
                let (sx_min, sx_max) = if y0 == y1 {
                    if x0 <= x1 {
                        (x0, x1)
                    } else {
                        (x1, x0)
                    }
                } else {
                    let t_lo = ((cy0 - y0) / (y1 - y0)).clamp(0.0, 1.0);
                    let t_hi = ((cy1 - y0) / (y1 - y0)).clamp(0.0, 1.0);
                    let xa = x0 + t_lo * (x1 - x0);
                    let xb = x0 + t_hi * (x1 - x0);
                    if xa <= xb {
                        (xa, xb)
                    } else {
                        (xb, xa)
                    }
                };
                for k in shifts.clone() {
                    let delta = (k as f64) * 360.0;
                    let (c0, c1) =
                        overlapping_cell_range(lon_edges, sx_min + delta, sx_max + delta, lon_asc);
                    scratch.col_touched[c0..c1].fill(1);
                }
            }
        }

        let y_mid = 0.5 * (cy0 + cy1);
        if wrap && part.has_seam_crossing_hole {
            let interior_opts = MaskOptions {
                edge_rule: EdgeRule::Regionmask,
                wrap_lon: true,
                ..opts
            };
            for (c, &(cx0, cx1)) in lon_edges.iter().enumerate() {
                if scratch.col_touched[c] == 0 {
                    let x_mid = 0.5 * (cx0 + cx1);
                    if point_in_part(spatial, part, x_mid, y_mid, interior_opts) {
                        scratch.part_frac[c] = 1.0;
                    }
                }
            }
        } else {
            scratch.crossings.clear();
            for ring in spatial.part_rings(part) {
                if ring.bbox.max_lat < y_mid || ring.bbox.min_lat > y_mid {
                    continue;
                }
                let (r_lons, r_lats) = spatial.ring_clip_coords(ring);
                let nv = r_lons.len();
                for i in 0..nv {
                    let j = if i + 1 == nv { 0 } else { i + 1 };
                    let y0 = r_lats[i];
                    let y1 = r_lats[j];
                    if (y0 < y_mid) != (y1 < y_mid) {
                        let x0 = r_lons[i];
                        let x1 = r_lons[j];
                        let x_int = if x0 == x1 {
                            x0
                        } else {
                            x0 + (y_mid - y0) * (x1 - x0) / (y1 - y0)
                        };
                        scratch.crossings.push(x_int);
                    }
                }
            }
            if !scratch.crossings.is_empty() {
                scratch.crossings.sort_unstable_by(f64::total_cmp);
                for k in shifts.clone() {
                    let delta = (k as f64) * 360.0;
                    for &[x_left, x_right] in scratch.crossings.as_chunks::<2>().0 {
                        let (c0, c1) = overlapping_cell_range(
                            lon_edges,
                            x_left + delta,
                            x_right + delta,
                            lon_asc,
                        );
                        for c in c0..c1 {
                            if scratch.col_touched[c] == 0 {
                                let (cx0, cx1) = lon_edges[c];
                                let x_mid = 0.5 * (cx0 + cx1);
                                if x_mid > x_left + delta && x_mid <= x_right + delta {
                                    scratch.part_frac[c] = 1.0;
                                }
                            }
                        }
                    }
                }
            }
        }

        eval_part_row_frac_sutherland_hodgman_step3(
            spatial,
            part,
            cy0,
            cy1,
            lon_edges,
            lon_asc,
            shifts,
            opts.area_mode,
            scratch,
        );

        for c in 0..n_lon {
            let pf = scratch.part_frac[c].clamp(0.0, 1.0);
            if pf > 0.0 {
                scratch.region_frac[c] = (scratch.region_frac[c] + pf).clamp(0.0, 1.0);
            }
        }
    }

    fn make_ring(
        cx: f64,
        cy: f64,
        rx: f64,
        ry: f64,
        n: usize,
        cw: bool,
        wave: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let mut xs = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        for i in 0..n {
            let frac = (i as f64) / (n as f64);
            let theta = if cw {
                -2.0 * PI * frac
            } else {
                2.0 * PI * frac
            };
            let mod_r = 1.0 + wave * (5.0 * theta).sin();
            xs.push(cx + rx * mod_r * theta.cos());
            ys.push(cy + ry * mod_r * theta.sin());
        }
        (xs, ys)
    }

    fn assert_part_row_parity(
        regions: &PreparedRegions,
        lon: &[f64],
        lat: &[f64],
        opts: MaskOptions,
        label: &str,
    ) {
        let (lon_edges, lat_edges) = resolve_rectilinear_edges(lon, lat, None, None).unwrap();
        let lon_asc = lon.len() < 2 || lon[0] <= lon[lon.len() - 1];
        let mut grid_lon_min = f64::INFINITY;
        let mut grid_lon_max = f64::NEG_INFINITY;
        for &(lo, hi) in &lon_edges {
            grid_lon_min = grid_lon_min.min(lo);
            grid_lon_max = grid_lon_max.max(hi);
        }
        let n_lon = lon_edges.len();
        let mut scratch_fast = FracScratch::default();
        let mut scratch_ref = FracScratch::default();
        scratch_fast.region_frac.resize(n_lon, 0.0);
        scratch_ref.region_frac.resize(n_lon, 0.0);

        let mut max_diff = 0.0_f64;
        for (r, &(cy0, cy1)) in lat_edges.iter().enumerate() {
            for part in regions.spatial_index().parts() {
                scratch_fast.region_frac.fill(0.0);
                scratch_ref.region_frac.fill(0.0);
                eval_part_row_frac(
                    regions,
                    part,
                    cy0,
                    cy1,
                    &lon_edges,
                    lon_asc,
                    grid_lon_min,
                    grid_lon_max,
                    opts,
                    &mut scratch_fast,
                );
                eval_part_row_frac_sutherland_hodgman_ref(
                    regions,
                    part,
                    cy0,
                    cy1,
                    &lon_edges,
                    lon_asc,
                    grid_lon_min,
                    grid_lon_max,
                    opts,
                    &mut scratch_ref,
                );
                for c in 0..n_lon {
                    let d = (scratch_fast.region_frac[c] - scratch_ref.region_frac[c]).abs();
                    if d > max_diff {
                        max_diff = d;
                    }
                    assert!(
                        d <= 1e-12,
                        "{label}: row={r} [{cy0}, {cy1}] col={c} fast={} ref={} diff={d}",
                        scratch_fast.region_frac[c],
                        scratch_ref.region_frac[c]
                    );
                }
            }
        }
        assert!(max_diff <= 1e-12, "{label}: max_diff={max_diff}");
    }

    #[test]
    fn test_eval_part_row_frac_yslab_parity_planar_spherical_holes_cw_ccw_antimeridian_polar() {
        let mut builder = RegionArenaBuilder::new();

        // Region 0: High-vertex CCW wavy polygon with a CW hole and a CCW hole (slab_count > 0).
        let (ext0_x, ext0_y) = make_ring(10.0, 20.0, 18.0, 14.0, 160, false, 0.15);
        let (h0a_x, h0a_y) = make_ring(4.0, 18.0, 5.0, 4.5, 64, true, 0.1);
        let (h0b_x, h0b_y) = make_ring(17.0, 22.0, 4.0, 3.5, 64, false, 0.08);
        builder
            .push_region(
                0,
                "CCW_With_Holes",
                "CWH",
                None,
                &[(
                    &ext0_x,
                    &ext0_y,
                    vec![(&h0a_x[..], &h0a_y[..]), (&h0b_x[..], &h0b_y[..])],
                )],
            )
            .unwrap();

        // Region 1: High-vertex CW exterior with a CW hole and flat horizontal segments on integer latitudes.
        let mut ext1_x = Vec::new();
        let mut ext1_y = Vec::new();
        for i in 0..40 {
            ext1_x.push(-40.0 + (i as f64) * 0.5);
            ext1_y.push(10.0);
        }
        ext1_x.push(-15.0);
        ext1_y.push(-10.0);
        for i in 0..40 {
            ext1_x.push(-20.0 - (i as f64) * 0.5);
            ext1_y.push(-10.0);
        }
        ext1_x.push(-45.0);
        ext1_y.push(10.0);
        let (h1_x, h1_y) = make_ring(-30.0, 0.0, 4.0, 5.0, 48, true, 0.0);
        builder
            .push_region(
                1,
                "CW_Flat_And_Long_Edges",
                "CWF",
                None,
                &[(&ext1_x, &ext1_y, vec![(&h1_x[..], &h1_y[..])])],
            )
            .unwrap();

        // Region 2: Antimeridian-crossing high-vertex polygon with hole.
        let (ext2_x, ext2_y) = make_ring(179.0, -25.0, 12.0, 10.0, 128, false, 0.12);
        let ext2_x_wrapped: Vec<f64> = ext2_x
            .iter()
            .map(|&x| if x > 180.0 { x - 360.0 } else { x })
            .collect();
        let (h2_x, h2_y) = make_ring(179.5, -25.0, 3.5, 3.0, 48, true, 0.05);
        let h2_x_wrapped: Vec<f64> = h2_x
            .iter()
            .map(|&x| if x > 180.0 { x - 360.0 } else { x })
            .collect();
        builder
            .push_region(
                2,
                "Antimeridian_HighV",
                "ANT",
                None,
                &[(
                    &ext2_x_wrapped,
                    &ext2_y,
                    vec![(&h2_x_wrapped[..], &h2_y[..])],
                )],
            )
            .unwrap();

        // Region 3: Polar cap (stays on Sutherland–Hodgman fallback).
        let n_p = 96;
        let mut p_x = Vec::with_capacity(n_p);
        let mut p_y = Vec::with_capacity(n_p);
        for i in 0..n_p {
            let lon = -180.0 + (i as f64) * (360.0 / (n_p as f64));
            p_x.push(lon);
            p_y.push(-72.0 + 3.0 * (2.0 * PI * (i as f64) / (n_p as f64)).sin());
        }
        builder
            .push_region(3, "SouthPole", "SP", None, &[(&p_x, &p_y, vec![])])
            .unwrap();

        let regions = PreparedRegions::new(builder.build()).unwrap();
        let parts = regions.spatial_index().parts();
        assert!(parts[0].slab_count > 0);
        assert!(parts[1].slab_count > 0);
        assert!(parts[2].slab_count > 0);
        assert_ne!(parts[3].pole_mode, PoleMode::None);

        let lon_180: Vec<f64> = (-179..=179).step_by(2).map(|v| v as f64).collect();
        let lon_360: Vec<f64> = (1..=359).step_by(2).map(|v| v as f64).collect();
        let lon_desc: Vec<f64> = lon_180.iter().copied().rev().collect();
        let lat: Vec<f64> = (-89..=45).step_by(2).map(|v| v as f64).collect();

        for area_mode in [AreaMode::Planar, AreaMode::Spherical] {
            let opts = MaskOptions {
                area_mode,
                wrap_lon: true,
                ..Default::default()
            };
            assert_part_row_parity(
                &regions,
                &lon_180,
                &lat,
                opts,
                &format!("{area_mode:?}_lon180"),
            );
            assert_part_row_parity(
                &regions,
                &lon_360,
                &lat,
                opts,
                &format!("{area_mode:?}_lon360"),
            );
            assert_part_row_parity(
                &regions,
                &lon_desc,
                &lat,
                opts,
                &format!("{area_mode:?}_londesc"),
            );
        }
    }

    #[test]
    #[ignore = "manual performance benchmark; run with --release -- --ignored --nocapture"]
    fn bench_yslab_vs_sutherland_hodgman_high_res() {
        use std::time::Instant;

        let mut builder = RegionArenaBuilder::new();
        // 4 high-vertex polygons (> 5,000 vertices each, with holes)
        let centers = [(-90.0, 35.0), (15.0, 48.0), (105.0, 25.0), (-60.0, -20.0)];
        for (idx, &(cx, cy)) in centers.iter().enumerate() {
            let (ex, ey) = make_ring(cx, cy, 24.0, 18.0, 6000, idx % 2 == 1, 0.12);
            let (hx, hy) = make_ring(cx + 3.0, cy - 2.0, 6.0, 5.0, 1000, true, 0.08);
            builder
                .push_region(
                    idx as i32,
                    &format!("R{idx}"),
                    &format!("R{idx}"),
                    None,
                    &[(&ex, &ey, vec![(&hx[..], &hy[..])])],
                )
                .unwrap();
        }
        let regions = PreparedRegions::new(builder.build()).unwrap();

        for (n_lat, n_lon) in [(720_usize, 1440_usize), (1800_usize, 3600_usize)] {
            let lon: Vec<f64> = (0..n_lon)
                .map(|i| -180.0 + ((i as f64) + 0.5) * (360.0 / (n_lon as f64)))
                .collect();
            let lat: Vec<f64> = (0..n_lat)
                .map(|j| -90.0 + ((j as f64) + 0.5) * (180.0 / (n_lat as f64)))
                .collect();
            let (lon_edges, lat_edges) = resolve_rectilinear_edges(&lon, &lat, None, None).unwrap();
            let grid_lon_min = lon_edges.first().map_or(-180.0, |e| e.0);
            let grid_lon_max = lon_edges.last().map_or(180.0, |e| e.1);

            let opts = MaskOptions {
                area_mode: AreaMode::Spherical,
                wrap_lon: true,
                parallel: false,
                ..Default::default()
            };

            let mut scratch_ref = FracScratch::default();
            scratch_ref.region_frac.resize(n_lon, 0.0);
            let t0 = Instant::now();
            for &(cy0, cy1) in &lat_edges {
                for part in regions.spatial_index().parts() {
                    scratch_ref.region_frac.fill(0.0);
                    eval_part_row_frac_sutherland_hodgman_ref(
                        &regions,
                        part,
                        cy0,
                        cy1,
                        &lon_edges,
                        true,
                        grid_lon_min,
                        grid_lon_max,
                        opts,
                        &mut scratch_ref,
                    );
                }
            }
            let ref_ms = t0.elapsed().as_secs_f64() * 1e3;

            let mut scratch_fast = FracScratch::default();
            scratch_fast.region_frac.resize(n_lon, 0.0);
            let t1 = Instant::now();
            for &(cy0, cy1) in &lat_edges {
                for part in regions.spatial_index().parts() {
                    scratch_fast.region_frac.fill(0.0);
                    eval_part_row_frac(
                        &regions,
                        part,
                        cy0,
                        cy1,
                        &lon_edges,
                        true,
                        grid_lon_min,
                        grid_lon_max,
                        opts,
                        &mut scratch_fast,
                    );
                }
            }
            let fast_ms = t1.elapsed().as_secs_f64() * 1e3;

            let par_opts = MaskOptions {
                parallel: true,
                ..opts
            };
            let t2 = Instant::now();
            let _frac3d = regions
                .mask_rectilinear_3d_frac(&lon, &lat, par_opts)
                .unwrap();
            let mask_3d_frac_ms = t2.elapsed().as_secs_f64() * 1e3;

            let t3 = Instant::now();
            let _plan = crate::ReductionPlan::build_rectilinear_with_bounds(
                &regions, &lon, &lat, None, None, None, true, false, par_opts,
            )
            .unwrap();
            let compile_reducer_ms = t3.elapsed().as_secs_f64() * 1e3;

            eprintln!(
                "grid={n_lat}x{n_lon} (4 parts x 7000 verts): ref={ref_ms:.2}ms fast={fast_ms:.2}ms speedup={:.1}x | mask_3D_frac={mask_3d_frac_ms:.2}ms compile_reducer={compile_reducer_ms:.2}ms",
                ref_ms / fast_ms.max(1e-6)
            );
        }
    }

    #[test]
    fn test_sparse_frac_bounded_scans_skip_off_grid_and_gap_rows_and_cols() {
        let n_lat = 1000usize;
        let n_lon = 2000usize;
        let lon: Vec<f64> = (0..n_lon)
            .map(|i| -180.0 + ((i as f64) + 0.5) * (360.0 / (n_lon as f64)))
            .collect();
        let lat: Vec<f64> = (0..n_lat)
            .map(|j| -80.0 + ((j as f64) + 0.5) * (160.0 / (n_lat as f64)))
            .collect();
        let opts = MaskOptions {
            area_mode: AreaMode::Spherical,
            wrap_lon: true,
            parallel: false,
            ..Default::default()
        };

        // 1. Off-grid regions incur zero row or column scans.
        let mut off_builder = crate::RegionArenaBuilder::new();
        for i in 0..100i32 {
            let x0 = -100.0 + (i as f64);
            let xs = [x0, x0 + 0.5, x0 + 0.5, x0];
            let ys = [85.0, 85.0, 86.0, 86.0];
            off_builder
                .push_region(
                    i,
                    &format!("OFF{i}"),
                    &format!("OFF{i}"),
                    None,
                    &[(&xs, &ys, vec![])],
                )
                .unwrap();
        }
        let off_regions = PreparedRegions::new(off_builder.build()).unwrap();
        test_scan_stats::reset();
        let off_sparse = mask_rectilinear_3d_sparse_frac(&off_regions, &lon, &lat, opts).unwrap();
        let off_stats = test_scan_stats::snapshot();
        assert!(off_sparse.cell_indices.is_empty());
        assert_eq!(off_stats.regions_evaluated, 0);
        assert_eq!(off_stats.rows_evaluated, 0);
        assert_eq!(off_stats.region_cols_scanned, 0);
        assert_eq!(off_stats.part_cols_scanned, 0);

        // 2. Disjoint multi-part region skips gap rows and non-overlapping columns.
        let mut mp_builder = crate::RegionArenaBuilder::new();
        let p0x = [-150.0, -149.0, -149.0, -150.0];
        let p0y = [-60.0, -60.0, -59.0, -59.0];
        let p1x = [140.0, 141.0, 141.0, 140.0];
        let p1y = [50.0, 50.0, 51.0, 51.0];
        mp_builder
            .push_region(
                0,
                "Disjoint",
                "DJ",
                None,
                &[(&p0x, &p0y, vec![]), (&p1x, &p1y, vec![])],
            )
            .unwrap();
        let mp_regions = PreparedRegions::new(mp_builder.build()).unwrap();
        test_scan_stats::reset();
        let mp_sparse = mask_rectilinear_3d_sparse_frac(&mp_regions, &lon, &lat, opts).unwrap();
        let mp_stats = test_scan_stats::snapshot();
        assert_eq!(mp_stats.regions_evaluated, 1);
        assert!(
            mp_stats.rows_evaluated > 0 && mp_stats.rows_evaluated <= 20,
            "expected bounded rows_evaluated (gap rows skipped), got {}",
            mp_stats.rows_evaluated
        );
        assert!(
            mp_stats.region_cols_scanned <= mp_stats.rows_evaluated * 24,
            "expected bounded region_cols_scanned, got {} for {} rows",
            mp_stats.region_cols_scanned,
            mp_stats.rows_evaluated
        );
        assert!(
            mp_stats.part_cols_scanned <= mp_stats.rows_evaluated * 16,
            "expected bounded part_cols_scanned, got {} for {} rows",
            mp_stats.part_cols_scanned,
            mp_stats.rows_evaluated
        );
        // Verify CSR indices are strictly ascending.
        for w in mp_sparse.cell_indices.windows(2) {
            assert!(
                w[0] < w[1],
                "CSR cell_indices not strictly ascending: {w:?}"
            );
        }

        // 3. Direct eval_part_row_frac keeps col_touched and part_frac zeroed outside active spans.
        let (lon_edges, lat_edges) = resolve_rectilinear_edges(&lon, &lat, None, None).unwrap();
        let grid_lon_min = lon_edges[0].0;
        let grid_lon_max = lon_edges[n_lon - 1].1;
        let part = &mp_regions.spatial_index().parts()[0];
        let mut scratch = FracScratch::default();
        scratch.region_frac.resize(n_lon, 0.0);
        let (r0, r1) =
            overlapping_cell_range(&lat_edges, part.bbox.min_lat, part.bbox.max_lat, true);
        assert!(r0 < r1);
        for row_idx in r0..r1 {
            let (cy0, cy1) = lat_edges[row_idx];
            eval_part_row_frac(
                &mp_regions,
                part,
                cy0,
                cy1,
                &lon_edges,
                true,
                grid_lon_min,
                grid_lon_max,
                opts,
                &mut scratch,
            );
            assert!(
                scratch.col_touched.iter().all(|&v| v == 0),
                "col_touched must be strictly zeroed after eval_part_row_frac"
            );
            assert!(
                scratch.part_frac.iter().all(|&v| v == 0.0),
                "part_frac must be strictly zeroed after eval_part_row_frac"
            );
        }
    }
}
