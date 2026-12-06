//! Exact analytical cell-polygon fractional overlap via Sutherland–Hodgman clipping
//! for `AreaMode::Planar` and `AreaMode::Spherical` (`y = sin(lat)` area preservation).

use std::f64::consts::PI;

use rayon::prelude::*;

use crate::geometry::{infer_cell_edges, lon_wrap_shift_range};
use crate::scanline::{
    overlapping_cell_range, region_may_intersect_grid, should_parallelize_work, PAR_WORK_THRESHOLD,
};
use crate::spatial::PreparedPart;
use crate::{AreaMode, CoreError, MaskOptions, PoleMode, PreparedRegions, SparseMask3D};

const DEG2RAD: f64 = PI / 180.0;

/// Reusable per-thread scratch buffers for zero-allocation Sutherland–Hodgman clipping.
#[derive(Default)]
struct FracScratch {
    row_poly: Vec<(f64, f64)>,
    clip_a: Vec<(f64, f64)>,
    clip_b: Vec<(f64, f64)>,
    crossings: Vec<f64>,
    col_touched: Vec<u8>,
    part_frac: Vec<f64>,
    region_frac: Vec<f64>,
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

/// Computes unsigned planar area of a closed vertex slice `(x, y)` using origin shift for precision.
#[inline]
fn polygon_planar_area(pts: &[(f64, f64)]) -> f64 {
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
    0.5 * acc.abs()
}

/// Computes unsigned exact spherical area (`|∮ sin(lat) dlon|`, in radians²) for a closed
/// polygon with straight edges in `(lon_deg, lat_deg)`.
#[inline]
fn polygon_spherical_area(pts: &[(f64, f64)]) -> f64 {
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
    acc.abs()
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

/// Evaluates fractional overlap of a single `part` across all columns of row `row_idx`
/// (`[cy0, cy1]`), adding into `scratch.region_frac[0..n_lon]`. Zero heap allocations.
#[allow(clippy::too_many_arguments)]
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

    // Step 1: Mark columns touched by ANY original ring edge overlapping [cy0, cy1].
    // Any untouched column cannot intersect ∂(part), so its fraction is strictly 0.0 or 1.0!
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
            // Compute x-interval of segment clamped to [cy0, cy1].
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
                let (c0, c1) = overlapping_cell_range(
                    lon_edges,
                    sx_min + delta,
                    sx_max + delta,
                    lon_asc,
                );
                scratch.col_touched[c0..c1].fill(1);
            }
        }
    }

    // Step 2: Interior fast-path (1.0) via 1D scanline at y_mid for untouched columns.
    let y_mid = 0.5 * (cy0 + cy1);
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

    // Step 3: Exact Sutherland–Hodgman clipping ONLY for boundary cells (`col_touched[c] == 1`).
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
                let c_area = cell_area(cx0, cx1, cy0, cy1, opts.area_mode);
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
                    let area = clipped_poly_area(clipped, opts.area_mode);
                    if area > 0.0 {
                        scratch.part_frac[c] += sign * (area / c_area);
                    }
                }
            }
        }
    }

    for c in 0..n_lon {
        let pf = scratch.part_frac[c].clamp(0.0, 1.0);
        if pf > 0.0 {
            scratch.region_frac[c] = (scratch.region_frac[c] + pf).clamp(0.0, 1.0);
        }
    }
}

/// Computes dense 3D `(region, lat, lon)` analytical fractional overlap weights in `[0.0, 1.0]`.
pub fn mask_rectilinear_3d_frac(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
) -> Result<Vec<f32>, CoreError> {
    let plane = lat
        .len()
        .checked_mul(lon.len())
        .ok_or_else(|| CoreError::InvalidGrid("grid plane size overflow".to_string()))?;
    let total = regions
        .len()
        .checked_mul(plane)
        .ok_or_else(|| CoreError::InvalidGrid("3D fractional mask size overflow".to_string()))?;
    let mut out = vec![0.0f32; total];
    mask_rectilinear_3d_frac_into(regions, lon, lat, opts, &mut out)?;
    Ok(out)
}

/// Computes dense 3D `(region, lat, lon)` analytical fractional overlap weights directly into caller `out`.
pub fn mask_rectilinear_3d_frac_into(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
    out: &mut [f32],
) -> Result<(), CoreError> {
    let n_regions = regions.len();
    let n_lat = lat.len();
    let n_lon = lon.len();
    let plane = n_lat
        .checked_mul(n_lon)
        .ok_or_else(|| CoreError::InvalidGrid("grid plane size overflow".to_string()))?;
    let total = n_regions
        .checked_mul(plane)
        .ok_or_else(|| CoreError::InvalidGrid("3D fractional mask size overflow".to_string()))?;
    if out.len() != total {
        return Err(CoreError::InvalidGrid(format!(
            "output slice length ({}) does not match n_regions * n_lat * n_lon ({})",
            out.len(),
            total
        )));
    }

    let lon_edges = infer_cell_edges(lon, None)?;
    let lat_edges = infer_cell_edges(lat, Some((-90.0, 90.0)))?;

    if total == 0 {
        return Ok(());
    }

    let lon_asc = n_lon < 2 || lon[1] > lon[0];
    let lat_asc = n_lat < 2 || lat[1] > lat[0];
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

    if opts.parallel && n_regions >= 8 {
        out.par_chunks_exact_mut(plane)
            .enumerate()
            .for_each_init(FracScratch::default, |scratch, (reg_idx, plane_out)| {
                if !region_may_intersect_grid(
                    regions,
                    reg_idx,
                    grid_lon_min,
                    grid_lon_max,
                    grid_lat_min,
                    grid_lat_max,
                    opts.wrap_lon,
                ) {
                    plane_out.fill(0.0);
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
                        row_out.fill(0.0);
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
                        *dst = val as f32;
                    }
                }
            });
    } else if should_parallelize_work(n_lat, plane, opts) {
        for (reg_idx, plane_out) in out.chunks_exact_mut(plane).enumerate() {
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
                plane_out.par_chunks_mut(chunk).for_each(|c| c.fill(0.0));
                continue;
            }
            let rec = &arena.regions[reg_idx];
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            plane_out
                .par_chunks_exact_mut(n_lon)
                .enumerate()
                .for_each_init(FracScratch::default, |scratch, (row_idx, row_out)| {
                    let (cy0, cy1) = lat_edges[row_idx];
                    let row_hits_any_part = (p_start..p_end).any(|p_idx| {
                        let part = &spatial.parts()[p_idx];
                        part.bbox.max_lat >= cy0 && part.bbox.min_lat <= cy1
                    });
                    if !row_hits_any_part {
                        row_out.fill(0.0);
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
                        *dst = val as f32;
                    }
                });
        }
    } else {
        let mut scratch = FracScratch::default();
        for (reg_idx, plane_out) in out.chunks_exact_mut(plane).enumerate() {
            if !region_may_intersect_grid(
                regions,
                reg_idx,
                grid_lon_min,
                grid_lon_max,
                grid_lat_min,
                grid_lat_max,
                opts.wrap_lon,
            ) {
                plane_out.fill(0.0);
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
                    row_out.fill(0.0);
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
                    *dst = val as f32;
                }
            }
        }
    }

    Ok(())
}

/// Evaluates a single region into a lazily allocated `(n_lat, n_lon)` `f32` fractional plane,
/// returning `None` without allocating any dense plane when every cell has `val <= 0.0f32`.
#[allow(clippy::too_many_arguments)]
fn eval_active_frac_region(
    regions: &PreparedRegions,
    reg_idx: usize,
    lat_edges: &[(f64, f64)],
    lon_edges: &[(f64, f64)],
    lon_asc: bool,
    grid_lon_min: f64,
    grid_lon_max: f64,
    plane: usize,
    opts: MaskOptions,
    scratch: &mut FracScratch,
) -> Option<(usize, Vec<f32>)> {
    let spatial = regions.spatial_index();
    let rec = &regions.arena().regions[reg_idx];
    let p_start = rec.part_start as usize;
    let p_end = p_start + rec.part_count as usize;
    let n_lon = lon_edges.len();
    let mut plane_opt: Option<Vec<f32>> = None;

    for (row_idx, &(cy0, cy1)) in lat_edges.iter().enumerate() {
        let row_hits_any_part = (p_start..p_end).any(|p_idx| {
            let part = &spatial.parts()[p_idx];
            part.bbox.max_lat >= cy0 && part.bbox.min_lat <= cy1
        });
        if !row_hits_any_part {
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
                lon_edges,
                lon_asc,
                grid_lon_min,
                grid_lon_max,
                opts,
                scratch,
            );
        }
        if let Some(ref mut buf) = plane_opt {
            let row_out = &mut buf[row_idx * n_lon..(row_idx + 1) * n_lon];
            for (dst, &val) in row_out.iter_mut().zip(scratch.region_frac.iter()) {
                *dst = val as f32;
            }
        } else if scratch.region_frac.iter().any(|&v| (v as f32) > 0.0) {
            let mut buf = vec![0.0f32; plane];
            let row_out = &mut buf[row_idx * n_lon..(row_idx + 1) * n_lon];
            for (dst, &val) in row_out.iter_mut().zip(scratch.region_frac.iter()) {
                *dst = val as f32;
            }
            plane_opt = Some(buf);
        }
    }

    plane_opt.map(|buf| (reg_idx, buf))
}

/// Computes analytical 3D `(active_region, lat, lon)` fractional overlap weights for non-empty
/// regions (`drop=True` native fast-path), returning `(active_region_indices, packed_planes)`
/// without allocating dense planes for empty regions.
pub fn mask_rectilinear_3d_frac_active(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
) -> Result<(Vec<usize>, Vec<f32>), CoreError> {
    let n_regions = regions.len();
    let n_lat = lat.len();
    let n_lon = lon.len();
    let plane = n_lat
        .checked_mul(n_lon)
        .ok_or_else(|| CoreError::InvalidGrid("grid plane size overflow".to_string()))?;

    let lon_edges = infer_cell_edges(lon, None)?;
    let lat_edges = infer_cell_edges(lat, Some((-90.0, 90.0)))?;

    if n_regions == 0 || plane == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let lon_asc = n_lon < 2 || lon[1] > lon[0];
    let lat_asc = n_lat < 2 || lat[1] > lat[0];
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
        return Ok((Vec::new(), Vec::new()));
    }

    let spatial = regions.spatial_index();
    let arena = regions.arena();

    let active_planes: Vec<(usize, Vec<f32>)> = if opts.parallel && candidate_regions.len() >= 8 {
        candidate_regions
            .par_iter()
            .map_init(FracScratch::default, |scratch, &reg_idx| {
                eval_active_frac_region(
                    regions,
                    reg_idx,
                    &lat_edges,
                    &lon_edges,
                    lon_asc,
                    grid_lon_min,
                    grid_lon_max,
                    plane,
                    opts,
                    scratch,
                )
            })
            .flatten()
            .collect()
    } else if should_parallelize_work(n_lat, plane, opts) {
        let mut out_planes = Vec::new();
        for &reg_idx in &candidate_regions {
            let rec = &arena.regions[reg_idx];
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            let row_hits: Vec<Option<Vec<f32>>> = (0..n_lat)
                .into_par_iter()
                .map_init(FracScratch::default, |scratch, row_idx| {
                    let (cy0, cy1) = lat_edges[row_idx];
                    let row_hits_any_part = (p_start..p_end).any(|p_idx| {
                        let part = &spatial.parts()[p_idx];
                        part.bbox.max_lat >= cy0 && part.bbox.min_lat <= cy1
                    });
                    if !row_hits_any_part {
                        return None;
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
                    if scratch.region_frac.iter().any(|&v| (v as f32) > 0.0) {
                        Some(scratch.region_frac.iter().map(|&v| v as f32).collect())
                    } else {
                        None
                    }
                })
                .collect();
            if row_hits.iter().any(|r| r.is_some()) {
                let mut buf = vec![0.0f32; plane];
                buf.par_chunks_exact_mut(n_lon)
                    .zip(row_hits.into_par_iter())
                    .for_each(|(dst, src_opt)| {
                        if let Some(src) = src_opt {
                            dst.copy_from_slice(&src);
                        } else {
                            dst.fill(0.0);
                        }
                    });
                out_planes.push((reg_idx, buf));
            }
        }
        out_planes
    } else {
        let mut scratch = FracScratch::default();
        candidate_regions
            .iter()
            .filter_map(|&reg_idx| {
                eval_active_frac_region(
                    regions,
                    reg_idx,
                    &lat_edges,
                    &lon_edges,
                    lon_asc,
                    grid_lon_min,
                    grid_lon_max,
                    plane,
                    opts,
                    &mut scratch,
                )
            })
            .collect()
    };

    if active_planes.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    if active_planes.len() == 1 {
        let (idx, buf) = active_planes.into_iter().next().unwrap();
        return Ok((vec![idx], buf));
    }

    let active_indices: Vec<usize> = active_planes.iter().map(|(i, _)| *i).collect();
    let total = active_planes
        .len()
        .checked_mul(plane)
        .ok_or_else(|| CoreError::InvalidGrid("3D active fractional mask size overflow".to_string()))?;
    let mut packed = vec![0.0f32; total];
    if opts.parallel && total >= PAR_WORK_THRESHOLD && rayon::current_num_threads() > 1 {
        packed
            .par_chunks_exact_mut(plane)
            .zip(active_planes.par_iter())
            .for_each(|(dst, (_, src))| dst.copy_from_slice(src));
    } else {
        for (dst, (_, src)) in packed.chunks_exact_mut(plane).zip(active_planes.iter()) {
            dst.copy_from_slice(src);
        }
    }
    Ok((active_indices, packed))
}

/// Computes CSR sparse 3D analytical fractional overlap weights.
pub fn mask_rectilinear_3d_sparse_frac(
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

    let lon_edges = infer_cell_edges(lon, None)?;
    let lat_edges = infer_cell_edges(lat, Some((-90.0, 90.0)))?;

    if n_regions == 0 || plane == 0 {
        return Ok(SparseMask3D::empty(n_regions, n_lat, n_lon, true));
    }

    let lon_asc = n_lon < 2 || lon[1] > lon[0];
    let (grid_lon_min, grid_lon_max) = if lon_asc {
        (lon_edges[0].0, lon_edges[n_lon - 1].1)
    } else {
        (lon_edges[n_lon - 1].0, lon_edges[0].1)
    };

    let spatial = regions.spatial_index();
    let arena = regions.arena();

    let compute_region = |reg_idx: usize, scratch: &mut FracScratch| -> (Vec<u32>, Vec<f32>) {
        let rec = &arena.regions[reg_idx];
        let p_start = rec.part_start as usize;
        let p_end = p_start + rec.part_count as usize;
        let mut cells = Vec::new();
        let mut weights = Vec::new();

        for (row_idx, &(cy0, cy1)) in lat_edges.iter().enumerate() {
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
            let row_base = row_idx * n_lon;
            for (c, &w) in scratch.region_frac.iter().enumerate() {
                let wf = w as f32;
                if wf > 0.0 {
                    cells.push((row_base + c) as u32);
                    weights.push(wf);
                }
            }
        }
        (cells, weights)
    };

    let per_region: Vec<(Vec<u32>, Vec<f32>)> = if opts.parallel && n_regions >= 4 {
        (0..n_regions)
            .into_par_iter()
            .map_init(FracScratch::default, |scratch, reg_idx| {
                compute_region(reg_idx, scratch)
            })
            .collect()
    } else {
        let mut scratch = FracScratch::default();
        (0..n_regions)
            .map(|reg_idx| compute_region(reg_idx, &mut scratch))
            .collect()
    };

    let total_nnz: usize = per_region.iter().map(|(c, _)| c.len()).sum();
    let mut indptr = Vec::with_capacity(n_regions + 1);
    let mut cell_indices = Vec::with_capacity(total_nnz);
    let mut weights = Vec::with_capacity(total_nnz);
    indptr.push(0);
    for (c, w) in per_region {
        cell_indices.extend_from_slice(&c);
        weights.extend_from_slice(&w);
        indptr.push(cell_indices.len());
    }

    Ok(SparseMask3D {
        n_regions,
        n_lat,
        n_lon,
        indptr,
        cell_indices,
        weights: Some(weights),
    })
}
