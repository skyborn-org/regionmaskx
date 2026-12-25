//! 2D curvilinear (`8x8` tile fast-skip/fill) and 1D unstructured / HEALPix /
//! reduced-Gaussian point-in-polygon rasterization.

use rayon::prelude::*;

use crate::geometry::{lon_wrap_shift_range, normalize_lon};
use crate::scanline::{compute_region_ranks, point_in_nonpolar_part_unwrapped, point_in_part};
use crate::spatial::{PreparedPart, RegionSpatialIndex};
use crate::{BBox, CoreError, EdgeRule, MaskOptions, PoleMode, PreparedRegions};

pub(crate) const TILE_DIM: usize = 8;
const UNSTRUCTURED_CHUNK: usize = 32;
const PAR_CELL_THRESHOLD: usize = 4096;

#[derive(Default)]
struct PointScratch {
    candidates: Vec<u32>,
    ranked: Vec<(u32, u32)>,
}

/// Precomputed bounding box and finiteness summary for an `8x8` curvilinear tile (or strip).
#[derive(Clone, Copy)]
pub(crate) struct CurvilinearTileBox {
    pub bbox: BBox,
    pub all_finite: bool,
    pub any_finite: bool,
    pub straddles_antimeridian: bool,
    pub neg_lon: (f64, f64),
    pub pos_lon: (f64, f64),
}

impl CurvilinearTileBox {
    /// Computes the bounding box of sub-rectangle `[r0..r1, c0..c1]` on an `(n_lat, n_lon)` grid.
    #[inline]
    pub(crate) fn compute(
        lon: &[f64],
        lat: &[f64],
        n_lon: usize,
        r0: usize,
        r1: usize,
        c0: usize,
        c1: usize,
    ) -> Self {
        let mut min_lon = f64::INFINITY;
        let mut max_lon = f64::NEG_INFINITY;
        let mut min_lat = f64::INFINITY;
        let mut max_lat = f64::NEG_INFINITY;
        let mut neg_min = f64::INFINITY;
        let mut neg_max = f64::NEG_INFINITY;
        let mut pos_min = f64::INFINITY;
        let mut pos_max = f64::NEG_INFINITY;
        let mut all_finite = true;
        let mut any_finite = false;

        for r in r0..r1 {
            let row_base = r * n_lon;
            for c in c0..c1 {
                let px = lon[row_base + c];
                let py = lat[row_base + c];
                if px.is_finite() && py.is_finite() {
                    any_finite = true;
                    if px < min_lon {
                        min_lon = px;
                    }
                    if px > max_lon {
                        max_lon = px;
                    }
                    if py < min_lat {
                        min_lat = py;
                    }
                    if py > max_lat {
                        max_lat = py;
                    }
                    let nx = normalize_lon(px, false);
                    if nx < 0.0 {
                        if nx < neg_min {
                            neg_min = nx;
                        }
                        if nx > neg_max {
                            neg_max = nx;
                        }
                    } else {
                        if nx < pos_min {
                            pos_min = nx;
                        }
                        if nx > pos_max {
                            pos_max = nx;
                        }
                    }
                } else {
                    all_finite = false;
                }
            }
        }

        let straddles_antimeridian = any_finite && (max_lon - min_lon) > 180.0;
        Self {
            bbox: BBox::new(min_lon, min_lat, max_lon, max_lat),
            all_finite,
            any_finite,
            straddles_antimeridian,
            neg_lon: (neg_min, neg_max),
            pos_lon: (pos_min, pos_max),
        }
    }

    #[inline]
    pub(crate) fn merge_slice(tiles: &[Self]) -> Self {
        let mut min_lon = f64::INFINITY;
        let mut max_lon = f64::NEG_INFINITY;
        let mut min_lat = f64::INFINITY;
        let mut max_lat = f64::NEG_INFINITY;
        let mut neg_min = f64::INFINITY;
        let mut neg_max = f64::NEG_INFINITY;
        let mut pos_min = f64::INFINITY;
        let mut pos_max = f64::NEG_INFINITY;
        let mut all_finite = !tiles.is_empty();
        let mut any_finite = false;
        let mut any_straddle = false;

        for t in tiles {
            all_finite &= t.all_finite;
            if t.any_finite {
                any_finite = true;
                min_lon = min_lon.min(t.bbox.min_lon);
                max_lon = max_lon.max(t.bbox.max_lon);
                min_lat = min_lat.min(t.bbox.min_lat);
                max_lat = max_lat.max(t.bbox.max_lat);
                any_straddle |= t.straddles_antimeridian;
                if t.neg_lon.0 <= t.neg_lon.1 {
                    neg_min = neg_min.min(t.neg_lon.0);
                    neg_max = neg_max.max(t.neg_lon.1);
                }
                if t.pos_lon.0 <= t.pos_lon.1 {
                    pos_min = pos_min.min(t.pos_lon.0);
                    pos_max = pos_max.max(t.pos_lon.1);
                }
            }
        }
        let straddles_antimeridian = any_straddle || (any_finite && (max_lon - min_lon) > 180.0);
        Self {
            bbox: BBox::new(min_lon, min_lat, max_lon, max_lat),
            all_finite,
            any_finite,
            straddles_antimeridian,
            neg_lon: (neg_min, neg_max),
            pos_lon: (pos_min, pos_max),
        }
    }

    #[inline]
    pub(crate) fn wrapped_lon_intervals(&self, wrap_lon: bool) -> ([(f64, f64); 2], usize) {
        if !self.any_finite {
            return ([(0.0, 0.0); 2], 0);
        }
        if !self.straddles_antimeridian || !wrap_lon {
            return ([(self.bbox.min_lon, self.bbox.max_lon), (0.0, 0.0)], 1);
        }
        let has_neg = self.neg_lon.0 <= self.neg_lon.1;
        let has_pos = self.pos_lon.0 <= self.pos_lon.1;
        match (has_neg, has_pos) {
            (false, false) => ([(0.0, 0.0); 2], 0),
            (true, false) => ([(self.neg_lon.0, self.neg_lon.1), (0.0, 0.0)], 1),
            (false, true) => ([(self.pos_lon.0, self.pos_lon.1), (0.0, 0.0)], 1),
            (true, true) => {
                if self.pos_lon.1 - self.neg_lon.0 <= 180.0 {
                    ([(self.neg_lon.0, self.pos_lon.1), (0.0, 0.0)], 1)
                } else if self.pos_lon.0 - self.neg_lon.1 > 180.0 {
                    ([(-180.0, self.neg_lon.1), (self.pos_lon.0, 180.0)], 2)
                } else {
                    ([(-180.0, 180.0), (0.0, 0.0)], 1)
                }
            }
        }
    }

    #[inline]
    pub(crate) fn query_candidates_into(
        &self,
        spatial: &RegionSpatialIndex,
        wrap_lon: bool,
        out: &mut Vec<u32>,
    ) {
        let (intervals, count) = self.wrapped_lon_intervals(wrap_lon);
        spatial.query_candidates_boxes_into(
            &intervals[..count],
            self.bbox.min_lat,
            self.bbox.max_lat,
            wrap_lon,
            out,
        );
    }

    #[inline]
    pub(crate) fn can_fast_fill(&self) -> bool {
        self.all_finite && !self.straddles_antimeridian
    }

    #[inline]
    pub(crate) fn intersects_part(&self, part: &PreparedPart, wrap_lon: bool) -> bool {
        if !self.any_finite
            || self.bbox.max_lat < part.bbox.min_lat
            || self.bbox.min_lat > part.bbox.max_lat
        {
            return false;
        }
        if part.pole_mode != PoleMode::None {
            return true;
        }
        let (intervals, count) = self.wrapped_lon_intervals(wrap_lon);
        for &(lo, hi) in &intervals[..count] {
            if !lon_wrap_shift_range(part.bbox.min_lon, part.bbox.max_lon, lo, hi, wrap_lon)
                .is_empty()
            {
                return true;
            }
        }
        false
    }
}

/// Evaluates `candidates` (part indices) sorted by `(region_rank, part_idx)` for `(px, py)`
/// and returns the winning `region_idx as i32` or `-1`.
#[inline]
fn eval_point_candidates(
    spatial: &RegionSpatialIndex,
    ranked_parts: &[(u32, u32)],
    px: f64,
    py: f64,
    opts: MaskOptions,
) -> i32 {
    if !px.is_finite() || !py.is_finite() {
        return -1;
    }
    let parts = spatial.parts();
    for &(_, p_idx) in ranked_parts {
        let part = &parts[p_idx as usize];
        if point_in_part(spatial, part, px, py, opts) {
            return part.region_idx as i32;
        }
    }
    -1
}

/// Builds `(rank, part_idx)` pairs from `scratch.candidates`, sorted by `(rank, part_idx)`.
#[inline]
fn sort_candidates_by_rank(
    spatial: &RegionSpatialIndex,
    ranks: &[u32],
    scratch: &mut PointScratch,
) {
    scratch.ranked.clear();
    let parts = spatial.parts();
    for &p_idx in &scratch.candidates {
        let reg_idx = parts[p_idx as usize].region_idx as usize;
        scratch.ranked.push((ranks[reg_idx], p_idx));
    }
    scratch.ranked.sort_unstable();
}

/// Classification of an `8x8` curvilinear tile bounding box against a single `PreparedPart`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum TileContainment {
    StrictlyInside,
    StrictlyOutside,
    Boundary,
}

/// Classifies whether a closed tile bbox lies strictly inside, strictly outside,
/// or on the boundary of `part`.
#[inline]
pub(crate) fn classify_tile_vs_part(
    spatial: &RegionSpatialIndex,
    part: &PreparedPart,
    tile_bbox: BBox,
    opts: MaskOptions,
) -> TileContainment {
    if tile_bbox.max_lat < part.bbox.min_lat || tile_bbox.min_lat > part.bbox.max_lat {
        return TileContainment::StrictlyOutside;
    }
    if part.pole_mode != PoleMode::None {
        if part.ring_len == 1 {
            if part.pole_mode == PoleMode::North && tile_bbox.min_lat > part.edge_max_lat {
                return TileContainment::StrictlyInside;
            }
            if part.pole_mode == PoleMode::South && tile_bbox.max_lat < part.edge_min_lat {
                return TileContainment::StrictlyInside;
            }
        }
        let shifts = lon_wrap_shift_range(
            part.bbox.min_lon,
            part.bbox.max_lon,
            tile_bbox.min_lon,
            tile_bbox.max_lon,
            true,
        );
        let ry0 = tile_bbox.min_lat;
        let ry1 = tile_bbox.max_lat;
        for k in shifts {
            let delta = (k as f64) * 360.0;
            let rx0 = tile_bbox.min_lon - delta;
            let rx1 = tile_bbox.max_lon - delta;
            if rx1 < part.bbox.min_lon || rx0 > part.bbox.max_lon {
                continue;
            }
            if spatial.part_any_edge_intersects_aabb(part, rx0, ry0, rx1, ry1) {
                return TileContainment::Boundary;
            }
        }
        let cx = 0.5 * (tile_bbox.min_lon + tile_bbox.max_lon);
        let cy = 0.5 * (ry0 + ry1);
        return if point_in_part(spatial, part, cx, cy, opts) {
            TileContainment::StrictlyInside
        } else {
            TileContainment::StrictlyOutside
        };
    }

    let shifts = lon_wrap_shift_range(
        part.bbox.min_lon,
        part.bbox.max_lon,
        tile_bbox.min_lon,
        tile_bbox.max_lon,
        opts.wrap_lon,
    );
    if shifts.is_empty() {
        return TileContainment::StrictlyOutside;
    }
    let ry0 = tile_bbox.min_lat;
    let ry1 = tile_bbox.max_lat;

    if part.is_simple_rect {
        let mut any_overlap = false;
        for k in shifts {
            let delta = (k as f64) * 360.0;
            let rx0 = tile_bbox.min_lon - delta;
            let rx1 = tile_bbox.max_lon - delta;
            if rx1 < part.bbox.min_lon || rx0 > part.bbox.max_lon {
                continue;
            }
            if rx0 > part.bbox.min_lon
                && rx1 < part.bbox.max_lon
                && ry0 > part.bbox.min_lat
                && ry1 < part.bbox.max_lat
            {
                return TileContainment::StrictlyInside;
            }
            any_overlap = true;
        }
        return if any_overlap {
            TileContainment::Boundary
        } else {
            TileContainment::StrictlyOutside
        };
    }

    let mut any_edge_hit = false;
    let mut interior_candidate: Option<(f64, f64)> = None;
    let lat_strictly_inside = ry0 > part.bbox.min_lat && ry1 < part.bbox.max_lat;
    for k in shifts {
        let delta = (k as f64) * 360.0;
        let rx0 = tile_bbox.min_lon - delta;
        let rx1 = tile_bbox.max_lon - delta;
        if rx1 < part.bbox.min_lon || rx0 > part.bbox.max_lon {
            continue;
        }
        if spatial.part_any_edge_intersects_aabb(part, rx0, ry0, rx1, ry1) {
            any_edge_hit = true;
            break;
        }
        if lat_strictly_inside
            && rx0 > part.bbox.min_lon
            && rx1 < part.bbox.max_lon
            && interior_candidate.is_none()
        {
            interior_candidate = Some((0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)));
        }
    }
    if any_edge_hit {
        return TileContainment::Boundary;
    }
    if let Some((cx, cy)) = interior_candidate {
        if point_in_nonpolar_part_unwrapped(spatial, part, cx, cy, EdgeRule::Regionmask) {
            return TileContainment::StrictlyInside;
        }
    }
    TileContainment::StrictlyOutside
}

/// Checks if a closed tile bbox lies strictly inside a polygon `part`
/// (zero exterior/hole edges intersecting the closed tile bbox across shifts, and interior test passes).
#[inline]
pub(crate) fn tile_strictly_inside_part(
    spatial: &RegionSpatialIndex,
    part: &PreparedPart,
    tile_bbox: BBox,
    opts: MaskOptions,
) -> bool {
    classify_tile_vs_part(spatial, part, tile_bbox, opts) == TileContainment::StrictlyInside
}

/// Rasterizes a 2D `i32` region-index mask over 2D curvilinear `(nlat, nlon)` coordinates
/// using `8x8` tile bounding-box fast-skip and arbitrary-polygon interior fast-fill.
pub fn mask_curvilinear_i32(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    shape: (usize, usize),
    opts: MaskOptions,
) -> Result<Vec<i32>, CoreError> {
    let (n_lat, n_lon) = shape;
    let total = n_lat
        .checked_mul(n_lon)
        .ok_or_else(|| CoreError::InvalidGrid("curvilinear grid size overflow".to_string()))?;
    if lon.len() != total || lat.len() != total {
        return Err(CoreError::InvalidGrid(format!(
            "curvilinear coordinate lengths ({}, {}) do not match shape ({}, {})",
            lon.len(),
            lat.len(),
            n_lat,
            n_lon
        )));
    }
    if total == 0 {
        return Ok(Vec::new());
    }
    let mut out = vec![-1i32; total];
    if regions.is_empty() {
        return Ok(out);
    }

    let spatial = regions.spatial_index();
    let ranks = compute_region_ranks(regions, opts);
    let strip_elems = TILE_DIM * n_lon;

    let process_strip = |strip_idx: usize, strip_out: &mut [i32], scratch: &mut PointScratch| {
        let r0 = strip_idx * TILE_DIM;
        let r1 = (r0 + TILE_DIM).min(n_lat);
        let rows_in_strip = r1 - r0;

        let mut c0 = 0usize;
        while c0 < n_lon {
            let c1 = (c0 + TILE_DIM).min(n_lon);
            let tile = CurvilinearTileBox::compute(lon, lat, n_lon, r0, r1, c0, c1);
            if !tile.any_finite {
                c0 = c1;
                continue;
            }

            tile.query_candidates_into(spatial, opts.wrap_lon, &mut scratch.candidates);

            if scratch.candidates.is_empty() {
                c0 = c1;
                continue;
            }

            let winning_part_idx = if scratch.candidates.len() == 1 {
                scratch.candidates[0]
            } else {
                sort_candidates_by_rank(spatial, &ranks, scratch);
                scratch.ranked[0].1
            };

            // Fast-fill if the winning lowest-rank polygon encloses the entire 8x8 tile.
            if tile.can_fast_fill() {
                let p = &spatial.parts()[winning_part_idx as usize];
                if tile_strictly_inside_part(spatial, p, tile.bbox, opts) {
                    let reg_i32 = p.region_idx as i32;
                    for lr in 0..rows_in_strip {
                        let out_base = lr * n_lon;
                        strip_out[out_base + c0..out_base + c1].fill(reg_i32);
                    }
                    c0 = c1;
                    continue;
                }
            }

            if scratch.candidates.len() == 1 {
                let p = &spatial.parts()[winning_part_idx as usize];
                let reg_i32 = p.region_idx as i32;
                for lr in 0..rows_in_strip {
                    let g_row_base = (r0 + lr) * n_lon;
                    let out_base = lr * n_lon;
                    for c in c0..c1 {
                        let px = lon[g_row_base + c];
                        let py = lat[g_row_base + c];
                        if point_in_part(spatial, p, px, py, opts) {
                            strip_out[out_base + c] = reg_i32;
                        }
                    }
                }
            } else {
                for lr in 0..rows_in_strip {
                    let g_row_base = (r0 + lr) * n_lon;
                    let out_base = lr * n_lon;
                    for c in c0..c1 {
                        let px = lon[g_row_base + c];
                        let py = lat[g_row_base + c];
                        strip_out[out_base + c] =
                            eval_point_candidates(spatial, &scratch.ranked, px, py, opts);
                    }
                }
            }

            c0 = c1;
        }
    };

    if opts.parallel && total >= PAR_CELL_THRESHOLD {
        out.par_chunks_mut(strip_elems).enumerate().for_each_init(
            PointScratch::default,
            |scratch, (strip_idx, strip_out)| {
                process_strip(strip_idx, strip_out, scratch);
            },
        );
    } else {
        let mut scratch = PointScratch::default();
        for (strip_idx, strip_out) in out.chunks_mut(strip_elems).enumerate() {
            process_strip(strip_idx, strip_out, &mut scratch);
        }
    }

    Ok(out)
}

/// Evaluates a single `8x8` tile into `strip_out` (relative row base `0..rows_in_strip`)
/// for pre-filtered `tile_parts`.
#[allow(clippy::too_many_arguments)]
fn eval_curvilinear_3d_tile_for_parts(
    spatial: &RegionSpatialIndex,
    tile_parts: &[u32],
    lon: &[f64],
    lat: &[f64],
    n_lon: usize,
    r0: usize,
    r1: usize,
    c0: usize,
    c1: usize,
    tile: &CurvilinearTileBox,
    opts: MaskOptions,
    boundary_parts: &mut Vec<u32>,
    strip_out: &mut [u8],
) {
    if !tile.any_finite || tile_parts.is_empty() {
        return;
    }
    let rows_in_strip = r1 - r0;
    let parts = spatial.parts();

    let fill_finite_tile = |strip_out: &mut [u8]| {
        if tile.all_finite {
            for lr in 0..rows_in_strip {
                let out_base = lr * n_lon;
                strip_out[out_base + c0..out_base + c1].fill(1);
            }
        } else {
            for lr in 0..rows_in_strip {
                let g_row_base = (r0 + lr) * n_lon;
                let out_base = lr * n_lon;
                for c in c0..c1 {
                    if lon[g_row_base + c].is_finite() && lat[g_row_base + c].is_finite() {
                        strip_out[out_base + c] = 1;
                    }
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
            fill_finite_tile(strip_out);
            return;
        }
    }

    let eval_slice: &[u32] = if !tile.straddles_antimeridian {
        boundary_parts.clear();
        for &p_idx in tile_parts {
            let part = &parts[p_idx as usize];
            match classify_tile_vs_part(spatial, part, tile.bbox, opts) {
                TileContainment::StrictlyInside => {
                    fill_finite_tile(strip_out);
                    return;
                }
                TileContainment::StrictlyOutside => {}
                TileContainment::Boundary => boundary_parts.push(p_idx),
            }
        }
        if boundary_parts.is_empty() {
            return;
        }
        boundary_parts.as_slice()
    } else {
        tile_parts
    };

    for &p_idx in eval_slice {
        let part = &parts[p_idx as usize];
        for lr in 0..rows_in_strip {
            let g_row_base = (r0 + lr) * n_lon;
            let out_base = lr * n_lon;
            for c in c0..c1 {
                if strip_out[out_base + c] != 0 {
                    continue;
                }
                let px = lon[g_row_base + c];
                let py = lat[g_row_base + c];
                if point_in_part(spatial, part, px, py, opts) {
                    strip_out[out_base + c] = 1;
                }
            }
        }
    }
}

/// Rasterizes a dense 3D `(region, lat, lon)` boolean (`0`/`1` `u8`) mask over 2D curvilinear
/// coordinates, preserving all overlapping regions.
pub fn mask_curvilinear_3d_bool(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    shape: (usize, usize),
    opts: MaskOptions,
) -> Result<Vec<u8>, CoreError> {
    let plane = shape
        .0
        .checked_mul(shape.1)
        .ok_or_else(|| CoreError::InvalidGrid("curvilinear grid size overflow".to_string()))?;
    let total = regions
        .len()
        .checked_mul(plane)
        .ok_or_else(|| CoreError::InvalidGrid("3D curvilinear mask size overflow".to_string()))?;
    let mut out = vec![0u8; total];
    mask_curvilinear_3d_bool_into(regions, lon, lat, shape, opts, &mut out)?;
    Ok(out)
}

/// Rasterizes a dense 3D `(region, lat, lon)` boolean (`0`/`1` `u8`) mask over 2D curvilinear
/// coordinates directly into caller-allocated `out`, preserving all overlapping regions.
pub fn mask_curvilinear_3d_bool_into(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    shape: (usize, usize),
    opts: MaskOptions,
    out: &mut [u8],
) -> Result<(), CoreError> {
    mask_curvilinear_3d_bool_planes_into(regions, lon, lat, shape, opts, None, out)
}

/// Rasterizes 3D boolean (`0`/`1` `u8`) masks ONLY for `active_indices` directly into
/// caller-allocated `out` of shape `(active_indices.len(), n_lat, n_lon)`.
pub fn mask_curvilinear_3d_bool_subset_into(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    shape: (usize, usize),
    opts: MaskOptions,
    active_indices: &[usize],
    out: &mut [u8],
) -> Result<(), CoreError> {
    mask_curvilinear_3d_bool_planes_into(regions, lon, lat, shape, opts, Some(active_indices), out)
}

fn mask_curvilinear_3d_bool_planes_into(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    shape: (usize, usize),
    opts: MaskOptions,
    subset: Option<&[usize]>,
    out: &mut [u8],
) -> Result<(), CoreError> {
    let (n_lat, n_lon) = shape;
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
    let plane = n_lat
        .checked_mul(n_lon)
        .ok_or_else(|| CoreError::InvalidGrid("curvilinear grid size overflow".to_string()))?;
    if lon.len() != plane || lat.len() != plane {
        return Err(CoreError::InvalidGrid(format!(
            "curvilinear coordinate lengths ({}, {}) do not match shape ({}, {})",
            lon.len(),
            lat.len(),
            n_lat,
            n_lon
        )));
    }
    let total = out_regions
        .checked_mul(plane)
        .ok_or_else(|| CoreError::InvalidGrid("3D curvilinear mask size overflow".to_string()))?;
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

    let (tile_boxes, strip_boxes, global_box, n_tile_rows, n_tile_cols) =
        precompute_curvilinear_center_tiles(lon, lat, n_lat, n_lon);
    if !global_box.any_finite {
        out.fill(0);
        return Ok(());
    }

    let spatial = regions.spatial_index();
    let arena = regions.arena();
    let parts = spatial.parts();
    let strip_elems = TILE_DIM * n_lon;
    let region_at = |plane_idx: usize| -> usize { subset.map_or(plane_idx, |s| s[plane_idx]) };

    let strip_range: Vec<Option<(usize, usize)>> = (0..out_regions)
        .map(|plane_idx| {
            let rec = &arena.regions[region_at(plane_idx)];
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            if !(p_start..p_end)
                .any(|p_idx| global_box.intersects_part(&parts[p_idx], opts.wrap_lon))
            {
                return None;
            }
            let mut first: Option<usize> = None;
            let mut last: usize = 0;
            for (tr, strip_box) in strip_boxes.iter().enumerate() {
                if strip_box.any_finite
                    && (p_start..p_end)
                        .any(|p_idx| strip_box.intersects_part(&parts[p_idx], opts.wrap_lon))
                {
                    if first.is_none() {
                        first = Some(tr);
                    }
                    last = tr;
                }
            }
            first.map(|f| (f, last))
        })
        .collect();

    let eval_strip = |plane_idx: usize,
                      tr: usize,
                      strip_out: &mut [u8],
                      strip_parts: &mut Vec<u32>,
                      tile_parts: &mut Vec<u32>,
                      boundary_parts: &mut Vec<u32>| {
        strip_out.fill(0);
        if strip_range[plane_idx].is_none() {
            return;
        }
        let strip_box = &strip_boxes[tr];
        if !strip_box.any_finite {
            return;
        }
        let rec = &arena.regions[region_at(plane_idx)];
        let p_start = rec.part_start as usize;
        let p_end = p_start + rec.part_count as usize;
        strip_parts.clear();
        for (off, part) in parts[p_start..p_end].iter().enumerate() {
            if strip_box.intersects_part(part, opts.wrap_lon) {
                strip_parts.push((p_start + off) as u32);
            }
        }
        if strip_parts.is_empty() {
            return;
        }
        let r0 = tr * TILE_DIM;
        let r1 = (r0 + TILE_DIM).min(n_lat);
        let tile_row_base = tr * n_tile_cols;
        for tc in 0..n_tile_cols {
            let tile = &tile_boxes[tile_row_base + tc];
            if !tile.any_finite {
                continue;
            }
            tile_parts.clear();
            for &p_idx in strip_parts.iter() {
                if tile.intersects_part(&parts[p_idx as usize], opts.wrap_lon) {
                    tile_parts.push(p_idx);
                }
            }
            if tile_parts.is_empty() {
                continue;
            }
            let c0 = tc * TILE_DIM;
            let c1 = (c0 + TILE_DIM).min(n_lon);
            eval_curvilinear_3d_tile_for_parts(
                spatial,
                tile_parts,
                lon,
                lat,
                n_lon,
                r0,
                r1,
                c0,
                c1,
                tile,
                opts,
                boundary_parts,
                strip_out,
            );
        }
    };

    let n_threads = rayon::current_num_threads();
    let use_par = opts.parallel
        && n_threads > 1
        && (out_regions >= 8 || (plane >= PAR_CELL_THRESHOLD && out_regions * n_tile_rows >= 2));

    if use_par {
        let total_hitting_strips: usize =
            strip_range.iter().flatten().map(|&(a, b)| b - a + 1).sum();
        if total_hitting_strips == 0 {
            out.fill(0);
            return Ok(());
        }
        let batch_rows = (total_hitting_strips / (8 * n_threads).max(1))
            .clamp(4, 16)
            .min(n_tile_rows);
        let batch_elems = batch_rows * strip_elems;

        enum BoolWorkItem<'a> {
            Zero(&'a mut [u8]),
            Eval {
                plane_idx: usize,
                start_tr: usize,
                slice: &'a mut [u8],
            },
        }

        let mut work_items: Vec<BoolWorkItem<'_>> = Vec::new();
        for (plane_idx, plane_out) in out.chunks_exact_mut(plane).enumerate() {
            let Some((first_tr, last_tr)) = strip_range[plane_idx] else {
                work_items.push(BoolWorkItem::Zero(plane_out));
                continue;
            };
            let first_off = first_tr * strip_elems;
            let active_end_off = ((last_tr + 1) * strip_elems).min(plane);
            let rest = if first_off > 0 {
                let (prefix, rest) = plane_out.split_at_mut(first_off);
                work_items.push(BoolWorkItem::Zero(prefix));
                rest
            } else {
                plane_out
            };
            let active_len = active_end_off - first_off;
            let (active_slice, suffix) = rest.split_at_mut(active_len);
            if !suffix.is_empty() {
                work_items.push(BoolWorkItem::Zero(suffix));
            }
            for (b_idx, batch_out) in active_slice.chunks_mut(batch_elems).enumerate() {
                work_items.push(BoolWorkItem::Eval {
                    plane_idx,
                    start_tr: first_tr + b_idx * batch_rows,
                    slice: batch_out,
                });
            }
        }
        work_items.into_par_iter().for_each_init(
            || (Vec::<u32>::new(), Vec::<u32>::new(), Vec::<u32>::new()),
            |(strip_parts, tile_parts, boundary_parts), item| match item {
                BoolWorkItem::Zero(s) => s.fill(0),
                BoolWorkItem::Eval {
                    plane_idx,
                    start_tr,
                    slice,
                } => {
                    for (off, strip_out) in slice.chunks_mut(strip_elems).enumerate() {
                        eval_strip(
                            plane_idx,
                            start_tr + off,
                            strip_out,
                            strip_parts,
                            tile_parts,
                            boundary_parts,
                        );
                    }
                }
            },
        );
    } else {
        let mut strip_parts = Vec::new();
        let mut tile_parts = Vec::new();
        let mut boundary_parts = Vec::new();
        for (plane_idx, plane_out) in out.chunks_exact_mut(plane).enumerate() {
            let Some((first_tr, last_tr)) = strip_range[plane_idx] else {
                plane_out.fill(0);
                continue;
            };
            for (tr, strip_out) in plane_out.chunks_mut(strip_elems).enumerate() {
                if tr < first_tr || tr > last_tr {
                    strip_out.fill(0);
                } else {
                    eval_strip(
                        plane_idx,
                        tr,
                        strip_out,
                        &mut strip_parts,
                        &mut tile_parts,
                        &mut boundary_parts,
                    );
                }
            }
        }
    }

    Ok(())
}

pub(crate) fn precompute_curvilinear_center_tiles(
    lon: &[f64],
    lat: &[f64],
    n_lat: usize,
    n_lon: usize,
) -> (
    Vec<CurvilinearTileBox>,
    Vec<CurvilinearTileBox>,
    CurvilinearTileBox,
    usize,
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
            tile_boxes.push(CurvilinearTileBox::compute(lon, lat, n_lon, r0, r1, c0, c1));
        }
        strip_boxes.push(CurvilinearTileBox::merge_slice(&tile_boxes[row_start..]));
    }

    let global_box = CurvilinearTileBox::merge_slice(&strip_boxes);
    (
        tile_boxes,
        strip_boxes,
        global_box,
        n_tile_rows,
        n_tile_cols,
    )
}

#[allow(clippy::too_many_arguments)]
fn curvilinear_tile_any_hit(
    spatial: &RegionSpatialIndex,
    tile_parts: &[u32],
    lon: &[f64],
    lat: &[f64],
    n_lon: usize,
    r0: usize,
    r1: usize,
    c0: usize,
    c1: usize,
    tile: &CurvilinearTileBox,
    opts: MaskOptions,
    boundary_parts: &mut Vec<u32>,
) -> bool {
    if !tile.any_finite || tile_parts.is_empty() {
        return false;
    }
    let parts = spatial.parts();
    for &p_idx in tile_parts {
        let part = &parts[p_idx as usize];
        if part.ring_len == 1
            && ((part.pole_mode == PoleMode::North && tile.bbox.min_lat > part.edge_max_lat)
                || (part.pole_mode == PoleMode::South && tile.bbox.max_lat < part.edge_min_lat))
        {
            return true;
        }
    }
    let eval_slice: &[u32] = if !tile.straddles_antimeridian {
        boundary_parts.clear();
        for &p_idx in tile_parts {
            match classify_tile_vs_part(spatial, &parts[p_idx as usize], tile.bbox, opts) {
                TileContainment::StrictlyInside => return true,
                TileContainment::StrictlyOutside => {}
                TileContainment::Boundary => boundary_parts.push(p_idx),
            }
        }
        if boundary_parts.is_empty() {
            return false;
        }
        boundary_parts.as_slice()
    } else {
        tile_parts
    };
    for &p_idx in eval_slice {
        let part = &parts[p_idx as usize];
        for r in r0..r1 {
            let g_row_base = r * n_lon;
            for c in c0..c1 {
                if point_in_part(
                    spatial,
                    part,
                    lon[g_row_base + c],
                    lat[g_row_base + c],
                    opts,
                ) {
                    return true;
                }
            }
        }
    }
    false
}

/// Fast early-exit detection of active region indices over 2D curvilinear coordinates,
/// with zero full-plane allocations.
pub fn active_curvilinear_bool_regions(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    shape: (usize, usize),
    opts: MaskOptions,
) -> Result<Vec<usize>, CoreError> {
    let (n_lat, n_lon) = shape;
    let plane = n_lat
        .checked_mul(n_lon)
        .ok_or_else(|| CoreError::InvalidGrid("curvilinear grid size overflow".to_string()))?;
    if lon.len() != plane || lat.len() != plane {
        return Err(CoreError::InvalidGrid(format!(
            "curvilinear coordinate lengths ({}, {}) do not match shape ({}, {})",
            lon.len(),
            lat.len(),
            n_lat,
            n_lon
        )));
    }
    let n_regions = regions.len();
    if n_regions == 0 || plane == 0 {
        return Ok(Vec::new());
    }

    let (tile_boxes, strip_boxes, global_box, n_tile_rows, n_tile_cols) =
        precompute_curvilinear_center_tiles(lon, lat, n_lat, n_lon);
    if !global_box.any_finite {
        return Ok(Vec::new());
    }

    let spatial = regions.spatial_index();
    let arena = regions.arena();
    let parts = spatial.parts();

    let candidate_regions: Vec<usize> = (0..n_regions)
        .filter(|&r| {
            let rec = &arena.regions[r];
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            (p_start..p_end).any(|p_idx| global_box.intersects_part(&parts[p_idx], opts.wrap_lon))
        })
        .collect();
    if candidate_regions.is_empty() {
        return Ok(Vec::new());
    }

    let mut boundary_parts = Vec::new();
    let strip_any_hit = |p_start: usize,
                         p_end: usize,
                         tr: usize,
                         strip_parts: &mut Vec<u32>,
                         tile_parts: &mut Vec<u32>,
                         bp: &mut Vec<u32>|
     -> bool {
        let strip_box = &strip_boxes[tr];
        if !strip_box.any_finite {
            return false;
        }
        strip_parts.clear();
        for (off, part) in parts[p_start..p_end].iter().enumerate() {
            if strip_box.intersects_part(part, opts.wrap_lon) {
                strip_parts.push((p_start + off) as u32);
            }
        }
        if strip_parts.is_empty() {
            return false;
        }
        let r0 = tr * TILE_DIM;
        let r1 = (r0 + TILE_DIM).min(n_lat);
        let tile_row_base = tr * n_tile_cols;
        for tc in 0..n_tile_cols {
            let tile = &tile_boxes[tile_row_base + tc];
            if !tile.any_finite {
                continue;
            }
            tile_parts.clear();
            for &p_idx in strip_parts.iter() {
                if tile.intersects_part(&parts[p_idx as usize], opts.wrap_lon) {
                    tile_parts.push(p_idx);
                }
            }
            if tile_parts.is_empty() {
                continue;
            }
            let c0 = tc * TILE_DIM;
            let c1 = (c0 + TILE_DIM).min(n_lon);
            if curvilinear_tile_any_hit(
                spatial, tile_parts, lon, lat, n_lon, r0, r1, c0, c1, tile, opts, bp,
            ) {
                return true;
            }
        }
        false
    };

    let is_region_active = |reg_idx: usize,
                            strip_parts: &mut Vec<u32>,
                            tile_parts: &mut Vec<u32>,
                            bp: &mut Vec<u32>|
     -> bool {
        let rec = &arena.regions[reg_idx];
        let p_start = rec.part_start as usize;
        let p_end = p_start + rec.part_count as usize;
        // Probe middle intersecting strip first for O(1) early exit on large regions.
        let mid = n_tile_rows / 2;
        if strip_any_hit(p_start, p_end, mid, strip_parts, tile_parts, bp) {
            return true;
        }
        for tr in 0..n_tile_rows {
            if tr != mid && strip_any_hit(p_start, p_end, tr, strip_parts, tile_parts, bp) {
                return true;
            }
        }
        false
    };

    if opts.parallel && candidate_regions.len() >= 8 {
        Ok(candidate_regions
            .par_iter()
            .map_init(
                || (Vec::<u32>::new(), Vec::<u32>::new(), Vec::<u32>::new()),
                |(strip_parts, tile_parts, bp), &reg_idx| {
                    if is_region_active(reg_idx, strip_parts, tile_parts, bp) {
                        Some(reg_idx)
                    } else {
                        None
                    }
                },
            )
            .flatten()
            .collect())
    } else if opts.parallel && plane >= PAR_CELL_THRESHOLD && rayon::current_num_threads() > 1 {
        let mut active = Vec::new();
        for reg_idx in candidate_regions {
            let rec = &arena.regions[reg_idx];
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            let hit = (0..n_tile_rows).into_par_iter().any(|tr| {
                let mut sp = Vec::new();
                let mut tp = Vec::new();
                let mut bp = Vec::new();
                strip_any_hit(p_start, p_end, tr, &mut sp, &mut tp, &mut bp)
            });
            if hit {
                active.push(reg_idx);
            }
        }
        Ok(active)
    } else {
        let mut strip_parts = Vec::new();
        let mut tile_parts = Vec::new();
        Ok(candidate_regions
            .into_iter()
            .filter(|&reg_idx| {
                is_region_active(
                    reg_idx,
                    &mut strip_parts,
                    &mut tile_parts,
                    &mut boundary_parts,
                )
            })
            .collect())
    }
}

/// Computes packed 3D `(active_region, nlat, nlon)` boolean (`0`/`1` `u8`) mask over 2D curvilinear
/// coordinates (`drop=True` native fast-path), using 2-phase zero-copy scanning.
pub fn mask_curvilinear_3d_bool_active(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    shape: (usize, usize),
    opts: MaskOptions,
) -> Result<(Vec<usize>, Vec<u8>), CoreError> {
    let active = active_curvilinear_bool_regions(regions, lon, lat, shape, opts)?;
    if active.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let plane = shape
        .0
        .checked_mul(shape.1)
        .ok_or_else(|| CoreError::InvalidGrid("curvilinear grid size overflow".to_string()))?;
    let total = active
        .len()
        .checked_mul(plane)
        .ok_or_else(|| CoreError::InvalidGrid("3D active bool mask size overflow".to_string()))?;
    let mut out = vec![0u8; total];
    mask_curvilinear_3d_bool_subset_into(regions, lon, lat, shape, opts, &active, &mut out)?;
    Ok((active, out))
}

fn pack_active_planes(
    mut active_planes: Vec<(usize, Vec<u8>)>,
    plane: usize,
    parallel: bool,
) -> Result<(Vec<usize>, Vec<u8>), CoreError> {
    if active_planes.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    if let [single] = active_planes.as_mut_slice() {
        let buf = std::mem::take(&mut single.1);
        return Ok((vec![single.0], buf));
    }
    let active_indices: Vec<usize> = active_planes.iter().map(|(i, _)| *i).collect();
    let total = active_planes
        .len()
        .checked_mul(plane)
        .ok_or_else(|| CoreError::InvalidGrid("3D active bool mask size overflow".to_string()))?;
    let mut packed = vec![0u8; total];
    if parallel && total >= PAR_CELL_THRESHOLD && rayon::current_num_threads() > 1 {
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

/// Rasterizes a 1D `i32` region-index mask over unstructured `(ncells,)` coordinates
/// (supporting HEALPix, reduced-Gaussian, MPAS, ICON, and scattered points).
pub fn mask_unstructured_i32(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
) -> Result<Vec<i32>, CoreError> {
    if lon.len() != lat.len() {
        return Err(CoreError::InvalidGrid(format!(
            "unstructured lon ({}) and lat ({}) lengths differ",
            lon.len(),
            lat.len()
        )));
    }
    let n = lon.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut out = vec![-1i32; n];
    if regions.is_empty() {
        return Ok(out);
    }

    let spatial = regions.spatial_index();
    let ranks = compute_region_ranks(regions, opts);

    let process_chunk = |chunk_idx: usize, chunk_out: &mut [i32], scratch: &mut PointScratch| {
        let base = chunk_idx * UNSTRUCTURED_CHUNK;
        let len = chunk_out.len();

        let mut min_lon = f64::INFINITY;
        let mut max_lon = f64::NEG_INFINITY;
        let mut min_lat = f64::INFINITY;
        let mut max_lat = f64::NEG_INFINITY;
        let mut any_finite = false;

        for k in 0..len {
            let px = lon[base + k];
            let py = lat[base + k];
            if px.is_finite() && py.is_finite() {
                any_finite = true;
                if px < min_lon {
                    min_lon = px;
                }
                if px > max_lon {
                    max_lon = px;
                }
                if py < min_lat {
                    min_lat = py;
                }
                if py > max_lat {
                    max_lat = py;
                }
            }
        }
        if !any_finite {
            return;
        }

        // Coherent chunk optimization (HEALPix / reduced-Gaussian / sorted unstructured).
        if (max_lon - min_lon) <= 45.0 && (max_lat - min_lat) <= 45.0 {
            spatial.query_candidates_into(
                min_lon,
                min_lat,
                max_lon,
                max_lat,
                opts.wrap_lon,
                &mut scratch.candidates,
            );
            if scratch.candidates.is_empty() {
                return;
            }
            sort_candidates_by_rank(spatial, &ranks, scratch);
            for (k, dst) in chunk_out.iter_mut().enumerate() {
                *dst = eval_point_candidates(
                    spatial,
                    &scratch.ranked,
                    lon[base + k],
                    lat[base + k],
                    opts,
                );
            }
        } else {
            for (k, dst) in chunk_out.iter_mut().enumerate() {
                let px = lon[base + k];
                let py = lat[base + k];
                if !px.is_finite() || !py.is_finite() {
                    continue;
                }
                spatial.query_candidates_into(
                    px,
                    py,
                    px,
                    py,
                    opts.wrap_lon,
                    &mut scratch.candidates,
                );
                if scratch.candidates.is_empty() {
                    continue;
                }
                sort_candidates_by_rank(spatial, &ranks, scratch);
                *dst = eval_point_candidates(spatial, &scratch.ranked, px, py, opts);
            }
        }
    };

    if opts.parallel && n >= PAR_CELL_THRESHOLD {
        out.par_chunks_mut(UNSTRUCTURED_CHUNK)
            .enumerate()
            .for_each_init(PointScratch::default, |scratch, (chunk_idx, chunk_out)| {
                process_chunk(chunk_idx, chunk_out, scratch);
            });
    } else {
        let mut scratch = PointScratch::default();
        for (chunk_idx, chunk_out) in out.chunks_mut(UNSTRUCTURED_CHUNK).enumerate() {
            process_chunk(chunk_idx, chunk_out, &mut scratch);
        }
    }

    Ok(out)
}

#[derive(Clone, Copy)]
struct UnstructuredChunkBox {
    bbox: BBox,
    any_finite: bool,
    coherent: bool,
}

impl UnstructuredChunkBox {
    #[inline]
    fn intersects_part(&self, part: &PreparedPart, wrap_lon: bool) -> bool {
        if !self.any_finite
            || self.bbox.max_lat < part.bbox.min_lat
            || self.bbox.min_lat > part.bbox.max_lat
        {
            return false;
        }
        if !self.coherent || part.pole_mode != PoleMode::None {
            return true;
        }
        !lon_wrap_shift_range(
            part.bbox.min_lon,
            part.bbox.max_lon,
            self.bbox.min_lon,
            self.bbox.max_lon,
            wrap_lon,
        )
        .is_empty()
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_unstructured_3d_chunk_for_region(
    spatial: &RegionSpatialIndex,
    p_start: usize,
    p_end: usize,
    lon: &[f64],
    lat: &[f64],
    base: usize,
    chunk_box: &UnstructuredChunkBox,
    opts: MaskOptions,
    chunk_out: &mut [u8],
) {
    if !chunk_box.any_finite {
        return;
    }
    let parts = spatial.parts();
    for part in &parts[p_start..p_end] {
        if chunk_box.coherent && !chunk_box.intersects_part(part, opts.wrap_lon) {
            continue;
        }
        for (k, dst) in chunk_out.iter_mut().enumerate() {
            if *dst != 0 {
                continue;
            }
            if point_in_part(spatial, part, lon[base + k], lat[base + k], opts) {
                *dst = 1;
            }
        }
    }
}

/// Rasterizes a dense 2D `(region, ncells)` boolean (`0`/`1` `u8`) mask over 1D unstructured
/// coordinates, preserving all overlapping regions.
pub fn mask_unstructured_3d_bool(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
) -> Result<Vec<u8>, CoreError> {
    if lon.len() != lat.len() {
        return Err(CoreError::InvalidGrid(format!(
            "unstructured lon ({}) and lat ({}) lengths differ",
            lon.len(),
            lat.len()
        )));
    }
    let total = regions
        .len()
        .checked_mul(lon.len())
        .ok_or_else(|| CoreError::InvalidGrid("3D unstructured mask size overflow".to_string()))?;
    let mut out = vec![0u8; total];
    mask_unstructured_3d_bool_into(regions, lon, lat, opts, &mut out)?;
    Ok(out)
}

/// Rasterizes a dense 2D `(region, ncells)` boolean (`0`/`1` `u8`) mask over 1D unstructured
/// coordinates directly into caller-allocated `out`, preserving all overlapping regions.
pub fn mask_unstructured_3d_bool_into(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
    out: &mut [u8],
) -> Result<(), CoreError> {
    mask_unstructured_3d_bool_planes_into(regions, lon, lat, opts, None, out)
}

/// Rasterizes 2D boolean (`0`/`1` `u8`) masks ONLY for `active_indices` over 1D unstructured
/// coordinates directly into caller-allocated `out`.
pub fn mask_unstructured_3d_bool_subset_into(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
    active_indices: &[usize],
    out: &mut [u8],
) -> Result<(), CoreError> {
    mask_unstructured_3d_bool_planes_into(regions, lon, lat, opts, Some(active_indices), out)
}

fn mask_unstructured_3d_bool_planes_into(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
    subset: Option<&[usize]>,
    out: &mut [u8],
) -> Result<(), CoreError> {
    if lon.len() != lat.len() {
        return Err(CoreError::InvalidGrid(format!(
            "unstructured lon ({}) and lat ({}) lengths differ",
            lon.len(),
            lat.len()
        )));
    }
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
    let n = lon.len();
    let out_regions = subset.map_or(n_total_regions, |s| s.len());
    let total = out_regions
        .checked_mul(n)
        .ok_or_else(|| CoreError::InvalidGrid("3D unstructured mask size overflow".to_string()))?;
    if out.len() != total {
        return Err(CoreError::InvalidGrid(format!(
            "output slice length ({}) does not match out_regions * n_cells ({})",
            out.len(),
            total
        )));
    }
    if total == 0 {
        return Ok(());
    }

    let n_chunks = n.div_ceil(UNSTRUCTURED_CHUNK);
    let mut chunk_boxes = Vec::with_capacity(n_chunks);
    let mut global_min_lon = f64::INFINITY;
    let mut global_max_lon = f64::NEG_INFINITY;
    let mut global_min_lat = f64::INFINITY;
    let mut global_max_lat = f64::NEG_INFINITY;
    let mut any_finite_grid = false;

    for chunk_idx in 0..n_chunks {
        let base = chunk_idx * UNSTRUCTURED_CHUNK;
        let end = (base + UNSTRUCTURED_CHUNK).min(n);
        let mut min_lon = f64::INFINITY;
        let mut max_lon = f64::NEG_INFINITY;
        let mut min_lat = f64::INFINITY;
        let mut max_lat = f64::NEG_INFINITY;
        let mut any_finite = false;

        for k in base..end {
            let px = lon[k];
            let py = lat[k];
            if px.is_finite() && py.is_finite() {
                any_finite = true;
                min_lon = min_lon.min(px);
                max_lon = max_lon.max(px);
                min_lat = min_lat.min(py);
                max_lat = max_lat.max(py);
            }
        }
        if any_finite {
            any_finite_grid = true;
            global_min_lon = global_min_lon.min(min_lon);
            global_max_lon = global_max_lon.max(max_lon);
            global_min_lat = global_min_lat.min(min_lat);
            global_max_lat = global_max_lat.max(max_lat);
        }
        let coherent = any_finite && (max_lon - min_lon) <= 45.0 && (max_lat - min_lat) <= 45.0;
        chunk_boxes.push(UnstructuredChunkBox {
            bbox: BBox::new(min_lon, min_lat, max_lon, max_lat),
            any_finite,
            coherent,
        });
    }

    let global_coherent = any_finite_grid && (global_max_lon - global_min_lon) <= 180.0;
    let global_box = UnstructuredChunkBox {
        bbox: BBox::new(
            global_min_lon,
            global_min_lat,
            global_max_lon,
            global_max_lat,
        ),
        any_finite: any_finite_grid,
        coherent: global_coherent,
    };

    let spatial = regions.spatial_index();
    let arena = regions.arena();
    let region_hits_grid = |p_start: usize, p_end: usize| -> bool {
        if !any_finite_grid {
            return false;
        }
        let parts = spatial.parts();
        (p_start..p_end).any(|p_idx| {
            let part = &parts[p_idx];
            if global_max_lat < part.bbox.min_lat || global_min_lat > part.bbox.max_lat {
                return false;
            }
            if !global_box.coherent || part.pole_mode != PoleMode::None {
                return true;
            }
            !lon_wrap_shift_range(
                part.bbox.min_lon,
                part.bbox.max_lon,
                global_min_lon,
                global_max_lon,
                opts.wrap_lon,
            )
            .is_empty()
        })
    };

    let region_at = |plane_idx: usize| -> usize { subset.map_or(plane_idx, |s| s[plane_idx]) };

    if opts.parallel && out_regions >= 8 {
        out.par_chunks_exact_mut(n)
            .enumerate()
            .for_each(|(plane_idx, plane_out)| {
                let reg_idx = region_at(plane_idx);
                plane_out.fill(0);
                let rec = &arena.regions[reg_idx];
                let p_start = rec.part_start as usize;
                let p_end = p_start + rec.part_count as usize;
                if !region_hits_grid(p_start, p_end) {
                    return;
                }
                for (chunk_idx, chunk_out) in plane_out.chunks_mut(UNSTRUCTURED_CHUNK).enumerate() {
                    eval_unstructured_3d_chunk_for_region(
                        spatial,
                        p_start,
                        p_end,
                        lon,
                        lat,
                        chunk_idx * UNSTRUCTURED_CHUNK,
                        &chunk_boxes[chunk_idx],
                        opts,
                        chunk_out,
                    );
                }
            });
    } else if opts.parallel && n >= PAR_CELL_THRESHOLD && rayon::current_num_threads() > 1 {
        for (plane_idx, plane_out) in out.chunks_exact_mut(n).enumerate() {
            let reg_idx = region_at(plane_idx);
            let rec = &arena.regions[reg_idx];
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            if !region_hits_grid(p_start, p_end) {
                plane_out.par_chunks_mut(4096).for_each(|c| c.fill(0));
                continue;
            }
            plane_out
                .par_chunks_mut(UNSTRUCTURED_CHUNK)
                .enumerate()
                .for_each(|(chunk_idx, chunk_out)| {
                    chunk_out.fill(0);
                    eval_unstructured_3d_chunk_for_region(
                        spatial,
                        p_start,
                        p_end,
                        lon,
                        lat,
                        chunk_idx * UNSTRUCTURED_CHUNK,
                        &chunk_boxes[chunk_idx],
                        opts,
                        chunk_out,
                    );
                });
        }
    } else {
        for (plane_idx, plane_out) in out.chunks_exact_mut(n).enumerate() {
            let reg_idx = region_at(plane_idx);
            plane_out.fill(0);
            let rec = &arena.regions[reg_idx];
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            if !region_hits_grid(p_start, p_end) {
                continue;
            }
            for (chunk_idx, chunk_out) in plane_out.chunks_mut(UNSTRUCTURED_CHUNK).enumerate() {
                eval_unstructured_3d_chunk_for_region(
                    spatial,
                    p_start,
                    p_end,
                    lon,
                    lat,
                    chunk_idx * UNSTRUCTURED_CHUNK,
                    &chunk_boxes[chunk_idx],
                    opts,
                    chunk_out,
                );
            }
        }
    }

    Ok(())
}

fn precompute_unstructured_chunks(
    lon: &[f64],
    lat: &[f64],
) -> (Vec<UnstructuredChunkBox>, UnstructuredChunkBox) {
    let n = lon.len();
    let n_chunks = n.div_ceil(UNSTRUCTURED_CHUNK);
    let mut chunk_boxes = Vec::with_capacity(n_chunks);
    let mut global_min_lon = f64::INFINITY;
    let mut global_max_lon = f64::NEG_INFINITY;
    let mut global_min_lat = f64::INFINITY;
    let mut global_max_lat = f64::NEG_INFINITY;
    let mut any_finite_grid = false;

    for chunk_idx in 0..n_chunks {
        let base = chunk_idx * UNSTRUCTURED_CHUNK;
        let end = (base + UNSTRUCTURED_CHUNK).min(n);
        let mut min_lon = f64::INFINITY;
        let mut max_lon = f64::NEG_INFINITY;
        let mut min_lat = f64::INFINITY;
        let mut max_lat = f64::NEG_INFINITY;
        let mut any_finite = false;

        for k in base..end {
            let px = lon[k];
            let py = lat[k];
            if px.is_finite() && py.is_finite() {
                any_finite = true;
                min_lon = min_lon.min(px);
                max_lon = max_lon.max(px);
                min_lat = min_lat.min(py);
                max_lat = max_lat.max(py);
            }
        }
        if any_finite {
            any_finite_grid = true;
            global_min_lon = global_min_lon.min(min_lon);
            global_max_lon = global_max_lon.max(max_lon);
            global_min_lat = global_min_lat.min(min_lat);
            global_max_lat = global_max_lat.max(max_lat);
        }
        let coherent = any_finite && (max_lon - min_lon) <= 45.0 && (max_lat - min_lat) <= 45.0;
        chunk_boxes.push(UnstructuredChunkBox {
            bbox: BBox::new(min_lon, min_lat, max_lon, max_lat),
            any_finite,
            coherent,
        });
    }

    let global_coherent = any_finite_grid && (global_max_lon - global_min_lon) <= 180.0;
    let global_box = UnstructuredChunkBox {
        bbox: BBox::new(
            global_min_lon,
            global_min_lat,
            global_max_lon,
            global_max_lat,
        ),
        any_finite: any_finite_grid,
        coherent: global_coherent,
    };
    (chunk_boxes, global_box)
}

/// Detects active (non-empty) region indices over 1D unstructured `(lon, lat)` coordinates
/// with early exit and zero dense-plane allocations.
pub fn active_unstructured_bool_regions(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
) -> Result<Vec<usize>, CoreError> {
    if lon.len() != lat.len() {
        return Err(CoreError::InvalidGrid(format!(
            "unstructured lon ({}) and lat ({}) lengths differ",
            lon.len(),
            lat.len()
        )));
    }
    let n = lon.len();
    let n_regions = regions.len();
    if n_regions == 0 || n == 0 {
        return Ok(Vec::new());
    }
    let (chunk_boxes, global_box) = precompute_unstructured_chunks(lon, lat);
    if !global_box.any_finite {
        return Ok(Vec::new());
    }

    let spatial = regions.spatial_index();
    let arena = regions.arena();
    let parts = spatial.parts();

    let candidate_regions: Vec<usize> = (0..n_regions)
        .filter(|&r| {
            let rec = &arena.regions[r];
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            (p_start..p_end).any(|p_idx| {
                let part = &parts[p_idx];
                if global_box.bbox.max_lat < part.bbox.min_lat
                    || global_box.bbox.min_lat > part.bbox.max_lat
                {
                    return false;
                }
                if !global_box.coherent || part.pole_mode != PoleMode::None {
                    return true;
                }
                !lon_wrap_shift_range(
                    part.bbox.min_lon,
                    part.bbox.max_lon,
                    global_box.bbox.min_lon,
                    global_box.bbox.max_lon,
                    opts.wrap_lon,
                )
                .is_empty()
            })
        })
        .collect();
    if candidate_regions.is_empty() {
        return Ok(Vec::new());
    }

    let has_hit = |reg_idx: usize| -> bool {
        let rec = &arena.regions[reg_idx];
        let p_start = rec.part_start as usize;
        let p_end = p_start + rec.part_count as usize;
        let mut chunk_buf = [0u8; UNSTRUCTURED_CHUNK];
        for (chunk_idx, cb) in chunk_boxes.iter().enumerate() {
            let base = chunk_idx * UNSTRUCTURED_CHUNK;
            let chunk_len = (n - base).min(UNSTRUCTURED_CHUNK);
            chunk_buf[..chunk_len].fill(0);
            eval_unstructured_3d_chunk_for_region(
                spatial,
                p_start,
                p_end,
                lon,
                lat,
                base,
                cb,
                opts,
                &mut chunk_buf[..chunk_len],
            );
            if chunk_buf[..chunk_len].iter().any(|&v| v != 0) {
                return true;
            }
        }
        false
    };

    if opts.parallel && candidate_regions.len() >= 8 {
        Ok(candidate_regions
            .par_iter()
            .filter_map(|&r| if has_hit(r) { Some(r) } else { None })
            .collect())
    } else {
        Ok(candidate_regions
            .into_iter()
            .filter(|&r| has_hit(r))
            .collect())
    }
}

/// Computes packed 2D `(active_region, ncells)` boolean (`0`/`1` `u8`) mask over 1D unstructured
/// coordinates (`drop=True` native fast-path), without rebuilding R-trees or allocating planes for
/// empty regions.
pub fn mask_unstructured_3d_bool_active(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
) -> Result<(Vec<usize>, Vec<u8>), CoreError> {
    if lon.len() != lat.len() {
        return Err(CoreError::InvalidGrid(format!(
            "unstructured lon ({}) and lat ({}) lengths differ",
            lon.len(),
            lat.len()
        )));
    }
    let n = lon.len();
    let n_regions = regions.len();
    if n_regions == 0 || n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let (chunk_boxes, global_box) = precompute_unstructured_chunks(lon, lat);
    if !global_box.any_finite {
        return Ok((Vec::new(), Vec::new()));
    }

    let spatial = regions.spatial_index();
    let arena = regions.arena();
    let parts = spatial.parts();

    let candidate_regions: Vec<usize> = (0..n_regions)
        .filter(|&r| {
            let rec = &arena.regions[r];
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            (p_start..p_end).any(|p_idx| {
                let part = &parts[p_idx];
                if global_box.bbox.max_lat < part.bbox.min_lat
                    || global_box.bbox.min_lat > part.bbox.max_lat
                {
                    return false;
                }
                if !global_box.coherent || part.pole_mode != PoleMode::None {
                    return true;
                }
                !lon_wrap_shift_range(
                    part.bbox.min_lon,
                    part.bbox.max_lon,
                    global_box.bbox.min_lon,
                    global_box.bbox.max_lon,
                    opts.wrap_lon,
                )
                .is_empty()
            })
        })
        .collect();
    if candidate_regions.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }

    let eval_region = |reg_idx: usize| -> Option<(usize, Vec<u8>)> {
        let rec = &arena.regions[reg_idx];
        let p_start = rec.part_start as usize;
        let p_end = p_start + rec.part_count as usize;
        let mut plane_opt: Option<Vec<u8>> = None;
        let mut chunk_buf = [0u8; UNSTRUCTURED_CHUNK];

        for (chunk_idx, cb) in chunk_boxes.iter().enumerate() {
            let base = chunk_idx * UNSTRUCTURED_CHUNK;
            let chunk_len = (n - base).min(UNSTRUCTURED_CHUNK);
            chunk_buf[..chunk_len].fill(0);
            eval_unstructured_3d_chunk_for_region(
                spatial,
                p_start,
                p_end,
                lon,
                lat,
                base,
                cb,
                opts,
                &mut chunk_buf[..chunk_len],
            );
            if chunk_buf[..chunk_len].iter().any(|&v| v != 0) {
                let buf = plane_opt.get_or_insert_with(|| vec![0u8; n]);
                buf[base..base + chunk_len].copy_from_slice(&chunk_buf[..chunk_len]);
            }
        }
        plane_opt.map(|buf| (reg_idx, buf))
    };

    let active_planes: Vec<(usize, Vec<u8>)> = if opts.parallel && candidate_regions.len() >= 8 {
        candidate_regions
            .par_iter()
            .filter_map(|&r| eval_region(r))
            .collect()
    } else if opts.parallel && n >= PAR_CELL_THRESHOLD && rayon::current_num_threads() > 1 {
        let mut out_planes = Vec::new();
        for &reg_idx in &candidate_regions {
            let rec = &arena.regions[reg_idx];
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            let chunk_hits: Vec<Option<[u8; UNSTRUCTURED_CHUNK]>> = chunk_boxes
                .par_iter()
                .enumerate()
                .map(|(chunk_idx, cb)| {
                    let base = chunk_idx * UNSTRUCTURED_CHUNK;
                    let chunk_len = (n - base).min(UNSTRUCTURED_CHUNK);
                    let mut chunk_buf = [0u8; UNSTRUCTURED_CHUNK];
                    eval_unstructured_3d_chunk_for_region(
                        spatial,
                        p_start,
                        p_end,
                        lon,
                        lat,
                        base,
                        cb,
                        opts,
                        &mut chunk_buf[..chunk_len],
                    );
                    if chunk_buf[..chunk_len].iter().any(|&v| v != 0) {
                        Some(chunk_buf)
                    } else {
                        None
                    }
                })
                .collect();
            if chunk_hits.iter().any(|c| c.is_some()) {
                let mut buf = vec![0u8; n];
                buf.par_chunks_mut(UNSTRUCTURED_CHUNK)
                    .zip(chunk_hits.into_par_iter())
                    .for_each(|(dst, src_opt)| {
                        if let Some(src) = src_opt {
                            dst.copy_from_slice(&src[..dst.len()]);
                        }
                    });
                out_planes.push((reg_idx, buf));
            }
        }
        out_planes
    } else {
        candidate_regions
            .iter()
            .filter_map(|&r| eval_region(r))
            .collect()
    };

    pack_active_planes(active_planes, n, opts.parallel)
}
