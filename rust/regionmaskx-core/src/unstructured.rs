//! 2D curvilinear (`8x8` tile fast-skip/fill) and 1D unstructured / HEALPix /
//! reduced-Gaussian point-in-polygon rasterization.

use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::parallel;

use crate::geometry::{lon_wrap_shift_range, normalize_lon};
use crate::scanline::{compute_region_ranks, point_in_nonpolar_part_unwrapped, point_in_part};
use crate::spatial::{PreparedPart, RegionSpatialIndex};
use crate::{BBox, CoreError, EdgeRule, MaskOptions, PoleMode, PreparedRegions};

pub(crate) const TILE_DIM: usize = 8;
const UNSTRUCTURED_CHUNK: usize = 32;
const PAR_CELL_THRESHOLD: usize = 4096;
const PAR_CHUNK_GROUP: usize = 8;
const BOOL_HIT_FLUSH_LIMIT: usize = 16_384;
const PAR_ZERO_CHUNK_BYTES: usize = 65_536;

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
    if part.pole_mode != PoleMode::None || (opts.wrap_lon && part.has_seam_crossing_hole) {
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
        parallel::par_for_each_chunk_mut_with_init(
            &mut out,
            strip_elems,
            PointScratch::default,
            |scratch, strip_idx, strip_out| {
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
#[expect(
    clippy::too_many_arguments,
    reason = "8x8 curvilinear tile evaluator passes flat coordinate slices, tile bounds, scratch buffer, and output strip"
)]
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

/// Borrowed tile and strip bounding-box metadata for a 2D curvilinear grid.
pub(crate) struct CurvilinearTileGrid<'a> {
    pub tile_boxes: &'a [CurvilinearTileBox],
    pub strip_boxes: &'a [CurvilinearTileBox],
    pub global_box: CurvilinearTileBox,
    pub n_lat: usize,
    pub n_lon: usize,
    pub n_tile_cols: usize,
}

/// Shared 3D curvilinear strip scheduling and Rayon/serial dispatch for both boolean and
/// fractional masks.
#[expect(
    clippy::too_many_arguments,
    reason = "curvilinear 3D strip dispatcher passes regions, tile grid, mask options, subset, output buffer, zero fill, parallel threshold, and closures"
)]
pub(crate) fn dispatch_curvilinear_3d_strips<Out, Scratch, InitScratch, EvalTile>(
    regions: &PreparedRegions,
    grid: &CurvilinearTileGrid<'_>,
    opts: MaskOptions,
    subset: Option<&[usize]>,
    out: &mut [Out],
    zero: Out,
    par_cell_threshold: usize,
    init_scratch: InitScratch,
    eval_tile: EvalTile,
) where
    Out: Copy + Send + Sync,
    InitScratch: Fn() -> Scratch + Send + Sync,
    EvalTile: Fn(
            &[u32],
            usize,
            usize,
            usize,
            usize,
            &CurvilinearTileBox,
            &mut Scratch,
            &mut Vec<u32>,
            &mut [Out],
        ) + Send
        + Sync,
    Scratch: Send,
{
    if !grid.global_box.any_finite {
        out.fill(zero);
        return;
    }

    let n_tile_rows = grid.strip_boxes.len();
    let plane = grid.n_lat * grid.n_lon;
    let out_regions = subset.map_or(regions.len(), |s| s.len());
    let spatial = regions.spatial_index();
    let arena = regions.arena();
    let parts = spatial.parts();
    let strip_elems = TILE_DIM * grid.n_lon;
    let region_at = |plane_idx: usize| -> usize { subset.map_or(plane_idx, |s| s[plane_idx]) };

    let strip_range: Vec<Option<(usize, usize)>> = (0..out_regions)
        .map(|plane_idx| {
            let rec = &arena.regions[region_at(plane_idx)];
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            if !(p_start..p_end).any(|p_idx| {
                grid.global_box
                    .intersects_part(&parts[p_idx], opts.wrap_lon)
            }) {
                return None;
            }
            let mut first: Option<usize> = None;
            let mut last: usize = 0;
            for (tr, strip_box) in grid.strip_boxes.iter().enumerate() {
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
                      strip_out: &mut [Out],
                      scratch: &mut Scratch,
                      strip_parts: &mut Vec<u32>,
                      tile_parts: &mut Vec<u32>,
                      boundary_parts: &mut Vec<u32>| {
        strip_out.fill(zero);
        if strip_range[plane_idx].is_none() {
            return;
        }
        let strip_box = &grid.strip_boxes[tr];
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
        let r1 = (r0 + TILE_DIM).min(grid.n_lat);
        let tile_row_base = tr * grid.n_tile_cols;
        for tc in 0..grid.n_tile_cols {
            let tile = &grid.tile_boxes[tile_row_base + tc];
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
            let c1 = (c0 + TILE_DIM).min(grid.n_lon);
            eval_tile(
                tile_parts,
                r0,
                r1,
                c0,
                c1,
                tile,
                scratch,
                boundary_parts,
                strip_out,
            );
        }
    };

    let n_threads = parallel::current_num_threads();
    let use_par = opts.parallel
        && n_threads > 1
        && (out_regions >= 8 || (plane >= par_cell_threshold && out_regions * n_tile_rows >= 2));

    if use_par {
        let total_hitting_strips: usize =
            strip_range.iter().flatten().map(|&(a, b)| b - a + 1).sum();
        if total_hitting_strips == 0 {
            out.fill(zero);
            return;
        }
        let batch_rows = (total_hitting_strips / (8 * n_threads).max(1))
            .clamp(4, 16)
            .min(n_tile_rows);
        let batch_elems = batch_rows * strip_elems;

        enum StripWorkItem<'a, T> {
            Zero(&'a mut [T]),
            Eval {
                plane_idx: usize,
                start_tr: usize,
                slice: &'a mut [T],
            },
        }

        let mut work_items: Vec<StripWorkItem<'_, Out>> = Vec::new();
        for (plane_idx, plane_out) in out.chunks_exact_mut(plane).enumerate() {
            let Some((first_tr, last_tr)) = strip_range[plane_idx] else {
                work_items.push(StripWorkItem::Zero(plane_out));
                continue;
            };
            let first_off = first_tr * strip_elems;
            let active_end_off = ((last_tr + 1) * strip_elems).min(plane);
            let rest = if first_off > 0 {
                let (prefix, rest) = plane_out.split_at_mut(first_off);
                work_items.push(StripWorkItem::Zero(prefix));
                rest
            } else {
                plane_out
            };
            let active_len = active_end_off - first_off;
            let (active_slice, suffix) = rest.split_at_mut(active_len);
            if !suffix.is_empty() {
                work_items.push(StripWorkItem::Zero(suffix));
            }
            for (b_idx, batch_out) in active_slice.chunks_mut(batch_elems).enumerate() {
                work_items.push(StripWorkItem::Eval {
                    plane_idx,
                    start_tr: first_tr + b_idx * batch_rows,
                    slice: batch_out,
                });
            }
        }
        parallel::par_for_each_owned_with_init(
            work_items,
            || {
                (
                    init_scratch(),
                    Vec::<u32>::new(),
                    Vec::<u32>::new(),
                    Vec::<u32>::new(),
                )
            },
            |(scratch, strip_parts, tile_parts, boundary_parts), item| match item {
                StripWorkItem::Zero(s) => s.fill(zero),
                StripWorkItem::Eval {
                    plane_idx,
                    start_tr,
                    slice,
                } => {
                    for (off, strip_out) in slice.chunks_mut(strip_elems).enumerate() {
                        eval_strip(
                            plane_idx,
                            start_tr + off,
                            strip_out,
                            scratch,
                            strip_parts,
                            tile_parts,
                            boundary_parts,
                        );
                    }
                }
            },
        );
    } else {
        let mut scratch = init_scratch();
        let mut strip_parts = Vec::new();
        let mut tile_parts = Vec::new();
        let mut boundary_parts = Vec::new();
        for (plane_idx, plane_out) in out.chunks_exact_mut(plane).enumerate() {
            let Some((first_tr, last_tr)) = strip_range[plane_idx] else {
                plane_out.fill(zero);
                continue;
            };
            for (tr, strip_out) in plane_out.chunks_mut(strip_elems).enumerate() {
                if tr < first_tr || tr > last_tr {
                    strip_out.fill(zero);
                } else {
                    eval_strip(
                        plane_idx,
                        tr,
                        strip_out,
                        &mut scratch,
                        &mut strip_parts,
                        &mut tile_parts,
                        &mut boundary_parts,
                    );
                }
            }
        }
    }
}

/// Shared early-exit active-region probing over 2D curvilinear tile grids for both boolean and
/// fractional masks.
pub(crate) fn find_active_curvilinear_regions<Scratch, InitScratch, TileAnyHit>(
    regions: &PreparedRegions,
    grid: &CurvilinearTileGrid<'_>,
    opts: MaskOptions,
    par_cell_threshold: usize,
    init_scratch: InitScratch,
    tile_any_hit: TileAnyHit,
) -> Vec<usize>
where
    InitScratch: Fn() -> Scratch + Send + Sync,
    TileAnyHit: Fn(
            &[u32],
            usize,
            usize,
            usize,
            usize,
            &CurvilinearTileBox,
            &mut Scratch,
            &mut Vec<u32>,
        ) -> bool
        + Send
        + Sync,
    Scratch: Send,
{
    let n_regions = regions.len();
    let n_tile_rows = grid.strip_boxes.len();
    let plane = grid.n_lat * grid.n_lon;
    if n_regions == 0 || plane == 0 || n_tile_rows == 0 || !grid.global_box.any_finite {
        return Vec::new();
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
                grid.global_box
                    .intersects_part(&parts[p_idx], opts.wrap_lon)
            })
        })
        .collect();
    if candidate_regions.is_empty() {
        return Vec::new();
    }

    let strip_any_hit = |p_start: usize,
                         p_end: usize,
                         tr: usize,
                         scratch: &mut Scratch,
                         strip_parts: &mut Vec<u32>,
                         tile_parts: &mut Vec<u32>,
                         bp: &mut Vec<u32>|
     -> bool {
        let strip_box = &grid.strip_boxes[tr];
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
        let r1 = (r0 + TILE_DIM).min(grid.n_lat);
        let tile_row_base = tr * grid.n_tile_cols;
        for tc in 0..grid.n_tile_cols {
            let tile = &grid.tile_boxes[tile_row_base + tc];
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
            let c1 = (c0 + TILE_DIM).min(grid.n_lon);
            if tile_any_hit(tile_parts, r0, r1, c0, c1, tile, scratch, bp) {
                return true;
            }
        }
        false
    };

    let is_region_active = |reg_idx: usize,
                            scratch: &mut Scratch,
                            strip_parts: &mut Vec<u32>,
                            tile_parts: &mut Vec<u32>,
                            bp: &mut Vec<u32>|
     -> bool {
        let rec = &arena.regions[reg_idx];
        let p_start = rec.part_start as usize;
        let p_end = p_start + rec.part_count as usize;
        // Probe middle intersecting strip first for O(1) early exit on large regions.
        let mid = n_tile_rows / 2;
        if strip_any_hit(p_start, p_end, mid, scratch, strip_parts, tile_parts, bp) {
            return true;
        }
        for tr in 0..n_tile_rows {
            if tr != mid && strip_any_hit(p_start, p_end, tr, scratch, strip_parts, tile_parts, bp)
            {
                return true;
            }
        }
        false
    };

    if opts.parallel && candidate_regions.len() >= 8 {
        let flags = parallel::par_map_collect_with_init(
            candidate_regions.len(),
            || {
                (
                    init_scratch(),
                    Vec::<u32>::new(),
                    Vec::<u32>::new(),
                    Vec::<u32>::new(),
                )
            },
            |(scratch, strip_parts, tile_parts, bp), i| {
                is_region_active(candidate_regions[i], scratch, strip_parts, tile_parts, bp)
            },
        );
        candidate_regions
            .into_iter()
            .zip(flags)
            .filter_map(|(reg_idx, active)| active.then_some(reg_idx))
            .collect()
    } else if opts.parallel && plane >= par_cell_threshold && parallel::current_num_threads() > 1 {
        let mut active = Vec::new();
        for reg_idx in candidate_regions {
            let rec = &arena.regions[reg_idx];
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            let hit = parallel::par_any(n_tile_rows, |tr| {
                let mut scratch = init_scratch();
                let mut sp = Vec::new();
                let mut tp = Vec::new();
                let mut bp = Vec::new();
                strip_any_hit(p_start, p_end, tr, &mut scratch, &mut sp, &mut tp, &mut bp)
            });
            if hit {
                active.push(reg_idx);
            }
        }
        active
    } else {
        let mut scratch = init_scratch();
        let mut strip_parts = Vec::new();
        let mut tile_parts = Vec::new();
        let mut boundary_parts = Vec::new();
        candidate_regions
            .into_iter()
            .filter(|&reg_idx| {
                is_region_active(
                    reg_idx,
                    &mut scratch,
                    &mut strip_parts,
                    &mut tile_parts,
                    &mut boundary_parts,
                )
            })
            .collect()
    }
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

    let (tile_boxes, strip_boxes, global_box, _n_tile_rows, n_tile_cols) =
        precompute_curvilinear_center_tiles(lon, lat, n_lat, n_lon);
    let grid = CurvilinearTileGrid {
        tile_boxes: &tile_boxes,
        strip_boxes: &strip_boxes,
        global_box,
        n_lat,
        n_lon,
        n_tile_cols,
    };
    let spatial = regions.spatial_index();
    dispatch_curvilinear_3d_strips(
        regions,
        &grid,
        opts,
        subset,
        out,
        0u8,
        PAR_CELL_THRESHOLD,
        || (),
        |tile_parts, r0, r1, c0, c1, tile, (), boundary_parts, strip_out| {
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
        },
    );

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

#[expect(
    clippy::too_many_arguments,
    reason = "curvilinear tile hit probe passes flat coordinate slices, tile bounds, options, and scratch buffer"
)]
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

    let (tile_boxes, strip_boxes, global_box, _n_tile_rows, n_tile_cols) =
        precompute_curvilinear_center_tiles(lon, lat, n_lat, n_lon);
    let grid = CurvilinearTileGrid {
        tile_boxes: &tile_boxes,
        strip_boxes: &strip_boxes,
        global_box,
        n_lat,
        n_lon,
        n_tile_cols,
    };
    let spatial = regions.spatial_index();
    Ok(find_active_curvilinear_regions(
        regions,
        &grid,
        opts,
        PAR_CELL_THRESHOLD,
        || (),
        |tile_parts, r0, r1, c0, c1, tile, (), bp| {
            curvilinear_tile_any_hit(
                spatial, tile_parts, lon, lat, n_lon, r0, r1, c0, c1, tile, opts, bp,
            )
        },
    ))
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

/// Rasterizes a 1D `i32` region-index mask over unstructured `(ncells,)` coordinates
/// (supporting HEALPix, reduced-Gaussian, MPAS, ICON, and scattered points).
pub fn mask_unstructured_i32(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
) -> Result<Vec<i32>, CoreError> {
    let n = validate_unstructured_coords(lon, lat)?;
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
        parallel::par_for_each_chunk_mut_with_init(
            &mut out,
            UNSTRUCTURED_CHUNK,
            PointScratch::default,
            |scratch, chunk_idx, chunk_out| {
                process_chunk(chunk_idx, chunk_out, scratch);
            },
        );
    } else {
        let mut scratch = PointScratch::default();
        for (chunk_idx, chunk_out) in out.chunks_mut(UNSTRUCTURED_CHUNK).enumerate() {
            process_chunk(chunk_idx, chunk_out, &mut scratch);
        }
    }

    Ok(out)
}

#[derive(Clone, Copy)]
struct SyncMutU8Ptr(*mut u8);

// SAFETY: Callers guarantee each parallel task accesses strictly disjoint
// cell-column ranges `[col_start..col_end)` across all region planes.
unsafe impl Send for SyncMutU8Ptr {}
// SAFETY: Same disjoint-column invariant; no two threads access the same byte.
unsafe impl Sync for SyncMutU8Ptr {}

enum PlaneLookup {
    Identity,
    Map(Vec<usize>),
}

impl PlaneLookup {
    #[inline]
    fn map(&self, reg_idx: usize) -> Option<usize> {
        match self {
            Self::Identity => Some(reg_idx),
            Self::Map(lut) => {
                let p = lut[reg_idx];
                (p != usize::MAX).then_some(p)
            }
        }
    }
}

#[derive(Clone, Copy)]
struct UnstructuredChunkBounds {
    min_lon: f64,
    max_lon: f64,
    min_lat: f64,
    max_lat: f64,
    coherent: bool,
}

#[inline]
fn compute_chunk_bounds(
    lon: &[f64],
    lat: &[f64],
    base: usize,
    len: usize,
) -> Option<UnstructuredChunkBounds> {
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
        return None;
    }
    let coherent = (max_lon - min_lon) <= 45.0 && (max_lat - min_lat) <= 45.0;
    Some(UnstructuredChunkBounds {
        min_lon,
        max_lon,
        min_lat,
        max_lat,
        coherent,
    })
}

#[inline]
fn validate_unstructured_coords(lon: &[f64], lat: &[f64]) -> Result<usize, CoreError> {
    if lon.len() != lat.len() {
        return Err(CoreError::InvalidGrid(format!(
            "unstructured lon ({}) and lat ({}) lengths differ",
            lon.len(),
            lat.len()
        )));
    }
    Ok(lon.len())
}

#[derive(Clone, Copy)]
struct UnstructuredQuery<'a> {
    spatial: &'a RegionSpatialIndex,
    lon: &'a [f64],
    lat: &'a [f64],
    opts: MaskOptions,
}

impl<'a> UnstructuredQuery<'a> {
    #[inline]
    fn new(
        regions: &'a PreparedRegions,
        lon: &'a [f64],
        lat: &'a [f64],
        opts: MaskOptions,
    ) -> Self {
        Self {
            spatial: regions.spatial_index(),
            lon,
            lat,
            opts,
        }
    }

    #[inline]
    fn point_in_part(&self, part: &PreparedPart, cell_idx: usize) -> bool {
        point_in_part(
            self.spatial,
            part,
            self.lon[cell_idx],
            self.lat[cell_idx],
            self.opts,
        )
    }

    /// Dispatches R-tree candidate parts for unstructured chunk `[base..base + chunk_len)`.
    ///
    /// Spatially coherent chunks (`<= 45°` span in lon and lat) perform one chunk-level R-tree
    /// query and invoke `visit(state, part, base, chunk_len)` per candidate. Incoherent chunks
    /// fall back to per-point R-tree queries and invoke `visit(state, part, base + k, 1)` per
    /// finite point. Returning `ControlFlow::Break(())` from `should_stop` or `visit` exits
    /// immediately.
    #[inline]
    fn visit_chunk<T, S, F>(
        &self,
        base: usize,
        chunk_len: usize,
        candidates: &mut Vec<u32>,
        state: &mut T,
        mut should_stop: S,
        mut visit: F,
    ) -> ControlFlow<()>
    where
        S: FnMut(&T) -> bool,
        F: FnMut(&mut T, &PreparedPart, usize, usize) -> ControlFlow<()>,
    {
        if should_stop(state) {
            return ControlFlow::Break(());
        }
        let Some(cb) = compute_chunk_bounds(self.lon, self.lat, base, chunk_len) else {
            return ControlFlow::Continue(());
        };
        let parts = self.spatial.parts();

        if cb.coherent {
            self.spatial.query_candidates_into(
                cb.min_lon,
                cb.min_lat,
                cb.max_lon,
                cb.max_lat,
                self.opts.wrap_lon,
                candidates,
            );
            for &p_idx in candidates.iter() {
                if visit(state, &parts[p_idx as usize], base, chunk_len).is_break() {
                    return ControlFlow::Break(());
                }
            }
        } else {
            for k in 0..chunk_len {
                if should_stop(state) {
                    return ControlFlow::Break(());
                }
                let px = self.lon[base + k];
                let py = self.lat[base + k];
                if !px.is_finite() || !py.is_finite() {
                    continue;
                }
                self.spatial
                    .query_candidates_into(px, py, px, py, self.opts.wrap_lon, candidates);
                for &p_idx in candidates.iter() {
                    if visit(state, &parts[p_idx as usize], base + k, 1).is_break() {
                        return ControlFlow::Break(());
                    }
                }
            }
        }

        ControlFlow::Continue(())
    }
}

struct UnstructuredBoolCtx<'a> {
    query: UnstructuredQuery<'a>,
    plane_lookup: &'a PlaneLookup,
    n: usize,
    out_ptr: SyncMutU8Ptr,
}

#[inline]
fn flush_bool_hits(hits: &mut Vec<(usize, usize)>, n: usize, out_ptr: SyncMutU8Ptr) {
    if hits.is_empty() {
        return;
    }
    hits.sort_unstable_by_key(|&(plane_idx, _)| plane_idx);
    for &(plane_idx, cell_idx) in hits.iter() {
        // SAFETY: `plane_idx < out_regions` and `cell_idx` lies within this worker's
        // disjoint column range, so `plane_idx * n + cell_idx` is in-bounds and uniquely
        // accessed by this task.
        unsafe {
            *out_ptr.0.add(plane_idx * n + cell_idx) = 1;
        }
    }
    hits.clear();
}

#[inline]
fn eval_unstructured_3d_bool_chunk(
    ctx: &UnstructuredBoolCtx<'_>,
    base: usize,
    chunk_len: usize,
    candidates: &mut Vec<u32>,
    hits: &mut Vec<(usize, usize)>,
) {
    let _ = ctx.query.visit_chunk(
        base,
        chunk_len,
        candidates,
        hits,
        |_| false,
        |hits, part, start, len| {
            let Some(plane_idx) = ctx.plane_lookup.map(part.region_idx as usize) else {
                return ControlFlow::Continue(());
            };
            for cell_idx in start..start + len {
                if ctx.query.point_in_part(part, cell_idx) {
                    hits.push((plane_idx, cell_idx));
                }
            }
            ControlFlow::Continue(())
        },
    );

    if hits.len() >= BOOL_HIT_FLUSH_LIMIT {
        flush_bool_hits(hits, ctx.n, ctx.out_ptr);
    }
}

#[inline]
fn eval_unstructured_3d_bitpacked_chunk(
    ctx: &UnstructuredBoolCtx<'_>,
    base: usize,
    chunk_len: usize,
    candidates: &mut Vec<u32>,
) {
    let _ = ctx.query.visit_chunk(
        base,
        chunk_len,
        candidates,
        &mut (),
        |_| false,
        |_, part, start, len| {
            let Some(plane_idx) = ctx.plane_lookup.map(part.region_idx as usize) else {
                return ControlFlow::Continue(());
            };
            let row_idx = plane_idx >> 3;
            let bit_mask = 1u8 << (plane_idx & 7);
            // SAFETY: `row_idx < n_bytes` and `[start..start + len)` lies within this
            // worker's disjoint column range `[base..base + chunk_len)`, so
            // `row_idx * n + start .. + len` is in-bounds and uniquely accessed by this task.
            let span_out = unsafe {
                std::slice::from_raw_parts_mut(ctx.out_ptr.0.add(row_idx * ctx.n + start), len)
            };
            for (offset, dst) in span_out.iter_mut().enumerate() {
                if (*dst & bit_mask) == 0 && ctx.query.point_in_part(part, start + offset) {
                    *dst |= bit_mask;
                }
            }
            ControlFlow::Continue(())
        },
    );
}

#[inline]
fn parallel_chunk_group_size(n_chunks: usize) -> usize {
    let n_threads = parallel::current_num_threads().max(1);
    let target_tasks = n_threads * 4;
    // Prefer >= 128 chunks (4,096 cells = one 4 KiB OS page per plane) when enough chunks exist
    // to prevent concurrent page-fault and cache-line contention across region planes.
    let min_group = if n_chunks >= 128 * n_threads {
        128
    } else {
        PAR_CHUNK_GROUP
    };
    n_chunks.div_ceil(target_tasks).max(min_group)
}

#[inline]
fn for_each_chunk_group<S, I, F>(n: usize, use_par: bool, init: I, f: F)
where
    S: Send,
    I: Fn() -> S + Sync + Send,
    F: Fn(&mut S, usize, usize) + Sync + Send,
{
    let n_chunks = n.div_ceil(UNSTRUCTURED_CHUNK);
    if use_par {
        let group_chunks = parallel_chunk_group_size(n_chunks);
        let n_groups = n_chunks.div_ceil(group_chunks);
        parallel::par_for_each_index_with_init(n_groups, init, |state, group_idx| {
            let chunk_start = group_idx * group_chunks;
            let chunk_end = (chunk_start + group_chunks).min(n_chunks);
            f(state, chunk_start, chunk_end);
        });
    } else {
        let mut state = init();
        f(&mut state, 0, n_chunks);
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
    let n = validate_unstructured_coords(lon, lat)?;
    let total = regions
        .len()
        .checked_mul(n)
        .ok_or_else(|| CoreError::InvalidGrid("3D unstructured mask size overflow".to_string()))?;
    let mut out = vec![0u8; total];
    mask_unstructured_3d_bool_planes_into(regions, lon, lat, opts, None, &mut out, false)?;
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
    mask_unstructured_3d_bool_planes_into(regions, lon, lat, opts, None, out, true)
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
    mask_unstructured_3d_bool_planes_into(regions, lon, lat, opts, Some(active_indices), out, true)
}

fn mask_unstructured_3d_bool_planes_into(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
    subset: Option<&[usize]>,
    out: &mut [u8],
    zero_out: bool,
) -> Result<(), CoreError> {
    let n = validate_unstructured_coords(lon, lat)?;
    let n_total_regions = regions.len();
    let mut duplicate_planes: Vec<(usize, usize)> = Vec::new();
    let plane_lookup = if let Some(indices) = subset {
        let mut lut = vec![usize::MAX; n_total_regions];
        for (plane_idx, &r) in indices.iter().enumerate() {
            if r >= n_total_regions {
                return Err(CoreError::InvalidGrid(format!(
                    "region index {r} out of bounds for {n_total_regions} regions"
                )));
            }
            if lut[r] == usize::MAX {
                lut[r] = plane_idx;
            } else {
                duplicate_planes.push((lut[r], plane_idx));
            }
        }
        PlaneLookup::Map(lut)
    } else {
        PlaneLookup::Identity
    };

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

    let use_par = opts.parallel && n >= PAR_CELL_THRESHOLD && parallel::current_num_threads() > 1;
    if zero_out {
        if use_par && total >= PAR_ZERO_CHUNK_BYTES {
            parallel::par_for_each_chunk_mut(out, PAR_ZERO_CHUNK_BYTES, |_, c| c.fill(0));
        } else {
            out.fill(0);
        }
    }

    let ctx = UnstructuredBoolCtx {
        query: UnstructuredQuery::new(regions, lon, lat, opts),
        plane_lookup: &plane_lookup,
        n,
        out_ptr: SyncMutU8Ptr(out.as_mut_ptr()),
    };
    for_each_chunk_group(
        n,
        use_par,
        || (Vec::<u32>::new(), Vec::<(usize, usize)>::new()),
        |(candidates, hits), chunk_start, chunk_end| {
            for chunk_idx in chunk_start..chunk_end {
                let base = chunk_idx * UNSTRUCTURED_CHUNK;
                let chunk_len = (n - base).min(UNSTRUCTURED_CHUNK);
                eval_unstructured_3d_bool_chunk(&ctx, base, chunk_len, candidates, hits);
            }
            flush_bool_hits(hits, n, ctx.out_ptr);
        },
    );

    for (src_plane, dst_plane) in duplicate_planes {
        let src_start = src_plane * n;
        let dst_start = dst_plane * n;
        out.copy_within(src_start..src_start + n, dst_start);
    }

    Ok(())
}

/// Rasterizes a bitpacked `(ceil(out_regions / 8), ncells)` LSB-first mask over 1D unstructured
/// coordinates directly into `out` in a single R-tree pass with zero dense-plane scratch.
///
/// # Preconditions
/// - `out` must be pre-zeroed by the caller (this routine ORs hit bits directly into `out`).
/// - When `subset` is `Some(indices)`, every region index in `indices` must be unique (duplicate
///   indices would overwrite earlier lookup-table slots).
pub(crate) fn mask_unstructured_3d_bitpacked_subset_into(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
    subset: Option<&[usize]>,
    out: &mut [u8],
) -> Result<(), CoreError> {
    let n = validate_unstructured_coords(lon, lat)?;
    let n_total_regions = regions.len();
    let plane_lookup = if let Some(indices) = subset {
        let mut lut = vec![usize::MAX; n_total_regions];
        for (plane_idx, &r) in indices.iter().enumerate() {
            if r >= n_total_regions {
                return Err(CoreError::InvalidGrid(format!(
                    "region index {r} out of bounds for {n_total_regions} regions"
                )));
            }
            debug_assert_eq!(
                lut[r], usize::MAX,
                "mask_unstructured_3d_bitpacked_subset_into requires unique subset region indices (duplicate {r})"
            );
            lut[r] = plane_idx;
        }
        PlaneLookup::Map(lut)
    } else {
        PlaneLookup::Identity
    };

    let out_regions = subset.map_or(n_total_regions, |s| s.len());
    let n_bytes = out_regions.div_ceil(8);
    let total = n_bytes
        .checked_mul(n)
        .ok_or_else(|| CoreError::InvalidGrid("bitpacked mask size overflow".to_string()))?;
    if out.len() != total {
        return Err(CoreError::InvalidGrid(format!(
            "bitpacked slice length ({}) does not match n_bytes * n_cells ({total})",
            out.len()
        )));
    }
    if total == 0 {
        return Ok(());
    }

    let use_par = opts.parallel && n >= PAR_CELL_THRESHOLD && parallel::current_num_threads() > 1;
    let ctx = UnstructuredBoolCtx {
        query: UnstructuredQuery::new(regions, lon, lat, opts),
        plane_lookup: &plane_lookup,
        n,
        out_ptr: SyncMutU8Ptr(out.as_mut_ptr()),
    };
    for_each_chunk_group(
        n,
        use_par,
        Vec::<u32>::new,
        |candidates, chunk_start, chunk_end| {
            for chunk_idx in chunk_start..chunk_end {
                let base = chunk_idx * UNSTRUCTURED_CHUNK;
                let chunk_len = (n - base).min(UNSTRUCTURED_CHUNK);
                eval_unstructured_3d_bitpacked_chunk(&ctx, base, chunk_len, candidates);
            }
        },
    );

    Ok(())
}

trait ActiveRegionSink {
    fn all_active(&self) -> bool;
    fn is_active(&self, reg_idx: usize) -> bool;
    fn mark_active(&mut self, reg_idx: usize);
}

impl ActiveRegionSink for (&[AtomicBool], &AtomicUsize) {
    #[inline(always)]
    fn all_active(&self) -> bool {
        self.1.load(Ordering::Relaxed) == self.0.len()
    }

    #[inline(always)]
    fn is_active(&self, reg_idx: usize) -> bool {
        self.0[reg_idx].load(Ordering::Relaxed)
    }

    #[inline(always)]
    fn mark_active(&mut self, reg_idx: usize) {
        if !self.0[reg_idx].swap(true, Ordering::Relaxed) {
            self.1.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl ActiveRegionSink for (&mut [bool], &mut usize) {
    #[inline(always)]
    fn all_active(&self) -> bool {
        *self.1 == self.0.len()
    }

    #[inline(always)]
    fn is_active(&self, reg_idx: usize) -> bool {
        self.0[reg_idx]
    }

    #[inline(always)]
    fn mark_active(&mut self, reg_idx: usize) {
        if !self.0[reg_idx] {
            self.0[reg_idx] = true;
            *self.1 += 1;
        }
    }
}

#[inline]
fn eval_active_unstructured_chunk<S: ActiveRegionSink>(
    query: UnstructuredQuery<'_>,
    base: usize,
    chunk_len: usize,
    candidates: &mut Vec<u32>,
    sink: &mut S,
) -> ControlFlow<()> {
    query.visit_chunk(
        base,
        chunk_len,
        candidates,
        sink,
        |s| s.all_active(),
        |s, part, start, len| {
            let reg_idx = part.region_idx as usize;
            if s.is_active(reg_idx) {
                return ControlFlow::Continue(());
            }
            for cell_idx in start..start + len {
                if query.point_in_part(part, cell_idx) {
                    s.mark_active(reg_idx);
                    if s.all_active() {
                        return ControlFlow::Break(());
                    }
                    break;
                }
            }
            ControlFlow::Continue(())
        },
    )
}

/// Detects active (non-empty) region indices over 1D unstructured `(lon, lat)` coordinates
/// with R-tree dispatch, early exit, and zero dense-plane allocations.
pub fn active_unstructured_bool_regions(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
) -> Result<Vec<usize>, CoreError> {
    let n = validate_unstructured_coords(lon, lat)?;
    let n_regions = regions.len();
    if n_regions == 0 || n == 0 {
        return Ok(Vec::new());
    }

    let query = UnstructuredQuery::new(regions, lon, lat, opts);
    let n_chunks = n.div_ceil(UNSTRUCTURED_CHUNK);

    if opts.parallel && n >= PAR_CELL_THRESHOLD && parallel::current_num_threads() > 1 {
        let active: Vec<AtomicBool> = (0..n_regions).map(|_| AtomicBool::new(false)).collect();
        let active_count = AtomicUsize::new(0);

        parallel::par_for_each_index_with_init(
            n_chunks,
            Vec::<u32>::new,
            |candidates, chunk_idx| {
                let mut sink = (active.as_slice(), &active_count);
                let base = chunk_idx * UNSTRUCTURED_CHUNK;
                let chunk_len = (n - base).min(UNSTRUCTURED_CHUNK);
                let _ =
                    eval_active_unstructured_chunk(query, base, chunk_len, candidates, &mut sink);
            },
        );

        Ok((0..n_regions)
            .filter(|&r| active[r].load(Ordering::Relaxed))
            .collect())
    } else {
        let mut active = vec![false; n_regions];
        let mut active_count = 0usize;
        let mut candidates = Vec::<u32>::new();
        let mut sink = (active.as_mut_slice(), &mut active_count);

        for chunk_idx in 0..n_chunks {
            let base = chunk_idx * UNSTRUCTURED_CHUNK;
            let chunk_len = (n - base).min(UNSTRUCTURED_CHUNK);
            if eval_active_unstructured_chunk(query, base, chunk_len, &mut candidates, &mut sink)
                .is_break()
            {
                break;
            }
        }

        Ok((0..n_regions).filter(|&r| active[r]).collect())
    }
}

/// Computes packed 2D `(active_region, ncells)` boolean (`0`/`1` `u8`) mask over 1D unstructured
/// coordinates (`drop=True` native fast-path), using R-tree active detection and subset evaluation
/// without allocating planes for empty regions.
pub fn mask_unstructured_3d_bool_active(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    opts: MaskOptions,
) -> Result<(Vec<usize>, Vec<u8>), CoreError> {
    let active = active_unstructured_bool_regions(regions, lon, lat, opts)?;
    if active.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let n = lon.len();
    let total = active
        .len()
        .checked_mul(n)
        .ok_or_else(|| CoreError::InvalidGrid("3D active bool mask size overflow".to_string()))?;
    let mut out = vec![0u8; total];
    mask_unstructured_3d_bool_planes_into(regions, lon, lat, opts, Some(&active), &mut out, false)?;
    Ok((active, out))
}
