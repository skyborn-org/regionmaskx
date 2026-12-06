//! 2D curvilinear (`8x8` tile fast-skip/fill) and 1D unstructured / HEALPix /
//! reduced-Gaussian point-in-polygon rasterization.

use rayon::prelude::*;

use crate::geometry::lon_wrap_shift_range;
use crate::scanline::{compute_region_ranks, point_in_part};
use crate::spatial::RegionSpatialIndex;
use crate::{BBox, CoreError, EdgeRule, MaskOptions, PreparedRegions};

const TILE_DIM: usize = 8;
const UNSTRUCTURED_CHUNK: usize = 32;
const PAR_CELL_THRESHOLD: usize = 4096;

#[derive(Default)]
struct PointScratch {
    candidates: Vec<u32>,
    ranked: Vec<(u32, u32)>,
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

/// Checks if a closed tile bbox lies strictly inside a simple
/// rectangle `part` under `opts.edge_rule` and `opts.wrap_lon`.
#[inline]
fn tile_inside_simple_rect(part_bbox: BBox, tile_bbox: BBox, opts: MaskOptions) -> bool {
    let lat_ok = match opts.edge_rule {
        EdgeRule::Regionmask => {
            tile_bbox.min_lat > part_bbox.min_lat && tile_bbox.max_lat <= part_bbox.max_lat
        }
        EdgeRule::Inclusive | EdgeRule::AllTouched => {
            tile_bbox.min_lat >= part_bbox.min_lat && tile_bbox.max_lat <= part_bbox.max_lat
        }
    };
    if !lat_ok {
        return false;
    }
    let shifts = lon_wrap_shift_range(
        part_bbox.min_lon,
        part_bbox.max_lon,
        tile_bbox.min_lon,
        tile_bbox.max_lon,
        opts.wrap_lon,
    );
    for k in shifts {
        let delta = (k as f64) * 360.0;
        let lo = part_bbox.min_lon + delta;
        let hi = part_bbox.max_lon + delta;
        let lon_ok = match opts.edge_rule {
            EdgeRule::Regionmask => tile_bbox.min_lon > lo && tile_bbox.max_lon <= hi,
            EdgeRule::Inclusive | EdgeRule::AllTouched => {
                tile_bbox.min_lon >= lo && tile_bbox.max_lon <= hi
            }
        };
        if lon_ok {
            return true;
        }
    }
    false
}

/// Rasterizes a 2D `i32` region-index mask over 2D curvilinear `(nlat, nlon)` coordinates
/// using `8x8` tile bounding-box fast-skip and interior rectangle fast-fill.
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
            let mut min_lon = f64::INFINITY;
            let mut max_lon = f64::NEG_INFINITY;
            let mut min_lat = f64::INFINITY;
            let mut max_lat = f64::NEG_INFINITY;
            let mut all_finite = true;
            let mut any_finite = false;

            for lr in 0..rows_in_strip {
                let g_row_base = (r0 + lr) * n_lon;
                for c in c0..c1 {
                    let px = lon[g_row_base + c];
                    let py = lat[g_row_base + c];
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
                    } else {
                        all_finite = false;
                    }
                }
            }

            if !any_finite {
                c0 = c1;
                continue;
            }

            if (max_lon - min_lon) > 180.0 && opts.wrap_lon {
                // Curvilinear tile straddles the antimeridian seam: query full latitude band.
                spatial.query_candidates_into(
                    -180.0,
                    min_lat,
                    180.0,
                    max_lat,
                    true,
                    &mut scratch.candidates,
                );
            } else {
                spatial.query_candidates_into(
                    min_lon,
                    min_lat,
                    max_lon,
                    max_lat,
                    opts.wrap_lon,
                    &mut scratch.candidates,
                );
            }

            if scratch.candidates.is_empty() {
                c0 = c1;
                continue;
            }

            // Fast-fill if a single simple axis-aligned rectangle encloses the entire 8x8 tile.
            if scratch.candidates.len() == 1 && all_finite && (max_lon - min_lon) <= 180.0 {
                let p = &spatial.parts()[scratch.candidates[0] as usize];
                if p.is_simple_rect
                    && tile_inside_simple_rect(
                        p.bbox,
                        BBox::new(min_lon, min_lat, max_lon, max_lat),
                        opts,
                    )
                {
                    let reg_i32 = p.region_idx as i32;
                    for lr in 0..rows_in_strip {
                        let out_base = lr * n_lon;
                        strip_out[out_base + c0..out_base + c1].fill(reg_i32);
                    }
                    c0 = c1;
                    continue;
                }
            }

            sort_candidates_by_rank(spatial, &ranks, scratch);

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

            c0 = c1;
        }
    };

    if opts.parallel && total >= PAR_CELL_THRESHOLD {
        out.par_chunks_mut(strip_elems)
            .enumerate()
            .for_each_init(PointScratch::default, |scratch, (strip_idx, strip_out)| {
                process_strip(strip_idx, strip_out, scratch);
            });
    } else {
        let mut scratch = PointScratch::default();
        for (strip_idx, strip_out) in out.chunks_mut(strip_elems).enumerate() {
            process_strip(strip_idx, strip_out, &mut scratch);
        }
    }

    Ok(out)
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
