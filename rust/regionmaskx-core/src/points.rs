//! High-speed station, trajectory, and swath point-in-region tagging with exact spherical
//! great-circle (and projected planar) coastal nearest-region boundary snapping.

use std::f64::consts::PI;

use rayon::prelude::*;

use crate::scanline::{compute_region_ranks, point_in_part};
use crate::spatial::RegionSpatialIndex;
use crate::{BBox, CoreError, MaskOptions, PreparedRegions};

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
fn chord_angle_rad(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    let chord_half = 0.5 * (dx * dx + dy * dy + dz * dz).sqrt();
    2.0 * chord_half.clamp(0.0, 1.0).asin()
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
fn bbox_lower_bound_spherical_km(lon: f64, lat: f64, bbox: BBox, wrap_lon: bool) -> f64 {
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
            let d = ((lon - center + 180.0).rem_euclid(360.0) - 180.0).abs();
            (d - half).clamp(0.0, 180.0)
        }
    } else if lon < bbox.min_lon {
        bbox.min_lon - lon
    } else if lon > bbox.max_lon {
        lon - bbox.max_lon
    } else {
        0.0
    };

    if min_dlat == 0.0 && min_dlon == 0.0 {
        return 0.0;
    }

    let sin_half_dlat = (0.5 * min_dlat * DEG2RAD).sin();
    let sin_half_dlon = (0.5 * min_dlon * DEG2RAD).sin();
    let c_lat = (lat * DEG2RAD).cos().max(0.0);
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

fn query_radius_candidates(
    spatial: &RegionSpatialIndex,
    px: f64,
    py: f64,
    radius: f64,
    planar_metric: bool,
    wrap_lon: bool,
    out: &mut Vec<u32>,
) {
    if !radius.is_finite() {
        out.clear();
        out.extend(0..spatial.parts().len() as u32);
        return;
    }
    if planar_metric {
        spatial.query_candidates_into(
            px - radius,
            py - radius,
            px + radius,
            py + radius,
            false,
            out,
        );
        return;
    }
    let dlat = (radius / 110.5).min(180.0);
    let min_lat = (py - dlat).max(-90.0);
    let max_lat = (py + dlat).min(90.0);
    let (min_lon, max_lon) = if py.abs() + dlat >= 89.5 {
        (-180.0, 180.0)
    } else {
        let cos_min = ((py.abs() + dlat) * DEG2RAD).cos().max(1e-3);
        let dlon = dlat / cos_min;
        if dlon >= 179.9 {
            (-180.0, 180.0)
        } else {
            (px - dlon, px + dlon)
        }
    };
    spatial.query_candidates_into(min_lon, min_lat, max_lon, max_lat, wrap_lon, out);
}

#[allow(clippy::too_many_arguments)]
fn find_nearest_boundary(
    spatial: &RegionSpatialIndex,
    px: f64,
    py: f64,
    nearest: bool,
    max_distance: Option<f64>,
    planar_metric: bool,
    wrap_lon: bool,
    candidates: &mut Vec<u32>,
) -> (i32, f64) {
    if let Some(limit) = max_distance {
        if limit == 0.0 {
            return (-1, f64::NAN);
        }
    }
    if !nearest && max_distance.is_none() {
        return (-1, f64::NAN);
    }

    let radii_geo = [50.0, 250.0, 1_000.0, 4_000.0, f64::INFINITY];
    let single_radius = [max_distance.unwrap_or(f64::INFINITY)];
    let schedule: &[f64] = if max_distance.is_some() {
        &single_radius
    } else if planar_metric {
        &[f64::INFINITY]
    } else {
        &radii_geo
    };

    let parts = spatial.parts();
    let mut best_dist = f64::INFINITY;
    let mut best_region: i32 = -1;

    for &radius in schedule {
        query_radius_candidates(spatial, px, py, radius, planar_metric, wrap_lon, candidates);
        if candidates.is_empty() {
            continue;
        }
        for &p_idx in candidates.iter() {
            let part = &parts[p_idx as usize];
            let lb = if planar_metric {
                bbox_lower_bound_planar(px, py, part.bbox)
            } else {
                bbox_lower_bound_spherical_km(px, py, part.bbox, wrap_lon)
            };
            let prune_limit = if let Some(lim) = max_distance {
                best_dist.min(lim)
            } else {
                best_dist
            };
            if lb > prune_limit + 1e-9 {
                continue;
            }

            let reg_idx = part.region_idx as i32;
            for e in spatial.part_edges(part) {
                let d = if planar_metric {
                    planar_point_to_segment_dist(px, py, e.x0, e.y0, e.x1, e.y1)
                } else {
                    spherical_point_to_segment_km(px, py, e.x0, e.y0, e.x1, e.y1)
                };
                if d < best_dist
                    || ((d - best_dist).abs() <= 1e-12
                        && (best_region < 0 || reg_idx < best_region))
                {
                    best_dist = d;
                    best_region = reg_idx;
                }
            }
        }
        if best_region >= 0 && best_dist <= radius {
            break;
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
struct PointNearestScratch {
    candidates: Vec<u32>,
    ranked: Vec<(u32, u32)>,
}

/// Evaluates point-in-region containment and optional nearest-boundary snapping for `(lons, lats)`.
///
/// Returns `(region_indices, distances)`:
/// - Points inside a region receive `(region_idx, 0.0)`.
/// - Points outside with snapping enabled receive `(nearest_region_idx, dist)` (in kilometers for
///   geographic spherical distance, or coordinate units when `planar_metric == true`).
/// - Unmatched or non-finite points receive `(-1, f64::NAN)`.
#[allow(clippy::too_many_arguments)]
pub fn mask_points_i32_with_distance(
    prepared: &PreparedRegions,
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
                      scratch: &mut PointNearestScratch| {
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
                    &mut scratch.candidates,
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
