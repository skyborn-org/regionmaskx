//! Pure-Rust native Gorski et al. (2005) HEALPix (`RING` & `NESTED`) coordinate mapping
//! and hierarchical nested-quadtree / ring-band masking and reduction plan builder.
//!
//! Zero external C or `healpy` dependencies; supports `nside = 2^zoom` up to `zoom = 29`
//! without allocating full-sky `lon`/`lat` coordinate arrays.

use std::f64::consts::PI;

use rayon::prelude::*;

use crate::geometry::lon_wrap_shift_range;
use crate::scanline::{compute_region_ranks, point_in_part};
use crate::spatial::{PreparedPart, RegionSpatialIndex};
use crate::unstructured::tile_strictly_inside_part;
use crate::{BBox, CoreError, MaskOptions, PoleMode, PreparedRegions};

/// Maximum supported HEALPix zoom level (`nside = 2^29`, `npix = 12 * 4^29 < 2^62`).
pub const MAX_ZOOM: u32 = 29;
/// Maximum supported HEALPix `nside` parameter (`2^29`).
pub const MAX_NSIDE: u64 = 1u64 << MAX_ZOOM;

const JRLL: [i64; 12] = [2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4];
const JPLL: [i64; 12] = [1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7];

const DEG2RAD: f64 = PI / 180.0;
const RAD2DEG: f64 = 180.0 / PI;
const PAR_HEALPIX_THRESHOLD: usize = 4096;
const SUBSET_CHUNK: usize = 64;
const RING_CHUNK: usize = 64;

#[inline]
pub(crate) fn validate_nside_pow2(nside: u64) -> Result<u32, CoreError> {
    if nside == 0 || !nside.is_power_of_two() || nside > MAX_NSIDE {
        return Err(CoreError::InvalidGrid(format!(
            "HEALPix nside ({nside}) must be a power of 2 in 1..={MAX_NSIDE} (zoom <= {MAX_ZOOM})"
        )));
    }
    Ok(nside.trailing_zeros())
}

#[inline]
pub(crate) fn validate_nside_any(nside: u64) -> Result<(), CoreError> {
    if nside == 0 || nside > MAX_NSIDE {
        return Err(CoreError::InvalidGrid(format!(
            "HEALPix nside ({nside}) must be in 1..={MAX_NSIDE}"
        )));
    }
    Ok(())
}

/// Returns total number of full-sky HEALPix pixels (`12 * nside^2`).
#[inline]
pub fn npix(nside: u64) -> Result<u64, CoreError> {
    validate_nside_any(nside)?;
    Ok(12 * nside * nside)
}

#[inline]
fn spread_bits_u32(v: u32) -> u64 {
    let mut x = v as u64;
    x = (x | (x << 16)) & 0x0000_ffff_0000_ffff;
    x = (x | (x << 8)) & 0x00ff_00ff_00ff_00ff;
    x = (x | (x << 4)) & 0x0f0f_0f0f_0f0f_0f0f;
    x = (x | (x << 2)) & 0x3333_3333_3333_3333;
    x = (x | (x << 1)) & 0x5555_5555_5555_5555;
    x
}

#[inline]
fn compact_bits_u64(v: u64) -> u32 {
    let mut x = v & 0x5555_5555_5555_5555;
    x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
    x = (x | (x >> 2)) & 0x0f0f_0f0f_0f0f_0f0f;
    x = (x | (x >> 4)) & 0x00ff_00ff_00ff_00ff;
    x = (x | (x >> 8)) & 0x0000_ffff_0000_ffff;
    x = (x | (x >> 16)) & 0x0000_0000_ffff_ffff;
    x as u32
}

#[inline]
fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let shift = (128 - n.leading_zeros()).div_ceil(2);
    let mut x = 1u128 << shift;
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

#[inline]
fn xyf_to_nest(nside: u64, ix: u32, iy: u32, face: u8) -> u64 {
    let face_area = nside * nside;
    (face as u64) * face_area + (spread_bits_u32(ix) | (spread_bits_u32(iy) << 1))
}

#[inline]
fn nest_to_xyf(nside: u64, ipix: u64) -> (u32, u32, u8) {
    let face_area = nside * nside;
    let face = (ipix / face_area) as u8;
    let rem = ipix % face_area;
    (compact_bits_u64(rem), compact_bits_u64(rem >> 1), face)
}

#[inline]
fn xyf_to_ring_params(nside: u64, ix: u32, iy: u32, face: u8) -> (i64, i64, i64, i64) {
    let ns = nside as i64;
    let f = face as usize;
    let jr = JRLL[f] * ns - (ix as i64) - (iy as i64) - 1;
    let (nr, kshift) = if jr < ns {
        (jr, 0)
    } else if jr <= 3 * ns {
        (ns, (jr - ns) & 1)
    } else {
        (4 * ns - jr, 0)
    };
    let mut jp = (JPLL[f] * nr + (ix as i64) - (iy as i64) + 1 + kshift) / 2;
    let nl4 = 4 * nr;
    if jp > nl4 {
        jp -= nl4;
    } else if jp < 1 {
        jp += nl4;
    }
    (jr, jp, nr, kshift)
}

#[inline]
fn xyf_to_ring(nside: u64, ix: u32, iy: u32, face: u8) -> u64 {
    let ns = nside as i64;
    let (jr, jp, nr, _) = xyf_to_ring_params(nside, ix, iy, face);
    if jr < ns {
        (2 * nr * (nr - 1) + jp - 1) as u64
    } else if jr <= 3 * ns {
        let ncap = 2 * ns * (ns - 1);
        (ncap + (jr - ns) * 4 * ns + jp - 1) as u64
    } else {
        let total = 12 * ns * ns;
        (total - 2 * nr * (nr + 1) + jp - 1) as u64
    }
}

#[inline]
fn ring_to_params(nside: u64, ipix: u64) -> (i64, i64, i64, i64) {
    let ns = nside as i64;
    let ncap = 2 * nside * (nside - 1);
    let total = 12 * nside * nside;
    if ipix < ncap {
        let m = (ipix / 2) as u128;
        let s = isqrt_u128(4 * m + 1);
        let jr = s.div_ceil(2) as i64;
        let ring_start = 2 * (jr as u64) * ((jr - 1) as u64);
        let jp = (ipix - ring_start) as i64 + 1;
        (jr, jp, jr, 0)
    } else if ipix < total - ncap {
        let ip = ipix - ncap;
        let row_stride = 4 * nside;
        let jr = ns + (ip / row_stride) as i64;
        let jp = (ip % row_stride) as i64 + 1;
        let kshift = (jr - ns) & 1;
        (jr, jp, ns, kshift)
    } else {
        let ip_from_end = total - ipix;
        let m = ((ip_from_end - 1) / 2) as u128;
        let s = isqrt_u128(4 * m + 1);
        let nr = s.div_ceil(2) as i64;
        let jr = 4 * ns - nr;
        let block = 2 * (nr as u64) * ((nr + 1) as u64);
        let jp = (block - ip_from_end) as i64 + 1;
        (jr, jp, nr, 0)
    }
}

#[inline]
fn ring_params_to_xyf(nside: u64, jr: i64, jp: i64, nr: i64, kshift: i64) -> (u32, u32, u8) {
    let ns = nside as i64;
    if jr < ns {
        let face = ((jp - 1) / nr) as u8;
        let ix = ns + jp - ((face as i64) + 1) * nr - 1;
        let iy = 2 * ns - jr - 1 - ix;
        (ix as u32, iy as u32, face)
    } else if jr <= 3 * ns {
        let j2 = 2 * jp - 1 - kshift;
        let p_idx = (j2 + jr - ns).div_euclid(2 * ns).rem_euclid(4);
        let m_idx = (j2 - jr + 3 * ns).div_euclid(2 * ns).rem_euclid(4);
        let ix = (j2 - jr + 3 * ns).rem_euclid(2 * ns) / 2;
        let iy = ns - 1 - (j2 + jr - ns).rem_euclid(2 * ns) / 2;
        let zone = (p_idx - m_idx).rem_euclid(4);
        let face = match zone {
            3 => p_idx as u8,
            0 => (4 + p_idx) as u8,
            _ => (8 + m_idx) as u8,
        };
        (ix as u32, iy as u32, face)
    } else {
        let face_in_cap = (jp - 1) / nr;
        let face = (8 + face_in_cap) as u8;
        let ix = jp - face_in_cap * nr - 1;
        let iy = nr - 1 - ix;
        (ix as u32, iy as u32, face)
    }
}

#[inline]
fn ring_params_to_z_phi(nside: u64, jr: i64, jp: i64, nr: i64, kshift: i64) -> (f64, f64) {
    let ns = nside as f64;
    if jr < nside as i64 {
        let jrf = jr as f64;
        let z = 1.0 - (jrf * jrf) / (3.0 * ns * ns);
        let phi = ((jp as f64) - 0.5) * (PI / (2.0 * (nr as f64)));
        (z, phi)
    } else if jr <= 3 * (nside as i64) {
        let z = ((2 * (nside as i64) - jr) as f64) * (2.0 / (3.0 * ns));
        let phi = ((jp as f64) - 0.5 * ((kshift + 1) as f64)) * (PI / (2.0 * (nr as f64)));
        (z, phi)
    } else {
        let nrf = nr as f64;
        let z = -1.0 + (nrf * nrf) / (3.0 * ns * ns);
        let phi = ((jp as f64) - 0.5) * (PI / (2.0 * nrf));
        (z, phi)
    }
}

#[inline]
fn z_phi_to_lonlat_deg(z: f64, phi: f64) -> (f64, f64) {
    let lat = z.clamp(-1.0, 1.0).asin() * RAD2DEG;
    let mut lon = (phi * RAD2DEG).rem_euclid(360.0);
    if lon >= 180.0 {
        lon -= 360.0;
    }
    if lon == -0.0 {
        lon = 0.0;
    }
    (lon, lat)
}

#[inline]
fn xyf_continuous_to_lonlat_unwrapped(xf: f64, yf: f64, face: u8) -> (f64, f64) {
    let f = face as usize;
    let jr = (JRLL[f] as f64) - xf - yf;
    let jpll = JPLL[f] as f64;
    let (z, phi) = if jr < 1.0 {
        let z = 1.0 - (jr * jr) / 3.0;
        let phi = if jr <= 0.0 {
            (PI / 4.0) * jpll
        } else {
            (PI / 4.0) * (jpll + (xf - yf) / jr)
        };
        (z, phi)
    } else if jr <= 3.0 {
        let z = (2.0 - jr) * (2.0 / 3.0);
        let phi = (PI / 4.0) * (jpll + xf - yf);
        (z, phi)
    } else {
        let nr = 4.0 - jr;
        let z = -1.0 + (nr * nr) / 3.0;
        let phi = if nr <= 0.0 {
            (PI / 4.0) * jpll
        } else {
            (PI / 4.0) * (jpll + (xf - yf) / nr)
        };
        (z, phi)
    };
    let lat = z.clamp(-1.0, 1.0).asin() * RAD2DEG;
    let lon = phi * RAD2DEG;
    (lon, lat)
}

#[inline]
fn normalize_lon_180(lon: f64) -> f64 {
    let mut x = lon.rem_euclid(360.0);
    if x >= 180.0 {
        x -= 360.0;
    }
    if x == -0.0 {
        0.0
    } else {
        x
    }
}

/// Converts a NESTED HEALPix pixel index (`nside = 2^zoom`, `zoom <= 29`) to `(lon_deg, lat_deg)`
/// with `lon_deg in [-180, 180)` and `lat_deg in [-90, 90]`.
#[inline]
pub fn pix2ang_nest(nside: u64, ipix: u64) -> Result<(f64, f64), CoreError> {
    validate_nside_pow2(nside)?;
    let total = 12 * nside * nside;
    if ipix >= total {
        return Err(CoreError::InvalidGrid(format!(
            "NESTED pixel id {ipix} out of range for nside {nside} (npix={total})"
        )));
    }
    let (ix, iy, face) = nest_to_xyf(nside, ipix);
    let (jr, jp, nr, kshift) = xyf_to_ring_params(nside, ix, iy, face);
    let (z, phi) = ring_params_to_z_phi(nside, jr, jp, nr, kshift);
    Ok(z_phi_to_lonlat_deg(z, phi))
}

/// Converts a RING HEALPix pixel index (`1 <= nside <= 2^29`) to `(lon_deg, lat_deg)`
/// with `lon_deg in [-180, 180)` and `lat_deg in [-90, 90]`.
#[inline]
pub fn pix2ang_ring(nside: u64, ipix: u64) -> Result<(f64, f64), CoreError> {
    validate_nside_any(nside)?;
    let total = 12 * nside * nside;
    if ipix >= total {
        return Err(CoreError::InvalidGrid(format!(
            "RING pixel id {ipix} out of range for nside {nside} (npix={total})"
        )));
    }
    let (jr, jp, nr, kshift) = ring_to_params(nside, ipix);
    let (z, phi) = ring_params_to_z_phi(nside, jr, jp, nr, kshift);
    Ok(z_phi_to_lonlat_deg(z, phi))
}

/// Converts a NESTED HEALPix pixel index to RING ordering (`nside = 2^zoom`, `zoom <= 29`).
#[inline]
pub fn nest2ring(nside: u64, ipix: u64) -> Result<u64, CoreError> {
    validate_nside_pow2(nside)?;
    let total = 12 * nside * nside;
    if ipix >= total {
        return Err(CoreError::InvalidGrid(format!(
            "NESTED pixel id {ipix} out of range for nside {nside} (npix={total})"
        )));
    }
    let (ix, iy, face) = nest_to_xyf(nside, ipix);
    Ok(xyf_to_ring(nside, ix, iy, face))
}

/// Converts a RING HEALPix pixel index to NESTED ordering (`nside = 2^zoom`, `zoom <= 29`).
#[inline]
pub fn ring2nest(nside: u64, ipix: u64) -> Result<u64, CoreError> {
    validate_nside_pow2(nside)?;
    let total = 12 * nside * nside;
    if ipix >= total {
        return Err(CoreError::InvalidGrid(format!(
            "RING pixel id {ipix} out of range for nside {nside} (npix={total})"
        )));
    }
    let (jr, jp, nr, kshift) = ring_to_params(nside, ipix);
    let (ix, iy, face) = ring_params_to_xyf(nside, jr, jp, nr, kshift);
    Ok(xyf_to_nest(nside, ix, iy, face))
}

#[inline]
fn xyf_corners_lonlat(nside: u64, ix: u32, iy: u32, face: u8) -> [(f64, f64); 4] {
    let inv = 1.0 / (nside as f64);
    let x0 = (ix as f64) * inv;
    let x1 = ((ix + 1) as f64) * inv;
    let y0 = (iy as f64) * inv;
    let y1 = ((iy + 1) as f64) * inv;
    let c0 = xyf_continuous_to_lonlat_unwrapped(x0, y0, face); // South
    let c1 = xyf_continuous_to_lonlat_unwrapped(x1, y0, face); // East
    let c2 = xyf_continuous_to_lonlat_unwrapped(x1, y1, face); // North
    let c3 = xyf_continuous_to_lonlat_unwrapped(x0, y1, face); // West
    [
        (normalize_lon_180(c0.0), c0.1),
        (normalize_lon_180(c1.0), c1.1),
        (normalize_lon_180(c2.0), c2.1),
        (normalize_lon_180(c3.0), c3.1),
    ]
}

/// Returns the 4 diamond corners `(South, East, North, West)` in `(lon_deg, lat_deg)` for a
/// NESTED HEALPix pixel.
pub fn pixel_corners_nest(nside: u64, ipix: u64) -> Result<[(f64, f64); 4], CoreError> {
    validate_nside_pow2(nside)?;
    let total = 12 * nside * nside;
    if ipix >= total {
        return Err(CoreError::InvalidGrid(format!(
            "NESTED pixel id {ipix} out of range for nside {nside} (npix={total})"
        )));
    }
    let (ix, iy, face) = nest_to_xyf(nside, ipix);
    Ok(xyf_corners_lonlat(nside, ix, iy, face))
}

/// Returns the 4 diamond corners `(South, East, North, West)` in `(lon_deg, lat_deg)` for a
/// RING HEALPix pixel.
pub fn pixel_corners_ring(nside: u64, ipix: u64) -> Result<[(f64, f64); 4], CoreError> {
    validate_nside_pow2(nside)?;
    let total = 12 * nside * nside;
    if ipix >= total {
        return Err(CoreError::InvalidGrid(format!(
            "RING pixel id {ipix} out of range for nside {nside} (npix={total})"
        )));
    }
    let (jr, jp, nr, kshift) = ring_to_params(nside, ipix);
    let (ix, iy, face) = ring_params_to_xyf(nside, jr, jp, nr, kshift);
    Ok(xyf_corners_lonlat(nside, ix, iy, face))
}

#[inline]
fn great_circle_deg(lon1: f64, lat1: f64, lon2: f64, lat2: f64) -> f64 {
    let p1 = lat1 * DEG2RAD;
    let p2 = lat2 * DEG2RAD;
    let dp = p2 - p1;
    let dl = (lon2 - lon1) * DEG2RAD;
    let s1 = (0.5 * dp).sin();
    let s2 = (0.5 * dl).sin();
    let a = (s1 * s1 + p1.cos() * p2.cos() * s2 * s2).clamp(0.0, 1.0);
    2.0 * a.sqrt().asin() * RAD2DEG
}

/// Returns a conservative upper bound on the angular center-to-corner radius (in degrees)
/// of any HEALPix pixel at resolution `nside`.
pub fn max_pixel_radius_deg(nside: u64) -> Result<f64, CoreError> {
    validate_nside_any(nside)?;
    let ns_u32 = (nside - 1) as u32;
    let samples = [
        (ns_u32, ns_u32, 0u8), // Polar cap tip
        (0u32, 0u32, 0u8),     // Polar/equatorial transition
        (0u32, 0u32, 4u8),     // Equatorial diamond
    ];
    let mut max_r = 0.0_f64;
    for (ix, iy, face) in samples {
        let (jr, jp, nr, kshift) = xyf_to_ring_params(nside, ix, iy, face);
        let (z, phi) = ring_params_to_z_phi(nside, jr, jp, nr, kshift);
        let (clon, clat) = z_phi_to_lonlat_deg(z, phi);
        for &(vlon, vlat) in &xyf_corners_lonlat(nside, ix, iy, face) {
            let d = great_circle_deg(clon, clat, vlon, vlat);
            if d > max_r {
                max_r = d;
            }
        }
    }
    Ok(max_r * 1.001)
}

/// Computes explicit `(lon_deg, lat_deg)` pixel centers for either full-sky HEALPix or an
/// arbitrary `cell_ids` subset.
pub fn healpix_centers(
    nside: u64,
    nest: bool,
    cell_ids: Option<&[u64]>,
) -> Result<(Vec<f64>, Vec<f64>), CoreError> {
    if nest {
        validate_nside_pow2(nside)?;
    } else {
        validate_nside_any(nside)?;
    }
    let total = 12 * nside * nside;
    if let Some(ids) = cell_ids {
        let mut lons = Vec::with_capacity(ids.len());
        let mut lats = Vec::with_capacity(ids.len());
        for &id in ids {
            let (x, y) = if nest {
                pix2ang_nest(nside, id)?
            } else {
                pix2ang_ring(nside, id)?
            };
            lons.push(x);
            lats.push(y);
        }
        Ok((lons, lats))
    } else {
        let n = usize::try_from(total).map_err(|_| {
            CoreError::InvalidGrid(format!(
                "full-sky pixel count ({total}) exceeds addressable memory"
            ))
        })?;
        let mut lons = Vec::with_capacity(n);
        let mut lats = Vec::with_capacity(n);
        for id in 0..total {
            let (x, y) = if nest {
                pix2ang_nest(nside, id)?
            } else {
                pix2ang_ring(nside, id)?
            };
            lons.push(x);
            lats.push(y);
        }
        Ok((lons, lats))
    }
}

#[derive(Clone, Copy)]
struct HealpixTileBox {
    bbox: BBox,
    touches_pole: bool,
    norm_bbox_no_wrap: Option<BBox>,
}

impl HealpixTileBox {
    #[inline]
    fn compute(face: u8, ix_t: u32, iy_t: u32, nside_t: u64) -> Self {
        let inv = 1.0 / (nside_t as f64);
        let x0 = (ix_t as f64) * inv;
        let x1 = ((ix_t + 1) as f64) * inv;
        let y0 = (iy_t as f64) * inv;
        let y1 = ((iy_t + 1) as f64) * inv;

        let max_idx = (nside_t - 1) as u32;
        let touches_north = face < 4 && ix_t == max_idx && iy_t == max_idx;
        let touches_south = face >= 8 && ix_t == 0 && iy_t == 0;
        let touches_pole = touches_north || touches_south;

        let c_s = xyf_continuous_to_lonlat_unwrapped(x0, y0, face);
        let c_e = xyf_continuous_to_lonlat_unwrapped(x1, y0, face);
        let c_n = xyf_continuous_to_lonlat_unwrapped(x1, y1, face);
        let c_w = xyf_continuous_to_lonlat_unwrapped(x0, y1, face);

        let min_lat = if touches_south { -90.0 } else { c_s.1 };
        let max_lat = if touches_north { 90.0 } else { c_n.1 };

        let (min_lon, max_lon) = if touches_pole {
            let jpll = JPLL[face as usize] as f64;
            ((jpll - 1.0) * 45.0, (jpll + 1.0) * 45.0)
        } else {
            let lo = c_s.0.min(c_e.0).min(c_n.0).min(c_w.0);
            let hi = c_s.0.max(c_e.0).max(c_n.0).max(c_w.0);
            (lo, hi)
        };

        let norm_bbox_no_wrap = if touches_pole {
            None
        } else if min_lon >= -180.0 && max_lon < 180.0 {
            Some(BBox::new(min_lon, min_lat, max_lon, max_lat))
        } else if min_lon >= 180.0 && max_lon < 540.0 {
            Some(BBox::new(
                min_lon - 360.0,
                min_lat,
                max_lon - 360.0,
                max_lat,
            ))
        } else {
            None
        };

        Self {
            bbox: BBox::new(min_lon, min_lat, max_lon, max_lat),
            touches_pole,
            norm_bbox_no_wrap,
        }
    }

    #[inline]
    fn intersects_part(&self, part: &PreparedPart) -> bool {
        if self.bbox.max_lat < part.bbox.min_lat || self.bbox.min_lat > part.bbox.max_lat {
            return false;
        }
        if part.pole_mode != PoleMode::None {
            return true;
        }
        !lon_wrap_shift_range(
            part.bbox.min_lon,
            part.bbox.max_lon,
            self.bbox.min_lon,
            self.bbox.max_lon,
            true,
        )
        .is_empty()
    }

    #[inline]
    fn strictly_inside_part(
        &self,
        spatial: &RegionSpatialIndex,
        part: &PreparedPart,
        opts: MaskOptions,
    ) -> bool {
        if self.touches_pole {
            return false;
        }
        if opts.wrap_lon {
            tile_strictly_inside_part(spatial, part, self.bbox, opts)
        } else if let Some(nb) = self.norm_bbox_no_wrap {
            tile_strictly_inside_part(spatial, part, nb, opts)
        } else {
            false
        }
    }
}

#[inline]
fn eval_leaf_i32(
    spatial: &RegionSpatialIndex,
    ranked_parts: &[(u32, u32)],
    nside: u64,
    ipix_start: u64,
    out: &mut [i32],
    opts: MaskOptions,
) {
    let parts = spatial.parts();
    for (offset, dst) in out.iter_mut().enumerate() {
        let ipix = ipix_start + (offset as u64);
        let (ix, iy, face) = nest_to_xyf(nside, ipix);
        let (jr, jp, nr, kshift) = xyf_to_ring_params(nside, ix, iy, face);
        let (z, phi) = ring_params_to_z_phi(nside, jr, jp, nr, kshift);
        let (px, py) = z_phi_to_lonlat_deg(z, phi);
        let mut hit = -1i32;
        for &(_, p_idx) in ranked_parts {
            let part = &parts[p_idx as usize];
            if point_in_part(spatial, part, px, py, opts) {
                hit = part.region_idx as i32;
                break;
            }
        }
        *dst = hit;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "recursive HEALPix NEST i32 descent carries spatial index, candidate stack, cell coordinates, and output slice on the hot path"
)]
fn descend_nest_i32(
    spatial: &RegionSpatialIndex,
    ranked_stack: &mut Vec<(u32, u32)>,
    parent_start: usize,
    parent_end: usize,
    target_nside: u64,
    target_zoom: u32,
    tile_zoom: u32,
    face: u8,
    ix_t: u32,
    iy_t: u32,
    ipix_start: u64,
    out: &mut [i32],
    opts: MaskOptions,
) {
    if out.is_empty() {
        return;
    }
    let nside_t = 1u64 << tile_zoom;
    let tile = HealpixTileBox::compute(face, ix_t, iy_t, nside_t);
    let parts = spatial.parts();

    let local_start = ranked_stack.len();
    for idx in parent_start..parent_end {
        let item = ranked_stack[idx];
        if tile.intersects_part(&parts[item.1 as usize]) {
            ranked_stack.push(item);
        }
    }
    let local_end = ranked_stack.len();
    if local_start == local_end {
        out.fill(-1);
        return;
    }

    let winning = &parts[ranked_stack[local_start].1 as usize];
    if tile.strictly_inside_part(spatial, winning, opts) {
        out.fill(winning.region_idx as i32);
        ranked_stack.truncate(local_start);
        return;
    }

    if tile_zoom >= target_zoom || out.len() <= 4 {
        eval_leaf_i32(
            spatial,
            &ranked_stack[local_start..local_end],
            target_nside,
            ipix_start,
            out,
            opts,
        );
        ranked_stack.truncate(local_start);
        return;
    }

    let quarter = out.len() / 4;
    let next_zoom = tile_zoom + 1;
    let children = [
        (ix_t * 2, iy_t * 2),
        (ix_t * 2 + 1, iy_t * 2),
        (ix_t * 2, iy_t * 2 + 1),
        (ix_t * 2 + 1, iy_t * 2 + 1),
    ];
    for (c_idx, (cx, cy)) in children.into_iter().enumerate() {
        let c_start = c_idx * quarter;
        descend_nest_i32(
            spatial,
            ranked_stack,
            local_start,
            local_end,
            target_nside,
            target_zoom,
            next_zoom,
            face,
            cx,
            cy,
            ipix_start + (c_start as u64),
            &mut out[c_start..c_start + quarter],
            opts,
        );
    }
    ranked_stack.truncate(local_start);
}

#[expect(
    clippy::too_many_arguments,
    reason = "recursive HEALPix NEST 3D region descent carries part range, subdivision state, options, and region output plane"
)]
fn descend_nest_3d_region(
    spatial: &RegionSpatialIndex,
    p_start: usize,
    p_end: usize,
    target_nside: u64,
    target_zoom: u32,
    tile_zoom: u32,
    face: u8,
    ix_t: u32,
    iy_t: u32,
    ipix_start: u64,
    out: &mut [u8],
    opts: MaskOptions,
) {
    if out.is_empty() {
        return;
    }
    let nside_t = 1u64 << tile_zoom;
    let tile = HealpixTileBox::compute(face, ix_t, iy_t, nside_t);
    let parts = spatial.parts();

    let mut any_hit = false;
    for part in &parts[p_start..p_end] {
        if tile.intersects_part(part) {
            any_hit = true;
            if tile.strictly_inside_part(spatial, part, opts) {
                out.fill(1);
                return;
            }
        }
    }
    if !any_hit {
        return;
    }

    if tile_zoom >= target_zoom || out.len() <= 4 {
        for (offset, dst) in out.iter_mut().enumerate() {
            let ipix = ipix_start + (offset as u64);
            let (ix, iy, f) = nest_to_xyf(target_nside, ipix);
            let (jr, jp, nr, kshift) = xyf_to_ring_params(target_nside, ix, iy, f);
            let (z, phi) = ring_params_to_z_phi(target_nside, jr, jp, nr, kshift);
            let (px, py) = z_phi_to_lonlat_deg(z, phi);
            for part in &parts[p_start..p_end] {
                if point_in_part(spatial, part, px, py, opts) {
                    *dst = 1;
                    break;
                }
            }
        }
        return;
    }

    let quarter = out.len() / 4;
    let next_zoom = tile_zoom + 1;
    let children = [
        (ix_t * 2, iy_t * 2),
        (ix_t * 2 + 1, iy_t * 2),
        (ix_t * 2, iy_t * 2 + 1),
        (ix_t * 2 + 1, iy_t * 2 + 1),
    ];
    for (c_idx, (cx, cy)) in children.into_iter().enumerate() {
        let c_start = c_idx * quarter;
        descend_nest_3d_region(
            spatial,
            p_start,
            p_end,
            target_nside,
            target_zoom,
            next_zoom,
            face,
            cx,
            cy,
            ipix_start + (c_start as u64),
            &mut out[c_start..c_start + quarter],
            opts,
        );
    }
}

#[inline]
fn ring_range_and_lat(nside: u64, jr: i64) -> (usize, usize, f64, i64, i64) {
    let ns = nside as i64;
    let ncap = 2 * nside * (nside - 1);
    let total = 12 * nside * nside;
    let (start, nr, kshift) = if jr < ns {
        let s = (2 * jr * (jr - 1)) as usize;
        (s, jr, 0)
    } else if jr <= 3 * ns {
        let s = (ncap + ((jr - ns) as u64) * 4 * nside) as usize;
        (s, ns, (jr - ns) & 1)
    } else {
        let nr = 4 * ns - jr;
        let s = (total - 2 * (nr as u64) * ((nr + 1) as u64)) as usize;
        (s, nr, 0)
    };
    let n_ring = (4 * nr) as usize;
    let (z, _) = ring_params_to_z_phi(nside, jr, 1, nr, kshift);
    let lat = z.clamp(-1.0, 1.0).asin() * RAD2DEG;
    (start, n_ring, lat, nr, kshift)
}

#[inline]
fn ring_pixel_lon(jp_1based: i64, nr: i64, kshift: i64) -> f64 {
    let phi = ((jp_1based as f64) - 0.5 * ((kshift + 1) as f64)) * (PI / (2.0 * (nr as f64)));
    normalize_lon_180(phi * RAD2DEG)
}

#[inline]
fn chunk_lon_bounds(j0: usize, j1: usize, nr: i64, kshift: i64) -> (f64, f64, bool) {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    for j in j0..j1 {
        let x = ring_pixel_lon((j as i64) + 1, nr, kshift);
        if x < min_x {
            min_x = x;
        }
        if x > max_x {
            max_x = x;
        }
    }
    let straddles = (max_x - min_x) > 180.0;
    (min_x, max_x, straddles)
}

#[expect(
    clippy::too_many_arguments,
    reason = "HEALPix RING i32 row evaluator passes spatial index, ranks, ring geometry, options, and output slice"
)]
fn eval_ring_row_i32(
    spatial: &RegionSpatialIndex,
    ranks: &[u32],
    nside: u64,
    jr: i64,
    ring_out: &mut [i32],
    opts: MaskOptions,
    candidates: &mut Vec<u32>,
    ranked: &mut Vec<(u32, u32)>,
) {
    let (_, n_ring, lat, nr, kshift) = ring_range_and_lat(nside, jr);
    debug_assert_eq!(ring_out.len(), n_ring);

    spatial.query_candidates_into(-180.0, lat, 180.0, lat, true, candidates);
    if candidates.is_empty() {
        ring_out.fill(-1);
        return;
    }

    let parts = spatial.parts();
    ranked.clear();
    for &p_idx in candidates.iter() {
        let part = &parts[p_idx as usize];
        if lat >= part.bbox.min_lat && lat <= part.bbox.max_lat {
            ranked.push((ranks[part.region_idx as usize], p_idx));
        }
    }
    if ranked.is_empty() {
        ring_out.fill(-1);
        return;
    }
    ranked.sort_unstable();

    let mut chunk_ranked: Vec<(u32, u32)> = Vec::new();
    let mut j0 = 0usize;
    while j0 < n_ring {
        let j1 = (j0 + RING_CHUNK).min(n_ring);
        let (c_min_x, c_max_x, straddles) = chunk_lon_bounds(j0, j1, nr, kshift);

        chunk_ranked.clear();
        for &(r, p_idx) in ranked.iter() {
            let part = &parts[p_idx as usize];
            let hits_lon = if part.pole_mode != PoleMode::None || straddles {
                true
            } else {
                !lon_wrap_shift_range(part.bbox.min_lon, part.bbox.max_lon, c_min_x, c_max_x, true)
                    .is_empty()
            };
            if hits_lon {
                chunk_ranked.push((r, p_idx));
            }
        }

        if chunk_ranked.is_empty() {
            ring_out[j0..j1].fill(-1);
        } else {
            let winning = &parts[chunk_ranked[0].1 as usize];
            let can_fast_fill = !straddles
                && winning.pole_mode == PoleMode::None
                && (opts.wrap_lon || (c_min_x >= -180.0 && c_max_x < 180.0));
            let fast_filled = if can_fast_fill {
                let c_bbox = BBox::new(c_min_x, lat, c_max_x, lat);
                if tile_strictly_inside_part(spatial, winning, c_bbox, opts) {
                    ring_out[j0..j1].fill(winning.region_idx as i32);
                    true
                } else {
                    false
                }
            } else {
                false
            };

            if !fast_filled {
                for (j, dst) in ring_out.iter_mut().enumerate().take(j1).skip(j0) {
                    let px = ring_pixel_lon((j as i64) + 1, nr, kshift);
                    let mut hit = -1i32;
                    for &(_, p_idx) in &chunk_ranked {
                        let part = &parts[p_idx as usize];
                        if point_in_part(spatial, part, px, lat, opts) {
                            hit = part.region_idx as i32;
                            break;
                        }
                    }
                    *dst = hit;
                }
            }
        }

        j0 = j1;
    }
}

fn eval_ring_row_3d_region(
    spatial: &RegionSpatialIndex,
    p_start: usize,
    p_end: usize,
    nside: u64,
    jr: i64,
    ring_out: &mut [u8],
    opts: MaskOptions,
) {
    let (_, n_ring, lat, nr, kshift) = ring_range_and_lat(nside, jr);
    let parts = spatial.parts();
    let any_lat = (p_start..p_end).any(|p_idx| {
        let p = &parts[p_idx];
        lat >= p.bbox.min_lat && lat <= p.bbox.max_lat
    });
    if !any_lat {
        return;
    }

    let mut j0 = 0usize;
    while j0 < n_ring {
        let j1 = (j0 + RING_CHUNK).min(n_ring);
        let (c_min_x, c_max_x, straddles) = chunk_lon_bounds(j0, j1, nr, kshift);

        let mut fast_filled = false;
        let mut any_chunk = false;
        for part in &parts[p_start..p_end] {
            if lat < part.bbox.min_lat || lat > part.bbox.max_lat {
                continue;
            }
            let hits_lon = if part.pole_mode != PoleMode::None || straddles {
                true
            } else {
                !lon_wrap_shift_range(part.bbox.min_lon, part.bbox.max_lon, c_min_x, c_max_x, true)
                    .is_empty()
            };
            if !hits_lon {
                continue;
            }
            any_chunk = true;
            if !straddles
                && part.pole_mode == PoleMode::None
                && (opts.wrap_lon || (c_min_x >= -180.0 && c_max_x < 180.0))
                && tile_strictly_inside_part(
                    spatial,
                    part,
                    BBox::new(c_min_x, lat, c_max_x, lat),
                    opts,
                )
            {
                ring_out[j0..j1].fill(1);
                fast_filled = true;
                break;
            }
        }

        if any_chunk && !fast_filled {
            for (j, dst) in ring_out.iter_mut().enumerate().take(j1).skip(j0) {
                let px = ring_pixel_lon((j as i64) + 1, nr, kshift);
                for part in &parts[p_start..p_end] {
                    if point_in_part(spatial, part, px, lat, opts) {
                        *dst = 1;
                        break;
                    }
                }
            }
        }

        j0 = j1;
    }
}

pub(crate) fn validate_cell_ids(nside: u64, cell_ids: &[u64]) -> Result<u64, CoreError> {
    let total = 12 * nside * nside;
    for &id in cell_ids {
        if id >= total {
            return Err(CoreError::InvalidGrid(format!(
                "HEALPix cell_id {id} out of range for nside {nside} (npix={total})"
            )));
        }
    }
    Ok(total)
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "HEALPix subset chunk evaluator passes spatial index, ranks, pixel indices, ordering flags, and output slice"
)]
fn eval_subset_chunk_i32(
    spatial: &RegionSpatialIndex,
    ranks: &[u32],
    nside: u64,
    nest: bool,
    ids_chunk: &[u64],
    out_chunk: &mut [i32],
    opts: MaskOptions,
    candidates: &mut Vec<u32>,
    ranked: &mut Vec<(u32, u32)>,
) {
    let mut coords = [(0.0_f64, 0.0_f64); SUBSET_CHUNK];
    let mut min_lon = f64::INFINITY;
    let mut max_lon = f64::NEG_INFINITY;
    let mut min_lat = f64::INFINITY;
    let mut max_lat = f64::NEG_INFINITY;
    for (k, &id) in ids_chunk.iter().enumerate() {
        let (px, py) = if nest {
            let (ix, iy, face) = nest_to_xyf(nside, id);
            let (jr, jp, nr, kshift) = xyf_to_ring_params(nside, ix, iy, face);
            let (z, phi) = ring_params_to_z_phi(nside, jr, jp, nr, kshift);
            z_phi_to_lonlat_deg(z, phi)
        } else {
            let (jr, jp, nr, kshift) = ring_to_params(nside, id);
            let (z, phi) = ring_params_to_z_phi(nside, jr, jp, nr, kshift);
            z_phi_to_lonlat_deg(z, phi)
        };
        coords[k] = (px, py);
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

    let parts = spatial.parts();
    if (max_lon - min_lon) <= 45.0 && (max_lat - min_lat) <= 45.0 {
        spatial.query_candidates_into(
            min_lon,
            min_lat,
            max_lon,
            max_lat,
            opts.wrap_lon,
            candidates,
        );
        if candidates.is_empty() {
            out_chunk.fill(-1);
            return;
        }
        ranked.clear();
        for &p_idx in candidates.iter() {
            let reg_idx = parts[p_idx as usize].region_idx as usize;
            ranked.push((ranks[reg_idx], p_idx));
        }
        ranked.sort_unstable();
        for (k, dst) in out_chunk.iter_mut().enumerate() {
            let (px, py) = coords[k];
            let mut hit = -1i32;
            for &(_, p_idx) in ranked.iter() {
                let part = &parts[p_idx as usize];
                if point_in_part(spatial, part, px, py, opts) {
                    hit = part.region_idx as i32;
                    break;
                }
            }
            *dst = hit;
        }
    } else {
        for (k, dst) in out_chunk.iter_mut().enumerate() {
            let (px, py) = coords[k];
            spatial.query_candidates_into(px, py, px, py, opts.wrap_lon, candidates);
            if candidates.is_empty() {
                *dst = -1;
                continue;
            }
            ranked.clear();
            for &p_idx in candidates.iter() {
                let reg_idx = parts[p_idx as usize].region_idx as usize;
                ranked.push((ranks[reg_idx], p_idx));
            }
            ranked.sort_unstable();
            let mut hit = -1i32;
            for &(_, p_idx) in ranked.iter() {
                let part = &parts[p_idx as usize];
                if point_in_part(spatial, part, px, py, opts) {
                    hit = part.region_idx as i32;
                    break;
                }
            }
            *dst = hit;
        }
    }
}

/// Computes a 1D `i32` region-index mask (`-1` outside all regions) over HEALPix pixels
/// without allocating full-sky `lon`/`lat` coordinate arrays.
pub fn mask_healpix_i32(
    regions: &PreparedRegions,
    nside: u64,
    nest: bool,
    cell_ids: Option<&[u64]>,
    opts: MaskOptions,
) -> Result<Vec<i32>, CoreError> {
    let n_cells = match cell_ids {
        Some(ids) => {
            if nest {
                validate_nside_pow2(nside)?;
            } else {
                validate_nside_any(nside)?;
            }
            validate_cell_ids(nside, ids)?;
            ids.len()
        }
        None => {
            if nest {
                validate_nside_pow2(nside)?;
            } else {
                validate_nside_any(nside)?;
            }
            let total = 12 * nside * nside;
            usize::try_from(total).map_err(|_| {
                CoreError::InvalidGrid(format!(
                    "full-sky HEALPix pixel count ({total}) exceeds addressable memory"
                ))
            })?
        }
    };
    let mut out = vec![-1i32; n_cells];
    mask_healpix_i32_into(regions, nside, nest, cell_ids, opts, &mut out)?;
    Ok(out)
}

/// Computes a 1D `i32` HEALPix region-index mask directly into caller-allocated `out`.
pub fn mask_healpix_i32_into(
    regions: &PreparedRegions,
    nside: u64,
    nest: bool,
    cell_ids: Option<&[u64]>,
    opts: MaskOptions,
    out: &mut [i32],
) -> Result<(), CoreError> {
    let target_zoom = if nest {
        validate_nside_pow2(nside)?
    } else {
        validate_nside_any(nside)?;
        0
    };

    if let Some(ids) = cell_ids {
        validate_cell_ids(nside, ids)?;
        if out.len() != ids.len() {
            return Err(CoreError::InvalidGrid(format!(
                "output slice length ({}) does not match cell_ids length ({})",
                out.len(),
                ids.len()
            )));
        }
        if ids.is_empty() || regions.is_empty() {
            out.fill(-1);
            return Ok(());
        }
        let spatial = regions.spatial_index();
        let ranks = compute_region_ranks(regions, opts);
        if opts.parallel && ids.len() >= PAR_HEALPIX_THRESHOLD {
            out.par_chunks_mut(SUBSET_CHUNK)
                .zip(ids.par_chunks(SUBSET_CHUNK))
                .for_each_init(
                    || (Vec::<u32>::new(), Vec::<(u32, u32)>::new()),
                    |(candidates, ranked), (out_chunk, id_chunk)| {
                        eval_subset_chunk_i32(
                            spatial, &ranks, nside, nest, id_chunk, out_chunk, opts, candidates,
                            ranked,
                        );
                    },
                );
        } else {
            let mut candidates = Vec::new();
            let mut ranked = Vec::new();
            for (out_chunk, id_chunk) in out.chunks_mut(SUBSET_CHUNK).zip(ids.chunks(SUBSET_CHUNK))
            {
                eval_subset_chunk_i32(
                    spatial,
                    &ranks,
                    nside,
                    nest,
                    id_chunk,
                    out_chunk,
                    opts,
                    &mut candidates,
                    &mut ranked,
                );
            }
        }
        return Ok(());
    }

    let total = 12 * nside * nside;
    let n_cells = usize::try_from(total).map_err(|_| {
        CoreError::InvalidGrid(format!(
            "full-sky HEALPix pixel count ({total}) exceeds addressable memory"
        ))
    })?;
    if out.len() != n_cells {
        return Err(CoreError::InvalidGrid(format!(
            "output slice length ({}) does not match full-sky npix ({n_cells})",
            out.len()
        )));
    }
    if regions.is_empty() || n_cells == 0 {
        out.fill(-1);
        return Ok(());
    }

    let spatial = regions.spatial_index();
    let ranks = compute_region_ranks(regions, opts);

    if nest {
        let root_zoom = target_zoom.min(3);
        let root_nside = 1u64 << root_zoom;
        let rem_zoom = target_zoom - root_zoom;
        let tile_len = 1usize << (2 * rem_zoom);
        let parts = spatial.parts();

        let eval_root_tile = |tile_idx: usize,
                              tile_out: &mut [i32],
                              candidates: &mut Vec<u32>,
                              ranked_stack: &mut Vec<(u32, u32)>| {
            let face = (tile_idx / ((root_nside * root_nside) as usize)) as u8;
            let in_face = (tile_idx as u64) % (root_nside * root_nside);
            let ix_t = compact_bits_u64(in_face);
            let iy_t = compact_bits_u64(in_face >> 1);
            let root_tile = HealpixTileBox::compute(face, ix_t, iy_t, root_nside);

            spatial.query_candidates_into(
                root_tile.bbox.min_lon,
                root_tile.bbox.min_lat,
                root_tile.bbox.max_lon,
                root_tile.bbox.max_lat,
                true,
                candidates,
            );
            if candidates.is_empty() {
                tile_out.fill(-1);
                return;
            }
            ranked_stack.clear();
            for &p_idx in candidates.iter() {
                ranked_stack.push((ranks[parts[p_idx as usize].region_idx as usize], p_idx));
            }
            ranked_stack.sort_unstable();
            let root_end = ranked_stack.len();

            let ipix_start = (tile_idx as u64) * (tile_len as u64);
            descend_nest_i32(
                spatial,
                ranked_stack,
                0,
                root_end,
                nside,
                target_zoom,
                root_zoom,
                face,
                ix_t,
                iy_t,
                ipix_start,
                tile_out,
                opts,
            );
        };

        if opts.parallel && n_cells >= PAR_HEALPIX_THRESHOLD {
            out.par_chunks_exact_mut(tile_len)
                .enumerate()
                .for_each_init(
                    || (Vec::<u32>::new(), Vec::<(u32, u32)>::new()),
                    |(candidates, ranked_stack), (tile_idx, tile_out)| {
                        eval_root_tile(tile_idx, tile_out, candidates, ranked_stack);
                    },
                );
        } else {
            let mut candidates = Vec::new();
            let mut ranked_stack = Vec::new();
            for (tile_idx, tile_out) in out.chunks_exact_mut(tile_len).enumerate() {
                eval_root_tile(tile_idx, tile_out, &mut candidates, &mut ranked_stack);
            }
        }
    } else {
        let n_rings = (4 * nside - 1) as usize;
        if opts.parallel && n_cells >= PAR_HEALPIX_THRESHOLD {
            let mut ring_slices: Vec<(i64, &mut [i32])> = Vec::with_capacity(n_rings);
            let mut rest = out;
            for r in 1..=n_rings {
                let jr = r as i64;
                let (_, n_ring, _, _, _) = ring_range_and_lat(nside, jr);
                let (head, tail) = rest.split_at_mut(n_ring);
                ring_slices.push((jr, head));
                rest = tail;
            }
            ring_slices.into_par_iter().for_each_init(
                || (Vec::<u32>::new(), Vec::<(u32, u32)>::new()),
                |(candidates, ranked), (jr, ring_out)| {
                    eval_ring_row_i32(
                        spatial, &ranks, nside, jr, ring_out, opts, candidates, ranked,
                    );
                },
            );
        } else {
            let mut candidates = Vec::new();
            let mut ranked = Vec::new();
            let mut offset = 0usize;
            for r in 1..=n_rings {
                let jr = r as i64;
                let (_, n_ring, _, _, _) = ring_range_and_lat(nside, jr);
                eval_ring_row_i32(
                    spatial,
                    &ranks,
                    nside,
                    jr,
                    &mut out[offset..offset + n_ring],
                    opts,
                    &mut candidates,
                    &mut ranked,
                );
                offset += n_ring;
            }
        }
    }

    Ok(())
}

/// Computes a dense 2D `(region, n_cells)` boolean (`0`/`1` `u8`) mask over HEALPix pixels,
/// preserving all overlapping regions without allocating `lon`/`lat` coordinate arrays.
pub fn mask_healpix_3d_bool(
    regions: &PreparedRegions,
    nside: u64,
    nest: bool,
    cell_ids: Option<&[u64]>,
    opts: MaskOptions,
) -> Result<Vec<u8>, CoreError> {
    let n_cells = match cell_ids {
        Some(ids) => {
            if nest {
                validate_nside_pow2(nside)?;
            } else {
                validate_nside_any(nside)?;
            }
            validate_cell_ids(nside, ids)?;
            ids.len()
        }
        None => {
            if nest {
                validate_nside_pow2(nside)?;
            } else {
                validate_nside_any(nside)?;
            }
            let total = 12 * nside * nside;
            usize::try_from(total).map_err(|_| {
                CoreError::InvalidGrid(format!(
                    "full-sky HEALPix pixel count ({total}) exceeds addressable memory"
                ))
            })?
        }
    };
    let total = regions
        .len()
        .checked_mul(n_cells)
        .ok_or_else(|| CoreError::InvalidGrid("HEALPix 3D bool mask size overflow".to_string()))?;
    let mut out = vec![0u8; total];
    mask_healpix_3d_bool_into(regions, nside, nest, cell_ids, opts, &mut out)?;
    Ok(out)
}

/// Computes a dense 2D `(region, n_cells)` boolean (`0`/`1` `u8`) mask over HEALPix pixels
/// directly into caller-allocated `out`, preserving all overlapping regions.
pub fn mask_healpix_3d_bool_into(
    regions: &PreparedRegions,
    nside: u64,
    nest: bool,
    cell_ids: Option<&[u64]>,
    opts: MaskOptions,
    out: &mut [u8],
) -> Result<(), CoreError> {
    mask_healpix_3d_bool_planes_into(regions, nside, nest, cell_ids, opts, None, out)
}

/// Rasterizes 2D boolean (`0`/`1` `u8`) masks ONLY for `active_indices` over HEALPix pixels
/// directly into caller-allocated `out`.
pub fn mask_healpix_3d_bool_subset_into(
    regions: &PreparedRegions,
    nside: u64,
    nest: bool,
    cell_ids: Option<&[u64]>,
    opts: MaskOptions,
    active_indices: &[usize],
    out: &mut [u8],
) -> Result<(), CoreError> {
    mask_healpix_3d_bool_planes_into(
        regions,
        nside,
        nest,
        cell_ids,
        opts,
        Some(active_indices),
        out,
    )
}

fn mask_healpix_3d_bool_planes_into(
    regions: &PreparedRegions,
    nside: u64,
    nest: bool,
    cell_ids: Option<&[u64]>,
    opts: MaskOptions,
    subset: Option<&[usize]>,
    out: &mut [u8],
) -> Result<(), CoreError> {
    let target_zoom = if nest {
        validate_nside_pow2(nside)?
    } else {
        validate_nside_any(nside)?;
        0
    };

    let n_cells = match cell_ids {
        Some(ids) => {
            validate_cell_ids(nside, ids)?;
            ids.len()
        }
        None => {
            let total = 12 * nside * nside;
            usize::try_from(total).map_err(|_| {
                CoreError::InvalidGrid(format!(
                    "full-sky HEALPix pixel count ({total}) exceeds addressable memory"
                ))
            })?
        }
    };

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
    let total_out = out_regions
        .checked_mul(n_cells)
        .ok_or_else(|| CoreError::InvalidGrid("HEALPix 3D bool mask size overflow".to_string()))?;
    if out.len() != total_out {
        return Err(CoreError::InvalidGrid(format!(
            "output slice length ({}) does not match out_regions * n_cells ({total_out})",
            out.len()
        )));
    }
    if total_out == 0 {
        return Ok(());
    }

    let spatial = regions.spatial_index();
    let arena = regions.arena();
    let region_at = |plane_idx: usize| -> usize { subset.map_or(plane_idx, |s| s[plane_idx]) };

    if let Some(ids) = cell_ids {
        // Subset path: chunk cell_ids on stack (zero lon/lat heap allocation).
        let eval_region_subset = |reg_idx: usize, plane_out: &mut [u8]| {
            plane_out.fill(0);
            let rec = &arena.regions[reg_idx];
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            let parts = spatial.parts();

            for (out_chunk, id_chunk) in plane_out
                .chunks_mut(SUBSET_CHUNK)
                .zip(ids.chunks(SUBSET_CHUNK))
            {
                let mut coords = [(0.0_f64, 0.0_f64); SUBSET_CHUNK];
                let mut min_lon = f64::INFINITY;
                let mut max_lon = f64::NEG_INFINITY;
                let mut min_lat = f64::INFINITY;
                let mut max_lat = f64::NEG_INFINITY;
                for (k, &id) in id_chunk.iter().enumerate() {
                    let (px, py) = if nest {
                        let (ix, iy, face) = nest_to_xyf(nside, id);
                        let (jr, jp, nr, kshift) = xyf_to_ring_params(nside, ix, iy, face);
                        let (z, phi) = ring_params_to_z_phi(nside, jr, jp, nr, kshift);
                        z_phi_to_lonlat_deg(z, phi)
                    } else {
                        let (jr, jp, nr, kshift) = ring_to_params(nside, id);
                        let (z, phi) = ring_params_to_z_phi(nside, jr, jp, nr, kshift);
                        z_phi_to_lonlat_deg(z, phi)
                    };
                    coords[k] = (px, py);
                    min_lon = min_lon.min(px);
                    max_lon = max_lon.max(px);
                    min_lat = min_lat.min(py);
                    max_lat = max_lat.max(py);
                }
                let coherent = (max_lon - min_lon) <= 45.0 && (max_lat - min_lat) <= 45.0;
                for part in &parts[p_start..p_end] {
                    if max_lat < part.bbox.min_lat || min_lat > part.bbox.max_lat {
                        continue;
                    }
                    if coherent
                        && part.pole_mode == PoleMode::None
                        && lon_wrap_shift_range(
                            part.bbox.min_lon,
                            part.bbox.max_lon,
                            min_lon,
                            max_lon,
                            opts.wrap_lon,
                        )
                        .is_empty()
                    {
                        continue;
                    }
                    for (k, dst) in out_chunk.iter_mut().enumerate() {
                        if *dst != 0 {
                            continue;
                        }
                        if point_in_part(spatial, part, coords[k].0, coords[k].1, opts) {
                            *dst = 1;
                        }
                    }
                }
            }
        };

        if opts.parallel && out_regions >= 8 {
            out.par_chunks_exact_mut(n_cells)
                .enumerate()
                .for_each(|(plane_idx, plane)| eval_region_subset(region_at(plane_idx), plane));
        } else {
            for (plane_idx, plane) in out.chunks_exact_mut(n_cells).enumerate() {
                eval_region_subset(region_at(plane_idx), plane);
            }
        }
        return Ok(());
    }

    if nest {
        let root_zoom = target_zoom.min(3);
        let root_nside = 1u64 << root_zoom;
        let rem_zoom = target_zoom - root_zoom;
        let tile_len = 1usize << (2 * rem_zoom);

        let eval_region_nest = |reg_idx: usize, plane_out: &mut [u8], par_tiles: bool| {
            plane_out.fill(0);
            let rec = &arena.regions[reg_idx];
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            let eval_tile = |(tile_idx, tile_out): (usize, &mut [u8])| {
                let face = (tile_idx / ((root_nside * root_nside) as usize)) as u8;
                let in_face = (tile_idx as u64) % (root_nside * root_nside);
                let ix_t = compact_bits_u64(in_face);
                let iy_t = compact_bits_u64(in_face >> 1);
                let ipix_start = (tile_idx as u64) * (tile_len as u64);
                descend_nest_3d_region(
                    spatial,
                    p_start,
                    p_end,
                    nside,
                    target_zoom,
                    root_zoom,
                    face,
                    ix_t,
                    iy_t,
                    ipix_start,
                    tile_out,
                    opts,
                );
            };
            if par_tiles {
                plane_out
                    .par_chunks_exact_mut(tile_len)
                    .enumerate()
                    .for_each(eval_tile);
            } else {
                plane_out
                    .chunks_exact_mut(tile_len)
                    .enumerate()
                    .for_each(eval_tile);
            }
        };

        if opts.parallel && out_regions >= 8 {
            out.par_chunks_exact_mut(n_cells)
                .enumerate()
                .for_each(|(plane_idx, plane)| {
                    eval_region_nest(region_at(plane_idx), plane, false)
                });
        } else {
            let par_tiles = opts.parallel
                && n_cells >= PAR_HEALPIX_THRESHOLD
                && rayon::current_num_threads() > 1;
            for (plane_idx, plane) in out.chunks_exact_mut(n_cells).enumerate() {
                eval_region_nest(region_at(plane_idx), plane, par_tiles);
            }
        }
    } else {
        let n_rings = (4 * nside - 1) as usize;
        let eval_region_ring = |reg_idx: usize, plane_out: &mut [u8], par_rings: bool| {
            plane_out.fill(0);
            let rec = &arena.regions[reg_idx];
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            if par_rings {
                let mut ring_slices: Vec<(i64, &mut [u8])> = Vec::with_capacity(n_rings);
                let mut rest = plane_out;
                for r in 1..=n_rings {
                    let jr = r as i64;
                    let (_, n_ring, _, _, _) = ring_range_and_lat(nside, jr);
                    let (head, tail) = rest.split_at_mut(n_ring);
                    ring_slices.push((jr, head));
                    rest = tail;
                }
                ring_slices.into_par_iter().for_each(|(jr, ring_out)| {
                    eval_ring_row_3d_region(spatial, p_start, p_end, nside, jr, ring_out, opts);
                });
            } else {
                let mut offset = 0usize;
                for r in 1..=n_rings {
                    let jr = r as i64;
                    let (_, n_ring, _, _, _) = ring_range_and_lat(nside, jr);
                    eval_ring_row_3d_region(
                        spatial,
                        p_start,
                        p_end,
                        nside,
                        jr,
                        &mut plane_out[offset..offset + n_ring],
                        opts,
                    );
                    offset += n_ring;
                }
            }
        };

        if opts.parallel && out_regions >= 8 {
            out.par_chunks_exact_mut(n_cells)
                .enumerate()
                .for_each(|(plane_idx, plane)| {
                    eval_region_ring(region_at(plane_idx), plane, false)
                });
        } else {
            let par_rings = opts.parallel
                && n_cells >= PAR_HEALPIX_THRESHOLD
                && rayon::current_num_threads() > 1;
            for (plane_idx, plane) in out.chunks_exact_mut(n_cells).enumerate() {
                eval_region_ring(region_at(plane_idx), plane, par_rings);
            }
        }
    }

    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "lazy HEALPix NEST 3D descent carries part range, tile coordinates, options, and hit callback"
)]
fn descend_nest_3d_lazy(
    spatial: &RegionSpatialIndex,
    p_start: usize,
    p_end: usize,
    target_nside: u64,
    target_zoom: u32,
    tile_zoom: u32,
    face: u8,
    ix_t: u32,
    iy_t: u32,
    ipix_start: u64,
    len: usize,
    base_offset: usize,
    total_plane: usize,
    plane_opt: &mut Option<Vec<u8>>,
    opts: MaskOptions,
) {
    if len == 0 {
        return;
    }
    let nside_t = 1u64 << tile_zoom;
    let tile = HealpixTileBox::compute(face, ix_t, iy_t, nside_t);
    let parts = spatial.parts();

    let mut any_hit = false;
    for part in &parts[p_start..p_end] {
        if tile.intersects_part(part) {
            any_hit = true;
            if tile.strictly_inside_part(spatial, part, opts) {
                let buf = plane_opt.get_or_insert_with(|| vec![0u8; total_plane]);
                buf[base_offset..base_offset + len].fill(1);
                return;
            }
        }
    }
    if !any_hit {
        return;
    }

    if tile_zoom >= target_zoom || len <= 4 {
        let mut local_hits = [0u8; 4];
        let mut any_leaf = false;
        for (offset, dst) in local_hits[..len].iter_mut().enumerate() {
            let ipix = ipix_start + (offset as u64);
            let (ix, iy, f) = nest_to_xyf(target_nside, ipix);
            let (jr, jp, nr, kshift) = xyf_to_ring_params(target_nside, ix, iy, f);
            let (z, phi) = ring_params_to_z_phi(target_nside, jr, jp, nr, kshift);
            let (px, py) = z_phi_to_lonlat_deg(z, phi);
            for part in &parts[p_start..p_end] {
                if point_in_part(spatial, part, px, py, opts) {
                    *dst = 1;
                    any_leaf = true;
                    break;
                }
            }
        }
        if any_leaf {
            let buf = plane_opt.get_or_insert_with(|| vec![0u8; total_plane]);
            buf[base_offset..base_offset + len].copy_from_slice(&local_hits[..len]);
        }
        return;
    }

    let quarter = len / 4;
    let next_zoom = tile_zoom + 1;
    let children = [
        (ix_t * 2, iy_t * 2),
        (ix_t * 2 + 1, iy_t * 2),
        (ix_t * 2, iy_t * 2 + 1),
        (ix_t * 2 + 1, iy_t * 2 + 1),
    ];
    for (c_idx, (cx, cy)) in children.into_iter().enumerate() {
        let c_start = c_idx * quarter;
        descend_nest_3d_lazy(
            spatial,
            p_start,
            p_end,
            target_nside,
            target_zoom,
            next_zoom,
            face,
            cx,
            cy,
            ipix_start + (c_start as u64),
            quarter,
            base_offset + c_start,
            total_plane,
            plane_opt,
            opts,
        );
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "lazy HEALPix RING 3D row evaluator passes part range, ring bounds, options, and hit callback"
)]
fn eval_ring_row_3d_lazy(
    spatial: &RegionSpatialIndex,
    p_start: usize,
    p_end: usize,
    nside: u64,
    jr: i64,
    ring_offset: usize,
    total_plane: usize,
    plane_opt: &mut Option<Vec<u8>>,
    opts: MaskOptions,
) {
    let (_, n_ring, lat, nr, kshift) = ring_range_and_lat(nside, jr);
    let parts = spatial.parts();
    let any_lat = (p_start..p_end).any(|p_idx| {
        let p = &parts[p_idx];
        lat >= p.bbox.min_lat && lat <= p.bbox.max_lat
    });
    if !any_lat {
        return;
    }

    let mut j0 = 0usize;
    while j0 < n_ring {
        let j1 = (j0 + RING_CHUNK).min(n_ring);
        let chunk_len = j1 - j0;
        let (c_min_x, c_max_x, straddles) = chunk_lon_bounds(j0, j1, nr, kshift);

        let mut fast_filled = false;
        let mut any_chunk = false;
        for part in &parts[p_start..p_end] {
            if lat < part.bbox.min_lat || lat > part.bbox.max_lat {
                continue;
            }
            let hits_lon = if part.pole_mode != PoleMode::None || straddles {
                true
            } else {
                !lon_wrap_shift_range(part.bbox.min_lon, part.bbox.max_lon, c_min_x, c_max_x, true)
                    .is_empty()
            };
            if !hits_lon {
                continue;
            }
            any_chunk = true;
            if !straddles
                && part.pole_mode == PoleMode::None
                && (opts.wrap_lon || (c_min_x >= -180.0 && c_max_x < 180.0))
                && tile_strictly_inside_part(
                    spatial,
                    part,
                    BBox::new(c_min_x, lat, c_max_x, lat),
                    opts,
                )
            {
                let buf = plane_opt.get_or_insert_with(|| vec![0u8; total_plane]);
                buf[ring_offset + j0..ring_offset + j1].fill(1);
                fast_filled = true;
                break;
            }
        }

        if any_chunk && !fast_filled {
            let mut local_hits = [0u8; RING_CHUNK];
            let mut any_hit = false;
            for (k, dst) in local_hits[..chunk_len].iter_mut().enumerate() {
                let px = ring_pixel_lon(((j0 + k) as i64) + 1, nr, kshift);
                for part in &parts[p_start..p_end] {
                    if point_in_part(spatial, part, px, lat, opts) {
                        *dst = 1;
                        any_hit = true;
                        break;
                    }
                }
            }
            if any_hit {
                let buf = plane_opt.get_or_insert_with(|| vec![0u8; total_plane]);
                buf[ring_offset + j0..ring_offset + j1].copy_from_slice(&local_hits[..chunk_len]);
            }
        }

        j0 = j1;
    }
}

/// Detects active (non-empty) region indices over HEALPix pixels (`nest` or `ring`, full-sky
/// or `cell_ids` subset) with early exit and minimal scratch memory.
pub fn active_healpix_bool_regions(
    regions: &PreparedRegions,
    nside: u64,
    nest: bool,
    cell_ids: Option<&[u64]>,
    opts: MaskOptions,
) -> Result<Vec<usize>, CoreError> {
    let target_zoom = if nest {
        validate_nside_pow2(nside)?
    } else {
        validate_nside_any(nside)?;
        0
    };
    let n_cells = match cell_ids {
        Some(ids) => {
            validate_cell_ids(nside, ids)?;
            ids.len()
        }
        None => {
            let total = 12 * nside * nside;
            usize::try_from(total).map_err(|_| {
                CoreError::InvalidGrid(format!(
                    "full-sky HEALPix pixel count ({total}) exceeds addressable memory"
                ))
            })?
        }
    };
    let n_regions = regions.len();
    if n_regions == 0 || n_cells == 0 {
        return Ok(Vec::new());
    }

    let spatial = regions.spatial_index();
    let arena = regions.arena();
    let parts = spatial.parts();

    if let Some(ids) = cell_ids {
        let mut g_min_lon = f64::INFINITY;
        let mut g_max_lon = f64::NEG_INFINITY;
        let mut g_min_lat = f64::INFINITY;
        let mut g_max_lat = f64::NEG_INFINITY;
        for &id in ids {
            let (px, py) = if nest {
                let (ix, iy, face) = nest_to_xyf(nside, id);
                let (jr, jp, nr, kshift) = xyf_to_ring_params(nside, ix, iy, face);
                let (z, phi) = ring_params_to_z_phi(nside, jr, jp, nr, kshift);
                z_phi_to_lonlat_deg(z, phi)
            } else {
                let (jr, jp, nr, kshift) = ring_to_params(nside, id);
                let (z, phi) = ring_params_to_z_phi(nside, jr, jp, nr, kshift);
                z_phi_to_lonlat_deg(z, phi)
            };
            g_min_lon = g_min_lon.min(px);
            g_max_lon = g_max_lon.max(px);
            g_min_lat = g_min_lat.min(py);
            g_max_lat = g_max_lat.max(py);
        }
        let g_coherent = (g_max_lon - g_min_lon) <= 180.0;
        let candidate_regions: Vec<usize> = (0..n_regions)
            .filter(|&r| {
                let rec = &arena.regions[r];
                let p_start = rec.part_start as usize;
                let p_end = p_start + rec.part_count as usize;
                (p_start..p_end).any(|p_idx| {
                    let part = &parts[p_idx];
                    if g_max_lat < part.bbox.min_lat || g_min_lat > part.bbox.max_lat {
                        return false;
                    }
                    if !g_coherent || part.pole_mode != PoleMode::None {
                        return true;
                    }
                    !lon_wrap_shift_range(
                        part.bbox.min_lon,
                        part.bbox.max_lon,
                        g_min_lon,
                        g_max_lon,
                        opts.wrap_lon,
                    )
                    .is_empty()
                })
            })
            .collect();
        let has_hit_subset = |reg_idx: usize| -> bool {
            let rec = &arena.regions[reg_idx];
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            for id_chunk in ids.chunks(SUBSET_CHUNK) {
                let mut coords = [(0.0_f64, 0.0_f64); SUBSET_CHUNK];
                let mut min_lon = f64::INFINITY;
                let mut max_lon = f64::NEG_INFINITY;
                let mut min_lat = f64::INFINITY;
                let mut max_lat = f64::NEG_INFINITY;
                for (k, &id) in id_chunk.iter().enumerate() {
                    let (px, py) = if nest {
                        let (ix, iy, face) = nest_to_xyf(nside, id);
                        let (jr, jp, nr, kshift) = xyf_to_ring_params(nside, ix, iy, face);
                        let (z, phi) = ring_params_to_z_phi(nside, jr, jp, nr, kshift);
                        z_phi_to_lonlat_deg(z, phi)
                    } else {
                        let (jr, jp, nr, kshift) = ring_to_params(nside, id);
                        let (z, phi) = ring_params_to_z_phi(nside, jr, jp, nr, kshift);
                        z_phi_to_lonlat_deg(z, phi)
                    };
                    coords[k] = (px, py);
                    min_lon = min_lon.min(px);
                    max_lon = max_lon.max(px);
                    min_lat = min_lat.min(py);
                    max_lat = max_lat.max(py);
                }
                let coherent = (max_lon - min_lon) <= 45.0 && (max_lat - min_lat) <= 45.0;
                for part in &parts[p_start..p_end] {
                    if max_lat < part.bbox.min_lat || min_lat > part.bbox.max_lat {
                        continue;
                    }
                    if coherent
                        && part.pole_mode == PoleMode::None
                        && lon_wrap_shift_range(
                            part.bbox.min_lon,
                            part.bbox.max_lon,
                            min_lon,
                            max_lon,
                            opts.wrap_lon,
                        )
                        .is_empty()
                    {
                        continue;
                    }
                    for &(px, py) in &coords[..id_chunk.len()] {
                        if point_in_part(spatial, part, px, py, opts) {
                            return true;
                        }
                    }
                }
            }
            false
        };
        return if opts.parallel && candidate_regions.len() >= 8 {
            Ok(candidate_regions
                .par_iter()
                .filter_map(|&r| if has_hit_subset(r) { Some(r) } else { None })
                .collect())
        } else {
            Ok(candidate_regions
                .into_iter()
                .filter(|&r| has_hit_subset(r))
                .collect())
        };
    }

    if nest {
        let root_zoom = target_zoom.min(3);
        let root_nside = 1u64 << root_zoom;
        let rem_zoom = target_zoom - root_zoom;
        let tile_len = 1usize << (2 * rem_zoom);
        let n_root_tiles = 12 * (root_nside * root_nside) as usize;
        let has_hit_nest = |reg_idx: usize| -> bool {
            let rec = &arena.regions[reg_idx];
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            for tile_idx in 0..n_root_tiles {
                let face = (tile_idx / ((root_nside * root_nside) as usize)) as u8;
                let in_face = (tile_idx as u64) % (root_nside * root_nside);
                let ix_t = compact_bits_u64(in_face);
                let iy_t = compact_bits_u64(in_face >> 1);
                let ipix_start = (tile_idx as u64) * (tile_len as u64);
                let mut tile_opt: Option<Vec<u8>> = None;
                descend_nest_3d_lazy(
                    spatial,
                    p_start,
                    p_end,
                    nside,
                    target_zoom,
                    root_zoom,
                    face,
                    ix_t,
                    iy_t,
                    ipix_start,
                    tile_len,
                    0,
                    tile_len,
                    &mut tile_opt,
                    opts,
                );
                if tile_opt.is_some() {
                    return true;
                }
            }
            false
        };
        if opts.parallel && n_regions >= 8 {
            Ok((0..n_regions)
                .into_par_iter()
                .filter(|&r| has_hit_nest(r))
                .collect())
        } else {
            Ok((0..n_regions).filter(|&r| has_hit_nest(r)).collect())
        }
    } else {
        let n_rings = (4 * nside - 1) as usize;
        let has_hit_ring = |reg_idx: usize| -> bool {
            let rec = &arena.regions[reg_idx];
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            for r in 1..=n_rings {
                let jr = r as i64;
                let (_, n_ring, _, _, _) = ring_range_and_lat(nside, jr);
                let mut ring_opt: Option<Vec<u8>> = None;
                eval_ring_row_3d_lazy(
                    spatial,
                    p_start,
                    p_end,
                    nside,
                    jr,
                    0,
                    n_ring,
                    &mut ring_opt,
                    opts,
                );
                if ring_opt.is_some() {
                    return true;
                }
            }
            false
        };
        if opts.parallel && n_regions >= 8 {
            Ok((0..n_regions)
                .into_par_iter()
                .filter(|&r| has_hit_ring(r))
                .collect())
        } else {
            Ok((0..n_regions).filter(|&r| has_hit_ring(r)).collect())
        }
    }
}

/// Computes packed active-region `(active_region, n_cells)` boolean (`0`/`1` `u8`) mask over HEALPix
/// pixels (`drop=True` native fast-path) without allocating dense planes for empty regions.
pub fn mask_healpix_3d_bool_active(
    regions: &PreparedRegions,
    nside: u64,
    nest: bool,
    cell_ids: Option<&[u64]>,
    opts: MaskOptions,
) -> Result<(Vec<usize>, Vec<u8>), CoreError> {
    let target_zoom = if nest {
        validate_nside_pow2(nside)?
    } else {
        validate_nside_any(nside)?;
        0
    };
    let n_cells = match cell_ids {
        Some(ids) => {
            validate_cell_ids(nside, ids)?;
            ids.len()
        }
        None => {
            let total = 12 * nside * nside;
            usize::try_from(total).map_err(|_| {
                CoreError::InvalidGrid(format!(
                    "full-sky HEALPix pixel count ({total}) exceeds addressable memory"
                ))
            })?
        }
    };
    let n_regions = regions.len();
    if n_regions == 0 || n_cells == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let spatial = regions.spatial_index();
    let arena = regions.arena();
    let parts = spatial.parts();

    let mut active_planes: Vec<(usize, Vec<u8>)> = if let Some(ids) = cell_ids {
        let mut g_min_lon = f64::INFINITY;
        let mut g_max_lon = f64::NEG_INFINITY;
        let mut g_min_lat = f64::INFINITY;
        let mut g_max_lat = f64::NEG_INFINITY;
        for &id in ids {
            let (px, py) = if nest {
                let (ix, iy, face) = nest_to_xyf(nside, id);
                let (jr, jp, nr, kshift) = xyf_to_ring_params(nside, ix, iy, face);
                let (z, phi) = ring_params_to_z_phi(nside, jr, jp, nr, kshift);
                z_phi_to_lonlat_deg(z, phi)
            } else {
                let (jr, jp, nr, kshift) = ring_to_params(nside, id);
                let (z, phi) = ring_params_to_z_phi(nside, jr, jp, nr, kshift);
                z_phi_to_lonlat_deg(z, phi)
            };
            g_min_lon = g_min_lon.min(px);
            g_max_lon = g_max_lon.max(px);
            g_min_lat = g_min_lat.min(py);
            g_max_lat = g_max_lat.max(py);
        }
        let g_coherent = (g_max_lon - g_min_lon) <= 180.0;
        let candidate_regions: Vec<usize> = (0..n_regions)
            .filter(|&r| {
                let rec = &arena.regions[r];
                let p_start = rec.part_start as usize;
                let p_end = p_start + rec.part_count as usize;
                (p_start..p_end).any(|p_idx| {
                    let part = &parts[p_idx];
                    if g_max_lat < part.bbox.min_lat || g_min_lat > part.bbox.max_lat {
                        return false;
                    }
                    if !g_coherent || part.pole_mode != PoleMode::None {
                        return true;
                    }
                    !lon_wrap_shift_range(
                        part.bbox.min_lon,
                        part.bbox.max_lon,
                        g_min_lon,
                        g_max_lon,
                        opts.wrap_lon,
                    )
                    .is_empty()
                })
            })
            .collect();
        if candidate_regions.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }

        let eval_region_subset = |reg_idx: usize| -> Option<(usize, Vec<u8>)> {
            let rec = &arena.regions[reg_idx];
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            let mut plane_opt: Option<Vec<u8>> = None;
            let mut chunk_buf = [0u8; SUBSET_CHUNK];

            for (chunk_idx, id_chunk) in ids.chunks(SUBSET_CHUNK).enumerate() {
                let mut coords = [(0.0_f64, 0.0_f64); SUBSET_CHUNK];
                let mut min_lon = f64::INFINITY;
                let mut max_lon = f64::NEG_INFINITY;
                let mut min_lat = f64::INFINITY;
                let mut max_lat = f64::NEG_INFINITY;
                for (k, &id) in id_chunk.iter().enumerate() {
                    let (px, py) = if nest {
                        let (ix, iy, face) = nest_to_xyf(nside, id);
                        let (jr, jp, nr, kshift) = xyf_to_ring_params(nside, ix, iy, face);
                        let (z, phi) = ring_params_to_z_phi(nside, jr, jp, nr, kshift);
                        z_phi_to_lonlat_deg(z, phi)
                    } else {
                        let (jr, jp, nr, kshift) = ring_to_params(nside, id);
                        let (z, phi) = ring_params_to_z_phi(nside, jr, jp, nr, kshift);
                        z_phi_to_lonlat_deg(z, phi)
                    };
                    coords[k] = (px, py);
                    min_lon = min_lon.min(px);
                    max_lon = max_lon.max(px);
                    min_lat = min_lat.min(py);
                    max_lat = max_lat.max(py);
                }
                let coherent = (max_lon - min_lon) <= 45.0 && (max_lat - min_lat) <= 45.0;
                chunk_buf[..id_chunk.len()].fill(0);
                let mut any_hit = false;
                for part in &parts[p_start..p_end] {
                    if max_lat < part.bbox.min_lat || min_lat > part.bbox.max_lat {
                        continue;
                    }
                    if coherent
                        && part.pole_mode == PoleMode::None
                        && lon_wrap_shift_range(
                            part.bbox.min_lon,
                            part.bbox.max_lon,
                            min_lon,
                            max_lon,
                            opts.wrap_lon,
                        )
                        .is_empty()
                    {
                        continue;
                    }
                    for (k, dst) in chunk_buf[..id_chunk.len()].iter_mut().enumerate() {
                        if *dst != 0 {
                            continue;
                        }
                        if point_in_part(spatial, part, coords[k].0, coords[k].1, opts) {
                            *dst = 1;
                            any_hit = true;
                        }
                    }
                }
                if any_hit {
                    let base = chunk_idx * SUBSET_CHUNK;
                    let buf = plane_opt.get_or_insert_with(|| vec![0u8; n_cells]);
                    buf[base..base + id_chunk.len()].copy_from_slice(&chunk_buf[..id_chunk.len()]);
                }
            }
            plane_opt.map(|buf| (reg_idx, buf))
        };

        if opts.parallel && candidate_regions.len() >= 8 {
            candidate_regions
                .par_iter()
                .filter_map(|&r| eval_region_subset(r))
                .collect()
        } else {
            candidate_regions
                .iter()
                .filter_map(|&r| eval_region_subset(r))
                .collect()
        }
    } else if nest {
        let root_zoom = target_zoom.min(3);
        let root_nside = 1u64 << root_zoom;
        let rem_zoom = target_zoom - root_zoom;
        let tile_len = 1usize << (2 * rem_zoom);
        let n_root_tiles = 12 * (root_nside * root_nside) as usize;

        if opts.parallel && n_regions >= 8 {
            (0..n_regions)
                .into_par_iter()
                .filter_map(|reg_idx| {
                    let rec = &arena.regions[reg_idx];
                    let p_start = rec.part_start as usize;
                    let p_end = p_start + rec.part_count as usize;
                    let mut plane_opt: Option<Vec<u8>> = None;
                    for tile_idx in 0..n_root_tiles {
                        let face = (tile_idx / ((root_nside * root_nside) as usize)) as u8;
                        let in_face = (tile_idx as u64) % (root_nside * root_nside);
                        let ix_t = compact_bits_u64(in_face);
                        let iy_t = compact_bits_u64(in_face >> 1);
                        let ipix_start = (tile_idx as u64) * (tile_len as u64);
                        descend_nest_3d_lazy(
                            spatial,
                            p_start,
                            p_end,
                            nside,
                            target_zoom,
                            root_zoom,
                            face,
                            ix_t,
                            iy_t,
                            ipix_start,
                            tile_len,
                            tile_idx * tile_len,
                            n_cells,
                            &mut plane_opt,
                            opts,
                        );
                    }
                    plane_opt.map(|buf| (reg_idx, buf))
                })
                .collect()
        } else if opts.parallel
            && n_cells >= PAR_HEALPIX_THRESHOLD
            && rayon::current_num_threads() > 1
        {
            let mut out_planes = Vec::new();
            for (reg_idx, rec) in arena.regions.iter().enumerate() {
                let p_start = rec.part_start as usize;
                let p_end = p_start + rec.part_count as usize;
                let tile_hits: Vec<Option<Vec<u8>>> = (0..n_root_tiles)
                    .into_par_iter()
                    .map(|tile_idx| {
                        let face = (tile_idx / ((root_nside * root_nside) as usize)) as u8;
                        let in_face = (tile_idx as u64) % (root_nside * root_nside);
                        let ix_t = compact_bits_u64(in_face);
                        let iy_t = compact_bits_u64(in_face >> 1);
                        let ipix_start = (tile_idx as u64) * (tile_len as u64);
                        let mut tile_opt: Option<Vec<u8>> = None;
                        descend_nest_3d_lazy(
                            spatial,
                            p_start,
                            p_end,
                            nside,
                            target_zoom,
                            root_zoom,
                            face,
                            ix_t,
                            iy_t,
                            ipix_start,
                            tile_len,
                            0,
                            tile_len,
                            &mut tile_opt,
                            opts,
                        );
                        tile_opt
                    })
                    .collect();
                if tile_hits.iter().any(|t| t.is_some()) {
                    let mut buf = vec![0u8; n_cells];
                    buf.par_chunks_exact_mut(tile_len)
                        .zip(tile_hits.into_par_iter())
                        .for_each(|(dst, src_opt)| {
                            if let Some(src) = src_opt {
                                dst.copy_from_slice(&src);
                            }
                        });
                    out_planes.push((reg_idx, buf));
                }
            }
            out_planes
        } else {
            (0..n_regions)
                .filter_map(|reg_idx| {
                    let rec = &arena.regions[reg_idx];
                    let p_start = rec.part_start as usize;
                    let p_end = p_start + rec.part_count as usize;
                    let mut plane_opt: Option<Vec<u8>> = None;
                    for tile_idx in 0..n_root_tiles {
                        let face = (tile_idx / ((root_nside * root_nside) as usize)) as u8;
                        let in_face = (tile_idx as u64) % (root_nside * root_nside);
                        let ix_t = compact_bits_u64(in_face);
                        let iy_t = compact_bits_u64(in_face >> 1);
                        let ipix_start = (tile_idx as u64) * (tile_len as u64);
                        descend_nest_3d_lazy(
                            spatial,
                            p_start,
                            p_end,
                            nside,
                            target_zoom,
                            root_zoom,
                            face,
                            ix_t,
                            iy_t,
                            ipix_start,
                            tile_len,
                            tile_idx * tile_len,
                            n_cells,
                            &mut plane_opt,
                            opts,
                        );
                    }
                    plane_opt.map(|buf| (reg_idx, buf))
                })
                .collect()
        }
    } else {
        let n_rings = (4 * nside - 1) as usize;
        if opts.parallel && n_regions >= 8 {
            (0..n_regions)
                .into_par_iter()
                .filter_map(|reg_idx| {
                    let rec = &arena.regions[reg_idx];
                    let p_start = rec.part_start as usize;
                    let p_end = p_start + rec.part_count as usize;
                    let mut plane_opt: Option<Vec<u8>> = None;
                    let mut offset = 0usize;
                    for r in 1..=n_rings {
                        let jr = r as i64;
                        let (_, n_ring, _, _, _) = ring_range_and_lat(nside, jr);
                        eval_ring_row_3d_lazy(
                            spatial,
                            p_start,
                            p_end,
                            nside,
                            jr,
                            offset,
                            n_cells,
                            &mut plane_opt,
                            opts,
                        );
                        offset += n_ring;
                    }
                    plane_opt.map(|buf| (reg_idx, buf))
                })
                .collect()
        } else if opts.parallel
            && n_cells >= PAR_HEALPIX_THRESHOLD
            && rayon::current_num_threads() > 1
        {
            let mut out_planes = Vec::new();
            for (reg_idx, rec) in arena.regions.iter().enumerate() {
                let p_start = rec.part_start as usize;
                let p_end = p_start + rec.part_count as usize;
                let ring_hits: Vec<Option<Vec<u8>>> = (1..=n_rings)
                    .into_par_iter()
                    .map(|r| {
                        let jr = r as i64;
                        let (_, n_ring, _, _, _) = ring_range_and_lat(nside, jr);
                        let mut ring_opt: Option<Vec<u8>> = None;
                        eval_ring_row_3d_lazy(
                            spatial,
                            p_start,
                            p_end,
                            nside,
                            jr,
                            0,
                            n_ring,
                            &mut ring_opt,
                            opts,
                        );
                        ring_opt
                    })
                    .collect();
                if ring_hits.iter().any(|h| h.is_some()) {
                    let mut buf = vec![0u8; n_cells];
                    let mut offset = 0usize;
                    for (r, src_opt) in ring_hits.into_iter().enumerate() {
                        let (_, n_ring, _, _, _) = ring_range_and_lat(nside, (r + 1) as i64);
                        if let Some(src) = src_opt {
                            buf[offset..offset + n_ring].copy_from_slice(&src);
                        }
                        offset += n_ring;
                    }
                    out_planes.push((reg_idx, buf));
                }
            }
            out_planes
        } else {
            (0..n_regions)
                .filter_map(|reg_idx| {
                    let rec = &arena.regions[reg_idx];
                    let p_start = rec.part_start as usize;
                    let p_end = p_start + rec.part_count as usize;
                    let mut plane_opt: Option<Vec<u8>> = None;
                    let mut offset = 0usize;
                    for r in 1..=n_rings {
                        let jr = r as i64;
                        let (_, n_ring, _, _, _) = ring_range_and_lat(nside, jr);
                        eval_ring_row_3d_lazy(
                            spatial,
                            p_start,
                            p_end,
                            nside,
                            jr,
                            offset,
                            n_cells,
                            &mut plane_opt,
                            opts,
                        );
                        offset += n_ring;
                    }
                    plane_opt.map(|buf| (reg_idx, buf))
                })
                .collect()
        }
    };

    if active_planes.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    if let [single] = active_planes.as_mut_slice() {
        let buf = std::mem::take(&mut single.1);
        return Ok((vec![single.0], buf));
    }

    let active_indices: Vec<usize> = active_planes.iter().map(|(i, _)| *i).collect();
    let total = active_planes.len().checked_mul(n_cells).ok_or_else(|| {
        CoreError::InvalidGrid("3D active HEALPix mask size overflow".to_string())
    })?;
    let mut packed = vec![0u8; total];
    if opts.parallel && total >= PAR_HEALPIX_THRESHOLD && rayon::current_num_threads() > 1 {
        packed
            .par_chunks_exact_mut(n_cells)
            .zip(active_planes.par_iter())
            .for_each(|(dst, (_, src))| dst.copy_from_slice(src));
    } else {
        for (dst, (_, src)) in packed.chunks_exact_mut(n_cells).zip(active_planes.iter()) {
            dst.copy_from_slice(src);
        }
    }
    Ok((active_indices, packed))
}

#[inline]
fn cell_weight_healpix(
    nside: u64,
    nest: bool,
    cell_idx: usize,
    pix_id: u64,
    weights: Option<&[f64]>,
    cos_lat: bool,
) -> Option<f64> {
    let user_w = match weights {
        Some(w) => w[cell_idx],
        None => 1.0,
    };
    if !user_w.is_finite() || user_w <= 0.0 {
        return None;
    }
    let cos_w = if cos_lat {
        let (_, lat) = if nest {
            let (ix, iy, face) = nest_to_xyf(nside, pix_id);
            let (jr, jp, nr, kshift) = xyf_to_ring_params(nside, ix, iy, face);
            let (z, phi) = ring_params_to_z_phi(nside, jr, jp, nr, kshift);
            z_phi_to_lonlat_deg(z, phi)
        } else {
            let (jr, jp, nr, kshift) = ring_to_params(nside, pix_id);
            let (z, phi) = ring_params_to_z_phi(nside, jr, jp, nr, kshift);
            z_phi_to_lonlat_deg(z, phi)
        };
        (lat * DEG2RAD).cos().max(0.0)
    } else {
        1.0
    };
    let combined = user_w * cos_w;
    if combined.is_finite() && combined > 0.0 {
        Some(combined)
    } else {
        None
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "HEALPix NEST tile hit collector carries part range, depth/pixel state, options, and hit buffer"
)]
fn collect_nest_tile_hits(
    spatial: &RegionSpatialIndex,
    p_start: usize,
    p_end: usize,
    target_nside: u64,
    target_zoom: u32,
    tile_zoom: u32,
    face: u8,
    ix_t: u32,
    iy_t: u32,
    ipix_start: u64,
    tile_len: usize,
    weights: Option<&[f64]>,
    cos_lat: bool,
    opts: MaskOptions,
    out: &mut Vec<(u32, f64)>,
) {
    let nside_t = 1u64 << tile_zoom;
    let tile = HealpixTileBox::compute(face, ix_t, iy_t, nside_t);
    let parts = spatial.parts();

    let mut any_hit = false;
    for part in &parts[p_start..p_end] {
        if tile.intersects_part(part) {
            any_hit = true;
            if tile.strictly_inside_part(spatial, part, opts) {
                for off in 0..tile_len {
                    let ipix = ipix_start + (off as u64);
                    let c_idx = ipix as usize;
                    if let Some(w) =
                        cell_weight_healpix(target_nside, true, c_idx, ipix, weights, cos_lat)
                    {
                        out.push((c_idx as u32, w));
                    }
                }
                return;
            }
        }
    }
    if !any_hit {
        return;
    }

    if tile_zoom >= target_zoom || tile_len <= 4 {
        for off in 0..tile_len {
            let ipix = ipix_start + (off as u64);
            let c_idx = ipix as usize;
            let Some(w) = cell_weight_healpix(target_nside, true, c_idx, ipix, weights, cos_lat)
            else {
                continue;
            };
            let (ix, iy, f) = nest_to_xyf(target_nside, ipix);
            let (jr, jp, nr, kshift) = xyf_to_ring_params(target_nside, ix, iy, f);
            let (z, phi) = ring_params_to_z_phi(target_nside, jr, jp, nr, kshift);
            let (px, py) = z_phi_to_lonlat_deg(z, phi);
            for part in &parts[p_start..p_end] {
                if point_in_part(spatial, part, px, py, opts) {
                    out.push((c_idx as u32, w));
                    break;
                }
            }
        }
        return;
    }

    let quarter = tile_len / 4;
    let next_zoom = tile_zoom + 1;
    let children = [
        (ix_t * 2, iy_t * 2),
        (ix_t * 2 + 1, iy_t * 2),
        (ix_t * 2, iy_t * 2 + 1),
        (ix_t * 2 + 1, iy_t * 2 + 1),
    ];
    for (c_idx, (cx, cy)) in children.into_iter().enumerate() {
        let c_start = c_idx * quarter;
        collect_nest_tile_hits(
            spatial,
            p_start,
            p_end,
            target_nside,
            target_zoom,
            next_zoom,
            face,
            cx,
            cy,
            ipix_start + (c_start as u64),
            quarter,
            weights,
            cos_lat,
            opts,
            out,
        );
    }
}

/// CSR sparse components `(n_cells, indptr, cell_indices, weights)`.
pub(crate) type HealpixPlanParts = (usize, Vec<usize>, Vec<u32>, Vec<f64>);

/// Builds CSR sparse components `(n_cells, indptr, cell_indices, weights)` for a HEALPix
/// reduction plan using hierarchical nested-tree / ring-band / subset pruning.
pub(crate) fn build_healpix_plan_parts(
    regions: &PreparedRegions,
    nside: u64,
    nest: bool,
    cell_ids: Option<&[u64]>,
    weights: Option<&[f64]>,
    cos_lat: bool,
    opts: MaskOptions,
) -> Result<HealpixPlanParts, CoreError> {
    let target_zoom = if nest {
        validate_nside_pow2(nside)?
    } else {
        validate_nside_any(nside)?;
        0
    };
    let n_cells = match cell_ids {
        Some(ids) => {
            validate_cell_ids(nside, ids)?;
            ids.len()
        }
        None => {
            let total = 12 * nside * nside;
            usize::try_from(total).map_err(|_| {
                CoreError::InvalidGrid(format!(
                    "full-sky HEALPix pixel count ({total}) exceeds addressable memory"
                ))
            })?
        }
    };
    if n_cells > u32::MAX as usize {
        return Err(CoreError::InvalidGrid(
            "HEALPix cell count exceeds u32::MAX for ReductionPlan".to_string(),
        ));
    }
    if let Some(w) = weights {
        if w.len() != n_cells {
            return Err(CoreError::InvalidGrid(format!(
                "weights length ({}) does not match n_cells ({n_cells})",
                w.len()
            )));
        }
    }
    let n_regions = regions.len();
    if n_regions == 0 || n_cells == 0 {
        return Ok((n_cells, vec![0; n_regions + 1], Vec::new(), Vec::new()));
    }

    let spatial = regions.spatial_index();
    let arena = regions.arena();

    let per_region: Vec<Vec<(u32, f64)>> = if let Some(ids) = cell_ids {
        let n_chunks = n_cells.div_ceil(SUBSET_CHUNK);
        let eval_chunk = |chunk_idx: usize| -> Vec<(u32, u32, f64)> {
            let start = chunk_idx * SUBSET_CHUNK;
            let end = (start + SUBSET_CHUNK).min(n_cells);
            let mut candidates = Vec::new();
            let mut hit_regions = Vec::new();
            let mut out = Vec::new();
            for c_idx in start..end {
                let id = ids[c_idx];
                let (px, py) = if nest {
                    let (ix, iy, face) = nest_to_xyf(nside, id);
                    let (jr, jp, nr, kshift) = xyf_to_ring_params(nside, ix, iy, face);
                    let (z, phi) = ring_params_to_z_phi(nside, jr, jp, nr, kshift);
                    z_phi_to_lonlat_deg(z, phi)
                } else {
                    let (jr, jp, nr, kshift) = ring_to_params(nside, id);
                    let (z, phi) = ring_params_to_z_phi(nside, jr, jp, nr, kshift);
                    z_phi_to_lonlat_deg(z, phi)
                };
                let user_w = match weights {
                    Some(w) => w[c_idx],
                    None => 1.0,
                };
                if !user_w.is_finite() || user_w <= 0.0 {
                    continue;
                }
                let cos_w = if cos_lat {
                    (py * DEG2RAD).cos().max(0.0)
                } else {
                    1.0
                };
                let combined = user_w * cos_w;
                if !combined.is_finite() || combined <= 0.0 {
                    continue;
                }
                spatial.query_candidates_into(px, py, px, py, opts.wrap_lon, &mut candidates);
                if candidates.is_empty() {
                    continue;
                }
                hit_regions.clear();
                for &p_idx in &candidates {
                    let part = &spatial.parts()[p_idx as usize];
                    if point_in_part(spatial, part, px, py, opts) {
                        hit_regions.push(part.region_idx);
                    }
                }
                if !hit_regions.is_empty() {
                    hit_regions.sort_unstable();
                    hit_regions.dedup();
                    for &r_idx in &hit_regions {
                        out.push((r_idx, c_idx as u32, combined));
                    }
                }
            }
            out
        };
        let chunk_hits: Vec<Vec<(u32, u32, f64)>> =
            if opts.parallel && n_cells >= PAR_HEALPIX_THRESHOLD {
                (0..n_chunks).into_par_iter().map(eval_chunk).collect()
            } else {
                (0..n_chunks).map(eval_chunk).collect()
            };
        let mut regs = vec![Vec::new(); n_regions];
        for hits in chunk_hits {
            for (r, c, w) in hits {
                regs[r as usize].push((c, w));
            }
        }
        regs
    } else if nest {
        let root_zoom = target_zoom.min(3);
        let root_nside = 1u64 << root_zoom;
        let rem_zoom = target_zoom - root_zoom;
        let tile_len = 1usize << (2 * rem_zoom);
        let n_root_tiles = 12 * (root_nside * root_nside) as usize;

        let eval_region = |reg_idx: usize| -> Vec<(u32, f64)> {
            let rec = &arena.regions[reg_idx];
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            let mut entries = Vec::new();
            for tile_idx in 0..n_root_tiles {
                let face = (tile_idx / ((root_nside * root_nside) as usize)) as u8;
                let in_face = (tile_idx as u64) % (root_nside * root_nside);
                let ix_t = compact_bits_u64(in_face);
                let iy_t = compact_bits_u64(in_face >> 1);
                let ipix_start = (tile_idx as u64) * (tile_len as u64);
                collect_nest_tile_hits(
                    spatial,
                    p_start,
                    p_end,
                    nside,
                    target_zoom,
                    root_zoom,
                    face,
                    ix_t,
                    iy_t,
                    ipix_start,
                    tile_len,
                    weights,
                    cos_lat,
                    opts,
                    &mut entries,
                );
            }
            entries
        };

        if opts.parallel && n_regions >= 4 {
            (0..n_regions).into_par_iter().map(eval_region).collect()
        } else {
            (0..n_regions).map(eval_region).collect()
        }
    } else {
        let n_rings = (4 * nside - 1) as usize;
        let parts = spatial.parts();
        let eval_region = |reg_idx: usize| -> Vec<(u32, f64)> {
            let rec = &arena.regions[reg_idx];
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            let mut entries = Vec::new();
            for r in 1..=n_rings {
                let jr = r as i64;
                let (ring_start, n_ring, lat, nr, kshift) = ring_range_and_lat(nside, jr);
                let any_lat = (p_start..p_end).any(|p_idx| {
                    let p = &parts[p_idx];
                    lat >= p.bbox.min_lat && lat <= p.bbox.max_lat
                });
                if !any_lat {
                    continue;
                }
                let cos_w = if cos_lat {
                    (lat * DEG2RAD).cos().max(0.0)
                } else {
                    1.0
                };
                if !cos_w.is_finite() || cos_w <= 0.0 {
                    continue;
                }
                let mut j0 = 0usize;
                while j0 < n_ring {
                    let j1 = (j0 + RING_CHUNK).min(n_ring);
                    let (c_min_x, c_max_x, straddles) = chunk_lon_bounds(j0, j1, nr, kshift);
                    let mut fast_filled = false;
                    let mut any_chunk = false;
                    for part in &parts[p_start..p_end] {
                        if lat < part.bbox.min_lat || lat > part.bbox.max_lat {
                            continue;
                        }
                        let hits_lon = if part.pole_mode != PoleMode::None || straddles {
                            true
                        } else {
                            !lon_wrap_shift_range(
                                part.bbox.min_lon,
                                part.bbox.max_lon,
                                c_min_x,
                                c_max_x,
                                true,
                            )
                            .is_empty()
                        };
                        if !hits_lon {
                            continue;
                        }
                        any_chunk = true;
                        if !straddles
                            && part.pole_mode == PoleMode::None
                            && (opts.wrap_lon || (c_min_x >= -180.0 && c_max_x < 180.0))
                            && tile_strictly_inside_part(
                                spatial,
                                part,
                                BBox::new(c_min_x, lat, c_max_x, lat),
                                opts,
                            )
                        {
                            for j in j0..j1 {
                                let c_idx = ring_start + j;
                                let user_w = match weights {
                                    Some(w) => w[c_idx],
                                    None => 1.0,
                                };
                                let combined = user_w * cos_w;
                                if combined.is_finite() && combined > 0.0 {
                                    entries.push((c_idx as u32, combined));
                                }
                            }
                            fast_filled = true;
                            break;
                        }
                    }
                    if any_chunk && !fast_filled {
                        for j in j0..j1 {
                            let c_idx = ring_start + j;
                            let user_w = match weights {
                                Some(w) => w[c_idx],
                                None => 1.0,
                            };
                            let combined = user_w * cos_w;
                            if !combined.is_finite() || combined <= 0.0 {
                                continue;
                            }
                            let px = ring_pixel_lon((j as i64) + 1, nr, kshift);
                            for part in &parts[p_start..p_end] {
                                if point_in_part(spatial, part, px, lat, opts) {
                                    entries.push((c_idx as u32, combined));
                                    break;
                                }
                            }
                        }
                    }
                    j0 = j1;
                }
            }
            entries
        };

        if opts.parallel && n_regions >= 4 {
            (0..n_regions).into_par_iter().map(eval_region).collect()
        } else {
            (0..n_regions).map(eval_region).collect()
        }
    };

    let mut indptr = Vec::with_capacity(n_regions + 1);
    let mut total_nnz = 0usize;
    indptr.push(0);
    for entries in &per_region {
        total_nnz += entries.len();
        indptr.push(total_nnz);
    }
    let mut cell_indices = Vec::with_capacity(total_nnz);
    let mut plan_weights = Vec::with_capacity(total_nnz);
    for entries in per_region {
        for (c_idx, w) in entries {
            cell_indices.push(c_idx);
            plan_weights.push(w);
        }
    }
    Ok((n_cells, indptr, cell_indices, plan_weights))
}
