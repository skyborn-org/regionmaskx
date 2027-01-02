//! Compact 1-bit bitpacked `(ceil(n_regions / 8), *spatial_shape)` `u8` mask
//! and 2.5D `uint64` packed bitmask representations (`regionmask#418`).
//!
//! Layout convention: **LSB-first per byte** across regions:
//! region index `pos` resides in byte plane `pos >> 3` at bit `(pos & 7)` (`1u8 << (pos & 7)`).

use crate::parallel;

use crate::fractional::{
    active_curvilinear_min_frac_regions, active_rectilinear_min_frac_regions,
    mask_curvilinear_3d_bool_min_frac_subset_into, mask_rectilinear_3d_bool_min_frac_subset_into,
    validate_min_frac,
};
use crate::healpix::{
    active_healpix_bool_regions, active_healpix_bool_regions_decoded,
    mask_healpix_3d_bool_decoded_subset_into, mask_healpix_3d_bool_subset_into, validate_cell_ids,
    validate_nside_any, validate_nside_pow2, DecodedSubsetGrid,
};
use crate::scanline::{active_rectilinear_regions, mask_rectilinear_3d_bitpacked_subset_into};
use crate::unstructured::{
    active_curvilinear_bool_regions, active_unstructured_bool_regions,
    mask_curvilinear_3d_bool_subset_into, mask_unstructured_3d_bitpacked_subset_into,
};
use crate::{CoreError, MaskOptions, PreparedRegions};

const PAR_CELL_THRESHOLD: usize = 8192;
const SCRATCH_BUDGET_BYTES: usize = 16 * 1024 * 1024;

#[inline]
fn check_packed_len(packed: &[u8], n_regions: usize, plane: usize) -> Result<usize, CoreError> {
    let n_bytes = n_regions.div_ceil(8);
    let expected = n_bytes
        .checked_mul(plane)
        .ok_or_else(|| CoreError::InvalidGrid("bitpacked mask size overflow".to_string()))?;
    if packed.len() != expected {
        return Err(CoreError::InvalidGrid(format!(
            "bitpacked slice length ({}) does not match n_bytes * plane ({expected})",
            packed.len()
        )));
    }
    Ok(n_bytes)
}

#[inline]
fn last_byte_mask(n_regions: usize) -> u8 {
    let rem = n_regions & 7;
    if rem == 0 {
        0xFF
    } else {
        (1u8 << rem) - 1
    }
}

#[inline]
fn or_plane_into_bit_plane(dst: &mut [u8], src: &[u8], bit_mask: u8) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        if s != 0 {
            *d |= bit_mask;
        }
    }
}

/// Packs a dense `(n_regions, *spatial_shape)` `0`/`1` `u8` (boolean) mask into `(ceil(n_regions/8), *spatial_shape)`
/// LSB-first `u8` bitplanes.
pub fn pack_bool_3d(mask_u8: &[u8], n_regions: usize, plane: usize) -> Result<Vec<u8>, CoreError> {
    let expected = n_regions
        .checked_mul(plane)
        .ok_or_else(|| CoreError::InvalidGrid("3D mask size overflow".to_string()))?;
    if mask_u8.len() != expected {
        return Err(CoreError::InvalidGrid(format!(
            "mask length ({}) does not match n_regions * plane ({expected})",
            mask_u8.len()
        )));
    }
    let n_bytes = n_regions.div_ceil(8);
    let out_len = n_bytes
        .checked_mul(plane)
        .ok_or_else(|| CoreError::InvalidGrid("bitpacked mask size overflow".to_string()))?;
    let mut packed = vec![0u8; out_len];
    if out_len == 0 {
        return Ok(packed);
    }

    let pack_plane = |(byte_idx, byte_out): (usize, &mut [u8])| {
        let pos_start = byte_idx * 8;
        let pos_end = (pos_start + 8).min(n_regions);
        for pos in pos_start..pos_end {
            let bit_mask = 1u8 << (pos & 7);
            let src = &mask_u8[pos * plane..(pos + 1) * plane];
            or_plane_into_bit_plane(byte_out, src, bit_mask);
        }
    };

    if n_bytes >= 4 && parallel::current_num_threads() > 1 {
        parallel::par_for_each_chunk_mut(&mut packed, plane, |byte_idx, byte_out| {
            pack_plane((byte_idx, byte_out));
        });
    } else {
        for (byte_idx, byte_out) in packed.chunks_exact_mut(plane).enumerate() {
            pack_plane((byte_idx, byte_out));
        }
    }
    Ok(packed)
}

/// Unpacks a bitpacked `(ceil(n_regions/8), *spatial_shape)` `u8` mask back into a dense
/// `(n_regions, *spatial_shape)` `0`/`1` `u8` (boolean) mask.
pub fn unpack_bitpacked_3d(
    packed: &[u8],
    n_regions: usize,
    plane: usize,
) -> Result<Vec<u8>, CoreError> {
    check_packed_len(packed, n_regions, plane)?;
    let out_len = n_regions
        .checked_mul(plane)
        .ok_or_else(|| CoreError::InvalidGrid("unpacked 3D mask size overflow".to_string()))?;
    let mut out = vec![0u8; out_len];
    if out_len == 0 {
        return Ok(out);
    }

    let unpack_one = |(pos, dst): (usize, &mut [u8])| {
        let bit_mask = 1u8 << (pos & 7);
        let src = &packed[(pos >> 3) * plane..((pos >> 3) + 1) * plane];
        for (d, &p) in dst.iter_mut().zip(src.iter()) {
            *d = u8::from((p & bit_mask) != 0);
        }
    };

    if n_regions >= 4 && parallel::current_num_threads() > 1 {
        parallel::par_for_each_chunk_mut(&mut out, plane, |pos, dst| {
            unpack_one((pos, dst));
        });
    } else {
        for (pos, dst) in out.chunks_exact_mut(plane).enumerate() {
            unpack_one((pos, dst));
        }
    }
    Ok(out)
}

/// Unpacks a single region bit-plane `pos` (`0 <= pos < n_regions`) into a 2D/spatial `0`/`1` `u8`
/// array without materializing the other regions.
pub fn unpack_bitpacked_region(
    packed: &[u8],
    n_regions: usize,
    plane: usize,
    pos: usize,
) -> Result<Vec<u8>, CoreError> {
    check_packed_len(packed, n_regions, plane)?;
    if pos >= n_regions {
        return Err(CoreError::InvalidGrid(format!(
            "region position {pos} out of bounds for {n_regions} regions"
        )));
    }
    if plane == 0 {
        return Ok(Vec::new());
    }
    let bit_mask = 1u8 << (pos & 7);
    let src = &packed[(pos >> 3) * plane..((pos >> 3) + 1) * plane];
    let mut out = vec![0u8; plane];
    if plane >= PAR_CELL_THRESHOLD && parallel::current_num_threads() > 1 {
        const CHUNK: usize = 65_536;
        parallel::par_for_each_chunk_mut_and_ref(&mut out, CHUNK, src, CHUNK, |_, dst_c, src_c| {
            for (d, &p) in dst_c.iter_mut().zip(src_c.iter()) {
                *d = u8::from((p & bit_mask) != 0);
            }
        });
    } else {
        for (d, &p) in out.iter_mut().zip(src.iter()) {
            *d = u8::from((p & bit_mask) != 0);
        }
    }
    Ok(out)
}

/// Packs up to 64 bitpacked region planes into a single spatial `uint64` ("2.5D") bitmask array.
pub fn bitpacked_to_u64(
    packed: &[u8],
    n_regions: usize,
    plane: usize,
) -> Result<Vec<u64>, CoreError> {
    if n_regions > 64 {
        return Err(CoreError::InvalidGrid(format!(
            "cannot pack {n_regions} regions into a 64-bit uint64 bitmask (maximum 64)"
        )));
    }
    let n_bytes = check_packed_len(packed, n_regions, plane)?;
    if plane == 0 {
        return Ok(Vec::new());
    }
    let mut out = vec![0u64; plane];
    let mask_tail = last_byte_mask(n_regions);
    for byte_idx in 0..n_bytes {
        let shift = (byte_idx * 8) as u32;
        let byte_mask = if byte_idx + 1 == n_bytes {
            mask_tail
        } else {
            0xFF
        };
        let src = &packed[byte_idx * plane..(byte_idx + 1) * plane];
        for (d, &b) in out.iter_mut().zip(src.iter()) {
            *d |= (u64::from(b & byte_mask)) << shift;
        }
    }
    Ok(out)
}

/// Counts how many regions cover each grid cell using hardware `u8::count_ones()`.
pub fn bitpacked_count(
    packed: &[u8],
    n_regions: usize,
    plane: usize,
) -> Result<Vec<u16>, CoreError> {
    let n_bytes = check_packed_len(packed, n_regions, plane)?;
    if plane == 0 {
        return Ok(Vec::new());
    }
    let mut out = vec![0u16; plane];
    if n_regions == 0 {
        return Ok(out);
    }
    let mask_tail = last_byte_mask(n_regions);
    for byte_idx in 0..n_bytes {
        let byte_mask = if byte_idx + 1 == n_bytes {
            mask_tail
        } else {
            0xFF
        };
        let src = &packed[byte_idx * plane..(byte_idx + 1) * plane];
        for (d, &b) in out.iter_mut().zip(src.iter()) {
            *d += (b & byte_mask).count_ones() as u16;
        }
    }
    Ok(out)
}

/// Computes spatial logical-OR union (`0`/`1` `u8`) across all bitpacked regions.
pub fn bitpacked_any(packed: &[u8], n_regions: usize, plane: usize) -> Result<Vec<u8>, CoreError> {
    let n_bytes = check_packed_len(packed, n_regions, plane)?;
    if plane == 0 {
        return Ok(Vec::new());
    }
    let mut acc = vec![0u8; plane];
    if n_regions == 0 {
        return Ok(acc);
    }
    let mask_tail = last_byte_mask(n_regions);
    for byte_idx in 0..n_bytes {
        let byte_mask = if byte_idx + 1 == n_bytes {
            mask_tail
        } else {
            0xFF
        };
        let src = &packed[byte_idx * plane..(byte_idx + 1) * plane];
        for (d, &b) in acc.iter_mut().zip(src.iter()) {
            *d |= b & byte_mask;
        }
    }
    for d in &mut acc {
        *d = u8::from(*d != 0);
    }
    Ok(acc)
}

/// Flattens a bitpacked mask into a 2D `i32` mask using the lowest-index hitting region per cell.
pub fn bitpacked_to_2d_i32(
    packed: &[u8],
    region_numbers: &[i32],
    plane: usize,
    fill_value: i32,
) -> Result<Vec<i32>, CoreError> {
    let n_regions = region_numbers.len();
    let n_bytes = check_packed_len(packed, n_regions, plane)?;
    if plane == 0 {
        return Ok(Vec::new());
    }
    let mut out = vec![fill_value; plane];
    if n_regions == 0 {
        return Ok(out);
    }
    let mask_tail = last_byte_mask(n_regions);

    for (cell_idx, dst) in out.iter_mut().enumerate() {
        for byte_idx in 0..n_bytes {
            let mask = if byte_idx + 1 == n_bytes {
                mask_tail
            } else {
                0xFF
            };
            let byte = packed[byte_idx * plane + cell_idx] & mask;
            if byte != 0 {
                let pos = byte_idx * 8 + (byte.trailing_zeros() as usize);
                if let Some(&num) = region_numbers.get(pos) {
                    *dst = num;
                }
                break;
            }
        }
    }
    Ok(out)
}

fn fill_bitpacked_via_batches<F>(
    indices: &[usize],
    plane: usize,
    out: &mut [u8],
    mut eval_batch: F,
) -> Result<(), CoreError>
where
    F: FnMut(&[usize], &mut [u8]) -> Result<(), CoreError>,
{
    let n_sub = indices.len();
    if n_sub == 0 || plane == 0 {
        return Ok(());
    }
    let batch_k = (SCRATCH_BUDGET_BYTES / plane.max(1)).clamp(1, 8);
    let mut scratch = vec![0u8; batch_k * plane];
    for (chunk_idx, sub_chunk) in indices.chunks(batch_k).enumerate() {
        let buf = &mut scratch[..sub_chunk.len() * plane];
        eval_batch(sub_chunk, buf)?;
        let base_pos = chunk_idx * batch_k;
        for (k, _) in sub_chunk.iter().enumerate() {
            let pos = base_pos + k;
            let bit_mask = 1u8 << (pos & 7);
            let byte_idx = pos >> 3;
            let dst = &mut out[byte_idx * plane..(byte_idx + 1) * plane];
            let src = &buf[k * plane..(k + 1) * plane];
            or_plane_into_bit_plane(dst, src, bit_mask);
        }
    }
    Ok(())
}

/// Computes dense bitpacked 3D mask over 1D rectilinear coordinates.
pub fn mask_rectilinear_3d_bitpacked(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    min_frac: Option<f64>,
    opts: MaskOptions,
) -> Result<Vec<u8>, CoreError> {
    if let Some(mf) = min_frac {
        validate_min_frac(mf)?;
    }
    let plane = lat
        .len()
        .checked_mul(lon.len())
        .ok_or_else(|| CoreError::InvalidGrid("grid plane size overflow".to_string()))?;

    let n_regions = regions.len();
    let n_bytes = n_regions.div_ceil(8);
    let total = n_bytes
        .checked_mul(plane)
        .ok_or_else(|| CoreError::InvalidGrid("bitpacked mask size overflow".to_string()))?;
    let mut out = vec![0u8; total];
    if let Some(mf) = min_frac {
        let all_idx: Vec<usize> = (0..n_regions).collect();
        fill_bitpacked_via_batches(&all_idx, plane, &mut out, |sub, buf| {
            mask_rectilinear_3d_bool_min_frac_subset_into(regions, lon, lat, mf, opts, sub, buf)
        })?;
    } else {
        mask_rectilinear_3d_bitpacked_subset_into(regions, lon, lat, opts, None, &mut out)?;
    }
    Ok(out)
}

/// Computes active-only (`drop=True`) bitpacked 3D mask over 1D rectilinear coordinates.
pub fn mask_rectilinear_3d_bitpacked_active(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    min_frac: Option<f64>,
    opts: MaskOptions,
) -> Result<(Vec<usize>, Vec<u8>), CoreError> {
    if let Some(mf) = min_frac {
        validate_min_frac(mf)?;
    }
    let plane = lat
        .len()
        .checked_mul(lon.len())
        .ok_or_else(|| CoreError::InvalidGrid("grid plane size overflow".to_string()))?;

    let active = if let Some(mf) = min_frac {
        active_rectilinear_min_frac_regions(regions, lon, lat, mf, opts)?
    } else {
        active_rectilinear_regions(regions, lon, lat, opts)?
    };
    if active.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let n_bytes = active.len().div_ceil(8);
    let total = n_bytes
        .checked_mul(plane)
        .ok_or_else(|| CoreError::InvalidGrid("bitpacked mask size overflow".to_string()))?;
    let mut out = vec![0u8; total];
    if let Some(mf) = min_frac {
        fill_bitpacked_via_batches(&active, plane, &mut out, |sub, buf| {
            mask_rectilinear_3d_bool_min_frac_subset_into(regions, lon, lat, mf, opts, sub, buf)
        })?;
    } else {
        mask_rectilinear_3d_bitpacked_subset_into(
            regions,
            lon,
            lat,
            opts,
            Some(&active),
            &mut out,
        )?;
    }
    Ok((active, out))
}

/// Computes dense bitpacked 3D mask over 2D curvilinear coordinates (optional `lon_b`/`lat_b` for `min_frac`).
pub fn mask_curvilinear_3d_bitpacked(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    bounds_2d: Option<(&[f64], &[f64])>,
    shape: (usize, usize),
    min_frac: Option<f64>,
    opts: MaskOptions,
) -> Result<Vec<u8>, CoreError> {
    if let Some(mf) = min_frac {
        validate_min_frac(mf)?;
    }
    let plane = shape
        .0
        .checked_mul(shape.1)
        .ok_or_else(|| CoreError::InvalidGrid("curvilinear grid size overflow".to_string()))?;

    let n_regions = regions.len();
    let n_bytes = n_regions.div_ceil(8);
    let total = n_bytes
        .checked_mul(plane)
        .ok_or_else(|| CoreError::InvalidGrid("bitpacked mask size overflow".to_string()))?;
    let mut out = vec![0u8; total];
    let all_idx: Vec<usize> = (0..n_regions).collect();
    if let Some(mf) = min_frac {
        let (lb, pb) = bounds_2d.ok_or_else(|| {
            CoreError::InvalidGrid("min_frac curvilinear requires corner bounds".to_string())
        })?;
        fill_bitpacked_via_batches(&all_idx, plane, &mut out, |sub, buf| {
            mask_curvilinear_3d_bool_min_frac_subset_into(
                regions, lb, pb, shape, mf, opts, sub, buf,
            )
        })?;
    } else {
        fill_bitpacked_via_batches(&all_idx, plane, &mut out, |sub, buf| {
            mask_curvilinear_3d_bool_subset_into(regions, lon, lat, shape, opts, sub, buf)
        })?;
    }
    Ok(out)
}

/// Computes active-only (`drop=True`) bitpacked 3D mask over 2D curvilinear coordinates.
pub fn mask_curvilinear_3d_bitpacked_active(
    regions: &PreparedRegions,
    lon: &[f64],
    lat: &[f64],
    bounds_2d: Option<(&[f64], &[f64])>,
    shape: (usize, usize),
    min_frac: Option<f64>,
    opts: MaskOptions,
) -> Result<(Vec<usize>, Vec<u8>), CoreError> {
    if let Some(mf) = min_frac {
        validate_min_frac(mf)?;
    }
    let plane = shape
        .0
        .checked_mul(shape.1)
        .ok_or_else(|| CoreError::InvalidGrid("curvilinear grid size overflow".to_string()))?;

    let active = if let Some(mf) = min_frac {
        let (lb, pb) = bounds_2d.ok_or_else(|| {
            CoreError::InvalidGrid("min_frac curvilinear requires corner bounds".to_string())
        })?;
        active_curvilinear_min_frac_regions(regions, lb, pb, shape, mf, opts)?
    } else {
        active_curvilinear_bool_regions(regions, lon, lat, shape, opts)?
    };
    if active.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let n_bytes = active.len().div_ceil(8);
    let total = n_bytes
        .checked_mul(plane)
        .ok_or_else(|| CoreError::InvalidGrid("bitpacked mask size overflow".to_string()))?;
    let mut out = vec![0u8; total];
    if let Some(mf) = min_frac {
        let (lb, pb) = bounds_2d.ok_or_else(|| {
            CoreError::InvalidGrid("min_frac curvilinear requires corner bounds".to_string())
        })?;
        fill_bitpacked_via_batches(&active, plane, &mut out, |sub, buf| {
            mask_curvilinear_3d_bool_min_frac_subset_into(
                regions, lb, pb, shape, mf, opts, sub, buf,
            )
        })?;
    } else {
        fill_bitpacked_via_batches(&active, plane, &mut out, |sub, buf| {
            mask_curvilinear_3d_bool_subset_into(regions, lon, lat, shape, opts, sub, buf)
        })?;
    }
    Ok((active, out))
}

/// Computes dense bitpacked 2D `(ceil(n_regions/8), n_cells)` mask over 1D unstructured points.
pub fn mask_unstructured_3d_bitpacked(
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
    let n = lon.len();
    let n_regions = regions.len();
    let n_bytes = n_regions.div_ceil(8);
    let total = n_bytes
        .checked_mul(n)
        .ok_or_else(|| CoreError::InvalidGrid("bitpacked mask size overflow".to_string()))?;
    let mut out = vec![0u8; total];
    mask_unstructured_3d_bitpacked_subset_into(regions, lon, lat, opts, None, &mut out)?;
    Ok(out)
}

/// Computes active-only (`drop=True`) bitpacked mask over 1D unstructured points.
pub fn mask_unstructured_3d_bitpacked_active(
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
    let active = active_unstructured_bool_regions(regions, lon, lat, opts)?;
    if active.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let n_bytes = active.len().div_ceil(8);
    let total = n_bytes
        .checked_mul(n)
        .ok_or_else(|| CoreError::InvalidGrid("bitpacked mask size overflow".to_string()))?;
    let mut out = vec![0u8; total];
    mask_unstructured_3d_bitpacked_subset_into(regions, lon, lat, opts, Some(&active), &mut out)?;
    Ok((active, out))
}

fn healpix_n_cells(nside: u64, nest: bool, cell_ids: Option<&[u64]>) -> Result<usize, CoreError> {
    if nest {
        validate_nside_pow2(nside)?;
    } else {
        validate_nside_any(nside)?;
    }
    match cell_ids {
        Some(ids) => {
            validate_cell_ids(nside, ids)?;
            Ok(ids.len())
        }
        None => usize::try_from(12 * nside * nside).map_err(|_| {
            CoreError::InvalidGrid(
                "full-sky HEALPix pixel count exceeds addressable memory".to_string(),
            )
        }),
    }
}

/// Computes dense bitpacked 2D `(ceil(n_regions/8), n_cells)` mask over HEALPix pixels.
pub fn mask_healpix_3d_bitpacked(
    regions: &PreparedRegions,
    nside: u64,
    nest: bool,
    cell_ids: Option<&[u64]>,
    opts: MaskOptions,
) -> Result<Vec<u8>, CoreError> {
    let n_cells = healpix_n_cells(nside, nest, cell_ids)?;
    let n_regions = regions.len();
    let n_bytes = n_regions.div_ceil(8);
    let total = n_bytes
        .checked_mul(n_cells)
        .ok_or_else(|| CoreError::InvalidGrid("bitpacked mask size overflow".to_string()))?;
    let mut out = vec![0u8; total];
    if n_regions == 0 || n_cells == 0 {
        return Ok(out);
    }
    let all_idx: Vec<usize> = (0..n_regions).collect();
    if let Some(ids) = cell_ids {
        let grid = DecodedSubsetGrid::decode(nside, nest, ids, opts.parallel);
        fill_bitpacked_via_batches(&all_idx, n_cells, &mut out, |sub, buf| {
            mask_healpix_3d_bool_decoded_subset_into(regions, &grid, opts, Some(sub), buf)
        })?;
    } else {
        fill_bitpacked_via_batches(&all_idx, n_cells, &mut out, |sub, buf| {
            mask_healpix_3d_bool_subset_into(regions, nside, nest, None, opts, sub, buf)
        })?;
    }
    Ok(out)
}

/// Computes active-only (`drop=True`) bitpacked mask over HEALPix pixels.
pub fn mask_healpix_3d_bitpacked_active(
    regions: &PreparedRegions,
    nside: u64,
    nest: bool,
    cell_ids: Option<&[u64]>,
    opts: MaskOptions,
) -> Result<(Vec<usize>, Vec<u8>), CoreError> {
    let n_cells = healpix_n_cells(nside, nest, cell_ids)?;
    if regions.is_empty() || n_cells == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if let Some(ids) = cell_ids {
        let grid = DecodedSubsetGrid::decode(nside, nest, ids, opts.parallel);
        let active = active_healpix_bool_regions_decoded(regions, &grid, opts);
        if active.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let n_bytes = active.len().div_ceil(8);
        let total = n_bytes
            .checked_mul(n_cells)
            .ok_or_else(|| CoreError::InvalidGrid("bitpacked mask size overflow".to_string()))?;
        let mut out = vec![0u8; total];
        fill_bitpacked_via_batches(&active, n_cells, &mut out, |sub, buf| {
            mask_healpix_3d_bool_decoded_subset_into(regions, &grid, opts, Some(sub), buf)
        })?;
        return Ok((active, out));
    }
    let active = active_healpix_bool_regions(regions, nside, nest, None, opts)?;
    if active.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let n_bytes = active.len().div_ceil(8);
    let total = n_bytes
        .checked_mul(n_cells)
        .ok_or_else(|| CoreError::InvalidGrid("bitpacked mask size overflow".to_string()))?;
    let mut out = vec![0u8; total];
    fill_bitpacked_via_batches(&active, n_cells, &mut out, |sub, buf| {
        mask_healpix_3d_bool_subset_into(regions, nside, nest, None, opts, sub, buf)
    })?;
    Ok((active, out))
}
