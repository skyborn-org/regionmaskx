//! Fast multi-pass coastal halo nearest-neighbor extrapolation for one-sided land/ocean grids.

use std::f64::consts::FRAC_1_SQRT_2;

use rayon::prelude::*;

use crate::CoreError;

trait HaloFloat: Copy + Send + Sync {
    fn to_f64(self) -> f64;
    fn from_f64(v: f64) -> Self;
    fn is_valid(self) -> bool;
}

impl HaloFloat for f64 {
    #[inline]
    fn to_f64(self) -> f64 {
        self
    }

    #[inline]
    fn from_f64(v: f64) -> Self {
        v
    }

    #[inline]
    fn is_valid(self) -> bool {
        self.is_finite()
    }
}

impl HaloFloat for f32 {
    #[inline]
    fn to_f64(self) -> f64 {
        self as f64
    }

    #[inline]
    fn from_f64(v: f64) -> Self {
        v as f32
    }

    #[inline]
    fn is_valid(self) -> bool {
        self.is_finite()
    }
}

const CARDINAL_OFFSETS: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
const DIAGONAL_OFFSETS: [(isize, isize); 4] = [(-1, -1), (-1, 1), (1, -1), (1, 1)];
const PAR_HALO_CELL_THRESHOLD: usize = 32_768;

#[inline]
fn fill_halo_cell<T: HaloFloat>(
    src: &[T],
    n_lat: usize,
    n_lon: usize,
    r: usize,
    c: usize,
    wrap_lon: bool,
    include_diag: bool,
) -> T {
    let cur = src[r * n_lon + c];
    if cur.is_valid() {
        return cur;
    }

    let r_i = r as isize;
    let c_i = c as isize;
    let n_lat_i = n_lat as isize;
    let n_lon_i = n_lon as isize;

    let mut w_sum = 0.0_f64;
    let mut v_sum = 0.0_f64;

    for &(dr, dc) in &CARDINAL_OFFSETS {
        let nr = r_i + dr;
        if nr < 0 || nr >= n_lat_i {
            continue;
        }
        let mut nc = c_i + dc;
        if wrap_lon {
            nc = nc.rem_euclid(n_lon_i);
        } else if nc < 0 || nc >= n_lon_i {
            continue;
        }
        let nv = src[(nr as usize) * n_lon + (nc as usize)];
        if nv.is_valid() {
            v_sum += nv.to_f64();
            w_sum += 1.0;
        }
    }

    if include_diag {
        for &(dr, dc) in &DIAGONAL_OFFSETS {
            let nr = r_i + dr;
            if nr < 0 || nr >= n_lat_i {
                continue;
            }
            let mut nc = c_i + dc;
            if wrap_lon {
                nc = nc.rem_euclid(n_lon_i);
            } else if nc < 0 || nc >= n_lon_i {
                continue;
            }
            let nv = src[(nr as usize) * n_lon + (nc as usize)];
            if nv.is_valid() {
                v_sum += nv.to_f64() * FRAC_1_SQRT_2;
                w_sum += FRAC_1_SQRT_2;
            }
        }
    }

    if w_sum > 0.0 {
        T::from_f64(v_sum / w_sum)
    } else {
        cur
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "2D coastal halo fill kernel takes explicit src/dst slices, grid dimensions, and boundary flags"
)]
fn fill_halo_slice<T: HaloFloat>(
    src: &[T],
    dst: &mut [T],
    n_lat: usize,
    n_lon: usize,
    iterations: usize,
    wrap_lon: bool,
    include_diag: bool,
    parallel_rows: bool,
) {
    let plane = n_lat * n_lon;
    let mut a = src.to_vec();
    let mut b = vec![T::from_f64(f64::NAN); plane];

    for iter_idx in 0..iterations {
        let (read_buf, write_buf) = if iter_idx % 2 == 0 {
            (&a, &mut b)
        } else {
            (&b, &mut a)
        };
        if parallel_rows {
            write_buf
                .par_chunks_exact_mut(n_lon)
                .enumerate()
                .for_each(|(r, out_row)| {
                    for (c, slot) in out_row.iter_mut().enumerate() {
                        *slot =
                            fill_halo_cell(read_buf, n_lat, n_lon, r, c, wrap_lon, include_diag);
                    }
                });
        } else {
            for (r, out_row) in write_buf.chunks_exact_mut(n_lon).enumerate() {
                for (c, slot) in out_row.iter_mut().enumerate() {
                    *slot = fill_halo_cell(read_buf, n_lat, n_lon, r, c, wrap_lon, include_diag);
                }
            }
        }
    }

    let final_buf = if iterations % 2 == 1 { &b } else { &a };
    dst.copy_from_slice(final_buf);
}

#[expect(
    clippy::too_many_arguments,
    reason = "generic coastal halo implementation takes explicit grid dimensions, iteration count, and connectivity flags"
)]
fn fill_coastal_halo_impl<T: HaloFloat>(
    data: &[T],
    leading_len: usize,
    n_lat: usize,
    n_lon: usize,
    iterations: usize,
    wrap_lon: bool,
    connectivity: u8,
    parallel: bool,
) -> Result<Vec<T>, CoreError> {
    if connectivity != 4 && connectivity != 8 {
        return Err(CoreError::InvalidGrid(format!(
            "connectivity must be 4 or 8, got {connectivity}"
        )));
    }
    let plane = n_lat
        .checked_mul(n_lon)
        .ok_or_else(|| CoreError::InvalidGrid("coastal halo spatial size overflow".to_string()))?;
    let expected = leading_len
        .checked_mul(plane)
        .ok_or_else(|| CoreError::InvalidGrid("coastal halo total size overflow".to_string()))?;
    if data.len() != expected {
        return Err(CoreError::InvalidGrid(format!(
            "data length ({}) does not match leading_len * n_lat * n_lon ({})",
            data.len(),
            expected
        )));
    }
    if iterations == 0 || leading_len == 0 || plane == 0 {
        return Ok(data.to_vec());
    }

    let include_diag = connectivity == 8;
    let mut out = vec![T::from_f64(f64::NAN); expected];
    let use_par = parallel && rayon::current_num_threads() > 1;

    if use_par && leading_len >= 2 && expected >= PAR_HALO_CELL_THRESHOLD {
        out.par_chunks_exact_mut(plane)
            .zip(data.par_chunks_exact(plane))
            .for_each(|(dst_slice, src_slice)| {
                fill_halo_slice(
                    src_slice,
                    dst_slice,
                    n_lat,
                    n_lon,
                    iterations,
                    wrap_lon,
                    include_diag,
                    false,
                );
            });
    } else {
        let par_rows = use_par && plane >= PAR_HALO_CELL_THRESHOLD;
        for (dst_slice, src_slice) in out.chunks_exact_mut(plane).zip(data.chunks_exact(plane)) {
            fill_halo_slice(
                src_slice,
                dst_slice,
                n_lat,
                n_lon,
                iterations,
                wrap_lon,
                include_diag,
                par_rows,
            );
        }
    }

    Ok(out)
}

/// Extrapolates finite coastal grid values outward by `iterations` grid-cell rings into `NaN`
/// cells using 4- or 8-connected inverse-distance neighbor averaging (`f64`).
#[expect(
    clippy::too_many_arguments,
    reason = "public f64 coastal halo API preserves flat data, grid dimensions, and halo fill parameters"
)]
pub fn fill_coastal_halo_f64(
    data: &[f64],
    leading_len: usize,
    n_lat: usize,
    n_lon: usize,
    iterations: usize,
    wrap_lon: bool,
    connectivity: u8,
    parallel: bool,
) -> Result<Vec<f64>, CoreError> {
    fill_coastal_halo_impl(
        data,
        leading_len,
        n_lat,
        n_lon,
        iterations,
        wrap_lon,
        connectivity,
        parallel,
    )
}

/// Extrapolates finite coastal grid values outward by `iterations` grid-cell rings into `NaN`
/// cells using 4- or 8-connected inverse-distance neighbor averaging (`f32`).
#[expect(
    clippy::too_many_arguments,
    reason = "public f32 coastal halo API preserves flat data, grid dimensions, and halo fill parameters"
)]
pub fn fill_coastal_halo_f32(
    data: &[f32],
    leading_len: usize,
    n_lat: usize,
    n_lon: usize,
    iterations: usize,
    wrap_lon: bool,
    connectivity: u8,
    parallel: bool,
) -> Result<Vec<f32>, CoreError> {
    fill_coastal_halo_impl(
        data,
        leading_len,
        n_lat,
        n_lon,
        iterations,
        wrap_lon,
        connectivity,
        parallel,
    )
}
