//! Fused sparse regional weighted reductions (`Mean`, `Sum`, `Count`) over
//! rectilinear, curvilinear, and unstructured grids without intermediate `.where()` copies.

use std::f64::consts::PI;

use rayon::prelude::*;

use crate::fractional::mask_rectilinear_3d_sparse_frac;
use crate::scanline::{mask_rectilinear_3d_sparse_bool, point_in_part};
use crate::unstructured::{tile_strictly_inside_part, CurvilinearTileBox, TILE_DIM};
use crate::{CoreError, MaskOptions, PreparedRegions, ReductionKind, SparseMask3D};

const DEG2RAD: f64 = PI / 180.0;
const UNSTRUCTURED_PLAN_CHUNK: usize = 64;
const REDUCE_PAR_NNZ_THRESHOLD: usize = 16_384;
const REDUCE_REGION_PAR_CHUNK: usize = 16_384;

/// Trait abstracting `f32` and `f64` input sample slices for zero-copy reduction.
pub trait SampleFloat: Copy + Sync {
    fn to_f64(self) -> f64;
}

impl SampleFloat for f64 {
    #[inline]
    fn to_f64(self) -> f64 {
        self
    }
}

impl SampleFloat for f32 {
    #[inline]
    fn to_f64(self) -> f64 {
        self as f64
    }
}

/// Prebuilt sparse `(region_id, flat_cell_idx, weight)` reduction plan in CSR layout.
///
/// Build once per `(regions, grid, weights)` combination and reuse across arbitrary
/// leading dimensions `(..., n_cells)` (`time`, `member`, `level`, etc.).
#[derive(Debug, Clone, PartialEq)]
pub struct ReductionPlan {
    pub n_regions: usize,
    pub n_cells: usize,
    pub indptr: Vec<usize>,
    pub cell_indices: Vec<u32>,
    pub weights: Vec<f64>,
}

impl ReductionPlan {
    /// Returns an empty reduction plan with zero active cells.
    pub fn empty(n_regions: usize, n_cells: usize) -> Self {
        Self {
            n_regions,
            n_cells,
            indptr: vec![0; n_regions + 1],
            cell_indices: Vec::new(),
            weights: Vec::new(),
        }
    }

    /// Returns total number of `(region, cell)` entries in the sparse plan.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.cell_indices.len()
    }

    /// Converts a [`SparseMask3D`] into a [`ReductionPlan`], optionally multiplying by
    /// `cos(lat)` and/or user cell/latitude weights.
    ///
    /// For rectilinear masks (`n_lat * n_lon`), `lat` may have length `n_lat` (broadcast
    /// across `n_lon`) or `n_lat * n_lon`. `weights` may have length `n_lat * n_lon` or `n_lat`.
    pub fn from_sparse_mask(
        sparse: &SparseMask3D,
        lat: Option<&[f64]>,
        weights: Option<&[f64]>,
        cos_lat: bool,
    ) -> Result<Self, CoreError> {
        let n_regions = sparse.n_regions;
        let n_lat = sparse.n_lat;
        let n_lon = sparse.n_lon;
        let n_cells = n_lat
            .checked_mul(n_lon)
            .ok_or_else(|| CoreError::InvalidGrid("grid cell count overflow".to_string()))?;

        enum WeightMode<'a> {
            Unit,
            PerCell(&'a [f64]),
            PerLat(&'a [f64]),
        }

        let w_mode = match weights {
            None => WeightMode::Unit,
            Some(w) if w.len() == n_cells => WeightMode::PerCell(w),
            Some(w) if w.len() == n_lat && n_lat > 0 => WeightMode::PerLat(w),
            Some(w) => {
                return Err(CoreError::InvalidGrid(format!(
                    "weights length ({}) must match n_cells ({}) or n_lat ({})",
                    w.len(),
                    n_cells,
                    n_lat
                )));
            }
        };

        enum LatMode<'a> {
            None,
            PerCell(&'a [f64]),
            PerLat(&'a [f64]),
        }

        let l_mode = if cos_lat {
            match lat {
                Some(l) if l.len() == n_cells => LatMode::PerCell(l),
                Some(l) if l.len() == n_lat && n_lat > 0 => LatMode::PerLat(l),
                Some(l) => {
                    return Err(CoreError::InvalidGrid(format!(
                        "lat length ({}) must match n_cells ({}) or n_lat ({}) for cos_lat",
                        l.len(),
                        n_cells,
                        n_lat
                    )));
                }
                None => {
                    return Err(CoreError::InvalidGrid(
                        "lat slice is required when cos_lat is enabled".to_string(),
                    ));
                }
            }
        } else {
            LatMode::None
        };

        let mut indptr = Vec::with_capacity(n_regions + 1);
        let mut cell_indices = Vec::with_capacity(sparse.nnz());
        let mut plan_weights = Vec::with_capacity(sparse.nnz());
        indptr.push(0);

        for r in 0..n_regions {
            let start = sparse.indptr[r];
            let end = sparse.indptr[r + 1];
            for k in start..end {
                let cell = sparse.cell_indices[k];
                let c_idx = cell as usize;
                let mask_w = match &sparse.weights {
                    Some(ws) => ws[k] as f64,
                    None => 1.0,
                };
                if !mask_w.is_finite() || mask_w <= 0.0 {
                    continue;
                }
                let user_w = match w_mode {
                    WeightMode::Unit => 1.0,
                    WeightMode::PerCell(w) => w[c_idx],
                    WeightMode::PerLat(w) => w[c_idx / n_lon],
                };
                if !user_w.is_finite() || user_w <= 0.0 {
                    continue;
                }
                let cos_w = match l_mode {
                    LatMode::None => 1.0,
                    LatMode::PerCell(l) => (l[c_idx] * DEG2RAD).cos().max(0.0),
                    LatMode::PerLat(l) => (l[c_idx / n_lon] * DEG2RAD).cos().max(0.0),
                };
                let combined = mask_w * user_w * cos_w;
                if combined.is_finite() && combined > 0.0 {
                    cell_indices.push(cell);
                    plan_weights.push(combined);
                }
            }
            indptr.push(cell_indices.len());
        }

        Ok(Self {
            n_regions,
            n_cells,
            indptr,
            cell_indices,
            weights: plan_weights,
        })
    }

    /// Builds a sparse reduction plan over a 1D rectilinear `(lon, lat)` grid.
    pub fn build_rectilinear(
        regions: &PreparedRegions,
        lon: &[f64],
        lat: &[f64],
        weights: Option<&[f64]>,
        fractional: bool,
        cos_lat: bool,
        opts: MaskOptions,
    ) -> Result<Self, CoreError> {
        let sparse = if fractional {
            mask_rectilinear_3d_sparse_frac(regions, lon, lat, opts)?
        } else {
            mask_rectilinear_3d_sparse_bool(regions, lon, lat, opts)?
        };
        Self::from_sparse_mask(&sparse, Some(lat), weights, cos_lat)
    }

    /// Builds a sparse reduction plan over arbitrary 1D unstructured `(ncells,)` coordinates.
    pub fn build_unstructured(
        regions: &PreparedRegions,
        lon: &[f64],
        lat: &[f64],
        weights: Option<&[f64]>,
        cos_lat: bool,
        opts: MaskOptions,
    ) -> Result<Self, CoreError> {
        if lon.len() != lat.len() {
            return Err(CoreError::InvalidGrid(format!(
                "unstructured lon ({}) and lat ({}) lengths differ",
                lon.len(),
                lat.len()
            )));
        }
        let n_cells = lon.len();
        if n_cells > u32::MAX as usize {
            return Err(CoreError::InvalidGrid(
                "unstructured cell count exceeds u32::MAX".to_string(),
            ));
        }
        if let Some(w) = weights {
            if w.len() != n_cells {
                return Err(CoreError::InvalidGrid(format!(
                    "weights length ({}) does not match n_cells ({})",
                    w.len(),
                    n_cells
                )));
            }
        }
        let n_regions = regions.len();
        if n_regions == 0 || n_cells == 0 {
            return Ok(Self::empty(n_regions, n_cells));
        }

        let spatial = regions.spatial_index();
        let n_chunks = n_cells.div_ceil(UNSTRUCTURED_PLAN_CHUNK);

        let eval_chunk = |chunk_idx: usize| -> Vec<(u32, u32, f64)> {
            let start = chunk_idx * UNSTRUCTURED_PLAN_CHUNK;
            let end = (start + UNSTRUCTURED_PLAN_CHUNK).min(n_cells);
            let mut candidates = Vec::new();
            let mut hit_regions = Vec::new();
            let mut out = Vec::new();

            for c_idx in start..end {
                let px = lon[c_idx];
                let py = lat[c_idx];
                if !px.is_finite() || !py.is_finite() {
                    continue;
                }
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

        let chunk_hits: Vec<Vec<(u32, u32, f64)>> = if opts.parallel && n_cells >= 4096 {
            (0..n_chunks).into_par_iter().map(eval_chunk).collect()
        } else {
            (0..n_chunks).map(eval_chunk).collect()
        };

        let mut counts = vec![0usize; n_regions];
        for hits in &chunk_hits {
            for &(r_idx, _, _) in hits {
                counts[r_idx as usize] += 1;
            }
        }
        let mut indptr = Vec::with_capacity(n_regions + 1);
        let mut total_nnz = 0usize;
        indptr.push(0);
        for &c in &counts {
            total_nnz += c;
            indptr.push(total_nnz);
        }

        let mut cell_indices = vec![0u32; total_nnz];
        let mut plan_weights = vec![0.0f64; total_nnz];
        let mut write_pos = indptr[..n_regions].to_vec();

        for hits in chunk_hits {
            for (r_idx, c_idx, w) in hits {
                let pos = write_pos[r_idx as usize];
                cell_indices[pos] = c_idx;
                plan_weights[pos] = w;
                write_pos[r_idx as usize] += 1;
            }
        }

        Ok(Self {
            n_regions,
            n_cells,
            indptr,
            cell_indices,
            weights: plan_weights,
        })
    }

    /// Builds a sparse reduction plan over 2D curvilinear `(nlat, nlon)` coordinates,
    /// using `8x8` tile spatial coherence and polygon-interior fast-fill while preserving overlaps.
    pub fn build_curvilinear(
        regions: &PreparedRegions,
        lon: &[f64],
        lat: &[f64],
        shape: (usize, usize),
        weights: Option<&[f64]>,
        cos_lat: bool,
        opts: MaskOptions,
    ) -> Result<Self, CoreError> {
        let (n_lat, n_lon) = shape;
        let n_cells = n_lat
            .checked_mul(n_lon)
            .ok_or_else(|| CoreError::InvalidGrid("curvilinear shape overflow".to_string()))?;
        if lon.len() != n_cells || lat.len() != n_cells {
            return Err(CoreError::InvalidGrid(
                "curvilinear lon/lat lengths do not match shape".to_string(),
            ));
        }
        if n_cells > u32::MAX as usize {
            return Err(CoreError::InvalidGrid(
                "curvilinear cell count exceeds u32::MAX".to_string(),
            ));
        }
        if let Some(w) = weights {
            if w.len() != n_cells {
                return Err(CoreError::InvalidGrid(format!(
                    "weights length ({}) does not match n_cells ({})",
                    w.len(),
                    n_cells
                )));
            }
        }
        let n_regions = regions.len();
        if n_regions == 0 || n_cells == 0 {
            return Ok(Self::empty(n_regions, n_cells));
        }

        let spatial = regions.spatial_index();
        let n_tile_rows = n_lat.div_ceil(TILE_DIM);

        let eval_tile_row = |tr: usize| -> Vec<(u32, u32, f64)> {
            let r0 = tr * TILE_DIM;
            let r1 = (r0 + TILE_DIM).min(n_lat);
            let rows_in_strip = r1 - r0;
            let mut candidates = Vec::new();
            let mut reg_parts: Vec<(u32, u32)> = Vec::new();
            let mut out = Vec::new();

            let mut c0 = 0usize;
            while c0 < n_lon {
                let c1 = (c0 + TILE_DIM).min(n_lon);
                let cols_in_tile = c1 - c0;
                let tile = CurvilinearTileBox::compute(lon, lat, n_lon, r0, r1, c0, c1);
                if !tile.any_finite {
                    c0 = c1;
                    continue;
                }

                let mut valid_mask = 0u64;
                let mut cell_weights = [0.0f64; TILE_DIM * TILE_DIM];
                let mut cell_indices_local = [0u32; TILE_DIM * TILE_DIM];
                let mut cell_lons = [0.0f64; TILE_DIM * TILE_DIM];
                let mut cell_lats = [0.0f64; TILE_DIM * TILE_DIM];

                for lr in 0..rows_in_strip {
                    let row_base = (r0 + lr) * n_lon;
                    let local_row_base = lr * cols_in_tile;
                    for lc in 0..cols_in_tile {
                        let c_idx = row_base + c0 + lc;
                        let px = lon[c_idx];
                        let py = lat[c_idx];
                        if !px.is_finite() || !py.is_finite() {
                            continue;
                        }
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
                        let bit = local_row_base + lc;
                        valid_mask |= 1u64 << bit;
                        cell_weights[bit] = combined;
                        cell_indices_local[bit] = c_idx as u32;
                        cell_lons[bit] = px;
                        cell_lats[bit] = py;
                    }
                }

                if valid_mask == 0 {
                    c0 = c1;
                    continue;
                }

                if tile.straddles_antimeridian && opts.wrap_lon {
                    spatial.query_candidates_into(
                        -180.0,
                        tile.bbox.min_lat,
                        180.0,
                        tile.bbox.max_lat,
                        true,
                        &mut candidates,
                    );
                } else {
                    spatial.query_candidates_into(
                        tile.bbox.min_lon,
                        tile.bbox.min_lat,
                        tile.bbox.max_lon,
                        tile.bbox.max_lat,
                        opts.wrap_lon,
                        &mut candidates,
                    );
                }

                if candidates.is_empty() {
                    c0 = c1;
                    continue;
                }

                let parts = spatial.parts();
                reg_parts.clear();
                for &p_idx in &candidates {
                    reg_parts.push((parts[p_idx as usize].region_idx, p_idx));
                }
                reg_parts.sort_unstable();

                let mut i = 0usize;
                while i < reg_parts.len() {
                    let r_idx = reg_parts[i].0;
                    let mut hit_mask = 0u64;
                    while i < reg_parts.len() && reg_parts[i].0 == r_idx {
                        if hit_mask != valid_mask {
                            let part = &parts[reg_parts[i].1 as usize];
                            if tile.can_fast_fill()
                                && tile_strictly_inside_part(spatial, part, tile.bbox, opts)
                            {
                                hit_mask = valid_mask;
                            } else {
                                let mut rem = valid_mask & !hit_mask;
                                while rem != 0 {
                                    let bit = rem.trailing_zeros() as usize;
                                    rem &= rem - 1;
                                    if point_in_part(
                                        spatial,
                                        part,
                                        cell_lons[bit],
                                        cell_lats[bit],
                                        opts,
                                    ) {
                                        hit_mask |= 1u64 << bit;
                                    }
                                }
                            }
                        }
                        i += 1;
                    }
                    let mut hits = hit_mask;
                    while hits != 0 {
                        let bit = hits.trailing_zeros() as usize;
                        hits &= hits - 1;
                        out.push((r_idx, cell_indices_local[bit], cell_weights[bit]));
                    }
                }

                c0 = c1;
            }
            out
        };

        let strip_hits: Vec<Vec<(u32, u32, f64)>> = if opts.parallel && n_cells >= 4096 {
            (0..n_tile_rows).into_par_iter().map(eval_tile_row).collect()
        } else {
            (0..n_tile_rows).map(eval_tile_row).collect()
        };

        let mut per_region: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n_regions];
        for hits in strip_hits {
            for (r_idx, c_idx, w) in hits {
                per_region[r_idx as usize].push((c_idx, w));
            }
        }

        let mut indptr = Vec::with_capacity(n_regions + 1);
        let mut total_nnz = 0usize;
        indptr.push(0);
        for entries in &mut per_region {
            if entries.len() > 1 && entries.windows(2).any(|w| w[0].0 >= w[1].0) {
                entries.sort_unstable_by_key(|&(c, _)| c);
            }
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

        Ok(Self {
            n_regions,
            n_cells,
            indptr,
            cell_indices,
            weights: plan_weights,
        })
    }

    /// Streams `data` of shape `(leading_len, n_cells)` into pre-allocated `out` of shape
    /// `(leading_len, n_regions)` with zero heap allocations.
    pub fn reduce_f64_into(
        &self,
        data: &[f64],
        leading_len: usize,
        kind: ReductionKind,
        out: &mut [f64],
        parallel: bool,
    ) -> Result<(), CoreError> {
        self.reduce_slice_into(data, leading_len, kind, out, parallel)
    }

    /// Streams `f32` `data` of shape `(leading_len, n_cells)` into pre-allocated `f64` `out`
    /// of shape `(leading_len, n_regions)` with `f64` accumulation and zero heap allocations.
    pub fn reduce_f32_into(
        &self,
        data: &[f32],
        leading_len: usize,
        kind: ReductionKind,
        out: &mut [f64],
        parallel: bool,
    ) -> Result<(), CoreError> {
        self.reduce_slice_into(data, leading_len, kind, out, parallel)
    }

    /// Allocates and returns `(leading_len, n_regions)` reduction output from `f64` input.
    pub fn reduce_f64(
        &self,
        data: &[f64],
        leading_len: usize,
        kind: ReductionKind,
        parallel: bool,
    ) -> Result<Vec<f64>, CoreError> {
        let out_len = leading_len
            .checked_mul(self.n_regions)
            .ok_or_else(|| CoreError::InvalidGrid("output length overflow".to_string()))?;
        let mut out = vec![0.0f64; out_len];
        self.reduce_slice_into(data, leading_len, kind, &mut out, parallel)?;
        Ok(out)
    }

    /// Allocates and returns `(leading_len, n_regions)` reduction output from `f32` input.
    pub fn reduce_f32(
        &self,
        data: &[f32],
        leading_len: usize,
        kind: ReductionKind,
        parallel: bool,
    ) -> Result<Vec<f64>, CoreError> {
        let out_len = leading_len
            .checked_mul(self.n_regions)
            .ok_or_else(|| CoreError::InvalidGrid("output length overflow".to_string()))?;
        let mut out = vec![0.0f64; out_len];
        self.reduce_slice_into(data, leading_len, kind, &mut out, parallel)?;
        Ok(out)
    }

    fn reduce_slice_into<T: SampleFloat>(
        &self,
        data: &[T],
        leading_len: usize,
        kind: ReductionKind,
        out: &mut [f64],
        parallel: bool,
    ) -> Result<(), CoreError> {
        let expected_in = leading_len
            .checked_mul(self.n_cells)
            .ok_or_else(|| CoreError::InvalidGrid("input data length overflow".to_string()))?;
        if data.len() != expected_in {
            return Err(CoreError::InvalidGrid(format!(
                "data length ({}) does not match leading_len * n_cells ({})",
                data.len(),
                expected_in
            )));
        }
        let expected_out = leading_len
            .checked_mul(self.n_regions)
            .ok_or_else(|| CoreError::InvalidGrid("output length overflow".to_string()))?;
        if out.len() != expected_out {
            return Err(CoreError::InvalidGrid(format!(
                "output slice length ({}) does not match leading_len * n_regions ({})",
                out.len(),
                expected_out
            )));
        }
        if leading_len == 0 || self.n_regions == 0 {
            return Ok(());
        }
        if self.n_cells == 0 {
            let fill = match kind {
                ReductionKind::Mean => f64::NAN,
                ReductionKind::Sum | ReductionKind::Count => 0.0,
            };
            out.fill(fill);
            return Ok(());
        }

        let reduce_one_region = |grid: &[T], r: usize| -> f64 {
            let start = self.indptr[r];
            let end = self.indptr[r + 1];
            match kind {
                ReductionKind::Mean => {
                    let mut num = 0.0_f64;
                    let mut den = 0.0_f64;
                    for (&idx, &w) in self.cell_indices[start..end]
                        .iter()
                        .zip(&self.weights[start..end])
                    {
                        let v = grid[idx as usize].to_f64();
                        if !v.is_nan() {
                            num += v * w;
                            den += w;
                        }
                    }
                    if den > 0.0 {
                        num / den
                    } else {
                        f64::NAN
                    }
                }
                ReductionKind::Sum => {
                    let mut sum = 0.0_f64;
                    for (&idx, &w) in self.cell_indices[start..end]
                        .iter()
                        .zip(&self.weights[start..end])
                    {
                        let v = grid[idx as usize].to_f64();
                        if !v.is_nan() {
                            sum += v * w;
                        }
                    }
                    sum
                }
                ReductionKind::Count => {
                    let mut cnt = 0usize;
                    for &idx in &self.cell_indices[start..end] {
                        if !grid[idx as usize].to_f64().is_nan() {
                            cnt += 1;
                        }
                    }
                    cnt as f64
                }
            }
        };

        let reduce_one_region_par = |grid: &[T], r: usize| -> f64 {
            let start = self.indptr[r];
            let end = self.indptr[r + 1];
            let len = end - start;
            if len < REDUCE_REGION_PAR_CHUNK {
                return reduce_one_region(grid, r);
            }
            let cells = &self.cell_indices[start..end];
            let ws = &self.weights[start..end];
            match kind {
                ReductionKind::Mean => {
                    let (num, den) = cells
                        .par_chunks(REDUCE_REGION_PAR_CHUNK)
                        .zip(ws.par_chunks(REDUCE_REGION_PAR_CHUNK))
                        .map(|(c_chunk, w_chunk)| {
                            let mut n = 0.0_f64;
                            let mut d = 0.0_f64;
                            for (&idx, &w) in c_chunk.iter().zip(w_chunk.iter()) {
                                let v = grid[idx as usize].to_f64();
                                if !v.is_nan() {
                                    n += v * w;
                                    d += w;
                                }
                            }
                            (n, d)
                        })
                        .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
                    if den > 0.0 {
                        num / den
                    } else {
                        f64::NAN
                    }
                }
                ReductionKind::Sum => cells
                    .par_chunks(REDUCE_REGION_PAR_CHUNK)
                    .zip(ws.par_chunks(REDUCE_REGION_PAR_CHUNK))
                    .map(|(c_chunk, w_chunk)| {
                        let mut s = 0.0_f64;
                        for (&idx, &w) in c_chunk.iter().zip(w_chunk.iter()) {
                            let v = grid[idx as usize].to_f64();
                            if !v.is_nan() {
                                s += v * w;
                            }
                        }
                        s
                    })
                    .sum(),
                ReductionKind::Count => {
                    let cnt: usize = cells
                        .par_chunks(REDUCE_REGION_PAR_CHUNK)
                        .map(|c_chunk| {
                            let mut c = 0usize;
                            for &idx in c_chunk {
                                if !grid[idx as usize].to_f64().is_nan() {
                                    c += 1;
                                }
                            }
                            c
                        })
                        .sum();
                    cnt as f64
                }
            }
        };

        if parallel && leading_len >= 4 {
            out.par_chunks_exact_mut(self.n_regions)
                .enumerate()
                .for_each(|(t, out_row)| {
                    let grid = &data[t * self.n_cells..(t + 1) * self.n_cells];
                    for (r, dst) in out_row.iter_mut().enumerate() {
                        *dst = reduce_one_region(grid, r);
                    }
                });
        } else if parallel
            && self.nnz() >= REDUCE_PAR_NNZ_THRESHOLD
            && rayon::current_num_threads() > 1
        {
            let enough_regions = self.n_regions >= rayon::current_num_threads() * 2;
            for (t, out_row) in out.chunks_exact_mut(self.n_regions).enumerate() {
                let grid = &data[t * self.n_cells..(t + 1) * self.n_cells];
                if enough_regions {
                    out_row.par_iter_mut().enumerate().for_each(|(r, dst)| {
                        *dst = reduce_one_region(grid, r);
                    });
                } else {
                    for (r, dst) in out_row.iter_mut().enumerate() {
                        *dst = reduce_one_region_par(grid, r);
                    }
                }
            }
        } else {
            for (t, out_row) in out.chunks_exact_mut(self.n_regions).enumerate() {
                let grid = &data[t * self.n_cells..(t + 1) * self.n_cells];
                for (r, dst) in out_row.iter_mut().enumerate() {
                    *dst = reduce_one_region(grid, r);
                }
            }
        }

        Ok(())
    }
}

/// Computes `(leading_len, n_regions)` regional reduction values directly from raw `(leading, lat, lon)` `f64` data.
#[allow(clippy::too_many_arguments)]
pub fn reduce_rectilinear_f64(
    regions: &PreparedRegions,
    data: &[f64],
    leading_len: usize,
    lon: &[f64],
    lat: &[f64],
    weights: Option<&[f64]>,
    kind: ReductionKind,
    opts: MaskOptions,
) -> Result<Vec<f64>, CoreError> {
    let plan =
        ReductionPlan::build_rectilinear(regions, lon, lat, weights, false, false, opts)?;
    plan.reduce_f64(data, leading_len, kind, opts.parallel)
}

/// Computes `(leading_len, n_regions)` regional reduction values directly from raw `(leading, lat, lon)` `f32` data.
#[allow(clippy::too_many_arguments)]
pub fn reduce_rectilinear_f32(
    regions: &PreparedRegions,
    data: &[f32],
    leading_len: usize,
    lon: &[f64],
    lat: &[f64],
    weights: Option<&[f64]>,
    kind: ReductionKind,
    opts: MaskOptions,
) -> Result<Vec<f64>, CoreError> {
    let plan =
        ReductionPlan::build_rectilinear(regions, lon, lat, weights, false, false, opts)?;
    plan.reduce_f32(data, leading_len, kind, opts.parallel)
}
