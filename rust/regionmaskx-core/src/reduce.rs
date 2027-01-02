//! Fused sparse regional weighted reductions (`Mean`, `Sum`, `Count`, `Std`, `Var`,
//! `Min`, `Max`, `Quantile`, `Skew`, `Kurtosis`, `ArgMin`, `ArgMax`, `WeightSum`) over
//! rectilinear, curvilinear, unstructured, and HEALPix grids without intermediate `.where()` copies.

use std::collections::HashMap;
use std::f64::consts::PI;

use crate::parallel;

use crate::fractional::{
    curvi_quad_vertices, mask_rectilinear_3d_sparse_frac,
    mask_rectilinear_3d_sparse_frac_with_bounds, precompute_curvilinear_bound_tiles, prepare_quad,
    validate_curvilinear_bounds, CurvilinearTileClipScratch, PreparedQuad,
};
use crate::healpix::build_healpix_plan_parts;
use crate::points::EARTH_RADIUS_KM;
use crate::scanline::{mask_rectilinear_3d_sparse_bool, point_in_part};
use crate::spatial::RegionSpatialIndex;
use crate::unstructured::{tile_strictly_inside_part, CurvilinearTileBox, TILE_DIM};
use crate::{CoreError, MaskOptions, PreparedRegions, ReductionKind, SparseMask3D};

const DEG2RAD: f64 = PI / 180.0;
const UNSTRUCTURED_PLAN_CHUNK: usize = 64;
const REDUCE_PAR_NNZ_THRESHOLD: usize = 16_384;
const REDUCE_REGION_PAR_CHUNK: usize = 16_384;
const RMXP_MAGIC: [u8; 4] = *b"RMXP";
const RMXP_VERSION: u16 = 1;
const RMXP_HEADER_LEN: usize = 40;
const RMXP_CHECKSUM_LEN: usize = 32;

/// Evaluates weighted point-in-part hits for a contiguous range of cell indices.
///
/// Each cell's `(lon, lat)` coordinate is supplied by `point_at(c_idx)` so both
/// unstructured arrays and HEALPix subset decoders share identical weight finiteness,
/// `cos(lat)` scaling, candidate query, and per-cell region deduplication semantics.
#[inline]
pub(crate) fn eval_weighted_point_chunk<F>(
    spatial: &RegionSpatialIndex,
    cell_range: std::ops::Range<usize>,
    weights: Option<&[f64]>,
    cos_lat: bool,
    opts: MaskOptions,
    point_at: F,
) -> Vec<(u32, u32, f64)>
where
    F: Fn(usize) -> (f64, f64),
{
    let mut candidates = Vec::new();
    let mut hit_regions = Vec::new();
    let mut out = Vec::new();

    for c_idx in cell_range {
        let (px, py) = point_at(c_idx);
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
}

/// Validates optional `min_valid_frac` threshold (`None` or finite within `[0.0, 1.0]`).
#[inline]
pub fn validate_min_valid_frac(min_valid_frac: Option<f64>) -> Result<Option<f64>, CoreError> {
    if let Some(v) = min_valid_frac {
        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
            return Err(CoreError::InvalidGrid(format!(
                "min_valid_frac ({v}) must be finite and within [0.0, 1.0]"
            )));
        }
    }
    Ok(min_valid_frac)
}

/// Returns `true` when `valid_w / total_w` falls below `min_valid_frac` (within `1e-12` tolerance).
#[inline]
pub fn coverage_insufficient(valid_w: f64, total_w: f64, min_valid_frac: Option<f64>) -> bool {
    let Some(mvf) = min_valid_frac else {
        return false;
    };
    if mvf <= 0.0 {
        return false;
    }
    total_w <= 0.0 || !valid_w.is_finite() || (valid_w + 1e-12 * total_w < mvf * total_w)
}

/// Selects the smaller `(value, index)` pair, breaking ties toward the smallest non-negative index.
#[inline]
pub fn pick_min_pair(a_val: f64, a_idx: i64, b_val: f64, b_idx: i64) -> (f64, i64) {
    if a_val < b_val {
        return (a_val, a_idx);
    }
    if b_val < a_val {
        return (b_val, b_idx);
    }
    let idx = if a_idx < 0 {
        b_idx
    } else if b_idx < 0 {
        a_idx
    } else {
        a_idx.min(b_idx)
    };
    (a_val, idx)
}

/// Selects the larger `(value, index)` pair, breaking ties toward the smallest non-negative index.
#[inline]
pub fn pick_max_pair(a_val: f64, a_idx: i64, b_val: f64, b_idx: i64) -> (f64, i64) {
    if a_val > b_val {
        return (a_val, a_idx);
    }
    if b_val > a_val {
        return (b_val, b_idx);
    }
    let idx = if a_idx < 0 {
        b_idx
    } else if b_idx < 0 {
        a_idx
    } else {
        a_idx.min(b_idx)
    };
    (a_val, idx)
}

/// Feature flags summarizing which accumulators a multi-statistic reduction pass needs.
#[derive(Debug, Clone, Copy, Default)]
pub struct MultiFlags {
    pub need_var: bool,
    pub need_min: bool,
    pub need_max: bool,
    pub need_mean_or_sum: bool,
    pub need_samples: bool,
    pub need_moments: bool,
    pub need_argmin: bool,
    pub need_argmax: bool,
}

impl MultiFlags {
    /// Inspects `kinds` once so single-pass kernels skip unused math and buffers.
    pub fn from_kinds(kinds: &[ReductionKind]) -> Self {
        let mut f = Self::default();
        for &k in kinds {
            match k {
                ReductionKind::Mean | ReductionKind::Sum => f.need_mean_or_sum = true,
                ReductionKind::Std { .. } | ReductionKind::Var { .. } => f.need_var = true,
                ReductionKind::Min => f.need_min = true,
                ReductionKind::Max => f.need_max = true,
                ReductionKind::Quantile { .. } => f.need_samples = true,
                ReductionKind::Skew | ReductionKind::Kurtosis => f.need_moments = true,
                ReductionKind::ArgMin => {
                    f.need_min = true;
                    f.need_argmin = true;
                }
                ReductionKind::ArgMax => {
                    f.need_max = true;
                    f.need_argmax = true;
                }
                ReductionKind::Count | ReductionKind::WeightSum => {}
            }
        }
        f
    }
}

/// Single-pass accumulator supporting arbitrary subsets of statistics simultaneously.
#[derive(Debug, Clone, Copy)]
pub struct MultiAccum {
    pub val_w_sum: f64,
    pub w_sum: f64,
    pub valid_w: f64,
    pub count: usize,
    pub min_val: f64,
    pub max_val: f64,
    pub min_idx: i64,
    pub max_idx: i64,
    pub var: VarAccum,
    pub moments: MomentAccum,
}

impl Default for MultiAccum {
    #[inline]
    fn default() -> Self {
        Self {
            val_w_sum: 0.0,
            w_sum: 0.0,
            valid_w: 0.0,
            count: 0,
            min_val: f64::INFINITY,
            max_val: f64::NEG_INFINITY,
            min_idx: -1,
            max_idx: -1,
            var: VarAccum::default(),
            moments: MomentAccum::default(),
        }
    }
}

impl MultiAccum {
    #[inline]
    pub fn push(&mut self, v: f64, w: f64, flags: MultiFlags) {
        self.push_at(v, w, 0, flags);
    }

    #[inline]
    pub fn push_at(&mut self, v: f64, w: f64, cell_idx: u32, flags: MultiFlags) {
        if !v.is_finite() {
            return;
        }
        self.count += 1;
        if w.is_finite() && w > 0.0 {
            self.valid_w += w;
        }
        if flags.need_mean_or_sum {
            self.val_w_sum += v * w;
            self.w_sum += w;
        }
        if flags.need_var {
            self.var.push(v, w);
        }
        if flags.need_moments {
            self.moments.push(v, w);
        }
        let ci = cell_idx as i64;
        if (flags.need_min || flags.need_argmin)
            && (v < self.min_val || (v == self.min_val && (self.min_idx < 0 || ci < self.min_idx)))
        {
            self.min_val = v;
            self.min_idx = ci;
        }
        if (flags.need_max || flags.need_argmax)
            && (v > self.max_val || (v == self.max_val && (self.max_idx < 0 || ci < self.max_idx)))
        {
            self.max_val = v;
            self.max_idx = ci;
        }
    }

    #[inline]
    pub fn merge(self, other: Self, flags: MultiFlags) -> Self {
        let (min_val, min_idx) = if flags.need_min || flags.need_argmin {
            pick_min_pair(self.min_val, self.min_idx, other.min_val, other.min_idx)
        } else {
            (self.min_val, self.min_idx)
        };
        let (max_val, max_idx) = if flags.need_max || flags.need_argmax {
            pick_max_pair(self.max_val, self.max_idx, other.max_val, other.max_idx)
        } else {
            (self.max_val, self.max_idx)
        };
        Self {
            val_w_sum: self.val_w_sum + other.val_w_sum,
            w_sum: self.w_sum + other.w_sum,
            valid_w: self.valid_w + other.valid_w,
            count: self.count + other.count,
            min_val,
            max_val,
            min_idx,
            max_idx,
            var: if flags.need_var {
                self.var.merge(other.var)
            } else {
                self.var
            },
            moments: if flags.need_moments {
                self.moments.merge(other.moments)
            } else {
                self.moments
            },
        }
    }
}

/// Evaluates all requested `kinds` from a finished single-pass `MultiAccum` (and pre-sorted samples if any).
#[expect(
    clippy::too_many_arguments,
    reason = "multi-stat slice finalizer takes accumulator, sorted samples, quantile specs, ddof, and output slices"
)]
pub fn finalize_multi_slice(
    acc: &MultiAccum,
    sorted_samples: &[(f64, f64)],
    kinds: &[ReductionKind],
    total_w: f64,
    min_valid_frac: Option<f64>,
    stride_t_r: usize,
    base_idx: usize,
    out: &mut [f64],
) {
    let insufficient = coverage_insufficient(acc.valid_w, total_w, min_valid_frac);
    for (s_idx, &kind) in kinds.iter().enumerate() {
        let val = if insufficient && !matches!(kind, ReductionKind::Count) {
            f64::NAN
        } else {
            match kind {
                ReductionKind::Mean => {
                    if acc.w_sum > 0.0 {
                        acc.val_w_sum / acc.w_sum
                    } else {
                        f64::NAN
                    }
                }
                ReductionKind::Sum => acc.val_w_sum,
                ReductionKind::Count => acc.count as f64,
                ReductionKind::Std { ddof } => acc.var.finalize_std(ddof),
                ReductionKind::Var { ddof } => acc.var.finalize_var(ddof),
                ReductionKind::Min => {
                    if acc.min_val.is_finite() {
                        acc.min_val
                    } else {
                        f64::NAN
                    }
                }
                ReductionKind::Max => {
                    if acc.max_val.is_finite() {
                        acc.max_val
                    } else {
                        f64::NAN
                    }
                }
                ReductionKind::Quantile { q } => compute_quantile_presorted(sorted_samples, q),
                ReductionKind::Skew => acc.moments.finalize_skew(),
                ReductionKind::Kurtosis => acc.moments.finalize_kurtosis(),
                ReductionKind::ArgMin => {
                    if acc.min_val.is_finite() && acc.min_idx >= 0 {
                        acc.min_idx as f64
                    } else {
                        f64::NAN
                    }
                }
                ReductionKind::ArgMax => {
                    if acc.max_val.is_finite() && acc.max_idx >= 0 {
                        acc.max_idx as f64
                    } else {
                        f64::NAN
                    }
                }
                ReductionKind::WeightSum => acc.valid_w,
            }
        };
        out[s_idx * stride_t_r + base_idx] = val;
    }
}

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

#[derive(Clone, Copy)]
enum MaskWeightMode<'a> {
    Unit,
    PerCell(&'a [f64]),
    PerLat(&'a [f64], usize),
}

impl<'a> MaskWeightMode<'a> {
    #[inline]
    fn get(self, cell_idx: usize) -> f64 {
        match self {
            Self::Unit => 1.0,
            Self::PerCell(w) => w[cell_idx],
            Self::PerLat(w, n_lon) => w[cell_idx / n_lon],
        }
    }
}

#[derive(Clone, Copy)]
enum MaskLatMode<'a> {
    None,
    PerCell(&'a [f64]),
    PerLat(&'a [f64], usize),
}

impl<'a> MaskLatMode<'a> {
    #[inline]
    fn cos_weight(self, cell_idx: usize) -> f64 {
        match self {
            Self::None => 1.0,
            Self::PerCell(l) => (l[cell_idx] * DEG2RAD).cos().max(0.0),
            Self::PerLat(l, n_lon) => (l[cell_idx / n_lon] * DEG2RAD).cos().max(0.0),
        }
    }
}

fn resolve_mask_weights_and_lat<'a>(
    spatial_shape: &[usize],
    lat: Option<&'a [f64]>,
    weights: Option<&'a [f64]>,
    cos_lat: bool,
) -> Result<(usize, MaskWeightMode<'a>, MaskLatMode<'a>), CoreError> {
    if spatial_shape.is_empty() {
        return Err(CoreError::InvalidGrid(
            "spatial_shape must not be empty".to_string(),
        ));
    }
    let n_cells = spatial_shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| CoreError::InvalidGrid("grid cell count overflow".to_string()))?;
    if n_cells > u32::MAX as usize {
        return Err(CoreError::InvalidGrid(
            "grid cell count exceeds u32::MAX".to_string(),
        ));
    }

    let lat_dim_2d = if spatial_shape.len() == 2 && spatial_shape[0] > 0 && spatial_shape[1] > 0 {
        Some((spatial_shape[0], spatial_shape[1]))
    } else {
        None
    };

    let w_mode = match weights {
        None => MaskWeightMode::Unit,
        Some(w) if w.len() == n_cells => MaskWeightMode::PerCell(w),
        Some(w) => {
            if let Some((n_lat, n_lon)) = lat_dim_2d {
                if w.len() == n_lat {
                    MaskWeightMode::PerLat(w, n_lon)
                } else {
                    return Err(CoreError::InvalidGrid(format!(
                        "weights length ({}) must match n_cells ({}) or n_lat ({})",
                        w.len(),
                        n_cells,
                        n_lat
                    )));
                }
            } else {
                return Err(CoreError::InvalidGrid(format!(
                    "weights length ({}) must match n_cells ({})",
                    w.len(),
                    n_cells
                )));
            }
        }
    };

    let l_mode = if cos_lat {
        match lat {
            Some(l) if l.len() == n_cells => MaskLatMode::PerCell(l),
            Some(l) => {
                if let Some((n_lat, n_lon)) = lat_dim_2d {
                    if l.len() == n_lat {
                        MaskLatMode::PerLat(l, n_lon)
                    } else {
                        return Err(CoreError::InvalidGrid(format!(
                            "lat length ({}) must match n_cells ({}) or n_lat ({}) for cos_lat",
                            l.len(),
                            n_cells,
                            n_lat
                        )));
                    }
                } else {
                    return Err(CoreError::InvalidGrid(format!(
                        "lat length ({}) must match n_cells ({}) for cos_lat",
                        l.len(),
                        n_cells
                    )));
                }
            }
            None => {
                return Err(CoreError::InvalidGrid(
                    "lat slice is required when cos_lat is enabled".to_string(),
                ));
            }
        }
    } else {
        MaskLatMode::None
    };

    Ok((n_cells, w_mode, l_mode))
}

enum RegionNumberLookup {
    Dense { offset: i64, table: Vec<i32> },
    Sparse(HashMap<i32, usize>),
}

impl RegionNumberLookup {
    fn build(region_numbers: &[i32]) -> Result<Self, CoreError> {
        if region_numbers.is_empty() {
            return Ok(Self::Dense {
                offset: 0,
                table: Vec::new(),
            });
        }
        let mut min_v = i64::MAX;
        let mut max_v = i64::MIN;
        for &num in region_numbers {
            let v = num as i64;
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        let span = max_v - min_v + 1;
        if span <= 65_536 {
            let mut table = vec![-1i32; span as usize];
            for (idx, &num) in region_numbers.iter().enumerate() {
                let slot = (num as i64 - min_v) as usize;
                if table[slot] >= 0 {
                    return Err(CoreError::InvalidGrid(format!(
                        "duplicate region number {num} in region_numbers"
                    )));
                }
                table[slot] = idx as i32;
            }
            Ok(Self::Dense {
                offset: min_v,
                table,
            })
        } else {
            let mut map = HashMap::with_capacity(region_numbers.len());
            for (idx, &num) in region_numbers.iter().enumerate() {
                if map.insert(num, idx).is_some() {
                    return Err(CoreError::InvalidGrid(format!(
                        "duplicate region number {num} in region_numbers"
                    )));
                }
            }
            Ok(Self::Sparse(map))
        }
    }

    #[inline]
    fn get(&self, num: i32) -> Option<usize> {
        match self {
            Self::Dense { offset, table } => {
                let idx = (num as i64).checked_sub(*offset)?;
                if idx < 0 || (idx as usize) >= table.len() {
                    return None;
                }
                let mapped = table[idx as usize];
                if mapped >= 0 {
                    Some(mapped as usize)
                } else {
                    None
                }
            }
            Self::Sparse(map) => map.get(&num).copied(),
        }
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
        let (n_cells, w_mode, l_mode) =
            resolve_mask_weights_and_lat(&[sparse.n_lat, sparse.n_lon], lat, weights, cos_lat)?;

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
                let user_w = w_mode.get(c_idx);
                if !user_w.is_finite() || user_w <= 0.0 {
                    continue;
                }
                let cos_w = l_mode.cos_weight(c_idx);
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

    /// Builds a [`ReductionPlan`] directly from a 1D/2D/N-D dense `i32` region mask array,
    /// mapping `region_numbers` (ignoring `fill_value`) and optionally weighting by `cos(lat)`
    /// and/or user cell/latitude weights.
    pub fn from_dense_mask_i32(
        mask: &[i32],
        spatial_shape: &[usize],
        region_numbers: &[i32],
        fill_value: i32,
        lat: Option<&[f64]>,
        weights: Option<&[f64]>,
        cos_lat: bool,
    ) -> Result<Self, CoreError> {
        let (n_cells, w_mode, l_mode) =
            resolve_mask_weights_and_lat(spatial_shape, lat, weights, cos_lat)?;
        if mask.len() != n_cells {
            return Err(CoreError::InvalidGrid(format!(
                "mask length ({}) does not match spatial_shape product ({})",
                mask.len(),
                n_cells
            )));
        }
        let n_regions = region_numbers.len();
        if n_regions == 0 || n_cells == 0 {
            return Ok(Self::empty(n_regions, n_cells));
        }

        let lookup = RegionNumberLookup::build(region_numbers)?;
        let mut counts = vec![0usize; n_regions];
        for (c_idx, &val) in mask.iter().enumerate() {
            if val == fill_value {
                continue;
            }
            let Some(r_idx) = lookup.get(val) else {
                continue;
            };
            let user_w = w_mode.get(c_idx);
            if !user_w.is_finite() || user_w <= 0.0 {
                continue;
            }
            let combined = user_w * l_mode.cos_weight(c_idx);
            if combined.is_finite() && combined > 0.0 {
                counts[r_idx] += 1;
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

        for (c_idx, &val) in mask.iter().enumerate() {
            if val == fill_value {
                continue;
            }
            let Some(r_idx) = lookup.get(val) else {
                continue;
            };
            let user_w = w_mode.get(c_idx);
            if !user_w.is_finite() || user_w <= 0.0 {
                continue;
            }
            let combined = user_w * l_mode.cos_weight(c_idx);
            if combined.is_finite() && combined > 0.0 {
                let pos = write_pos[r_idx];
                cell_indices[pos] = c_idx as u32;
                plan_weights[pos] = combined;
                write_pos[r_idx] = pos + 1;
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

    fn from_dense_mask_3d_generic<T, F>(
        mask: &[T],
        n_regions: usize,
        spatial_shape: &[usize],
        lat: Option<&[f64]>,
        weights: Option<&[f64]>,
        cos_lat: bool,
        mask_weight: F,
    ) -> Result<Self, CoreError>
    where
        T: Copy + Sync,
        F: Fn(T) -> f64 + Sync,
    {
        let (n_cells, w_mode, l_mode) =
            resolve_mask_weights_and_lat(spatial_shape, lat, weights, cos_lat)?;
        let expected_len = n_regions
            .checked_mul(n_cells)
            .ok_or_else(|| CoreError::InvalidGrid("3D mask size overflow".to_string()))?;
        if mask.len() != expected_len {
            return Err(CoreError::InvalidGrid(format!(
                "mask length ({}) does not match n_regions * n_cells ({})",
                mask.len(),
                expected_len
            )));
        }
        if n_regions == 0 || n_cells == 0 {
            return Ok(Self::empty(n_regions, n_cells));
        }

        let eval_plane = |plane: &[T]| -> (Vec<u32>, Vec<f64>) {
            let mut cells = Vec::new();
            let mut ws = Vec::new();
            for (c_idx, &raw) in plane.iter().enumerate() {
                let mw = mask_weight(raw);
                if !mw.is_finite() || mw <= 0.0 {
                    continue;
                }
                let user_w = w_mode.get(c_idx);
                if !user_w.is_finite() || user_w <= 0.0 {
                    continue;
                }
                let combined = mw * user_w * l_mode.cos_weight(c_idx);
                if combined.is_finite() && combined > 0.0 {
                    cells.push(c_idx as u32);
                    ws.push(combined);
                }
            }
            (cells, ws)
        };

        let per_region: Vec<(Vec<u32>, Vec<f64>)> = if n_regions >= 4 && expected_len >= 16_384 {
            parallel::par_map_collect(n_regions, |r| {
                eval_plane(&mask[r * n_cells..(r + 1) * n_cells])
            })
        } else {
            mask.chunks_exact(n_cells).map(eval_plane).collect()
        };

        let mut indptr = Vec::with_capacity(n_regions + 1);
        let mut total_nnz = 0usize;
        indptr.push(0);
        for (cells, _) in &per_region {
            total_nnz += cells.len();
            indptr.push(total_nnz);
        }

        let mut cell_indices = Vec::with_capacity(total_nnz);
        let mut plan_weights = Vec::with_capacity(total_nnz);
        for (cells, ws) in per_region {
            cell_indices.extend_from_slice(&cells);
            plan_weights.extend_from_slice(&ws);
        }

        Ok(Self {
            n_regions,
            n_cells,
            indptr,
            cell_indices,
            weights: plan_weights,
        })
    }

    /// Builds a [`ReductionPlan`] from a 3D `(n_regions, ...)` dense boolean (`0`/`!=0` `u8`) mask,
    /// optionally weighted by `cos(lat)` and/or user cell/latitude weights.
    pub fn from_dense_mask_3d_bool(
        mask: &[u8],
        n_regions: usize,
        spatial_shape: &[usize],
        lat: Option<&[f64]>,
        weights: Option<&[f64]>,
        cos_lat: bool,
    ) -> Result<Self, CoreError> {
        Self::from_dense_mask_3d_generic(
            mask,
            n_regions,
            spatial_shape,
            lat,
            weights,
            cos_lat,
            |v| if v != 0 { 1.0 } else { 0.0 },
        )
    }

    /// Builds a [`ReductionPlan`] from a 3D `(n_regions, ...)` dense `f64` fractional mask,
    /// optionally weighted by `cos(lat)` and/or user cell/latitude weights.
    pub fn from_dense_mask_3d_f64(
        mask: &[f64],
        n_regions: usize,
        spatial_shape: &[usize],
        lat: Option<&[f64]>,
        weights: Option<&[f64]>,
        cos_lat: bool,
    ) -> Result<Self, CoreError> {
        Self::from_dense_mask_3d_generic(
            mask,
            n_regions,
            spatial_shape,
            lat,
            weights,
            cos_lat,
            |v| v,
        )
    }

    /// Builds a [`ReductionPlan`] directly from an LSB-first bitpacked
    /// `(ceil(n_regions / 8), *spatial_shape)` `u8` mask without unpacking to dense booleans.
    pub fn from_bitpacked_mask(
        packed: &[u8],
        n_regions: usize,
        spatial_shape: &[usize],
        lat: Option<&[f64]>,
        weights: Option<&[f64]>,
        cos_lat: bool,
    ) -> Result<Self, CoreError> {
        let (n_cells, w_mode, l_mode) =
            resolve_mask_weights_and_lat(spatial_shape, lat, weights, cos_lat)?;
        let n_bytes = n_regions.div_ceil(8);
        let expected_len = n_bytes
            .checked_mul(n_cells)
            .ok_or_else(|| CoreError::InvalidGrid("bitpacked mask size overflow".to_string()))?;
        if packed.len() != expected_len {
            return Err(CoreError::InvalidGrid(format!(
                "bitpacked mask length ({}) does not match ceil(n_regions/8) * n_cells ({expected_len})",
                packed.len()
            )));
        }
        if n_regions == 0 || n_cells == 0 {
            return Ok(Self::empty(n_regions, n_cells));
        }

        let eval_region = |r: usize| -> (Vec<u32>, Vec<f64>) {
            let byte_plane = &packed[(r >> 3) * n_cells..((r >> 3) + 1) * n_cells];
            let bit_mask = 1u8 << (r & 7);
            let mask64 = u64::from_ne_bytes([bit_mask; 8]);
            let mut cells = Vec::new();
            let mut ws = Vec::new();
            let mut c_base = 0usize;
            let (chunks, rem) = byte_plane.as_chunks::<8>();
            for chunk in chunks {
                let word = u64::from_ne_bytes(*chunk);
                if (word & mask64) != 0 {
                    for (off, &b) in chunk.iter().enumerate() {
                        if (b & bit_mask) != 0 {
                            let c_idx = c_base + off;
                            let user_w = w_mode.get(c_idx);
                            if user_w.is_finite() && user_w > 0.0 {
                                let combined = user_w * l_mode.cos_weight(c_idx);
                                if combined.is_finite() && combined > 0.0 {
                                    cells.push(c_idx as u32);
                                    ws.push(combined);
                                }
                            }
                        }
                    }
                }
                c_base += 8;
            }
            for (off, &b) in rem.iter().enumerate() {
                if (b & bit_mask) != 0 {
                    let c_idx = c_base + off;
                    let user_w = w_mode.get(c_idx);
                    if user_w.is_finite() && user_w > 0.0 {
                        let combined = user_w * l_mode.cos_weight(c_idx);
                        if combined.is_finite() && combined > 0.0 {
                            cells.push(c_idx as u32);
                            ws.push(combined);
                        }
                    }
                }
            }
            (cells, ws)
        };

        let per_region: Vec<(Vec<u32>, Vec<f64>)> = if n_regions >= 4 && expected_len >= 16_384 {
            parallel::par_map_collect(n_regions, eval_region)
        } else {
            (0..n_regions).map(eval_region).collect()
        };

        let mut indptr = Vec::with_capacity(n_regions + 1);
        let mut total_nnz = 0usize;
        indptr.push(0);
        for (cells, _) in &per_region {
            total_nnz += cells.len();
            indptr.push(total_nnz);
        }

        let mut cell_indices = Vec::with_capacity(total_nnz);
        let mut plan_weights = Vec::with_capacity(total_nnz);
        for (cells, ws) in per_region {
            cell_indices.extend_from_slice(&cells);
            plan_weights.extend_from_slice(&ws);
        }

        Ok(Self {
            n_regions,
            n_cells,
            indptr,
            cell_indices,
            weights: plan_weights,
        })
    }

    /// Serializes this [`ReductionPlan`] and arbitrary UTF-8/JSON metadata into the
    /// integrity-checked binary `RMXP` v1 format (with trailing 32-byte BLAKE3 checksum).
    pub fn to_rmxp_bytes(&self, meta_json: &[u8]) -> Vec<u8> {
        let nnz = self.nnz();
        let total_len = RMXP_HEADER_LEN
            + meta_json.len()
            + (self.n_regions + 1) * 8
            + nnz * 4
            + nnz * 8
            + RMXP_CHECKSUM_LEN;
        let mut buf = Vec::with_capacity(total_len);
        buf.extend_from_slice(&RMXP_MAGIC);
        buf.extend_from_slice(&RMXP_VERSION.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&(self.n_regions as u64).to_le_bytes());
        buf.extend_from_slice(&(self.n_cells as u64).to_le_bytes());
        buf.extend_from_slice(&(nnz as u64).to_le_bytes());
        buf.extend_from_slice(&(meta_json.len() as u64).to_le_bytes());
        buf.extend_from_slice(meta_json);
        for &ptr in &self.indptr {
            buf.extend_from_slice(&(ptr as u64).to_le_bytes());
        }
        for &c_idx in &self.cell_indices {
            buf.extend_from_slice(&c_idx.to_le_bytes());
        }
        for &w in &self.weights {
            buf.extend_from_slice(&w.to_le_bytes());
        }
        let digest = blake3::hash(&buf);
        buf.extend_from_slice(digest.as_bytes());
        buf
    }

    /// Deserializes and validates an `RMXP` v1 byte stream, returning `(plan, meta_json)`.
    pub fn from_rmxp_bytes(bytes: &[u8]) -> Result<(Self, Vec<u8>), CoreError> {
        if bytes.len() < RMXP_HEADER_LEN + RMXP_CHECKSUM_LEN {
            return Err(CoreError::InvalidGrid(
                "RMXP buffer too short for header and checksum".to_string(),
            ));
        }
        if bytes[..4] != RMXP_MAGIC {
            return Err(CoreError::InvalidGrid(
                "invalid RMXP magic bytes".to_string(),
            ));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != RMXP_VERSION {
            return Err(CoreError::InvalidGrid(format!(
                "unsupported RMXP version: {version}"
            )));
        }
        let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
        if flags != 0 {
            return Err(CoreError::InvalidGrid(format!(
                "unsupported RMXP flags: {flags}"
            )));
        }
        let read_u64 = |off: usize| -> u64 {
            let mut b = [0u8; 8];
            b.copy_from_slice(&bytes[off..off + 8]);
            u64::from_le_bytes(b)
        };
        let n_regions = usize::try_from(read_u64(8))
            .map_err(|_| CoreError::InvalidGrid("RMXP n_regions overflows usize".to_string()))?;
        let n_cells = usize::try_from(read_u64(16))
            .map_err(|_| CoreError::InvalidGrid("RMXP n_cells overflows usize".to_string()))?;
        let nnz = usize::try_from(read_u64(24))
            .map_err(|_| CoreError::InvalidGrid("RMXP nnz overflows usize".to_string()))?;
        let meta_len = usize::try_from(read_u64(32))
            .map_err(|_| CoreError::InvalidGrid("RMXP meta_len overflows usize".to_string()))?;

        let indptr_len = n_regions
            .checked_add(1)
            .ok_or_else(|| CoreError::InvalidGrid("RMXP n_regions overflow".to_string()))?;
        let indptr_bytes = indptr_len
            .checked_mul(8)
            .ok_or_else(|| CoreError::InvalidGrid("RMXP indptr byte size overflow".to_string()))?;
        let cell_bytes = nnz.checked_mul(4).ok_or_else(|| {
            CoreError::InvalidGrid("RMXP cell_indices byte size overflow".to_string())
        })?;
        let weight_bytes = nnz
            .checked_mul(8)
            .ok_or_else(|| CoreError::InvalidGrid("RMXP weights byte size overflow".to_string()))?;

        let meta_start = RMXP_HEADER_LEN;
        let indptr_start = meta_start
            .checked_add(meta_len)
            .ok_or_else(|| CoreError::InvalidGrid("RMXP offset overflow".to_string()))?;
        let cells_start = indptr_start
            .checked_add(indptr_bytes)
            .ok_or_else(|| CoreError::InvalidGrid("RMXP offset overflow".to_string()))?;
        let weights_start = cells_start
            .checked_add(cell_bytes)
            .ok_or_else(|| CoreError::InvalidGrid("RMXP offset overflow".to_string()))?;
        let payload_end = weights_start
            .checked_add(weight_bytes)
            .ok_or_else(|| CoreError::InvalidGrid("RMXP offset overflow".to_string()))?;
        let expected_total = payload_end
            .checked_add(RMXP_CHECKSUM_LEN)
            .ok_or_else(|| CoreError::InvalidGrid("RMXP total size overflow".to_string()))?;

        if bytes.len() != expected_total {
            return Err(CoreError::InvalidGrid(format!(
                "RMXP byte length ({}) does not match expected length ({expected_total})",
                bytes.len()
            )));
        }

        let actual_digest = blake3::hash(&bytes[..payload_end]);
        if actual_digest.as_bytes().as_slice() != &bytes[payload_end..expected_total] {
            return Err(CoreError::InvalidGrid(
                "RMXP blake3 checksum mismatch".to_string(),
            ));
        }

        let meta_json = bytes[meta_start..indptr_start].to_vec();

        let mut indptr = Vec::with_capacity(indptr_len);
        let mut prev_ptr = 0usize;
        for (i, chunk) in bytes[indptr_start..cells_start]
            .as_chunks::<8>()
            .0
            .iter()
            .enumerate()
        {
            let v = usize::try_from(u64::from_le_bytes(*chunk))
                .map_err(|_| CoreError::InvalidGrid("RMXP indptr overflows usize".to_string()))?;
            if i == 0 {
                if v != 0 {
                    return Err(CoreError::InvalidGrid(format!(
                        "RMXP indptr[0] must be 0 (got {v})"
                    )));
                }
            } else if v < prev_ptr {
                return Err(CoreError::InvalidGrid(format!(
                    "RMXP indptr is non-monotonic at index {i} ({v} < {prev_ptr})"
                )));
            }
            prev_ptr = v;
            indptr.push(v);
        }
        if prev_ptr != nnz {
            return Err(CoreError::InvalidGrid(format!(
                "RMXP indptr[n_regions] ({prev_ptr}) does not match nnz ({nnz})"
            )));
        }

        let mut cell_indices = Vec::with_capacity(nnz);
        for chunk in bytes[cells_start..weights_start].as_chunks::<4>().0 {
            let c_idx = u32::from_le_bytes(*chunk);
            if (c_idx as usize) >= n_cells {
                return Err(CoreError::InvalidGrid(format!(
                    "RMXP cell index ({c_idx}) out of bounds for n_cells ({n_cells})"
                )));
            }
            cell_indices.push(c_idx);
        }

        let mut weights = Vec::with_capacity(nnz);
        for chunk in bytes[weights_start..payload_end].as_chunks::<8>().0 {
            weights.push(f64::from_le_bytes(*chunk));
        }

        Ok((
            Self {
                n_regions,
                n_cells,
                indptr,
                cell_indices,
                weights,
            },
            meta_json,
        ))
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
        Self::build_rectilinear_with_bounds(
            regions, lon, lat, None, None, weights, fractional, cos_lat, opts,
        )
    }

    /// Builds a sparse reduction plan over a 1D rectilinear grid with optional explicit bounds.
    #[expect(
        clippy::too_many_arguments,
        reason = "ReductionPlan rectilinear builder preserves flat grid coordinates, optional bounds, weights, and mask options"
    )]
    pub fn build_rectilinear_with_bounds(
        regions: &PreparedRegions,
        lon: &[f64],
        lat: &[f64],
        lon_b: Option<&[f64]>,
        lat_b: Option<&[f64]>,
        weights: Option<&[f64]>,
        fractional: bool,
        cos_lat: bool,
        opts: MaskOptions,
    ) -> Result<Self, CoreError> {
        if !fractional && (lon_b.is_some() || lat_b.is_some()) {
            let _ = crate::fractional::resolve_rectilinear_edges(lon, lat, lon_b, lat_b)?;
        }
        let sparse = if fractional {
            if lon_b.is_some() || lat_b.is_some() {
                mask_rectilinear_3d_sparse_frac_with_bounds(regions, lon, lat, lon_b, lat_b, opts)?
            } else {
                mask_rectilinear_3d_sparse_frac(regions, lon, lat, opts)?
            }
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
            eval_weighted_point_chunk(spatial, start..end, weights, cos_lat, opts, |c_idx| {
                (lon[c_idx], lat[c_idx])
            })
        };

        let chunk_hits: Vec<Vec<(u32, u32, f64)>> = if opts.parallel && n_cells >= 4096 {
            parallel::par_map_collect(n_chunks, eval_chunk)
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

                tile.query_candidates_into(spatial, opts.wrap_lon, &mut candidates);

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
            parallel::par_map_collect(n_tile_rows, eval_tile_row)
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

    /// Builds a sparse analytical fractional reduction plan over 2D curvilinear `(n_lat, n_lon)`
    /// cell corner bounds `(lon_b, lat_b)` of shape `(n_lat + 1, n_lon + 1)`.
    ///
    /// - When `use_cell_area` is `true`, cell weights use the exact intersected cell area
    ///   (`frac * quad_area` in `opts.area_mode`), multiplied by optional user `weights`.
    /// - When `use_cell_area` is `false`, cell weights use `frac * user_w * cos(center_lat)`
    ///   (if `cos_lat` is `true`) or `frac * user_w`.
    #[expect(
        clippy::too_many_arguments,
        reason = "ReductionPlan curvilinear fractional builder preserves flat corner bounds, shape, weights, and mask options"
    )]
    pub fn build_curvilinear_frac(
        regions: &PreparedRegions,
        lon_b: &[f64],
        lat_b: &[f64],
        shape: (usize, usize),
        weights: Option<&[f64]>,
        cos_lat: bool,
        use_cell_area: bool,
        opts: MaskOptions,
    ) -> Result<Self, CoreError> {
        let (n_lat, n_lon, n_cells, b_cols) = validate_curvilinear_bounds(lon_b, lat_b, shape)?;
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

        let (tile_boxes, _strip_boxes, global_box, n_tile_cols) =
            precompute_curvilinear_bound_tiles(lon_b, lat_b, n_lat, n_lon, b_cols);
        let n_tile_rows = n_lat.div_ceil(TILE_DIM);
        if !global_box.any_finite {
            return Ok(Self::empty(n_regions, n_cells));
        }

        let spatial = regions.spatial_index();
        let parts = spatial.parts();

        let eval_tile_row = |tr: usize,
                             candidates: &mut Vec<u32>,
                             reg_parts: &mut Vec<(u32, u32)>,
                             clip_scratch: &mut CurvilinearTileClipScratch|
         -> Vec<(u32, u32, f64)> {
            let r0 = tr * TILE_DIM;
            let r1 = (r0 + TILE_DIM).min(n_lat);
            let rows_in_strip = r1 - r0;
            let tile_row_base = tr * n_tile_cols;
            let mut out = Vec::new();

            for tc in 0..n_tile_cols {
                let tile = &tile_boxes[tile_row_base + tc];
                if !tile.any_finite {
                    continue;
                }
                tile.query_candidates_into(spatial, opts.wrap_lon, candidates);
                if candidates.is_empty() {
                    continue;
                }

                let c0 = tc * TILE_DIM;
                let c1 = (c0 + TILE_DIM).min(n_lon);
                let cols_in_tile = c1 - c0;

                // Precompute PreparedQuad + user_w once per valid tile cell across all candidate regions.
                let mut valid_mask = 0u64;
                let mut cell_quads: [Option<PreparedQuad>; TILE_DIM * TILE_DIM] =
                    [None; TILE_DIM * TILE_DIM];
                let mut cell_user_w = [0.0f64; TILE_DIM * TILE_DIM];
                let mut cell_indices_local = [0u32; TILE_DIM * TILE_DIM];

                for lr in 0..rows_in_strip {
                    let r = r0 + lr;
                    let row_base = r * n_lon;
                    let local_row_base = lr * cols_in_tile;
                    for lc in 0..cols_in_tile {
                        let c = c0 + lc;
                        let c_idx = row_base + c;
                        let user_w = match weights {
                            Some(w) => w[c_idx],
                            None => 1.0,
                        };
                        if !user_w.is_finite() || user_w <= 0.0 {
                            continue;
                        }
                        let verts = curvi_quad_vertices(lon_b, lat_b, b_cols, r, c);
                        let Some(quad) = prepare_quad(verts, opts.area_mode) else {
                            continue;
                        };
                        let bit = local_row_base + lc;
                        valid_mask |= 1u64 << bit;
                        cell_quads[bit] = Some(quad);
                        cell_user_w[bit] = user_w;
                        cell_indices_local[bit] = c_idx as u32;
                    }
                }
                if valid_mask == 0 {
                    continue;
                }

                reg_parts.clear();
                for &p_idx in candidates.iter() {
                    let part = &parts[p_idx as usize];
                    if tile.intersects_part(part, opts.wrap_lon) {
                        reg_parts.push((part.region_idx, p_idx));
                    }
                }
                if reg_parts.is_empty() {
                    continue;
                }
                reg_parts.sort_unstable();

                let mut i = 0usize;
                while i < reg_parts.len() {
                    let r_idx = reg_parts[i].0;
                    let group_start = i;
                    while i < reg_parts.len() && reg_parts[i].0 == r_idx {
                        i += 1;
                    }

                    let mut fast_fill = false;
                    if tile.can_fast_fill() {
                        for &(_, p_idx) in &reg_parts[group_start..i] {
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

                    let use_clipped = !fast_fill && !tile.straddles_antimeridian;
                    if use_clipped {
                        clip_scratch.clip_parts_to_tile(
                            spatial,
                            reg_parts[group_start..i].iter().map(|&(_, p)| p),
                            tile.bbox,
                            opts,
                        );
                        if clip_scratch.is_empty() {
                            continue;
                        }
                    }

                    let mut rem = valid_mask;
                    while rem != 0 {
                        let bit = rem.trailing_zeros() as usize;
                        rem &= rem - 1;
                        let Some(quad) = cell_quads[bit].as_ref() else {
                            continue;
                        };
                        let frac = if fast_fill {
                            1.0
                        } else {
                            clip_scratch.eval_quad_tile_parts(
                                regions,
                                use_clipped,
                                reg_parts[group_start..i].iter().map(|&(_, p)| p),
                                quad,
                                opts,
                            )
                        };
                        if frac <= 0.0 {
                            continue;
                        }
                        let geom_w = if use_cell_area {
                            quad.total_area
                        } else if cos_lat {
                            (quad.center_lat * DEG2RAD).cos().max(0.0)
                        } else {
                            1.0
                        };
                        let combined = frac * cell_user_w[bit] * geom_w;
                        if combined.is_finite() && combined > 0.0 {
                            out.push((r_idx, cell_indices_local[bit], combined));
                        }
                    }
                }
            }
            out
        };

        let strip_hits: Vec<Vec<(u32, u32, f64)>> = if opts.parallel && n_cells >= 4096 {
            parallel::par_map_collect_with_init(
                n_tile_rows,
                || {
                    (
                        Vec::<u32>::new(),
                        Vec::<(u32, u32)>::new(),
                        CurvilinearTileClipScratch::default(),
                    )
                },
                |(candidates, reg_parts, clip_scratch), tr| {
                    eval_tile_row(tr, candidates, reg_parts, clip_scratch)
                },
            )
        } else {
            let mut candidates = Vec::new();
            let mut reg_parts = Vec::new();
            let mut clip_scratch = CurvilinearTileClipScratch::default();
            (0..n_tile_rows)
                .map(|tr| eval_tile_row(tr, &mut candidates, &mut reg_parts, &mut clip_scratch))
                .collect()
        };

        let mut per_region: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n_regions];
        for hits in strip_hits {
            for (r_idx, c_idx, w) in hits {
                per_region[r_idx as usize].push((c_idx, w));
            }
        }
        for entries in &mut per_region {
            if entries.len() > 1 && entries.windows(2).any(|w| w[0].0 >= w[1].0) {
                entries.sort_unstable_by_key(|&(c, _)| c);
            }
        }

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

        Ok(Self {
            n_regions,
            n_cells,
            indptr,
            cell_indices,
            weights: plan_weights,
        })
    }

    /// Builds a sparse reduction plan over HEALPix pixels (`nest = true|false`, full-sky or
    /// arbitrary `cell_ids` subset) without allocating full-sky `lon`/`lat` coordinate arrays.
    pub fn build_healpix(
        regions: &PreparedRegions,
        nside: u64,
        nest: bool,
        cell_ids: Option<&[u64]>,
        weights: Option<&[f64]>,
        cos_lat: bool,
        opts: MaskOptions,
    ) -> Result<Self, CoreError> {
        let (n_cells, indptr, cell_indices, plan_weights) =
            build_healpix_plan_parts(regions, nside, nest, cell_ids, weights, cos_lat, opts)?;
        Ok(Self {
            n_regions: regions.len(),
            n_cells,
            indptr,
            cell_indices,
            weights: plan_weights,
        })
    }

    /// Returns positive finite weight sum per region (used for `min_valid_frac` coverage ratios).
    pub fn region_total_weights(&self) -> Vec<f64> {
        let mut totals = vec![0.0_f64; self.n_regions];
        for r in 0..self.n_regions {
            let start = self.indptr[r];
            let end = self.indptr[r + 1];
            let mut sum = 0.0_f64;
            for &w in &self.weights[start..end] {
                if w.is_finite() && w > 0.0 {
                    sum += w;
                }
            }
            totals[r] = sum;
        }
        totals
    }

    /// Streams `data` of shape `(leading_len, n_cells)` into pre-allocated `out` of shape
    /// `(leading_len, n_regions)` with zero heap allocations across leading slices.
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
    /// of shape `(leading_len, n_regions)` with `f64` accumulation and zero heap allocations
    /// across leading slices.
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

    /// Alias for [`Self::reduce_f64_into`] supporting all extended [`ReductionKind`] variants
    /// (`Mean`, `Sum`, `Count`, `Std`, `Var`, `Min`, `Max`, `Quantile`).
    pub fn reduce_ext_f64_into(
        &self,
        data: &[f64],
        leading_len: usize,
        kind: ReductionKind,
        out: &mut [f64],
        parallel: bool,
    ) -> Result<(), CoreError> {
        self.reduce_slice_into(data, leading_len, kind, out, parallel)
    }

    /// Alias for [`Self::reduce_f32_into`] supporting all extended [`ReductionKind`] variants
    /// (`Mean`, `Sum`, `Count`, `Std`, `Var`, `Min`, `Max`, `Quantile`).
    pub fn reduce_ext_f32_into(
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
        self.reduce_f64_with_min_valid_frac(data, leading_len, kind, None, parallel)
    }

    /// Allocates and returns `(leading_len, n_regions)` reduction output from `f64` input
    /// with optional `min_valid_frac` valid-weight coverage thresholding.
    pub fn reduce_f64_with_min_valid_frac(
        &self,
        data: &[f64],
        leading_len: usize,
        kind: ReductionKind,
        min_valid_frac: Option<f64>,
        parallel: bool,
    ) -> Result<Vec<f64>, CoreError> {
        kind.validate()?;
        validate_min_valid_frac(min_valid_frac)?;
        let out_len = leading_len
            .checked_mul(self.n_regions)
            .ok_or_else(|| CoreError::InvalidGrid("output length overflow".to_string()))?;
        let mut out = vec![0.0f64; out_len];
        self.reduce_slice_into_with_options(
            data,
            leading_len,
            kind,
            min_valid_frac,
            &mut out,
            parallel,
        )?;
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
        self.reduce_f32_with_min_valid_frac(data, leading_len, kind, None, parallel)
    }

    /// Allocates and returns `(leading_len, n_regions)` reduction output from `f32` input
    /// with optional `min_valid_frac` valid-weight coverage thresholding.
    pub fn reduce_f32_with_min_valid_frac(
        &self,
        data: &[f32],
        leading_len: usize,
        kind: ReductionKind,
        min_valid_frac: Option<f64>,
        parallel: bool,
    ) -> Result<Vec<f64>, CoreError> {
        kind.validate()?;
        validate_min_valid_frac(min_valid_frac)?;
        let out_len = leading_len
            .checked_mul(self.n_regions)
            .ok_or_else(|| CoreError::InvalidGrid("output length overflow".to_string()))?;
        let mut out = vec![0.0f64; out_len];
        self.reduce_slice_into_with_options(
            data,
            leading_len,
            kind,
            min_valid_frac,
            &mut out,
            parallel,
        )?;
        Ok(out)
    }

    /// Evaluates multiple reduction statistics in a single memory pass over `f64` input,
    /// returning flattened `(kinds.len(), leading_len, n_regions)` output.
    pub fn reduce_multi_f64(
        &self,
        data: &[f64],
        leading_len: usize,
        kinds: &[ReductionKind],
        min_valid_frac: Option<f64>,
        parallel: bool,
    ) -> Result<Vec<f64>, CoreError> {
        self.reduce_multi_slice(data, leading_len, kinds, min_valid_frac, parallel)
    }

    /// Evaluates multiple reduction statistics in a single memory pass over `f32` input,
    /// returning flattened `(kinds.len(), leading_len, n_regions)` output.
    pub fn reduce_multi_f32(
        &self,
        data: &[f32],
        leading_len: usize,
        kinds: &[ReductionKind],
        min_valid_frac: Option<f64>,
        parallel: bool,
    ) -> Result<Vec<f64>, CoreError> {
        self.reduce_multi_slice(data, leading_len, kinds, min_valid_frac, parallel)
    }

    fn reduce_slice_into<T: SampleFloat>(
        &self,
        data: &[T],
        leading_len: usize,
        kind: ReductionKind,
        out: &mut [f64],
        parallel: bool,
    ) -> Result<(), CoreError> {
        self.reduce_slice_into_with_options(data, leading_len, kind, None, out, parallel)
    }

    fn reduce_slice_into_with_options<T: SampleFloat>(
        &self,
        data: &[T],
        leading_len: usize,
        kind: ReductionKind,
        min_valid_frac: Option<f64>,
        out: &mut [f64],
        parallel: bool,
    ) -> Result<(), CoreError> {
        kind.validate()?;
        let mvf = validate_min_valid_frac(min_valid_frac)?;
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
            let fill = if mvf.is_some_and(|v| v > 0.0) && !matches!(kind, ReductionKind::Count) {
                f64::NAN
            } else {
                empty_region_value(kind)
            };
            out.fill(fill);
            return Ok(());
        }

        let need_mvf = mvf.is_some_and(|v| v > 0.0) && !matches!(kind, ReductionKind::Count);
        let region_totals = if need_mvf {
            Some(self.region_total_weights())
        } else {
            None
        };

        let reduce_one_region = |grid: &[T], r: usize, scratch: &mut Vec<(f64, f64)>| -> f64 {
            let start = self.indptr[r];
            let end = self.indptr[r + 1];
            let cells = &self.cell_indices[start..end];
            let ws = &self.weights[start..end];
            let total_w = region_totals.as_ref().map_or(0.0, |t| t[r]);
            reduce_region_seq(
                grid,
                cells,
                ws,
                kind,
                need_mvf.then_some((mvf.unwrap_or(0.0), total_w)),
                scratch,
            )
        };

        let reduce_one_region_par = |grid: &[T], r: usize, scratch: &mut Vec<(f64, f64)>| -> f64 {
            let start = self.indptr[r];
            let end = self.indptr[r + 1];
            let len = end - start;
            if len < REDUCE_REGION_PAR_CHUNK {
                return reduce_one_region(grid, r, scratch);
            }
            let cells = &self.cell_indices[start..end];
            let ws = &self.weights[start..end];
            let total_w = region_totals.as_ref().map_or(0.0, |t| t[r]);
            let mvf_gate = need_mvf.then_some((mvf.unwrap_or(0.0), total_w));
            if let Some((_, tw)) = mvf_gate {
                if tw <= 0.0 {
                    return f64::NAN;
                }
            }
            let n_chunks = cells.len().div_ceil(REDUCE_REGION_PAR_CHUNK);
            match kind {
                ReductionKind::Mean => {
                    let partials = parallel::par_map_collect(n_chunks, |ci| {
                        let lo = ci * REDUCE_REGION_PAR_CHUNK;
                        let hi = (lo + REDUCE_REGION_PAR_CHUNK).min(cells.len());
                        let mut n = 0.0_f64;
                        let mut d = 0.0_f64;
                        for (&idx, &w) in cells[lo..hi].iter().zip(ws[lo..hi].iter()) {
                            let v = grid[idx as usize].to_f64();
                            if v.is_finite() {
                                n += v * w;
                                d += w;
                            }
                        }
                        (n, d)
                    });
                    let (num, den) = partials
                        .into_iter()
                        .fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
                    if coverage_insufficient(den, total_w, need_mvf.then_some(mvf.unwrap_or(0.0))) {
                        f64::NAN
                    } else if den > 0.0 {
                        num / den
                    } else {
                        f64::NAN
                    }
                }
                ReductionKind::Sum => {
                    let partials = parallel::par_map_collect(n_chunks, |ci| {
                        let lo = ci * REDUCE_REGION_PAR_CHUNK;
                        let hi = (lo + REDUCE_REGION_PAR_CHUNK).min(cells.len());
                        let mut s = 0.0_f64;
                        let mut d = 0.0_f64;
                        for (&idx, &w) in cells[lo..hi].iter().zip(ws[lo..hi].iter()) {
                            let v = grid[idx as usize].to_f64();
                            if v.is_finite() {
                                s += v * w;
                                if need_mvf && w.is_finite() && w > 0.0 {
                                    d += w;
                                }
                            }
                        }
                        (s, d)
                    });
                    let (sum, vw) = partials
                        .into_iter()
                        .fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
                    if need_mvf && coverage_insufficient(vw, total_w, mvf) {
                        f64::NAN
                    } else {
                        sum
                    }
                }
                ReductionKind::Count => {
                    let partials = parallel::par_map_collect(n_chunks, |ci| {
                        let lo = ci * REDUCE_REGION_PAR_CHUNK;
                        let hi = (lo + REDUCE_REGION_PAR_CHUNK).min(cells.len());
                        let mut c = 0usize;
                        for &idx in &cells[lo..hi] {
                            if grid[idx as usize].to_f64().is_finite() {
                                c += 1;
                            }
                        }
                        c
                    });
                    let cnt: usize = partials.into_iter().sum();
                    cnt as f64
                }
                ReductionKind::Var { ddof } | ReductionKind::Std { ddof } => {
                    let partials = parallel::par_map_collect(n_chunks, |ci| {
                        let lo = ci * REDUCE_REGION_PAR_CHUNK;
                        let hi = (lo + REDUCE_REGION_PAR_CHUNK).min(cells.len());
                        let mut a = VarAccum::default();
                        for (&idx, &w) in cells[lo..hi].iter().zip(ws[lo..hi].iter()) {
                            a.push(grid[idx as usize].to_f64(), w);
                        }
                        a
                    });
                    let acc = partials
                        .into_iter()
                        .fold(VarAccum::default(), VarAccum::merge);
                    if need_mvf && coverage_insufficient(acc.w_sum, total_w, mvf) {
                        f64::NAN
                    } else if matches!(kind, ReductionKind::Std { .. }) {
                        acc.finalize_std(ddof)
                    } else {
                        acc.finalize_var(ddof)
                    }
                }
                ReductionKind::Min => {
                    let partials = parallel::par_map_collect(n_chunks, |ci| {
                        let lo = ci * REDUCE_REGION_PAR_CHUNK;
                        let hi = (lo + REDUCE_REGION_PAR_CHUNK).min(cells.len());
                        let mut local = f64::INFINITY;
                        let mut d = 0.0_f64;
                        for (&idx, &w) in cells[lo..hi].iter().zip(ws[lo..hi].iter()) {
                            let v = grid[idx as usize].to_f64();
                            if v.is_finite() {
                                if v < local {
                                    local = v;
                                }
                                if need_mvf && w.is_finite() && w > 0.0 {
                                    d += w;
                                }
                            }
                        }
                        (local, d)
                    });
                    let (m, vw) = partials
                        .into_iter()
                        .fold((f64::INFINITY, 0.0), |a, b| (a.0.min(b.0), a.1 + b.1));
                    if (need_mvf && coverage_insufficient(vw, total_w, mvf)) || !m.is_finite() {
                        f64::NAN
                    } else {
                        m
                    }
                }
                ReductionKind::Max => {
                    let partials = parallel::par_map_collect(n_chunks, |ci| {
                        let lo = ci * REDUCE_REGION_PAR_CHUNK;
                        let hi = (lo + REDUCE_REGION_PAR_CHUNK).min(cells.len());
                        let mut local = f64::NEG_INFINITY;
                        let mut d = 0.0_f64;
                        for (&idx, &w) in cells[lo..hi].iter().zip(ws[lo..hi].iter()) {
                            let v = grid[idx as usize].to_f64();
                            if v.is_finite() {
                                if v > local {
                                    local = v;
                                }
                                if need_mvf && w.is_finite() && w > 0.0 {
                                    d += w;
                                }
                            }
                        }
                        (local, d)
                    });
                    let (m, vw) = partials
                        .into_iter()
                        .fold((f64::NEG_INFINITY, 0.0), |a, b| (a.0.max(b.0), a.1 + b.1));
                    if (need_mvf && coverage_insufficient(vw, total_w, mvf)) || !m.is_finite() {
                        f64::NAN
                    } else {
                        m
                    }
                }
                ReductionKind::Quantile { q } => {
                    scratch.clear();
                    scratch.reserve(cells.len().saturating_sub(scratch.capacity()));
                    let mut vw = 0.0_f64;
                    for (&idx, &w) in cells.iter().zip(ws.iter()) {
                        let v = grid[idx as usize].to_f64();
                        if v.is_finite() && w.is_finite() && w > 0.0 {
                            vw += w;
                            scratch.push((v, w));
                        }
                    }
                    if need_mvf && coverage_insufficient(vw, total_w, mvf) {
                        f64::NAN
                    } else if scratch.len() >= REDUCE_REGION_PAR_CHUNK {
                        scratch.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                        compute_quantile_presorted(scratch, q)
                    } else {
                        compute_quantile_unsorted(scratch, q)
                    }
                }
                ReductionKind::Skew | ReductionKind::Kurtosis => {
                    let partials = parallel::par_map_collect(n_chunks, |ci| {
                        let lo = ci * REDUCE_REGION_PAR_CHUNK;
                        let hi = (lo + REDUCE_REGION_PAR_CHUNK).min(cells.len());
                        let mut a = MomentAccum::default();
                        for (&idx, &w) in cells[lo..hi].iter().zip(ws[lo..hi].iter()) {
                            a.push(grid[idx as usize].to_f64(), w);
                        }
                        a
                    });
                    let acc = partials
                        .into_iter()
                        .fold(MomentAccum::default(), MomentAccum::merge);
                    if need_mvf && coverage_insufficient(acc.w_sum, total_w, mvf) {
                        f64::NAN
                    } else if matches!(kind, ReductionKind::Skew) {
                        acc.finalize_skew()
                    } else {
                        acc.finalize_kurtosis()
                    }
                }
                ReductionKind::ArgMin => {
                    let partials = parallel::par_map_collect(n_chunks, |ci| {
                        let lo = ci * REDUCE_REGION_PAR_CHUNK;
                        let hi = (lo + REDUCE_REGION_PAR_CHUNK).min(cells.len());
                        let mut local = f64::INFINITY;
                        let mut local_idx = -1_i64;
                        let mut d = 0.0_f64;
                        for (&cidx, &w) in cells[lo..hi].iter().zip(ws[lo..hi].iter()) {
                            let v = grid[cidx as usize].to_f64();
                            if v.is_finite() {
                                let ci_val = cidx as i64;
                                if v < local
                                    || (v == local && (local_idx < 0 || ci_val < local_idx))
                                {
                                    local = v;
                                    local_idx = ci_val;
                                }
                                if need_mvf && w.is_finite() && w > 0.0 {
                                    d += w;
                                }
                            }
                        }
                        (local, local_idx, d)
                    });
                    let (m, idx, vw) =
                        partials
                            .into_iter()
                            .fold((f64::INFINITY, -1_i64, 0.0), |a, b| {
                                let (bv, bi) = pick_min_pair(a.0, a.1, b.0, b.1);
                                (bv, bi, a.2 + b.2)
                            });
                    if (need_mvf && coverage_insufficient(vw, total_w, mvf))
                        || !m.is_finite()
                        || idx < 0
                    {
                        f64::NAN
                    } else {
                        idx as f64
                    }
                }
                ReductionKind::ArgMax => {
                    let partials = parallel::par_map_collect(n_chunks, |ci| {
                        let lo = ci * REDUCE_REGION_PAR_CHUNK;
                        let hi = (lo + REDUCE_REGION_PAR_CHUNK).min(cells.len());
                        let mut local = f64::NEG_INFINITY;
                        let mut local_idx = -1_i64;
                        let mut d = 0.0_f64;
                        for (&cidx, &w) in cells[lo..hi].iter().zip(ws[lo..hi].iter()) {
                            let v = grid[cidx as usize].to_f64();
                            if v.is_finite() {
                                let ci_val = cidx as i64;
                                if v > local
                                    || (v == local && (local_idx < 0 || ci_val < local_idx))
                                {
                                    local = v;
                                    local_idx = ci_val;
                                }
                                if need_mvf && w.is_finite() && w > 0.0 {
                                    d += w;
                                }
                            }
                        }
                        (local, local_idx, d)
                    });
                    let (m, idx, vw) =
                        partials
                            .into_iter()
                            .fold((f64::NEG_INFINITY, -1_i64, 0.0), |a, b| {
                                let (bv, bi) = pick_max_pair(a.0, a.1, b.0, b.1);
                                (bv, bi, a.2 + b.2)
                            });
                    if (need_mvf && coverage_insufficient(vw, total_w, mvf))
                        || !m.is_finite()
                        || idx < 0
                    {
                        f64::NAN
                    } else {
                        idx as f64
                    }
                }
                ReductionKind::WeightSum => {
                    let partials = parallel::par_map_collect(n_chunks, |ci| {
                        let lo = ci * REDUCE_REGION_PAR_CHUNK;
                        let hi = (lo + REDUCE_REGION_PAR_CHUNK).min(cells.len());
                        let mut d = 0.0_f64;
                        for (&idx, &w) in cells[lo..hi].iter().zip(ws[lo..hi].iter()) {
                            if grid[idx as usize].to_f64().is_finite() && w.is_finite() && w > 0.0 {
                                d += w;
                            }
                        }
                        d
                    });
                    let vw: f64 = partials.into_iter().sum();
                    if need_mvf && coverage_insufficient(vw, total_w, mvf) {
                        f64::NAN
                    } else {
                        vw
                    }
                }
            }
        };

        if parallel && leading_len >= 4 {
            parallel::par_for_each_chunk_mut_with_init(
                out,
                self.n_regions,
                Vec::<(f64, f64)>::new,
                |scratch, t, out_row| {
                    let grid = &data[t * self.n_cells..(t + 1) * self.n_cells];
                    for (r, dst) in out_row.iter_mut().enumerate() {
                        *dst = reduce_one_region(grid, r, scratch);
                    }
                },
            );
        } else if parallel
            && self.nnz() >= REDUCE_PAR_NNZ_THRESHOLD
            && parallel::current_num_threads() > 1
        {
            let enough_regions = self.n_regions >= parallel::current_num_threads() * 2;
            let mut seq_scratch = Vec::new();
            for (t, out_row) in out.chunks_exact_mut(self.n_regions).enumerate() {
                let grid = &data[t * self.n_cells..(t + 1) * self.n_cells];
                if enough_regions {
                    parallel::par_for_each_chunk_mut_with_init(
                        out_row,
                        1,
                        Vec::<(f64, f64)>::new,
                        |scratch, r, slot| {
                            slot[0] = reduce_one_region(grid, r, scratch);
                        },
                    );
                } else {
                    for (r, dst) in out_row.iter_mut().enumerate() {
                        *dst = reduce_one_region_par(grid, r, &mut seq_scratch);
                    }
                }
            }
        } else {
            let mut scratch = Vec::new();
            for (t, out_row) in out.chunks_exact_mut(self.n_regions).enumerate() {
                let grid = &data[t * self.n_cells..(t + 1) * self.n_cells];
                for (r, dst) in out_row.iter_mut().enumerate() {
                    *dst = reduce_one_region(grid, r, &mut scratch);
                }
            }
        }

        Ok(())
    }

    fn reduce_multi_slice<T: SampleFloat>(
        &self,
        data: &[T],
        leading_len: usize,
        kinds: &[ReductionKind],
        min_valid_frac: Option<f64>,
        parallel: bool,
    ) -> Result<Vec<f64>, CoreError> {
        for &k in kinds {
            k.validate()?;
        }
        let mvf = validate_min_valid_frac(min_valid_frac)?;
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
        let n_stats = kinds.len();
        let stride_t_r = leading_len
            .checked_mul(self.n_regions)
            .ok_or_else(|| CoreError::InvalidGrid("output slice length overflow".to_string()))?;
        let out_len = n_stats
            .checked_mul(stride_t_r)
            .ok_or_else(|| CoreError::InvalidGrid("multi-stat output overflow".to_string()))?;
        let mut out = vec![0.0_f64; out_len];
        if n_stats == 0 || leading_len == 0 || self.n_regions == 0 {
            return Ok(out);
        }
        if self.n_cells == 0 {
            let gate = mvf.is_some_and(|v| v > 0.0);
            for (s_idx, &kind) in kinds.iter().enumerate() {
                let fill = if gate && !matches!(kind, ReductionKind::Count) {
                    f64::NAN
                } else {
                    empty_region_value(kind)
                };
                out[s_idx * stride_t_r..(s_idx + 1) * stride_t_r].fill(fill);
            }
            return Ok(out);
        }

        let flags = MultiFlags::from_kinds(kinds);
        let region_totals = self.region_total_weights();
        let eval_slice_region =
            |grid: &[T], r: usize, scratch: &mut Vec<(f64, f64)>| -> (MultiAccum, bool) {
                let start = self.indptr[r];
                let end = self.indptr[r + 1];
                let cells = &self.cell_indices[start..end];
                let ws = &self.weights[start..end];
                let mut acc = MultiAccum::default();
                if flags.need_samples {
                    scratch.clear();
                    for (&idx, &w) in cells.iter().zip(ws.iter()) {
                        let v = grid[idx as usize].to_f64();
                        acc.push_at(v, w, idx, flags);
                        if v.is_finite() && w.is_finite() && w > 0.0 {
                            scratch.push((v, w));
                        }
                    }
                    if scratch.len() > 1 {
                        scratch.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                    }
                    (acc, true)
                } else {
                    for (&idx, &w) in cells.iter().zip(ws.iter()) {
                        acc.push_at(grid[idx as usize].to_f64(), w, idx, flags);
                    }
                    (acc, false)
                }
            };

        let threads = parallel::current_num_threads();
        let use_par = parallel && threads > 1;
        let out_ptr = out.as_mut_ptr() as usize;

        if use_par && leading_len >= 4 {
            parallel::par_for_each_index_with_init(
                leading_len,
                Vec::<(f64, f64)>::new,
                |scratch, t| {
                    let grid = &data[t * self.n_cells..(t + 1) * self.n_cells];
                    let ptr = out_ptr as *mut f64;
                    let mut tmp = vec![0.0_f64; n_stats];
                    for (r, &total_w) in region_totals.iter().enumerate() {
                        let (acc, has_samples) = eval_slice_region(grid, r, scratch);
                        let samples_ref = if has_samples { scratch.as_slice() } else { &[] };
                        finalize_multi_slice(
                            &acc,
                            samples_ref,
                            kinds,
                            total_w,
                            mvf,
                            1,
                            0,
                            &mut tmp,
                        );
                        let base_idx = t * self.n_regions + r;
                        for (s_idx, &val) in tmp.iter().enumerate() {
                            // SAFETY: Each `(t, r)` pair maps to disjoint slots `s_idx * stride_t_r + t * n_regions + r`.
                            unsafe {
                                *ptr.add(s_idx * stride_t_r + base_idx) = val;
                            }
                        }
                    }
                },
            );
        } else if use_par && self.nnz() >= REDUCE_PAR_NNZ_THRESHOLD && self.n_regions >= 2 {
            for t in 0..leading_len {
                let grid = &data[t * self.n_cells..(t + 1) * self.n_cells];
                parallel::par_for_each_index_with_init(
                    self.n_regions,
                    Vec::<(f64, f64)>::new,
                    |scratch, r| {
                        let (acc, has_samples) = eval_slice_region(grid, r, scratch);
                        let samples_ref = if has_samples { scratch.as_slice() } else { &[] };
                        let mut tmp = vec![0.0_f64; n_stats];
                        finalize_multi_slice(
                            &acc,
                            samples_ref,
                            kinds,
                            region_totals[r],
                            mvf,
                            1,
                            0,
                            &mut tmp,
                        );
                        let ptr = out_ptr as *mut f64;
                        let base_idx = t * self.n_regions + r;
                        for (s_idx, &val) in tmp.iter().enumerate() {
                            // SAFETY: `r` is unique per task in `0..self.n_regions`.
                            unsafe {
                                *ptr.add(s_idx * stride_t_r + base_idx) = val;
                            }
                        }
                    },
                );
            }
        } else {
            let mut scratch = Vec::new();
            for t in 0..leading_len {
                let grid = &data[t * self.n_cells..(t + 1) * self.n_cells];
                for (r, &total_w) in region_totals.iter().enumerate() {
                    let (acc, has_samples) = eval_slice_region(grid, r, &mut scratch);
                    let samples_ref = if has_samples { scratch.as_slice() } else { &[] };
                    finalize_multi_slice(
                        &acc,
                        samples_ref,
                        kinds,
                        total_w,
                        mvf,
                        stride_t_r,
                        t * self.n_regions + r,
                        &mut out,
                    );
                }
            }
        }

        Ok(out)
    }

    /// Computes weighted categorical value counts per leading slice × region (`sorted by code`).
    pub fn reduce_value_counts_i64(
        &self,
        data: &[i64],
        leading_len: usize,
        nodata: Option<i64>,
        min_valid_frac: Option<f64>,
        parallel: bool,
    ) -> Result<Vec<Vec<(i64, f64)>>, CoreError> {
        let mvf = validate_min_valid_frac(min_valid_frac)?;
        let expected_len = leading_len
            .checked_mul(self.n_cells)
            .ok_or_else(|| CoreError::InvalidGrid("input data length overflow".to_string()))?;
        if data.len() != expected_len {
            return Err(CoreError::InvalidGrid(format!(
                "data length ({}) does not match leading_len * n_cells ({})",
                data.len(),
                expected_len
            )));
        }
        let out_len = leading_len
            .checked_mul(self.n_regions)
            .ok_or_else(|| CoreError::InvalidGrid("output length overflow".to_string()))?;
        if out_len == 0 {
            return Ok(Vec::new());
        }

        let region_totals = self.region_total_weights();
        let eval_cell_counts = |grid: &[i64], r: usize, total_w: f64| -> Vec<(i64, f64)> {
            let start = self.indptr[r];
            let end = self.indptr[r + 1];
            let cells = &self.cell_indices[start..end];
            let ws = &self.weights[start..end];
            let mut valid_w = 0.0_f64;
            let mut counts: HashMap<i64, f64> = HashMap::new();
            for (&idx, &w) in cells.iter().zip(ws.iter()) {
                if !w.is_finite() || w <= 0.0 {
                    continue;
                }
                let code = grid[idx as usize];
                if nodata == Some(code) {
                    continue;
                }
                valid_w += w;
                *counts.entry(code).or_insert(0.0) += w;
            }
            if coverage_insufficient(valid_w, total_w, mvf) || counts.is_empty() {
                return Vec::new();
            }
            let mut sorted: Vec<(i64, f64)> = counts.into_iter().collect();
            sorted.sort_unstable_by_key(|&(code, _)| code);
            sorted
        };

        let threads = parallel::current_num_threads();
        let use_par = parallel && threads > 1;
        let mut out = vec![Vec::new(); out_len];

        if use_par && leading_len >= 4 {
            parallel::par_for_each_chunk_mut(&mut out, self.n_regions, |t, out_slice| {
                let grid = &data[t * self.n_cells..(t + 1) * self.n_cells];
                for (r, dst) in out_slice.iter_mut().enumerate() {
                    *dst = eval_cell_counts(grid, r, region_totals[r]);
                }
            });
        } else {
            for t in 0..leading_len {
                let grid = &data[t * self.n_cells..(t + 1) * self.n_cells];
                for (r, &total_w) in region_totals.iter().enumerate() {
                    out[t * self.n_regions + r] = eval_cell_counts(grid, r, total_w);
                }
            }
        }
        Ok(out)
    }

    /// Computes weighted categorical majority class per leading slice × region (`f64::NAN` if empty/below `min_valid_frac`).
    pub fn reduce_majority_i64(
        &self,
        data: &[i64],
        leading_len: usize,
        nodata: Option<i64>,
        min_valid_frac: Option<f64>,
        parallel: bool,
    ) -> Result<Vec<f64>, CoreError> {
        let counts =
            self.reduce_value_counts_i64(data, leading_len, nodata, min_valid_frac, parallel)?;
        let out = counts
            .into_iter()
            .map(|entries| {
                let mut best: Option<(i64, f64)> = None;
                for (code, w) in entries {
                    best = match best {
                        None => Some((code, w)),
                        Some((bc, bw)) if w > bw || (w == bw && code < bc) => Some((code, w)),
                        Some(prev) => Some(prev),
                    };
                }
                best.map_or(f64::NAN, |(code, _)| code as f64)
            })
            .collect();
        Ok(out)
    }

    /// Computes regional extrema `(values, flat_indices)` over `f64` input with deterministic
    /// smallest-`cell_idx` tie-breaking, returning `(f64::NAN, -1)` when empty or below `min_valid_frac`.
    pub fn reduce_arg_extrema_f64(
        &self,
        data: &[f64],
        leading_len: usize,
        is_max: bool,
        min_valid_frac: Option<f64>,
        parallel: bool,
    ) -> Result<(Vec<f64>, Vec<i64>), CoreError> {
        self.reduce_arg_extrema_slice(data, leading_len, is_max, min_valid_frac, parallel)
    }

    /// Computes regional extrema `(values, flat_indices)` over `f32` input with deterministic
    /// smallest-`cell_idx` tie-breaking, returning `(f64::NAN, -1)` when empty or below `min_valid_frac`.
    pub fn reduce_arg_extrema_f32(
        &self,
        data: &[f32],
        leading_len: usize,
        is_max: bool,
        min_valid_frac: Option<f64>,
        parallel: bool,
    ) -> Result<(Vec<f64>, Vec<i64>), CoreError> {
        self.reduce_arg_extrema_slice(data, leading_len, is_max, min_valid_frac, parallel)
    }

    fn reduce_arg_extrema_slice<T: SampleFloat>(
        &self,
        data: &[T],
        leading_len: usize,
        is_max: bool,
        min_valid_frac: Option<f64>,
        parallel: bool,
    ) -> Result<(Vec<f64>, Vec<i64>), CoreError> {
        let mvf = validate_min_valid_frac(min_valid_frac)?;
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
        let out_len = leading_len
            .checked_mul(self.n_regions)
            .ok_or_else(|| CoreError::InvalidGrid("output length overflow".to_string()))?;
        let mut vals = vec![f64::NAN; out_len];
        let mut idxs = vec![-1_i64; out_len];
        if leading_len == 0 || self.n_regions == 0 || self.n_cells == 0 {
            return Ok((vals, idxs));
        }

        let need_mvf = mvf.is_some_and(|v| v > 0.0);
        let region_totals = if need_mvf {
            Some(self.region_total_weights())
        } else {
            None
        };
        let init_val = if is_max {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };

        let eval_region_seq = |grid: &[T], r: usize| -> (f64, i64) {
            let start = self.indptr[r];
            let end = self.indptr[r + 1];
            let cells = &self.cell_indices[start..end];
            let ws = &self.weights[start..end];
            let total_w = region_totals.as_ref().map_or(0.0, |t| t[r]);
            if need_mvf && total_w <= 0.0 {
                return (f64::NAN, -1);
            }
            let mut best = init_val;
            let mut best_idx = -1_i64;
            let mut vw = 0.0_f64;
            for (&cidx, &w) in cells.iter().zip(ws.iter()) {
                let v = grid[cidx as usize].to_f64();
                if v.is_finite() {
                    let ci = cidx as i64;
                    let better = if is_max { v > best } else { v < best };
                    if better || (v == best && (best_idx < 0 || ci < best_idx)) {
                        best = v;
                        best_idx = ci;
                    }
                    if need_mvf && w.is_finite() && w > 0.0 {
                        vw += w;
                    }
                }
            }
            if (need_mvf && coverage_insufficient(vw, total_w, mvf))
                || !best.is_finite()
                || best_idx < 0
            {
                (f64::NAN, -1)
            } else {
                (best, best_idx)
            }
        };

        let eval_region_par = |grid: &[T], r: usize| -> (f64, i64) {
            let start = self.indptr[r];
            let end = self.indptr[r + 1];
            if end - start < REDUCE_REGION_PAR_CHUNK {
                return eval_region_seq(grid, r);
            }
            let cells = &self.cell_indices[start..end];
            let ws = &self.weights[start..end];
            let total_w = region_totals.as_ref().map_or(0.0, |t| t[r]);
            if need_mvf && total_w <= 0.0 {
                return (f64::NAN, -1);
            }
            let n_chunks = cells.len().div_ceil(REDUCE_REGION_PAR_CHUNK);
            let partials = parallel::par_map_collect(n_chunks, |ci| {
                let lo = ci * REDUCE_REGION_PAR_CHUNK;
                let hi = (lo + REDUCE_REGION_PAR_CHUNK).min(cells.len());
                let mut local = init_val;
                let mut local_idx = -1_i64;
                let mut d = 0.0_f64;
                for (&cidx, &w) in cells[lo..hi].iter().zip(ws[lo..hi].iter()) {
                    let v = grid[cidx as usize].to_f64();
                    if v.is_finite() {
                        let ci_val = cidx as i64;
                        let better = if is_max { v > local } else { v < local };
                        if better || (v == local && (local_idx < 0 || ci_val < local_idx)) {
                            local = v;
                            local_idx = ci_val;
                        }
                        if need_mvf && w.is_finite() && w > 0.0 {
                            d += w;
                        }
                    }
                }
                (local, local_idx, d)
            });
            let (best, best_idx, vw) =
                partials.into_iter().fold((init_val, -1_i64, 0.0), |a, b| {
                    let (bv, bi) = if is_max {
                        pick_max_pair(a.0, a.1, b.0, b.1)
                    } else {
                        pick_min_pair(a.0, a.1, b.0, b.1)
                    };
                    (bv, bi, a.2 + b.2)
                });
            if (need_mvf && coverage_insufficient(vw, total_w, mvf))
                || !best.is_finite()
                || best_idx < 0
            {
                (f64::NAN, -1)
            } else {
                (best, best_idx)
            }
        };

        let threads = parallel::current_num_threads();
        if parallel && leading_len >= 4 {
            parallel::par_for_each_chunk_mut_pair(
                &mut vals,
                &mut idxs,
                self.n_regions,
                |t, val_row, idx_row| {
                    let grid = &data[t * self.n_cells..(t + 1) * self.n_cells];
                    for r in 0..self.n_regions {
                        let (v, i) = eval_region_seq(grid, r);
                        val_row[r] = v;
                        idx_row[r] = i;
                    }
                },
            );
        } else if parallel && self.nnz() >= REDUCE_PAR_NNZ_THRESHOLD && threads > 1 {
            let enough_regions = self.n_regions >= threads * 2;
            for (t, (val_row, idx_row)) in vals
                .chunks_exact_mut(self.n_regions)
                .zip(idxs.chunks_exact_mut(self.n_regions))
                .enumerate()
            {
                let grid = &data[t * self.n_cells..(t + 1) * self.n_cells];
                if enough_regions {
                    parallel::par_for_each_chunk_mut_pair(val_row, idx_row, 1, |r, vdst, idst| {
                        let (v, i) = eval_region_seq(grid, r);
                        vdst[0] = v;
                        idst[0] = i;
                    });
                } else {
                    for r in 0..self.n_regions {
                        let (v, i) = eval_region_par(grid, r);
                        val_row[r] = v;
                        idx_row[r] = i;
                    }
                }
            }
        } else {
            for (t, (val_row, idx_row)) in vals
                .chunks_exact_mut(self.n_regions)
                .zip(idxs.chunks_exact_mut(self.n_regions))
                .enumerate()
            {
                let grid = &data[t * self.n_cells..(t + 1) * self.n_cells];
                for r in 0..self.n_regions {
                    let (v, i) = eval_region_seq(grid, r);
                    val_row[r] = v;
                    idx_row[r] = i;
                }
            }
        }

        Ok((vals, idxs))
    }
}

/// Numerically stable online weighted higher-moment accumulator (Pébay binomial-shift identity).
///
/// Supports arbitrary parallel chunk merging (`merge`) matching single-point `push` 1:1.
#[derive(Debug, Clone, Copy, Default)]
pub struct MomentAccum {
    pub count: usize,
    pub w_sum: f64,
    pub mean: f64,
    pub m2: f64,
    pub m3: f64,
    pub m4: f64,
}

impl MomentAccum {
    #[inline]
    pub fn push(&mut self, x: f64, w: f64) {
        if !x.is_finite() || !w.is_finite() || w <= 0.0 {
            return;
        }
        *self = self.merge(Self {
            count: 1,
            w_sum: w,
            mean: x,
            m2: 0.0,
            m3: 0.0,
            m4: 0.0,
        });
    }

    #[inline]
    pub fn merge(self, other: Self) -> Self {
        if self.count == 0 || self.w_sum <= 0.0 {
            return other;
        }
        if other.count == 0 || other.w_sum <= 0.0 {
            return self;
        }
        let wa = self.w_sum;
        let wb = other.w_sum;
        let w_tot = wa + wb;
        let delta = other.mean - self.mean;
        let delta_over_w = delta / w_tot;
        let wa_wb = wa * wb;
        let wa_wb_delta2_over_w = wa_wb * delta * delta_over_w;

        let mean = self.mean + delta * (wb / w_tot);
        let m2 = self.m2 + other.m2 + wa_wb_delta2_over_w;
        let m3 = self.m3
            + other.m3
            + wa_wb_delta2_over_w * delta_over_w * (wa - wb)
            + 3.0 * delta_over_w * (wa * other.m2 - wb * self.m2);
        let m4 = self.m4
            + other.m4
            + wa_wb_delta2_over_w * delta_over_w * delta_over_w * (wa * wa - wa_wb + wb * wb)
            + 6.0 * delta_over_w * delta_over_w * (wb * wb * self.m2 + wa * wa * other.m2)
            + 4.0 * delta_over_w * (wa * other.m3 - wb * self.m3);

        Self {
            count: self.count + other.count,
            w_sum: w_tot,
            mean,
            m2,
            m3,
            m4,
        }
    }

    #[inline]
    pub fn finalize_skew(self) -> f64 {
        if self.count < 3
            || !self.w_sum.is_finite()
            || self.w_sum <= 0.0
            || !self.m2.is_finite()
            || self.m2 <= 0.0
        {
            return f64::NAN;
        }
        let var = self.m2 / self.w_sum;
        (self.m3 / self.w_sum) / var.powf(1.5)
    }

    #[inline]
    pub fn finalize_kurtosis(self) -> f64 {
        if self.count < 4
            || !self.w_sum.is_finite()
            || self.w_sum <= 0.0
            || !self.m2.is_finite()
            || self.m2 <= 0.0
        {
            return f64::NAN;
        }
        let var = self.m2 / self.w_sum;
        (self.m4 / self.w_sum) / (var * var) - 3.0
    }
}

/// Numerically stable online weighted variance accumulator (West / Chan parallel Welford).
///
/// Uses reliability-weight formulas consistent across `ddof`:
/// - `ddof = 0`: `M2 / sum(w)`
/// - `ddof >= 1`: `(sum(w) / (sum(w)^2 - ddof * sum(w^2))) * M2`
///   (reduces identically to `M2 / (n - ddof)` for uniform weights; yields `NaN` when
///   `count <= ddof` or `sum(w)^2 <= ddof * sum(w^2)`).
#[derive(Debug, Clone, Copy, Default)]
pub struct VarAccum {
    pub count: usize,
    pub w_sum: f64,
    pub w2_sum: f64,
    pub mean: f64,
    pub m2: f64,
}

impl VarAccum {
    #[inline]
    pub fn push(&mut self, x: f64, w: f64) {
        if !x.is_finite() || !w.is_finite() || w <= 0.0 {
            return;
        }
        let w_new = self.w_sum + w;
        let delta = x - self.mean;
        self.mean += (w / w_new) * delta;
        let delta2 = x - self.mean;
        self.m2 += w * delta * delta2;
        self.w_sum = w_new;
        self.w2_sum += w * w;
        self.count += 1;
    }

    #[inline]
    pub fn merge(self, other: Self) -> Self {
        if self.count == 0 {
            return other;
        }
        if other.count == 0 {
            return self;
        }
        let w_tot = self.w_sum + other.w_sum;
        let delta = other.mean - self.mean;
        Self {
            count: self.count + other.count,
            w_sum: w_tot,
            w2_sum: self.w2_sum + other.w2_sum,
            mean: self.mean + delta * (other.w_sum / w_tot),
            m2: self.m2 + other.m2 + delta * delta * (self.w_sum * other.w_sum / w_tot),
        }
    }

    #[inline]
    pub fn finalize_var(self, ddof: u8) -> f64 {
        let d = ddof as usize;
        if self.count == 0 || self.w_sum <= 0.0 || self.count <= d {
            return f64::NAN;
        }
        if d == 0 {
            (self.m2 / self.w_sum).max(0.0)
        } else {
            let denom = self.w_sum * self.w_sum - (ddof as f64) * self.w2_sum;
            if !denom.is_finite() || denom <= 0.0 {
                f64::NAN
            } else {
                ((self.w_sum / denom) * self.m2).max(0.0)
            }
        }
    }

    #[inline]
    pub fn finalize_std(self, ddof: u8) -> f64 {
        self.finalize_var(ddof).sqrt()
    }
}

#[inline]
fn empty_region_value(kind: ReductionKind) -> f64 {
    match kind {
        ReductionKind::Sum | ReductionKind::Count | ReductionKind::WeightSum => 0.0,
        ReductionKind::Mean
        | ReductionKind::Std { .. }
        | ReductionKind::Var { .. }
        | ReductionKind::Min
        | ReductionKind::Max
        | ReductionKind::Quantile { .. }
        | ReductionKind::Skew
        | ReductionKind::Kurtosis
        | ReductionKind::ArgMin
        | ReductionKind::ArgMax => f64::NAN,
    }
}

#[inline]
fn compute_quantile_presorted(samples: &[(f64, f64)], q: f64) -> f64 {
    let n = samples.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return samples[0].0;
    }
    let w0 = samples[0].1;
    let tol = 1e-12 * w0.abs().max(1.0);
    let uniform = samples.iter().all(|&(_, w)| (w - w0).abs() <= tol);
    if uniform {
        let pos = q * ((n - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = (lo + 1).min(n - 1);
        let frac = pos - (lo as f64);
        let v_lo = samples[lo].0;
        let v_hi = samples[hi].0;
        return v_lo + frac * (v_hi - v_lo);
    }

    let total_w: f64 = samples.iter().map(|&(_, w)| w).sum();
    if !total_w.is_finite() || total_w <= 0.0 {
        return f64::NAN;
    }
    let target = q * total_w;
    let mut cum_w = 0.0_f64;
    let mut prev_mid = 0.0_f64;
    let mut prev_val = samples[0].0;
    for (i, &(val, w)) in samples.iter().enumerate() {
        let mid = cum_w + 0.5 * w;
        if i == 0 {
            if target <= mid {
                return val;
            }
        } else if target <= mid {
            let denom = mid - prev_mid;
            if denom <= 0.0 {
                return val;
            }
            let alpha = ((target - prev_mid) / denom).clamp(0.0, 1.0);
            return prev_val + alpha * (val - prev_val);
        }
        cum_w += w;
        prev_mid = mid;
        prev_val = val;
    }
    samples[n - 1].0
}

#[inline]
fn compute_quantile_unsorted(samples: &mut [(f64, f64)], q: f64) -> f64 {
    if samples.is_empty() {
        return f64::NAN;
    }
    if samples.len() > 1 {
        samples.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    }
    compute_quantile_presorted(samples, q)
}

#[inline]
fn reduce_region_seq<T: SampleFloat>(
    grid: &[T],
    cells: &[u32],
    ws: &[f64],
    kind: ReductionKind,
    mvf_gate: Option<(f64, f64)>,
    scratch: &mut Vec<(f64, f64)>,
) -> f64 {
    if let Some((mvf, tw)) = mvf_gate {
        if mvf > 0.0 && tw <= 0.0 {
            return f64::NAN;
        }
    }
    let check_cov = |vw: f64| -> bool {
        match mvf_gate {
            Some((mvf, tw)) => coverage_insufficient(vw, tw, Some(mvf)),
            None => false,
        }
    };
    match kind {
        ReductionKind::Mean => {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for (&idx, &w) in cells.iter().zip(ws.iter()) {
                let v = grid[idx as usize].to_f64();
                if v.is_finite() {
                    num += v * w;
                    den += w;
                }
            }
            if check_cov(den) {
                f64::NAN
            } else if den > 0.0 {
                num / den
            } else {
                f64::NAN
            }
        }
        ReductionKind::Sum => {
            let mut sum = 0.0_f64;
            let mut vw = 0.0_f64;
            let track = mvf_gate.is_some();
            for (&idx, &w) in cells.iter().zip(ws.iter()) {
                let v = grid[idx as usize].to_f64();
                if v.is_finite() {
                    sum += v * w;
                    if track && w.is_finite() && w > 0.0 {
                        vw += w;
                    }
                }
            }
            if check_cov(vw) {
                f64::NAN
            } else {
                sum
            }
        }
        ReductionKind::Count => {
            let mut cnt = 0usize;
            for &idx in cells {
                if grid[idx as usize].to_f64().is_finite() {
                    cnt += 1;
                }
            }
            cnt as f64
        }
        ReductionKind::Var { ddof } | ReductionKind::Std { ddof } => {
            let mut acc = VarAccum::default();
            for (&idx, &w) in cells.iter().zip(ws.iter()) {
                acc.push(grid[idx as usize].to_f64(), w);
            }
            if check_cov(acc.w_sum) {
                f64::NAN
            } else if matches!(kind, ReductionKind::Std { .. }) {
                acc.finalize_std(ddof)
            } else {
                acc.finalize_var(ddof)
            }
        }
        ReductionKind::Min => {
            let mut best = f64::INFINITY;
            let mut vw = 0.0_f64;
            let track = mvf_gate.is_some();
            for (&idx, &w) in cells.iter().zip(ws.iter()) {
                let v = grid[idx as usize].to_f64();
                if v.is_finite() {
                    if v < best {
                        best = v;
                    }
                    if track && w.is_finite() && w > 0.0 {
                        vw += w;
                    }
                }
            }
            if check_cov(vw) || !best.is_finite() {
                f64::NAN
            } else {
                best
            }
        }
        ReductionKind::Max => {
            let mut best = f64::NEG_INFINITY;
            let mut vw = 0.0_f64;
            let track = mvf_gate.is_some();
            for (&idx, &w) in cells.iter().zip(ws.iter()) {
                let v = grid[idx as usize].to_f64();
                if v.is_finite() {
                    if v > best {
                        best = v;
                    }
                    if track && w.is_finite() && w > 0.0 {
                        vw += w;
                    }
                }
            }
            if check_cov(vw) || !best.is_finite() {
                f64::NAN
            } else {
                best
            }
        }
        ReductionKind::Quantile { q } => {
            scratch.clear();
            let mut vw = 0.0_f64;
            for (&idx, &w) in cells.iter().zip(ws.iter()) {
                let v = grid[idx as usize].to_f64();
                if v.is_finite() && w.is_finite() && w > 0.0 {
                    vw += w;
                    scratch.push((v, w));
                }
            }
            if check_cov(vw) {
                f64::NAN
            } else {
                compute_quantile_unsorted(scratch, q)
            }
        }
        ReductionKind::Skew | ReductionKind::Kurtosis => {
            let mut acc = MomentAccum::default();
            for (&idx, &w) in cells.iter().zip(ws.iter()) {
                acc.push(grid[idx as usize].to_f64(), w);
            }
            if check_cov(acc.w_sum) {
                f64::NAN
            } else if matches!(kind, ReductionKind::Skew) {
                acc.finalize_skew()
            } else {
                acc.finalize_kurtosis()
            }
        }
        ReductionKind::ArgMin => {
            let mut best = f64::INFINITY;
            let mut best_idx = -1_i64;
            let mut vw = 0.0_f64;
            let track = mvf_gate.is_some();
            for (&idx, &w) in cells.iter().zip(ws.iter()) {
                let v = grid[idx as usize].to_f64();
                if v.is_finite() {
                    let ci = idx as i64;
                    if v < best || (v == best && (best_idx < 0 || ci < best_idx)) {
                        best = v;
                        best_idx = ci;
                    }
                    if track && w.is_finite() && w > 0.0 {
                        vw += w;
                    }
                }
            }
            if check_cov(vw) || !best.is_finite() || best_idx < 0 {
                f64::NAN
            } else {
                best_idx as f64
            }
        }
        ReductionKind::ArgMax => {
            let mut best = f64::NEG_INFINITY;
            let mut best_idx = -1_i64;
            let mut vw = 0.0_f64;
            let track = mvf_gate.is_some();
            for (&idx, &w) in cells.iter().zip(ws.iter()) {
                let v = grid[idx as usize].to_f64();
                if v.is_finite() {
                    let ci = idx as i64;
                    if v > best || (v == best && (best_idx < 0 || ci < best_idx)) {
                        best = v;
                        best_idx = ci;
                    }
                    if track && w.is_finite() && w > 0.0 {
                        vw += w;
                    }
                }
            }
            if check_cov(vw) || !best.is_finite() || best_idx < 0 {
                f64::NAN
            } else {
                best_idx as f64
            }
        }
        ReductionKind::WeightSum => {
            let mut vw = 0.0_f64;
            for (&idx, &w) in cells.iter().zip(ws.iter()) {
                let v = grid[idx as usize].to_f64();
                if v.is_finite() && w.is_finite() && w > 0.0 {
                    vw += w;
                }
            }
            if check_cov(vw) {
                f64::NAN
            } else {
                vw
            }
        }
    }
}

/// Evaluates any [`ReductionKind`] over a caller-provided slice of `(value, weight)` samples
/// (ignoring non-finite values or non-positive weights). Designed so external callers such as
/// strided NumPy reducers can reuse a per-thread `Vec<(f64, f64)>` scratch buffer with zero
/// heap allocations across leading slices.
pub fn reduce_cell_samples(
    samples: &mut [(f64, f64)],
    kind: ReductionKind,
) -> Result<f64, CoreError> {
    kind.validate()?;
    match kind {
        ReductionKind::Mean => {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for &(v, w) in samples.iter() {
                if v.is_finite() && w.is_finite() && w > 0.0 {
                    num += v * w;
                    den += w;
                }
            }
            Ok(if den > 0.0 { num / den } else { f64::NAN })
        }
        ReductionKind::Sum => {
            let mut sum = 0.0_f64;
            for &(v, w) in samples.iter() {
                if v.is_finite() && w.is_finite() && w > 0.0 {
                    sum += v * w;
                }
            }
            Ok(sum)
        }
        ReductionKind::Count => {
            let mut cnt = 0usize;
            for &(v, w) in samples.iter() {
                if v.is_finite() && w.is_finite() && w > 0.0 {
                    cnt += 1;
                }
            }
            Ok(cnt as f64)
        }
        ReductionKind::Var { ddof } | ReductionKind::Std { ddof } => {
            let mut acc = VarAccum::default();
            for &(v, w) in samples.iter() {
                acc.push(v, w);
            }
            Ok(if matches!(kind, ReductionKind::Std { .. }) {
                acc.finalize_std(ddof)
            } else {
                acc.finalize_var(ddof)
            })
        }
        ReductionKind::Min => {
            let mut best = f64::INFINITY;
            for &(v, w) in samples.iter() {
                if v.is_finite() && w.is_finite() && w > 0.0 && v < best {
                    best = v;
                }
            }
            Ok(if best.is_finite() { best } else { f64::NAN })
        }
        ReductionKind::Max => {
            let mut best = f64::NEG_INFINITY;
            for &(v, w) in samples.iter() {
                if v.is_finite() && w.is_finite() && w > 0.0 && v > best {
                    best = v;
                }
            }
            Ok(if best.is_finite() { best } else { f64::NAN })
        }
        ReductionKind::Quantile { q } => {
            let mut len = 0usize;
            for i in 0..samples.len() {
                let (v, w) = samples[i];
                if v.is_finite() && w.is_finite() && w > 0.0 {
                    samples[len] = (v, w);
                    len += 1;
                }
            }
            Ok(compute_quantile_unsorted(&mut samples[..len], q))
        }
        ReductionKind::Skew | ReductionKind::Kurtosis => {
            let mut acc = MomentAccum::default();
            for &(v, w) in samples.iter() {
                acc.push(v, w);
            }
            Ok(if matches!(kind, ReductionKind::Skew) {
                acc.finalize_skew()
            } else {
                acc.finalize_kurtosis()
            })
        }
        ReductionKind::ArgMin => {
            let mut best = f64::INFINITY;
            let mut best_idx: Option<usize> = None;
            for (i, &(v, w)) in samples.iter().enumerate() {
                if v.is_finite() && w.is_finite() && w > 0.0 && v < best {
                    best = v;
                    best_idx = Some(i);
                }
            }
            Ok(best_idx.map_or(f64::NAN, |i| i as f64))
        }
        ReductionKind::ArgMax => {
            let mut best = f64::NEG_INFINITY;
            let mut best_idx: Option<usize> = None;
            for (i, &(v, w)) in samples.iter().enumerate() {
                if v.is_finite() && w.is_finite() && w > 0.0 && v > best {
                    best = v;
                    best_idx = Some(i);
                }
            }
            Ok(best_idx.map_or(f64::NAN, |i| i as f64))
        }
        ReductionKind::WeightSum => {
            let mut vw = 0.0_f64;
            for &(v, w) in samples.iter() {
                if v.is_finite() && w.is_finite() && w > 0.0 {
                    vw += w;
                }
            }
            Ok(vw)
        }
    }
}

/// Computes exact spherical grid-cell areas in km² for a 1D rectilinear grid defined by
/// explicit cell edges `lon_b` (length `n_lon + 1`) and `lat_b` (length `n_lat + 1`),
/// returning row-major `(n_lat, n_lon)` areas:
/// `R^2 * |dlon_rad| * |sin(phi_hi) - sin(phi_lo)|`.
pub fn rectilinear_cell_areas_km2(lon_b: &[f64], lat_b: &[f64]) -> Result<Vec<f64>, CoreError> {
    if lon_b.len() < 2 || lat_b.len() < 2 {
        return Err(CoreError::InvalidGrid(format!(
            "rectilinear bounds require at least 2 edges each (got lon_b={}, lat_b={})",
            lon_b.len(),
            lat_b.len()
        )));
    }
    if !lon_b.iter().all(|v| v.is_finite()) {
        return Err(CoreError::InvalidGrid(
            "lon_b contains non-finite values".to_string(),
        ));
    }
    if !lat_b.iter().all(|v| v.is_finite()) {
        return Err(CoreError::InvalidGrid(
            "lat_b contains non-finite values".to_string(),
        ));
    }
    let n_lon = lon_b.len() - 1;
    let n_lat = lat_b.len() - 1;
    let n_cells = n_lat
        .checked_mul(n_lon)
        .ok_or_else(|| CoreError::InvalidGrid("rectilinear area grid size overflow".to_string()))?;

    let r2 = EARTH_RADIUS_KM * EARTH_RADIUS_KM;
    let dlon_rad: Vec<f64> = lon_b
        .windows(2)
        .map(|w| (w[1] - w[0]).abs() * DEG2RAD)
        .collect();
    let dsin_lat: Vec<f64> = lat_b
        .windows(2)
        .map(|w| {
            let p0 = (w[0].clamp(-90.0, 90.0) * DEG2RAD).sin();
            let p1 = (w[1].clamp(-90.0, 90.0) * DEG2RAD).sin();
            (p1 - p0).abs()
        })
        .collect();

    let mut out = Vec::with_capacity(n_cells);
    for &dy in &dsin_lat {
        let row_scale = r2 * dy;
        for &dx in &dlon_rad {
            out.push(row_scale * dx);
        }
    }
    Ok(out)
}

#[inline]
fn lon_lat_to_unit_vec(lon_deg: f64, lat_deg: f64) -> [f64; 3] {
    let phi = lat_deg.clamp(-90.0, 90.0) * DEG2RAD;
    let lam = lon_deg * DEG2RAD;
    let cphi = phi.cos();
    [cphi * lam.cos(), cphi * lam.sin(), phi.sin()]
}

#[inline]
fn spherical_tri_signed_excess(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let bx = b[1] * c[2] - b[2] * c[1];
    let by = b[2] * c[0] - b[0] * c[2];
    let bz = b[0] * c[1] - b[1] * c[0];
    let det = a[0] * bx + a[1] * by + a[2] * bz;
    if det == 0.0 {
        return 0.0;
    }
    let ab = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let bc = b[0] * c[0] + b[1] * c[1] + b[2] * c[2];
    let ca = c[0] * a[0] + c[1] * a[1] + c[2] * a[2];
    let denom = 1.0 + ab + bc + ca;
    2.0 * det.atan2(denom)
}

/// Computes exact spherical quadrilateral cell areas in km² from `(n_lat + 1, n_lon + 1)`
/// vertex corner bounds `(lon_b, lat_b)` via the van Oosterom–Strackee / Girard spherical
/// triangle excess over `(v0, v1, v2) + (v0, v2, v3)`. Returns `0.0` for any cell with a
/// non-finite corner coordinate.
pub fn curvilinear_quad_areas_km2(
    lon_b: &[f64],
    lat_b: &[f64],
    n_lat: usize,
    n_lon: usize,
) -> Result<Vec<f64>, CoreError> {
    let (_n_lat, n_lon, n_cells, b_cols) =
        validate_curvilinear_bounds(lon_b, lat_b, (n_lat, n_lon))?;
    let mut out = vec![0.0_f64; n_cells];
    if n_cells == 0 {
        return Ok(out);
    }
    let r2 = EARTH_RADIUS_KM * EARTH_RADIUS_KM;
    let compute_row = |(r, row_out): (usize, &mut [f64])| {
        for (c, dst) in row_out.iter_mut().enumerate() {
            let verts = curvi_quad_vertices(lon_b, lat_b, b_cols, r, c);
            if verts.iter().any(|&(x, y)| !x.is_finite() || !y.is_finite()) {
                *dst = 0.0;
                continue;
            }
            let v0 = lon_lat_to_unit_vec(verts[0].0, verts[0].1);
            let v1 = lon_lat_to_unit_vec(verts[1].0, verts[1].1);
            let v2 = lon_lat_to_unit_vec(verts[2].0, verts[2].1);
            let v3 = lon_lat_to_unit_vec(verts[3].0, verts[3].1);
            let omega =
                spherical_tri_signed_excess(v0, v1, v2) + spherical_tri_signed_excess(v0, v2, v3);
            let area = r2 * omega.abs();
            *dst = if area.is_finite() { area } else { 0.0 };
        }
    };
    if n_cells >= REDUCE_PAR_NNZ_THRESHOLD && parallel::current_num_threads() > 1 {
        parallel::par_for_each_chunk_mut(&mut out, n_lon, |r, row_out| compute_row((r, row_out)));
    } else {
        for (r, row_out) in out.chunks_exact_mut(n_lon).enumerate() {
            compute_row((r, row_out));
        }
    }
    Ok(out)
}

/// Computes the exact equal-area spherical cell area in km² for a HEALPix grid of `nside >= 1`:
/// `4 * pi * R^2 / (12 * nside^2)`.
pub fn healpix_cell_area_km2(nside: u64) -> Result<f64, CoreError> {
    if nside == 0 {
        return Err(CoreError::InvalidGrid(
            "HEALPix nside must be >= 1".to_string(),
        ));
    }
    let n = nside as f64;
    Ok(4.0 * PI * EARTH_RADIUS_KM * EARTH_RADIUS_KM / (12.0 * n.powi(2)))
}

/// Computes `(leading_len, n_regions)` regional reduction values directly from raw `(leading, lat, lon)` `f64` data.
#[expect(
    clippy::too_many_arguments,
    reason = "public f64 rectilinear reduction API preserves flat data, grid coordinates, weights, and reduction flags"
)]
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
    kind.validate()?;
    let plan = ReductionPlan::build_rectilinear(regions, lon, lat, weights, false, false, opts)?;
    plan.reduce_f64(data, leading_len, kind, opts.parallel)
}

/// Computes `(leading_len, n_regions)` regional reduction values directly from raw `(leading, lat, lon)` `f32` data.
#[expect(
    clippy::too_many_arguments,
    reason = "public f32 rectilinear reduction API preserves flat data, grid coordinates, weights, and reduction flags"
)]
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
    kind.validate()?;
    let plan = ReductionPlan::build_rectilinear(regions, lon, lat, weights, false, false, opts)?;
    plan.reduce_f32(data, leading_len, kind, opts.parallel)
}
