//! Fused zero-copy regional reductions supporting both `f32` and `f64` contiguous
//! and non-contiguous/strided (e.g. transposed `(Time, Lon, Lat)`) arrays.

use rayon::prelude::*;
use regionmaskx_core::reduce::{
    finalize_multi_slice, reduce_cell_samples, MomentAccum, MultiAccum, MultiFlags, VarAccum,
};
use regionmaskx_core::{
    CoreError, MaskOptions, PreparedRegions, ReductionKind, ReductionPlan, SampleFloat,
    SparseMask3D,
};

/// Extends `SampleFloat` to dispatch directly to `ReductionPlan::reduce_{f64,f32}_with_min_valid_frac`,
/// `reduce_multi_{f64,f32}`, and `reduce_plan_partial_mean_slice`.
pub trait PySampleFloat: SampleFloat {
    fn reduce_plan(
        plan: &ReductionPlan,
        data: &[Self],
        leading_len: usize,
        kind: ReductionKind,
        min_valid_frac: Option<f64>,
        parallel: bool,
    ) -> Result<Vec<f64>, CoreError>;

    fn reduce_plan_multi(
        plan: &ReductionPlan,
        data: &[Self],
        leading_len: usize,
        kinds: &[ReductionKind],
        min_valid_frac: Option<f64>,
        parallel: bool,
    ) -> Result<Vec<f64>, CoreError>;

    fn reduce_plan_partial_mean(
        plan: &ReductionPlan,
        data: &[Self],
        leading_len: usize,
        parallel: bool,
    ) -> Result<Vec<f64>, CoreError>;

    fn reduce_plan_arg_extrema(
        plan: &ReductionPlan,
        data: &[Self],
        leading_len: usize,
        is_max: bool,
        min_valid_frac: Option<f64>,
        parallel: bool,
    ) -> Result<(Vec<f64>, Vec<i64>), CoreError>;
}

impl PySampleFloat for f64 {
    #[inline]
    fn reduce_plan(
        plan: &ReductionPlan,
        data: &[Self],
        leading_len: usize,
        kind: ReductionKind,
        min_valid_frac: Option<f64>,
        parallel: bool,
    ) -> Result<Vec<f64>, CoreError> {
        plan.reduce_f64_with_min_valid_frac(data, leading_len, kind, min_valid_frac, parallel)
    }

    #[inline]
    fn reduce_plan_multi(
        plan: &ReductionPlan,
        data: &[Self],
        leading_len: usize,
        kinds: &[ReductionKind],
        min_valid_frac: Option<f64>,
        parallel: bool,
    ) -> Result<Vec<f64>, CoreError> {
        plan.reduce_multi_f64(data, leading_len, kinds, min_valid_frac, parallel)
    }

    #[inline]
    fn reduce_plan_partial_mean(
        plan: &ReductionPlan,
        data: &[Self],
        leading_len: usize,
        parallel: bool,
    ) -> Result<Vec<f64>, CoreError> {
        reduce_plan_partial_mean_slice(plan, data, leading_len, parallel)
    }

    #[inline]
    fn reduce_plan_arg_extrema(
        plan: &ReductionPlan,
        data: &[Self],
        leading_len: usize,
        is_max: bool,
        min_valid_frac: Option<f64>,
        parallel: bool,
    ) -> Result<(Vec<f64>, Vec<i64>), CoreError> {
        plan.reduce_arg_extrema_f64(data, leading_len, is_max, min_valid_frac, parallel)
    }
}

impl PySampleFloat for f32 {
    #[inline]
    fn reduce_plan(
        plan: &ReductionPlan,
        data: &[Self],
        leading_len: usize,
        kind: ReductionKind,
        min_valid_frac: Option<f64>,
        parallel: bool,
    ) -> Result<Vec<f64>, CoreError> {
        plan.reduce_f32_with_min_valid_frac(data, leading_len, kind, min_valid_frac, parallel)
    }

    #[inline]
    fn reduce_plan_multi(
        plan: &ReductionPlan,
        data: &[Self],
        leading_len: usize,
        kinds: &[ReductionKind],
        min_valid_frac: Option<f64>,
        parallel: bool,
    ) -> Result<Vec<f64>, CoreError> {
        plan.reduce_multi_f32(data, leading_len, kinds, min_valid_frac, parallel)
    }

    #[inline]
    fn reduce_plan_partial_mean(
        plan: &ReductionPlan,
        data: &[Self],
        leading_len: usize,
        parallel: bool,
    ) -> Result<Vec<f64>, CoreError> {
        reduce_plan_partial_mean_slice(plan, data, leading_len, parallel)
    }

    #[inline]
    fn reduce_plan_arg_extrema(
        plan: &ReductionPlan,
        data: &[Self],
        leading_len: usize,
        is_max: bool,
        min_valid_frac: Option<f64>,
        parallel: bool,
    ) -> Result<(Vec<f64>, Vec<i64>), CoreError> {
        plan.reduce_arg_extrema_f32(data, leading_len, is_max, min_valid_frac, parallel)
    }
}

/// Minimum total elements before releasing GIL and running parallel reduction.
pub const REDUCE_PAR_THRESHOLD: usize = 16_384;
const INTRA_REGION_CHUNK: usize = 16_384;

/// Thread-safe read-only raw pointer wrapper for zero-copy strided NumPy array views
/// inside `py.detach(...)` while the GIL-held `PyReadonlyArrayDyn` borrows remain alive.
#[derive(Clone, Copy)]
pub struct SendConstPtr<T>(pub *const T);

// SAFETY: Only constructed from a valid NumPy array view whose backing buffer remains
// immutable and alive for the duration of `py.detach(...)`.
unsafe impl<T> Send for SendConstPtr<T> {}
// SAFETY: Concurrent shared reads of the immutable NumPy backing buffer are thread-safe.
unsafe impl<T> Sync for SendConstPtr<T> {}

impl<T: Copy> SendConstPtr<T> {
    /// Reads element at signed element offset `off` from base pointer.
    ///
    /// # Safety
    /// Caller must ensure `base + off` is within the bounds of the underlying NumPy buffer.
    #[inline]
    pub unsafe fn read_at(self, off: isize) -> T {
        // SAFETY: Caller guarantees `self.0.offset(off)` is within the valid NumPy buffer.
        unsafe { *self.0.offset(off) }
    }
}

/// Computes element offsets for each flattened leading-dimension slice given arbitrary strides.
pub fn compute_leading_offsets(leading_shape: &[usize], leading_strides: &[isize]) -> Vec<isize> {
    if leading_shape.is_empty() {
        return vec![0];
    }
    let leading_len: usize = leading_shape.iter().product();
    if leading_len == 0 {
        return Vec::new();
    }
    let nd = leading_shape.len();
    let mut offsets = Vec::with_capacity(leading_len);
    let mut idx = vec![0usize; nd];
    for _ in 0..leading_len {
        let mut off = 0isize;
        for d in 0..nd {
            off += (idx[d] as isize) * leading_strides[d];
        }
        offsets.push(off);
        for d in (0..nd).rev() {
            idx[d] += 1;
            if idx[d] < leading_shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    offsets
}

#[inline]
fn cov_bad(valid_w: f64, total_w: f64, mvf: Option<f64>) -> bool {
    let Some(thr) = mvf else {
        return false;
    };
    if thr <= 0.0 {
        return false;
    }
    total_w <= 0.0 || !valid_w.is_finite() || (valid_w + 1e-12 * total_w < thr * total_w)
}

#[inline]
fn pick_min_pair(a_val: f64, a_idx: i64, b_val: f64, b_idx: i64) -> (f64, i64) {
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

#[inline]
fn pick_max_pair(a_val: f64, a_idx: i64, b_val: f64, b_idx: i64) -> (f64, i64) {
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

#[inline]
fn finalize_reduction(
    val_acc: f64,
    w_acc: f64,
    count: usize,
    kind: ReductionKind,
    total_w: f64,
    mvf: Option<f64>,
) -> f64 {
    if !matches!(kind, ReductionKind::Count) && cov_bad(w_acc, total_w, mvf) {
        return f64::NAN;
    }
    match kind {
        ReductionKind::Mean => {
            if count == 0 || w_acc == 0.0 {
                f64::NAN
            } else {
                val_acc / w_acc
            }
        }
        ReductionKind::Sum => {
            if count == 0 {
                0.0
            } else {
                val_acc
            }
        }
        ReductionKind::Count => count as f64,
        ReductionKind::WeightSum => w_acc,
        ReductionKind::Std { .. }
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
#[expect(
    clippy::too_many_arguments,
    reason = "strided argmin/argmax kernel passes raw data pointer, layout strides, region indices, and min_valid_fraction parameters"
)]
fn reduce_region_arg_extrema_strided<T: SampleFloat>(
    plan: &ReductionPlan,
    base_ptr: SendConstPtr<T>,
    lead_off: isize,
    spatial_offsets: &[isize],
    r: usize,
    is_max: bool,
    total_w: f64,
    mvf: Option<f64>,
) -> (f64, i64) {
    let start = plan.indptr[r];
    let end = plan.indptr[r + 1];
    let need_mvf = mvf.is_some_and(|v| v > 0.0);
    if need_mvf && total_w <= 0.0 {
        return (f64::NAN, -1);
    }
    let init_val = if is_max {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    };
    let mut best = init_val;
    let mut best_idx = -1_i64;
    let mut vw = 0.0_f64;
    for ((&sp_off, &cidx), &w) in spatial_offsets[start..end]
        .iter()
        .zip(&plan.cell_indices[start..end])
        .zip(&plan.weights[start..end])
    {
        // SAFETY: Caller guarantees `lead_off + sp_off` lies within the valid NumPy buffer.
        let v = unsafe { base_ptr.read_at(lead_off + sp_off) }.to_f64();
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
    if cov_bad(vw, total_w, mvf) || !best.is_finite() || best_idx < 0 {
        (f64::NAN, -1)
    } else {
        (best, best_idx)
    }
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "parallel strided argmin/argmax kernel passes raw data pointer, layout strides, region indices, and output slices"
)]
fn reduce_region_arg_extrema_strided_par<T: SampleFloat>(
    plan: &ReductionPlan,
    base_ptr: SendConstPtr<T>,
    lead_off: isize,
    spatial_offsets: &[isize],
    r: usize,
    is_max: bool,
    total_w: f64,
    mvf: Option<f64>,
) -> (f64, i64) {
    let start = plan.indptr[r];
    let end = plan.indptr[r + 1];
    if end - start < INTRA_REGION_CHUNK * 2 {
        return reduce_region_arg_extrema_strided(
            plan,
            base_ptr,
            lead_off,
            spatial_offsets,
            r,
            is_max,
            total_w,
            mvf,
        );
    }
    let need_mvf = mvf.is_some_and(|v| v > 0.0);
    if need_mvf && total_w <= 0.0 {
        return (f64::NAN, -1);
    }
    let init_val = if is_max {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    };
    let ((best, best_idx), vw) = spatial_offsets[start..end]
        .par_chunks(INTRA_REGION_CHUNK)
        .zip(plan.cell_indices[start..end].par_chunks(INTRA_REGION_CHUNK))
        .zip(plan.weights[start..end].par_chunks(INTRA_REGION_CHUNK))
        .map(|((sp_c, c_c), w_c)| {
            let mut local = init_val;
            let mut local_idx = -1_i64;
            let mut d = 0.0_f64;
            for ((&sp_off, &cidx), &w) in sp_c.iter().zip(c_c.iter()).zip(w_c.iter()) {
                // SAFETY: Caller guarantees `lead_off + sp_off` lies within the valid NumPy buffer.
                let v = unsafe { base_ptr.read_at(lead_off + sp_off) }.to_f64();
                if v.is_finite() {
                    let ci = cidx as i64;
                    let better = if is_max { v > local } else { v < local };
                    if better || (v == local && (local_idx < 0 || ci < local_idx)) {
                        local = v;
                        local_idx = ci;
                    }
                    if need_mvf && w.is_finite() && w > 0.0 {
                        d += w;
                    }
                }
            }
            ((local, local_idx), d)
        })
        .reduce(
            || ((init_val, -1_i64), 0.0),
            |a, b| {
                let pair = if is_max {
                    pick_max_pair((a.0).0, (a.0).1, (b.0).0, (b.0).1)
                } else {
                    pick_min_pair((a.0).0, (a.0).1, (b.0).0, (b.0).1)
                };
                (pair, a.1 + b.1)
            },
        );
    if cov_bad(vw, total_w, mvf) || !best.is_finite() || best_idx < 0 {
        (f64::NAN, -1)
    } else {
        (best, best_idx)
    }
}

/// Executes a fused reduction directly over a non-contiguous/strided `(..., n_cells)` NumPy view
/// touching ONLY the active masked cells in `plan` (zero full-array copy).
///
/// # Safety
/// `base_ptr` must point to element `[0, ...]` of a valid array whose elements at
/// `lead_off + spatial_offsets[k]` are all in-bounds and immutable for the call duration.
#[inline]
fn reduce_region_raw_strided<T: SampleFloat>(
    plan: &ReductionPlan,
    base_ptr: SendConstPtr<T>,
    lead_off: isize,
    spatial_offsets: &[isize],
    r: usize,
) -> (f64, f64, usize) {
    let start = plan.indptr[r];
    let end = plan.indptr[r + 1];
    let mut val_acc = 0.0_f64;
    let mut w_acc = 0.0_f64;
    let mut count = 0usize;
    for (&sp_off, &w) in spatial_offsets[start..end]
        .iter()
        .zip(&plan.weights[start..end])
    {
        // SAFETY: Caller guarantees `lead_off + sp_off` lies within the valid NumPy buffer.
        let x = unsafe { base_ptr.read_at(lead_off + sp_off) }.to_f64();
        if x.is_finite() {
            val_acc += x * w;
            w_acc += w;
            count += 1;
        }
    }
    (val_acc, w_acc, count)
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "strided weighted reduction kernel passes raw data pointer, layout strides, plan weights, statistic kind, and ddof/quantile config"
)]
fn reduce_region_kind_strided<T: SampleFloat>(
    plan: &ReductionPlan,
    base_ptr: SendConstPtr<T>,
    lead_off: isize,
    spatial_offsets: &[isize],
    r: usize,
    kind: ReductionKind,
    total_w: f64,
    mvf: Option<f64>,
    scratch: &mut Vec<(f64, f64)>,
) -> f64 {
    let start = plan.indptr[r];
    let end = plan.indptr[r + 1];
    let sp_slice = &spatial_offsets[start..end];
    let w_slice = &plan.weights[start..end];
    let need_mvf = mvf.is_some_and(|v| v > 0.0);
    if need_mvf && !matches!(kind, ReductionKind::Count) && total_w <= 0.0 {
        return f64::NAN;
    }
    match kind {
        ReductionKind::Mean | ReductionKind::Sum | ReductionKind::Count => {
            let (va, wa, cnt) =
                reduce_region_raw_strided(plan, base_ptr, lead_off, spatial_offsets, r);
            finalize_reduction(va, wa, cnt, kind, total_w, mvf)
        }
        ReductionKind::Var { ddof } | ReductionKind::Std { ddof } => {
            let mut acc = VarAccum::default();
            for (&sp_off, &w) in sp_slice.iter().zip(w_slice.iter()) {
                // SAFETY: Caller guarantees `lead_off + sp_off` lies within the valid NumPy buffer.
                let x = unsafe { base_ptr.read_at(lead_off + sp_off) }.to_f64();
                acc.push(x, w);
            }
            if cov_bad(acc.w_sum, total_w, mvf) {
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
            for (&sp_off, &w) in sp_slice.iter().zip(w_slice.iter()) {
                // SAFETY: Caller guarantees `lead_off + sp_off` lies within the valid NumPy buffer.
                let x = unsafe { base_ptr.read_at(lead_off + sp_off) }.to_f64();
                if x.is_finite() {
                    if x < best {
                        best = x;
                    }
                    if need_mvf && w.is_finite() && w > 0.0 {
                        vw += w;
                    }
                }
            }
            if cov_bad(vw, total_w, mvf) || !best.is_finite() {
                f64::NAN
            } else {
                best
            }
        }
        ReductionKind::Max => {
            let mut best = f64::NEG_INFINITY;
            let mut vw = 0.0_f64;
            for (&sp_off, &w) in sp_slice.iter().zip(w_slice.iter()) {
                // SAFETY: Caller guarantees `lead_off + sp_off` lies within the valid NumPy buffer.
                let x = unsafe { base_ptr.read_at(lead_off + sp_off) }.to_f64();
                if x.is_finite() {
                    if x > best {
                        best = x;
                    }
                    if need_mvf && w.is_finite() && w > 0.0 {
                        vw += w;
                    }
                }
            }
            if cov_bad(vw, total_w, mvf) || !best.is_finite() {
                f64::NAN
            } else {
                best
            }
        }
        ReductionKind::Quantile { .. } => {
            scratch.clear();
            let mut vw = 0.0_f64;
            for (&sp_off, &w) in sp_slice.iter().zip(w_slice.iter()) {
                // SAFETY: Caller guarantees `lead_off + sp_off` lies within the valid NumPy buffer.
                let x = unsafe { base_ptr.read_at(lead_off + sp_off) }.to_f64();
                if x.is_finite() && w.is_finite() && w > 0.0 {
                    vw += w;
                    scratch.push((x, w));
                }
            }
            if cov_bad(vw, total_w, mvf) {
                f64::NAN
            } else {
                reduce_cell_samples(scratch, kind).unwrap_or(f64::NAN)
            }
        }
        ReductionKind::Skew | ReductionKind::Kurtosis => {
            let mut acc = MomentAccum::default();
            for (&sp_off, &w) in sp_slice.iter().zip(w_slice.iter()) {
                // SAFETY: Caller guarantees `lead_off + sp_off` lies within the valid NumPy buffer.
                let x = unsafe { base_ptr.read_at(lead_off + sp_off) }.to_f64();
                acc.push(x, w);
            }
            if cov_bad(acc.w_sum, total_w, mvf) {
                f64::NAN
            } else if matches!(kind, ReductionKind::Skew) {
                acc.finalize_skew()
            } else {
                acc.finalize_kurtosis()
            }
        }
        ReductionKind::ArgMin => {
            let (_, idx) = reduce_region_arg_extrema_strided(
                plan,
                base_ptr,
                lead_off,
                spatial_offsets,
                r,
                false,
                total_w,
                mvf,
            );
            if idx < 0 {
                f64::NAN
            } else {
                idx as f64
            }
        }
        ReductionKind::ArgMax => {
            let (_, idx) = reduce_region_arg_extrema_strided(
                plan,
                base_ptr,
                lead_off,
                spatial_offsets,
                r,
                true,
                total_w,
                mvf,
            );
            if idx < 0 {
                f64::NAN
            } else {
                idx as f64
            }
        }
        ReductionKind::WeightSum => {
            let mut vw = 0.0_f64;
            for (&sp_off, &w) in sp_slice.iter().zip(w_slice.iter()) {
                // SAFETY: Caller guarantees `lead_off + sp_off` lies within the valid NumPy buffer.
                let x = unsafe { base_ptr.read_at(lead_off + sp_off) }.to_f64();
                if x.is_finite() && w.is_finite() && w > 0.0 {
                    vw += w;
                }
            }
            if cov_bad(vw, total_w, mvf) {
                f64::NAN
            } else {
                vw
            }
        }
    }
}

#[inline]
fn reduce_region_raw_strided_par<T: SampleFloat>(
    plan: &ReductionPlan,
    base_ptr: SendConstPtr<T>,
    lead_off: isize,
    spatial_offsets: &[isize],
    r: usize,
) -> (f64, f64, usize) {
    let start = plan.indptr[r];
    let end = plan.indptr[r + 1];
    if end - start < INTRA_REGION_CHUNK * 2 {
        return reduce_region_raw_strided(plan, base_ptr, lead_off, spatial_offsets, r);
    }
    spatial_offsets[start..end]
        .par_chunks(INTRA_REGION_CHUNK)
        .zip(plan.weights[start..end].par_chunks(INTRA_REGION_CHUNK))
        .map(|(sp_c, w_c)| {
            let mut va = 0.0_f64;
            let mut wa = 0.0_f64;
            let mut cnt = 0usize;
            for (&sp_off, &w) in sp_c.iter().zip(w_c.iter()) {
                // SAFETY: Caller guarantees `lead_off + sp_off` lies within the valid NumPy buffer.
                let x = unsafe { base_ptr.read_at(lead_off + sp_off) }.to_f64();
                if x.is_finite() {
                    va += x * w;
                    wa += w;
                    cnt += 1;
                }
            }
            (va, wa, cnt)
        })
        .reduce(
            || (0.0_f64, 0.0_f64, 0usize),
            |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2),
        )
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "parallel strided weighted reduction kernel passes raw data pointer, layout strides, plan weights, statistic kind, and output buffer"
)]
fn reduce_region_kind_strided_par<T: SampleFloat>(
    plan: &ReductionPlan,
    base_ptr: SendConstPtr<T>,
    lead_off: isize,
    spatial_offsets: &[isize],
    r: usize,
    kind: ReductionKind,
    total_w: f64,
    mvf: Option<f64>,
    scratch: &mut Vec<(f64, f64)>,
) -> f64 {
    let start = plan.indptr[r];
    let end = plan.indptr[r + 1];
    if end - start < INTRA_REGION_CHUNK * 2 {
        return reduce_region_kind_strided(
            plan,
            base_ptr,
            lead_off,
            spatial_offsets,
            r,
            kind,
            total_w,
            mvf,
            scratch,
        );
    }
    let need_mvf = mvf.is_some_and(|v| v > 0.0);
    if need_mvf && !matches!(kind, ReductionKind::Count) && total_w <= 0.0 {
        return f64::NAN;
    }
    match kind {
        ReductionKind::Mean | ReductionKind::Sum | ReductionKind::Count => {
            let (va, wa, cnt) =
                reduce_region_raw_strided_par(plan, base_ptr, lead_off, spatial_offsets, r);
            finalize_reduction(va, wa, cnt, kind, total_w, mvf)
        }
        ReductionKind::Var { ddof } | ReductionKind::Std { ddof } => {
            let acc = spatial_offsets[start..end]
                .par_chunks(INTRA_REGION_CHUNK)
                .zip(plan.weights[start..end].par_chunks(INTRA_REGION_CHUNK))
                .map(|(sp_c, w_c)| {
                    let mut local = VarAccum::default();
                    for (&sp_off, &w) in sp_c.iter().zip(w_c.iter()) {
                        // SAFETY: Caller guarantees `lead_off + sp_off` lies within the valid NumPy buffer.
                        let x = unsafe { base_ptr.read_at(lead_off + sp_off) }.to_f64();
                        local.push(x, w);
                    }
                    local
                })
                .reduce(VarAccum::default, VarAccum::merge);
            if cov_bad(acc.w_sum, total_w, mvf) {
                f64::NAN
            } else if matches!(kind, ReductionKind::Std { .. }) {
                acc.finalize_std(ddof)
            } else {
                acc.finalize_var(ddof)
            }
        }
        ReductionKind::Min => {
            let (best, vw) = spatial_offsets[start..end]
                .par_chunks(INTRA_REGION_CHUNK)
                .zip(plan.weights[start..end].par_chunks(INTRA_REGION_CHUNK))
                .map(|(sp_c, w_c)| {
                    let mut b = f64::INFINITY;
                    let mut d = 0.0_f64;
                    for (&sp_off, &w) in sp_c.iter().zip(w_c.iter()) {
                        // SAFETY: Caller guarantees `lead_off + sp_off` lies within the valid NumPy buffer.
                        let x = unsafe { base_ptr.read_at(lead_off + sp_off) }.to_f64();
                        if x.is_finite() {
                            if x < b {
                                b = x;
                            }
                            if need_mvf && w.is_finite() && w > 0.0 {
                                d += w;
                            }
                        }
                    }
                    (b, d)
                })
                .reduce(|| (f64::INFINITY, 0.0), |a, b| (a.0.min(b.0), a.1 + b.1));
            if cov_bad(vw, total_w, mvf) || !best.is_finite() {
                f64::NAN
            } else {
                best
            }
        }
        ReductionKind::Max => {
            let (best, vw) = spatial_offsets[start..end]
                .par_chunks(INTRA_REGION_CHUNK)
                .zip(plan.weights[start..end].par_chunks(INTRA_REGION_CHUNK))
                .map(|(sp_c, w_c)| {
                    let mut b = f64::NEG_INFINITY;
                    let mut d = 0.0_f64;
                    for (&sp_off, &w) in sp_c.iter().zip(w_c.iter()) {
                        // SAFETY: Caller guarantees `lead_off + sp_off` lies within the valid NumPy buffer.
                        let x = unsafe { base_ptr.read_at(lead_off + sp_off) }.to_f64();
                        if x.is_finite() {
                            if x > b {
                                b = x;
                            }
                            if need_mvf && w.is_finite() && w > 0.0 {
                                d += w;
                            }
                        }
                    }
                    (b, d)
                })
                .reduce(
                    || (f64::NEG_INFINITY, 0.0),
                    |a, b| (a.0.max(b.0), a.1 + b.1),
                );
            if cov_bad(vw, total_w, mvf) || !best.is_finite() {
                f64::NAN
            } else {
                best
            }
        }
        ReductionKind::Quantile { .. } => reduce_region_kind_strided(
            plan,
            base_ptr,
            lead_off,
            spatial_offsets,
            r,
            kind,
            total_w,
            mvf,
            scratch,
        ),
        ReductionKind::Skew | ReductionKind::Kurtosis => {
            let acc = spatial_offsets[start..end]
                .par_chunks(INTRA_REGION_CHUNK)
                .zip(plan.weights[start..end].par_chunks(INTRA_REGION_CHUNK))
                .map(|(sp_c, w_c)| {
                    let mut local = MomentAccum::default();
                    for (&sp_off, &w) in sp_c.iter().zip(w_c.iter()) {
                        // SAFETY: Caller guarantees `lead_off + sp_off` lies within the valid NumPy buffer.
                        let x = unsafe { base_ptr.read_at(lead_off + sp_off) }.to_f64();
                        local.push(x, w);
                    }
                    local
                })
                .reduce(MomentAccum::default, MomentAccum::merge);
            if cov_bad(acc.w_sum, total_w, mvf) {
                f64::NAN
            } else if matches!(kind, ReductionKind::Skew) {
                acc.finalize_skew()
            } else {
                acc.finalize_kurtosis()
            }
        }
        ReductionKind::ArgMin => {
            let (_, idx) = reduce_region_arg_extrema_strided_par(
                plan,
                base_ptr,
                lead_off,
                spatial_offsets,
                r,
                false,
                total_w,
                mvf,
            );
            if idx < 0 {
                f64::NAN
            } else {
                idx as f64
            }
        }
        ReductionKind::ArgMax => {
            let (_, idx) = reduce_region_arg_extrema_strided_par(
                plan,
                base_ptr,
                lead_off,
                spatial_offsets,
                r,
                true,
                total_w,
                mvf,
            );
            if idx < 0 {
                f64::NAN
            } else {
                idx as f64
            }
        }
        ReductionKind::WeightSum => {
            let vw: f64 = spatial_offsets[start..end]
                .par_chunks(INTRA_REGION_CHUNK)
                .zip(plan.weights[start..end].par_chunks(INTRA_REGION_CHUNK))
                .map(|(sp_c, w_c)| {
                    let mut d = 0.0_f64;
                    for (&sp_off, &w) in sp_c.iter().zip(w_c.iter()) {
                        // SAFETY: Caller guarantees `lead_off + sp_off` lies within the valid NumPy buffer.
                        let x = unsafe { base_ptr.read_at(lead_off + sp_off) }.to_f64();
                        if x.is_finite() && w.is_finite() && w > 0.0 {
                            d += w;
                        }
                    }
                    d
                })
                .sum();
            if cov_bad(vw, total_w, mvf) {
                f64::NAN
            } else {
                vw
            }
        }
    }
}

pub unsafe fn reduce_plan_strided<T: SampleFloat>(
    plan: &ReductionPlan,
    base_ptr: SendConstPtr<T>,
    leading_offsets: &[isize],
    spatial_offsets: &[isize],
    kind: ReductionKind,
    min_valid_frac: Option<f64>,
    parallel: bool,
) -> Vec<f64> {
    let leading_len = leading_offsets.len();
    let n_regions = plan.n_regions;
    let mut out = vec![0.0_f64; leading_len * n_regions];
    if leading_len == 0 || n_regions == 0 {
        return out;
    }

    let need_mvf = min_valid_frac.is_some_and(|v| v > 0.0) && !matches!(kind, ReductionKind::Count);
    let totals = if need_mvf {
        plan.region_total_weights()
    } else {
        vec![0.0_f64; n_regions]
    };
    let mvf = if need_mvf { min_valid_frac } else { None };
    let threads = rayon::current_num_threads();
    let use_par = parallel && threads > 1;

    if use_par && leading_len >= threads.max(4) {
        out.par_chunks_mut(n_regions)
            .zip(leading_offsets.par_iter())
            .for_each_init(
                || Vec::with_capacity(64),
                |scratch, (row_out, &lead_off)| {
                    for (r, slot) in row_out.iter_mut().enumerate() {
                        *slot = reduce_region_kind_strided(
                            plan,
                            base_ptr,
                            lead_off,
                            spatial_offsets,
                            r,
                            kind,
                            totals[r],
                            mvf,
                            scratch,
                        );
                    }
                },
            );
    } else if use_par && plan.nnz() >= REDUCE_PAR_THRESHOLD {
        if n_regions >= 2 * threads {
            for (lead_idx, &lead_off) in leading_offsets.iter().enumerate() {
                let row_out = &mut out[lead_idx * n_regions..(lead_idx + 1) * n_regions];
                row_out.par_iter_mut().enumerate().for_each_init(
                    || Vec::with_capacity(64),
                    |scratch, (r, slot)| {
                        *slot = reduce_region_kind_strided(
                            plan,
                            base_ptr,
                            lead_off,
                            spatial_offsets,
                            r,
                            kind,
                            totals[r],
                            mvf,
                            scratch,
                        );
                    },
                );
            }
        } else {
            let mut scratch = Vec::with_capacity(64);
            for (lead_idx, &lead_off) in leading_offsets.iter().enumerate() {
                let row_out = &mut out[lead_idx * n_regions..(lead_idx + 1) * n_regions];
                for (r, slot) in row_out.iter_mut().enumerate() {
                    *slot = reduce_region_kind_strided_par(
                        plan,
                        base_ptr,
                        lead_off,
                        spatial_offsets,
                        r,
                        kind,
                        totals[r],
                        mvf,
                        &mut scratch,
                    );
                }
            }
        }
    } else {
        let mut scratch = Vec::with_capacity(64);
        for (lead_idx, &lead_off) in leading_offsets.iter().enumerate() {
            let row_out = &mut out[lead_idx * n_regions..(lead_idx + 1) * n_regions];
            for (r, slot) in row_out.iter_mut().enumerate() {
                *slot = reduce_region_kind_strided(
                    plan,
                    base_ptr,
                    lead_off,
                    spatial_offsets,
                    r,
                    kind,
                    totals[r],
                    mvf,
                    &mut scratch,
                );
            }
        }
    }

    out
}

/// Evaluates multiple reduction statistics in a single zero-copy strided pass,
/// returning flattened `(kinds.len(), leading_len, n_regions)` output.
pub unsafe fn reduce_plan_multi_strided<T: SampleFloat>(
    plan: &ReductionPlan,
    base_ptr: SendConstPtr<T>,
    leading_offsets: &[isize],
    spatial_offsets: &[isize],
    kinds: &[ReductionKind],
    min_valid_frac: Option<f64>,
    parallel: bool,
) -> Vec<f64> {
    let n_stats = kinds.len();
    let leading_len = leading_offsets.len();
    let n_regions = plan.n_regions;
    let stride_t_r = leading_len * n_regions;
    let mut out = vec![0.0_f64; n_stats * stride_t_r];
    if n_stats == 0 || leading_len == 0 || n_regions == 0 {
        return out;
    }

    let flags = MultiFlags::from_kinds(kinds);
    let totals = plan.region_total_weights();
    let eval_one = |lead_off: isize, r: usize, scratch: &mut Vec<(f64, f64)>| -> MultiAccum {
        let start = plan.indptr[r];
        let end = plan.indptr[r + 1];
        let mut acc = MultiAccum::default();
        if flags.need_samples {
            scratch.clear();
            for ((&sp_off, &cell_idx), &w) in spatial_offsets[start..end]
                .iter()
                .zip(&plan.cell_indices[start..end])
                .zip(&plan.weights[start..end])
            {
                // SAFETY: Caller guarantees `lead_off + sp_off` lies within the valid NumPy buffer.
                let v = unsafe { base_ptr.read_at(lead_off + sp_off) }.to_f64();
                acc.push_at(v, w, cell_idx, flags);
                if v.is_finite() && w.is_finite() && w > 0.0 {
                    scratch.push((v, w));
                }
            }
            if scratch.len() > 1 {
                scratch.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            }
        } else {
            for ((&sp_off, &cell_idx), &w) in spatial_offsets[start..end]
                .iter()
                .zip(&plan.cell_indices[start..end])
                .zip(&plan.weights[start..end])
            {
                // SAFETY: Caller guarantees `lead_off + sp_off` lies within the valid NumPy buffer.
                let v = unsafe { base_ptr.read_at(lead_off + sp_off) }.to_f64();
                acc.push_at(v, w, cell_idx, flags);
            }
        }
        acc
    };

    let threads = rayon::current_num_threads();
    let use_par = parallel && threads > 1;
    let out_ptr = out.as_mut_ptr() as usize;

    if use_par && leading_len >= threads.max(4) {
        leading_offsets.par_iter().enumerate().for_each_init(
            || Vec::with_capacity(64),
            |scratch, (t, &lead_off)| {
                let ptr = out_ptr as *mut f64;
                let mut tmp = vec![0.0_f64; n_stats];
                for (r, &total_w) in totals.iter().enumerate() {
                    let acc = eval_one(lead_off, r, scratch);
                    let samples_ref = if flags.need_samples {
                        scratch.as_slice()
                    } else {
                        &[]
                    };
                    finalize_multi_slice(
                        &acc,
                        samples_ref,
                        kinds,
                        total_w,
                        min_valid_frac,
                        1,
                        0,
                        &mut tmp,
                    );
                    let base_idx = t * n_regions + r;
                    for (s_idx, &val) in tmp.iter().enumerate() {
                        // SAFETY: Each `(t, r)` pair maps to disjoint slots `s_idx * stride_t_r + t * n_regions + r`.
                        unsafe {
                            *ptr.add(s_idx * stride_t_r + base_idx) = val;
                        }
                    }
                }
            },
        );
    } else if use_par && plan.nnz() >= REDUCE_PAR_THRESHOLD && n_regions >= 2 {
        for (t, &lead_off) in leading_offsets.iter().enumerate() {
            (0..n_regions).into_par_iter().for_each_init(
                || Vec::with_capacity(64),
                |scratch, r| {
                    let acc = eval_one(lead_off, r, scratch);
                    let samples_ref = if flags.need_samples {
                        scratch.as_slice()
                    } else {
                        &[]
                    };
                    let mut tmp = vec![0.0_f64; n_stats];
                    finalize_multi_slice(
                        &acc,
                        samples_ref,
                        kinds,
                        totals[r],
                        min_valid_frac,
                        1,
                        0,
                        &mut tmp,
                    );
                    let ptr = out_ptr as *mut f64;
                    let base_idx = t * n_regions + r;
                    for (s_idx, &val) in tmp.iter().enumerate() {
                        // SAFETY: Each `(t, r)` pair maps to disjoint slots `s_idx * stride_t_r + t * n_regions + r`.
                        unsafe {
                            *ptr.add(s_idx * stride_t_r + base_idx) = val;
                        }
                    }
                },
            );
        }
    } else {
        let mut scratch = Vec::with_capacity(64);
        for (t, &lead_off) in leading_offsets.iter().enumerate() {
            for (r, &total_w) in totals.iter().enumerate() {
                let acc = eval_one(lead_off, r, &mut scratch);
                let samples_ref = if flags.need_samples {
                    scratch.as_slice()
                } else {
                    &[]
                };
                finalize_multi_slice(
                    &acc,
                    samples_ref,
                    kinds,
                    total_w,
                    min_valid_frac,
                    stride_t_r,
                    t * n_regions + r,
                    &mut out,
                );
            }
        }
    }

    out
}

/// Computes regional extrema `(values, flat_indices)` directly over a non-contiguous/strided
/// `(..., n_cells)` NumPy view with deterministic smallest-`cell_idx` tie-breaking.
///
/// # Safety
/// Same invariants as [`reduce_plan_strided`].
pub unsafe fn reduce_plan_arg_extrema_strided<T: SampleFloat>(
    plan: &ReductionPlan,
    base_ptr: SendConstPtr<T>,
    leading_offsets: &[isize],
    spatial_offsets: &[isize],
    is_max: bool,
    min_valid_frac: Option<f64>,
    parallel: bool,
) -> (Vec<f64>, Vec<i64>) {
    let leading_len = leading_offsets.len();
    let n_regions = plan.n_regions;
    let out_len = leading_len * n_regions;
    let mut vals = vec![f64::NAN; out_len];
    let mut idxs = vec![-1_i64; out_len];
    if leading_len == 0 || n_regions == 0 || plan.n_cells == 0 {
        return (vals, idxs);
    }

    let need_mvf = min_valid_frac.is_some_and(|v| v > 0.0);
    let totals = if need_mvf {
        plan.region_total_weights()
    } else {
        vec![0.0_f64; n_regions]
    };
    let mvf = if need_mvf { min_valid_frac } else { None };
    let threads = rayon::current_num_threads();
    let use_par = parallel && threads > 1;

    if use_par && leading_len >= threads.max(4) {
        vals.par_chunks_mut(n_regions)
            .zip(idxs.par_chunks_mut(n_regions))
            .zip(leading_offsets.par_iter())
            .for_each(|((val_row, idx_row), &lead_off)| {
                for r in 0..n_regions {
                    let (v, i) = reduce_region_arg_extrema_strided(
                        plan,
                        base_ptr,
                        lead_off,
                        spatial_offsets,
                        r,
                        is_max,
                        totals[r],
                        mvf,
                    );
                    val_row[r] = v;
                    idx_row[r] = i;
                }
            });
    } else if use_par && plan.nnz() >= REDUCE_PAR_THRESHOLD {
        if n_regions >= 2 * threads {
            for (lead_idx, &lead_off) in leading_offsets.iter().enumerate() {
                let val_row = &mut vals[lead_idx * n_regions..(lead_idx + 1) * n_regions];
                let idx_row = &mut idxs[lead_idx * n_regions..(lead_idx + 1) * n_regions];
                val_row
                    .par_iter_mut()
                    .zip(idx_row.par_iter_mut())
                    .enumerate()
                    .for_each(|(r, (vdst, idst))| {
                        let (v, i) = reduce_region_arg_extrema_strided(
                            plan,
                            base_ptr,
                            lead_off,
                            spatial_offsets,
                            r,
                            is_max,
                            totals[r],
                            mvf,
                        );
                        *vdst = v;
                        *idst = i;
                    });
            }
        } else {
            for (lead_idx, &lead_off) in leading_offsets.iter().enumerate() {
                let val_row = &mut vals[lead_idx * n_regions..(lead_idx + 1) * n_regions];
                let idx_row = &mut idxs[lead_idx * n_regions..(lead_idx + 1) * n_regions];
                for r in 0..n_regions {
                    let (v, i) = reduce_region_arg_extrema_strided_par(
                        plan,
                        base_ptr,
                        lead_off,
                        spatial_offsets,
                        r,
                        is_max,
                        totals[r],
                        mvf,
                    );
                    val_row[r] = v;
                    idx_row[r] = i;
                }
            }
        }
    } else {
        for (lead_idx, &lead_off) in leading_offsets.iter().enumerate() {
            let val_row = &mut vals[lead_idx * n_regions..(lead_idx + 1) * n_regions];
            let idx_row = &mut idxs[lead_idx * n_regions..(lead_idx + 1) * n_regions];
            for r in 0..n_regions {
                let (v, i) = reduce_region_arg_extrema_strided(
                    plan,
                    base_ptr,
                    lead_off,
                    spatial_offsets,
                    r,
                    is_max,
                    totals[r],
                    mvf,
                );
                val_row[r] = v;
                idx_row[r] = i;
            }
        }
    }

    (vals, idxs)
}

/// Computes packed `(leading_len, 2, n_regions)` partial `(weighted_sum, weight_sum)` statistics
/// over a contiguous `(leading_len, n_cells)` slice for associative Dask chunk streaming.
pub fn reduce_plan_partial_mean_slice<T: SampleFloat>(
    plan: &ReductionPlan,
    data: &[T],
    leading_len: usize,
    parallel: bool,
) -> Result<Vec<f64>, CoreError> {
    let expected_in = leading_len
        .checked_mul(plan.n_cells)
        .ok_or_else(|| CoreError::InvalidGrid("input data length overflow".to_string()))?;
    if data.len() != expected_in {
        return Err(CoreError::InvalidGrid(format!(
            "data length ({}) does not match leading_len * n_cells ({})",
            data.len(),
            expected_in
        )));
    }
    let n_regions = plan.n_regions;
    let out_len = leading_len
        .checked_mul(2)
        .and_then(|v| v.checked_mul(n_regions))
        .ok_or_else(|| CoreError::InvalidGrid("partial output length overflow".to_string()))?;
    let mut out = vec![0.0_f64; out_len];
    if leading_len == 0 || n_regions == 0 || plan.n_cells == 0 {
        return Ok(out);
    }

    let reduce_region_seq = |grid: &[T], r: usize| -> (f64, f64) {
        let start = plan.indptr[r];
        let end = plan.indptr[r + 1];
        let mut va = 0.0_f64;
        let mut wa = 0.0_f64;
        for (&idx, &w) in plan.cell_indices[start..end]
            .iter()
            .zip(&plan.weights[start..end])
        {
            let x = grid[idx as usize].to_f64();
            if x.is_finite() {
                va += x * w;
                wa += w;
            }
        }
        (va, wa)
    };

    let threads = rayon::current_num_threads();
    let use_par = parallel && threads > 1;
    let stride = 2 * n_regions;

    if use_par && leading_len >= 4 {
        out.par_chunks_exact_mut(stride)
            .enumerate()
            .for_each(|(t, row_out)| {
                let grid = &data[t * plan.n_cells..(t + 1) * plan.n_cells];
                let (vals, ws) = row_out.split_at_mut(n_regions);
                for r in 0..n_regions {
                    let (va, wa) = reduce_region_seq(grid, r);
                    vals[r] = va;
                    ws[r] = wa;
                }
            });
    } else if use_par && plan.nnz() >= REDUCE_PAR_THRESHOLD {
        for (t, row_out) in out.chunks_exact_mut(stride).enumerate() {
            let grid = &data[t * plan.n_cells..(t + 1) * plan.n_cells];
            let (vals, ws) = row_out.split_at_mut(n_regions);
            if n_regions >= 2 * threads {
                vals.par_iter_mut()
                    .zip(ws.par_iter_mut())
                    .enumerate()
                    .for_each(|(r, (v_slot, w_slot))| {
                        let (va, wa) = reduce_region_seq(grid, r);
                        *v_slot = va;
                        *w_slot = wa;
                    });
            } else {
                for r in 0..n_regions {
                    let start = plan.indptr[r];
                    let end = plan.indptr[r + 1];
                    if end - start >= INTRA_REGION_CHUNK * 2 {
                        let (va, wa) = plan.cell_indices[start..end]
                            .par_chunks(INTRA_REGION_CHUNK)
                            .zip(plan.weights[start..end].par_chunks(INTRA_REGION_CHUNK))
                            .map(|(c_c, w_c)| {
                                let mut lv = 0.0_f64;
                                let mut lw = 0.0_f64;
                                for (&idx, &w) in c_c.iter().zip(w_c.iter()) {
                                    let x = grid[idx as usize].to_f64();
                                    if x.is_finite() {
                                        lv += x * w;
                                        lw += w;
                                    }
                                }
                                (lv, lw)
                            })
                            .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
                        vals[r] = va;
                        ws[r] = wa;
                    } else {
                        let (va, wa) = reduce_region_seq(grid, r);
                        vals[r] = va;
                        ws[r] = wa;
                    }
                }
            }
        }
    } else {
        for (t, row_out) in out.chunks_exact_mut(stride).enumerate() {
            let grid = &data[t * plan.n_cells..(t + 1) * plan.n_cells];
            let (vals, ws) = row_out.split_at_mut(n_regions);
            for r in 0..n_regions {
                let (va, wa) = reduce_region_seq(grid, r);
                vals[r] = va;
                ws[r] = wa;
            }
        }
    }

    Ok(out)
}

/// Computes packed `(leading_len, 2, n_regions)` partial `(weighted_sum, weight_sum)` statistics
/// directly over a non-contiguous/strided `(..., n_cells)` NumPy view.
///
/// # Safety
/// Same invariants as [`reduce_plan_strided`].
pub unsafe fn reduce_plan_partial_mean_strided<T: SampleFloat>(
    plan: &ReductionPlan,
    base_ptr: SendConstPtr<T>,
    leading_offsets: &[isize],
    spatial_offsets: &[isize],
    parallel: bool,
) -> Vec<f64> {
    let leading_len = leading_offsets.len();
    let n_regions = plan.n_regions;
    let stride = 2 * n_regions;
    let mut out = vec![0.0_f64; leading_len * stride];
    if leading_len == 0 || n_regions == 0 {
        return out;
    }

    let threads = rayon::current_num_threads();
    let use_par = parallel && threads > 1;

    if use_par && leading_len >= threads.max(4) {
        out.par_chunks_exact_mut(stride)
            .zip(leading_offsets.par_iter())
            .for_each(|(row_out, &lead_off)| {
                let (vals, ws) = row_out.split_at_mut(n_regions);
                for r in 0..n_regions {
                    let (va, wa, _) =
                        reduce_region_raw_strided(plan, base_ptr, lead_off, spatial_offsets, r);
                    vals[r] = va;
                    ws[r] = wa;
                }
            });
    } else if use_par && plan.nnz() >= REDUCE_PAR_THRESHOLD {
        for (lead_idx, &lead_off) in leading_offsets.iter().enumerate() {
            let row_out = &mut out[lead_idx * stride..(lead_idx + 1) * stride];
            let (vals, ws) = row_out.split_at_mut(n_regions);
            if n_regions >= 2 * threads {
                vals.par_iter_mut()
                    .zip(ws.par_iter_mut())
                    .enumerate()
                    .for_each(|(r, (v_slot, w_slot))| {
                        let (va, wa, _) =
                            reduce_region_raw_strided(plan, base_ptr, lead_off, spatial_offsets, r);
                        *v_slot = va;
                        *w_slot = wa;
                    });
            } else {
                for r in 0..n_regions {
                    let (va, wa, _) =
                        reduce_region_raw_strided_par(plan, base_ptr, lead_off, spatial_offsets, r);
                    vals[r] = va;
                    ws[r] = wa;
                }
            }
        }
    } else {
        for (lead_idx, &lead_off) in leading_offsets.iter().enumerate() {
            let row_out = &mut out[lead_idx * stride..(lead_idx + 1) * stride];
            let (vals, ws) = row_out.split_at_mut(n_regions);
            for r in 0..n_regions {
                let (va, wa, _) =
                    reduce_region_raw_strided(plan, base_ptr, lead_off, spatial_offsets, r);
                vals[r] = va;
                ws[r] = wa;
            }
        }
    }

    out
}

/// Precomputes strided spatial element offsets for a rectilinear `(n_lat, n_lon)` `ReductionPlan`.
pub fn rectilinear_spatial_offsets(
    plan: &ReductionPlan,
    n_lon: usize,
    s_lat: isize,
    s_lon: isize,
) -> Vec<isize> {
    let n_lon_i = n_lon as isize;
    let mut offsets = Vec::with_capacity(plan.nnz());
    for &cell in &plan.cell_indices {
        let c = cell as isize;
        let lat_i = c / n_lon_i;
        let lon_i = c % n_lon_i;
        offsets.push(lat_i * s_lat + lon_i * s_lon);
    }
    offsets
}

/// Precomputes strided spatial element offsets for a 1D `(n_cells,)` `ReductionPlan`.
pub fn unstructured_spatial_offsets(plan: &ReductionPlan, s_cell: isize) -> Vec<isize> {
    let mut offsets = Vec::with_capacity(plan.nnz());
    for &cell in &plan.cell_indices {
        offsets.push((cell as isize) * s_cell);
    }
    offsets
}

/// Reduces contiguous `f64` `data` of shape `(leading_len, n_lat, n_lon)` over rectilinear grids.
#[expect(
    clippy::too_many_arguments,
    reason = "f64 rectilinear reduction slice wrapper forwards regions, data, grid coordinates, weights, and reduction flags to core"
)]
pub fn reduce_rectilinear_f64_slice(
    regions: &PreparedRegions,
    data: &[f64],
    leading_len: usize,
    lon: &[f64],
    lat: &[f64],
    weights_2d: Option<&[f64]>,
    kind: ReductionKind,
    fractional: bool,
    opts: MaskOptions,
) -> Result<Vec<f64>, String> {
    if !fractional {
        return regions
            .reduce_rectilinear_f64(data, leading_len, lon, lat, weights_2d, kind, opts)
            .map_err(|e| e.to_string());
    }
    let plan = regions
        .build_rectilinear_reduction_plan(lon, lat, weights_2d, true, false, opts)
        .map_err(|e| e.to_string())?;
    plan.reduce_f64(data, leading_len, kind, opts.parallel)
        .map_err(|e| e.to_string())
}

/// Computes `min_valid_frac`-gated rectilinear reductions on `f64` input.
#[expect(
    clippy::too_many_arguments,
    reason = "f64 rectilinear reduction slice wrapper forwards regions, data, grid coordinates, weights, min_valid_fraction, and flags to core"
)]
pub fn reduce_rectilinear_f64_slice_mvf(
    regions: &PreparedRegions,
    data: &[f64],
    leading_len: usize,
    lon: &[f64],
    lat: &[f64],
    weights_2d: Option<&[f64]>,
    kind: ReductionKind,
    fractional: bool,
    min_valid_frac: Option<f64>,
    opts: MaskOptions,
) -> Result<Vec<f64>, String> {
    let plan = regions
        .build_rectilinear_reduction_plan(lon, lat, weights_2d, fractional, false, opts)
        .map_err(|e| e.to_string())?;
    plan.reduce_f64_with_min_valid_frac(data, leading_len, kind, min_valid_frac, opts.parallel)
        .map_err(|e| e.to_string())
}

/// Computes `min_valid_frac`-gated rectilinear reductions on `f32` input.
#[expect(
    clippy::too_many_arguments,
    reason = "f32 rectilinear reduction slice wrapper forwards regions, data, grid coordinates, weights, min_valid_fraction, and flags to core"
)]
pub fn reduce_rectilinear_f32_slice_mvf(
    regions: &PreparedRegions,
    data: &[f32],
    leading_len: usize,
    lon: &[f64],
    lat: &[f64],
    weights_2d: Option<&[f64]>,
    kind: ReductionKind,
    fractional: bool,
    min_valid_frac: Option<f64>,
    opts: MaskOptions,
) -> Result<Vec<f64>, String> {
    let plan = regions
        .build_rectilinear_reduction_plan(lon, lat, weights_2d, fractional, false, opts)
        .map_err(|e| e.to_string())?;
    plan.reduce_f32_with_min_valid_frac(data, leading_len, kind, min_valid_frac, opts.parallel)
        .map_err(|e| e.to_string())
}

/// Reduces contiguous `f32` `data` of shape `(leading_len, n_lat, n_lon)` directly using `f64` accumulators.
#[expect(
    clippy::too_many_arguments,
    reason = "f32 rectilinear reduction slice wrapper forwards regions, data, grid coordinates, weights, and reduction flags to core"
)]
pub fn reduce_rectilinear_f32_slice(
    regions: &PreparedRegions,
    data: &[f32],
    leading_len: usize,
    lon: &[f64],
    lat: &[f64],
    weights_2d: Option<&[f64]>,
    kind: ReductionKind,
    fractional: bool,
    opts: MaskOptions,
) -> Result<Vec<f64>, String> {
    if !fractional {
        return regions
            .reduce_rectilinear_f32(data, leading_len, lon, lat, weights_2d, kind, opts)
            .map_err(|e| e.to_string());
    }
    let plan = regions
        .build_rectilinear_reduction_plan(lon, lat, weights_2d, true, false, opts)
        .map_err(|e| e.to_string())?;
    plan.reduce_f32(data, leading_len, kind, opts.parallel)
        .map_err(|e| e.to_string())
}

/// Runs fused CSR sparse regional reduction over contiguous `(leading_len, spatial_len)` slices.
pub fn reduce_with_sparse_slice<T: PySampleFloat>(
    sparse: &SparseMask3D,
    data: &[T],
    leading_len: usize,
    weights_2d: Option<&[f64]>,
    kind: ReductionKind,
    parallel: bool,
) -> Result<Vec<f64>, String> {
    let plan = ReductionPlan::from_sparse_mask(sparse, None, weights_2d, false)
        .map_err(|e| e.to_string())?;
    T::reduce_plan(&plan, data, leading_len, kind, None, parallel).map_err(|e| e.to_string())
}
