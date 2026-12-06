//! PyO3 extension module (`regionmaskx._regionmaskx_rs`) exposing the
//! `regionmaskx-core` rasterization engine and `regionmaskx-registry` built-in datasets.

mod geo;
mod ingest;
mod reduce;

use std::collections::HashMap;
use std::fs;
use std::sync::Arc;

use numpy::{
    IxDyn, PyArray1, PyArray2, PyArray3, PyArrayDyn, PyArrayMethods, PyReadonlyArray1,
    PyReadonlyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;

use regionmaskx_core::{
    AreaMode, CoreError, EdgeRule, MaskOptions, PreparedRegions, ReductionKind, ReductionPlan,
    RegionArena, SparseMask3D,
};
use regionmaskx_defc::EncodedDataset;
use regionmaskx_registry::RegionRegistry;

use crate::geo::{gcj02_to_wgs84_point, wgs84_to_gcj02_point};
use crate::ingest::{
    arena_from_encoded_dataset, arena_from_geojson, arena_from_py_geometries,
    arena_from_shapefile, arena_from_wkb_list, arena_subset, arena_union, MetadataColumns,
};
use crate::reduce::{
    compute_leading_offsets, rectilinear_spatial_offsets, reduce_plan_strided,
    reduce_rectilinear_f32_slice, reduce_rectilinear_f64_slice, reduce_with_sparse_slice,
    unstructured_spatial_offsets, PySampleFloat, SendConstPtr,
};

/// Returns `(lons, lats)` coordinate vectors grouped by polygon part and ring.
type RegionRingCoords = Vec<Vec<(Vec<f64>, Vec<f64>)>>;

/// Minimum number of output/work elements before releasing the GIL via `py.detach`.
pub const PAR_WORK_THRESHOLD: usize = 16_384;

/// Wrapper allowing a disjoint pre-allocated NumPy backing buffer pointer to cross `py.detach`.
struct SendMutPtr<T>(*mut T);
// SAFETY: Used strictly for uniquely-owned newly allocated NumPy arrays inside `py.detach`
// while no Python code can observe the array until `py.detach` returns.
unsafe impl<T> Send for SendMutPtr<T> {}
unsafe impl<T> Sync for SendMutPtr<T> {}

impl<T> SendMutPtr<T> {
    #[inline]
    unsafe fn as_mut_slice<'a>(&self, len: usize) -> &'a mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.0, len) }
    }
}

#[inline]
fn maybe_detach<F, R>(py: Python<'_>, work_elems: usize, f: F) -> R
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    if work_elems >= PAR_WORK_THRESHOLD {
        py.detach(f)
    } else {
        f()
    }
}

#[inline]
fn core_err_to_py(err: CoreError) -> PyErr {
    match err {
        CoreError::InvalidGrid(m) | CoreError::InvalidGeometry(m) => PyValueError::new_err(m),
        CoreError::Unimplemented(m) => PyRuntimeError::new_err(format!("unimplemented: {m}")),
    }
}

fn parse_area_mode(s: &str) -> PyResult<AreaMode> {
    match s.to_ascii_lowercase().as_str() {
        "planar" => Ok(AreaMode::Planar),
        "spherical" => Ok(AreaMode::Spherical),
        _ => Err(PyValueError::new_err(format!(
            "invalid area_mode '{s}'; expected 'planar' or 'spherical'"
        ))),
    }
}

fn parse_edge_rule(s: &str) -> PyResult<EdgeRule> {
    match s.to_ascii_lowercase().as_str() {
        "regionmask" => Ok(EdgeRule::Regionmask),
        "inclusive" => Ok(EdgeRule::Inclusive),
        "all_touched" | "all-touched" => Ok(EdgeRule::AllTouched),
        _ => Err(PyValueError::new_err(format!(
            "invalid edge_rule '{s}'; expected 'regionmask', 'inclusive', or 'all_touched'"
        ))),
    }
}

fn parse_reduction_kind(s: &str) -> PyResult<ReductionKind> {
    match s.to_ascii_lowercase().as_str() {
        "mean" => Ok(ReductionKind::Mean),
        "sum" => Ok(ReductionKind::Sum),
        "count" => Ok(ReductionKind::Count),
        _ => Err(PyValueError::new_err(format!(
            "invalid reduction kind '{s}'; expected 'mean', 'sum', or 'count'"
        ))),
    }
}

fn build_mask_options(
    area_mode: &str,
    edge_rule: &str,
    wrap_lon: bool,
    use_overlap_resolution: bool,
    parallel: bool,
) -> PyResult<MaskOptions> {
    Ok(MaskOptions {
        area_mode: parse_area_mode(area_mode)?,
        edge_rule: parse_edge_rule(edge_rule)?,
        wrap_lon,
        use_overlap_resolution,
        parallel,
    })
}

fn dataset_meta_dict<'py>(
    py: Python<'py>,
    ds: &EncodedDataset,
    extra: Option<&MetadataColumns>,
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("dataset_id", &ds.header.dataset_id)?;
    d.set_item("upstream_version", &ds.header.upstream_version)?;
    d.set_item("crs", &ds.header.crs)?;
    d.set_item("quant_scale", ds.header.quant_scale)?;
    let hex_digest: String = ds
        .header
        .blake3_digest
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    d.set_item("blake3_digest", hex_digest)?;
    if let Some(cols) = extra {
        let mdict = PyDict::new(py);
        for (k, v) in cols {
            mdict.set_item(k, v)?;
        }
        d.set_item("columns", mdict)?;
    }
    Ok(d.unbind())
}

fn metadata_cols_to_py<'py>(py: Python<'py>, cols: &MetadataColumns) -> PyResult<Py<PyDict>> {
    let mdict = PyDict::new(py);
    for (k, v) in cols {
        mdict.set_item(k, v)?;
    }
    Ok(mdict.unbind())
}

fn map_indices_to_i16(
    indices: &[i32],
    numbers: &[i32],
    map_numbers: bool,
    fill_value: i16,
    dst: &mut [i16],
    parallel: bool,
) -> Result<(), String> {
    let n_reg = numbers.len();
    let num_i16: Vec<i16> = if map_numbers {
        numbers
            .iter()
            .map(|&n| {
                i16::try_from(n).map_err(|_| {
                    format!("region number {n} overflows int16; pass dtype='int32' or 'float64'")
                })
            })
            .collect::<Result<Vec<_>, _>>()?
    } else {
        Vec::new()
    };

    let convert = |idx: i32| -> i16 {
        if idx < 0 || (idx as usize) >= n_reg {
            fill_value
        } else if map_numbers {
            num_i16[idx as usize]
        } else {
            idx as i16
        }
    };

    if parallel && indices.len() >= PAR_WORK_THRESHOLD {
        dst.par_iter_mut()
            .zip(indices.par_iter())
            .for_each(|(out, &idx)| *out = convert(idx));
    } else {
        for (out, &idx) in dst.iter_mut().zip(indices.iter()) {
            *out = convert(idx);
        }
    }
    Ok(())
}

fn map_indices_to_i32_inplace(
    indices: &mut [i32],
    numbers: &[i32],
    map_numbers: bool,
    fill_value: i32,
    parallel: bool,
) {
    let n_reg = numbers.len();
    let convert = |idx: i32| -> i32 {
        if idx < 0 || (idx as usize) >= n_reg {
            fill_value
        } else if map_numbers {
            numbers[idx as usize]
        } else {
            idx
        }
    };
    if parallel && indices.len() >= PAR_WORK_THRESHOLD {
        indices.par_iter_mut().for_each(|v| *v = convert(*v));
    } else {
        for v in indices.iter_mut() {
            *v = convert(*v);
        }
    }
}

fn map_indices_to_f64(
    indices: &[i32],
    numbers: &[i32],
    map_numbers: bool,
    dst: &mut [f64],
    parallel: bool,
) {
    let n_reg = numbers.len();
    let convert = |idx: i32| -> f64 {
        if idx < 0 || (idx as usize) >= n_reg {
            f64::NAN
        } else if map_numbers {
            numbers[idx as usize] as f64
        } else {
            idx as f64
        }
    };
    if parallel && indices.len() >= PAR_WORK_THRESHOLD {
        dst.par_iter_mut()
            .zip(indices.par_iter())
            .for_each(|(out, &idx)| *out = convert(idx));
    } else {
        for (out, &idx) in dst.iter_mut().zip(indices.iter()) {
            *out = convert(idx);
        }
    }
}

fn extract_weights_2d(
    weights: Option<&Bound<'_, PyAny>>,
    n_lat: usize,
    n_lon: usize,
) -> PyResult<Option<Vec<f64>>> {
    let Some(w_obj) = weights else {
        return Ok(None);
    };
    let w_vec: Vec<f64> = if let Ok(arr) = w_obj.extract::<PyReadonlyArrayDyn<'_, f64>>() {
        let shape = arr.shape().to_vec();
        if shape == [n_lat] {
            let v = arr.as_array();
            let mut out = Vec::with_capacity(n_lat * n_lon);
            for j in 0..n_lat {
                let w = v[IxDyn(&[j])];
                out.extend(std::iter::repeat_n(w, n_lon));
            }
            out
        } else if shape == [n_lat, n_lon] {
            arr.as_array().iter().copied().collect()
        } else {
            return Err(PyValueError::new_err(format!(
                "weights shape {shape:?} incompatible with grid ({n_lat}, {n_lon})"
            )));
        }
    } else if let Ok(arr) = w_obj.extract::<PyReadonlyArrayDyn<'_, f32>>() {
        let shape = arr.shape().to_vec();
        if shape == [n_lat] {
            let v = arr.as_array();
            let mut out = Vec::with_capacity(n_lat * n_lon);
            for j in 0..n_lat {
                let w = v[IxDyn(&[j])] as f64;
                out.extend(std::iter::repeat_n(w, n_lon));
            }
            out
        } else if shape == [n_lat, n_lon] {
            arr.as_array().iter().map(|&x| x as f64).collect()
        } else {
            return Err(PyValueError::new_err(format!(
                "weights shape {shape:?} incompatible with grid ({n_lat}, {n_lon})"
            )));
        }
    } else {
        return Err(PyValueError::new_err(
            "weights must be a float32 or float64 NumPy array",
        ));
    };
    Ok(Some(w_vec))
}

fn extract_weights_1d(weights: Option<&Bound<'_, PyAny>>, n_cells: usize) -> PyResult<Option<Vec<f64>>> {
    let Some(w_obj) = weights else {
        return Ok(None);
    };
    if let Ok(arr) = w_obj.extract::<PyReadonlyArrayDyn<'_, f64>>() {
        let v: Vec<f64> = arr.as_array().iter().copied().collect();
        if v.len() != n_cells {
            return Err(PyValueError::new_err(format!(
                "weights length {} != n_cells {n_cells}",
                v.len()
            )));
        }
        Ok(Some(v))
    } else if let Ok(arr) = w_obj.extract::<PyReadonlyArrayDyn<'_, f32>>() {
        let v: Vec<f64> = arr.as_array().iter().map(|&x| x as f64).collect();
        if v.len() != n_cells {
            return Err(PyValueError::new_err(format!(
                "weights length {} != n_cells {n_cells}",
                v.len()
            )));
        }
        Ok(Some(v))
    } else {
        Err(PyValueError::new_err(
            "weights must be a float32 or float64 NumPy array",
        ))
    }
}

/// CSR sparse 3D `(region, lat, lon)` mask returned by `mask_rectilinear_3d_sparse`.
#[pyclass(name = "SparseMask3D", module = "regionmaskx._regionmaskx_rs", frozen)]
#[derive(Clone)]
pub struct PySparseMask3D {
    inner: Arc<SparseMask3D>,
}

#[pymethods]
impl PySparseMask3D {
    #[getter]
    fn n_regions(&self) -> usize {
        self.inner.n_regions
    }

    #[getter]
    fn n_lat(&self) -> usize {
        self.inner.n_lat
    }

    #[getter]
    fn n_lon(&self) -> usize {
        self.inner.n_lon
    }

    #[getter]
    fn nnz(&self) -> usize {
        self.inner.nnz()
    }

    #[getter]
    fn is_fractional(&self) -> bool {
        self.inner.is_fractional()
    }

    #[getter]
    fn indptr<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<usize>> {
        PyArray1::from_slice(py, &self.inner.indptr)
    }

    #[getter]
    fn cell_indices<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        PyArray1::from_slice(py, &self.inner.cell_indices)
    }

    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f32>>> {
        self.inner
            .weights
            .as_ref()
            .map(|w| PyArray1::from_slice(py, w))
    }

    fn to_dense_bool<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<bool>>> {
        let n_reg = self.inner.n_regions;
        let n_lat = self.inner.n_lat;
        let n_lon = self.inner.n_lon;
        let plane = n_lat * n_lon;
        let out = PyArray3::<bool>::zeros(py, [n_reg, n_lat, n_lon], false);
        let dst_ptr = SendMutPtr(unsafe { out.as_slice_mut()? }.as_mut_ptr());
        let sparse = Arc::clone(&self.inner);
        maybe_detach(py, n_reg * plane, move || {
            let dst = unsafe { dst_ptr.as_mut_slice(n_reg * plane) };
            for r in 0..n_reg {
                let row_off = r * plane;
                let s = sparse.indptr[r];
                let e = sparse.indptr[r + 1];
                for &cell in &sparse.cell_indices[s..e] {
                    dst[row_off + cell as usize] = true;
                }
            }
        });
        Ok(out)
    }

    fn to_dense_frac<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let n_reg = self.inner.n_regions;
        let n_lat = self.inner.n_lat;
        let n_lon = self.inner.n_lon;
        let plane = n_lat * n_lon;
        let out = PyArray3::<f32>::zeros(py, [n_reg, n_lat, n_lon], false);
        let dst_ptr = SendMutPtr(unsafe { out.as_slice_mut()? }.as_mut_ptr());
        let sparse = Arc::clone(&self.inner);
        maybe_detach(py, n_reg * plane, move || {
            let dst = unsafe { dst_ptr.as_mut_slice(n_reg * plane) };
            for r in 0..n_reg {
                let row_off = r * plane;
                let s = sparse.indptr[r];
                let e = sparse.indptr[r + 1];
                match &sparse.weights {
                    Some(w) => {
                        for (&cell, &wt) in sparse.cell_indices[s..e].iter().zip(&w[s..e]) {
                            dst[row_off + cell as usize] = wt;
                        }
                    }
                    None => {
                        for &cell in &sparse.cell_indices[s..e] {
                            dst[row_off + cell as usize] = 1.0;
                        }
                    }
                }
            }
        });
        Ok(out)
    }

    #[pyo3(signature = (data, weights=None, kind="mean", parallel=true))]
    fn reduce<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
        weights: Option<&Bound<'py, PyAny>>,
        kind: &str,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let rkind = parse_reduction_kind(kind)?;
        let n_lat = self.inner.n_lat;
        let n_lon = self.inner.n_lon;
        let w2d = extract_weights_2d(weights, n_lat, n_lon)?;
        let sparse = Arc::clone(&self.inner);

        if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, f64>>() {
            return dispatch_sparse_reduce(py, &sparse, &arr, w2d.as_deref(), rkind, parallel);
        }
        if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, f32>>() {
            return dispatch_sparse_reduce(py, &sparse, &arr, w2d.as_deref(), rkind, parallel);
        }
        Err(PyValueError::new_err(
            "data must be a float32 or float64 NumPy array",
        ))
    }
}

fn dispatch_sparse_reduce<'py, T: PySampleFloat + numpy::Element>(
    py: Python<'py>,
    sparse: &Arc<SparseMask3D>,
    arr: &PyReadonlyArrayDyn<'py, T>,
    w2d: Option<&[f64]>,
    rkind: ReductionKind,
    parallel: bool,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let n_lat = sparse.n_lat;
    let n_lon = sparse.n_lon;
    let shape = arr.shape().to_vec();
    if shape.len() < 2 || shape[shape.len() - 2] != n_lat || shape[shape.len() - 1] != n_lon {
        return Err(PyValueError::new_err(format!(
            "data shape {shape:?} must end with ({n_lat}, {n_lon})"
        )));
    }
    let leading_shape = &shape[..shape.len() - 2];
    let leading_len: usize = if leading_shape.is_empty() {
        1
    } else {
        leading_shape.iter().product()
    };
    let mut out_shape = leading_shape.to_vec();
    out_shape.push(sparse.n_regions);
    let total_elems = arr.len();

    if let Ok(slice) = arr.as_slice() {
        let sp = Arc::clone(sparse);
        let out_vec = maybe_detach(py, total_elems, || {
            reduce_with_sparse_slice(&sp, slice, leading_len, w2d, rkind, parallel)
        })
        .map_err(PyValueError::new_err)?;
        return PyArray1::from_vec(py, out_vec).reshape(out_shape);
    }

    let view = arr.as_array();
    let strides = view.strides();
    let ndim = shape.len();
    let s_lat = strides[ndim - 2];
    let s_lon = strides[ndim - 1];
    let leading_offsets = compute_leading_offsets(leading_shape, &strides[..ndim - 2]);
    let base_ptr = SendConstPtr(view.as_ptr());
    let sp = Arc::clone(sparse);

    let out_vec = maybe_detach(py, total_elems, move || -> Result<Vec<f64>, String> {
        let plan =
            ReductionPlan::from_sparse_mask(&sp, None, w2d, false).map_err(|e| e.to_string())?;
        let spatial_offsets = rectilinear_spatial_offsets(&plan, n_lon, s_lat, s_lon);
        Ok(unsafe {
            reduce_plan_strided(
                &plan,
                base_ptr,
                &leading_offsets,
                &spatial_offsets,
                rkind,
                parallel,
            )
        })
    })
    .map_err(PyValueError::new_err)?;
    PyArray1::from_vec(py, out_vec).reshape(out_shape)
}

/// Pre-indexed pure-Rust region collection backed by `Arc<PreparedRegions>`.
#[pyclass(name = "PreparedRegions", module = "regionmaskx._regionmaskx_rs", frozen)]
#[derive(Clone)]
pub struct PyPreparedRegions {
    inner: Arc<PreparedRegions>,
    cached_numbers: Arc<Vec<i32>>,
}

impl PyPreparedRegions {
    fn from_arena(arena: RegionArena) -> PyResult<Self> {
        let numbers: Vec<i32> = arena.regions.iter().map(|r| r.number).collect();
        let prepared = PreparedRegions::new(arena).map_err(core_err_to_py)?;
        Ok(Self {
            inner: Arc::new(prepared),
            cached_numbers: Arc::new(numbers),
        })
    }
}

#[pymethods]
impl PyPreparedRegions {
    fn __len__(&self) -> usize {
        self.inner.len()
    }

    #[getter]
    fn numbers(&self) -> Vec<i32> {
        (*self.cached_numbers).clone()
    }

    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner
            .arena()
            .regions
            .iter()
            .map(|r| r.name.clone())
            .collect()
    }

    #[getter]
    fn abbrevs(&self) -> Vec<String> {
        self.inner
            .arena()
            .regions
            .iter()
            .map(|r| r.abbrev.clone())
            .collect()
    }

    #[getter]
    fn iso_a3s(&self) -> Vec<Option<String>> {
        self.inner
            .arena()
            .regions
            .iter()
            .map(|r| r.iso_a3.clone())
            .collect()
    }

    #[getter]
    fn bboxes(&self) -> Vec<(f64, f64, f64, f64)> {
        self.inner
            .arena()
            .regions
            .iter()
            .map(|r| {
                (
                    r.bbox.min_lon,
                    r.bbox.min_lat,
                    r.bbox.max_lon,
                    r.bbox.max_lat,
                )
            })
            .collect()
    }

    #[getter]
    fn centroids(&self) -> Vec<(f64, f64)> {
        self.inner
            .arena()
            .regions
            .iter()
            .map(|r| (r.centroid_lon, r.centroid_lat))
            .collect()
    }

    /// Returns parts -> rings -> `(lons, lats)` for region at `region_idx`.
    fn ring_coords(&self, region_idx: usize) -> PyResult<RegionRingCoords> {
        let arena = self.inner.arena();
        let rec = arena
            .regions
            .get(region_idx)
            .ok_or_else(|| PyKeyError::new_err(format!("region index {region_idx} out of range")))?;
        let p_start = rec.part_start as usize;
        let p_end = p_start + rec.part_count as usize;
        let mut out = Vec::with_capacity(rec.part_count as usize);
        for part in &arena.parts[p_start..p_end] {
            let rg_start = part.ring_start as usize;
            let rg_end = rg_start + part.ring_count as usize;
            let mut rings = Vec::with_capacity(part.ring_count as usize);
            for rg_idx in rg_start..rg_end {
                let (lons, lats) = arena.ring_coords(rg_idx).ok_or_else(|| {
                    PyRuntimeError::new_err("corrupt ring coordinate slice in RegionArena")
                })?;
                rings.push((lons.to_vec(), lats.to_vec()));
            }
            out.push(rings);
        }
        Ok(out)
    }

    #[classmethod]
    #[pyo3(signature = (geoms, numbers, names, abbrevs, iso_a3s=None, gcj02=false))]
    fn from_geo_interfaces(
        _cls: &Bound<'_, pyo3::types::PyType>,
        geoms: &Bound<'_, PyAny>,
        numbers: Vec<i32>,
        names: Vec<String>,
        abbrevs: Vec<String>,
        iso_a3s: Option<Vec<Option<String>>>,
        gcj02: bool,
    ) -> PyResult<Self> {
        let iso = iso_a3s.unwrap_or_else(|| vec![None; numbers.len()]);
        if names.len() != numbers.len() || abbrevs.len() != numbers.len() || iso.len() != numbers.len() {
            return Err(PyValueError::new_err(
                "numbers, names, abbrevs, and iso_a3s must have the same length",
            ));
        }
        let arena = arena_from_py_geometries(geoms, &numbers, &names, &abbrevs, &iso, gcj02)?;
        Self::from_arena(arena)
    }

    #[classmethod]
    #[pyo3(signature = (wkb_list, numbers, names, abbrevs, iso_a3s=None, gcj02=false))]
    fn from_wkb(
        _cls: &Bound<'_, pyo3::types::PyType>,
        wkb_list: Vec<Vec<u8>>,
        numbers: Vec<i32>,
        names: Vec<String>,
        abbrevs: Vec<String>,
        iso_a3s: Option<Vec<Option<String>>>,
        gcj02: bool,
    ) -> PyResult<Self> {
        let iso = iso_a3s.unwrap_or_else(|| vec![None; numbers.len()]);
        if wkb_list.len() != numbers.len()
            || names.len() != numbers.len()
            || abbrevs.len() != numbers.len()
            || iso.len() != numbers.len()
        {
            return Err(PyValueError::new_err(
                "wkb_list, numbers, names, abbrevs, and iso_a3s must have the same length",
            ));
        }
        let refs: Vec<&[u8]> = wkb_list.iter().map(|v| v.as_slice()).collect();
        let arena = arena_from_wkb_list(&refs, &numbers, &names, &abbrevs, &iso, gcj02)
            .map_err(PyValueError::new_err)?;
        Self::from_arena(arena)
    }

    #[classmethod]
    #[pyo3(signature = (geojson_str, number_col=None, name_col=None, abbrev_col=None, iso_col=None, gcj02=false))]
    #[allow(clippy::too_many_arguments)]
    fn from_geojson<'py>(
        _cls: &Bound<'py, pyo3::types::PyType>,
        py: Python<'py>,
        geojson_str: &str,
        number_col: Option<&str>,
        name_col: Option<&str>,
        abbrev_col: Option<&str>,
        iso_col: Option<&str>,
        gcj02: bool,
    ) -> PyResult<(Self, Py<PyDict>)> {
        let (arena, cols) =
            arena_from_geojson(geojson_str, number_col, name_col, abbrev_col, iso_col, gcj02)
                .map_err(PyValueError::new_err)?;
        let prep = Self::from_arena(arena)?;
        let mdict = metadata_cols_to_py(py, &cols)?;
        Ok((prep, mdict))
    }

    #[classmethod]
    #[pyo3(signature = (path, number_col=None, name_col=None, abbrev_col=None, iso_col=None, gcj02=false))]
    #[allow(clippy::too_many_arguments)]
    fn from_shapefile<'py>(
        _cls: &Bound<'py, pyo3::types::PyType>,
        py: Python<'py>,
        path: &str,
        number_col: Option<&str>,
        name_col: Option<&str>,
        abbrev_col: Option<&str>,
        iso_col: Option<&str>,
        gcj02: bool,
    ) -> PyResult<(Self, Py<PyDict>)> {
        let p = std::path::Path::new(path);
        let (arena, cols) =
            arena_from_shapefile(p, number_col, name_col, abbrev_col, iso_col, gcj02)
                .map_err(PyValueError::new_err)?;
        let prep = Self::from_arena(arena)?;
        let mdict = metadata_cols_to_py(py, &cols)?;
        Ok((prep, mdict))
    }

    fn subset(&self, indices: Vec<usize>) -> PyResult<Self> {
        let arena = arena_subset(self.inner.arena(), &indices).map_err(PyValueError::new_err)?;
        Self::from_arena(arena)
    }

    fn union(&self, other: &Self, numbers: Vec<i32>) -> PyResult<Self> {
        let arena = arena_union(self.inner.arena(), other.inner.arena(), &numbers)
            .map_err(PyValueError::new_err)?;
        Self::from_arena(arena)
    }

    // -----------------------------------------------------------------------
    // 1D Rectilinear masking
    // -----------------------------------------------------------------------

    #[pyo3(signature = (lon, lat, map_numbers=true, fill_value=-1, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn mask_rectilinear_i16<'py>(
        &self,
        py: Python<'py>,
        lon: PyReadonlyArray1<'py, f64>,
        lat: PyReadonlyArray1<'py, f64>,
        map_numbers: bool,
        fill_value: i16,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArray2<i16>>> {
        let opts = build_mask_options(
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let lon_owned;
        let lon_slice = if let Ok(s) = lon.as_slice() {
            s
        } else {
            lon_owned = lon.as_array().to_vec();
            lon_owned.as_slice()
        };
        let lat_owned;
        let lat_slice = if let Ok(s) = lat.as_slice() {
            s
        } else {
            lat_owned = lat.as_array().to_vec();
            lat_owned.as_slice()
        };
        let n_lat = lat_slice.len();
        let n_lon = lon_slice.len();
        let n_cells = n_lat * n_lon;
        let out = PyArray2::<i16>::zeros(py, [n_lat, n_lon], false);
        let dst_ptr = SendMutPtr(unsafe { out.as_slice_mut()? }.as_mut_ptr());
        let prep = Arc::clone(&self.inner);
        let numbers = Arc::clone(&self.cached_numbers);

        maybe_detach(py, n_cells, move || -> Result<(), String> {
            let raw = prep
                .mask_rectilinear_i32(lon_slice, lat_slice, opts)
                .map_err(|e| e.to_string())?;
            let dst = unsafe { dst_ptr.as_mut_slice(n_cells) };
            map_indices_to_i16(&raw, &numbers, map_numbers, fill_value, dst, opts.parallel)
        })
        .map_err(PyValueError::new_err)?;

        Ok(out)
    }

    #[pyo3(signature = (lon, lat, map_numbers=true, fill_value=-1, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn mask_rectilinear_i32<'py>(
        &self,
        py: Python<'py>,
        lon: PyReadonlyArray1<'py, f64>,
        lat: PyReadonlyArray1<'py, f64>,
        map_numbers: bool,
        fill_value: i32,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArray2<i32>>> {
        let opts = build_mask_options(
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let lon_owned;
        let lon_slice = if let Ok(s) = lon.as_slice() {
            s
        } else {
            lon_owned = lon.as_array().to_vec();
            lon_owned.as_slice()
        };
        let lat_owned;
        let lat_slice = if let Ok(s) = lat.as_slice() {
            s
        } else {
            lat_owned = lat.as_array().to_vec();
            lat_owned.as_slice()
        };
        let n_lat = lat_slice.len();
        let n_lon = lon_slice.len();
        let prep = Arc::clone(&self.inner);
        let numbers = Arc::clone(&self.cached_numbers);

        let raw = maybe_detach(py, n_lat * n_lon, move || {
            let mut v = prep.mask_rectilinear_i32(lon_slice, lat_slice, opts)?;
            map_indices_to_i32_inplace(&mut v, &numbers, map_numbers, fill_value, opts.parallel);
            Ok::<Vec<i32>, CoreError>(v)
        })
        .map_err(core_err_to_py)?;

        PyArray1::from_vec(py, raw).reshape([n_lat, n_lon])
    }

    #[pyo3(signature = (lon, lat, map_numbers=true, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn mask_rectilinear_f64<'py>(
        &self,
        py: Python<'py>,
        lon: PyReadonlyArray1<'py, f64>,
        lat: PyReadonlyArray1<'py, f64>,
        map_numbers: bool,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let opts = build_mask_options(
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let lon_owned;
        let lon_slice = if let Ok(s) = lon.as_slice() {
            s
        } else {
            lon_owned = lon.as_array().to_vec();
            lon_owned.as_slice()
        };
        let lat_owned;
        let lat_slice = if let Ok(s) = lat.as_slice() {
            s
        } else {
            lat_owned = lat.as_array().to_vec();
            lat_owned.as_slice()
        };
        let n_lat = lat_slice.len();
        let n_lon = lon_slice.len();
        let n_cells = n_lat * n_lon;
        let out = PyArray2::<f64>::zeros(py, [n_lat, n_lon], false);
        let dst_ptr = SendMutPtr(unsafe { out.as_slice_mut()? }.as_mut_ptr());
        let prep = Arc::clone(&self.inner);
        let numbers = Arc::clone(&self.cached_numbers);

        maybe_detach(py, n_cells, move || -> Result<(), CoreError> {
            let raw = prep.mask_rectilinear_i32(lon_slice, lat_slice, opts)?;
            let dst = unsafe { dst_ptr.as_mut_slice(n_cells) };
            map_indices_to_f64(&raw, &numbers, map_numbers, dst, opts.parallel);
            Ok(())
        })
        .map_err(core_err_to_py)?;

        Ok(out)
    }

    #[pyo3(signature = (lon, lat, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn mask_rectilinear_3d_bool<'py>(
        &self,
        py: Python<'py>,
        lon: PyReadonlyArray1<'py, f64>,
        lat: PyReadonlyArray1<'py, f64>,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArray3<bool>>> {
        let opts = build_mask_options(
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let lon_owned;
        let lon_slice = if let Ok(s) = lon.as_slice() {
            s
        } else {
            lon_owned = lon.as_array().to_vec();
            lon_owned.as_slice()
        };
        let lat_owned;
        let lat_slice = if let Ok(s) = lat.as_slice() {
            s
        } else {
            lat_owned = lat.as_array().to_vec();
            lat_owned.as_slice()
        };
        let n_reg = self.inner.len();
        let n_lat = lat_slice.len();
        let n_lon = lon_slice.len();
        let total = n_reg * n_lat * n_lon;
        let out = PyArray3::<bool>::zeros(py, [n_reg, n_lat, n_lon], false);
        let dst_ptr = SendMutPtr(unsafe { out.as_slice_mut()? }.as_mut_ptr() as *mut u8);
        let prep = Arc::clone(&self.inner);

        maybe_detach(py, total, move || {
            let dst = unsafe { dst_ptr.as_mut_slice(total) };
            prep.mask_rectilinear_3d_bool_into(lon_slice, lat_slice, opts, dst)
        })
        .map_err(core_err_to_py)?;

        Ok(out)
    }

    #[pyo3(signature = (lon, lat, area_mode="spherical", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn mask_rectilinear_3d_frac<'py>(
        &self,
        py: Python<'py>,
        lon: PyReadonlyArray1<'py, f64>,
        lat: PyReadonlyArray1<'py, f64>,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let opts = build_mask_options(
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let lon_owned;
        let lon_slice = if let Ok(s) = lon.as_slice() {
            s
        } else {
            lon_owned = lon.as_array().to_vec();
            lon_owned.as_slice()
        };
        let lat_owned;
        let lat_slice = if let Ok(s) = lat.as_slice() {
            s
        } else {
            lat_owned = lat.as_array().to_vec();
            lat_owned.as_slice()
        };
        let n_reg = self.inner.len();
        let n_lat = lat_slice.len();
        let n_lon = lon_slice.len();
        let total = n_reg * n_lat * n_lon;
        let prep = Arc::clone(&self.inner);

        let raw = maybe_detach(py, total, move || {
            prep.mask_rectilinear_3d_frac(lon_slice, lat_slice, opts)
        })
        .map_err(core_err_to_py)?;

        PyArray1::from_vec(py, raw).reshape([n_reg, n_lat, n_lon])
    }

    #[pyo3(signature = (lon, lat, fractional=false, area_mode="spherical", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn mask_rectilinear_3d_sparse(
        &self,
        py: Python<'_>,
        lon: PyReadonlyArray1<'_, f64>,
        lat: PyReadonlyArray1<'_, f64>,
        fractional: bool,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<PySparseMask3D> {
        let opts = build_mask_options(
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let lon_owned;
        let lon_slice = if let Ok(s) = lon.as_slice() {
            s
        } else {
            lon_owned = lon.as_array().to_vec();
            lon_owned.as_slice()
        };
        let lat_owned;
        let lat_slice = if let Ok(s) = lat.as_slice() {
            s
        } else {
            lat_owned = lat.as_array().to_vec();
            lat_owned.as_slice()
        };
        let work = self.inner.len().max(1) * lon_slice.len() * lat_slice.len();
        let prep = Arc::clone(&self.inner);
        let sparse = maybe_detach(py, work, move || {
            prep.mask_rectilinear_3d_sparse(lon_slice, lat_slice, fractional, opts)
        })
        .map_err(core_err_to_py)?;
        Ok(PySparseMask3D {
            inner: Arc::new(sparse),
        })
    }

    // -----------------------------------------------------------------------
    // 2D Curvilinear & 1D Unstructured masking
    // -----------------------------------------------------------------------

    #[pyo3(signature = (lon, lat, map_numbers=true, fill_value=-1, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn mask_curvilinear_i16<'py>(
        &self,
        py: Python<'py>,
        lon: PyReadonlyArray2<'py, f64>,
        lat: PyReadonlyArray2<'py, f64>,
        map_numbers: bool,
        fill_value: i16,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArray2<i16>>> {
        let shape = lon.shape();
        if shape != lat.shape() {
            return Err(PyValueError::new_err(format!(
                "curvilinear lon shape {:?} != lat shape {:?}",
                shape,
                lat.shape()
            )));
        }
        let (n_lat, n_lon) = (shape[0], shape[1]);
        let opts = build_mask_options(
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let lon_owned;
        let lon_slice = if let Ok(s) = lon.as_slice() {
            s
        } else {
            lon_owned = lon.as_array().iter().copied().collect::<Vec<f64>>();
            lon_owned.as_slice()
        };
        let lat_owned;
        let lat_slice = if let Ok(s) = lat.as_slice() {
            s
        } else {
            lat_owned = lat.as_array().iter().copied().collect::<Vec<f64>>();
            lat_owned.as_slice()
        };
        let n_cells = n_lat * n_lon;
        let out = PyArray2::<i16>::zeros(py, [n_lat, n_lon], false);
        let dst_ptr = SendMutPtr(unsafe { out.as_slice_mut()? }.as_mut_ptr());
        let prep = Arc::clone(&self.inner);
        let numbers = Arc::clone(&self.cached_numbers);

        maybe_detach(py, n_cells, move || -> Result<(), String> {
            let raw = prep
                .mask_curvilinear_i32(lon_slice, lat_slice, (n_lat, n_lon), opts)
                .map_err(|e| e.to_string())?;
            let dst = unsafe { dst_ptr.as_mut_slice(n_cells) };
            map_indices_to_i16(&raw, &numbers, map_numbers, fill_value, dst, opts.parallel)
        })
        .map_err(PyValueError::new_err)?;

        Ok(out)
    }

    #[pyo3(signature = (lon, lat, map_numbers=true, fill_value=-1, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn mask_curvilinear_i32<'py>(
        &self,
        py: Python<'py>,
        lon: PyReadonlyArray2<'py, f64>,
        lat: PyReadonlyArray2<'py, f64>,
        map_numbers: bool,
        fill_value: i32,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArray2<i32>>> {
        let shape = lon.shape();
        if shape != lat.shape() {
            return Err(PyValueError::new_err(format!(
                "curvilinear lon shape {:?} != lat shape {:?}",
                shape,
                lat.shape()
            )));
        }
        let (n_lat, n_lon) = (shape[0], shape[1]);
        let opts = build_mask_options(
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let lon_owned;
        let lon_slice = if let Ok(s) = lon.as_slice() {
            s
        } else {
            lon_owned = lon.as_array().iter().copied().collect::<Vec<f64>>();
            lon_owned.as_slice()
        };
        let lat_owned;
        let lat_slice = if let Ok(s) = lat.as_slice() {
            s
        } else {
            lat_owned = lat.as_array().iter().copied().collect::<Vec<f64>>();
            lat_owned.as_slice()
        };
        let prep = Arc::clone(&self.inner);
        let numbers = Arc::clone(&self.cached_numbers);

        let raw = maybe_detach(py, n_lat * n_lon, move || {
            let mut v = prep.mask_curvilinear_i32(lon_slice, lat_slice, (n_lat, n_lon), opts)?;
            map_indices_to_i32_inplace(&mut v, &numbers, map_numbers, fill_value, opts.parallel);
            Ok::<Vec<i32>, CoreError>(v)
        })
        .map_err(core_err_to_py)?;

        PyArray1::from_vec(py, raw).reshape([n_lat, n_lon])
    }

    #[pyo3(signature = (lon, lat, map_numbers=true, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn mask_curvilinear_f64<'py>(
        &self,
        py: Python<'py>,
        lon: PyReadonlyArray2<'py, f64>,
        lat: PyReadonlyArray2<'py, f64>,
        map_numbers: bool,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let shape = lon.shape();
        if shape != lat.shape() {
            return Err(PyValueError::new_err(format!(
                "curvilinear lon shape {:?} != lat shape {:?}",
                shape,
                lat.shape()
            )));
        }
        let (n_lat, n_lon) = (shape[0], shape[1]);
        let opts = build_mask_options(
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let lon_owned;
        let lon_slice = if let Ok(s) = lon.as_slice() {
            s
        } else {
            lon_owned = lon.as_array().iter().copied().collect::<Vec<f64>>();
            lon_owned.as_slice()
        };
        let lat_owned;
        let lat_slice = if let Ok(s) = lat.as_slice() {
            s
        } else {
            lat_owned = lat.as_array().iter().copied().collect::<Vec<f64>>();
            lat_owned.as_slice()
        };
        let n_cells = n_lat * n_lon;
        let out = PyArray2::<f64>::zeros(py, [n_lat, n_lon], false);
        let dst_ptr = SendMutPtr(unsafe { out.as_slice_mut()? }.as_mut_ptr());
        let prep = Arc::clone(&self.inner);
        let numbers = Arc::clone(&self.cached_numbers);

        maybe_detach(py, n_cells, move || -> Result<(), CoreError> {
            let raw = prep.mask_curvilinear_i32(lon_slice, lat_slice, (n_lat, n_lon), opts)?;
            let dst = unsafe { dst_ptr.as_mut_slice(n_cells) };
            map_indices_to_f64(&raw, &numbers, map_numbers, dst, opts.parallel);
            Ok(())
        })
        .map_err(core_err_to_py)?;

        Ok(out)
    }

    #[pyo3(signature = (lon, lat, map_numbers=true, fill_value=-1, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn mask_unstructured_i16<'py>(
        &self,
        py: Python<'py>,
        lon: PyReadonlyArray1<'py, f64>,
        lat: PyReadonlyArray1<'py, f64>,
        map_numbers: bool,
        fill_value: i16,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArray1<i16>>> {
        let n_cells = lon.len();
        if n_cells != lat.len() {
            return Err(PyValueError::new_err("unstructured lon and lat lengths differ"));
        }
        let opts = build_mask_options(
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let lon_owned;
        let lon_slice = if let Ok(s) = lon.as_slice() {
            s
        } else {
            lon_owned = lon.as_array().to_vec();
            lon_owned.as_slice()
        };
        let lat_owned;
        let lat_slice = if let Ok(s) = lat.as_slice() {
            s
        } else {
            lat_owned = lat.as_array().to_vec();
            lat_owned.as_slice()
        };
        let out = PyArray1::<i16>::zeros(py, [n_cells], false);
        let dst_ptr = SendMutPtr(unsafe { out.as_slice_mut()? }.as_mut_ptr());
        let prep = Arc::clone(&self.inner);
        let numbers = Arc::clone(&self.cached_numbers);

        maybe_detach(py, n_cells, move || -> Result<(), String> {
            let raw = prep
                .mask_unstructured_i32(lon_slice, lat_slice, opts)
                .map_err(|e| e.to_string())?;
            let dst = unsafe { dst_ptr.as_mut_slice(n_cells) };
            map_indices_to_i16(&raw, &numbers, map_numbers, fill_value, dst, opts.parallel)
        })
        .map_err(PyValueError::new_err)?;

        Ok(out)
    }

    #[pyo3(signature = (lon, lat, map_numbers=true, fill_value=-1, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn mask_unstructured_i32<'py>(
        &self,
        py: Python<'py>,
        lon: PyReadonlyArray1<'py, f64>,
        lat: PyReadonlyArray1<'py, f64>,
        map_numbers: bool,
        fill_value: i32,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArray1<i32>>> {
        let n_cells = lon.len();
        if n_cells != lat.len() {
            return Err(PyValueError::new_err("unstructured lon and lat lengths differ"));
        }
        let opts = build_mask_options(
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let lon_owned;
        let lon_slice = if let Ok(s) = lon.as_slice() {
            s
        } else {
            lon_owned = lon.as_array().to_vec();
            lon_owned.as_slice()
        };
        let lat_owned;
        let lat_slice = if let Ok(s) = lat.as_slice() {
            s
        } else {
            lat_owned = lat.as_array().to_vec();
            lat_owned.as_slice()
        };
        let prep = Arc::clone(&self.inner);
        let numbers = Arc::clone(&self.cached_numbers);

        let raw = maybe_detach(py, n_cells, move || {
            let mut v = prep.mask_unstructured_i32(lon_slice, lat_slice, opts)?;
            map_indices_to_i32_inplace(&mut v, &numbers, map_numbers, fill_value, opts.parallel);
            Ok::<Vec<i32>, CoreError>(v)
        })
        .map_err(core_err_to_py)?;

        Ok(PyArray1::from_vec(py, raw))
    }

    #[pyo3(signature = (lon, lat, map_numbers=true, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn mask_unstructured_f64<'py>(
        &self,
        py: Python<'py>,
        lon: PyReadonlyArray1<'py, f64>,
        lat: PyReadonlyArray1<'py, f64>,
        map_numbers: bool,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let n_cells = lon.len();
        if n_cells != lat.len() {
            return Err(PyValueError::new_err("unstructured lon and lat lengths differ"));
        }
        let opts = build_mask_options(
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let lon_owned;
        let lon_slice = if let Ok(s) = lon.as_slice() {
            s
        } else {
            lon_owned = lon.as_array().to_vec();
            lon_owned.as_slice()
        };
        let lat_owned;
        let lat_slice = if let Ok(s) = lat.as_slice() {
            s
        } else {
            lat_owned = lat.as_array().to_vec();
            lat_owned.as_slice()
        };
        let out = PyArray1::<f64>::zeros(py, [n_cells], false);
        let dst_ptr = SendMutPtr(unsafe { out.as_slice_mut()? }.as_mut_ptr());
        let prep = Arc::clone(&self.inner);
        let numbers = Arc::clone(&self.cached_numbers);

        maybe_detach(py, n_cells, move || -> Result<(), CoreError> {
            let raw = prep.mask_unstructured_i32(lon_slice, lat_slice, opts)?;
            let dst = unsafe { dst_ptr.as_mut_slice(n_cells) };
            map_indices_to_f64(&raw, &numbers, map_numbers, dst, opts.parallel);
            Ok(())
        })
        .map_err(core_err_to_py)?;

        Ok(out)
    }

    // -----------------------------------------------------------------------
    // Fused regional reductions (`f32` and `f64` without Python-side casting)
    // -----------------------------------------------------------------------

    #[pyo3(signature = (data, lon, lat, weights=None, kind="mean", fractional=false, area_mode="spherical", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn reduce_rectilinear<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
        lon: PyReadonlyArray1<'py, f64>,
        lat: PyReadonlyArray1<'py, f64>,
        weights: Option<&Bound<'py, PyAny>>,
        kind: &str,
        fractional: bool,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let rkind = parse_reduction_kind(kind)?;
        let opts = build_mask_options(
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let lon_owned;
        let lon_slice = if let Ok(s) = lon.as_slice() {
            s
        } else {
            lon_owned = lon.as_array().to_vec();
            lon_owned.as_slice()
        };
        let lat_owned;
        let lat_slice = if let Ok(s) = lat.as_slice() {
            s
        } else {
            lat_owned = lat.as_array().to_vec();
            lat_owned.as_slice()
        };
        let n_lat = lat_slice.len();
        let n_lon = lon_slice.len();
        let w2d = extract_weights_2d(weights, n_lat, n_lon)?;
        let prep = Arc::clone(&self.inner);

        if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, f64>>() {
            return dispatch_rectilinear_reduce(
                py,
                &prep,
                &arr,
                lon_slice,
                lat_slice,
                w2d.as_deref(),
                rkind,
                fractional,
                opts,
                true,
            );
        }

        if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, f32>>() {
            return dispatch_rectilinear_reduce(
                py,
                &prep,
                &arr,
                lon_slice,
                lat_slice,
                w2d.as_deref(),
                rkind,
                fractional,
                opts,
                false,
            );
        }

        Err(PyValueError::new_err(
            "data must be a float32 or float64 NumPy array",
        ))
    }

    #[pyo3(signature = (data, lon, lat, weights=None, kind="mean", area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn reduce_unstructured<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
        lon: PyReadonlyArray1<'py, f64>,
        lat: PyReadonlyArray1<'py, f64>,
        weights: Option<&Bound<'py, PyAny>>,
        kind: &str,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let rkind = parse_reduction_kind(kind)?;
        let opts = build_mask_options(
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let lon_owned;
        let lon_slice = if let Ok(s) = lon.as_slice() {
            s
        } else {
            lon_owned = lon.as_array().to_vec();
            lon_owned.as_slice()
        };
        let lat_owned;
        let lat_slice = if let Ok(s) = lat.as_slice() {
            s
        } else {
            lat_owned = lat.as_array().to_vec();
            lat_owned.as_slice()
        };
        let n_cells = lon_slice.len();
        if n_cells != lat_slice.len() {
            return Err(PyValueError::new_err("unstructured lon and lat lengths differ"));
        }
        let w1d = extract_weights_1d(weights, n_cells)?;
        let prep = Arc::clone(&self.inner);

        if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, f64>>() {
            return dispatch_unstructured_reduce(
                py,
                &prep,
                &arr,
                lon_slice,
                lat_slice,
                w1d.as_deref(),
                rkind,
                opts,
            );
        }

        if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, f32>>() {
            return dispatch_unstructured_reduce(
                py,
                &prep,
                &arr,
                lon_slice,
                lat_slice,
                w1d.as_deref(),
                rkind,
                opts,
            );
        }

        Err(PyValueError::new_err(
            "data must be a float32 or float64 NumPy array",
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_rectilinear_reduce<'py, T: PySampleFloat + numpy::Element>(
    py: Python<'py>,
    prep: &Arc<PreparedRegions>,
    arr: &PyReadonlyArrayDyn<'py, T>,
    lon_slice: &[f64],
    lat_slice: &[f64],
    w2d: Option<&[f64]>,
    rkind: ReductionKind,
    fractional: bool,
    opts: MaskOptions,
    is_f64: bool,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let n_lat = lat_slice.len();
    let n_lon = lon_slice.len();
    let n_reg = prep.len();
    let shape = arr.shape().to_vec();
    if shape.len() < 2 || shape[shape.len() - 2] != n_lat || shape[shape.len() - 1] != n_lon {
        return Err(PyValueError::new_err(format!(
            "data shape {shape:?} must end with ({n_lat}, {n_lon})"
        )));
    }
    let leading_shape = &shape[..shape.len() - 2];
    let leading_len: usize = if leading_shape.is_empty() {
        1
    } else {
        leading_shape.iter().product()
    };
    let mut out_shape = leading_shape.to_vec();
    out_shape.push(n_reg);
    let total_elems = arr.len();

    if let Ok(slice) = arr.as_slice() {
        let prep_c = Arc::clone(prep);
        let out_vec = maybe_detach(py, total_elems, || {
            if is_f64 {
                // SAFETY: `is_f64` is true iff `T == f64`.
                let s64 =
                    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const f64, slice.len()) };
                reduce_rectilinear_f64_slice(
                    &prep_c,
                    s64,
                    leading_len,
                    lon_slice,
                    lat_slice,
                    w2d,
                    rkind,
                    fractional,
                    opts,
                )
            } else {
                // SAFETY: `is_f64` is false iff `T == f32`.
                let s32 =
                    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const f32, slice.len()) };
                reduce_rectilinear_f32_slice(
                    &prep_c,
                    s32,
                    leading_len,
                    lon_slice,
                    lat_slice,
                    w2d,
                    rkind,
                    fractional,
                    opts,
                )
            }
        })
        .map_err(PyValueError::new_err)?;
        return PyArray1::from_vec(py, out_vec).reshape(out_shape);
    }

    // Zero-copy parallel strided gather for transposed/sliced arrays (e.g. MODIS (T, Lon, Lat)).
    let view = arr.as_array();
    let strides = view.strides();
    let ndim = shape.len();
    let s_lat = strides[ndim - 2];
    let s_lon = strides[ndim - 1];
    let leading_offsets = compute_leading_offsets(leading_shape, &strides[..ndim - 2]);
    let base_ptr = SendConstPtr(view.as_ptr());
    let prep_c = Arc::clone(prep);

    let out_vec = maybe_detach(py, total_elems, move || -> Result<Vec<f64>, String> {
        let plan = prep_c
            .build_rectilinear_reduction_plan(lon_slice, lat_slice, w2d, fractional, false, opts)
            .map_err(|e| e.to_string())?;
        let spatial_offsets = rectilinear_spatial_offsets(&plan, n_lon, s_lat, s_lon);
        Ok(unsafe {
            reduce_plan_strided(
                &plan,
                base_ptr,
                &leading_offsets,
                &spatial_offsets,
                rkind,
                opts.parallel,
            )
        })
    })
    .map_err(PyValueError::new_err)?;
    PyArray1::from_vec(py, out_vec).reshape(out_shape)
}

#[allow(clippy::too_many_arguments)]
fn dispatch_unstructured_reduce<'py, T: PySampleFloat + numpy::Element>(
    py: Python<'py>,
    prep: &Arc<PreparedRegions>,
    arr: &PyReadonlyArrayDyn<'py, T>,
    lon_slice: &[f64],
    lat_slice: &[f64],
    w1d: Option<&[f64]>,
    rkind: ReductionKind,
    opts: MaskOptions,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let n_cells = lon_slice.len();
    let n_reg = prep.len();
    let shape = arr.shape().to_vec();
    if shape.is_empty() || shape[shape.len() - 1] != n_cells {
        return Err(PyValueError::new_err(format!(
            "data shape {shape:?} must end with ({n_cells},)"
        )));
    }
    let leading_shape = &shape[..shape.len() - 1];
    let leading_len: usize = if leading_shape.is_empty() {
        1
    } else {
        leading_shape.iter().product()
    };
    let mut out_shape = leading_shape.to_vec();
    out_shape.push(n_reg);
    let total_elems = arr.len();

    if let Ok(slice) = arr.as_slice() {
        let prep_c = Arc::clone(prep);
        let out_vec = maybe_detach(py, total_elems.max(n_cells), || -> Result<Vec<f64>, String> {
            let plan = prep_c
                .build_unstructured_reduction_plan(lon_slice, lat_slice, w1d, false, opts)
                .map_err(|e| e.to_string())?;
            T::reduce_plan(&plan, slice, leading_len, rkind, opts.parallel)
                .map_err(|e| e.to_string())
        })
        .map_err(PyValueError::new_err)?;
        return PyArray1::from_vec(py, out_vec).reshape(out_shape);
    }

    let view = arr.as_array();
    let strides = view.strides();
    let ndim = shape.len();
    let s_cell = strides[ndim - 1];
    let leading_offsets = compute_leading_offsets(leading_shape, &strides[..ndim - 1]);
    let base_ptr = SendConstPtr(view.as_ptr());
    let prep_c = Arc::clone(prep);

    let out_vec = maybe_detach(py, total_elems.max(n_cells), move || -> Result<Vec<f64>, String> {
        let plan = prep_c
            .build_unstructured_reduction_plan(lon_slice, lat_slice, w1d, false, opts)
            .map_err(|e| e.to_string())?;
        let spatial_offsets = unstructured_spatial_offsets(&plan, s_cell);
        Ok(unsafe {
            reduce_plan_strided(
                &plan,
                base_ptr,
                &leading_offsets,
                &spatial_offsets,
                rkind,
                opts.parallel,
            )
        })
    })
    .map_err(PyValueError::new_err)?;
    PyArray1::from_vec(py, out_vec).reshape(out_shape)
}

// ---------------------------------------------------------------------------
// Built-in Registry & RMXR Pack Loaders
// ---------------------------------------------------------------------------

#[pyfunction]
fn registry_info(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let reg = RegionRegistry::global()
        .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
    let info = reg.info();
    let dict = PyDict::new(py);
    dict.set_item("dataset_count", info.dataset_count)?;
    dict.set_item("total_regions", info.total_regions)?;
    dict.set_item("embedded_bytes", info.embedded_bytes)?;
    dict.set_item("dataset_ids", reg.dataset_ids())?;
    Ok(dict.unbind())
}

#[pyfunction]
fn list_builtin_datasets() -> PyResult<Vec<String>> {
    let reg = RegionRegistry::global()
        .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
    Ok(reg.dataset_ids().into_iter().map(str::to_string).collect())
}

#[pyfunction]
fn load_builtin_dataset(py: Python<'_>, dataset_id: &str) -> PyResult<(PyPreparedRegions, Py<PyDict>)> {
    let reg = RegionRegistry::global()
        .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
    let ds = reg.get_dataset(dataset_id).ok_or_else(|| {
        PyKeyError::new_err(format!(
            "unknown built-in dataset '{dataset_id}'; available: {:?}",
            reg.dataset_ids()
        ))
    })?;
    let arena = arena_from_encoded_dataset(ds).map_err(PyRuntimeError::new_err)?;
    let prep = PyPreparedRegions::from_arena(arena)?;
    let mut cols: MetadataColumns = HashMap::new();
    let isos: Vec<Option<String>> = ds.regions.iter().map(|r| r.iso_a3.clone()).collect();
    if isos.iter().any(Option::is_some) {
        cols.insert("iso_a3".to_string(), isos);
    }
    let meta = dataset_meta_dict(py, ds, if cols.is_empty() { None } else { Some(&cols) })?;
    Ok((prep, meta))
}

#[pyfunction]
fn list_rmx_pack(path: &str) -> PyResult<Vec<String>> {
    let bytes = fs::read(path)
        .map_err(|err| PyValueError::new_err(format!("failed to read '{path}': {err}")))?;
    let reg = RegionRegistry::from_zstd(&bytes)
        .map_err(|err| PyValueError::new_err(format!("failed to decode RMXR pack '{path}': {err}")))?;
    Ok(reg.dataset_ids().into_iter().map(str::to_string).collect())
}

#[pyfunction]
#[pyo3(signature = (path, dataset_id=None))]
fn load_rmx_pack(
    py: Python<'_>,
    path: &str,
    dataset_id: Option<&str>,
) -> PyResult<(PyPreparedRegions, Py<PyDict>)> {
    let bytes = fs::read(path)
        .map_err(|err| PyValueError::new_err(format!("failed to read '{path}': {err}")))?;
    let reg = RegionRegistry::from_zstd(&bytes)
        .map_err(|err| PyValueError::new_err(format!("failed to decode RMXR pack '{path}': {err}")))?;
    let ids = reg.dataset_ids();
    let target_id = match dataset_id {
        Some(id) => id,
        None => {
            if ids.len() == 1 {
                ids[0]
            } else {
                return Err(PyValueError::new_err(format!(
                    "RMXR pack '{path}' contains {} datasets ({ids:?}); specify dataset_id",
                    ids.len()
                )));
            }
        }
    };
    let ds = reg.get_dataset(target_id).ok_or_else(|| {
        PyKeyError::new_err(format!(
            "dataset '{target_id}' not found in '{path}'; available: {ids:?}"
        ))
    })?;
    let arena = arena_from_encoded_dataset(ds).map_err(PyRuntimeError::new_err)?;
    let prep = PyPreparedRegions::from_arena(arena)?;
    let mut cols: MetadataColumns = HashMap::new();
    let isos: Vec<Option<String>> = ds.regions.iter().map(|r| r.iso_a3.clone()).collect();
    if isos.iter().any(Option::is_some) {
        cols.insert("iso_a3".to_string(), isos);
    }
    let meta = dataset_meta_dict(py, ds, if cols.is_empty() { None } else { Some(&cols) })?;
    Ok((prep, meta))
}

// ---------------------------------------------------------------------------
// Geo Coordinate Transforms (`gcj02_to_wgs84` / `wgs84_to_gcj02`)
// ---------------------------------------------------------------------------

fn transform_coords_py<'py>(
    py: Python<'py>,
    lon: &Bound<'py, PyAny>,
    lat: &Bound<'py, PyAny>,
    f_point: fn(f64, f64) -> (f64, f64),
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    if let (Ok(x), Ok(y)) = (lon.extract::<f64>(), lat.extract::<f64>()) {
        let (ox, oy) = f_point(x, y);
        return Ok((
            ox.into_pyobject(py)?.into_any().unbind(),
            oy.into_pyobject(py)?.into_any().unbind(),
        ));
    }

    let lon_arr = lon.extract::<PyReadonlyArrayDyn<'_, f64>>()?;
    let lat_arr = lat.extract::<PyReadonlyArrayDyn<'_, f64>>()?;
    let shape = lon_arr.shape().to_vec();
    if shape != lat_arr.shape() {
        return Err(PyValueError::new_err(format!(
            "lon shape {shape:?} != lat shape {:?}",
            lat_arr.shape()
        )));
    }
    let n = lon_arr.len();
    let lon_owned;
    let lon_slice = if let Ok(s) = lon_arr.as_slice() {
        s
    } else {
        lon_owned = lon_arr.as_array().iter().copied().collect::<Vec<f64>>();
        lon_owned.as_slice()
    };
    let lat_owned;
    let lat_slice = if let Ok(s) = lat_arr.as_slice() {
        s
    } else {
        lat_owned = lat_arr.as_array().iter().copied().collect::<Vec<f64>>();
        lat_owned.as_slice()
    };

    let (out_lon, out_lat) = maybe_detach(py, n, move || {
        let mut ox = vec![0.0_f64; n];
        let mut oy = vec![0.0_f64; n];
        if n >= PAR_WORK_THRESHOLD {
            ox.par_iter_mut()
                .zip(oy.par_iter_mut())
                .zip(lon_slice.par_iter().zip(lat_slice.par_iter()))
                .for_each(|((dx, dy), (&sx, &sy))| {
                    let (rx, ry) = f_point(sx, sy);
                    *dx = rx;
                    *dy = ry;
                });
        } else {
            for i in 0..n {
                let (rx, ry) = f_point(lon_slice[i], lat_slice[i]);
                ox[i] = rx;
                oy[i] = ry;
            }
        }
        (ox, oy)
    });

    let ax = PyArray1::from_vec(py, out_lon).reshape(shape.clone())?;
    let ay = PyArray1::from_vec(py, out_lat).reshape(shape)?;
    Ok((ax.into_any().unbind(), ay.into_any().unbind()))
}

#[pyfunction]
fn gcj02_to_wgs84<'py>(
    py: Python<'py>,
    lon: &Bound<'py, PyAny>,
    lat: &Bound<'py, PyAny>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    transform_coords_py(py, lon, lat, gcj02_to_wgs84_point)
}

#[pyfunction]
fn wgs84_to_gcj02<'py>(
    py: Python<'py>,
    lon: &Bound<'py, PyAny>,
    lat: &Bound<'py, PyAny>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    transform_coords_py(py, lon, lat, wgs84_to_gcj02_point)
}

#[pyfunction]
fn core_capabilities(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("area_modes", vec!["planar", "spherical"])?;
    dict.set_item("edge_rules", vec!["regionmask", "inclusive", "all_touched"])?;
    dict.set_item("reduction_kinds", vec!["mean", "sum", "count"])?;
    dict.set_item("rayon_threads", rayon::current_num_threads())?;
    let list = PyList::new(py, ["i16", "i32", "bool", "f32", "f64"])?;
    dict.set_item("dtypes", list)?;
    Ok(dict.unbind())
}

#[pyfunction]
fn _validate_coord_pair_stub(
    lon: PyReadonlyArray1<'_, f64>,
    lat: PyReadonlyArray1<'_, f64>,
) -> PyResult<(usize, usize)> {
    Ok((lon.len(), lat.len()))
}

#[pymodule]
fn _regionmaskx_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("PAR_WORK_THRESHOLD", PAR_WORK_THRESHOLD)?;
    m.add_class::<PyPreparedRegions>()?;
    m.add_class::<PySparseMask3D>()?;
    m.add_function(wrap_pyfunction!(registry_info, m)?)?;
    m.add_function(wrap_pyfunction!(core_capabilities, m)?)?;
    m.add_function(wrap_pyfunction!(list_builtin_datasets, m)?)?;
    m.add_function(wrap_pyfunction!(load_builtin_dataset, m)?)?;
    m.add_function(wrap_pyfunction!(list_rmx_pack, m)?)?;
    m.add_function(wrap_pyfunction!(load_rmx_pack, m)?)?;
    m.add_function(wrap_pyfunction!(gcj02_to_wgs84, m)?)?;
    m.add_function(wrap_pyfunction!(wgs84_to_gcj02, m)?)?;
    m.add_function(wrap_pyfunction!(_validate_coord_pair_stub, m)?)?;
    Ok(())
}
