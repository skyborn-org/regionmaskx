//! PyO3 extension module (`regionmaskx._regionmaskx_rs`) exposing the
//! `regionmaskx-core` rasterization engine and `regionmaskx-registry` built-in datasets.

mod geo;
mod ingest;
mod reduce;

use std::collections::HashMap;
use std::fs;
use std::path::Path;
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
    bitpacked_any, bitpacked_count, bitpacked_to_2d_i32, bitpacked_to_u64,
    geometry::{infer_cell_edges, infer_curvilinear_bounds, infer_lat_edges},
    healpix::{healpix_centers as core_healpix_centers, npix as core_healpix_npix},
    pack_bool_3d,
    polygonize::polygonize_2d_mask_to_arena,
    unpack_bitpacked_3d, unpack_bitpacked_region, validate_explicit_1d_bounds,
    validate_min_valid_frac, AreaMode, CoreError, EdgeRule, MaskOptions, PreparedRegions,
    ReductionKind, ReductionPlan, RegionArena, SparseMask3D,
};
use regionmaskx_defc::{
    compile_dataset, EncodedDataset, EncodedRegistryBundle, DEFAULT_QUANT_SCALE,
};
use regionmaskx_registry::RegionRegistry;

use crate::geo::{gcj02_to_wgs84_point, wgs84_to_gcj02_point};
use crate::ingest::{
    arena_from_encoded_dataset, arena_from_geojson, arena_from_py_geometries, arena_from_shapefile,
    arena_from_wkb_list, arena_subset, arena_to_raw_regions, arena_union, disambiguate_arena_keys,
    MetadataColumns,
};
use crate::reduce::{
    compute_leading_offsets, rectilinear_spatial_offsets, reduce_plan_multi_strided,
    reduce_plan_partial_mean_strided, reduce_plan_strided, reduce_rectilinear_f32_slice,
    reduce_rectilinear_f32_slice_mvf, reduce_rectilinear_f64_slice,
    reduce_rectilinear_f64_slice_mvf, reduce_with_sparse_slice, unstructured_spatial_offsets,
    PySampleFloat, SendConstPtr,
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

fn parse_reduction_kind(s: &str, ddof: u8, q: Option<f64>) -> PyResult<ReductionKind> {
    let low = s.trim().to_ascii_lowercase();
    let kind = match low.as_str() {
        "mean" => ReductionKind::Mean,
        "sum" => ReductionKind::Sum,
        "count" => ReductionKind::Count,
        "std" => ReductionKind::Std { ddof },
        "var" => ReductionKind::Var { ddof },
        "min" => ReductionKind::Min,
        "max" => ReductionKind::Max,
        "median" => ReductionKind::Quantile { q: 0.5 },
        "quantile" => {
            let qv = q.ok_or_else(|| {
                PyValueError::new_err("parameter 'q' is required when kind='quantile'")
            })?;
            ReductionKind::Quantile { q: qv }
        }
        _ => {
            if let Some(rest) = low.strip_prefix("std:") {
                let d: u8 = rest.parse().map_err(|_| {
                    PyValueError::new_err(format!("invalid ddof in stat specifier '{s}'"))
                })?;
                ReductionKind::Std { ddof: d }
            } else if let Some(rest) = low.strip_prefix("var:") {
                let d: u8 = rest.parse().map_err(|_| {
                    PyValueError::new_err(format!("invalid ddof in stat specifier '{s}'"))
                })?;
                ReductionKind::Var { ddof: d }
            } else if let Some(rest) = low.strip_prefix("quantile:") {
                let qv: f64 = rest.parse().map_err(|_| {
                    PyValueError::new_err(format!("invalid quantile in stat specifier '{s}'"))
                })?;
                ReductionKind::Quantile { q: qv }
            } else if let Some(rest) = low.strip_prefix('q') {
                let raw: f64 = rest.parse().map_err(|_| {
                    PyValueError::new_err(format!("invalid reduction kind '{s}'"))
                })?;
                let qv = if raw > 1.0 && raw <= 100.0 {
                    raw / 100.0
                } else {
                    raw
                };
                ReductionKind::Quantile { q: qv }
            } else if let Some(rest) = low.strip_prefix('p') {
                let raw: f64 = rest.parse().map_err(|_| {
                    PyValueError::new_err(format!("invalid reduction kind '{s}'"))
                })?;
                ReductionKind::Quantile { q: raw / 100.0 }
            } else {
                return Err(PyValueError::new_err(format!(
                    "invalid reduction kind '{s}'; expected 'mean', 'sum', 'count', 'std', 'var', 'min', 'max', 'median', or 'quantile'"
                )));
            }
        }
    };
    kind.validate().map_err(core_err_to_py)?;
    Ok(kind)
}

fn extract_2d_f64_vec(arr: &PyReadonlyArray2<'_, f64>) -> Vec<f64> {
    if let Some(s) = c_contiguous_slice_2d(arr) {
        s.to_vec()
    } else {
        arr.as_array().iter().copied().collect()
    }
}

type CurvilinearBoundsResult = ((usize, usize), Vec<f64>, Vec<f64>);
type HealpixCentersPair<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);

fn extract_curvilinear_bounds_vecs(
    lon: Option<PyReadonlyArray2<'_, f64>>,
    lat: Option<PyReadonlyArray2<'_, f64>>,
    lon_b: Option<PyReadonlyArray2<'_, f64>>,
    lat_b: Option<PyReadonlyArray2<'_, f64>>,
) -> PyResult<CurvilinearBoundsResult> {
    match (lon_b, lat_b) {
        (Some(lb), Some(pb)) => {
            let bs = lb.shape();
            if bs != pb.shape() {
                return Err(PyValueError::new_err(format!(
                    "curvilinear lon_b shape {bs:?} != lat_b shape {:?}",
                    pb.shape()
                )));
            }
            if bs[0] < 2 || bs[1] < 2 {
                return Err(PyValueError::new_err(format!(
                    "curvilinear bounds shape {bs:?} must be at least (2, 2)"
                )));
            }
            let shape = (bs[0] - 1, bs[1] - 1);
            if let (Some(l), Some(p)) = (lon, lat) {
                let cs = l.shape();
                if cs != p.shape() || (cs[0], cs[1]) != shape {
                    return Err(PyValueError::new_err(format!(
                        "curvilinear bounds shape {bs:?} must equal (n_lat + 1, n_lon + 1) for grid shape ({:?}, {:?})",
                        l.shape(),
                        p.shape()
                    )));
                }
            }
            Ok((shape, extract_2d_f64_vec(&lb), extract_2d_f64_vec(&pb)))
        }
        (None, None) => {
            let (Some(l), Some(p)) = (lon, lat) else {
                return Err(PyValueError::new_err(
                    "either (lon, lat) cell centers or (lon_b, lat_b) cell bounds must be provided",
                ));
            };
            let cs = l.shape();
            if cs != p.shape() {
                return Err(PyValueError::new_err(format!(
                    "curvilinear lon shape {cs:?} != lat shape {:?}",
                    p.shape()
                )));
            }
            let shape = (cs[0], cs[1]);
            let lon_v = extract_2d_f64_vec(&l);
            let lat_v = extract_2d_f64_vec(&p);
            let (lb, pb) =
                infer_curvilinear_bounds(&lon_v, &lat_v, shape).map_err(core_err_to_py)?;
            Ok((shape, lb, pb))
        }
        _ => Err(PyValueError::new_err(
            "both lon_b and lat_b must be provided together",
        )),
    }
}

fn extract_healpix_cell_ids(cell_ids: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<u64>>> {
    let Some(obj) = cell_ids else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, u64>>() {
        return Ok(Some(arr.as_array().iter().copied().collect()));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        let mut out = Vec::with_capacity(arr.len());
        for &v in arr.as_array().iter() {
            if v < 0 {
                return Err(PyValueError::new_err(format!(
                    "HEALPix cell_ids must be non-negative, got {v}"
                )));
            }
            out.push(v as u64);
        }
        return Ok(Some(out));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, u32>>() {
        return Ok(Some(arr.as_array().iter().map(|&v| u64::from(v)).collect()));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        let mut out = Vec::with_capacity(arr.len());
        for &v in arr.as_array().iter() {
            if v < 0 {
                return Err(PyValueError::new_err(format!(
                    "HEALPix cell_ids must be non-negative, got {v}"
                )));
            }
            out.push(v as u64);
        }
        return Ok(Some(out));
    }
    Err(PyValueError::new_err(
        "cell_ids must be a 1D integer NumPy array (uint64/int64/uint32/int32)",
    ))
}

fn healpix_n_cells(nside: u64, cell_ids: Option<&[u64]>) -> PyResult<usize> {
    if let Some(ids) = cell_ids {
        return Ok(ids.len());
    }
    let np = core_healpix_npix(nside).map_err(core_err_to_py)?;
    usize::try_from(np)
        .map_err(|_| PyValueError::new_err(format!("HEALPix npix={np} exceeds addressable memory")))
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

fn extract_weights_rectilinear(
    weights: Option<&Bound<'_, PyAny>>,
    n_lat: usize,
    n_lon: usize,
) -> PyResult<Option<Vec<f64>>> {
    let Some(w_obj) = weights else {
        return Ok(None);
    };
    if let Ok(arr) = w_obj.extract::<PyReadonlyArrayDyn<'_, f64>>() {
        let shape = arr.shape();
        if shape == [n_lat] || shape == [n_lat, n_lon] {
            return Ok(Some(arr.as_array().iter().copied().collect()));
        }
        return Err(PyValueError::new_err(format!(
            "weights shape {shape:?} incompatible with grid ({n_lat}, {n_lon})"
        )));
    }
    if let Ok(arr) = w_obj.extract::<PyReadonlyArrayDyn<'_, f32>>() {
        let shape = arr.shape();
        if shape == [n_lat] || shape == [n_lat, n_lon] {
            return Ok(Some(arr.as_array().iter().map(|&x| x as f64).collect()));
        }
        return Err(PyValueError::new_err(format!(
            "weights shape {shape:?} incompatible with grid ({n_lat}, {n_lon})"
        )));
    }
    Err(PyValueError::new_err(
        "weights must be a float32 or float64 NumPy array",
    ))
}

fn extract_weights_1d(
    weights: Option<&Bound<'_, PyAny>>,
    n_cells: usize,
) -> PyResult<Option<Vec<f64>>> {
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

#[inline]
fn c_contiguous_slice<'a, T: numpy::Element>(
    arr: &'a PyReadonlyArrayDyn<'_, T>,
) -> Option<&'a [T]> {
    if arr.is_c_contiguous() {
        arr.as_slice().ok()
    } else {
        None
    }
}

#[inline]
fn c_contiguous_slice_2d<'a, T: numpy::Element>(
    arr: &'a PyReadonlyArray2<'_, T>,
) -> Option<&'a [T]> {
    if arr.is_c_contiguous() {
        arr.as_slice().ok()
    } else {
        None
    }
}

fn extract_optional_f64_vec(
    obj: Option<&Bound<'_, PyAny>>,
    name: &str,
) -> PyResult<Option<Vec<f64>>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    if let Ok(arr) = val.extract::<PyReadonlyArrayDyn<'_, f64>>() {
        if let Some(s) = c_contiguous_slice(&arr) {
            return Ok(Some(s.to_vec()));
        }
        return Ok(Some(arr.as_array().iter().copied().collect()));
    }
    if let Ok(arr) = val.extract::<PyReadonlyArrayDyn<'_, f32>>() {
        return Ok(Some(arr.as_array().iter().map(|&x| x as f64).collect()));
    }
    Err(PyValueError::new_err(format!(
        "{name} must be a float32 or float64 NumPy array"
    )))
}

fn grid_kind_for_shape(spatial_shape: &[usize]) -> String {
    match spatial_shape.len() {
        1 => "unstructured".to_string(),
        2 => "rectilinear".to_string(),
        _ => "nd".to_string(),
    }
}

fn extract_optional_bounds_1d(
    obj: Option<&Bound<'_, PyAny>>,
    n_cells: usize,
    name: &str,
) -> PyResult<Option<Vec<f64>>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    let (shape, vec): (Vec<usize>, Vec<f64>) = if let Ok(arr) = val.extract::<PyReadonlyArrayDyn<'_, f64>>() {
        let s = arr.shape().to_vec();
        let v = if let Some(sl) = c_contiguous_slice(&arr) {
            sl.to_vec()
        } else {
            arr.as_array().iter().copied().collect()
        };
        (s, v)
    } else if let Ok(arr) = val.extract::<PyReadonlyArrayDyn<'_, f32>>() {
        let s = arr.shape().to_vec();
        let v = arr.as_array().iter().map(|&x| x as f64).collect();
        (s, v)
    } else {
        return Err(PyValueError::new_err(format!(
            "{name} must be a float32 or float64 NumPy array"
        )));
    };

    let valid_shape = if n_cells == 0 {
        shape == [0] || shape == [1] || shape == [0, 2]
    } else {
        (shape.len() == 1 && (shape[0] == n_cells + 1 || shape[0] == n_cells * 2))
            || (shape.len() == 2 && shape[0] == n_cells && shape[1] == 2)
    };
    if !valid_shape {
        return Err(PyValueError::new_err(format!(
            "{name} shape {shape:?} must be ({},), ({},), or ({n_cells}, 2)",
            n_cells + 1,
            n_cells * 2,
        )));
    }
    Ok(Some(vec))
}

fn validate_categorical_shape(
    shape: &[usize],
    grid_shape: &[usize],
) -> PyResult<(Vec<usize>, usize)> {
    let sdim = grid_shape.len();
    if shape.len() < sdim || &shape[shape.len() - sdim..] != grid_shape {
        return Err(PyValueError::new_err(format!(
            "data shape {shape:?} must end with {grid_shape:?}"
        )));
    }
    let leading_shape = shape[..shape.len() - sdim].to_vec();
    let leading_len: usize = if leading_shape.is_empty() {
        1
    } else {
        leading_shape.iter().product()
    };
    Ok((leading_shape, leading_len))
}

type CategoricalI64Payload = (Vec<usize>, usize, Vec<i64>, Option<i64>);

fn extract_categorical_i64(
    data: &Bound<'_, PyAny>,
    grid_shape: &[usize],
    nodata: Option<i64>,
) -> PyResult<CategoricalI64Payload> {
    if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, i64>>() {
        let (lead_s, lead_l) = validate_categorical_shape(arr.shape(), grid_shape)?;
        let vals = if let Some(s) = c_contiguous_slice(&arr) {
            s.to_vec()
        } else {
            arr.as_array().iter().copied().collect()
        };
        return Ok((lead_s, lead_l, vals, nodata));
    }
    if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, i32>>() {
        let (lead_s, lead_l) = validate_categorical_shape(arr.shape(), grid_shape)?;
        let vals = arr.as_array().iter().map(|&v| i64::from(v)).collect();
        return Ok((lead_s, lead_l, vals, nodata));
    }
    if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, i16>>() {
        let (lead_s, lead_l) = validate_categorical_shape(arr.shape(), grid_shape)?;
        let vals = arr.as_array().iter().map(|&v| i64::from(v)).collect();
        return Ok((lead_s, lead_l, vals, nodata));
    }
    if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, i8>>() {
        let (lead_s, lead_l) = validate_categorical_shape(arr.shape(), grid_shape)?;
        let vals = arr.as_array().iter().map(|&v| i64::from(v)).collect();
        return Ok((lead_s, lead_l, vals, nodata));
    }
    if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, u32>>() {
        let (lead_s, lead_l) = validate_categorical_shape(arr.shape(), grid_shape)?;
        let vals = arr.as_array().iter().map(|&v| i64::from(v)).collect();
        return Ok((lead_s, lead_l, vals, nodata));
    }
    if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, u16>>() {
        let (lead_s, lead_l) = validate_categorical_shape(arr.shape(), grid_shape)?;
        let vals = arr.as_array().iter().map(|&v| i64::from(v)).collect();
        return Ok((lead_s, lead_l, vals, nodata));
    }
    if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, u8>>() {
        let (lead_s, lead_l) = validate_categorical_shape(arr.shape(), grid_shape)?;
        let vals = arr.as_array().iter().map(|&v| i64::from(v)).collect();
        return Ok((lead_s, lead_l, vals, nodata));
    }
    if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, u64>>() {
        let (lead_s, lead_l) = validate_categorical_shape(arr.shape(), grid_shape)?;
        let mut vals = Vec::with_capacity(arr.len());
        for &v in arr.as_array().iter() {
            let iv = i64::try_from(v).map_err(|_| {
                PyValueError::new_err(format!("uint64 categorical code {v} exceeds i64::MAX"))
            })?;
            vals.push(iv);
        }
        return Ok((lead_s, lead_l, vals, nodata));
    }
    if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, bool>>() {
        let (lead_s, lead_l) = validate_categorical_shape(arr.shape(), grid_shape)?;
        let vals = arr.as_array().iter().map(|&v| i64::from(u8::from(v))).collect();
        return Ok((lead_s, lead_l, vals, nodata));
    }
    let convert_float = |shape: &[usize], iter: Box<dyn Iterator<Item = f64> + '_>| -> PyResult<CategoricalI64Payload> {
        let (lead_s, lead_l) = validate_categorical_shape(shape, grid_shape)?;
        let sentinel = nodata.unwrap_or(i64::MIN);
        let mut vals = Vec::with_capacity(iter.size_hint().0);
        let mut has_nonfinite = false;
        for x in iter {
            if !x.is_finite() {
                has_nonfinite = true;
                vals.push(sentinel);
            } else {
                let r = x.round();
                if (x - r).abs() > 1e-6 {
                    return Err(PyValueError::new_err(format!(
                        "categorical array contains non-integer value {x}"
                    )));
                }
                if r < (i64::MIN as f64) || r > (i64::MAX as f64) {
                    return Err(PyValueError::new_err(format!(
                        "categorical float value {x} out of i64 range"
                    )));
                }
                let code = r as i64;
                if nodata.is_none() && code == sentinel {
                    return Err(PyValueError::new_err(
                        "categorical float value collides with internal NaN sentinel",
                    ));
                }
                vals.push(code);
            }
        }
        let eff_nodata = if nodata.is_some() || has_nonfinite {
            Some(sentinel)
        } else {
            None
        };
        Ok((lead_s, lead_l, vals, eff_nodata))
    };
    if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, f64>>() {
        return convert_float(arr.shape(), Box::new(arr.as_array().iter().copied()));
    }
    if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, f32>>() {
        return convert_float(
            arr.shape(),
            Box::new(arr.as_array().iter().map(|&x| f64::from(x))),
        );
    }
    Err(PyValueError::new_err(
        "categorical data must be an integer, boolean, or integer-valued float NumPy array",
    ))
}

fn build_nested_dict_list<'py, I>(
    py: Python<'py>,
    iter: &mut I,
    dims: &[usize],
) -> PyResult<Py<PyAny>>
where
    I: Iterator<Item = Py<PyDict>>,
{
    if dims.len() == 1 {
        let mut items: Vec<Py<PyDict>> = Vec::with_capacity(dims[0]);
        for _ in 0..dims[0] {
            items.push(
                iter.next()
                    .ok_or_else(|| PyRuntimeError::new_err("internal value_counts length mismatch"))?,
            );
        }
        let lst = PyList::new(py, items)?;
        return Ok(lst.into_any().unbind());
    }
    let mut rows: Vec<Py<PyAny>> = Vec::with_capacity(dims[0]);
    for _ in 0..dims[0] {
        rows.push(build_nested_dict_list(py, iter, &dims[1..])?);
    }
    let lst = PyList::new(py, rows)?;
    Ok(lst.into_any().unbind())
}

/// Reusable pre-compiled sparse reduction plan for repeated regional reductions.
#[pyclass(name = "ReductionPlan", module = "regionmaskx._regionmaskx_rs", frozen)]
#[derive(Clone)]
pub struct PyReductionPlan {
    inner: Arc<ReductionPlan>,
    grid_kind: String,
    grid_shape: Vec<usize>,
}

#[pymethods]
impl PyReductionPlan {
    #[classmethod]
    #[pyo3(signature = (mask, spatial_shape, region_numbers, fill_value=-1, lat=None, weights=None, cos_lat=false))]
    #[allow(clippy::too_many_arguments)]
    fn from_dense_mask_i32(
        _cls: &Bound<'_, pyo3::types::PyType>,
        py: Python<'_>,
        mask: PyReadonlyArrayDyn<'_, i32>,
        spatial_shape: Vec<usize>,
        region_numbers: Vec<i32>,
        fill_value: i32,
        lat: Option<&Bound<'_, PyAny>>,
        weights: Option<&Bound<'_, PyAny>>,
        cos_lat: bool,
    ) -> PyResult<Self> {
        let lat_vec = extract_optional_f64_vec(lat, "lat")?;
        let w_vec = extract_optional_f64_vec(weights, "weights")?;
        let mask_owned;
        let mask_slice = if let Some(s) = c_contiguous_slice(&mask) {
            s
        } else {
            mask_owned = mask.as_array().iter().copied().collect::<Vec<i32>>();
            mask_owned.as_slice()
        };
        let n_cells = mask_slice.len();
        let shape_c = spatial_shape.clone();
        let plan = maybe_detach(py, n_cells, move || {
            ReductionPlan::from_dense_mask_i32(
                mask_slice,
                &shape_c,
                &region_numbers,
                fill_value,
                lat_vec.as_deref(),
                w_vec.as_deref(),
                cos_lat,
            )
        })
        .map_err(core_err_to_py)?;
        let grid_kind = grid_kind_for_shape(&spatial_shape);
        Ok(Self {
            inner: Arc::new(plan),
            grid_kind,
            grid_shape: spatial_shape,
        })
    }

    #[classmethod]
    #[pyo3(signature = (mask, spatial_shape, lat=None, weights=None, cos_lat=false))]
    #[allow(clippy::too_many_arguments)]
    fn from_dense_mask_3d_bool(
        _cls: &Bound<'_, pyo3::types::PyType>,
        py: Python<'_>,
        mask: PyReadonlyArrayDyn<'_, bool>,
        spatial_shape: Vec<usize>,
        lat: Option<&Bound<'_, PyAny>>,
        weights: Option<&Bound<'_, PyAny>>,
        cos_lat: bool,
    ) -> PyResult<Self> {
        if mask.ndim() < 2 {
            return Err(PyValueError::new_err(
                "3D boolean mask must have at least 2 dimensions (n_regions, ...)",
            ));
        }
        let n_regions = mask.shape()[0];
        let lat_vec = extract_optional_f64_vec(lat, "lat")?;
        let w_vec = extract_optional_f64_vec(weights, "weights")?;
        let mask_owned: Vec<u8>;
        let mask_slice: &[u8] = if let Some(s) = c_contiguous_slice(&mask) {
            if std::mem::size_of::<bool>() == 1 {
                // SAFETY: `bool` has size 1 and values 0 or 1, matching &[u8] layout.
                unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), s.len()) }
            } else {
                mask_owned = s.iter().map(|&b| u8::from(b)).collect();
                mask_owned.as_slice()
            }
        } else {
            mask_owned = mask.as_array().iter().map(|&b| u8::from(b)).collect();
            mask_owned.as_slice()
        };
        let total = mask_slice.len();
        let shape_c = spatial_shape.clone();
        let plan = maybe_detach(py, total, move || {
            ReductionPlan::from_dense_mask_3d_bool(
                mask_slice,
                n_regions,
                &shape_c,
                lat_vec.as_deref(),
                w_vec.as_deref(),
                cos_lat,
            )
        })
        .map_err(core_err_to_py)?;
        let grid_kind = grid_kind_for_shape(&spatial_shape);
        Ok(Self {
            inner: Arc::new(plan),
            grid_kind,
            grid_shape: spatial_shape,
        })
    }

    #[classmethod]
    #[pyo3(signature = (mask, spatial_shape, lat=None, weights=None, cos_lat=false))]
    #[allow(clippy::too_many_arguments)]
    fn from_dense_mask_3d_f64(
        _cls: &Bound<'_, pyo3::types::PyType>,
        py: Python<'_>,
        mask: PyReadonlyArrayDyn<'_, f64>,
        spatial_shape: Vec<usize>,
        lat: Option<&Bound<'_, PyAny>>,
        weights: Option<&Bound<'_, PyAny>>,
        cos_lat: bool,
    ) -> PyResult<Self> {
        if mask.ndim() < 2 {
            return Err(PyValueError::new_err(
                "3D fractional mask must have at least 2 dimensions (n_regions, ...)",
            ));
        }
        let n_regions = mask.shape()[0];
        let lat_vec = extract_optional_f64_vec(lat, "lat")?;
        let w_vec = extract_optional_f64_vec(weights, "weights")?;
        let mask_owned;
        let mask_slice = if let Some(s) = c_contiguous_slice(&mask) {
            s
        } else {
            mask_owned = mask.as_array().iter().copied().collect::<Vec<f64>>();
            mask_owned.as_slice()
        };
        let total = mask_slice.len();
        let shape_c = spatial_shape.clone();
        let plan = maybe_detach(py, total, move || {
            ReductionPlan::from_dense_mask_3d_f64(
                mask_slice,
                n_regions,
                &shape_c,
                lat_vec.as_deref(),
                w_vec.as_deref(),
                cos_lat,
            )
        })
        .map_err(core_err_to_py)?;
        let grid_kind = grid_kind_for_shape(&spatial_shape);
        Ok(Self {
            inner: Arc::new(plan),
            grid_kind,
            grid_shape: spatial_shape,
        })
    }

    #[getter]
    fn n_regions(&self) -> usize {
        self.inner.n_regions
    }

    #[getter]
    fn n_cells(&self) -> usize {
        self.inner.n_cells
    }

    #[getter]
    fn nnz(&self) -> usize {
        self.inner.nnz()
    }

    #[getter]
    fn grid_kind(&self) -> &str {
        &self.grid_kind
    }

    #[getter]
    fn grid_shape(&self) -> Vec<usize> {
        self.grid_shape.clone()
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
    fn weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.weights)
    }

    #[getter]
    fn region_total_weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let totals = self.inner.region_total_weights();
        PyArray1::from_vec(py, totals)
    }

    #[pyo3(signature = (data, kind="mean", ddof=0, q=None, min_valid_frac=None, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn reduce<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
        kind: &str,
        ddof: u8,
        q: Option<f64>,
        min_valid_frac: Option<f64>,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let rkind = parse_reduction_kind(kind, ddof, q)?;
        let mvf = validate_min_valid_frac(min_valid_frac).map_err(core_err_to_py)?;
        if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, f64>>() {
            return dispatch_plan_reduce(
                py,
                &self.inner,
                &self.grid_shape,
                &arr,
                Some(rkind),
                mvf,
                parallel,
            );
        }
        if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, f32>>() {
            return dispatch_plan_reduce(
                py,
                &self.inner,
                &self.grid_shape,
                &arr,
                Some(rkind),
                mvf,
                parallel,
            );
        }
        Err(PyValueError::new_err(
            "data must be a float32 or float64 NumPy array",
        ))
    }

    #[pyo3(signature = (data, kinds, ddof=0, min_valid_frac=None, parallel=true))]
    fn reduce_multi<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
        kinds: Vec<String>,
        ddof: u8,
        min_valid_frac: Option<f64>,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        if kinds.is_empty() {
            return Err(PyValueError::new_err(
                "kinds must contain at least one statistic name",
            ));
        }
        let mut rkinds = Vec::with_capacity(kinds.len());
        for k in &kinds {
            rkinds.push(parse_reduction_kind(k, ddof, None)?);
        }
        let mvf = validate_min_valid_frac(min_valid_frac).map_err(core_err_to_py)?;
        if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, f64>>() {
            return dispatch_plan_reduce_multi(
                py,
                &self.inner,
                &self.grid_shape,
                &arr,
                &rkinds,
                mvf,
                parallel,
            );
        }
        if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, f32>>() {
            return dispatch_plan_reduce_multi(
                py,
                &self.inner,
                &self.grid_shape,
                &arr,
                &rkinds,
                mvf,
                parallel,
            );
        }
        Err(PyValueError::new_err(
            "data must be a float32 or float64 NumPy array",
        ))
    }

    #[pyo3(signature = (data, parallel=true))]
    fn partial_mean<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, f64>>() {
            return dispatch_plan_reduce(
                py,
                &self.inner,
                &self.grid_shape,
                &arr,
                None,
                None,
                parallel,
            );
        }
        if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, f32>>() {
            return dispatch_plan_reduce(
                py,
                &self.inner,
                &self.grid_shape,
                &arr,
                None,
                None,
                parallel,
            );
        }
        Err(PyValueError::new_err(
            "data must be a float32 or float64 NumPy array",
        ))
    }

    fn slice_rectilinear(
        &self,
        row_start: usize,
        row_end: usize,
        col_start: usize,
        col_end: usize,
    ) -> PyResult<Self> {
        if (self.grid_kind != "rectilinear" && self.grid_kind != "curvilinear")
            || self.grid_shape.len() != 2
        {
            return Err(PyValueError::new_err(
                "slice_rectilinear is only supported on 2D rectilinear or curvilinear ReductionPlan instances",
            ));
        }
        let n_lat = self.grid_shape[0];
        let n_lon = self.grid_shape[1];
        if row_start > row_end || row_end > n_lat || col_start > col_end || col_end > n_lon {
            return Err(PyValueError::new_err(format!(
                "slice ({row_start}..{row_end}, {col_start}..{col_end}) out of bounds for grid ({n_lat}, {n_lon})"
            )));
        }
        let sub_lat = row_end - row_start;
        let sub_lon = col_end - col_start;
        let n_reg = self.inner.n_regions;
        let mut indptr = Vec::with_capacity(n_reg + 1);
        let mut cell_indices = Vec::new();
        let mut weights = Vec::new();
        indptr.push(0);
        for r in 0..n_reg {
            let s = self.inner.indptr[r];
            let e = self.inner.indptr[r + 1];
            for k in s..e {
                let cell = self.inner.cell_indices[k] as usize;
                let lat_i = cell / n_lon;
                let lon_i = cell % n_lon;
                if lat_i >= row_start && lat_i < row_end && lon_i >= col_start && lon_i < col_end {
                    let sub_cell = ((lat_i - row_start) * sub_lon + (lon_i - col_start)) as u32;
                    cell_indices.push(sub_cell);
                    weights.push(self.inner.weights[k]);
                }
            }
            indptr.push(cell_indices.len());
        }
        let pl = Arc::clone(&self.inner);
        let grid_shape = self.grid_shape.clone();
        Ok(Self {
            inner: Arc::new(ReductionPlan {
                n_regions: n_reg,
                n_cells: sub_lat * sub_lon,
                indptr,
                cell_indices,
                weights,
            }),
            grid_kind: self.grid_kind.clone(),
            grid_shape: {
                let _ = (pl, grid_shape);
                vec![sub_lat, sub_lon]
            },
        })
    }

    #[pyo3(signature = (data, nodata=None, normalize=false, min_valid_frac=None, parallel=true))]
    fn value_counts<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
        nodata: Option<i64>,
        normalize: bool,
        min_valid_frac: Option<f64>,
        parallel: bool,
    ) -> PyResult<Py<PyAny>> {
        let mvf = validate_min_valid_frac(min_valid_frac).map_err(core_err_to_py)?;
        let (leading_shape, leading_len, vals, eff_nodata) =
            extract_categorical_i64(data, &self.grid_shape, nodata)?;
        let n_reg = self.inner.n_regions;
        let total = vals.len();
        let pl = Arc::clone(&self.inner);
        let counts = maybe_detach(py, total, move || {
            pl.reduce_value_counts_i64(&vals, leading_len, eff_nodata, mvf, parallel)
        })
        .map_err(core_err_to_py)?;

        let mut dicts: Vec<Py<PyDict>> = Vec::with_capacity(counts.len());
        for entries in counts {
            let d = PyDict::new(py);
            if normalize && !entries.is_empty() {
                let tot: f64 = entries.iter().map(|&(_, w)| w).sum();
                let inv = if tot > 0.0 { 1.0 / tot } else { 0.0 };
                for (code, w) in entries {
                    d.set_item(code, w * inv)?;
                }
            } else {
                for (code, w) in entries {
                    d.set_item(code, w)?;
                }
            }
            dicts.push(d.unbind());
        }
        let mut dims = leading_shape;
        dims.push(n_reg);
        let mut iter = dicts.into_iter();
        build_nested_dict_list(py, &mut iter, &dims)
    }

    #[pyo3(signature = (data, nodata=None, min_valid_frac=None, parallel=true))]
    fn majority<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
        nodata: Option<i64>,
        min_valid_frac: Option<f64>,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let mvf = validate_min_valid_frac(min_valid_frac).map_err(core_err_to_py)?;
        let (leading_shape, leading_len, vals, eff_nodata) =
            extract_categorical_i64(data, &self.grid_shape, nodata)?;
        let mut out_shape = leading_shape;
        out_shape.push(self.inner.n_regions);
        let total = vals.len();
        let pl = Arc::clone(&self.inner);
        let out_vec = maybe_detach(py, total, move || {
            pl.reduce_majority_i64(&vals, leading_len, eff_nodata, mvf, parallel)
        })
        .map_err(core_err_to_py)?;
        PyArray1::from_vec(py, out_vec).reshape(out_shape)
    }
}

fn dispatch_plan_reduce<'py, T: PySampleFloat + numpy::Element>(
    py: Python<'py>,
    plan: &Arc<ReductionPlan>,
    grid_shape: &[usize],
    arr: &PyReadonlyArrayDyn<'py, T>,
    rkind: Option<ReductionKind>,
    min_valid_frac: Option<f64>,
    parallel: bool,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let shape = arr.shape().to_vec();
    let sdim = grid_shape.len();
    if shape.len() < sdim || &shape[shape.len() - sdim..] != grid_shape {
        return Err(PyValueError::new_err(format!(
            "data shape {shape:?} must end with {grid_shape:?}"
        )));
    }
    let leading_shape = &shape[..shape.len() - sdim];
    let leading_len: usize = if leading_shape.is_empty() {
        1
    } else {
        leading_shape.iter().product()
    };
    let mut out_shape = leading_shape.to_vec();
    if rkind.is_none() {
        out_shape.push(2);
    }
    out_shape.push(plan.n_regions);
    let total_elems = arr.len();

    if let Some(slice) = c_contiguous_slice(arr) {
        let pl = Arc::clone(plan);
        let out_vec = maybe_detach(py, total_elems, move || match rkind {
            Some(k) => T::reduce_plan(&pl, slice, leading_len, k, min_valid_frac, parallel),
            None => T::reduce_plan_partial_mean(&pl, slice, leading_len, parallel),
        })
        .map_err(core_err_to_py)?;
        return PyArray1::from_vec(py, out_vec).reshape(out_shape);
    }

    let view = arr.as_array();
    let strides = view.strides();
    let ndim = shape.len();
    let leading_offsets = compute_leading_offsets(leading_shape, &strides[..ndim - sdim]);
    let spatial_offsets = if sdim == 2 {
        rectilinear_spatial_offsets(plan, grid_shape[1], strides[ndim - 2], strides[ndim - 1])
    } else {
        unstructured_spatial_offsets(plan, strides[ndim - 1])
    };
    let base_ptr = SendConstPtr(view.as_ptr());
    let pl = Arc::clone(plan);

    let out_vec = maybe_detach(py, total_elems, move || match rkind {
        Some(k) => unsafe {
            reduce_plan_strided(
                &pl,
                base_ptr,
                &leading_offsets,
                &spatial_offsets,
                k,
                min_valid_frac,
                parallel,
            )
        },
        None => unsafe {
            reduce_plan_partial_mean_strided(
                &pl,
                base_ptr,
                &leading_offsets,
                &spatial_offsets,
                parallel,
            )
        },
    });
    PyArray1::from_vec(py, out_vec).reshape(out_shape)
}

fn dispatch_plan_reduce_multi<'py, T: PySampleFloat + numpy::Element>(
    py: Python<'py>,
    plan: &Arc<ReductionPlan>,
    grid_shape: &[usize],
    arr: &PyReadonlyArrayDyn<'py, T>,
    rkinds: &[ReductionKind],
    min_valid_frac: Option<f64>,
    parallel: bool,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let shape = arr.shape().to_vec();
    let sdim = grid_shape.len();
    if shape.len() < sdim || &shape[shape.len() - sdim..] != grid_shape {
        return Err(PyValueError::new_err(format!(
            "data shape {shape:?} must end with {grid_shape:?}"
        )));
    }
    let leading_shape = &shape[..shape.len() - sdim];
    let leading_len: usize = if leading_shape.is_empty() {
        1
    } else {
        leading_shape.iter().product()
    };
    let mut out_shape = Vec::with_capacity(1 + leading_shape.len() + 1);
    out_shape.push(rkinds.len());
    out_shape.extend_from_slice(leading_shape);
    out_shape.push(plan.n_regions);
    let total_elems = arr.len();

    if let Some(slice) = c_contiguous_slice(arr) {
        let pl = Arc::clone(plan);
        let kinds_owned = rkinds.to_vec();
        let out_vec = maybe_detach(py, total_elems, move || {
            T::reduce_plan_multi(&pl, slice, leading_len, &kinds_owned, min_valid_frac, parallel)
        })
        .map_err(core_err_to_py)?;
        return PyArray1::from_vec(py, out_vec).reshape(out_shape);
    }

    let view = arr.as_array();
    let strides = view.strides();
    let ndim = shape.len();
    let leading_offsets = compute_leading_offsets(leading_shape, &strides[..ndim - sdim]);
    let spatial_offsets = if sdim == 2 {
        rectilinear_spatial_offsets(plan, grid_shape[1], strides[ndim - 2], strides[ndim - 1])
    } else {
        unstructured_spatial_offsets(plan, strides[ndim - 1])
    };
    let base_ptr = SendConstPtr(view.as_ptr());
    let pl = Arc::clone(plan);
    let kinds_owned = rkinds.to_vec();

    let out_vec = maybe_detach(py, total_elems, move || unsafe {
        reduce_plan_multi_strided(
            &pl,
            base_ptr,
            &leading_offsets,
            &spatial_offsets,
            &kinds_owned,
            min_valid_frac,
            parallel,
        )
    });
    PyArray1::from_vec(py, out_vec).reshape(out_shape)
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

    #[pyo3(signature = (data, weights=None, kind="mean", ddof=0, q=None, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn reduce<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
        weights: Option<&Bound<'py, PyAny>>,
        kind: &str,
        ddof: u8,
        q: Option<f64>,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let rkind = parse_reduction_kind(kind, ddof, q)?;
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

    if let Some(slice) = c_contiguous_slice(arr) {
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
                None,
                parallel,
            )
        })
    })
    .map_err(PyValueError::new_err)?;
    PyArray1::from_vec(py, out_vec).reshape(out_shape)
}

/// Pre-indexed pure-Rust region collection backed by `Arc<PreparedRegions>`.
#[pyclass(
    name = "PreparedRegions",
    module = "regionmaskx._regionmaskx_rs",
    frozen
)]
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
        let rec = arena.regions.get(region_idx).ok_or_else(|| {
            PyKeyError::new_err(format!("region index {region_idx} out of range"))
        })?;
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
        if names.len() != numbers.len()
            || abbrevs.len() != numbers.len()
            || iso.len() != numbers.len()
        {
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
        let (arena, cols) = arena_from_geojson(
            geojson_str,
            number_col,
            name_col,
            abbrev_col,
            iso_col,
            gcj02,
        )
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

    #[classmethod]
    #[pyo3(signature = (mask, lon, lat, lon_b=None, lat_b=None, fill_value=-1, simplify_tol=None))]
    #[allow(clippy::too_many_arguments)]
    fn from_mask_2d(
        _cls: &Bound<'_, pyo3::types::PyType>,
        py: Python<'_>,
        mask: PyReadonlyArray2<'_, i32>,
        lon: PyReadonlyArray1<'_, f64>,
        lat: PyReadonlyArray1<'_, f64>,
        lon_b: Option<&Bound<'_, PyAny>>,
        lat_b: Option<&Bound<'_, PyAny>>,
        fill_value: i32,
        simplify_tol: Option<f64>,
    ) -> PyResult<(Vec<i32>, Self)> {
        let shape = mask.shape();
        let (n_lat, n_lon) = (shape[0], shape[1]);
        if lat.len() != n_lat || lon.len() != n_lon {
            return Err(PyValueError::new_err(format!(
                "mask shape ({n_lat}, {n_lon}) does not match (len(lat)={}, len(lon)={})",
                lat.len(),
                lon.len(),
            )));
        }
        let lon_vec: Vec<f64> = lon.as_array().iter().copied().collect();
        let lat_vec: Vec<f64> = lat.as_array().iter().copied().collect();
        let lb_vec = extract_optional_bounds_1d(lon_b, n_lon, "lon_b")?;
        let pb_vec = extract_optional_bounds_1d(lat_b, n_lat, "lat_b")?;
        let lon_edges = if let Some(lb) = lb_vec {
            validate_explicit_1d_bounds(&lb, n_lon, false).map_err(core_err_to_py)?
        } else {
            infer_cell_edges(&lon_vec, None).map_err(core_err_to_py)?
        };
        let lat_edges = if let Some(pb) = pb_vec {
            validate_explicit_1d_bounds(&pb, n_lat, true).map_err(core_err_to_py)?
        } else {
            infer_lat_edges(&lat_vec).map_err(core_err_to_py)?
        };
        let mask_vec: Vec<i32> = if let Some(s) = c_contiguous_slice_2d(&mask) {
            s.to_vec()
        } else {
            mask.as_array().iter().copied().collect()
        };
        let total = mask_vec.len();
        let (labels, arena) = maybe_detach(py, total, move || {
            polygonize_2d_mask_to_arena(
                &mask_vec,
                (n_lat, n_lon),
                &lon_edges,
                &lat_edges,
                fill_value,
                simplify_tol,
            )
        })
        .map_err(core_err_to_py)?;
        let prep = Self::from_arena(arena)?;
        Ok((labels, prep))
    }

    // -----------------------------------------------------------------------
    // 1D Rectilinear masking
    // -----------------------------------------------------------------------

    #[pyo3(signature = (lon, lat, map_numbers=true, fill_value=-1, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, min_frac=None))]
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
        min_frac: Option<f64>,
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
        let out = unsafe { PyArray2::<i16>::new(py, [n_lat, n_lon], false) };
        let dst_ptr = SendMutPtr(out.data());
        let prep = Arc::clone(&self.inner);
        let numbers = Arc::clone(&self.cached_numbers);

        maybe_detach(py, n_cells, move || -> Result<(), String> {
            let raw = match min_frac {
                Some(mf) => prep.mask_rectilinear_i32_min_frac(lon_slice, lat_slice, mf, opts),
                None => prep.mask_rectilinear_i32(lon_slice, lat_slice, opts),
            }
            .map_err(|e| e.to_string())?;
            let dst = unsafe { dst_ptr.as_mut_slice(n_cells) };
            map_indices_to_i16(&raw, &numbers, map_numbers, fill_value, dst, opts.parallel)
        })
        .map_err(PyValueError::new_err)?;

        Ok(out)
    }

    #[pyo3(signature = (lon, lat, map_numbers=true, fill_value=-1, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, min_frac=None))]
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
        min_frac: Option<f64>,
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
            let mut v = match min_frac {
                Some(mf) => prep.mask_rectilinear_i32_min_frac(lon_slice, lat_slice, mf, opts)?,
                None => prep.mask_rectilinear_i32(lon_slice, lat_slice, opts)?,
            };
            map_indices_to_i32_inplace(&mut v, &numbers, map_numbers, fill_value, opts.parallel);
            Ok::<Vec<i32>, CoreError>(v)
        })
        .map_err(core_err_to_py)?;

        PyArray1::from_vec(py, raw).reshape([n_lat, n_lon])
    }

    #[pyo3(signature = (lon, lat, map_numbers=true, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, min_frac=None))]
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
        min_frac: Option<f64>,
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
        let out = unsafe { PyArray2::<f64>::new(py, [n_lat, n_lon], false) };
        let dst_ptr = SendMutPtr(out.data());
        let prep = Arc::clone(&self.inner);
        let numbers = Arc::clone(&self.cached_numbers);

        maybe_detach(py, n_cells, move || -> Result<(), CoreError> {
            let raw = match min_frac {
                Some(mf) => prep.mask_rectilinear_i32_min_frac(lon_slice, lat_slice, mf, opts)?,
                None => prep.mask_rectilinear_i32(lon_slice, lat_slice, opts)?,
            };
            let dst = unsafe { dst_ptr.as_mut_slice(n_cells) };
            map_indices_to_f64(&raw, &numbers, map_numbers, dst, opts.parallel);
            Ok(())
        })
        .map_err(core_err_to_py)?;

        Ok(out)
    }

    #[pyo3(signature = (lon, lat, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, min_frac=None))]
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
        min_frac: Option<f64>,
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
        let out = unsafe { PyArray3::<bool>::new(py, [n_reg, n_lat, n_lon], false) };
        let dst_ptr = SendMutPtr(out.data() as *mut u8);
        let prep = Arc::clone(&self.inner);

        maybe_detach(py, total, move || {
            let dst = unsafe { dst_ptr.as_mut_slice(total) };
            match min_frac {
                Some(mf) => {
                    prep.mask_rectilinear_3d_bool_min_frac_into(lon_slice, lat_slice, mf, opts, dst)
                }
                None => prep.mask_rectilinear_3d_bool_into(lon_slice, lat_slice, opts, dst),
            }
        })
        .map_err(core_err_to_py)?;

        Ok(out)
    }

    #[pyo3(signature = (lon, lat, area_mode="spherical", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, lon_b=None, lat_b=None))]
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
        lon_b: Option<&Bound<'py, PyAny>>,
        lat_b: Option<&Bound<'py, PyAny>>,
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
        let lb_vec = extract_optional_bounds_1d(lon_b, n_lon, "lon_b")?;
        let pb_vec = extract_optional_bounds_1d(lat_b, n_lat, "lat_b")?;
        let total = n_reg * n_lat * n_lon;
        let prep = Arc::clone(&self.inner);

        let raw = maybe_detach(py, total, move || {
            if lb_vec.is_some() || pb_vec.is_some() {
                prep.mask_rectilinear_3d_frac_with_bounds(
                    lon_slice,
                    lat_slice,
                    lb_vec.as_deref(),
                    pb_vec.as_deref(),
                    opts,
                )
            } else {
                prep.mask_rectilinear_3d_frac(lon_slice, lat_slice, opts)
            }
        })
        .map_err(core_err_to_py)?;

        PyArray1::from_vec(py, raw).reshape([n_reg, n_lat, n_lon])
    }

    #[pyo3(signature = (lon, lat, fractional=false, area_mode="spherical", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, min_frac=None, lon_b=None, lat_b=None))]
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
        min_frac: Option<f64>,
        lon_b: Option<&Bound<'_, PyAny>>,
        lat_b: Option<&Bound<'_, PyAny>>,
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
        let lb_vec = extract_optional_bounds_1d(lon_b, lon_slice.len(), "lon_b")?;
        let pb_vec = extract_optional_bounds_1d(lat_b, lat_slice.len(), "lat_b")?;
        let work = self.inner.len().max(1) * lon_slice.len() * lat_slice.len();
        let prep = Arc::clone(&self.inner);
        let sparse = maybe_detach(py, work, move || match min_frac {
            Some(mf) if !fractional => {
                prep.mask_rectilinear_3d_sparse_min_frac(lon_slice, lat_slice, mf, opts)
            }
            _ if lb_vec.is_some() || pb_vec.is_some() => prep
                .mask_rectilinear_3d_sparse_with_bounds(
                    lon_slice,
                    lat_slice,
                    lb_vec.as_deref(),
                    pb_vec.as_deref(),
                    fractional,
                    opts,
                ),
            _ => prep.mask_rectilinear_3d_sparse(lon_slice, lat_slice, fractional, opts),
        })
        .map_err(core_err_to_py)?;
        Ok(PySparseMask3D {
            inner: Arc::new(sparse),
        })
    }

    #[pyo3(signature = (lon, lat, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, min_frac=None))]
    #[allow(clippy::too_many_arguments)]
    fn mask_rectilinear_3d_bool_active<'py>(
        &self,
        py: Python<'py>,
        lon: PyReadonlyArray1<'py, f64>,
        lat: PyReadonlyArray1<'py, f64>,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
        min_frac: Option<f64>,
    ) -> PyResult<(Vec<usize>, Bound<'py, PyArray3<bool>>)> {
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
        let work = self.inner.len().max(1) * n_lat * n_lon;
        let prep = Arc::clone(&self.inner);
        let active_indices = maybe_detach(py, work, || match min_frac {
            Some(mf) => prep.active_rectilinear_min_frac_regions(lon_slice, lat_slice, mf, opts),
            None => prep.active_rectilinear_regions(lon_slice, lat_slice, opts),
        })
        .map_err(core_err_to_py)?;
        let n_active = active_indices.len();
        let total = n_active * n_lat * n_lon;
        let out = unsafe { PyArray3::<bool>::new(py, [n_active, n_lat, n_lon], false) };
        if total > 0 {
            let dst_ptr = SendMutPtr(out.data() as *mut u8);
            let active_slice = active_indices.as_slice();
            maybe_detach(py, total, move || {
                let dst = unsafe { dst_ptr.as_mut_slice(total) };
                match min_frac {
                    Some(mf) => prep.mask_rectilinear_3d_bool_min_frac_subset_into(
                        lon_slice,
                        lat_slice,
                        mf,
                        opts,
                        active_slice,
                        dst,
                    ),
                    None => prep.mask_rectilinear_3d_bool_subset_into(
                        lon_slice,
                        lat_slice,
                        opts,
                        active_slice,
                        dst,
                    ),
                }
            })
            .map_err(core_err_to_py)?;
        }
        Ok((active_indices, out))
    }

    #[pyo3(signature = (lon, lat, area_mode="spherical", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, lon_b=None, lat_b=None))]
    #[allow(clippy::too_many_arguments)]
    fn mask_rectilinear_3d_frac_active<'py>(
        &self,
        py: Python<'py>,
        lon: PyReadonlyArray1<'py, f64>,
        lat: PyReadonlyArray1<'py, f64>,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
        lon_b: Option<&Bound<'py, PyAny>>,
        lat_b: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Vec<usize>, Bound<'py, PyArray3<f32>>)> {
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
        let lb_vec = extract_optional_bounds_1d(lon_b, n_lon, "lon_b")?;
        let pb_vec = extract_optional_bounds_1d(lat_b, n_lat, "lat_b")?;
        let has_bounds = lb_vec.is_some() || pb_vec.is_some();
        let lb_ref = lb_vec.as_deref();
        let pb_ref = pb_vec.as_deref();
        let work = self.inner.len().max(1) * n_lat * n_lon;
        let prep = Arc::clone(&self.inner);
        let active_indices = maybe_detach(py, work, || {
            if has_bounds {
                prep.active_rectilinear_frac_regions_with_bounds(
                    lon_slice, lat_slice, lb_ref, pb_ref, opts,
                )
            } else {
                prep.active_rectilinear_frac_regions(lon_slice, lat_slice, opts)
            }
        })
        .map_err(core_err_to_py)?;
        let n_active = active_indices.len();
        let total = n_active * n_lat * n_lon;
        let out = unsafe { PyArray3::<f32>::new(py, [n_active, n_lat, n_lon], false) };
        if total > 0 {
            let dst_ptr = SendMutPtr(out.data());
            let active_slice = active_indices.as_slice();
            maybe_detach(py, total, move || {
                let dst = unsafe { dst_ptr.as_mut_slice(total) };
                if has_bounds {
                    prep.mask_rectilinear_3d_frac_subset_into_with_bounds(
                        lon_slice,
                        lat_slice,
                        lb_ref,
                        pb_ref,
                        opts,
                        active_slice,
                        dst,
                    )
                } else {
                    prep.mask_rectilinear_3d_frac_subset_into(
                        lon_slice,
                        lat_slice,
                        opts,
                        active_slice,
                        dst,
                    )
                }
            })
            .map_err(core_err_to_py)?;
        }
        Ok((active_indices, out))
    }

    #[pyo3(signature = (lon, lat, area_mode="spherical", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, lon_b=None, lat_b=None))]
    #[allow(clippy::too_many_arguments)]
    fn mask_rectilinear_3d_frac_f64<'py>(
        &self,
        py: Python<'py>,
        lon: PyReadonlyArray1<'py, f64>,
        lat: PyReadonlyArray1<'py, f64>,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
        lon_b: Option<&Bound<'py, PyAny>>,
        lat_b: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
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
        let lb_vec = extract_optional_bounds_1d(lon_b, n_lon, "lon_b")?;
        let pb_vec = extract_optional_bounds_1d(lat_b, n_lat, "lat_b")?;
        let total = n_reg * n_lat * n_lon;
        let out = unsafe { PyArray3::<f64>::new(py, [n_reg, n_lat, n_lon], false) };
        let dst_ptr = SendMutPtr(out.data());
        let prep = Arc::clone(&self.inner);

        maybe_detach(py, total, move || {
            let dst = unsafe { dst_ptr.as_mut_slice(total) };
            if lb_vec.is_some() || pb_vec.is_some() {
                prep.mask_rectilinear_3d_frac_f64_into_with_bounds(
                    lon_slice,
                    lat_slice,
                    lb_vec.as_deref(),
                    pb_vec.as_deref(),
                    opts,
                    dst,
                )
            } else {
                prep.mask_rectilinear_3d_frac_f64_into(lon_slice, lat_slice, opts, dst)
            }
        })
        .map_err(core_err_to_py)?;

        Ok(out)
    }

    #[pyo3(signature = (lon, lat, area_mode="spherical", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, lon_b=None, lat_b=None))]
    #[allow(clippy::too_many_arguments)]
    fn mask_rectilinear_3d_frac_f64_active<'py>(
        &self,
        py: Python<'py>,
        lon: PyReadonlyArray1<'py, f64>,
        lat: PyReadonlyArray1<'py, f64>,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
        lon_b: Option<&Bound<'py, PyAny>>,
        lat_b: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Vec<usize>, Bound<'py, PyArray3<f64>>)> {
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
        let lb_vec = extract_optional_bounds_1d(lon_b, n_lon, "lon_b")?;
        let pb_vec = extract_optional_bounds_1d(lat_b, n_lat, "lat_b")?;
        let has_bounds = lb_vec.is_some() || pb_vec.is_some();
        let lb_ref = lb_vec.as_deref();
        let pb_ref = pb_vec.as_deref();
        let work = self.inner.len().max(1) * n_lat * n_lon;
        let prep = Arc::clone(&self.inner);
        let active_indices = maybe_detach(py, work, || {
            if has_bounds {
                prep.active_rectilinear_frac_f64_regions_with_bounds(
                    lon_slice, lat_slice, lb_ref, pb_ref, opts,
                )
            } else {
                prep.active_rectilinear_frac_f64_regions(lon_slice, lat_slice, opts)
            }
        })
        .map_err(core_err_to_py)?;
        let n_active = active_indices.len();
        let total = n_active * n_lat * n_lon;
        let out = unsafe { PyArray3::<f64>::new(py, [n_active, n_lat, n_lon], false) };
        if total > 0 {
            let dst_ptr = SendMutPtr(out.data());
            let active_slice = active_indices.as_slice();
            maybe_detach(py, total, move || {
                let dst = unsafe { dst_ptr.as_mut_slice(total) };
                if has_bounds {
                    prep.mask_rectilinear_3d_frac_f64_subset_into_with_bounds(
                        lon_slice,
                        lat_slice,
                        lb_ref,
                        pb_ref,
                        opts,
                        active_slice,
                        dst,
                    )
                } else {
                    prep.mask_rectilinear_3d_frac_f64_subset_into(
                        lon_slice,
                        lat_slice,
                        opts,
                        active_slice,
                        dst,
                    )
                }
            })
            .map_err(core_err_to_py)?;
        }
        Ok((active_indices, out))
    }

    #[pyo3(signature = (lon=None, lat=None, lon_b=None, lat_b=None, area_mode="spherical", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn mask_curvilinear_3d_frac<'py>(
        &self,
        py: Python<'py>,
        lon: Option<PyReadonlyArray2<'py, f64>>,
        lat: Option<PyReadonlyArray2<'py, f64>>,
        lon_b: Option<PyReadonlyArray2<'py, f64>>,
        lat_b: Option<PyReadonlyArray2<'py, f64>>,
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
        let (shape, lb, pb) = extract_curvilinear_bounds_vecs(lon, lat, lon_b, lat_b)?;
        let (n_lat, n_lon) = shape;
        let n_reg = self.inner.len();
        let total = n_reg * n_lat * n_lon;
        let out = unsafe { PyArray3::<f32>::new(py, [n_reg, n_lat, n_lon], false) };
        let dst_ptr = SendMutPtr(out.data());
        let prep = Arc::clone(&self.inner);

        maybe_detach(py, total, move || {
            let dst = unsafe { dst_ptr.as_mut_slice(total) };
            prep.mask_curvilinear_3d_frac_into(&lb, &pb, shape, opts, dst)
        })
        .map_err(core_err_to_py)?;

        Ok(out)
    }

    #[pyo3(signature = (lon=None, lat=None, lon_b=None, lat_b=None, area_mode="spherical", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn mask_curvilinear_3d_frac_f64<'py>(
        &self,
        py: Python<'py>,
        lon: Option<PyReadonlyArray2<'py, f64>>,
        lat: Option<PyReadonlyArray2<'py, f64>>,
        lon_b: Option<PyReadonlyArray2<'py, f64>>,
        lat_b: Option<PyReadonlyArray2<'py, f64>>,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let opts = build_mask_options(
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let (shape, lb, pb) = extract_curvilinear_bounds_vecs(lon, lat, lon_b, lat_b)?;
        let (n_lat, n_lon) = shape;
        let n_reg = self.inner.len();
        let total = n_reg * n_lat * n_lon;
        let out = unsafe { PyArray3::<f64>::new(py, [n_reg, n_lat, n_lon], false) };
        let dst_ptr = SendMutPtr(out.data());
        let prep = Arc::clone(&self.inner);

        maybe_detach(py, total, move || {
            let dst = unsafe { dst_ptr.as_mut_slice(total) };
            prep.mask_curvilinear_3d_frac_f64_into(&lb, &pb, shape, opts, dst)
        })
        .map_err(core_err_to_py)?;

        Ok(out)
    }

    #[pyo3(signature = (lon=None, lat=None, lon_b=None, lat_b=None, area_mode="spherical", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn mask_curvilinear_3d_frac_active<'py>(
        &self,
        py: Python<'py>,
        lon: Option<PyReadonlyArray2<'py, f64>>,
        lat: Option<PyReadonlyArray2<'py, f64>>,
        lon_b: Option<PyReadonlyArray2<'py, f64>>,
        lat_b: Option<PyReadonlyArray2<'py, f64>>,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<(Vec<usize>, Bound<'py, PyArray3<f32>>)> {
        let opts = build_mask_options(
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let (shape, lb, pb) = extract_curvilinear_bounds_vecs(lon, lat, lon_b, lat_b)?;
        let (n_lat, n_lon) = shape;
        let work = self.inner.len().max(1) * n_lat * n_lon;
        let prep = Arc::clone(&self.inner);
        let active_indices = maybe_detach(py, work, || {
            prep.active_curvilinear_frac_regions(&lb, &pb, shape, opts)
        })
        .map_err(core_err_to_py)?;
        let n_active = active_indices.len();
        let total = n_active * n_lat * n_lon;
        let out = unsafe { PyArray3::<f32>::new(py, [n_active, n_lat, n_lon], false) };
        if total > 0 {
            let dst_ptr = SendMutPtr(out.data());
            let active_slice = active_indices.as_slice();
            maybe_detach(py, total, move || {
                let dst = unsafe { dst_ptr.as_mut_slice(total) };
                prep.mask_curvilinear_3d_frac_subset_into(
                    &lb,
                    &pb,
                    shape,
                    opts,
                    active_slice,
                    dst,
                )
            })
            .map_err(core_err_to_py)?;
        }
        Ok((active_indices, out))
    }

    #[pyo3(signature = (lon=None, lat=None, lon_b=None, lat_b=None, area_mode="spherical", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn mask_curvilinear_3d_frac_f64_active<'py>(
        &self,
        py: Python<'py>,
        lon: Option<PyReadonlyArray2<'py, f64>>,
        lat: Option<PyReadonlyArray2<'py, f64>>,
        lon_b: Option<PyReadonlyArray2<'py, f64>>,
        lat_b: Option<PyReadonlyArray2<'py, f64>>,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<(Vec<usize>, Bound<'py, PyArray3<f64>>)> {
        let opts = build_mask_options(
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let (shape, lb, pb) = extract_curvilinear_bounds_vecs(lon, lat, lon_b, lat_b)?;
        let (n_lat, n_lon) = shape;
        let work = self.inner.len().max(1) * n_lat * n_lon;
        let prep = Arc::clone(&self.inner);
        let active_indices = maybe_detach(py, work, || {
            prep.active_curvilinear_frac_f64_regions(&lb, &pb, shape, opts)
        })
        .map_err(core_err_to_py)?;
        let n_active = active_indices.len();
        let total = n_active * n_lat * n_lon;
        let out = unsafe { PyArray3::<f64>::new(py, [n_active, n_lat, n_lon], false) };
        if total > 0 {
            let dst_ptr = SendMutPtr(out.data());
            let active_slice = active_indices.as_slice();
            maybe_detach(py, total, move || {
                let dst = unsafe { dst_ptr.as_mut_slice(total) };
                prep.mask_curvilinear_3d_frac_f64_subset_into(
                    &lb,
                    &pb,
                    shape,
                    opts,
                    active_slice,
                    dst,
                )
            })
            .map_err(core_err_to_py)?;
        }
        Ok((active_indices, out))
    }

    // -----------------------------------------------------------------------
    // 2D Curvilinear & 1D Unstructured masking
    // -----------------------------------------------------------------------

    #[pyo3(signature = (lon, lat, map_numbers=true, fill_value=-1, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, min_frac=None))]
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
        min_frac: Option<f64>,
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
        let lon_slice = if let Some(s) = c_contiguous_slice_2d(&lon) {
            s
        } else {
            lon_owned = lon.as_array().iter().copied().collect::<Vec<f64>>();
            lon_owned.as_slice()
        };
        let lat_owned;
        let lat_slice = if let Some(s) = c_contiguous_slice_2d(&lat) {
            s
        } else {
            lat_owned = lat.as_array().iter().copied().collect::<Vec<f64>>();
            lat_owned.as_slice()
        };
        let n_cells = n_lat * n_lon;
        let out = unsafe { PyArray2::<i16>::new(py, [n_lat, n_lon], false) };
        let dst_ptr = SendMutPtr(out.data());
        let prep = Arc::clone(&self.inner);
        let numbers = Arc::clone(&self.cached_numbers);

        maybe_detach(py, n_cells, move || -> Result<(), String> {
            let raw = match min_frac {
                Some(mf) => {
                    let (lb, pb) = infer_curvilinear_bounds(lon_slice, lat_slice, (n_lat, n_lon))
                        .map_err(|e| e.to_string())?;
                    prep.mask_curvilinear_i32_min_frac(&lb, &pb, (n_lat, n_lon), mf, opts)
                }
                None => prep.mask_curvilinear_i32(lon_slice, lat_slice, (n_lat, n_lon), opts),
            }
            .map_err(|e| e.to_string())?;
            let dst = unsafe { dst_ptr.as_mut_slice(n_cells) };
            map_indices_to_i16(&raw, &numbers, map_numbers, fill_value, dst, opts.parallel)
        })
        .map_err(PyValueError::new_err)?;

        Ok(out)
    }

    #[pyo3(signature = (lon, lat, map_numbers=true, fill_value=-1, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, min_frac=None))]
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
        min_frac: Option<f64>,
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
        let lon_slice = if let Some(s) = c_contiguous_slice_2d(&lon) {
            s
        } else {
            lon_owned = lon.as_array().iter().copied().collect::<Vec<f64>>();
            lon_owned.as_slice()
        };
        let lat_owned;
        let lat_slice = if let Some(s) = c_contiguous_slice_2d(&lat) {
            s
        } else {
            lat_owned = lat.as_array().iter().copied().collect::<Vec<f64>>();
            lat_owned.as_slice()
        };
        let prep = Arc::clone(&self.inner);
        let numbers = Arc::clone(&self.cached_numbers);

        let raw = maybe_detach(py, n_lat * n_lon, move || {
            let mut v = match min_frac {
                Some(mf) => {
                    let (lb, pb) = infer_curvilinear_bounds(lon_slice, lat_slice, (n_lat, n_lon))?;
                    prep.mask_curvilinear_i32_min_frac(&lb, &pb, (n_lat, n_lon), mf, opts)?
                }
                None => prep.mask_curvilinear_i32(lon_slice, lat_slice, (n_lat, n_lon), opts)?,
            };
            map_indices_to_i32_inplace(&mut v, &numbers, map_numbers, fill_value, opts.parallel);
            Ok::<Vec<i32>, CoreError>(v)
        })
        .map_err(core_err_to_py)?;

        PyArray1::from_vec(py, raw).reshape([n_lat, n_lon])
    }

    #[pyo3(signature = (lon, lat, map_numbers=true, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, min_frac=None))]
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
        min_frac: Option<f64>,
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
        let lon_slice = if let Some(s) = c_contiguous_slice_2d(&lon) {
            s
        } else {
            lon_owned = lon.as_array().iter().copied().collect::<Vec<f64>>();
            lon_owned.as_slice()
        };
        let lat_owned;
        let lat_slice = if let Some(s) = c_contiguous_slice_2d(&lat) {
            s
        } else {
            lat_owned = lat.as_array().iter().copied().collect::<Vec<f64>>();
            lat_owned.as_slice()
        };
        let n_cells = n_lat * n_lon;
        let out = unsafe { PyArray2::<f64>::new(py, [n_lat, n_lon], false) };
        let dst_ptr = SendMutPtr(out.data());
        let prep = Arc::clone(&self.inner);
        let numbers = Arc::clone(&self.cached_numbers);

        maybe_detach(py, n_cells, move || -> Result<(), CoreError> {
            let raw = match min_frac {
                Some(mf) => {
                    let (lb, pb) = infer_curvilinear_bounds(lon_slice, lat_slice, (n_lat, n_lon))?;
                    prep.mask_curvilinear_i32_min_frac(&lb, &pb, (n_lat, n_lon), mf, opts)?
                }
                None => prep.mask_curvilinear_i32(lon_slice, lat_slice, (n_lat, n_lon), opts)?,
            };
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
            return Err(PyValueError::new_err(
                "unstructured lon and lat lengths differ",
            ));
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
        let out = unsafe { PyArray1::<i16>::new(py, [n_cells], false) };
        let dst_ptr = SendMutPtr(out.data());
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
            return Err(PyValueError::new_err(
                "unstructured lon and lat lengths differ",
            ));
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
            return Err(PyValueError::new_err(
                "unstructured lon and lat lengths differ",
            ));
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
        let out = unsafe { PyArray1::<f64>::new(py, [n_cells], false) };
        let dst_ptr = SendMutPtr(out.data());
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

    #[pyo3(signature = (lon, lat, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, min_frac=None))]
    #[allow(clippy::too_many_arguments)]
    fn mask_curvilinear_3d_bool<'py>(
        &self,
        py: Python<'py>,
        lon: PyReadonlyArray2<'py, f64>,
        lat: PyReadonlyArray2<'py, f64>,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
        min_frac: Option<f64>,
    ) -> PyResult<Bound<'py, PyArray3<bool>>> {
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
        let lon_slice = if let Some(s) = c_contiguous_slice_2d(&lon) {
            s
        } else {
            lon_owned = lon.as_array().iter().copied().collect::<Vec<f64>>();
            lon_owned.as_slice()
        };
        let lat_owned;
        let lat_slice = if let Some(s) = c_contiguous_slice_2d(&lat) {
            s
        } else {
            lat_owned = lat.as_array().iter().copied().collect::<Vec<f64>>();
            lat_owned.as_slice()
        };
        let n_reg = self.inner.len();
        let total = n_reg * n_lat * n_lon;
        let out = unsafe { PyArray3::<bool>::new(py, [n_reg, n_lat, n_lon], false) };
        let dst_ptr = SendMutPtr(out.data() as *mut u8);
        let prep = Arc::clone(&self.inner);

        maybe_detach(py, total, move || {
            let dst = unsafe { dst_ptr.as_mut_slice(total) };
            match min_frac {
                Some(mf) => {
                    let (lb, pb) = infer_curvilinear_bounds(lon_slice, lat_slice, (n_lat, n_lon))?;
                    prep.mask_curvilinear_3d_bool_min_frac_into(
                        &lb,
                        &pb,
                        (n_lat, n_lon),
                        mf,
                        opts,
                        dst,
                    )
                }
                None => prep.mask_curvilinear_3d_bool_into(
                    lon_slice,
                    lat_slice,
                    (n_lat, n_lon),
                    opts,
                    dst,
                ),
            }
        })
        .map_err(core_err_to_py)?;

        Ok(out)
    }

    #[pyo3(signature = (lon, lat, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn mask_unstructured_3d_bool<'py>(
        &self,
        py: Python<'py>,
        lon: PyReadonlyArray1<'py, f64>,
        lat: PyReadonlyArray1<'py, f64>,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArray2<bool>>> {
        let n_cells = lon.len();
        if n_cells != lat.len() {
            return Err(PyValueError::new_err(
                "unstructured lon and lat lengths differ",
            ));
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
        let n_reg = self.inner.len();
        let total = n_reg * n_cells;
        let out = unsafe { PyArray2::<bool>::new(py, [n_reg, n_cells], false) };
        let dst_ptr = SendMutPtr(out.data() as *mut u8);
        let prep = Arc::clone(&self.inner);

        maybe_detach(py, total, move || {
            let dst = unsafe { dst_ptr.as_mut_slice(total) };
            prep.mask_unstructured_3d_bool_into(lon_slice, lat_slice, opts, dst)
        })
        .map_err(core_err_to_py)?;

        Ok(out)
    }

    #[pyo3(signature = (lon, lat, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, min_frac=None))]
    #[allow(clippy::too_many_arguments)]
    fn mask_curvilinear_3d_bool_active<'py>(
        &self,
        py: Python<'py>,
        lon: PyReadonlyArray2<'py, f64>,
        lat: PyReadonlyArray2<'py, f64>,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
        min_frac: Option<f64>,
    ) -> PyResult<(Vec<usize>, Bound<'py, PyArray3<bool>>)> {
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
        let lon_slice = if let Some(s) = c_contiguous_slice_2d(&lon) {
            s
        } else {
            lon_owned = lon.as_array().iter().copied().collect::<Vec<f64>>();
            lon_owned.as_slice()
        };
        let lat_owned;
        let lat_slice = if let Some(s) = c_contiguous_slice_2d(&lat) {
            s
        } else {
            lat_owned = lat.as_array().iter().copied().collect::<Vec<f64>>();
            lat_owned.as_slice()
        };
        let n_cells = n_lat * n_lon;
        let n_reg = self.inner.len();
        let work = n_reg.max(1) * n_cells;
        let prep = Arc::clone(&self.inner);

        let (bounds_opt, active_indices) = maybe_detach(py, work, || -> Result<_, CoreError> {
            match min_frac {
                Some(mf) => {
                    let (lb, pb) = infer_curvilinear_bounds(lon_slice, lat_slice, (n_lat, n_lon))?;
                    let active = prep.active_curvilinear_min_frac_regions(
                        &lb,
                        &pb,
                        (n_lat, n_lon),
                        mf,
                        opts,
                    )?;
                    Ok((Some((lb, pb, mf)), active))
                }
                None => {
                    let active = prep.active_curvilinear_bool_regions(
                        lon_slice,
                        lat_slice,
                        (n_lat, n_lon),
                        opts,
                    )?;
                    Ok((None, active))
                }
            }
        })
        .map_err(core_err_to_py)?;

        let n_active = active_indices.len();
        let total = n_active * n_cells;
        let out = unsafe { PyArray3::<bool>::new(py, [n_active, n_lat, n_lon], false) };
        if total > 0 {
            let dst_ptr = SendMutPtr(out.data() as *mut u8);
            let active_slice = active_indices.as_slice();
            maybe_detach(py, total, move || {
                let dst = unsafe { dst_ptr.as_mut_slice(total) };
                match bounds_opt {
                    Some((lb, pb, mf)) => prep.mask_curvilinear_3d_bool_min_frac_subset_into(
                        &lb,
                        &pb,
                        (n_lat, n_lon),
                        mf,
                        opts,
                        active_slice,
                        dst,
                    ),
                    None => prep.mask_curvilinear_3d_bool_subset_into(
                        lon_slice,
                        lat_slice,
                        (n_lat, n_lon),
                        opts,
                        active_slice,
                        dst,
                    ),
                }
            })
            .map_err(core_err_to_py)?;
        }
        Ok((active_indices, out))
    }

    #[pyo3(signature = (lon, lat, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn mask_unstructured_3d_bool_active<'py>(
        &self,
        py: Python<'py>,
        lon: PyReadonlyArray1<'py, f64>,
        lat: PyReadonlyArray1<'py, f64>,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<(Vec<usize>, Bound<'py, PyArray2<bool>>)> {
        let n_cells = lon.len();
        if n_cells != lat.len() {
            return Err(PyValueError::new_err(
                "unstructured lon and lat lengths differ",
            ));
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
        let n_reg = self.inner.len();
        let prep = Arc::clone(&self.inner);

        let (active_indices, packed) = maybe_detach(py, n_reg.max(1) * n_cells, move || {
            prep.mask_unstructured_3d_bool_active(lon_slice, lat_slice, opts)
        })
        .map_err(core_err_to_py)?;

        let n_active = active_indices.len();
        let total = n_active * n_cells;
        let out = unsafe { PyArray2::<bool>::new(py, [n_active, n_cells], false) };
        if total > 0 {
            let dst_ptr = SendMutPtr(out.data() as *mut u8);
            maybe_detach(py, total, move || {
                let dst = unsafe { dst_ptr.as_mut_slice(total) };
                dst.copy_from_slice(&packed);
            });
        }
        Ok((active_indices, out))
    }

    #[pyo3(signature = (nside, nest=true, cell_ids=None, map_numbers=true, fill_value=-1, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn mask_healpix_i16<'py>(
        &self,
        py: Python<'py>,
        nside: u64,
        nest: bool,
        cell_ids: Option<&Bound<'py, PyAny>>,
        map_numbers: bool,
        fill_value: i16,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArray1<i16>>> {
        let opts = build_mask_options(
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let ids_vec = extract_healpix_cell_ids(cell_ids)?;
        let n_cells = healpix_n_cells(nside, ids_vec.as_deref())?;
        let out = unsafe { PyArray1::<i16>::new(py, [n_cells], false) };
        let dst_ptr = SendMutPtr(out.data());
        let prep = Arc::clone(&self.inner);
        let numbers = Arc::clone(&self.cached_numbers);

        maybe_detach(py, n_cells, move || -> Result<(), String> {
            let raw = prep
                .mask_healpix_i32(nside, nest, ids_vec.as_deref(), opts)
                .map_err(|e| e.to_string())?;
            let dst = unsafe { dst_ptr.as_mut_slice(n_cells) };
            map_indices_to_i16(&raw, &numbers, map_numbers, fill_value, dst, opts.parallel)
        })
        .map_err(PyValueError::new_err)?;

        Ok(out)
    }

    #[pyo3(signature = (nside, nest=true, cell_ids=None, map_numbers=true, fill_value=-1, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn mask_healpix_i32<'py>(
        &self,
        py: Python<'py>,
        nside: u64,
        nest: bool,
        cell_ids: Option<&Bound<'py, PyAny>>,
        map_numbers: bool,
        fill_value: i32,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArray1<i32>>> {
        let opts = build_mask_options(
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let ids_vec = extract_healpix_cell_ids(cell_ids)?;
        let n_cells = healpix_n_cells(nside, ids_vec.as_deref())?;
        let out = unsafe { PyArray1::<i32>::new(py, [n_cells], false) };
        let dst_ptr = SendMutPtr(out.data());
        let prep = Arc::clone(&self.inner);
        let numbers = Arc::clone(&self.cached_numbers);

        maybe_detach(py, n_cells, move || -> Result<(), CoreError> {
            let dst = unsafe { dst_ptr.as_mut_slice(n_cells) };
            prep.mask_healpix_i32_into(nside, nest, ids_vec.as_deref(), opts, dst)?;
            map_indices_to_i32_inplace(dst, &numbers, map_numbers, fill_value, opts.parallel);
            Ok(())
        })
        .map_err(core_err_to_py)?;

        Ok(out)
    }

    #[pyo3(signature = (nside, nest=true, cell_ids=None, map_numbers=true, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn mask_healpix_f64<'py>(
        &self,
        py: Python<'py>,
        nside: u64,
        nest: bool,
        cell_ids: Option<&Bound<'py, PyAny>>,
        map_numbers: bool,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let opts = build_mask_options(
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let ids_vec = extract_healpix_cell_ids(cell_ids)?;
        let n_cells = healpix_n_cells(nside, ids_vec.as_deref())?;
        let out = unsafe { PyArray1::<f64>::new(py, [n_cells], false) };
        let dst_ptr = SendMutPtr(out.data());
        let prep = Arc::clone(&self.inner);
        let numbers = Arc::clone(&self.cached_numbers);

        maybe_detach(py, n_cells, move || -> Result<(), CoreError> {
            let raw = prep.mask_healpix_i32(nside, nest, ids_vec.as_deref(), opts)?;
            let dst = unsafe { dst_ptr.as_mut_slice(n_cells) };
            map_indices_to_f64(&raw, &numbers, map_numbers, dst, opts.parallel);
            Ok(())
        })
        .map_err(core_err_to_py)?;

        Ok(out)
    }

    #[pyo3(signature = (nside, nest=true, cell_ids=None, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn mask_healpix_3d_bool<'py>(
        &self,
        py: Python<'py>,
        nside: u64,
        nest: bool,
        cell_ids: Option<&Bound<'py, PyAny>>,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArray2<bool>>> {
        let opts = build_mask_options(
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let ids_vec = extract_healpix_cell_ids(cell_ids)?;
        let n_cells = healpix_n_cells(nside, ids_vec.as_deref())?;
        let n_reg = self.inner.len();
        let total = n_reg * n_cells;
        let out = unsafe { PyArray2::<bool>::new(py, [n_reg, n_cells], false) };
        let dst_ptr = SendMutPtr(out.data() as *mut u8);
        let prep = Arc::clone(&self.inner);

        maybe_detach(py, total, move || {
            let dst = unsafe { dst_ptr.as_mut_slice(total) };
            prep.mask_healpix_3d_bool_into(nside, nest, ids_vec.as_deref(), opts, dst)
        })
        .map_err(core_err_to_py)?;

        Ok(out)
    }

    #[pyo3(signature = (nside, nest=true, cell_ids=None, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn mask_healpix_3d_bool_active<'py>(
        &self,
        py: Python<'py>,
        nside: u64,
        nest: bool,
        cell_ids: Option<&Bound<'py, PyAny>>,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<(Vec<usize>, Bound<'py, PyArray2<bool>>)> {
        let opts = build_mask_options(
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let ids_vec = extract_healpix_cell_ids(cell_ids)?;
        let n_cells = healpix_n_cells(nside, ids_vec.as_deref())?;
        let work = self.inner.len().max(1) * n_cells;
        let prep = Arc::clone(&self.inner);

        let (active_indices, packed) = maybe_detach(py, work, move || {
            prep.mask_healpix_3d_bool_active(nside, nest, ids_vec.as_deref(), opts)
        })
        .map_err(core_err_to_py)?;

        let n_active = active_indices.len();
        let total = n_active * n_cells;
        let out = unsafe { PyArray2::<bool>::new(py, [n_active, n_cells], false) };
        if total > 0 {
            let dst_ptr = SendMutPtr(out.data() as *mut u8);
            maybe_detach(py, total, move || {
                let dst = unsafe { dst_ptr.as_mut_slice(total) };
                dst.copy_from_slice(&packed);
            });
        }
        Ok((active_indices, out))
    }

    // -----------------------------------------------------------------------
    // Fused regional reductions (`f32` and `f64` without Python-side casting)
    // -----------------------------------------------------------------------

    #[pyo3(signature = (data, lon, lat, weights=None, kind="mean", fractional=false, area_mode="spherical", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, ddof=0, q=None, min_valid_frac=None, parallel=true))]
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
        ddof: u8,
        q: Option<f64>,
        min_valid_frac: Option<f64>,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let rkind = parse_reduction_kind(kind, ddof, q)?;
        let mvf = validate_min_valid_frac(min_valid_frac).map_err(core_err_to_py)?;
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
        let w2d = extract_weights_rectilinear(weights, n_lat, n_lon)?;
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
                mvf,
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
                mvf,
                opts,
                false,
            );
        }

        Err(PyValueError::new_err(
            "data must be a float32 or float64 NumPy array",
        ))
    }

    #[pyo3(signature = (data, lon, lat, weights=None, kind="mean", area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, ddof=0, q=None, min_valid_frac=None, parallel=true))]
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
        ddof: u8,
        q: Option<f64>,
        min_valid_frac: Option<f64>,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let rkind = parse_reduction_kind(kind, ddof, q)?;
        let mvf = validate_min_valid_frac(min_valid_frac).map_err(core_err_to_py)?;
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
            return Err(PyValueError::new_err(
                "unstructured lon and lat lengths differ",
            ));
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
                mvf,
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
                mvf,
                opts,
            );
        }

        Err(PyValueError::new_err(
            "data must be a float32 or float64 NumPy array",
        ))
    }

    #[pyo3(signature = (data, lon, lat, weights=None, kind="mean", area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, ddof=0, q=None, min_valid_frac=None, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn reduce_curvilinear<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
        lon: PyReadonlyArray2<'py, f64>,
        lat: PyReadonlyArray2<'py, f64>,
        weights: Option<&Bound<'py, PyAny>>,
        kind: &str,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        ddof: u8,
        q: Option<f64>,
        min_valid_frac: Option<f64>,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let shape = lon.shape();
        if shape != lat.shape() {
            return Err(PyValueError::new_err(format!(
                "curvilinear lon shape {:?} != lat shape {:?}",
                shape,
                lat.shape()
            )));
        }
        let (n_lat, n_lon) = (shape[0], shape[1]);
        let rkind = parse_reduction_kind(kind, ddof, q)?;
        let mvf = validate_min_valid_frac(min_valid_frac).map_err(core_err_to_py)?;
        let opts = build_mask_options(
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let lon_owned;
        let lon_slice = if let Some(s) = c_contiguous_slice_2d(&lon) {
            s
        } else {
            lon_owned = lon.as_array().iter().copied().collect::<Vec<f64>>();
            lon_owned.as_slice()
        };
        let lat_owned;
        let lat_slice = if let Some(s) = c_contiguous_slice_2d(&lat) {
            s
        } else {
            lat_owned = lat.as_array().iter().copied().collect::<Vec<f64>>();
            lat_owned.as_slice()
        };
        let w2d = extract_weights_2d(weights, n_lat, n_lon)?;
        let prep = Arc::clone(&self.inner);

        if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, f64>>() {
            return dispatch_curvilinear_reduce(
                py,
                &prep,
                &arr,
                lon_slice,
                lat_slice,
                (n_lat, n_lon),
                w2d.as_deref(),
                rkind,
                mvf,
                opts,
            );
        }

        if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, f32>>() {
            return dispatch_curvilinear_reduce(
                py,
                &prep,
                &arr,
                lon_slice,
                lat_slice,
                (n_lat, n_lon),
                w2d.as_deref(),
                rkind,
                mvf,
                opts,
            );
        }

        Err(PyValueError::new_err(
            "data must be a float32 or float64 NumPy array",
        ))
    }

    #[pyo3(signature = (lon, lat, weights=None, fractional=false, cos_lat=false, area_mode="spherical", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, lon_b=None, lat_b=None))]
    #[allow(clippy::too_many_arguments)]
    fn compile_rectilinear_plan(
        &self,
        py: Python<'_>,
        lon: PyReadonlyArray1<'_, f64>,
        lat: PyReadonlyArray1<'_, f64>,
        weights: Option<&Bound<'_, PyAny>>,
        fractional: bool,
        cos_lat: bool,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
        lon_b: Option<&Bound<'_, PyAny>>,
        lat_b: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyReductionPlan> {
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
        let lb_vec = extract_optional_bounds_1d(lon_b, n_lon, "lon_b")?;
        let pb_vec = extract_optional_bounds_1d(lat_b, n_lat, "lat_b")?;
        let w = extract_weights_rectilinear(weights, n_lat, n_lon)?;
        let work = self.inner.len().max(1) * n_lat * n_lon;
        let prep = Arc::clone(&self.inner);
        let plan = maybe_detach(py, work, move || {
            if lb_vec.is_some() || pb_vec.is_some() {
                prep.build_rectilinear_reduction_plan_with_bounds(
                    lon_slice,
                    lat_slice,
                    lb_vec.as_deref(),
                    pb_vec.as_deref(),
                    w.as_deref(),
                    fractional,
                    cos_lat,
                    opts,
                )
            } else {
                prep.build_rectilinear_reduction_plan(
                    lon_slice,
                    lat_slice,
                    w.as_deref(),
                    fractional,
                    cos_lat,
                    opts,
                )
            }
        })
        .map_err(core_err_to_py)?;
        Ok(PyReductionPlan {
            inner: Arc::new(plan),
            grid_kind: "rectilinear".to_string(),
            grid_shape: vec![n_lat, n_lon],
        })
    }

    #[pyo3(signature = (lon, lat, weights=None, cos_lat=false, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn compile_curvilinear_plan(
        &self,
        py: Python<'_>,
        lon: PyReadonlyArray2<'_, f64>,
        lat: PyReadonlyArray2<'_, f64>,
        weights: Option<&Bound<'_, PyAny>>,
        cos_lat: bool,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<PyReductionPlan> {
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
        let lon_slice = if let Some(s) = c_contiguous_slice_2d(&lon) {
            s
        } else {
            lon_owned = lon.as_array().iter().copied().collect::<Vec<f64>>();
            lon_owned.as_slice()
        };
        let lat_owned;
        let lat_slice = if let Some(s) = c_contiguous_slice_2d(&lat) {
            s
        } else {
            lat_owned = lat.as_array().iter().copied().collect::<Vec<f64>>();
            lat_owned.as_slice()
        };
        let w2d = extract_weights_2d(weights, n_lat, n_lon)?;
        let work = self.inner.len().max(1) * n_lat * n_lon;
        let prep = Arc::clone(&self.inner);
        let plan = maybe_detach(py, work, move || {
            prep.build_curvilinear_reduction_plan(
                lon_slice,
                lat_slice,
                (n_lat, n_lon),
                w2d.as_deref(),
                cos_lat,
                opts,
            )
        })
        .map_err(core_err_to_py)?;
        Ok(PyReductionPlan {
            inner: Arc::new(plan),
            grid_kind: "curvilinear".to_string(),
            grid_shape: vec![n_lat, n_lon],
        })
    }

    #[pyo3(signature = (lon, lat, weights=None, cos_lat=false, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn compile_unstructured_plan(
        &self,
        py: Python<'_>,
        lon: PyReadonlyArray1<'_, f64>,
        lat: PyReadonlyArray1<'_, f64>,
        weights: Option<&Bound<'_, PyAny>>,
        cos_lat: bool,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<PyReductionPlan> {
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
            return Err(PyValueError::new_err(
                "unstructured lon and lat lengths differ",
            ));
        }
        let w1d = extract_weights_1d(weights, n_cells)?;
        let work = self.inner.len().max(1) * n_cells;
        let prep = Arc::clone(&self.inner);
        let plan = maybe_detach(py, work, move || {
            prep.build_unstructured_reduction_plan(
                lon_slice,
                lat_slice,
                w1d.as_deref(),
                cos_lat,
                opts,
            )
        })
        .map_err(core_err_to_py)?;
        Ok(PyReductionPlan {
            inner: Arc::new(plan),
            grid_kind: "unstructured".to_string(),
            grid_shape: vec![n_cells],
        })
    }

    #[pyo3(signature = (lon=None, lat=None, lon_b=None, lat_b=None, weights=None, cos_lat=false, use_cell_area=true, area_mode="spherical", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn compile_curvilinear_frac_plan(
        &self,
        py: Python<'_>,
        lon: Option<PyReadonlyArray2<'_, f64>>,
        lat: Option<PyReadonlyArray2<'_, f64>>,
        lon_b: Option<PyReadonlyArray2<'_, f64>>,
        lat_b: Option<PyReadonlyArray2<'_, f64>>,
        weights: Option<&Bound<'_, PyAny>>,
        cos_lat: bool,
        use_cell_area: bool,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<PyReductionPlan> {
        let opts = build_mask_options(
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let (shape, lb, pb) = extract_curvilinear_bounds_vecs(lon, lat, lon_b, lat_b)?;
        let (n_lat, n_lon) = shape;
        let w2d = extract_weights_2d(weights, n_lat, n_lon)?;
        let work = self.inner.len().max(1) * n_lat * n_lon;
        let prep = Arc::clone(&self.inner);
        let plan = maybe_detach(py, work, move || {
            prep.build_curvilinear_frac_reduction_plan(
                &lb,
                &pb,
                shape,
                w2d.as_deref(),
                cos_lat,
                use_cell_area,
                opts,
            )
        })
        .map_err(core_err_to_py)?;
        Ok(PyReductionPlan {
            inner: Arc::new(plan),
            grid_kind: "curvilinear".to_string(),
            grid_shape: vec![n_lat, n_lon],
        })
    }

    #[pyo3(signature = (nside, nest=true, cell_ids=None, weights=None, cos_lat=false, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn compile_healpix_plan(
        &self,
        py: Python<'_>,
        nside: u64,
        nest: bool,
        cell_ids: Option<&Bound<'_, PyAny>>,
        weights: Option<&Bound<'_, PyAny>>,
        cos_lat: bool,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<PyReductionPlan> {
        let opts = build_mask_options(
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let ids_vec = extract_healpix_cell_ids(cell_ids)?;
        let n_cells = healpix_n_cells(nside, ids_vec.as_deref())?;
        let w1d = extract_weights_1d(weights, n_cells)?;
        let work = self.inner.len().max(1) * n_cells;
        let prep = Arc::clone(&self.inner);
        let plan = maybe_detach(py, work, move || {
            prep.build_healpix_reduction_plan(
                nside,
                nest,
                ids_vec.as_deref(),
                w1d.as_deref(),
                cos_lat,
                opts,
            )
        })
        .map_err(core_err_to_py)?;
        Ok(PyReductionPlan {
            inner: Arc::new(plan),
            grid_kind: "healpix".to_string(),
            grid_shape: vec![n_cells],
        })
    }

    #[pyo3(signature = (data, nside, nest=true, cell_ids=None, weights=None, kind="mean", edge_rule="regionmask", use_overlap_resolution=true, ddof=0, q=None, min_valid_frac=None, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn reduce_healpix<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
        nside: u64,
        nest: bool,
        cell_ids: Option<&Bound<'py, PyAny>>,
        weights: Option<&Bound<'py, PyAny>>,
        kind: &str,
        edge_rule: &str,
        use_overlap_resolution: bool,
        ddof: u8,
        q: Option<f64>,
        min_valid_frac: Option<f64>,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let rkind = parse_reduction_kind(kind, ddof, q)?;
        let mvf = validate_min_valid_frac(min_valid_frac).map_err(core_err_to_py)?;
        let opts = build_mask_options("planar", edge_rule, true, use_overlap_resolution, parallel)?;
        let ids_vec = extract_healpix_cell_ids(cell_ids)?;
        let n_cells = healpix_n_cells(nside, ids_vec.as_deref())?;
        let w1d = extract_weights_1d(weights, n_cells)?;
        let prep = Arc::clone(&self.inner);
        let plan = Arc::new(
            maybe_detach(py, self.inner.len().max(1) * n_cells, move || {
                prep.build_healpix_reduction_plan(
                    nside,
                    nest,
                    ids_vec.as_deref(),
                    w1d.as_deref(),
                    false,
                    opts,
                )
            })
            .map_err(core_err_to_py)?,
        );
        let grid_shape = [n_cells];
        if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, f64>>() {
            return dispatch_plan_reduce(py, &plan, &grid_shape, &arr, Some(rkind), mvf, parallel);
        }
        if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, f32>>() {
            return dispatch_plan_reduce(py, &plan, &grid_shape, &arr, Some(rkind), mvf, parallel);
        }
        Err(PyValueError::new_err(
            "data must be a float32 or float64 NumPy array",
        ))
    }

    #[pyo3(signature = (lon, lat, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, min_frac=None))]
    #[allow(clippy::too_many_arguments)]
    fn mask_rectilinear_3d_bitpacked<'py>(
        &self,
        py: Python<'py>,
        lon: PyReadonlyArray1<'py, f64>,
        lat: PyReadonlyArray1<'py, f64>,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
        min_frac: Option<f64>,
    ) -> PyResult<Bound<'py, PyArray3<u8>>> {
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
        let n_bytes = n_reg.div_ceil(8);
        let n_lat = lat_slice.len();
        let n_lon = lon_slice.len();
        let prep = Arc::clone(&self.inner);
        let packed = maybe_detach(py, n_bytes * n_lat * n_lon, move || {
            prep.mask_rectilinear_3d_bitpacked(lon_slice, lat_slice, min_frac, opts)
        })
        .map_err(core_err_to_py)?;
        PyArray1::from_vec(py, packed).reshape([n_bytes, n_lat, n_lon])
    }

    #[pyo3(signature = (lon, lat, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, min_frac=None))]
    #[allow(clippy::too_many_arguments)]
    fn mask_rectilinear_3d_bitpacked_active<'py>(
        &self,
        py: Python<'py>,
        lon: PyReadonlyArray1<'py, f64>,
        lat: PyReadonlyArray1<'py, f64>,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
        min_frac: Option<f64>,
    ) -> PyResult<(Vec<usize>, Bound<'py, PyArray3<u8>>)> {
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
        let (active, packed) = maybe_detach(py, self.inner.len().max(1) * n_lat * n_lon, move || {
            prep.mask_rectilinear_3d_bitpacked_active(lon_slice, lat_slice, min_frac, opts)
        })
        .map_err(core_err_to_py)?;
        let n_bytes = active.len().div_ceil(8);
        let arr = PyArray1::from_vec(py, packed).reshape([n_bytes, n_lat, n_lon])?;
        Ok((active, arr))
    }

    #[pyo3(signature = (lon, lat, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, min_frac=None))]
    #[allow(clippy::too_many_arguments)]
    fn mask_curvilinear_3d_bitpacked<'py>(
        &self,
        py: Python<'py>,
        lon: PyReadonlyArray2<'py, f64>,
        lat: PyReadonlyArray2<'py, f64>,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
        min_frac: Option<f64>,
    ) -> PyResult<Bound<'py, PyArray3<u8>>> {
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
        let lon_slice = if let Some(s) = c_contiguous_slice_2d(&lon) {
            s
        } else {
            lon_owned = lon.as_array().iter().copied().collect::<Vec<f64>>();
            lon_owned.as_slice()
        };
        let lat_owned;
        let lat_slice = if let Some(s) = c_contiguous_slice_2d(&lat) {
            s
        } else {
            lat_owned = lat.as_array().iter().copied().collect::<Vec<f64>>();
            lat_owned.as_slice()
        };
        let n_reg = self.inner.len();
        let n_bytes = n_reg.div_ceil(8);
        let prep = Arc::clone(&self.inner);
        let packed = maybe_detach(py, n_bytes.max(1) * n_lat * n_lon, move || {
            if min_frac.is_some() {
                let (lb, pb) = infer_curvilinear_bounds(lon_slice, lat_slice, (n_lat, n_lon))?;
                prep.mask_curvilinear_3d_bitpacked(
                    lon_slice,
                    lat_slice,
                    Some((&lb, &pb)),
                    (n_lat, n_lon),
                    min_frac,
                    opts,
                )
            } else {
                prep.mask_curvilinear_3d_bitpacked(
                    lon_slice,
                    lat_slice,
                    None,
                    (n_lat, n_lon),
                    None,
                    opts,
                )
            }
        })
        .map_err(core_err_to_py)?;
        PyArray1::from_vec(py, packed).reshape([n_bytes, n_lat, n_lon])
    }

    #[pyo3(signature = (lon, lat, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, min_frac=None))]
    #[allow(clippy::too_many_arguments)]
    fn mask_curvilinear_3d_bitpacked_active<'py>(
        &self,
        py: Python<'py>,
        lon: PyReadonlyArray2<'py, f64>,
        lat: PyReadonlyArray2<'py, f64>,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
        min_frac: Option<f64>,
    ) -> PyResult<(Vec<usize>, Bound<'py, PyArray3<u8>>)> {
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
        let lon_slice = if let Some(s) = c_contiguous_slice_2d(&lon) {
            s
        } else {
            lon_owned = lon.as_array().iter().copied().collect::<Vec<f64>>();
            lon_owned.as_slice()
        };
        let lat_owned;
        let lat_slice = if let Some(s) = c_contiguous_slice_2d(&lat) {
            s
        } else {
            lat_owned = lat.as_array().iter().copied().collect::<Vec<f64>>();
            lat_owned.as_slice()
        };
        let prep = Arc::clone(&self.inner);
        let (active, packed) = maybe_detach(py, self.inner.len().max(1) * n_lat * n_lon, move || {
            if min_frac.is_some() {
                let (lb, pb) = infer_curvilinear_bounds(lon_slice, lat_slice, (n_lat, n_lon))?;
                prep.mask_curvilinear_3d_bitpacked_active(
                    lon_slice,
                    lat_slice,
                    Some((&lb, &pb)),
                    (n_lat, n_lon),
                    min_frac,
                    opts,
                )
            } else {
                prep.mask_curvilinear_3d_bitpacked_active(
                    lon_slice,
                    lat_slice,
                    None,
                    (n_lat, n_lon),
                    None,
                    opts,
                )
            }
        })
        .map_err(core_err_to_py)?;
        let n_bytes = active.len().div_ceil(8);
        let arr = PyArray1::from_vec(py, packed).reshape([n_bytes, n_lat, n_lon])?;
        Ok((active, arr))
    }

    #[pyo3(signature = (lon, lat, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn mask_unstructured_3d_bitpacked<'py>(
        &self,
        py: Python<'py>,
        lon: PyReadonlyArray1<'py, f64>,
        lat: PyReadonlyArray1<'py, f64>,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArray2<u8>>> {
        let n_cells = lon.len();
        if n_cells != lat.len() {
            return Err(PyValueError::new_err(
                "unstructured lon and lat lengths differ",
            ));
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
        let n_reg = self.inner.len();
        let n_bytes = n_reg.div_ceil(8);
        let prep = Arc::clone(&self.inner);
        let packed = maybe_detach(py, n_bytes.max(1) * n_cells, move || {
            prep.mask_unstructured_3d_bitpacked(lon_slice, lat_slice, opts)
        })
        .map_err(core_err_to_py)?;
        PyArray1::from_vec(py, packed).reshape([n_bytes, n_cells])
    }

    #[pyo3(signature = (lon, lat, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn mask_unstructured_3d_bitpacked_active<'py>(
        &self,
        py: Python<'py>,
        lon: PyReadonlyArray1<'py, f64>,
        lat: PyReadonlyArray1<'py, f64>,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<(Vec<usize>, Bound<'py, PyArray2<u8>>)> {
        let n_cells = lon.len();
        if n_cells != lat.len() {
            return Err(PyValueError::new_err(
                "unstructured lon and lat lengths differ",
            ));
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
        let (active, packed) = maybe_detach(py, self.inner.len().max(1) * n_cells, move || {
            prep.mask_unstructured_3d_bitpacked_active(lon_slice, lat_slice, opts)
        })
        .map_err(core_err_to_py)?;
        let n_bytes = active.len().div_ceil(8);
        let arr = PyArray1::from_vec(py, packed).reshape([n_bytes, n_cells])?;
        Ok((active, arr))
    }

    #[pyo3(signature = (nside, nest=true, cell_ids=None, edge_rule="regionmask", use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn mask_healpix_3d_bitpacked<'py>(
        &self,
        py: Python<'py>,
        nside: u64,
        nest: bool,
        cell_ids: Option<&Bound<'py, PyAny>>,
        edge_rule: &str,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArray2<u8>>> {
        let opts = build_mask_options("planar", edge_rule, true, use_overlap_resolution, parallel)?;
        let ids_vec = extract_healpix_cell_ids(cell_ids)?;
        let n_cells = healpix_n_cells(nside, ids_vec.as_deref())?;
        let n_reg = self.inner.len();
        let n_bytes = n_reg.div_ceil(8);
        let prep = Arc::clone(&self.inner);
        let packed = maybe_detach(py, n_bytes.max(1) * n_cells, move || {
            prep.mask_healpix_3d_bitpacked(nside, nest, ids_vec.as_deref(), opts)
        })
        .map_err(core_err_to_py)?;
        PyArray1::from_vec(py, packed).reshape([n_bytes, n_cells])
    }

    #[pyo3(signature = (nside, nest=true, cell_ids=None, edge_rule="regionmask", use_overlap_resolution=true, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn mask_healpix_3d_bitpacked_active<'py>(
        &self,
        py: Python<'py>,
        nside: u64,
        nest: bool,
        cell_ids: Option<&Bound<'py, PyAny>>,
        edge_rule: &str,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<(Vec<usize>, Bound<'py, PyArray2<u8>>)> {
        let opts = build_mask_options("planar", edge_rule, true, use_overlap_resolution, parallel)?;
        let ids_vec = extract_healpix_cell_ids(cell_ids)?;
        let n_cells = healpix_n_cells(nside, ids_vec.as_deref())?;
        let prep = Arc::clone(&self.inner);
        let (active, packed) = maybe_detach(py, self.inner.len().max(1) * n_cells, move || {
            prep.mask_healpix_3d_bitpacked_active(nside, nest, ids_vec.as_deref(), opts)
        })
        .map_err(core_err_to_py)?;
        let n_bytes = active.len().div_ceil(8);
        let arr = PyArray1::from_vec(py, packed).reshape([n_bytes, n_cells])?;
        Ok((active, arr))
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
    min_valid_frac: Option<f64>,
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

    if let Some(slice) = c_contiguous_slice(arr) {
        let prep_c = Arc::clone(prep);
        let out_vec = maybe_detach(py, total_elems, || {
            if is_f64 {
                // SAFETY: `is_f64` is true iff `T == f64`.
                let s64 = unsafe {
                    std::slice::from_raw_parts(slice.as_ptr() as *const f64, slice.len())
                };
                if min_valid_frac.is_some() {
                    reduce_rectilinear_f64_slice_mvf(
                        &prep_c,
                        s64,
                        leading_len,
                        lon_slice,
                        lat_slice,
                        w2d,
                        rkind,
                        fractional,
                        min_valid_frac,
                        opts,
                    )
                } else {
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
                }
            } else {
                // SAFETY: `is_f64` is false iff `T == f32`.
                let s32 = unsafe {
                    std::slice::from_raw_parts(slice.as_ptr() as *const f32, slice.len())
                };
                if min_valid_frac.is_some() {
                    reduce_rectilinear_f32_slice_mvf(
                        &prep_c,
                        s32,
                        leading_len,
                        lon_slice,
                        lat_slice,
                        w2d,
                        rkind,
                        fractional,
                        min_valid_frac,
                        opts,
                    )
                } else {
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
            }
        })
        .map_err(PyValueError::new_err)?;
        return PyArray1::from_vec(py, out_vec).reshape(out_shape);
    }

    // Zero-copy parallel strided gather for transposed/sliced arrays `(T, Lon, Lat)`.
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
                min_valid_frac,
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
    min_valid_frac: Option<f64>,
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

    if let Some(slice) = c_contiguous_slice(arr) {
        let prep_c = Arc::clone(prep);
        let out_vec = maybe_detach(
            py,
            total_elems.max(n_cells),
            || -> Result<Vec<f64>, String> {
                let plan = prep_c
                    .build_unstructured_reduction_plan(lon_slice, lat_slice, w1d, false, opts)
                    .map_err(|e| e.to_string())?;
                T::reduce_plan(&plan, slice, leading_len, rkind, min_valid_frac, opts.parallel)
                    .map_err(|e| e.to_string())
            },
        )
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

    let out_vec = maybe_detach(
        py,
        total_elems.max(n_cells),
        move || -> Result<Vec<f64>, String> {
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
                    min_valid_frac,
                    opts.parallel,
                )
            })
        },
    )
    .map_err(PyValueError::new_err)?;
    PyArray1::from_vec(py, out_vec).reshape(out_shape)
}

#[allow(clippy::too_many_arguments)]
fn dispatch_curvilinear_reduce<'py, T: PySampleFloat + numpy::Element>(
    py: Python<'py>,
    prep: &Arc<PreparedRegions>,
    arr: &PyReadonlyArrayDyn<'py, T>,
    lon_slice: &[f64],
    lat_slice: &[f64],
    grid_shape: (usize, usize),
    w2d: Option<&[f64]>,
    rkind: ReductionKind,
    min_valid_frac: Option<f64>,
    opts: MaskOptions,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let (n_lat, n_lon) = grid_shape;
    let n_cells = n_lat * n_lon;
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

    if let Some(slice) = c_contiguous_slice(arr) {
        let prep_c = Arc::clone(prep);
        let out_vec = maybe_detach(
            py,
            total_elems.max(n_cells),
            || -> Result<Vec<f64>, String> {
                let plan = prep_c
                    .build_curvilinear_reduction_plan(
                        lon_slice,
                        lat_slice,
                        (n_lat, n_lon),
                        w2d,
                        false,
                        opts,
                    )
                    .map_err(|e| e.to_string())?;
                T::reduce_plan(&plan, slice, leading_len, rkind, min_valid_frac, opts.parallel)
                    .map_err(|e| e.to_string())
            },
        )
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
    let prep_c = Arc::clone(prep);

    let out_vec = maybe_detach(
        py,
        total_elems.max(n_cells),
        move || -> Result<Vec<f64>, String> {
            let plan = prep_c
                .build_curvilinear_reduction_plan(
                    lon_slice,
                    lat_slice,
                    (n_lat, n_lon),
                    w2d,
                    false,
                    opts,
                )
                .map_err(|e| e.to_string())?;
            let spatial_offsets = rectilinear_spatial_offsets(&plan, n_lon, s_lat, s_lon);
            Ok(unsafe {
                reduce_plan_strided(
                    &plan,
                    base_ptr,
                    &leading_offsets,
                    &spatial_offsets,
                    rkind,
                    min_valid_frac,
                    opts.parallel,
                )
            })
        },
    )
    .map_err(PyValueError::new_err)?;
    PyArray1::from_vec(py, out_vec).reshape(out_shape)
}

// ---------------------------------------------------------------------------
// Built-in Registry & RMXR Pack Loaders
// ---------------------------------------------------------------------------

#[pyfunction]
fn registry_info(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let reg = RegionRegistry::global().map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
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
    let reg = RegionRegistry::global().map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
    Ok(reg.dataset_ids().into_iter().map(str::to_string).collect())
}

#[pyfunction]
fn load_builtin_dataset(
    py: Python<'_>,
    dataset_id: &str,
) -> PyResult<(PyPreparedRegions, Py<PyDict>)> {
    let reg = RegionRegistry::global().map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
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
    let reg = RegionRegistry::from_zstd(&bytes).map_err(|err| {
        PyValueError::new_err(format!("failed to decode RMXR pack '{path}': {err}"))
    })?;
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
    let reg = RegionRegistry::from_zstd(&bytes).map_err(|err| {
        PyValueError::new_err(format!("failed to decode RMXR pack '{path}': {err}"))
    })?;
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

fn write_arena_as_rmxr_v2(
    arena: &RegionArena,
    output_path: &str,
    dataset_id: &str,
    upstream_version: &str,
    crs: &str,
    convert_gcj02: bool,
) -> PyResult<()> {
    let mut arena_copy = arena.clone();
    disambiguate_arena_keys(&mut arena_copy);
    let raw_regions =
        arena_to_raw_regions(&arena_copy, convert_gcj02).map_err(PyValueError::new_err)?;
    let ds = compile_dataset(
        dataset_id,
        upstream_version,
        crs,
        DEFAULT_QUANT_SCALE,
        raw_regions,
    )
    .map_err(|e| PyValueError::new_err(format!("failed to compile RMXR dataset: {e}")))?;
    let bundle = EncodedRegistryBundle { datasets: vec![ds] };
    let zstd_bytes = bundle
        .to_v2_bytes(19)
        .map_err(|e| PyValueError::new_err(format!("failed to encode RMXR v2 bundle: {e}")))?;

    let out_p = Path::new(output_path);
    if let Some(parent) = out_p.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                PyValueError::new_err(format!("failed to create output directory: {e}"))
            })?;
        }
    }
    let tmp_name = format!(
        ".{}.tmp.{}",
        out_p.file_name().and_then(|n| n.to_str()).unwrap_or("pack"),
        std::process::id()
    );
    let tmp_p = out_p.with_file_name(tmp_name);
    fs::write(&tmp_p, &zstd_bytes)
        .map_err(|e| PyValueError::new_err(format!("failed to write '{output_path}': {e}")))?;
    if let Err(e) = fs::rename(&tmp_p, out_p) {
        let _ = fs::remove_file(&tmp_p);
        return Err(PyValueError::new_err(format!(
            "failed to finalize '{output_path}': {e}"
        )));
    }
    Ok(())
}

#[pyfunction]
#[pyo3(signature = (source_path, output_path, dataset_id, upstream_version="1.0", gcj02_to_wgs84=false, number_col=None, name_col=None, abbrev_col=None, iso_col=None))]
#[allow(clippy::too_many_arguments)]
fn compile_rmx_pack_from_file(
    py: Python<'_>,
    source_path: &str,
    output_path: &str,
    dataset_id: &str,
    upstream_version: &str,
    gcj02_to_wgs84: bool,
    number_col: Option<&str>,
    name_col: Option<&str>,
    abbrev_col: Option<&str>,
    iso_col: Option<&str>,
) -> PyResult<()> {
    let src_p = Path::new(source_path);
    let ext = src_p
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    let src_owned = src_p.to_path_buf();
    let out_owned = output_path.to_string();
    let ds_id_owned = dataset_id.to_string();
    let ver_owned = upstream_version.to_string();
    let num_c = number_col.map(str::to_string);
    let name_c = name_col.map(str::to_string);
    let abbr_c = abbrev_col.map(str::to_string);
    let iso_c = iso_col.map(str::to_string);

    py.detach(move || {
        let (arena, _cols) = match ext.as_str() {
            "geojson" | "json" => {
                let text = fs::read_to_string(&src_owned).map_err(|e| {
                    PyValueError::new_err(format!(
                        "failed to read '{}': {e}",
                        src_owned.display()
                    ))
                })?;
                arena_from_geojson(
                    &text,
                    num_c.as_deref(),
                    name_c.as_deref(),
                    abbr_c.as_deref(),
                    iso_c.as_deref(),
                    gcj02_to_wgs84,
                )
                .map_err(PyValueError::new_err)?
            }
            "shp" => arena_from_shapefile(
                &src_owned,
                num_c.as_deref(),
                name_c.as_deref(),
                abbr_c.as_deref(),
                iso_c.as_deref(),
                gcj02_to_wgs84,
            )
            .map_err(PyValueError::new_err)?,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported source format '.{other}' for compile_pack (expected .geojson, .json, or .shp)"
                )));
            }
        };
        write_arena_as_rmxr_v2(&arena, &out_owned, &ds_id_owned, &ver_owned, "EPSG:4326", false)
    })
}

#[pyfunction]
#[pyo3(signature = (prepared, output_path, dataset_id, upstream_version="1.0", crs="EPSG:4326", gcj02_to_wgs84=false))]
fn compile_rmx_pack_from_prepared(
    py: Python<'_>,
    prepared: &PyPreparedRegions,
    output_path: &str,
    dataset_id: &str,
    upstream_version: &str,
    crs: &str,
    gcj02_to_wgs84: bool,
) -> PyResult<()> {
    let prep = Arc::clone(&prepared.inner);
    let out_owned = output_path.to_string();
    let ds_id_owned = dataset_id.to_string();
    let ver_owned = upstream_version.to_string();
    let crs_owned = crs.to_string();

    py.detach(move || {
        write_arena_as_rmxr_v2(
            prep.arena(),
            &out_owned,
            &ds_id_owned,
            &ver_owned,
            &crs_owned,
            gcj02_to_wgs84,
        )
    })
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
    let lon_slice = if let Some(s) = c_contiguous_slice(&lon_arr) {
        s
    } else {
        lon_owned = lon_arr.as_array().iter().copied().collect::<Vec<f64>>();
        lon_owned.as_slice()
    };
    let lat_owned;
    let lat_slice = if let Some(s) = c_contiguous_slice(&lat_arr) {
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
#[pyo3(signature = (nside, nest=true, cell_ids=None))]
fn healpix_centers<'py>(
    py: Python<'py>,
    nside: u64,
    nest: bool,
    cell_ids: Option<&Bound<'py, PyAny>>,
) -> PyResult<HealpixCentersPair<'py>> {
    let ids_vec = extract_healpix_cell_ids(cell_ids)?;
    let n_cells = healpix_n_cells(nside, ids_vec.as_deref())?;
    let (lons, lats) = maybe_detach(py, n_cells, move || {
        core_healpix_centers(nside, nest, ids_vec.as_deref())
    })
    .map_err(core_err_to_py)?;
    Ok((PyArray1::from_vec(py, lons), PyArray1::from_vec(py, lats)))
}

#[pyfunction]
fn core_capabilities(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("area_modes", vec!["planar", "spherical"])?;
    dict.set_item("edge_rules", vec!["regionmask", "inclusive", "all_touched"])?;
    dict.set_item(
        "reduction_kinds",
        vec![
            "mean", "sum", "count", "std", "var", "min", "max", "quantile",
        ],
    )?;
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

fn extract_u8_packed_array<'py>(
    packed: &Bound<'py, PyAny>,
) -> PyResult<(Vec<usize>, usize, Vec<u8>)> {
    let arr = packed.extract::<PyReadonlyArrayDyn<'py, u8>>()?;
    let shape = arr.shape();
    if shape.is_empty() {
        return Err(PyValueError::new_err(
            "bitpacked array must have at least 2 dimensions (bit_plane, *spatial)",
        ));
    }
    let spatial_shape = shape[1..].to_vec();
    let plane: usize = spatial_shape.iter().product();
    let bytes = if let Some(s) = c_contiguous_slice(&arr) {
        s.to_vec()
    } else {
        arr.as_array().iter().copied().collect()
    };
    Ok((spatial_shape, plane, bytes))
}

#[pyfunction]
fn pack_bitmask_3d<'py>(
    py: Python<'py>,
    mask: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
    let (shape, raw_u8): (Vec<usize>, Vec<u8>) =
        if let Ok(arr) = mask.extract::<PyReadonlyArrayDyn<'py, bool>>() {
            let s = arr.shape().to_vec();
            let v: Vec<u8> = if let Some(sl) = c_contiguous_slice(&arr) {
                sl.iter().map(|&b| u8::from(b)).collect()
            } else {
                arr.as_array().iter().map(|&b| u8::from(b)).collect()
            };
            (s, v)
        } else if let Ok(arr) = mask.extract::<PyReadonlyArrayDyn<'py, u8>>() {
            let s = arr.shape().to_vec();
            let v: Vec<u8> = if let Some(sl) = c_contiguous_slice(&arr) {
                sl.to_vec()
            } else {
                arr.as_array().iter().copied().collect()
            };
            (s, v)
        } else {
            return Err(PyValueError::new_err(
                "mask must be a boolean or uint8 NumPy array",
            ));
        };
    if shape.is_empty() {
        return Err(PyValueError::new_err(
            "mask must have shape (n_regions, *spatial_shape)",
        ));
    }
    let n_regions = shape[0];
    let spatial_shape = &shape[1..];
    let plane: usize = spatial_shape.iter().product();
    let packed = maybe_detach(py, raw_u8.len(), move || {
        pack_bool_3d(&raw_u8, n_regions, plane)
    })
    .map_err(core_err_to_py)?;
    let mut out_shape = Vec::with_capacity(1 + spatial_shape.len());
    out_shape.push(n_regions.div_ceil(8));
    out_shape.extend_from_slice(spatial_shape);
    PyArray1::from_vec(py, packed).reshape(IxDyn(&out_shape))
}

#[pyfunction]
fn unpack_bitmask_3d<'py>(
    py: Python<'py>,
    packed: &Bound<'py, PyAny>,
    n_regions: usize,
) -> PyResult<Bound<'py, PyArrayDyn<bool>>> {
    let (spatial_shape, plane, bytes) = extract_u8_packed_array(packed)?;
    let raw = maybe_detach(py, n_regions.max(1) * plane, move || {
        unpack_bitpacked_3d(&bytes, n_regions, plane)
    })
    .map_err(core_err_to_py)?;
    let bools: Vec<bool> = raw.into_iter().map(|v| v != 0).collect();
    let mut out_shape = Vec::with_capacity(1 + spatial_shape.len());
    out_shape.push(n_regions);
    out_shape.extend_from_slice(&spatial_shape);
    PyArray1::from_vec(py, bools).reshape(IxDyn(&out_shape))
}

#[pyfunction]
fn unpack_bitmask_region<'py>(
    py: Python<'py>,
    packed: &Bound<'py, PyAny>,
    n_regions: usize,
    pos: usize,
) -> PyResult<Bound<'py, PyArrayDyn<bool>>> {
    let (spatial_shape, plane, bytes) = extract_u8_packed_array(packed)?;
    let raw = maybe_detach(py, plane, move || {
        unpack_bitpacked_region(&bytes, n_regions, plane, pos)
    })
    .map_err(core_err_to_py)?;
    let bools: Vec<bool> = raw.into_iter().map(|v| v != 0).collect();
    PyArray1::from_vec(py, bools).reshape(IxDyn(&spatial_shape))
}

#[pyfunction]
fn bitmask_to_u64<'py>(
    py: Python<'py>,
    packed: &Bound<'py, PyAny>,
    n_regions: usize,
) -> PyResult<Bound<'py, PyArrayDyn<u64>>> {
    let (spatial_shape, plane, bytes) = extract_u8_packed_array(packed)?;
    let out = maybe_detach(py, plane, move || bitpacked_to_u64(&bytes, n_regions, plane))
        .map_err(core_err_to_py)?;
    PyArray1::from_vec(py, out).reshape(IxDyn(&spatial_shape))
}

#[pyfunction]
fn bitmask_count<'py>(
    py: Python<'py>,
    packed: &Bound<'py, PyAny>,
    n_regions: usize,
) -> PyResult<Bound<'py, PyArrayDyn<u16>>> {
    let (spatial_shape, plane, bytes) = extract_u8_packed_array(packed)?;
    let out = maybe_detach(py, plane, move || bitpacked_count(&bytes, n_regions, plane))
        .map_err(core_err_to_py)?;
    PyArray1::from_vec(py, out).reshape(IxDyn(&spatial_shape))
}

#[pyfunction]
fn bitmask_any<'py>(
    py: Python<'py>,
    packed: &Bound<'py, PyAny>,
    n_regions: usize,
) -> PyResult<Bound<'py, PyArrayDyn<bool>>> {
    let (spatial_shape, plane, bytes) = extract_u8_packed_array(packed)?;
    let raw = maybe_detach(py, plane, move || bitpacked_any(&bytes, n_regions, plane))
        .map_err(core_err_to_py)?;
    let bools: Vec<bool> = raw.into_iter().map(|v| v != 0).collect();
    PyArray1::from_vec(py, bools).reshape(IxDyn(&spatial_shape))
}

#[pyfunction]
#[pyo3(signature = (packed, region_numbers, fill_value=-1))]
fn bitmask_to_2d_i32<'py>(
    py: Python<'py>,
    packed: &Bound<'py, PyAny>,
    region_numbers: Vec<i32>,
    fill_value: i32,
) -> PyResult<Bound<'py, PyArrayDyn<i32>>> {
    let (spatial_shape, plane, bytes) = extract_u8_packed_array(packed)?;
    let out = maybe_detach(py, plane, move || {
        bitpacked_to_2d_i32(&bytes, &region_numbers, plane, fill_value)
    })
    .map_err(core_err_to_py)?;
    PyArray1::from_vec(py, out).reshape(IxDyn(&spatial_shape))
}

#[pymodule]
fn _regionmaskx_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("PAR_WORK_THRESHOLD", PAR_WORK_THRESHOLD)?;
    m.add_class::<PyPreparedRegions>()?;
    m.add_class::<PySparseMask3D>()?;
    m.add_class::<PyReductionPlan>()?;
    m.add_function(wrap_pyfunction!(registry_info, m)?)?;
    m.add_function(wrap_pyfunction!(core_capabilities, m)?)?;
    m.add_function(wrap_pyfunction!(list_builtin_datasets, m)?)?;
    m.add_function(wrap_pyfunction!(load_builtin_dataset, m)?)?;
    m.add_function(wrap_pyfunction!(list_rmx_pack, m)?)?;
    m.add_function(wrap_pyfunction!(load_rmx_pack, m)?)?;
    m.add_function(wrap_pyfunction!(compile_rmx_pack_from_file, m)?)?;
    m.add_function(wrap_pyfunction!(compile_rmx_pack_from_prepared, m)?)?;
    m.add_function(wrap_pyfunction!(gcj02_to_wgs84, m)?)?;
    m.add_function(wrap_pyfunction!(wgs84_to_gcj02, m)?)?;
    m.add_function(wrap_pyfunction!(healpix_centers, m)?)?;
    m.add_function(wrap_pyfunction!(pack_bitmask_3d, m)?)?;
    m.add_function(wrap_pyfunction!(unpack_bitmask_3d, m)?)?;
    m.add_function(wrap_pyfunction!(unpack_bitmask_region, m)?)?;
    m.add_function(wrap_pyfunction!(bitmask_to_u64, m)?)?;
    m.add_function(wrap_pyfunction!(bitmask_count, m)?)?;
    m.add_function(wrap_pyfunction!(bitmask_any, m)?)?;
    m.add_function(wrap_pyfunction!(bitmask_to_2d_i32, m)?)?;
    m.add_function(wrap_pyfunction!(_validate_coord_pair_stub, m)?)?;
    Ok(())
}
