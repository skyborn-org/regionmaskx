//! PyO3 extension module (`regionmaskx._regionmaskx_rs`) exposing the
//! `regionmaskx-core` rasterization engine and `regionmaskx-registry` built-in datasets.

mod geoarrow;
mod ingest;
mod reduce;

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use numpy::{
    IxDyn, PyArray1, PyArray2, PyArray3, PyArrayDyn, PyArrayMethods, PyReadonlyArray1,
    PyReadonlyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyList, PySequence, PyString};
use regionmaskx_core::{
    bitpacked_any, bitpacked_count, bitpacked_to_2d_i32, bitpacked_to_u64,
    curvilinear_quad_areas_km2 as core_curvilinear_quad_areas_km2,
    fill_coastal_halo_f32 as core_fill_coastal_halo_f32,
    fill_coastal_halo_f64 as core_fill_coastal_halo_f64, gcj02_to_wgs84 as core_gcj02_to_wgs84,
    geometry::{infer_cell_edges, infer_curvilinear_bounds, infer_lat_edges},
    healpix::{healpix_centers as core_healpix_centers, npix as core_healpix_npix},
    healpix_cell_area_km2 as core_healpix_cell_area_km2, pack_bool_3d, parallel,
    polygonize::polygonize_2d_mask_to_arena,
    read_fgb_file, rectilinear_cell_areas_km2 as core_rectilinear_cell_areas_km2,
    unpack_bitpacked_3d, unpack_bitpacked_region, validate_explicit_1d_bounds,
    validate_min_valid_frac, wgs84_to_gcj02 as core_wgs84_to_gcj02,
    write_fgb_polygons as core_write_fgb_polygons, AreaMode, CoreError, EdgeRule, FgbCrs,
    FgbPropValue, MaskOptions, PreparedRegions, ReductionKind, ReductionPlan, RegionArena,
    SparseMask3D,
};
use regionmaskx_defc::{
    compile_dataset, DatasetHeader, EncodedRegistryBundle, DEFAULT_QUANT_SCALE,
};
use regionmaskx_registry::RegionRegistry;

use crate::ingest::{
    arena_from_encoded_dataset, arena_from_geojson, arena_from_py_geometries, arena_from_shapefile,
    arena_from_wkb_list, arena_subset, arena_to_raw_regions, arena_union, disambiguate_arena_keys,
    push_region_parts, MetadataColumns, RawPart,
};
use crate::reduce::{
    compute_leading_offsets, rectilinear_spatial_offsets, reduce_plan_arg_extrema_strided,
    reduce_plan_multi_strided, reduce_plan_partial_mean_strided, reduce_plan_strided,
    reduce_rectilinear_f32_slice, reduce_rectilinear_f32_slice_mvf, reduce_rectilinear_f64_slice,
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
// SAFETY: Each Rayon worker writes to disjoint index ranges owned by this allocation.
unsafe impl<T> Sync for SendMutPtr<T> {}

impl<T> SendMutPtr<T> {
    #[inline]
    unsafe fn as_mut_slice<'a>(&self, len: usize) -> &'a mut [T] {
        // SAFETY: Caller guarantees `self.0` points to a uniquely owned buffer of `len` elements.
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

enum InitErr {
    Value(String),
    Key(String),
    Runtime(String),
    Core(CoreError),
}

impl InitErr {
    #[inline]
    fn into_py(self) -> PyErr {
        match self {
            Self::Value(m) => PyValueError::new_err(m),
            Self::Key(m) => PyKeyError::new_err(m),
            Self::Runtime(m) => PyRuntimeError::new_err(m),
            Self::Core(e) => core_err_to_py(e),
        }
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
        "skew" => ReductionKind::Skew,
        "kurtosis" => ReductionKind::Kurtosis,
        "argmin" => ReductionKind::ArgMin,
        "argmax" => ReductionKind::ArgMax,
        "weight_sum" => ReductionKind::WeightSum,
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
                let raw: f64 = rest
                    .parse()
                    .map_err(|_| PyValueError::new_err(format!("invalid reduction kind '{s}'")))?;
                let qv = if raw > 1.0 && raw <= 100.0 {
                    raw / 100.0
                } else {
                    raw
                };
                ReductionKind::Quantile { q: qv }
            } else if let Some(rest) = low.strip_prefix('p') {
                let raw: f64 = rest
                    .parse()
                    .map_err(|_| PyValueError::new_err(format!("invalid reduction kind '{s}'")))?;
                ReductionKind::Quantile { q: raw / 100.0 }
            } else {
                return Err(PyValueError::new_err(format!(
                    "invalid reduction kind '{s}'; expected 'mean', 'sum', 'count', 'std', 'var', 'min', 'max', 'median', 'quantile', 'skew', 'kurtosis', 'argmin', 'argmax', or 'weight_sum'"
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
type ArgExtremaOut<'py> = (Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<i64>>);
type MaskPointsOut<'py> = (Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f64>>);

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
    header: &DatasetHeader,
    extra: Option<&MetadataColumns>,
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("dataset_id", &header.dataset_id)?;
    d.set_item("upstream_version", &header.upstream_version)?;
    d.set_item("crs", &header.crs)?;
    d.set_item("quant_scale", header.quant_scale)?;
    let hex_digest: String = header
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
        parallel::par_for_each_chunk_mut_and_ref(
            dst,
            PAR_WORK_THRESHOLD,
            indices,
            PAR_WORK_THRESHOLD,
            |_, out_c, idx_c| {
                for (out, &idx) in out_c.iter_mut().zip(idx_c.iter()) {
                    *out = convert(idx);
                }
            },
        );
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
        parallel::par_for_each_chunk_mut(indices, PAR_WORK_THRESHOLD, |_, chunk| {
            for v in chunk.iter_mut() {
                *v = convert(*v);
            }
        });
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
        parallel::par_for_each_chunk_mut_and_ref(
            dst,
            PAR_WORK_THRESHOLD,
            indices,
            PAR_WORK_THRESHOLD,
            |_, out_c, idx_c| {
                for (out, &idx) in out_c.iter_mut().zip(idx_c.iter()) {
                    *out = convert(idx);
                }
            },
        );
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

#[inline]
fn extract_1d_f64_cow<'a>(arr: &'a PyReadonlyArray1<'_, f64>) -> Cow<'a, [f64]> {
    if let Ok(s) = arr.as_slice() {
        Cow::Borrowed(s)
    } else {
        Cow::Owned(arr.as_array().to_vec())
    }
}

#[inline]
fn extract_2d_f64_cow<'a>(arr: &'a PyReadonlyArray2<'_, f64>) -> Cow<'a, [f64]> {
    if let Some(s) = c_contiguous_slice_2d(arr) {
        Cow::Borrowed(s)
    } else {
        Cow::Owned(arr.as_array().iter().copied().collect())
    }
}

struct PreparedCurvilinearInput<'a> {
    shape: (usize, usize),
    opts: MaskOptions,
    lon: Cow<'a, [f64]>,
    lat: Cow<'a, [f64]>,
}

fn prepare_curvilinear_input<'a>(
    lon: &'a PyReadonlyArray2<'_, f64>,
    lat: &'a PyReadonlyArray2<'_, f64>,
    area_mode: &str,
    edge_rule: &str,
    wrap_lon: bool,
    use_overlap_resolution: bool,
    parallel: bool,
) -> PyResult<PreparedCurvilinearInput<'a>> {
    let shape = lon.shape();
    if shape != lat.shape() {
        return Err(PyValueError::new_err(format!(
            "curvilinear lon shape {:?} != lat shape {:?}",
            shape,
            lat.shape()
        )));
    }
    let opts = build_mask_options(
        area_mode,
        edge_rule,
        wrap_lon,
        use_overlap_resolution,
        parallel,
    )?;
    Ok(PreparedCurvilinearInput {
        shape: (shape[0], shape[1]),
        opts,
        lon: extract_2d_f64_cow(lon),
        lat: extract_2d_f64_cow(lat),
    })
}

struct PreparedUnstructuredInput<'a> {
    n_cells: usize,
    opts: MaskOptions,
    lon: Cow<'a, [f64]>,
    lat: Cow<'a, [f64]>,
}

fn prepare_unstructured_input<'a>(
    lon: &'a PyReadonlyArray1<'_, f64>,
    lat: &'a PyReadonlyArray1<'_, f64>,
    area_mode: &str,
    edge_rule: &str,
    wrap_lon: bool,
    use_overlap_resolution: bool,
    parallel: bool,
) -> PyResult<PreparedUnstructuredInput<'a>> {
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
    Ok(PreparedUnstructuredInput {
        n_cells,
        opts,
        lon: extract_1d_f64_cow(lon),
        lat: extract_1d_f64_cow(lat),
    })
}

struct PreparedRectilinearFracInput<'a> {
    opts: MaskOptions,
    lon: Cow<'a, [f64]>,
    lat: Cow<'a, [f64]>,
    n_lat: usize,
    n_lon: usize,
    lon_b: Option<Vec<f64>>,
    lat_b: Option<Vec<f64>>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "rectilinear fractional FFI prep helper takes lon/lat arrays, optional bounds, wrap, area mode, and grid options"
)]
fn prepare_rectilinear_frac_input<'a>(
    lon: &'a PyReadonlyArray1<'_, f64>,
    lat: &'a PyReadonlyArray1<'_, f64>,
    area_mode: &str,
    edge_rule: &str,
    wrap_lon: bool,
    use_overlap_resolution: bool,
    parallel: bool,
    lon_b: Option<&Bound<'_, PyAny>>,
    lat_b: Option<&Bound<'_, PyAny>>,
) -> PyResult<PreparedRectilinearFracInput<'a>> {
    let opts = build_mask_options(
        area_mode,
        edge_rule,
        wrap_lon,
        use_overlap_resolution,
        parallel,
    )?;
    let lon = extract_1d_f64_cow(lon);
    let lat = extract_1d_f64_cow(lat);
    let n_lat = lat.len();
    let n_lon = lon.len();
    let lon_b = extract_optional_bounds_1d(lon_b, n_lon, "lon_b")?;
    let lat_b = extract_optional_bounds_1d(lat_b, n_lat, "lat_b")?;
    Ok(PreparedRectilinearFracInput {
        opts,
        lon,
        lat,
        n_lat,
        n_lon,
        lon_b,
        lat_b,
    })
}

struct PreparedReductionInput<'a> {
    rkind: ReductionKind,
    mvf: Option<f64>,
    opts: MaskOptions,
    lon: Cow<'a, [f64]>,
    lat: Cow<'a, [f64]>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "reduction FFI prep helper validates data, optional weights, kind, ddof, quantiles, min_valid_frac, and parallel flag"
)]
fn prepare_reduction_input<'a>(
    lon: &'a PyReadonlyArray1<'_, f64>,
    lat: &'a PyReadonlyArray1<'_, f64>,
    kind: &str,
    area_mode: &str,
    edge_rule: &str,
    wrap_lon: bool,
    use_overlap_resolution: bool,
    ddof: u8,
    q: Option<f64>,
    min_valid_frac: Option<f64>,
    parallel: bool,
) -> PyResult<PreparedReductionInput<'a>> {
    let rkind = parse_reduction_kind(kind, ddof, q)?;
    let mvf = validate_min_valid_frac(min_valid_frac).map_err(core_err_to_py)?;
    let opts = build_mask_options(
        area_mode,
        edge_rule,
        wrap_lon,
        use_overlap_resolution,
        parallel,
    )?;
    Ok(PreparedReductionInput {
        rkind,
        mvf,
        opts,
        lon: extract_1d_f64_cow(lon),
        lat: extract_1d_f64_cow(lat),
    })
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
    let (shape, vec): (Vec<usize>, Vec<f64>) =
        if let Ok(arr) = val.extract::<PyReadonlyArrayDyn<'_, f64>>() {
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
        let vals = arr
            .as_array()
            .iter()
            .map(|&v| i64::from(u8::from(v)))
            .collect();
        return Ok((lead_s, lead_l, vals, nodata));
    }
    let convert_float = |shape: &[usize],
                         iter: Box<dyn Iterator<Item = f64> + '_>|
     -> PyResult<CategoricalI64Payload> {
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
                iter.next().ok_or_else(|| {
                    PyRuntimeError::new_err("internal value_counts length mismatch")
                })?,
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 classmethod mirrors Python from_dense_mask_i32 signature for reduction plan construction"
    )]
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

    #[classmethod]
    #[pyo3(signature = (packed, n_regions, grid_kind="rectilinear", lat=None, weights=None, cos_lat=false))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 classmethod mirrors Python from_bitpacked_mask signature for reduction plan construction"
    )]
    fn from_bitpacked_mask(
        _cls: &Bound<'_, pyo3::types::PyType>,
        py: Python<'_>,
        packed: &Bound<'_, PyAny>,
        n_regions: usize,
        grid_kind: &str,
        lat: Option<&Bound<'_, PyAny>>,
        weights: Option<&Bound<'_, PyAny>>,
        cos_lat: bool,
    ) -> PyResult<Self> {
        let (spatial_shape, _plane, bytes) = extract_u8_packed_array(packed)?;
        let lat_vec = extract_optional_f64_vec(lat, "lat")?;
        let w_vec = extract_optional_f64_vec(weights, "weights")?;
        let total = bytes.len();
        let shape_c = spatial_shape.clone();
        let plan = maybe_detach(py, total, move || {
            ReductionPlan::from_bitpacked_mask(
                &bytes,
                n_regions,
                &shape_c,
                lat_vec.as_deref(),
                w_vec.as_deref(),
                cos_lat,
            )
        })
        .map_err(core_err_to_py)?;
        Ok(Self {
            inner: Arc::new(plan),
            grid_kind: grid_kind.to_string(),
            grid_shape: spatial_shape,
        })
    }

    #[classmethod]
    #[pyo3(signature = (sparse, grid_kind="rectilinear", lat=None, weights=None, cos_lat=false, active_rows=None))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 classmethod mirrors Python from_sparse_mask signature for reduction plan construction"
    )]
    fn from_sparse_mask(
        _cls: &Bound<'_, pyo3::types::PyType>,
        py: Python<'_>,
        sparse: &PySparseMask3D,
        grid_kind: &str,
        lat: Option<&Bound<'_, PyAny>>,
        weights: Option<&Bound<'_, PyAny>>,
        cos_lat: bool,
        active_rows: Option<Vec<usize>>,
    ) -> PyResult<Self> {
        let lat_vec = extract_optional_f64_vec(lat, "lat")?;
        let w_vec = extract_optional_f64_vec(weights, "weights")?;
        let sp = Arc::clone(&sparse.inner);
        let spatial_shape = vec![sp.n_lat, sp.n_lon];
        let work = sp.nnz().max(sp.n_regions);
        let plan = maybe_detach(py, work, move || {
            if let Some(rows) = active_rows {
                let subset = sp.select_rows(&rows)?;
                ReductionPlan::from_sparse_mask(
                    &subset,
                    lat_vec.as_deref(),
                    w_vec.as_deref(),
                    cos_lat,
                )
            } else {
                ReductionPlan::from_sparse_mask(&sp, lat_vec.as_deref(), w_vec.as_deref(), cos_lat)
            }
        })
        .map_err(core_err_to_py)?;
        Ok(Self {
            inner: Arc::new(plan),
            grid_kind: grid_kind.to_string(),
            grid_shape: spatial_shape,
        })
    }

    #[pyo3(signature = (meta_json=None))]
    fn to_rmxp_bytes<'py>(
        &self,
        py: Python<'py>,
        meta_json: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let user_meta = match meta_json {
            None => "{}".to_string(),
            Some(obj) if obj.is_none() => "{}".to_string(),
            Some(obj) => {
                if let Ok(s) = obj.cast::<PyString>() {
                    s.to_str()?.to_owned()
                } else if let Ok(b) = obj.cast::<PyBytes>() {
                    std::str::from_utf8(b.as_bytes())
                        .map_err(|e| {
                            PyValueError::new_err(format!("invalid UTF-8 meta_json: {e}"))
                        })?
                        .to_owned()
                } else if let Ok(ba) = obj.cast::<PyByteArray>() {
                    // SAFETY: GIL is held while reading bytearray slice without re-entering Python.
                    let slice = unsafe { ba.as_bytes() };
                    std::str::from_utf8(slice)
                        .map_err(|e| {
                            PyValueError::new_err(format!("invalid UTF-8 meta_json: {e}"))
                        })?
                        .to_owned()
                } else {
                    return Err(PyValueError::new_err(
                        "meta_json must be a UTF-8 str or bytes",
                    ));
                }
            }
        };
        let envelope = serde_json::json!({
            "__rmxp_v": 1u32,
            "grid_kind": self.grid_kind,
            "grid_shape": self.grid_shape,
            "meta": user_meta,
        });
        let env_bytes = serde_json::to_vec(&envelope).map_err(|e| {
            PyValueError::new_err(format!("failed to serialize RMXP metadata: {e}"))
        })?;
        let pl = Arc::clone(&self.inner);
        let work = pl.nnz().saturating_mul(12).max(env_bytes.len());
        let out_bytes = maybe_detach(py, work, move || pl.to_rmxp_bytes(&env_bytes));
        Ok(PyBytes::new(py, &out_bytes))
    }

    #[classmethod]
    #[pyo3(signature = (data, grid_kind="unknown", grid_shape=None))]
    fn from_rmxp_bytes(
        _cls: &Bound<'_, pyo3::types::PyType>,
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        grid_kind: &str,
        grid_shape: Option<Vec<usize>>,
    ) -> PyResult<(Self, String)> {
        let (plan, raw_meta) = if let Ok(b) = data.cast::<PyBytes>() {
            let slice = b.as_bytes();
            let len = slice.len();
            let ptr = SendConstPtr(slice.as_ptr());
            maybe_detach(py, len, move || {
                let ptr = ptr;
                // SAFETY: `b` stays alive and immutable on the stack for the duration of `maybe_detach`.
                let s = unsafe { std::slice::from_raw_parts(ptr.0, len) };
                ReductionPlan::from_rmxp_bytes(s)
            })
            .map_err(core_err_to_py)?
        } else {
            let buf = PyBuffer::<u8>::get(data)?;
            let len = buf.item_count();
            if len == 0 {
                return Err(PyValueError::new_err(
                    "RMXP buffer too short for header and checksum",
                ));
            }
            let nn = buf.as_slice_ptr().ok_or_else(|| {
                PyValueError::new_err("RMXP buffer must be C-contiguous uint8 bytes")
            })?;
            // SAFETY: `buf` pins the Python buffer protocol view until dropped below after `maybe_detach`.
            let slice = unsafe { nn.as_ref() };
            let ptr = SendConstPtr(slice.as_ptr());
            let res = maybe_detach(py, len, move || {
                let ptr = ptr;
                // SAFETY: `buf` keeps backing memory alive and readable for the duration of `maybe_detach`.
                let s = unsafe { std::slice::from_raw_parts(ptr.0, len) };
                ReductionPlan::from_rmxp_bytes(s)
            })
            .map_err(core_err_to_py)?;
            drop(buf);
            res
        };

        let raw_str = String::from_utf8(raw_meta)
            .map_err(|e| PyValueError::new_err(format!("RMXP metadata is not valid UTF-8: {e}")))?;

        let mut eff_kind = grid_kind.to_string();
        let mut eff_shape = grid_shape.unwrap_or_default();
        let mut out_meta = raw_str.clone();

        if let Ok(serde_json::Value::Object(map)) =
            serde_json::from_str::<serde_json::Value>(&raw_str)
        {
            let is_envelope = map.get("__rmxp_v").and_then(|v| v.as_u64()) == Some(1)
                && map.get("meta").is_some_and(|v| v.is_string());
            if is_envelope {
                if let Some(meta_str) = map.get("meta").and_then(|v| v.as_str()) {
                    out_meta = meta_str.to_owned();
                }
            }
            if eff_kind == "unknown" {
                if let Some(k) = map.get("grid_kind").and_then(|v| v.as_str()) {
                    eff_kind = k.to_owned();
                }
            }
            if eff_shape.is_empty() {
                if let Some(arr) = map.get("grid_shape").and_then(|v| v.as_array()) {
                    let mut parsed_shape = Vec::with_capacity(arr.len());
                    let mut all_ok = true;
                    for item in arr {
                        if let Some(dim) = item.as_u64().and_then(|d| usize::try_from(d).ok()) {
                            parsed_shape.push(dim);
                        } else {
                            all_ok = false;
                            break;
                        }
                    }
                    if all_ok {
                        eff_shape = parsed_shape;
                    }
                }
            }
        }

        Ok((
            Self {
                inner: Arc::new(plan),
                grid_kind: eff_kind,
                grid_shape: eff_shape,
            },
            out_meta,
        ))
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 ReductionPlan.reduce method mirrors Python signature with data, kind, ddof, quantiles, min_valid_frac, and parallel"
    )]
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

    #[pyo3(signature = (data, is_max=true, min_valid_frac=None, parallel=true))]
    fn reduce_arg_extrema<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
        is_max: bool,
        min_valid_frac: Option<f64>,
        parallel: bool,
    ) -> PyResult<ArgExtremaOut<'py>> {
        let mvf = validate_min_valid_frac(min_valid_frac).map_err(core_err_to_py)?;
        if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, f64>>() {
            return dispatch_plan_arg_extrema(
                py,
                &self.inner,
                &self.grid_shape,
                &arr,
                is_max,
                mvf,
                parallel,
            );
        }
        if let Ok(arr) = data.extract::<PyReadonlyArrayDyn<'_, f32>>() {
            return dispatch_plan_arg_extrema(
                py,
                &self.inner,
                &self.grid_shape,
                &arr,
                is_max,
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

fn compute_spatial_offsets(
    plan: &ReductionPlan,
    grid_shape: &[usize],
    spatial_strides: &[isize],
) -> Vec<isize> {
    match grid_shape.len() {
        1 => unstructured_spatial_offsets(plan, spatial_strides[0]),
        2 => {
            rectilinear_spatial_offsets(plan, grid_shape[1], spatial_strides[0], spatial_strides[1])
        }
        nd => {
            let mut offsets = Vec::with_capacity(plan.nnz());
            for &cell in &plan.cell_indices {
                let mut rem = cell as usize;
                let mut off = 0isize;
                for d in (0..nd).rev() {
                    let dim = grid_shape[d];
                    let coord = rem % dim;
                    rem /= dim;
                    off += (coord as isize) * spatial_strides[d];
                }
                offsets.push(off);
            }
            offsets
        }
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
    let spatial_offsets = compute_spatial_offsets(plan, grid_shape, &strides[ndim - sdim..]);
    let base_ptr = SendConstPtr(view.as_ptr());
    let pl = Arc::clone(plan);

    let out_vec = maybe_detach(py, total_elems, move || match rkind {
        Some(k) => {
            // SAFETY: `base_ptr` + `leading_offsets`/`spatial_offsets` address valid immutable `arr` elements.
            unsafe {
                reduce_plan_strided(
                    &pl,
                    base_ptr,
                    &leading_offsets,
                    &spatial_offsets,
                    k,
                    min_valid_frac,
                    parallel,
                )
            }
        }
        None => {
            // SAFETY: `base_ptr` + `leading_offsets`/`spatial_offsets` address valid immutable `arr` elements.
            unsafe {
                reduce_plan_partial_mean_strided(
                    &pl,
                    base_ptr,
                    &leading_offsets,
                    &spatial_offsets,
                    parallel,
                )
            }
        }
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
            T::reduce_plan_multi(
                &pl,
                slice,
                leading_len,
                &kinds_owned,
                min_valid_frac,
                parallel,
            )
        })
        .map_err(core_err_to_py)?;
        return PyArray1::from_vec(py, out_vec).reshape(out_shape);
    }

    let view = arr.as_array();
    let strides = view.strides();
    let ndim = shape.len();
    let leading_offsets = compute_leading_offsets(leading_shape, &strides[..ndim - sdim]);
    let spatial_offsets = compute_spatial_offsets(plan, grid_shape, &strides[ndim - sdim..]);
    let base_ptr = SendConstPtr(view.as_ptr());
    let pl = Arc::clone(plan);
    let kinds_owned = rkinds.to_vec();

    // SAFETY: `base_ptr` + `leading_offsets`/`spatial_offsets` address valid immutable `arr` elements.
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

fn dispatch_plan_arg_extrema<'py, T: PySampleFloat + numpy::Element>(
    py: Python<'py>,
    plan: &Arc<ReductionPlan>,
    grid_shape: &[usize],
    arr: &PyReadonlyArrayDyn<'py, T>,
    is_max: bool,
    min_valid_frac: Option<f64>,
    parallel: bool,
) -> PyResult<ArgExtremaOut<'py>> {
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
    out_shape.push(plan.n_regions);
    let total_elems = arr.len();

    let (vals, idxs) = if let Some(slice) = c_contiguous_slice(arr) {
        let pl = Arc::clone(plan);
        maybe_detach(py, total_elems, move || {
            T::reduce_plan_arg_extrema(&pl, slice, leading_len, is_max, min_valid_frac, parallel)
        })
        .map_err(core_err_to_py)?
    } else {
        let view = arr.as_array();
        let strides = view.strides();
        let ndim = shape.len();
        let leading_offsets = compute_leading_offsets(leading_shape, &strides[..ndim - sdim]);
        let spatial_offsets = compute_spatial_offsets(plan, grid_shape, &strides[ndim - sdim..]);
        let base_ptr = SendConstPtr(view.as_ptr());
        let pl = Arc::clone(plan);
        // SAFETY: `base_ptr` + `leading_offsets`/`spatial_offsets` address valid immutable `arr` elements.
        maybe_detach(py, total_elems, move || unsafe {
            reduce_plan_arg_extrema_strided(
                &pl,
                base_ptr,
                &leading_offsets,
                &spatial_offsets,
                is_max,
                min_valid_frac,
                parallel,
            )
        })
    };

    let val_arr = PyArray1::from_vec(py, vals).reshape(out_shape.clone())?;
    let idx_arr = PyArray1::from_vec(py, idxs).reshape(out_shape)?;
    Ok((val_arr, idx_arr))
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
        // SAFETY: `out` is uniquely owned and `PyArray3::zeros` initializes a contiguous buffer.
        let dst_ptr = SendMutPtr(unsafe { out.as_slice_mut()? }.as_mut_ptr());
        let sparse = Arc::clone(&self.inner);
        maybe_detach(py, n_reg * plane, move || {
            // SAFETY: `dst_ptr` uniquely covers `n_reg * plane` bytes until `maybe_detach` returns.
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
        // SAFETY: `out` is uniquely owned and `PyArray3::zeros` initializes a contiguous buffer.
        let dst_ptr = SendMutPtr(unsafe { out.as_slice_mut()? }.as_mut_ptr());
        let sparse = Arc::clone(&self.inner);
        maybe_detach(py, n_reg * plane, move || {
            // SAFETY: `dst_ptr` uniquely covers `n_reg * plane` elements until `maybe_detach` returns.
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 FastReductionPlan.reduce method mirrors Python signature with data, weights, kind, ddof, quantiles, and parallel"
    )]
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
        // SAFETY: `base_ptr` + `leading_offsets`/`spatial_offsets` address valid immutable `arr` elements.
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
    fn from_arena_inner(arena: RegionArena) -> Result<Self, CoreError> {
        let numbers: Vec<i32> = arena.regions.iter().map(|r| r.number).collect();
        let prepared = PreparedRegions::new(arena)?;
        Ok(Self {
            inner: Arc::new(prepared),
            cached_numbers: Arc::new(numbers),
        })
    }

    fn from_arena(py: Python<'_>, arena: RegionArena) -> PyResult<Self> {
        let work_elems = arena.lons.len();
        maybe_detach(py, work_elems, move || Self::from_arena_inner(arena)).map_err(core_err_to_py)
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
            .spatial_index()
            .region_bboxes(self.inner.arena())
            .into_iter()
            .map(|b| (b.min_lon, b.min_lat, b.max_lon, b.max_lat))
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

    /// Returns `True` if any two regions have overlapping 2D polygon interiors.
    fn has_overlap(&self, py: Python<'_>) -> bool {
        if self.inner.len() <= 1 {
            return false;
        }
        let inner = Arc::clone(&self.inner);
        if inner.spatial_index().parts().len() > 64 {
            py.detach(move || inner.has_overlap())
        } else {
            inner.has_overlap()
        }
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 classmethod signature mirrors Python Regions.from_geo_interfaces parameters plus cls and py token"
    )]
    fn from_geo_interfaces(
        _cls: &Bound<'_, pyo3::types::PyType>,
        py: Python<'_>,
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
        Self::from_arena(py, arena)
    }

    #[classmethod]
    #[pyo3(signature = (wkb_list, numbers, names, abbrevs, iso_a3s=None, gcj02=false))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 classmethod signature mirrors Python Regions.from_wkb parameters plus cls and py token"
    )]
    fn from_wkb(
        _cls: &Bound<'_, pyo3::types::PyType>,
        py: Python<'_>,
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
        py.detach(move || {
            let refs: Vec<&[u8]> = wkb_list.iter().map(|v| v.as_slice()).collect();
            let arena = arena_from_wkb_list(&refs, &numbers, &names, &abbrevs, &iso, gcj02)
                .map_err(InitErr::Value)?;
            Self::from_arena_inner(arena).map_err(InitErr::Core)
        })
        .map_err(InitErr::into_py)
    }

    #[classmethod]
    #[pyo3(signature = (geojson_str, number_col=None, name_col=None, abbrev_col=None, iso_col=None, gcj02=false))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 classmethod mirrors Python from_geojson signature with metadata column overrides and GCJ-02 flag"
    )]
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
        let (prep, cols) = py
            .detach(|| {
                let (arena, cols) = arena_from_geojson(
                    geojson_str,
                    number_col,
                    name_col,
                    abbrev_col,
                    iso_col,
                    gcj02,
                )
                .map_err(InitErr::Value)?;
                let prep = Self::from_arena_inner(arena).map_err(InitErr::Core)?;
                Ok((prep, cols))
            })
            .map_err(InitErr::into_py)?;
        let mdict = metadata_cols_to_py(py, &cols)?;
        Ok((prep, mdict))
    }

    #[classmethod]
    #[pyo3(signature = (path, number_col=None, name_col=None, abbrev_col=None, iso_col=None, gcj02=false))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 classmethod mirrors Python from_shapefile signature with metadata column overrides and GCJ-02 flag"
    )]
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
        let (prep, cols) = py
            .detach(|| {
                let (arena, cols) =
                    arena_from_shapefile(p, number_col, name_col, abbrev_col, iso_col, gcj02)
                        .map_err(InitErr::Value)?;
                let prep = Self::from_arena_inner(arena).map_err(InitErr::Core)?;
                Ok((prep, cols))
            })
            .map_err(InitErr::into_py)?;
        let mdict = metadata_cols_to_py(py, &cols)?;
        Ok((prep, mdict))
    }

    #[classmethod]
    #[pyo3(signature = (path, bbox=None, number_col=None, name_col=None, abbrev_col=None, iso_col=None, gcj02=false))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 classmethod mirrors Python from_fgb signature with metadata column overrides and GCJ-02 flag"
    )]
    fn from_fgb<'py>(
        _cls: &Bound<'py, pyo3::types::PyType>,
        py: Python<'py>,
        path: &str,
        bbox: Option<[f64; 4]>,
        number_col: Option<&str>,
        name_col: Option<&str>,
        abbrev_col: Option<&str>,
        iso_col: Option<&str>,
        gcj02: bool,
    ) -> PyResult<(Self, Option<String>, Py<PyDict>)> {
        let p = Path::new(path).to_path_buf();
        let num_c = number_col.map(str::to_owned);
        let name_c = name_col.map(str::to_owned);
        let abbr_c = abbrev_col.map(str::to_owned);
        let iso_c = iso_col.map(str::to_owned);
        let (prep, crs_opt, cols) = py
            .detach(move || {
                let (arena, crs_opt, cols) = arena_from_fgb_path(
                    &p,
                    bbox,
                    num_c.as_deref(),
                    name_c.as_deref(),
                    abbr_c.as_deref(),
                    iso_c.as_deref(),
                    gcj02,
                )
                .map_err(InitErr::Value)?;
                let prep = Self::from_arena_inner(arena).map_err(InitErr::Core)?;
                Ok((prep, crs_opt, cols))
            })
            .map_err(InitErr::into_py)?;
        let mdict = metadata_cols_to_py(py, &cols)?;
        Ok((prep, crs_opt, mdict))
    }

    #[classmethod]
    #[pyo3(signature = (obj, geom_col=None, number_col=None, name_col=None, abbrev_col=None, iso_col=None, gcj02=false))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 classmethod mirrors Python from_geoarrow signature with metadata column overrides and GCJ-02 flag"
    )]
    fn from_geoarrow<'py>(
        _cls: &Bound<'py, pyo3::types::PyType>,
        py: Python<'py>,
        obj: &Bound<'py, PyAny>,
        geom_col: Option<&str>,
        number_col: Option<&str>,
        name_col: Option<&str>,
        abbrev_col: Option<&str>,
        iso_col: Option<&str>,
        gcj02: bool,
    ) -> PyResult<(Self, Option<String>, Py<PyDict>)> {
        let (arena, crs_opt, cols) = crate::geoarrow::arena_from_geoarrow_py_with_cols(
            py, obj, geom_col, number_col, name_col, abbrev_col, iso_col, gcj02,
        )?;
        let prep = Self::from_arena(py, arena)?;
        let mdict = metadata_cols_to_py(py, &cols)?;
        Ok((prep, crs_opt, mdict))
    }

    fn subset(&self, py: Python<'_>, indices: Vec<usize>) -> PyResult<Self> {
        let inner = Arc::clone(&self.inner);
        let work_elems = inner.arena().lons.len();
        maybe_detach(py, work_elems, move || {
            let arena = arena_subset(inner.arena(), &indices).map_err(InitErr::Value)?;
            Self::from_arena_inner(arena).map_err(InitErr::Core)
        })
        .map_err(InitErr::into_py)
    }

    fn union(&self, py: Python<'_>, other: &Self, numbers: Vec<i32>) -> PyResult<Self> {
        let left = Arc::clone(&self.inner);
        let right = Arc::clone(&other.inner);
        let work_elems = left.arena().lons.len() + right.arena().lons.len();
        maybe_detach(py, work_elems, move || {
            let arena =
                arena_union(left.arena(), right.arena(), &numbers).map_err(InitErr::Value)?;
            Self::from_arena_inner(arena).map_err(InitErr::Core)
        })
        .map_err(InitErr::into_py)
    }

    #[classmethod]
    #[pyo3(signature = (mask, lon, lat, lon_b=None, lat_b=None, fill_value=-1, simplify_tol=None))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 classmethod mirrors Python from_mask_2d signature for polygonizing raster masks into regions"
    )]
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
        let (labels, prep) = maybe_detach(py, total, move || {
            let (labels, arena) = polygonize_2d_mask_to_arena(
                &mask_vec,
                (n_lat, n_lon),
                &lon_edges,
                &lat_edges,
                fill_value,
                simplify_tol,
            )?;
            let prep = Self::from_arena_inner(arena)?;
            Ok((labels, prep))
        })
        .map_err(core_err_to_py)?;
        Ok((labels, prep))
    }

    // -----------------------------------------------------------------------
    // 1D Rectilinear masking
    // -----------------------------------------------------------------------

    #[pyo3(signature = (lon, lat, map_numbers=true, fill_value=-1, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, min_frac=None))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python rectilinear i16 masking signature with wrap, overlap, and parallel options"
    )]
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
        // SAFETY: `out` is uniquely owned and fully overwritten by `map_indices_to_i16` before return.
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
            // SAFETY: `dst_ptr` uniquely covers `n_cells` elements until `maybe_detach` returns.
            let dst = unsafe { dst_ptr.as_mut_slice(n_cells) };
            map_indices_to_i16(&raw, &numbers, map_numbers, fill_value, dst, opts.parallel)
        })
        .map_err(PyValueError::new_err)?;

        Ok(out)
    }

    #[pyo3(signature = (lon, lat, map_numbers=true, fill_value=-1, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, min_frac=None))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python rectilinear i32 masking signature with wrap, overlap, and parallel options"
    )]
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python rectilinear f64 masking signature with wrap, overlap, and parallel options"
    )]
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
        // SAFETY: `out` is uniquely owned and fully overwritten by `map_indices_to_f64` before return.
        let out = unsafe { PyArray2::<f64>::new(py, [n_lat, n_lon], false) };
        let dst_ptr = SendMutPtr(out.data());
        let prep = Arc::clone(&self.inner);
        let numbers = Arc::clone(&self.cached_numbers);

        maybe_detach(py, n_cells, move || -> Result<(), CoreError> {
            let raw = match min_frac {
                Some(mf) => prep.mask_rectilinear_i32_min_frac(lon_slice, lat_slice, mf, opts)?,
                None => prep.mask_rectilinear_i32(lon_slice, lat_slice, opts)?,
            };
            // SAFETY: `dst_ptr` uniquely covers `n_cells` elements until `maybe_detach` returns.
            let dst = unsafe { dst_ptr.as_mut_slice(n_cells) };
            map_indices_to_f64(&raw, &numbers, map_numbers, dst, opts.parallel);
            Ok(())
        })
        .map_err(core_err_to_py)?;

        Ok(out)
    }

    #[pyo3(signature = (lon, lat, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, min_frac=None))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python rectilinear 3D boolean masking signature with optional bounds and min_frac"
    )]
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
        // SAFETY: `out` is uniquely owned and fully overwritten by `mask_rectilinear_3d_bool*_into`.
        let out = unsafe { PyArray3::<bool>::new(py, [n_reg, n_lat, n_lon], false) };
        let dst_ptr = SendMutPtr(out.data() as *mut u8);
        let prep = Arc::clone(&self.inner);

        maybe_detach(py, total, move || {
            // SAFETY: `dst_ptr` uniquely covers `total` elements until `maybe_detach` returns.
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python rectilinear 3D f32 fractional masking signature with optional bounds and area mode"
    )]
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python rectilinear 3D sparse masking signature with optional bounds and min_frac"
    )]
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python active rectilinear region discovery signature with wrap and edge options"
    )]
    fn active_rectilinear_regions<'py>(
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
    ) -> PyResult<Vec<usize>> {
        let opts = build_mask_options(
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let lon_cow = extract_1d_f64_cow(&lon);
        let lat_cow = extract_1d_f64_cow(&lat);
        let lon_slice = lon_cow.as_ref();
        let lat_slice = lat_cow.as_ref();
        let work = self.inner.len().max(1) * lat_slice.len() * lon_slice.len();
        let prep = Arc::clone(&self.inner);
        maybe_detach(py, work, || match min_frac {
            Some(mf) => prep.active_rectilinear_min_frac_regions(lon_slice, lat_slice, mf, opts),
            None => prep.active_rectilinear_regions(lon_slice, lat_slice, opts),
        })
        .map_err(core_err_to_py)
    }

    #[pyo3(signature = (lon, lat, area_mode="spherical", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, lon_b=None, lat_b=None, f64=false))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python active rectilinear fractional region discovery signature with optional bounds"
    )]
    fn active_rectilinear_frac_regions<'py>(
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
        f64: bool,
    ) -> PyResult<Vec<usize>> {
        let prepared = prepare_rectilinear_frac_input(
            &lon,
            &lat,
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
            lon_b,
            lat_b,
        )?;
        let opts = prepared.opts;
        let lon_slice = prepared.lon.as_ref();
        let lat_slice = prepared.lat.as_ref();
        let has_bounds = prepared.lon_b.is_some() || prepared.lat_b.is_some();
        let lb_ref = prepared.lon_b.as_deref();
        let pb_ref = prepared.lat_b.as_deref();
        let work = self.inner.len().max(1) * prepared.n_lat * prepared.n_lon;
        let prep = Arc::clone(&self.inner);
        maybe_detach(py, work, || match (has_bounds, f64) {
            (true, true) => prep.active_rectilinear_frac_f64_regions_with_bounds(
                lon_slice, lat_slice, lb_ref, pb_ref, opts,
            ),
            (true, false) => prep.active_rectilinear_frac_regions_with_bounds(
                lon_slice, lat_slice, lb_ref, pb_ref, opts,
            ),
            (false, true) => prep.active_rectilinear_frac_f64_regions(lon_slice, lat_slice, opts),
            (false, false) => prep.active_rectilinear_frac_regions(lon_slice, lat_slice, opts),
        })
        .map_err(core_err_to_py)
    }

    #[pyo3(signature = (lon, lat, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, min_frac=None))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python active curvilinear region discovery signature with optional bounds and min_frac"
    )]
    fn active_curvilinear_regions<'py>(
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
    ) -> PyResult<Vec<usize>> {
        let prepared = prepare_curvilinear_input(
            &lon,
            &lat,
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let (n_lat, n_lon) = prepared.shape;
        let opts = prepared.opts;
        let lon_slice = prepared.lon.as_ref();
        let lat_slice = prepared.lat.as_ref();
        let work = self.inner.len().max(1) * n_lat * n_lon;
        let prep = Arc::clone(&self.inner);
        maybe_detach(py, work, || match min_frac {
            Some(mf) => {
                let (lb, pb) = infer_curvilinear_bounds(lon_slice, lat_slice, (n_lat, n_lon))?;
                prep.active_curvilinear_min_frac_regions(&lb, &pb, (n_lat, n_lon), mf, opts)
            }
            None => {
                prep.active_curvilinear_bool_regions(lon_slice, lat_slice, (n_lat, n_lon), opts)
            }
        })
        .map_err(core_err_to_py)
    }

    #[pyo3(signature = (lon=None, lat=None, lon_b=None, lat_b=None, area_mode="spherical", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, f64=false))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python active curvilinear fractional region discovery signature with corner bounds"
    )]
    fn active_curvilinear_frac_regions<'py>(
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
        f64: bool,
    ) -> PyResult<Vec<usize>> {
        let opts = build_mask_options(
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let (shape, lb, pb) = extract_curvilinear_bounds_vecs(lon, lat, lon_b, lat_b)?;
        let work = self.inner.len().max(1) * shape.0 * shape.1;
        let prep = Arc::clone(&self.inner);
        maybe_detach(py, work, || {
            if f64 {
                prep.active_curvilinear_frac_f64_regions(&lb, &pb, shape, opts)
            } else {
                prep.active_curvilinear_frac_regions(&lb, &pb, shape, opts)
            }
        })
        .map_err(core_err_to_py)
    }

    #[pyo3(signature = (lon, lat, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python active unstructured point region discovery signature with wrap and parallel flags"
    )]
    fn active_unstructured_regions<'py>(
        &self,
        py: Python<'py>,
        lon: PyReadonlyArray1<'py, f64>,
        lat: PyReadonlyArray1<'py, f64>,
        area_mode: &str,
        edge_rule: &str,
        wrap_lon: bool,
        use_overlap_resolution: bool,
        parallel: bool,
    ) -> PyResult<Vec<usize>> {
        let prepared = prepare_unstructured_input(
            &lon,
            &lat,
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let opts = prepared.opts;
        let lon_slice = prepared.lon.as_ref();
        let lat_slice = prepared.lat.as_ref();
        let work = self.inner.len().max(1) * prepared.n_cells;
        let prep = Arc::clone(&self.inner);
        maybe_detach(py, work, move || {
            prep.active_unstructured_regions(lon_slice, lat_slice, opts)
        })
        .map_err(core_err_to_py)
    }

    #[pyo3(signature = (nside, nest=true, cell_ids=None, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python active HEALPix region discovery signature with nside, nest, and subset options"
    )]
    fn active_healpix_regions<'py>(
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
    ) -> PyResult<Vec<usize>> {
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
        maybe_detach(py, work, move || {
            prep.active_healpix_regions(nside, nest, ids_vec.as_deref(), opts)
        })
        .map_err(core_err_to_py)
    }

    #[pyo3(signature = (lon, lat, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, min_frac=None))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python active-only rectilinear 3D boolean masking signature"
    )]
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
        // SAFETY: `out` is uniquely owned and overwritten when `total > 0` before return.
        let out = unsafe { PyArray3::<bool>::new(py, [n_active, n_lat, n_lon], false) };
        if total > 0 {
            let dst_ptr = SendMutPtr(out.data() as *mut u8);
            let active_slice = active_indices.as_slice();
            maybe_detach(py, total, move || {
                // SAFETY: `dst_ptr` uniquely covers `total` elements until `maybe_detach` returns.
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python active-only rectilinear 3D f32 fractional masking signature"
    )]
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
        let prepared = prepare_rectilinear_frac_input(
            &lon,
            &lat,
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
            lon_b,
            lat_b,
        )?;
        let opts = prepared.opts;
        let lon_slice = prepared.lon.as_ref();
        let lat_slice = prepared.lat.as_ref();
        let n_lat = prepared.n_lat;
        let n_lon = prepared.n_lon;
        let has_bounds = prepared.lon_b.is_some() || prepared.lat_b.is_some();
        let lb_ref = prepared.lon_b.as_deref();
        let pb_ref = prepared.lat_b.as_deref();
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
        // SAFETY: `out` is uniquely owned and overwritten when `total > 0` before return.
        let out = unsafe { PyArray3::<f32>::new(py, [n_active, n_lat, n_lon], false) };
        if total > 0 {
            let dst_ptr = SendMutPtr(out.data());
            let active_slice = active_indices.as_slice();
            maybe_detach(py, total, move || {
                // SAFETY: `dst_ptr` uniquely covers `total` elements until `maybe_detach` returns.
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python rectilinear 3D f64 fractional masking signature with optional bounds"
    )]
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
        // SAFETY: `out` is uniquely owned and fully overwritten by `mask_rectilinear_3d_frac_f64_into*`.
        let out = unsafe { PyArray3::<f64>::new(py, [n_reg, n_lat, n_lon], false) };
        let dst_ptr = SendMutPtr(out.data());
        let prep = Arc::clone(&self.inner);

        maybe_detach(py, total, move || {
            // SAFETY: `dst_ptr` uniquely covers `total` elements until `maybe_detach` returns.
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python active-only rectilinear 3D f64 fractional masking signature"
    )]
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
        let prepared = prepare_rectilinear_frac_input(
            &lon,
            &lat,
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
            lon_b,
            lat_b,
        )?;
        let opts = prepared.opts;
        let lon_slice = prepared.lon.as_ref();
        let lat_slice = prepared.lat.as_ref();
        let n_lat = prepared.n_lat;
        let n_lon = prepared.n_lon;
        let has_bounds = prepared.lon_b.is_some() || prepared.lat_b.is_some();
        let lb_ref = prepared.lon_b.as_deref();
        let pb_ref = prepared.lat_b.as_deref();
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
        // SAFETY: `out` is uniquely owned and overwritten when `total > 0` before return.
        let out = unsafe { PyArray3::<f64>::new(py, [n_active, n_lat, n_lon], false) };
        if total > 0 {
            let dst_ptr = SendMutPtr(out.data());
            let active_slice = active_indices.as_slice();
            maybe_detach(py, total, move || {
                // SAFETY: `dst_ptr` uniquely covers `total` elements until `maybe_detach` returns.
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python curvilinear 3D f32 fractional masking signature with corner bounds and area mode"
    )]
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
        // SAFETY: `out` is uniquely owned and fully overwritten by `mask_curvilinear_3d_frac_into`.
        let out = unsafe { PyArray3::<f32>::new(py, [n_reg, n_lat, n_lon], false) };
        let dst_ptr = SendMutPtr(out.data());
        let prep = Arc::clone(&self.inner);

        maybe_detach(py, total, move || {
            // SAFETY: `dst_ptr` uniquely covers `total` elements until `maybe_detach` returns.
            let dst = unsafe { dst_ptr.as_mut_slice(total) };
            prep.mask_curvilinear_3d_frac_into(&lb, &pb, shape, opts, dst)
        })
        .map_err(core_err_to_py)?;

        Ok(out)
    }

    #[pyo3(signature = (lon=None, lat=None, lon_b=None, lat_b=None, area_mode="spherical", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python curvilinear 3D f64 fractional masking signature with corner bounds and area mode"
    )]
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
        // SAFETY: `out` is uniquely owned and fully overwritten by `mask_curvilinear_3d_frac_f64_into`.
        let out = unsafe { PyArray3::<f64>::new(py, [n_reg, n_lat, n_lon], false) };
        let dst_ptr = SendMutPtr(out.data());
        let prep = Arc::clone(&self.inner);

        maybe_detach(py, total, move || {
            // SAFETY: `dst_ptr` uniquely covers `total` elements until `maybe_detach` returns.
            let dst = unsafe { dst_ptr.as_mut_slice(total) };
            prep.mask_curvilinear_3d_frac_f64_into(&lb, &pb, shape, opts, dst)
        })
        .map_err(core_err_to_py)?;

        Ok(out)
    }

    #[pyo3(signature = (lon=None, lat=None, lon_b=None, lat_b=None, area_mode="spherical", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python active-only curvilinear 3D f32 fractional masking signature"
    )]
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
        // SAFETY: `out` is uniquely owned and overwritten when `total > 0` before return.
        let out = unsafe { PyArray3::<f32>::new(py, [n_active, n_lat, n_lon], false) };
        if total > 0 {
            let dst_ptr = SendMutPtr(out.data());
            let active_slice = active_indices.as_slice();
            maybe_detach(py, total, move || {
                // SAFETY: `dst_ptr` uniquely covers `total` elements until `maybe_detach` returns.
                let dst = unsafe { dst_ptr.as_mut_slice(total) };
                prep.mask_curvilinear_3d_frac_subset_into(&lb, &pb, shape, opts, active_slice, dst)
            })
            .map_err(core_err_to_py)?;
        }
        Ok((active_indices, out))
    }

    #[pyo3(signature = (lon=None, lat=None, lon_b=None, lat_b=None, area_mode="spherical", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python active-only curvilinear 3D f64 fractional masking signature"
    )]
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
        // SAFETY: `out` is uniquely owned and overwritten when `total > 0` before return.
        let out = unsafe { PyArray3::<f64>::new(py, [n_active, n_lat, n_lon], false) };
        if total > 0 {
            let dst_ptr = SendMutPtr(out.data());
            let active_slice = active_indices.as_slice();
            maybe_detach(py, total, move || {
                // SAFETY: `dst_ptr` uniquely covers `total` elements until `maybe_detach` returns.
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python curvilinear i16 masking signature with wrap, overlap, and parallel options"
    )]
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
        let prepared = prepare_curvilinear_input(
            &lon,
            &lat,
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let (n_lat, n_lon) = prepared.shape;
        let opts = prepared.opts;
        let lon_slice = prepared.lon.as_ref();
        let lat_slice = prepared.lat.as_ref();
        let n_cells = n_lat * n_lon;
        // SAFETY: `out` is uniquely owned and fully overwritten by `map_indices_to_i16` before return.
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
            // SAFETY: `dst_ptr` uniquely covers `n_cells` elements until `maybe_detach` returns.
            let dst = unsafe { dst_ptr.as_mut_slice(n_cells) };
            map_indices_to_i16(&raw, &numbers, map_numbers, fill_value, dst, opts.parallel)
        })
        .map_err(PyValueError::new_err)?;

        Ok(out)
    }

    #[pyo3(signature = (lon, lat, map_numbers=true, fill_value=-1, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, min_frac=None))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python curvilinear i32 masking signature with wrap, overlap, and parallel options"
    )]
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
        let prepared = prepare_curvilinear_input(
            &lon,
            &lat,
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let (n_lat, n_lon) = prepared.shape;
        let opts = prepared.opts;
        let lon_slice = prepared.lon.as_ref();
        let lat_slice = prepared.lat.as_ref();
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python curvilinear f64 masking signature with wrap, overlap, and parallel options"
    )]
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
        let prepared = prepare_curvilinear_input(
            &lon,
            &lat,
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let (n_lat, n_lon) = prepared.shape;
        let opts = prepared.opts;
        let lon_slice = prepared.lon.as_ref();
        let lat_slice = prepared.lat.as_ref();
        let n_cells = n_lat * n_lon;
        // SAFETY: `out` is uniquely owned and fully overwritten by `map_indices_to_f64` before return.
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
            // SAFETY: `dst_ptr` uniquely covers `n_cells` elements until `maybe_detach` returns.
            let dst = unsafe { dst_ptr.as_mut_slice(n_cells) };
            map_indices_to_f64(&raw, &numbers, map_numbers, dst, opts.parallel);
            Ok(())
        })
        .map_err(core_err_to_py)?;

        Ok(out)
    }

    #[pyo3(signature = (lon, lat, map_numbers=true, fill_value=-1, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python unstructured i16 masking signature with wrap, overlap, and parallel options"
    )]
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
        // SAFETY: `out` is uniquely owned and fully overwritten by `map_indices_to_i16` before return.
        let out = unsafe { PyArray1::<i16>::new(py, [n_cells], false) };
        let dst_ptr = SendMutPtr(out.data());
        let prep = Arc::clone(&self.inner);
        let numbers = Arc::clone(&self.cached_numbers);

        maybe_detach(py, n_cells, move || -> Result<(), String> {
            let raw = prep
                .mask_unstructured_i32(lon_slice, lat_slice, opts)
                .map_err(|e| e.to_string())?;
            // SAFETY: `dst_ptr` uniquely covers `n_cells` elements until `maybe_detach` returns.
            let dst = unsafe { dst_ptr.as_mut_slice(n_cells) };
            map_indices_to_i16(&raw, &numbers, map_numbers, fill_value, dst, opts.parallel)
        })
        .map_err(PyValueError::new_err)?;

        Ok(out)
    }

    #[pyo3(signature = (lon, lat, map_numbers=true, fill_value=-1, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python unstructured i32 masking signature with wrap, overlap, and parallel options"
    )]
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
        let prepared = prepare_unstructured_input(
            &lon,
            &lat,
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let n_cells = prepared.n_cells;
        let opts = prepared.opts;
        let lon_slice = prepared.lon.as_ref();
        let lat_slice = prepared.lat.as_ref();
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python unstructured f64 masking signature with wrap, overlap, and parallel options"
    )]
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
        // SAFETY: `out` is uniquely owned and fully overwritten by `map_indices_to_f64` before return.
        let out = unsafe { PyArray1::<f64>::new(py, [n_cells], false) };
        let dst_ptr = SendMutPtr(out.data());
        let prep = Arc::clone(&self.inner);
        let numbers = Arc::clone(&self.cached_numbers);

        maybe_detach(py, n_cells, move || -> Result<(), CoreError> {
            let raw = prep.mask_unstructured_i32(lon_slice, lat_slice, opts)?;
            // SAFETY: `dst_ptr` uniquely covers `n_cells` elements until `maybe_detach` returns.
            let dst = unsafe { dst_ptr.as_mut_slice(n_cells) };
            map_indices_to_f64(&raw, &numbers, map_numbers, dst, opts.parallel);
            Ok(())
        })
        .map_err(core_err_to_py)?;

        Ok(out)
    }

    #[pyo3(signature = (lon, lat, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, min_frac=None))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python curvilinear 3D boolean masking signature with optional bounds and min_frac"
    )]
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
        let prepared = prepare_curvilinear_input(
            &lon,
            &lat,
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let (n_lat, n_lon) = prepared.shape;
        let opts = prepared.opts;
        let lon_slice = prepared.lon.as_ref();
        let lat_slice = prepared.lat.as_ref();
        let n_reg = self.inner.len();
        let total = n_reg * n_lat * n_lon;
        // SAFETY: `out` is uniquely owned and fully overwritten by `mask_curvilinear_3d_bool*_into`.
        let out = unsafe { PyArray3::<bool>::new(py, [n_reg, n_lat, n_lon], false) };
        let dst_ptr = SendMutPtr(out.data() as *mut u8);
        let prep = Arc::clone(&self.inner);

        maybe_detach(py, total, move || {
            // SAFETY: `dst_ptr` uniquely covers `total` elements until `maybe_detach` returns.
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python unstructured 3D boolean masking signature with wrap and parallel options"
    )]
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
        let prepared = prepare_unstructured_input(
            &lon,
            &lat,
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let n_cells = prepared.n_cells;
        let opts = prepared.opts;
        let lon_slice = prepared.lon.as_ref();
        let lat_slice = prepared.lat.as_ref();
        let n_reg = self.inner.len();
        let total = n_reg * n_cells;
        // SAFETY: `out` is uniquely owned and fully overwritten by `mask_unstructured_3d_bool_into`.
        let out = unsafe { PyArray2::<bool>::new(py, [n_reg, n_cells], false) };
        let dst_ptr = SendMutPtr(out.data() as *mut u8);
        let prep = Arc::clone(&self.inner);

        maybe_detach(py, total, move || {
            // SAFETY: `dst_ptr` uniquely covers `total` elements until `maybe_detach` returns.
            let dst = unsafe { dst_ptr.as_mut_slice(total) };
            prep.mask_unstructured_3d_bool_into(lon_slice, lat_slice, opts, dst)
        })
        .map_err(core_err_to_py)?;

        Ok(out)
    }

    #[pyo3(signature = (lon, lat, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, min_frac=None))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python active-only curvilinear 3D boolean masking signature"
    )]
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
        let prepared = prepare_curvilinear_input(
            &lon,
            &lat,
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let (n_lat, n_lon) = prepared.shape;
        let opts = prepared.opts;
        let lon_slice = prepared.lon.as_ref();
        let lat_slice = prepared.lat.as_ref();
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
        // SAFETY: `out` is uniquely owned and overwritten when `total > 0` before return.
        let out = unsafe { PyArray3::<bool>::new(py, [n_active, n_lat, n_lon], false) };
        if total > 0 {
            let dst_ptr = SendMutPtr(out.data() as *mut u8);
            let active_slice = active_indices.as_slice();
            maybe_detach(py, total, move || {
                // SAFETY: `dst_ptr` uniquely covers `total` elements until `maybe_detach` returns.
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python active-only unstructured 3D boolean masking signature"
    )]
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
        let prepared = prepare_unstructured_input(
            &lon,
            &lat,
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let n_cells = prepared.n_cells;
        let opts = prepared.opts;
        let lon_slice = prepared.lon.as_ref();
        let lat_slice = prepared.lat.as_ref();
        let n_reg = self.inner.len();
        let prep = Arc::clone(&self.inner);

        let (active_indices, packed) = maybe_detach(py, n_reg.max(1) * n_cells, move || {
            prep.mask_unstructured_3d_bool_active(lon_slice, lat_slice, opts)
        })
        .map_err(core_err_to_py)?;

        let n_active = active_indices.len();
        let total = n_active * n_cells;
        // SAFETY: `out` is uniquely owned and overwritten when `total > 0` before return.
        let out = unsafe { PyArray2::<bool>::new(py, [n_active, n_cells], false) };
        if total > 0 {
            let dst_ptr = SendMutPtr(out.data() as *mut u8);
            maybe_detach(py, total, move || {
                // SAFETY: `dst_ptr` uniquely covers `total` elements until `maybe_detach` returns.
                let dst = unsafe { dst_ptr.as_mut_slice(total) };
                dst.copy_from_slice(&packed);
            });
        }
        Ok((active_indices, out))
    }

    #[pyo3(signature = (nside, nest=true, cell_ids=None, map_numbers=true, fill_value=-1, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python HEALPix i16 masking signature with nside, nest, subset, and overlap options"
    )]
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
        // SAFETY: `out` is uniquely owned and fully overwritten by `map_indices_to_i16` before return.
        let out = unsafe { PyArray1::<i16>::new(py, [n_cells], false) };
        let dst_ptr = SendMutPtr(out.data());
        let prep = Arc::clone(&self.inner);
        let numbers = Arc::clone(&self.cached_numbers);

        maybe_detach(py, n_cells, move || -> Result<(), String> {
            let raw = prep
                .mask_healpix_i32(nside, nest, ids_vec.as_deref(), opts)
                .map_err(|e| e.to_string())?;
            // SAFETY: `dst_ptr` uniquely covers `n_cells` elements until `maybe_detach` returns.
            let dst = unsafe { dst_ptr.as_mut_slice(n_cells) };
            map_indices_to_i16(&raw, &numbers, map_numbers, fill_value, dst, opts.parallel)
        })
        .map_err(PyValueError::new_err)?;

        Ok(out)
    }

    #[pyo3(signature = (nside, nest=true, cell_ids=None, map_numbers=true, fill_value=-1, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python HEALPix i32 masking signature with nside, nest, subset, and overlap options"
    )]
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
        // SAFETY: `out` is uniquely owned and fully overwritten by `mask_healpix_i32_into` before return.
        let out = unsafe { PyArray1::<i32>::new(py, [n_cells], false) };
        let dst_ptr = SendMutPtr(out.data());
        let prep = Arc::clone(&self.inner);
        let numbers = Arc::clone(&self.cached_numbers);

        maybe_detach(py, n_cells, move || -> Result<(), CoreError> {
            // SAFETY: `dst_ptr` uniquely covers `n_cells` elements until `maybe_detach` returns.
            let dst = unsafe { dst_ptr.as_mut_slice(n_cells) };
            prep.mask_healpix_i32_into(nside, nest, ids_vec.as_deref(), opts, dst)?;
            map_indices_to_i32_inplace(dst, &numbers, map_numbers, fill_value, opts.parallel);
            Ok(())
        })
        .map_err(core_err_to_py)?;

        Ok(out)
    }

    #[pyo3(signature = (nside, nest=true, cell_ids=None, map_numbers=true, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python HEALPix f64 masking signature with nside, nest, subset, and overlap options"
    )]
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
        // SAFETY: `out` is uniquely owned and fully overwritten by `map_indices_to_f64` before return.
        let out = unsafe { PyArray1::<f64>::new(py, [n_cells], false) };
        let dst_ptr = SendMutPtr(out.data());
        let prep = Arc::clone(&self.inner);
        let numbers = Arc::clone(&self.cached_numbers);

        maybe_detach(py, n_cells, move || -> Result<(), CoreError> {
            let raw = prep.mask_healpix_i32(nside, nest, ids_vec.as_deref(), opts)?;
            // SAFETY: `dst_ptr` uniquely covers `n_cells` elements until `maybe_detach` returns.
            let dst = unsafe { dst_ptr.as_mut_slice(n_cells) };
            map_indices_to_f64(&raw, &numbers, map_numbers, dst, opts.parallel);
            Ok(())
        })
        .map_err(core_err_to_py)?;

        Ok(out)
    }

    #[pyo3(signature = (nside, nest=true, cell_ids=None, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python HEALPix 3D boolean masking signature with nside, nest, and subset options"
    )]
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
        // SAFETY: `out` is uniquely owned and fully overwritten by `mask_healpix_3d_bool_into`.
        let out = unsafe { PyArray2::<bool>::new(py, [n_reg, n_cells], false) };
        let dst_ptr = SendMutPtr(out.data() as *mut u8);
        let prep = Arc::clone(&self.inner);

        maybe_detach(py, total, move || {
            // SAFETY: `dst_ptr` uniquely covers `total` elements until `maybe_detach` returns.
            let dst = unsafe { dst_ptr.as_mut_slice(total) };
            prep.mask_healpix_3d_bool_into(nside, nest, ids_vec.as_deref(), opts, dst)
        })
        .map_err(core_err_to_py)?;

        Ok(out)
    }

    #[pyo3(signature = (nside, nest=true, cell_ids=None, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python active-only HEALPix 3D boolean masking signature"
    )]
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
        // SAFETY: `out` is uniquely owned and overwritten when `total > 0` before return.
        let out = unsafe { PyArray2::<bool>::new(py, [n_active, n_cells], false) };
        if total > 0 {
            let dst_ptr = SendMutPtr(out.data() as *mut u8);
            maybe_detach(py, total, move || {
                // SAFETY: `dst_ptr` uniquely covers `total` elements until `maybe_detach` returns.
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python rectilinear regional reduction signature with data, coords, weights, and stat options"
    )]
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
        let prepared = prepare_reduction_input(
            &lon,
            &lat,
            kind,
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            ddof,
            q,
            min_valid_frac,
            parallel,
        )?;
        let rkind = prepared.rkind;
        let mvf = prepared.mvf;
        let opts = prepared.opts;
        let lon_slice = prepared.lon.as_ref();
        let lat_slice = prepared.lat.as_ref();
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python unstructured regional reduction signature with data, coords, weights, and stat options"
    )]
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
        let prepared = prepare_reduction_input(
            &lon,
            &lat,
            kind,
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            ddof,
            q,
            min_valid_frac,
            parallel,
        )?;
        let rkind = prepared.rkind;
        let mvf = prepared.mvf;
        let opts = prepared.opts;
        let lon_slice = prepared.lon.as_ref();
        let lat_slice = prepared.lat.as_ref();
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python curvilinear regional reduction signature with data, coords, weights, and stat options"
    )]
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python rectilinear reduction plan compilation signature with bounds, weights, and mask options"
    )]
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python curvilinear reduction plan compilation signature with bounds, weights, and mask options"
    )]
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
        let prepared = prepare_curvilinear_input(
            &lon,
            &lat,
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let (n_lat, n_lon) = prepared.shape;
        let opts = prepared.opts;
        let lon_slice = prepared.lon.as_ref();
        let lat_slice = prepared.lat.as_ref();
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python unstructured reduction plan compilation signature with coords, weights, and mask options"
    )]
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python curvilinear fractional reduction plan compilation signature"
    )]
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python HEALPix reduction plan compilation signature with nside, nest, subset, and weights"
    )]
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python HEALPix regional reduction signature with data, nside, nest, weights, and stat options"
    )]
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python rectilinear 3D bitpacked masking signature"
    )]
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python active-only rectilinear 3D bitpacked masking signature"
    )]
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
        let (active, packed) =
            maybe_detach(py, self.inner.len().max(1) * n_lat * n_lon, move || {
                prep.mask_rectilinear_3d_bitpacked_active(lon_slice, lat_slice, min_frac, opts)
            })
            .map_err(core_err_to_py)?;
        let n_bytes = active.len().div_ceil(8);
        let arr = PyArray1::from_vec(py, packed).reshape([n_bytes, n_lat, n_lon])?;
        Ok((active, arr))
    }

    #[pyo3(signature = (lon, lat, area_mode="planar", edge_rule="regionmask", wrap_lon=true, use_overlap_resolution=true, parallel=true, min_frac=None))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python curvilinear 3D bitpacked masking signature"
    )]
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
        let prepared = prepare_curvilinear_input(
            &lon,
            &lat,
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let (n_lat, n_lon) = prepared.shape;
        let opts = prepared.opts;
        let lon_slice = prepared.lon.as_ref();
        let lat_slice = prepared.lat.as_ref();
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python active-only curvilinear 3D bitpacked masking signature"
    )]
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
        let prepared = prepare_curvilinear_input(
            &lon,
            &lat,
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let (n_lat, n_lon) = prepared.shape;
        let opts = prepared.opts;
        let lon_slice = prepared.lon.as_ref();
        let lat_slice = prepared.lat.as_ref();
        let prep = Arc::clone(&self.inner);
        let (active, packed) =
            maybe_detach(py, self.inner.len().max(1) * n_lat * n_lon, move || {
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python unstructured 3D bitpacked masking signature"
    )]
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
        let prepared = prepare_unstructured_input(
            &lon,
            &lat,
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let n_cells = prepared.n_cells;
        let opts = prepared.opts;
        let lon_slice = prepared.lon.as_ref();
        let lat_slice = prepared.lat.as_ref();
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python active-only unstructured 3D bitpacked masking signature"
    )]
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
        let prepared = prepare_unstructured_input(
            &lon,
            &lat,
            area_mode,
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let n_cells = prepared.n_cells;
        let opts = prepared.opts;
        let lon_slice = prepared.lon.as_ref();
        let lat_slice = prepared.lat.as_ref();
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python HEALPix 3D bitpacked masking signature"
    )]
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
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python active-only HEALPix 3D bitpacked masking signature"
    )]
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

    #[pyo3(signature = (lons, lats, nearest=false, max_distance_km=None, planar_metric=false, wrap_lon=true, edge_rule="regionmask", use_overlap_resolution=true, map_numbers=true, fill_value=-1, parallel=true))]
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors Python point-in-region and nearest-distance query signature"
    )]
    fn mask_points_with_distance<'py>(
        &self,
        py: Python<'py>,
        lons: PyReadonlyArray1<'py, f64>,
        lats: PyReadonlyArray1<'py, f64>,
        nearest: bool,
        max_distance_km: Option<f64>,
        planar_metric: bool,
        wrap_lon: bool,
        edge_rule: &str,
        use_overlap_resolution: bool,
        map_numbers: bool,
        fill_value: i32,
        parallel: bool,
    ) -> PyResult<MaskPointsOut<'py>> {
        let n = lons.len();
        if n != lats.len() {
            return Err(PyValueError::new_err(format!(
                "point lon ({n}) and lat ({}) lengths differ",
                lats.len()
            )));
        }
        let opts = build_mask_options(
            "planar",
            edge_rule,
            wrap_lon,
            use_overlap_resolution,
            parallel,
        )?;
        let lon_owned;
        let lon_slice = if let Ok(s) = lons.as_slice() {
            s
        } else {
            lon_owned = lons.as_array().to_vec();
            lon_owned.as_slice()
        };
        let lat_owned;
        let lat_slice = if let Ok(s) = lats.as_slice() {
            s
        } else {
            lat_owned = lats.as_array().to_vec();
            lat_owned.as_slice()
        };
        let prep = Arc::clone(&self.inner);
        let numbers = Arc::clone(&self.cached_numbers);
        let (idx_vec, dist_vec) = maybe_detach(py, n, move || {
            let (mut idxs, dists) = prep.mask_points_i32_with_distance(
                lon_slice,
                lat_slice,
                nearest,
                max_distance_km,
                planar_metric,
                opts,
            )?;
            map_indices_to_i32_inplace(&mut idxs, &numbers, map_numbers, fill_value, opts.parallel);
            Ok::<_, CoreError>((idxs, dists))
        })
        .map_err(core_err_to_py)?;
        Ok((
            PyArray1::from_vec(py, idx_vec),
            PyArray1::from_vec(py, dist_vec),
        ))
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal rectilinear reduction dispatcher forwards prepared inputs, bounds, weights, and statistic flags"
)]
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
        // SAFETY: `base_ptr` + `leading_offsets`/`spatial_offsets` address valid immutable `arr` elements.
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

#[expect(
    clippy::too_many_arguments,
    reason = "internal unstructured reduction dispatcher forwards prepared inputs, coordinates, weights, and statistic flags"
)]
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
                T::reduce_plan(
                    &plan,
                    slice,
                    leading_len,
                    rkind,
                    min_valid_frac,
                    opts.parallel,
                )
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
            // SAFETY: `base_ptr` + `leading_offsets`/`spatial_offsets` address valid immutable `arr` elements.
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

#[expect(
    clippy::too_many_arguments,
    reason = "internal curvilinear reduction dispatcher forwards prepared inputs, coordinates, bounds, weights, and statistic flags"
)]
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
                T::reduce_plan(
                    &plan,
                    slice,
                    leading_len,
                    rkind,
                    min_valid_frac,
                    opts.parallel,
                )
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
            // SAFETY: `base_ptr` + `leading_offsets`/`spatial_offsets` address valid immutable `arr` elements.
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
    let (prep, header, cols) = py
        .detach(|| {
            let reg = RegionRegistry::global().map_err(|err| InitErr::Runtime(err.to_string()))?;
            let ds = reg.get_dataset(dataset_id).ok_or_else(|| {
                InitErr::Key(format!(
                    "unknown built-in dataset '{dataset_id}'; available: {:?}",
                    reg.dataset_ids()
                ))
            })?;
            let arena = arena_from_encoded_dataset(ds).map_err(InitErr::Runtime)?;
            let prep = PyPreparedRegions::from_arena_inner(arena).map_err(InitErr::Core)?;
            let mut cols: MetadataColumns = HashMap::new();
            let isos: Vec<Option<String>> = ds.regions.iter().map(|r| r.iso_a3.clone()).collect();
            if isos.iter().any(Option::is_some) {
                cols.insert("iso_a3".to_string(), isos);
            }
            Ok((prep, &ds.header, cols))
        })
        .map_err(InitErr::into_py)?;
    let meta = dataset_meta_dict(py, header, if cols.is_empty() { None } else { Some(&cols) })?;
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
    let (prep, header, cols) = py
        .detach(|| {
            let bytes = fs::read(path)
                .map_err(|err| InitErr::Value(format!("failed to read '{path}': {err}")))?;
            let reg = RegionRegistry::from_zstd(&bytes).map_err(|err| {
                InitErr::Value(format!("failed to decode RMXR pack '{path}': {err}"))
            })?;
            let ids = reg.dataset_ids();
            let target_id = match dataset_id {
                Some(id) => id,
                None => {
                    if ids.len() == 1 {
                        ids[0]
                    } else {
                        return Err(InitErr::Value(format!(
                            "RMXR pack '{path}' contains {} datasets ({ids:?}); specify dataset_id",
                            ids.len()
                        )));
                    }
                }
            };
            let ds = reg.get_dataset(target_id).ok_or_else(|| {
                InitErr::Key(format!(
                    "dataset '{target_id}' not found in '{path}'; available: {ids:?}"
                ))
            })?;
            let arena = arena_from_encoded_dataset(ds).map_err(InitErr::Runtime)?;
            let prep = PyPreparedRegions::from_arena_inner(arena).map_err(InitErr::Core)?;
            let mut cols: MetadataColumns = HashMap::new();
            let isos: Vec<Option<String>> = ds.regions.iter().map(|r| r.iso_a3.clone()).collect();
            if isos.iter().any(Option::is_some) {
                cols.insert("iso_a3".to_string(), isos);
            }
            Ok((prep, ds.header.clone(), cols))
        })
        .map_err(InitErr::into_py)?;
    let meta = dataset_meta_dict(
        py,
        &header,
        if cols.is_empty() { None } else { Some(&cols) },
    )?;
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
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 function mirrors Python RMXR pack compiler signature with input path, column overrides, and metadata"
)]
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
            parallel::par_for_each_chunk_mut_pair(
                &mut ox,
                &mut oy,
                PAR_WORK_THRESHOLD,
                |chunk_idx, dx_c, dy_c| {
                    let start = chunk_idx * PAR_WORK_THRESHOLD;
                    for (i, (dx, dy)) in dx_c.iter_mut().zip(dy_c.iter_mut()).enumerate() {
                        let idx = start + i;
                        let (rx, ry) = f_point(lon_slice[idx], lat_slice[idx]);
                        *dx = rx;
                        *dy = ry;
                    }
                },
            );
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
    transform_coords_py(py, lon, lat, core_gcj02_to_wgs84)
}

#[pyfunction]
fn wgs84_to_gcj02<'py>(
    py: Python<'py>,
    lon: &Bound<'py, PyAny>,
    lat: &Bound<'py, PyAny>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    transform_coords_py(py, lon, lat, core_wgs84_to_gcj02)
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
            "mean",
            "sum",
            "count",
            "std",
            "var",
            "min",
            "max",
            "quantile",
            "skew",
            "kurtosis",
            "argmin",
            "argmax",
            "weight_sum",
        ],
    )?;
    dict.set_item("rayon_threads", parallel::current_num_threads())?;
    let list = PyList::new(py, ["i16", "i32", "bool", "f32", "f64"])?;
    dict.set_item("dtypes", list)?;
    Ok(dict.unbind())
}

fn fgb_crs_to_string(crs: &Option<FgbCrs>) -> Option<String> {
    let c = crs.as_ref()?;
    if c.code > 0 {
        let org = c
            .org
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("EPSG");
        return Some(format!("{org}:{}", c.code));
    }
    if let Some(wkt) = c.wkt.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        return Some(wkt.to_owned());
    }
    if let Some(name) = c.name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        return Some(name.to_owned());
    }
    None
}

fn parse_i32_str_py(s: &str) -> Option<i32> {
    let trimmed = s.trim();
    trimmed.parse::<i32>().ok().or_else(|| {
        trimmed.parse::<f64>().ok().and_then(|f| {
            if f.is_finite() && f.fract() == 0.0 && f >= (i32::MIN as f64) && f <= (i32::MAX as f64)
            {
                Some(f as i32)
            } else {
                None
            }
        })
    })
}

fn fgb_prop_to_i32(val: &FgbPropValue) -> Option<i32> {
    match val {
        FgbPropValue::Int(i) => i32::try_from(*i).ok(),
        FgbPropValue::Float(f) => {
            if f.is_finite()
                && f.fract() == 0.0
                && *f >= (i32::MIN as f64)
                && *f <= (i32::MAX as f64)
            {
                Some(*f as i32)
            } else {
                None
            }
        }
        FgbPropValue::String(s) => parse_i32_str_py(s),
        FgbPropValue::Bool(_) => None,
    }
}

fn pick_fgb_str(props: &[(String, FgbPropValue)], keys: &[&str]) -> Option<String> {
    for &k in keys {
        for (pk, pv) in props {
            if pk == k {
                let s = pv.to_string_value();
                if !s.is_empty() {
                    return Some(s);
                }
            }
        }
    }
    None
}

fn pick_fgb_i32(props: &[(String, FgbPropValue)], keys: &[&str]) -> Option<i32> {
    for &k in keys {
        for (pk, pv) in props {
            if pk == k {
                if let Some(v) = fgb_prop_to_i32(pv) {
                    return Some(v);
                }
            }
        }
    }
    None
}

fn arena_from_fgb_path(
    path: &Path,
    bbox: Option<[f64; 4]>,
    number_col: Option<&str>,
    name_col: Option<&str>,
    abbrev_col: Option<&str>,
    iso_col: Option<&str>,
    convert_gcj02: bool,
) -> Result<(RegionArena, Option<String>, MetadataColumns), String> {
    let ds = read_fgb_file(path, bbox).map_err(|e| e.to_string())?;
    let crs_str = fgb_crs_to_string(&ds.crs);

    let mut arena = RegionArena::new();
    let mut metadata: MetadataColumns = HashMap::new();
    let mut col_names: Vec<String> = Vec::new();
    for feat in &ds.features {
        for (k, _) in &feat.properties {
            if !metadata.contains_key(k) {
                metadata.insert(k.clone(), Vec::new());
                col_names.push(k.clone());
            }
        }
    }

    for feat in ds.features {
        let mut raw_parts = Vec::with_capacity(feat.parts.len());
        for poly_rings in feat.parts {
            if poly_rings.is_empty() {
                continue;
            }
            let mut rings = Vec::with_capacity(poly_rings.len());
            for (ring_i, ring) in poly_rings.into_iter().enumerate() {
                if ring.is_empty() {
                    continue;
                }
                let mut lons = Vec::with_capacity(ring.len());
                let mut lats = Vec::with_capacity(ring.len());
                for (x, y) in ring {
                    lons.push(x);
                    lats.push(y);
                }
                rings.push((lons, lats, ring_i > 0));
            }
            if !rings.is_empty() {
                raw_parts.push(RawPart {
                    rings,
                    explicit_pole: None,
                    explicit_antimeridian: None,
                });
            }
        }
        if raw_parts.is_empty() {
            continue;
        }

        let region_idx = arena.len();
        let number = match number_col {
            Some(c) => pick_fgb_i32(&feat.properties, &[c]),
            None => pick_fgb_i32(
                &feat.properties,
                &[
                    "number", "NUMBER", "id", "ID", "adcode", "ADCODE", "code", "CODE", "OBJECTID",
                    "FID",
                ],
            ),
        }
        .unwrap_or(region_idx as i32);

        let name = match name_col {
            Some(c) => pick_fgb_str(&feat.properties, &[c]),
            None => pick_fgb_str(
                &feat.properties,
                &[
                    "name",
                    "NAME",
                    "Name",
                    "ADMIN",
                    "region_name",
                    "NAME_EN",
                    "NAME_LONG",
                    "省",
                    "市",
                    "县",
                    "区",
                ],
            ),
        }
        .unwrap_or_else(|| format!("Region{region_idx}"));

        let abbrev = match abbrev_col {
            Some(c) => pick_fgb_str(&feat.properties, &[c]),
            None => pick_fgb_str(
                &feat.properties,
                &[
                    "abbrev", "ABBREV", "abbr", "ABBR", "ISO_A3", "iso_a3", "ADM0_A3",
                ],
            ),
        }
        .unwrap_or_else(|| format!("r{number}"));

        let iso_a3 = match iso_col {
            Some(c) => pick_fgb_str(&feat.properties, &[c]),
            None => pick_fgb_str(&feat.properties, &["iso_a3", "ISO_A3", "ADM0_A3", "ISO3"]),
        };

        push_region_parts(
            &mut arena,
            number,
            name,
            abbrev,
            iso_a3,
            raw_parts,
            convert_gcj02,
        )?;

        for col in &col_names {
            let val = feat
                .properties
                .iter()
                .find(|(k, _)| k == col)
                .map(|(_, v)| v.to_string_value());
            if let Some(vec) = metadata.get_mut(col) {
                while vec.len() < region_idx {
                    vec.push(None);
                }
                vec.push(val);
            }
        }
    }

    disambiguate_arena_keys(&mut arena);
    let final_len = arena.len();
    for vec in metadata.values_mut() {
        while vec.len() < final_len {
            vec.push(None);
        }
    }

    Ok((arena, crs_str, metadata))
}

trait HaloPyFloat: numpy::Element + Copy + Send + Sync {
    #[expect(
        clippy::too_many_arguments,
        reason = "HaloPyFloat trait method mirrors core coastal halo signature across f32 and f64 implementations"
    )]
    fn fill_halo_core(
        data: &[Self],
        leading_len: usize,
        n_lat: usize,
        n_lon: usize,
        iterations: usize,
        wrap_lon: bool,
        connectivity: u8,
        parallel: bool,
    ) -> Result<Vec<Self>, CoreError>;
}

impl HaloPyFloat for f64 {
    fn fill_halo_core(
        data: &[Self],
        leading_len: usize,
        n_lat: usize,
        n_lon: usize,
        iterations: usize,
        wrap_lon: bool,
        connectivity: u8,
        parallel: bool,
    ) -> Result<Vec<Self>, CoreError> {
        core_fill_coastal_halo_f64(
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
}

impl HaloPyFloat for f32 {
    fn fill_halo_core(
        data: &[Self],
        leading_len: usize,
        n_lat: usize,
        n_lon: usize,
        iterations: usize,
        wrap_lon: bool,
        connectivity: u8,
        parallel: bool,
    ) -> Result<Vec<Self>, CoreError> {
        core_fill_coastal_halo_f32(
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
}

fn fill_coastal_halo_py<'py, T: HaloPyFloat>(
    py: Python<'py>,
    data: PyReadonlyArrayDyn<'py, T>,
    iterations: usize,
    wrap_lon: bool,
    connectivity: u8,
    parallel: bool,
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    let shape = data.shape().to_vec();
    if shape.len() < 2 {
        return Err(PyValueError::new_err(format!(
            "fill_coastal_halo requires at least 2 dimensions (..., n_lat, n_lon), got shape {shape:?}"
        )));
    }
    let n_lat = shape[shape.len() - 2];
    let n_lon = shape[shape.len() - 1];
    let leading_len: usize = shape[..shape.len() - 2].iter().product();
    let owned;
    let slice = if let Some(s) = c_contiguous_slice(&data) {
        s
    } else {
        owned = data.as_array().iter().copied().collect::<Vec<T>>();
        owned.as_slice()
    };
    let total = slice.len();
    let out_vec = maybe_detach(py, total, move || {
        T::fill_halo_core(
            slice,
            leading_len,
            n_lat,
            n_lon,
            iterations,
            wrap_lon,
            connectivity,
            parallel,
        )
    })
    .map_err(core_err_to_py)?;
    PyArray1::from_vec(py, out_vec).reshape(shape)
}

#[pyfunction]
#[pyo3(signature = (data, iterations=2, wrap_lon=true, connectivity=8, parallel=true))]
fn fill_coastal_halo_f64<'py>(
    py: Python<'py>,
    data: PyReadonlyArrayDyn<'py, f64>,
    iterations: usize,
    wrap_lon: bool,
    connectivity: u8,
    parallel: bool,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    fill_coastal_halo_py(py, data, iterations, wrap_lon, connectivity, parallel)
}

#[pyfunction]
#[pyo3(signature = (data, iterations=2, wrap_lon=true, connectivity=8, parallel=true))]
fn fill_coastal_halo_f32<'py>(
    py: Python<'py>,
    data: PyReadonlyArrayDyn<'py, f32>,
    iterations: usize,
    wrap_lon: bool,
    connectivity: u8,
    parallel: bool,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    fill_coastal_halo_py(py, data, iterations, wrap_lon, connectivity, parallel)
}

#[pyfunction]
fn rectilinear_cell_areas_km2<'py>(
    py: Python<'py>,
    lon_b: PyReadonlyArray1<'py, f64>,
    lat_b: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let lon_owned;
    let lon_slice = if let Ok(s) = lon_b.as_slice() {
        s
    } else {
        lon_owned = lon_b.as_array().to_vec();
        lon_owned.as_slice()
    };
    let lat_owned;
    let lat_slice = if let Ok(s) = lat_b.as_slice() {
        s
    } else {
        lat_owned = lat_b.as_array().to_vec();
        lat_owned.as_slice()
    };
    let n_lon = lon_slice.len().saturating_sub(1);
    let n_lat = lat_slice.len().saturating_sub(1);
    let areas = maybe_detach(py, n_lat.saturating_mul(n_lon), move || {
        core_rectilinear_cell_areas_km2(lon_slice, lat_slice)
    })
    .map_err(core_err_to_py)?;
    PyArray1::from_vec(py, areas).reshape([n_lat, n_lon])
}

#[pyfunction]
fn curvilinear_quad_areas_km2<'py>(
    py: Python<'py>,
    lon_b: PyReadonlyArray2<'py, f64>,
    lat_b: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let lb_shape = lon_b.shape();
    let pb_shape = lat_b.shape();
    if lb_shape != pb_shape {
        return Err(PyValueError::new_err(format!(
            "curvilinear lon_b shape {lb_shape:?} != lat_b shape {pb_shape:?}"
        )));
    }
    if lb_shape[0] < 2 || lb_shape[1] < 2 {
        return Err(PyValueError::new_err(format!(
            "curvilinear bounds shape {lb_shape:?} must be at least (2, 2)"
        )));
    }
    let n_lat = lb_shape[0] - 1;
    let n_lon = lb_shape[1] - 1;
    let lon_owned;
    let lon_slice = if let Some(s) = c_contiguous_slice_2d(&lon_b) {
        s
    } else {
        lon_owned = extract_2d_f64_vec(&lon_b);
        lon_owned.as_slice()
    };
    let lat_owned;
    let lat_slice = if let Some(s) = c_contiguous_slice_2d(&lat_b) {
        s
    } else {
        lat_owned = extract_2d_f64_vec(&lat_b);
        lat_owned.as_slice()
    };
    let areas = maybe_detach(py, n_lat.saturating_mul(n_lon), move || {
        core_curvilinear_quad_areas_km2(lon_slice, lat_slice, n_lat, n_lon)
    })
    .map_err(core_err_to_py)?;
    PyArray1::from_vec(py, areas).reshape([n_lat, n_lon])
}

#[pyfunction]
fn healpix_cell_area_km2(nside: u64) -> PyResult<f64> {
    core_healpix_cell_area_km2(nside).map_err(core_err_to_py)
}

fn extract_xy_pair(obj: &Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
    if let Ok(pair) = obj.extract::<(f64, f64)>() {
        return Ok(pair);
    }
    let seq = obj.cast::<PySequence>().map_err(|_| {
        PyValueError::new_err("coordinate point must be a 2-element (x, y) sequence")
    })?;
    if seq.len()? < 2 {
        return Err(PyValueError::new_err(
            "coordinate point must have at least 2 elements (x, y)",
        ));
    }
    let x = seq.get_item(0)?.extract::<f64>()?;
    let y = seq.get_item(1)?.extract::<f64>()?;
    Ok((x, y))
}

fn extract_xy_ring(obj: &Bound<'_, PyAny>) -> PyResult<Vec<(f64, f64)>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let shape = arr.shape();
        if shape[1] < 2 {
            return Err(PyValueError::new_err(
                "ring coordinate array must have shape (N, >=2)",
            ));
        }
        let view = arr.as_array();
        let mut ring = Vec::with_capacity(shape[0]);
        for row in 0..shape[0] {
            ring.push((view[[row, 0]], view[[row, 1]]));
        }
        return Ok(ring);
    }
    let mut ring = Vec::new();
    for item in obj.try_iter()? {
        ring.push(extract_xy_pair(&item?)?);
    }
    Ok(ring)
}

type FgbPolygonParts = Vec<Vec<Vec<(f64, f64)>>>;

fn extract_fgb_parts(obj: &Bound<'_, PyAny>) -> PyResult<FgbPolygonParts> {
    if obj.extract::<PyReadonlyArray2<'_, f64>>().is_ok() {
        return Ok(vec![vec![extract_xy_ring(obj)?]]);
    }
    let items: Vec<Bound<'_, PyAny>> = obj.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    if items.is_empty() {
        return Ok(Vec::new());
    }
    // Disambiguate 3-level single-part `[ring, ...]` vs 4-level multi-part `[part, ...]`.
    if items[0].extract::<PyReadonlyArray2<'_, f64>>().is_ok() {
        let mut rings = Vec::with_capacity(items.len());
        for r_obj in &items {
            rings.push(extract_xy_ring(r_obj)?);
        }
        return Ok(vec![rings]);
    }
    let mut is_ring_list = false;
    if let Ok(mut sub_it) = items[0].try_iter() {
        if let Some(Ok(first_elem)) = sub_it.next() {
            if first_elem.extract::<(f64, f64)>().is_ok() {
                is_ring_list = true;
            } else if let Ok(seq) = first_elem.cast::<PySequence>() {
                if seq.len().unwrap_or(0) >= 2
                    && seq.get_item(0).and_then(|v| v.extract::<f64>()).is_ok()
                {
                    is_ring_list = true;
                }
            }
        }
    }
    if is_ring_list {
        let mut rings = Vec::with_capacity(items.len());
        for r_obj in &items {
            rings.push(extract_xy_ring(r_obj)?);
        }
        return Ok(vec![rings]);
    }
    let mut parts = Vec::with_capacity(items.len());
    for part_obj in &items {
        let mut rings = Vec::new();
        for r_obj in part_obj.try_iter()? {
            rings.push(extract_xy_ring(&r_obj?)?);
        }
        parts.push(rings);
    }
    Ok(parts)
}

fn extract_fgb_attrs(obj: &Bound<'_, PyAny>) -> PyResult<Vec<(String, String)>> {
    if obj.is_none() {
        return Ok(Vec::new());
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let mut out = Vec::with_capacity(dict.len());
        for (k, v) in dict.iter() {
            if v.is_none() {
                continue;
            }
            let key = k.str()?.extract::<String>()?;
            let val = if let Ok(s) = v.cast::<PyString>() {
                s.to_str()?.to_owned()
            } else {
                v.str()?.extract::<String>()?
            };
            out.push((key, val));
        }
        return Ok(out);
    }
    let mut out = Vec::new();
    for item in obj.try_iter()? {
        let item = item?;
        let seq = item.cast::<PySequence>().map_err(|_| {
            PyValueError::new_err("attributes must be a dict or iterable of (key, value) pairs")
        })?;
        if seq.len()? != 2 {
            return Err(PyValueError::new_err("attribute pair must have length 2"));
        }
        let k = seq.get_item(0)?.str()?.extract::<String>()?;
        let v = seq.get_item(1)?;
        if v.is_none() {
            continue;
        }
        let val = if let Ok(s) = v.cast::<PyString>() {
            s.to_str()?.to_owned()
        } else {
            v.str()?.extract::<String>()?
        };
        out.push((k, val));
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (features, crs_epsg=Some(4326), index_node_size=16))]
fn write_fgb_polygons<'py>(
    py: Python<'py>,
    features: &Bound<'py, PyAny>,
    crs_epsg: Option<i32>,
    index_node_size: u16,
) -> PyResult<Bound<'py, PyBytes>> {
    let mut parsed = Vec::new();
    let mut total_pts = 0usize;
    for item in features.try_iter()? {
        let item = item?;
        let seq = item.cast::<PySequence>().map_err(|_| {
            PyValueError::new_err("each feature must be a 2-tuple (rings_per_part, attrs)")
        })?;
        if seq.len()? != 2 {
            return Err(PyValueError::new_err(
                "each feature must be a 2-tuple (rings_per_part, attrs)",
            ));
        }
        let parts = extract_fgb_parts(&seq.get_item(0)?)?;
        let attrs = extract_fgb_attrs(&seq.get_item(1)?)?;
        for poly in &parts {
            for ring in poly {
                total_pts += ring.len();
            }
        }
        parsed.push((parts, attrs));
    }
    let bytes = maybe_detach(py, total_pts, move || {
        core_write_fgb_polygons(&parsed, crs_epsg, index_node_size)
    })
    .map_err(core_err_to_py)?;
    Ok(PyBytes::new(py, &bytes))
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
    let out = maybe_detach(py, plane, move || {
        bitpacked_to_u64(&bytes, n_regions, plane)
    })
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

#[pymodule(gil_used = false)]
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
    m.add_function(wrap_pyfunction!(fill_coastal_halo_f64, m)?)?;
    m.add_function(wrap_pyfunction!(fill_coastal_halo_f32, m)?)?;
    m.add_function(wrap_pyfunction!(rectilinear_cell_areas_km2, m)?)?;
    m.add_function(wrap_pyfunction!(curvilinear_quad_areas_km2, m)?)?;
    m.add_function(wrap_pyfunction!(healpix_cell_area_km2, m)?)?;
    m.add_function(wrap_pyfunction!(write_fgb_polygons, m)?)?;
    m.add_function(wrap_pyfunction!(_validate_coord_pair_stub, m)?)?;
    Ok(())
}
