//! Zero-dependency Arrow C Data Interface & GeoArrow ingestion into `RegionArena`.
//!
//! Supports Python objects implementing `__arrow_c_array__` or `__arrow_c_stream__`,
//! decoding WKB (`"z"`, `"Z"`, `"vz"`) and native GeoArrow Polygon / MultiPolygon
//! layouts along with CRS extraction from `ARROW:extension:metadata` and attribute columns.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CStr};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyCapsule, PyCapsuleMethods, PyTuple, PyTupleMethods};
use regionmaskx_core::RegionArena;

use crate::ingest::{
    disambiguate_arena_keys, parse_wkb_parts, push_region_parts, MetadataColumns, RawPart,
};

// ---------------------------------------------------------------------------
// Arrow C Data Interface & C Stream Interface FFI structs
// ---------------------------------------------------------------------------

/// Arrow C Data Interface schema descriptor (`struct ArrowSchema`).
#[repr(C)]
pub struct ArrowSchema {
    pub format: *const c_char,
    pub name: *const c_char,
    pub metadata: *const c_char,
    pub flags: i64,
    pub n_children: i64,
    pub children: *mut *mut ArrowSchema,
    pub dictionary: *mut ArrowSchema,
    pub release: Option<unsafe extern "C" fn(*mut ArrowSchema)>,
    pub private_data: *mut c_void,
}

impl ArrowSchema {
    /// Returns an unpopulated (`release = None`) `ArrowSchema`.
    pub fn empty() -> Self {
        Self {
            format: std::ptr::null(),
            name: std::ptr::null(),
            metadata: std::ptr::null(),
            flags: 0,
            n_children: 0,
            children: std::ptr::null_mut(),
            dictionary: std::ptr::null_mut(),
            release: None,
            private_data: std::ptr::null_mut(),
        }
    }
}

impl Drop for ArrowSchema {
    fn drop(&mut self) {
        if let Some(release) = self.release {
            // SAFETY: `release` is non-null only for an owned Arrow C Data Interface schema
            // and is invoked once before clearing the callback pointer.
            unsafe { release(self as *mut ArrowSchema) };
        }
        self.release = None;
    }
}

/// Arrow C Data Interface array descriptor (`struct ArrowArray`).
#[repr(C)]
pub struct ArrowArray {
    pub length: i64,
    pub null_count: i64,
    pub offset: i64,
    pub n_buffers: i64,
    pub n_children: i64,
    pub buffers: *mut *const c_void,
    pub children: *mut *mut ArrowArray,
    pub dictionary: *mut ArrowArray,
    pub release: Option<unsafe extern "C" fn(*mut ArrowArray)>,
    pub private_data: *mut c_void,
}

impl ArrowArray {
    /// Returns an unpopulated (`release = None`) `ArrowArray`.
    pub fn empty() -> Self {
        Self {
            length: 0,
            null_count: 0,
            offset: 0,
            n_buffers: 0,
            n_children: 0,
            buffers: std::ptr::null_mut(),
            children: std::ptr::null_mut(),
            dictionary: std::ptr::null_mut(),
            release: None,
            private_data: std::ptr::null_mut(),
        }
    }
}

impl Drop for ArrowArray {
    fn drop(&mut self) {
        if let Some(release) = self.release {
            // SAFETY: `release` is non-null only for an owned Arrow C Data Interface array
            // and is invoked once before clearing the callback pointer.
            unsafe { release(self as *mut ArrowArray) };
        }
        self.release = None;
    }
}

/// Arrow C Stream Interface (`struct ArrowArrayStream`).
#[repr(C)]
pub struct ArrowArrayStream {
    pub get_schema: Option<unsafe extern "C" fn(*mut ArrowArrayStream, *mut ArrowSchema) -> c_int>,
    pub get_next: Option<unsafe extern "C" fn(*mut ArrowArrayStream, *mut ArrowArray) -> c_int>,
    pub get_last_error: Option<unsafe extern "C" fn(*mut ArrowArrayStream) -> *const c_char>,
    pub release: Option<unsafe extern "C" fn(*mut ArrowArrayStream)>,
    pub private_data: *mut c_void,
}

impl ArrowArrayStream {
    /// Returns an unpopulated (`release = None`) `ArrowArrayStream`.
    pub fn empty() -> Self {
        Self {
            get_schema: None,
            get_next: None,
            get_last_error: None,
            release: None,
            private_data: std::ptr::null_mut(),
        }
    }
}

impl Drop for ArrowArrayStream {
    fn drop(&mut self) {
        if let Some(release) = self.release {
            // SAFETY: `release` is non-null only for an owned Arrow C Stream Interface
            // and is invoked once before clearing the callback pointer.
            unsafe { release(self as *mut ArrowArrayStream) };
        }
        self.release = None;
    }
}

// ---------------------------------------------------------------------------
// PyCapsule ownership transfer helpers
// ---------------------------------------------------------------------------

fn take_schema_capsule(cap: &Bound<'_, PyAny>) -> PyResult<ArrowSchema> {
    let capsule = cap
        .cast::<PyCapsule>()
        .map_err(|_| PyValueError::new_err("expected PyCapsule for arrow_schema"))?;
    let ptr = capsule
        .pointer_checked(Some(c"arrow_schema"))?
        .cast::<ArrowSchema>()
        .as_ptr();
    // SAFETY: `pointer_checked` validates capsule name `arrow_schema` and non-null pointer;
    // replacing with `empty()` (`release = None`) transfers ownership out of the capsule.
    let owned = unsafe { std::ptr::replace(ptr, ArrowSchema::empty()) };
    if owned.release.is_none() {
        return Err(PyValueError::new_err(
            "arrow_schema PyCapsule has already been released",
        ));
    }
    Ok(owned)
}

fn take_array_capsule(cap: &Bound<'_, PyAny>) -> PyResult<ArrowArray> {
    let capsule = cap
        .cast::<PyCapsule>()
        .map_err(|_| PyValueError::new_err("expected PyCapsule for arrow_array"))?;
    let ptr = capsule
        .pointer_checked(Some(c"arrow_array"))?
        .cast::<ArrowArray>()
        .as_ptr();
    // SAFETY: `pointer_checked` validates capsule name `arrow_array` and non-null pointer;
    // replacing with `empty()` (`release = None`) transfers ownership out of the capsule.
    let owned = unsafe { std::ptr::replace(ptr, ArrowArray::empty()) };
    if owned.release.is_none() {
        return Err(PyValueError::new_err(
            "arrow_array PyCapsule has already been released",
        ));
    }
    Ok(owned)
}

fn take_stream_capsule(cap: &Bound<'_, PyAny>) -> PyResult<ArrowArrayStream> {
    let capsule = cap
        .cast::<PyCapsule>()
        .map_err(|_| PyValueError::new_err("expected PyCapsule for arrow_array_stream"))?;
    let ptr = capsule
        .pointer_checked(Some(c"arrow_array_stream"))?
        .cast::<ArrowArrayStream>()
        .as_ptr();
    // SAFETY: `pointer_checked` validates capsule name `arrow_array_stream` and non-null pointer;
    // replacing with `empty()` (`release = None`) transfers ownership out of the capsule.
    let owned = unsafe { std::ptr::replace(ptr, ArrowArrayStream::empty()) };
    if owned.release.is_none() {
        return Err(PyValueError::new_err(
            "arrow_array_stream PyCapsule has already been released",
        ));
    }
    Ok(owned)
}

fn stream_last_error(stream: &mut ArrowArrayStream, code: c_int) -> String {
    if let Some(get_err) = stream.get_last_error {
        // SAFETY: `stream` is valid and `get_last_error` is provided by the stream producer.
        let err_ptr = unsafe { get_err(stream as *mut ArrowArrayStream) };
        if !err_ptr.is_null() {
            // SAFETY: Producer guarantees a valid NUL-terminated C string when non-null.
            if let Ok(msg) = unsafe { CStr::from_ptr(err_ptr) }.to_str() {
                if !msg.is_empty() {
                    return msg.to_owned();
                }
            }
        }
    }
    format!("ArrowArrayStream error code {code}")
}

// ---------------------------------------------------------------------------
// ArrowSchema inspection & metadata / CRS parsing
// ---------------------------------------------------------------------------

fn cstr_opt<'a>(ptr: *const c_char) -> Option<&'a str> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Arrow C Data Interface guarantees NUL-terminated UTF-8 strings when non-null.
    unsafe { CStr::from_ptr(ptr) }.to_str().ok()
}

fn schema_format(schema: &ArrowSchema) -> Result<&str, String> {
    cstr_opt(schema.format)
        .ok_or_else(|| "ArrowSchema has null or invalid UTF-8 format".to_string())
}

fn schema_children(schema: &ArrowSchema) -> Result<Vec<&ArrowSchema>, String> {
    if schema.n_children < 0 {
        return Err(format!(
            "negative ArrowSchema n_children: {}",
            schema.n_children
        ));
    }
    let n = schema.n_children as usize;
    if n == 0 {
        return Ok(Vec::new());
    }
    if schema.children.is_null() {
        return Err("ArrowSchema has n_children > 0 but null children pointer".to_string());
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        // SAFETY: `children` points to `n_children` valid `*mut ArrowSchema` pointers.
        let child_ptr = unsafe { *schema.children.add(i) };
        if child_ptr.is_null() {
            return Err(format!("ArrowSchema child[{i}] is null"));
        }
        // SAFETY: Borrowed reference only; parent schema retains ownership and runs `release`.
        out.push(unsafe { &*child_ptr });
    }
    Ok(out)
}

fn schema_dictionary(schema: &ArrowSchema) -> Option<&ArrowSchema> {
    if schema.dictionary.is_null() {
        None
    } else {
        // SAFETY: Borrowed reference only; parent schema retains ownership and runs `release`.
        Some(unsafe { &*schema.dictionary })
    }
}

fn parse_schema_metadata(schema: &ArrowSchema) -> Result<HashMap<String, String>, String> {
    let mut map = HashMap::new();
    if schema.metadata.is_null() {
        return Ok(map);
    }
    let mut ptr = schema.metadata as *const u8;

    let read_i32 = |p: &mut *const u8| -> i32 {
        let mut buf = [0u8; 4];
        // SAFETY: Arrow C Data Interface metadata buffer encodes length-prefixed pairs in host endianness.
        unsafe {
            std::ptr::copy_nonoverlapping(*p, buf.as_mut_ptr(), 4);
            *p = p.add(4);
        }
        i32::from_ne_bytes(buf)
    };

    let num_pairs = read_i32(&mut ptr);
    if !(0..=65_536).contains(&num_pairs) {
        return Err(format!(
            "invalid ArrowSchema metadata pair count: {num_pairs}"
        ));
    }

    for _ in 0..num_pairs {
        let k_len = read_i32(&mut ptr);
        if k_len < 0 {
            return Err(format!("negative Arrow metadata key length: {k_len}"));
        }
        // SAFETY: Arrow C Data Interface guarantees `k_len` valid bytes at `ptr`.
        let k_bytes = unsafe { std::slice::from_raw_parts(ptr, k_len as usize) };
        // SAFETY: Advancing within metadata buffer by exact `k_len`.
        ptr = unsafe { ptr.add(k_len as usize) };
        let key = std::str::from_utf8(k_bytes)
            .map_err(|e| format!("invalid UTF-8 in Arrow metadata key: {e}"))?
            .to_owned();

        let v_len = read_i32(&mut ptr);
        if v_len < 0 {
            return Err(format!("negative Arrow metadata value length: {v_len}"));
        }
        // SAFETY: Arrow C Data Interface guarantees `v_len` valid bytes at `ptr`.
        let v_bytes = unsafe { std::slice::from_raw_parts(ptr, v_len as usize) };
        // SAFETY: Advancing within metadata buffer by exact `v_len`.
        ptr = unsafe { ptr.add(v_len as usize) };
        let val = String::from_utf8_lossy(v_bytes).into_owned();

        map.insert(key, val);
    }
    Ok(map)
}

fn extract_crs_from_metadata_map(meta: &HashMap<String, String>) -> Option<String> {
    if let Some(raw) = meta.get("ARROW:extension:metadata") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
                if let Some(obj) = val.as_object() {
                    if let Some(crs_val) = obj.get("crs") {
                        return match crs_val {
                            serde_json::Value::Null => None,
                            serde_json::Value::String(s) => {
                                if s.trim().is_empty() {
                                    None
                                } else {
                                    Some(s.clone())
                                }
                            }
                            other => Some(other.to_string()),
                        };
                    }
                    // JSON object without a "crs" key (e.g. {"edges": "planar"}) has no CRS.
                    return meta
                        .get("crs")
                        .map(|s| s.trim())
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned);
                }
            }
            if trimmed != "{}" {
                return Some(trimmed.to_owned());
            }
        }
    }
    if let Some(crs) = meta.get("crs").map(|s| s.trim()).filter(|s| !s.is_empty()) {
        return Some(crs.to_owned());
    }
    None
}

// ---------------------------------------------------------------------------
// ArrowArray safe buffer & element accessors
// ---------------------------------------------------------------------------

fn validate_array_header(array: &ArrowArray) -> Result<(usize, usize), String> {
    if array.length < 0 || array.offset < 0 || array.n_buffers < 0 || array.n_children < 0 {
        return Err("ArrowArray contains negative length/offset/n_buffers/n_children".to_string());
    }
    Ok((array.length as usize, array.offset as usize))
}

fn array_children(array: &ArrowArray) -> Result<Vec<&ArrowArray>, String> {
    if array.n_children < 0 {
        return Err(format!(
            "negative ArrowArray n_children: {}",
            array.n_children
        ));
    }
    let n = array.n_children as usize;
    if n == 0 {
        return Ok(Vec::new());
    }
    if array.children.is_null() {
        return Err("ArrowArray has n_children > 0 but null children pointer".to_string());
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        // SAFETY: `children` points to `n_children` valid `*mut ArrowArray` pointers.
        let child_ptr = unsafe { *array.children.add(i) };
        if child_ptr.is_null() {
            return Err(format!("ArrowArray child[{i}] is null"));
        }
        // SAFETY: Borrowed reference only; parent array retains ownership and runs `release`.
        out.push(unsafe { &*child_ptr });
    }
    Ok(out)
}

fn array_dictionary(array: &ArrowArray) -> Option<&ArrowArray> {
    if array.dictionary.is_null() {
        None
    } else {
        // SAFETY: Borrowed reference only; parent array retains ownership and runs `release`.
        Some(unsafe { &*array.dictionary })
    }
}

fn buffer_ptr(array: &ArrowArray, idx: usize) -> Result<*const u8, String> {
    if array.n_buffers < 0 || idx >= (array.n_buffers as usize) {
        return Err(format!(
            "ArrowArray missing buffer[{idx}] (n_buffers={})",
            array.n_buffers
        ));
    }
    if array.buffers.is_null() {
        return Err("ArrowArray has null buffers pointer".to_string());
    }
    // SAFETY: `idx < n_buffers` and `buffers` is non-null.
    let ptr = unsafe { *array.buffers.add(idx) };
    if ptr.is_null() {
        return Err(format!("ArrowArray buffer[{idx}] is null"));
    }
    Ok(ptr as *const u8)
}

#[inline]
fn get_bit(bitmap: *const u8, idx: usize) -> bool {
    // SAFETY: Caller verified validity bitmap covers `idx`.
    let byte = unsafe { *bitmap.add(idx >> 3) };
    (byte & (1u8 << (idx & 7))) != 0
}

fn array_is_valid(array: &ArrowArray, logical_idx: usize) -> Result<bool, String> {
    let (_len, offset) = validate_array_header(array)?;
    if array.n_buffers == 0 || array.buffers.is_null() {
        return Ok(true);
    }
    // SAFETY: `n_buffers >= 1` and `buffers` is non-null.
    let validity_ptr = unsafe { *array.buffers } as *const u8;
    if validity_ptr.is_null() {
        return Ok(true);
    }
    let phys_idx = offset
        .checked_add(logical_idx)
        .ok_or_else(|| "ArrowArray validity index overflow".to_string())?;
    Ok(get_bit(validity_ptr, phys_idx))
}

#[inline]
unsafe fn read_unaligned_at<T: Copy>(base: *const u8, elem_idx: usize) -> T {
    // SAFETY: Caller guarantees `base` is valid for reads of `T` at element index `elem_idx`.
    let ptr = unsafe { (base as *const T).add(elem_idx) };
    // SAFETY: `ptr` points within the caller-validated Arrow buffer.
    unsafe { std::ptr::read_unaligned(ptr) }
}

fn read_binary_item<'a>(
    array: &'a ArrowArray,
    format: &str,
    logical_idx: usize,
) -> Result<&'a [u8], String> {
    let (len, offset) = validate_array_header(array)?;
    if logical_idx >= len {
        return Err(format!("Arrow binary index {logical_idx} >= len {len}"));
    }
    let phys = offset + logical_idx;
    match format {
        "z" | "u" => {
            let off_ptr = buffer_ptr(array, 1)?;
            let data_ptr = buffer_ptr(array, 2)?;
            // SAFETY: Offsets buffer has at least `offset + length + 1` `i32` entries.
            let start = unsafe { read_unaligned_at::<i32>(off_ptr, phys) };
            // SAFETY: `phys + 1 <= offset + length`.
            let end = unsafe { read_unaligned_at::<i32>(off_ptr, phys + 1) };
            if start < 0 || end < start {
                return Err(format!("invalid Arrow 32-bit offsets [{start}, {end})"));
            }
            let slice_len = (end - start) as usize;
            // SAFETY: `data_ptr` covers `[start .. end)`.
            Ok(unsafe { std::slice::from_raw_parts(data_ptr.add(start as usize), slice_len) })
        }
        "Z" | "U" => {
            let off_ptr = buffer_ptr(array, 1)?;
            let data_ptr = buffer_ptr(array, 2)?;
            // SAFETY: Offsets buffer has at least `offset + length + 1` `i64` entries.
            let start = unsafe { read_unaligned_at::<i64>(off_ptr, phys) };
            // SAFETY: `phys + 1 <= offset + length`.
            let end = unsafe { read_unaligned_at::<i64>(off_ptr, phys + 1) };
            if start < 0 || end < start {
                return Err(format!("invalid Arrow 64-bit offsets [{start}, {end})"));
            }
            let slice_len = usize::try_from(end - start)
                .map_err(|_| "Arrow 64-bit binary item exceeds usize".to_string())?;
            let start_u = usize::try_from(start)
                .map_err(|_| "Arrow 64-bit binary offset exceeds usize".to_string())?;
            // SAFETY: `data_ptr` covers `[start .. end)`.
            Ok(unsafe { std::slice::from_raw_parts(data_ptr.add(start_u), slice_len) })
        }
        "vz" | "vu" => {
            let views_ptr = buffer_ptr(array, 1)?;
            // SAFETY: View buffer has `offset + length` 16-byte view entries.
            let view = unsafe { read_unaligned_at::<[u8; 16]>(views_ptr, phys) };
            let item_len_i32 = i32::from_le_bytes([view[0], view[1], view[2], view[3]]);
            if item_len_i32 < 0 {
                return Err(format!("negative Arrow BinaryView length {item_len_i32}"));
            }
            let item_len = item_len_i32 as usize;
            if item_len <= 12 {
                // SAFETY: Inline bytes sit inside `views_ptr + phys*16 + 4` for `item_len <= 12`.
                let inline_ptr = unsafe { views_ptr.add(phys * 16 + 4) };
                // SAFETY: `inline_ptr` covers `item_len <= 12` inline bytes within the view slot.
                Ok(unsafe { std::slice::from_raw_parts(inline_ptr, item_len) })
            } else {
                let buf_idx = i32::from_le_bytes([view[8], view[9], view[10], view[11]]);
                let byte_off = i32::from_le_bytes([view[12], view[13], view[14], view[15]]);
                if buf_idx < 0 || byte_off < 0 {
                    return Err("negative Arrow BinaryView buffer index or offset".to_string());
                }
                let n_bufs = array.n_buffers as usize;
                if n_bufs < 4 {
                    return Err("Arrow BinaryView missing variadic buffers".to_string());
                }
                let var_count = n_bufs - 3;
                let b_idx = buf_idx as usize;
                if b_idx >= var_count {
                    return Err(format!(
                        "Arrow BinaryView buffer index {b_idx} >= variadic buffer count {var_count}"
                    ));
                }
                let sizes_ptr = buffer_ptr(array, n_bufs - 1)?;
                // SAFETY: Trailing buffer stores `var_count` `i64` byte lengths of variadic buffers.
                let var_len = unsafe { read_unaligned_at::<i64>(sizes_ptr, b_idx) };
                let end_off = i64::from(byte_off) + i64::from(item_len_i32);
                if var_len < 0 || end_off > var_len {
                    return Err(format!(
                        "Arrow BinaryView slice [{}..{}] exceeds variadic buffer length {var_len}",
                        byte_off, end_off
                    ));
                }
                let var_ptr = buffer_ptr(array, 2 + b_idx)?;
                // SAFETY: Checked `[byte_off .. byte_off + item_len] <= var_len`.
                Ok(unsafe { std::slice::from_raw_parts(var_ptr.add(byte_off as usize), item_len) })
            }
        }
        other => Err(format!(
            "expected Arrow binary format ('z'/'Z'/'vz'), got '{other}'"
        )),
    }
}

fn read_list_range(
    array: &ArrowArray,
    format: &str,
    logical_idx: usize,
) -> Result<(usize, usize), String> {
    let (len, offset) = validate_array_header(array)?;
    if logical_idx >= len {
        return Err(format!("Arrow list index {logical_idx} >= len {len}"));
    }
    let phys = offset + logical_idx;
    let off_ptr = buffer_ptr(array, 1)?;
    match format {
        "+l" => {
            // SAFETY: `+l` offsets buffer holds `i32` entries up to `offset + length`.
            let start = unsafe { read_unaligned_at::<i32>(off_ptr, phys) };
            // SAFETY: `phys + 1 <= offset + length`.
            let end = unsafe { read_unaligned_at::<i32>(off_ptr, phys + 1) };
            if start < 0 || end < start {
                return Err(format!("invalid Arrow +l list offsets [{start}, {end})"));
            }
            Ok((start as usize, end as usize))
        }
        "+L" => {
            // SAFETY: `+L` offsets buffer holds `i64` entries up to `offset + length`.
            let start = unsafe { read_unaligned_at::<i64>(off_ptr, phys) };
            // SAFETY: `phys + 1 <= offset + length`.
            let end = unsafe { read_unaligned_at::<i64>(off_ptr, phys + 1) };
            if start < 0 || end < start {
                return Err(format!("invalid Arrow +L list offsets [{start}, {end})"));
            }
            let s =
                usize::try_from(start).map_err(|_| "Arrow +L offset exceeds usize".to_string())?;
            let e =
                usize::try_from(end).map_err(|_| "Arrow +L offset exceeds usize".to_string())?;
            Ok((s, e))
        }
        other => Err(format!(
            "expected Arrow list format '+l' or '+L', got '{other}'"
        )),
    }
}

fn read_float_at(array: &ArrowArray, format: &str, logical_idx: usize) -> Result<f64, String> {
    let (len, offset) = validate_array_header(array)?;
    if logical_idx >= len {
        return Err(format!("Arrow float index {logical_idx} >= len {len}"));
    }
    let phys = offset + logical_idx;
    let data_ptr = buffer_ptr(array, 1)?;
    match format {
        "g" => {
            // SAFETY: `"g"` buffer stores `f64` elements covering `offset + length`.
            Ok(unsafe { read_unaligned_at::<f64>(data_ptr, phys) })
        }
        "f" => {
            // SAFETY: `"f"` buffer stores `f32` elements covering `offset + length`.
            Ok(f64::from(unsafe {
                read_unaligned_at::<f32>(data_ptr, phys)
            }))
        }
        other => Err(format!(
            "expected Arrow float coordinate format ('g' or 'f'), got '{other}'"
        )),
    }
}

// ---------------------------------------------------------------------------
// Native GeoArrow Coordinate / Polygon / MultiPolygon decoders
// ---------------------------------------------------------------------------

enum CoordReader<'a> {
    Interleaved {
        coord_len: usize,
        coord_offset: usize,
        width: usize,
        values_array: &'a ArrowArray,
        values_fmt: &'a str,
    },
    Struct {
        coord_len: usize,
        coord_offset: usize,
        x_array: &'a ArrowArray,
        x_fmt: &'a str,
        y_array: &'a ArrowArray,
        y_fmt: &'a str,
    },
}

impl<'a> CoordReader<'a> {
    fn from_schema_and_array(
        schema: &'a ArrowSchema,
        array: &'a ArrowArray,
    ) -> Result<Self, String> {
        let (coord_len, coord_offset) = validate_array_header(array)?;
        let fmt = schema_format(schema)?;
        let s_children = schema_children(schema)?;
        let a_children = array_children(array)?;
        if s_children.len() != a_children.len() {
            return Err(
                "ArrowSchema and ArrowArray child count mismatch on coordinates".to_string(),
            );
        }

        if let Some(rest) = fmt.strip_prefix("+w:") {
            let width: usize = rest
                .parse()
                .map_err(|_| format!("invalid FixedSizeList coordinate format '{fmt}'"))?;
            if width < 2 {
                return Err(format!(
                    "GeoArrow coordinate FixedSizeList width must be >= 2, got {width}"
                ));
            }
            if s_children.len() != 1 {
                return Err("GeoArrow +w coordinate array must have exactly 1 child".to_string());
            }
            let child_fmt = schema_format(s_children[0])?;
            if child_fmt != "g" && child_fmt != "f" {
                return Err(format!(
                    "unsupported GeoArrow coordinate scalar format '{child_fmt}' (expected 'g' or 'f')"
                ));
            }
            Ok(Self::Interleaved {
                coord_len,
                coord_offset,
                width,
                values_array: a_children[0],
                values_fmt: child_fmt,
            })
        } else if fmt == "+s" {
            if s_children.len() < 2 {
                return Err(
                    "GeoArrow struct coordinate array must have at least 2 children".to_string(),
                );
            }
            let mut x_idx = 0usize;
            let mut y_idx = 1usize;
            for (i, ch) in s_children.iter().enumerate() {
                if let Some(name) = cstr_opt(ch.name) {
                    if name.eq_ignore_ascii_case("x") || name.eq_ignore_ascii_case("lon") {
                        x_idx = i;
                    } else if name.eq_ignore_ascii_case("y") || name.eq_ignore_ascii_case("lat") {
                        y_idx = i;
                    }
                }
            }
            let x_fmt = schema_format(s_children[x_idx])?;
            let y_fmt = schema_format(s_children[y_idx])?;
            if (x_fmt != "g" && x_fmt != "f") || (y_fmt != "g" && y_fmt != "f") {
                return Err(format!(
                    "unsupported GeoArrow struct coordinate formats ('{x_fmt}', '{y_fmt}')"
                ));
            }
            Ok(Self::Struct {
                coord_len,
                coord_offset,
                x_array: a_children[x_idx],
                x_fmt,
                y_array: a_children[y_idx],
                y_fmt,
            })
        } else {
            Err(format!(
                "unsupported GeoArrow coordinate format '{fmt}' (expected '+w:2' or '+s')"
            ))
        }
    }

    fn read_ring(
        &self,
        vert_start: usize,
        vert_end: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let count = vert_end.saturating_sub(vert_start);
        let mut lons = Vec::with_capacity(count);
        let mut lats = Vec::with_capacity(count);
        match self {
            Self::Interleaved {
                coord_len,
                coord_offset,
                width,
                values_array,
                values_fmt,
            } => {
                if vert_end > *coord_len {
                    return Err(format!(
                        "GeoArrow coordinate index {vert_end} exceeds coordinate length {coord_len}"
                    ));
                }
                for v in vert_start..vert_end {
                    let base = (*coord_offset + v) * *width;
                    lons.push(read_float_at(values_array, values_fmt, base)?);
                    lats.push(read_float_at(values_array, values_fmt, base + 1)?);
                }
            }
            Self::Struct {
                coord_len,
                coord_offset,
                x_array,
                x_fmt,
                y_array,
                y_fmt,
            } => {
                if vert_end > *coord_len {
                    return Err(format!(
                        "GeoArrow coordinate index {vert_end} exceeds coordinate length {coord_len}"
                    ));
                }
                for v in vert_start..vert_end {
                    let idx = *coord_offset + v;
                    lons.push(read_float_at(x_array, x_fmt, idx)?);
                    lats.push(read_float_at(y_array, y_fmt, idx)?);
                }
            }
        }
        Ok((lons, lats))
    }
}

#[derive(Clone, Copy)]
enum GeomColumnKind {
    Wkb,
    Polygon,
    MultiPolygon,
}

fn list_nesting_depth(schema: &ArrowSchema) -> Result<usize, String> {
    let mut depth = 0usize;
    let mut cur = schema;
    loop {
        let fmt = schema_format(cur)?;
        if fmt == "+l" || fmt == "+L" {
            depth += 1;
            let children = schema_children(cur)?;
            if children.len() != 1 {
                return Err(format!("Arrow list format '{fmt}' must have 1 child"));
            }
            cur = children[0];
        } else {
            break;
        }
    }
    Ok(depth)
}

fn detect_geom_column_kind(schema: &ArrowSchema) -> Result<Option<GeomColumnKind>, String> {
    let fmt = schema_format(schema)?;
    let meta = parse_schema_metadata(schema)?;
    let ext = meta.get("ARROW:extension:name").map(|s| s.as_str());

    if matches!(ext, Some("geoarrow.wkb") | Some("ogc.wkb")) || matches!(fmt, "z" | "Z" | "vz") {
        return Ok(Some(GeomColumnKind::Wkb));
    }
    if ext == Some("geoarrow.polygon") {
        return Ok(Some(GeomColumnKind::Polygon));
    }
    if ext == Some("geoarrow.multipolygon") {
        return Ok(Some(GeomColumnKind::MultiPolygon));
    }
    if fmt == "+l" || fmt == "+L" {
        let depth = list_nesting_depth(schema)?;
        if depth == 2 {
            return Ok(Some(GeomColumnKind::Polygon));
        }
        if depth == 3 {
            return Ok(Some(GeomColumnKind::MultiPolygon));
        }
    }
    Ok(None)
}

enum GeomDecoder<'a> {
    Wkb {
        array: &'a ArrowArray,
        fmt: &'a str,
    },
    Polygon {
        polys_array: &'a ArrowArray,
        polys_fmt: &'a str,
        rings_array: &'a ArrowArray,
        rings_fmt: &'a str,
        coords: CoordReader<'a>,
    },
    MultiPolygon {
        mp_array: &'a ArrowArray,
        mp_fmt: &'a str,
        polys_array: &'a ArrowArray,
        polys_fmt: &'a str,
        rings_array: &'a ArrowArray,
        rings_fmt: &'a str,
        coords: CoordReader<'a>,
    },
}

impl<'a> GeomDecoder<'a> {
    fn build(
        schema: &'a ArrowSchema,
        array: &'a ArrowArray,
        kind: GeomColumnKind,
    ) -> Result<Self, String> {
        match kind {
            GeomColumnKind::Wkb => {
                let fmt = schema_format(schema)?;
                if !matches!(fmt, "z" | "Z" | "vz") {
                    return Err(format!(
                        "GeoArrow WKB column expected binary format ('z', 'Z', or 'vz'), got '{fmt}'"
                    ));
                }
                Ok(Self::Wkb { array, fmt })
            }
            GeomColumnKind::Polygon => {
                let polys_fmt = schema_format(schema)?;
                let p_s_ch = schema_children(schema)?;
                let p_a_ch = array_children(array)?;
                if p_s_ch.len() != 1 || p_a_ch.len() != 1 {
                    return Err("GeoArrow Polygon outer list must have 1 child".to_string());
                }
                let rings_schema = p_s_ch[0];
                let rings_array = p_a_ch[0];
                let rings_fmt = schema_format(rings_schema)?;
                let r_s_ch = schema_children(rings_schema)?;
                let r_a_ch = array_children(rings_array)?;
                if r_s_ch.len() != 1 || r_a_ch.len() != 1 {
                    return Err("GeoArrow Polygon rings list must have 1 child".to_string());
                }
                let coords = CoordReader::from_schema_and_array(r_s_ch[0], r_a_ch[0])?;
                Ok(Self::Polygon {
                    polys_array: array,
                    polys_fmt,
                    rings_array,
                    rings_fmt,
                    coords,
                })
            }
            GeomColumnKind::MultiPolygon => {
                let mp_fmt = schema_format(schema)?;
                let m_s_ch = schema_children(schema)?;
                let m_a_ch = array_children(array)?;
                if m_s_ch.len() != 1 || m_a_ch.len() != 1 {
                    return Err("GeoArrow MultiPolygon outer list must have 1 child".to_string());
                }
                let polys_schema = m_s_ch[0];
                let polys_array = m_a_ch[0];
                let polys_fmt = schema_format(polys_schema)?;
                let p_s_ch = schema_children(polys_schema)?;
                let p_a_ch = array_children(polys_array)?;
                if p_s_ch.len() != 1 || p_a_ch.len() != 1 {
                    return Err("GeoArrow MultiPolygon polygon list must have 1 child".to_string());
                }
                let rings_schema = p_s_ch[0];
                let rings_array = p_a_ch[0];
                let rings_fmt = schema_format(rings_schema)?;
                let r_s_ch = schema_children(rings_schema)?;
                let r_a_ch = array_children(rings_array)?;
                if r_s_ch.len() != 1 || r_a_ch.len() != 1 {
                    return Err("GeoArrow MultiPolygon rings list must have 1 child".to_string());
                }
                let coords = CoordReader::from_schema_and_array(r_s_ch[0], r_a_ch[0])?;
                Ok(Self::MultiPolygon {
                    mp_array: array,
                    mp_fmt,
                    polys_array,
                    polys_fmt,
                    rings_array,
                    rings_fmt,
                    coords,
                })
            }
        }
    }

    fn len(&self) -> Result<usize, String> {
        let arr = match self {
            Self::Wkb { array, .. } => array,
            Self::Polygon { polys_array, .. } => polys_array,
            Self::MultiPolygon { mp_array, .. } => mp_array,
        };
        Ok(validate_array_header(arr)?.0)
    }

    fn decode_row(&self, logical_idx: usize) -> Result<Option<Vec<RawPart>>, String> {
        match self {
            Self::Wkb { array, fmt } => {
                if !array_is_valid(array, logical_idx)? {
                    return Ok(None);
                }
                let bytes = read_binary_item(array, fmt, logical_idx)?;
                if bytes.is_empty() {
                    return Ok(None);
                }
                Ok(Some(parse_wkb_parts(bytes)?))
            }
            Self::Polygon {
                polys_array,
                polys_fmt,
                rings_array,
                rings_fmt,
                coords,
            } => {
                if !array_is_valid(polys_array, logical_idx)? {
                    return Ok(None);
                }
                let (r_start, r_end) = read_list_range(polys_array, polys_fmt, logical_idx)?;
                if r_start >= r_end {
                    return Ok(None);
                }
                let mut rings = Vec::with_capacity(r_end - r_start);
                for r_idx in r_start..r_end {
                    let (v_start, v_end) = read_list_range(rings_array, rings_fmt, r_idx)?;
                    let (lons, lats) = coords.read_ring(v_start, v_end)?;
                    rings.push((lons, lats, r_idx > r_start));
                }
                Ok(Some(vec![RawPart {
                    rings,
                    explicit_pole: None,
                    explicit_antimeridian: None,
                }]))
            }
            Self::MultiPolygon {
                mp_array,
                mp_fmt,
                polys_array,
                polys_fmt,
                rings_array,
                rings_fmt,
                coords,
            } => {
                if !array_is_valid(mp_array, logical_idx)? {
                    return Ok(None);
                }
                let (p_start, p_end) = read_list_range(mp_array, mp_fmt, logical_idx)?;
                if p_start >= p_end {
                    return Ok(None);
                }
                let mut parts = Vec::with_capacity(p_end - p_start);
                for p_idx in p_start..p_end {
                    if !array_is_valid(polys_array, p_idx)? {
                        continue;
                    }
                    let (r_start, r_end) = read_list_range(polys_array, polys_fmt, p_idx)?;
                    if r_start >= r_end {
                        continue;
                    }
                    let mut rings = Vec::with_capacity(r_end - r_start);
                    for r_idx in r_start..r_end {
                        let (v_start, v_end) = read_list_range(rings_array, rings_fmt, r_idx)?;
                        let (lons, lats) = coords.read_ring(v_start, v_end)?;
                        rings.push((lons, lats, r_idx > r_start));
                    }
                    parts.push(RawPart {
                        rings,
                        explicit_pole: None,
                        explicit_antimeridian: None,
                    });
                }
                Ok(Some(parts))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Arrow scalar attribute column decoding
// ---------------------------------------------------------------------------

fn read_scalar_as_string(
    schema: &ArrowSchema,
    array: &ArrowArray,
    logical_idx: usize,
) -> Result<Option<String>, String> {
    let (len, offset) = validate_array_header(array)?;
    if logical_idx >= len {
        return Ok(None);
    }
    if !array_is_valid(array, logical_idx)? {
        return Ok(None);
    }
    let fmt = schema_format(schema)?;

    // Resolve dictionary-encoded scalar arrays if present
    if let (Some(dict_schema), Some(dict_array)) =
        (schema_dictionary(schema), array_dictionary(array))
    {
        let dict_idx_i64 = read_integer_at(fmt, array, offset + logical_idx)?;
        if dict_idx_i64 < 0 {
            return Ok(None);
        }
        return read_scalar_as_string(dict_schema, dict_array, dict_idx_i64 as usize);
    }

    let phys = offset + logical_idx;
    match fmt {
        "u" | "U" | "vu" => {
            let bytes = read_binary_item(array, fmt, logical_idx)?;
            let s = std::str::from_utf8(bytes)
                .map_err(|e| format!("invalid UTF-8 in Arrow string column: {e}"))?;
            Ok(Some(s.to_owned()))
        }
        "b" => {
            let ptr = buffer_ptr(array, 1)?;
            Ok(Some(get_bit(ptr, phys).to_string()))
        }
        "c" | "C" | "s" | "S" | "i" | "I" | "l" => {
            let v = read_integer_at(fmt, array, phys)?;
            Ok(Some(v.to_string()))
        }
        "L" => {
            let ptr = buffer_ptr(array, 1)?;
            // SAFETY: `"L"` buffer stores `u64` values covering `offset + length`.
            let v = unsafe { read_unaligned_at::<u64>(ptr, phys) };
            Ok(Some(v.to_string()))
        }
        "f" => {
            let ptr = buffer_ptr(array, 1)?;
            // SAFETY: `"f"` buffer stores `f32` values covering `offset + length`.
            let v = unsafe { read_unaligned_at::<f32>(ptr, phys) };
            Ok(Some(v.to_string()))
        }
        "g" => {
            let ptr = buffer_ptr(array, 1)?;
            // SAFETY: `"g"` buffer stores `f64` values covering `offset + length`.
            let v = unsafe { read_unaligned_at::<f64>(ptr, phys) };
            Ok(Some(v.to_string()))
        }
        _ => Ok(None),
    }
}

fn read_integer_at(fmt: &str, array: &ArrowArray, phys: usize) -> Result<i64, String> {
    let ptr = buffer_ptr(array, 1)?;
    match fmt {
        "c" => {
            // SAFETY: Format `"c"` guarantees signed 8-bit integer elements at valid index `phys`.
            Ok(i64::from(unsafe { read_unaligned_at::<i8>(ptr, phys) }))
        }
        "C" => {
            // SAFETY: Format `"C"` guarantees unsigned 8-bit integer elements at valid index `phys`.
            Ok(i64::from(unsafe { read_unaligned_at::<u8>(ptr, phys) }))
        }
        "s" => {
            // SAFETY: Format `"s"` guarantees signed 16-bit integer elements at valid index `phys`.
            Ok(i64::from(unsafe { read_unaligned_at::<i16>(ptr, phys) }))
        }
        "S" => {
            // SAFETY: Format `"S"` guarantees unsigned 16-bit integer elements at valid index `phys`.
            Ok(i64::from(unsafe { read_unaligned_at::<u16>(ptr, phys) }))
        }
        "i" => {
            // SAFETY: Format `"i"` guarantees signed 32-bit integer elements at valid index `phys`.
            Ok(i64::from(unsafe { read_unaligned_at::<i32>(ptr, phys) }))
        }
        "I" => {
            // SAFETY: Format `"I"` guarantees unsigned 32-bit integer elements at valid index `phys`.
            Ok(i64::from(unsafe { read_unaligned_at::<u32>(ptr, phys) }))
        }
        "l" => {
            // SAFETY: Format `"l"` guarantees signed 64-bit integer elements at valid index `phys`.
            Ok(unsafe { read_unaligned_at::<i64>(ptr, phys) })
        }
        other => Err(format!("unsupported Arrow integer format '{other}'")),
    }
}

// ---------------------------------------------------------------------------
// Batch ingestion into RegionArena + MetadataColumns
// ---------------------------------------------------------------------------

struct ResolvedTable<'a> {
    geom_schema: &'a ArrowSchema,
    geom_array: &'a ArrowArray,
    geom_kind: GeomColumnKind,
    attr_cols: Vec<(String, &'a ArrowSchema, &'a ArrowArray)>,
    row_offset_in_children: usize,
    n_rows: usize,
}

fn resolve_batch_columns<'a>(
    schema: &'a ArrowSchema,
    array: &'a ArrowArray,
    geom_col: Option<&str>,
) -> Result<ResolvedTable<'a>, String> {
    let (batch_len, batch_offset) = validate_array_header(array)?;

    // Check if the top-level schema is itself a single geometry column (not a table struct)
    if geom_col.is_none() {
        if let Some(kind) = detect_geom_column_kind(schema)? {
            return Ok(ResolvedTable {
                geom_schema: schema,
                geom_array: array,
                geom_kind: kind,
                attr_cols: Vec::new(),
                row_offset_in_children: 0,
                n_rows: batch_len,
            });
        }
    }

    let fmt = schema_format(schema)?;
    if fmt != "+s" {
        return Err(format!(
            "expected Arrow Struct table ('+s') or GeoArrow geometry array, got format '{fmt}'"
        ));
    }

    let s_children = schema_children(schema)?;
    let a_children = array_children(array)?;
    if s_children.len() != a_children.len() {
        return Err("Arrow table schema and array child count mismatch".to_string());
    }

    let mut geom_idx: Option<(usize, GeomColumnKind)> = None;
    if let Some(target_name) = geom_col {
        for (i, ch) in s_children.iter().enumerate() {
            if cstr_opt(ch.name) == Some(target_name) {
                let kind = detect_geom_column_kind(ch)?.ok_or_else(|| {
                    format!("column '{target_name}' does not have a supported GeoArrow/WKB format")
                })?;
                geom_idx = Some((i, kind));
                break;
            }
        }
        if geom_idx.is_none() {
            return Err(format!(
                "geometry column '{target_name}' not found in Arrow table"
            ));
        }
    } else {
        // Priority 1: explicit GeoArrow/OGC extension metadata
        for (i, ch) in s_children.iter().enumerate() {
            let meta = parse_schema_metadata(ch)?;
            if let Some(ext) = meta.get("ARROW:extension:name") {
                if ext.starts_with("geoarrow.") || ext.starts_with("ogc.") {
                    if let Some(kind) = detect_geom_column_kind(ch)? {
                        geom_idx = Some((i, kind));
                        break;
                    }
                }
            }
        }
        // Priority 2: conventional geometry column names
        if geom_idx.is_none() {
            const GEOM_NAMES: [&str; 5] = ["geometry", "geom", "wkb_geometry", "shape", "the_geom"];
            for (i, ch) in s_children.iter().enumerate() {
                if let Some(name) = cstr_opt(ch.name) {
                    if GEOM_NAMES.iter().any(|g| name.eq_ignore_ascii_case(g)) {
                        if let Some(kind) = detect_geom_column_kind(ch)? {
                            geom_idx = Some((i, kind));
                            break;
                        }
                    }
                }
            }
        }
        // Priority 3: first binary / nested polygon list column
        if geom_idx.is_none() {
            for (i, ch) in s_children.iter().enumerate() {
                if let Some(kind) = detect_geom_column_kind(ch)? {
                    geom_idx = Some((i, kind));
                    break;
                }
            }
        }
    }

    let (g_idx, geom_kind) = geom_idx.ok_or_else(|| {
        "could not locate a GeoArrow or WKB geometry column in Arrow table".to_string()
    })?;

    let mut attr_cols = Vec::new();
    for (i, (&s_ch, &a_ch)) in s_children.iter().zip(a_children.iter()).enumerate() {
        if i == g_idx {
            continue;
        }
        let col_name = cstr_opt(s_ch.name)
            .map(str::to_owned)
            .unwrap_or_else(|| format!("col_{i}"));
        attr_cols.push((col_name, s_ch, a_ch));
    }

    Ok(ResolvedTable {
        geom_schema: s_children[g_idx],
        geom_array: a_children[g_idx],
        geom_kind,
        attr_cols,
        row_offset_in_children: batch_offset,
        n_rows: batch_len,
    })
}

fn parse_i32_str(s: &str) -> Option<i32> {
    let trimmed = s.trim();
    trimmed.parse::<i32>().ok().or_else(|| {
        trimmed.parse::<f64>().ok().and_then(|f| {
            if f.is_finite()
                && f.fract() == 0.0
                && (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&f)
            {
                Some(f as i32)
            } else {
                None
            }
        })
    })
}

fn pick_row_str(row_vals: &HashMap<&str, Option<String>>, keys: &[&str]) -> Option<String> {
    for &k in keys {
        if let Some(Some(s)) = row_vals.get(k) {
            if !s.is_empty() {
                return Some(s.clone());
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn ingest_arrow_batch(
    schema: &ArrowSchema,
    array: &ArrowArray,
    geom_col: Option<&str>,
    number_col: Option<&str>,
    name_col: Option<&str>,
    abbrev_col: Option<&str>,
    iso_col: Option<&str>,
    convert_gcj02: bool,
    arena: &mut RegionArena,
    metadata: &mut MetadataColumns,
    crs_out: &mut Option<String>,
) -> Result<(), String> {
    let resolved = resolve_batch_columns(schema, array, geom_col)?;

    if crs_out.is_none() {
        let geom_meta = parse_schema_metadata(resolved.geom_schema)?;
        if let Some(crs) = extract_crs_from_metadata_map(&geom_meta) {
            *crs_out = Some(crs);
        } else {
            let root_meta = parse_schema_metadata(schema)?;
            if let Some(crs) = extract_crs_from_metadata_map(&root_meta) {
                *crs_out = Some(crs);
            }
        }
    }

    for (col_name, _, _) in &resolved.attr_cols {
        if !metadata.contains_key(col_name) {
            let existing_len = arena.len();
            metadata.insert(col_name.clone(), vec![None; existing_len]);
        }
    }

    let decoder = GeomDecoder::build(
        resolved.geom_schema,
        resolved.geom_array,
        resolved.geom_kind,
    )?;
    let geom_len = decoder.len()?;
    let n_rows = resolved.n_rows;
    if resolved.row_offset_in_children + n_rows > geom_len {
        return Err("Arrow geometry column shorter than parent struct length".to_string());
    }

    for row in 0..n_rows {
        let child_idx = resolved.row_offset_in_children + row;
        let Some(parts) = decoder.decode_row(child_idx)? else {
            continue;
        };
        if parts.is_empty() {
            continue;
        }

        let mut row_vals: HashMap<&str, Option<String>> =
            HashMap::with_capacity(resolved.attr_cols.len());
        let mut owned_vals: Vec<(String, Option<String>)> =
            Vec::with_capacity(resolved.attr_cols.len());
        for (col_name, col_schema, col_array) in &resolved.attr_cols {
            let val = read_scalar_as_string(col_schema, col_array, child_idx)?;
            owned_vals.push((col_name.clone(), val));
        }
        for (col_name, val) in &owned_vals {
            row_vals.insert(col_name.as_str(), val.clone());
        }

        let region_idx = arena.len();
        let number = match number_col {
            Some(c) => pick_row_str(&row_vals, &[c]).and_then(|s| parse_i32_str(&s)),
            None => pick_row_str(
                &row_vals,
                &[
                    "number", "NUMBER", "id", "ID", "adcode", "ADCODE", "code", "CODE", "OBJECTID",
                    "FID",
                ],
            )
            .and_then(|s| parse_i32_str(&s)),
        }
        .unwrap_or(region_idx as i32);

        let name = match name_col {
            Some(c) => pick_row_str(&row_vals, &[c]),
            None => pick_row_str(
                &row_vals,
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
            Some(c) => pick_row_str(&row_vals, &[c]),
            None => pick_row_str(
                &row_vals,
                &[
                    "abbrev", "ABBREV", "abbr", "ABBR", "ISO_A3", "iso_a3", "ADM0_A3",
                ],
            ),
        }
        .unwrap_or_else(|| format!("r{number}"));

        let iso_a3 = match iso_col {
            Some(c) => pick_row_str(&row_vals, &[c]),
            None => pick_row_str(&row_vals, &["iso_a3", "ISO_A3", "ADM0_A3", "ISO3"]),
        };

        push_region_parts(arena, number, name, abbrev, iso_a3, parts, convert_gcj02)?;

        for (col_name, val) in owned_vals {
            if let Some(vec) = metadata.get_mut(&col_name) {
                while vec.len() < region_idx {
                    vec.push(None);
                }
                vec.push(val);
            }
        }
        let target_len = arena.len();
        for vec in metadata.values_mut() {
            while vec.len() < target_len {
                vec.push(None);
            }
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Public PyO3 entry points
// ---------------------------------------------------------------------------

/// Ingests a Python GeoArrow / Arrow object (`__arrow_c_array__`, `__arrow_c_stream__`,
/// `(arrow_schema, arrow_array)` capsule tuple, or `arrow_array_stream` capsule) into a
/// [`RegionArena`], returning `(arena, crs, metadata_columns)`.
#[allow(dead_code)]
pub fn arena_from_geoarrow_py(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    geom_col: Option<&str>,
) -> PyResult<(RegionArena, Option<String>, MetadataColumns)> {
    arena_from_geoarrow_py_with_cols(py, obj, geom_col, None, None, None, None, false)
}

/// Ingests a Python GeoArrow / Arrow object with explicit metadata column overrides and
/// optional GCJ-02 to WGS-84 coordinate conversion.
#[allow(clippy::too_many_arguments)]
pub fn arena_from_geoarrow_py_with_cols(
    _py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    geom_col: Option<&str>,
    number_col: Option<&str>,
    name_col: Option<&str>,
    abbrev_col: Option<&str>,
    iso_col: Option<&str>,
    convert_gcj02: bool,
) -> PyResult<(RegionArena, Option<String>, MetadataColumns)> {
    let mut arena = RegionArena::new();
    let mut metadata: MetadataColumns = HashMap::new();
    let mut crs_out: Option<String> = None;

    if let Ok(tup) = obj.cast::<PyTuple>() {
        if tup.len() == 2 {
            let schema = take_schema_capsule(&tup.get_item(0)?)?;
            let array = take_array_capsule(&tup.get_item(1)?)?;
            ingest_arrow_batch(
                &schema,
                &array,
                geom_col,
                number_col,
                name_col,
                abbrev_col,
                iso_col,
                convert_gcj02,
                &mut arena,
                &mut metadata,
                &mut crs_out,
            )
            .map_err(PyValueError::new_err)?;
            disambiguate_arena_keys(&mut arena);
            return Ok((arena, crs_out, metadata));
        }
    }

    if obj.hasattr("__arrow_c_array__")? {
        let res = obj.call_method0("__arrow_c_array__")?;
        let tup = res
            .cast::<PyTuple>()
            .map_err(|_| PyValueError::new_err("__arrow_c_array__() must return a 2-tuple"))?;
        if tup.len() != 2 {
            return Err(PyValueError::new_err(
                "__arrow_c_array__() must return (arrow_schema, arrow_array)",
            ));
        }
        let schema = take_schema_capsule(&tup.get_item(0)?)?;
        let array = take_array_capsule(&tup.get_item(1)?)?;
        ingest_arrow_batch(
            &schema,
            &array,
            geom_col,
            number_col,
            name_col,
            abbrev_col,
            iso_col,
            convert_gcj02,
            &mut arena,
            &mut metadata,
            &mut crs_out,
        )
        .map_err(PyValueError::new_err)?;
    } else if obj.hasattr("__arrow_c_stream__")? || obj.cast::<PyCapsule>().is_ok() {
        let cap_bound = if obj.hasattr("__arrow_c_stream__")? {
            obj.call_method0("__arrow_c_stream__")?
        } else {
            obj.clone()
        };
        let mut stream = take_stream_capsule(&cap_bound)?;

        let get_schema = stream.get_schema.ok_or_else(|| {
            PyValueError::new_err("ArrowArrayStream has null get_schema callback")
        })?;
        let get_next = stream
            .get_next
            .ok_or_else(|| PyValueError::new_err("ArrowArrayStream has null get_next callback"))?;

        let mut schema = ArrowSchema::empty();
        // SAFETY: `stream` is valid and `schema` is a valid out-pointer.
        let rc = unsafe {
            get_schema(
                &mut stream as *mut ArrowArrayStream,
                &mut schema as *mut ArrowSchema,
            )
        };
        if rc != 0 {
            return Err(PyValueError::new_err(stream_last_error(&mut stream, rc)));
        }
        if schema.release.is_none() {
            return Err(PyValueError::new_err(
                "ArrowArrayStream.get_schema returned an uninitialized schema",
            ));
        }

        loop {
            let mut batch = ArrowArray::empty();
            // SAFETY: `stream` is valid and `batch` is a valid out-pointer.
            let rc = unsafe {
                get_next(
                    &mut stream as *mut ArrowArrayStream,
                    &mut batch as *mut ArrowArray,
                )
            };
            if rc != 0 {
                return Err(PyValueError::new_err(stream_last_error(&mut stream, rc)));
            }
            if batch.release.is_none() {
                break;
            }
            ingest_arrow_batch(
                &schema,
                &batch,
                geom_col,
                number_col,
                name_col,
                abbrev_col,
                iso_col,
                convert_gcj02,
                &mut arena,
                &mut metadata,
                &mut crs_out,
            )
            .map_err(PyValueError::new_err)?;
        }
    } else {
        return Err(PyValueError::new_err(
            "object does not expose __arrow_c_array__ or __arrow_c_stream__",
        ));
    }

    disambiguate_arena_keys(&mut arena);
    Ok((arena, crs_out, metadata))
}
