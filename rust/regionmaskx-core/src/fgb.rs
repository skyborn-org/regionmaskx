//! Bounds-checked, pure-Rust FlatGeobuf v3 (`.fgb`) Polygon / MultiPolygon
//! reader and writer with Packed Hilbert R-Tree spatial index support.
//!
//! Zero external FlatBuffers dependency.

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use crate::CoreError;

/// Official FlatGeobuf v3 8-byte magic header (`"fgb\x03fgb\x00"`).
pub const FGB_MAGIC_V3: [u8; 8] = [0x66, 0x67, 0x62, 0x03, 0x66, 0x67, 0x62, 0x00];

/// FlatGeobuf `GeometryType` values.
pub const FGB_GEOM_UNKNOWN: u8 = 0;
pub const FGB_GEOM_POLYGON: u8 = 3;
pub const FGB_GEOM_MULTIPOLYGON: u8 = 6;
pub const FGB_GEOM_COLLECTION: u8 = 7;

/// FlatGeobuf `ColumnType` values.
pub const FGB_COL_BYTE: u8 = 0;
pub const FGB_COL_UBYTE: u8 = 1;
pub const FGB_COL_BOOL: u8 = 2;
pub const FGB_COL_SHORT: u8 = 3;
pub const FGB_COL_USHORT: u8 = 4;
pub const FGB_COL_INT: u8 = 5;
pub const FGB_COL_UINT: u8 = 6;
pub const FGB_COL_LONG: u8 = 7;
pub const FGB_COL_ULONG: u8 = 8;
pub const FGB_COL_FLOAT: u8 = 9;
pub const FGB_COL_DOUBLE: u8 = 10;
pub const FGB_COL_STRING: u8 = 11;
pub const FGB_COL_JSON: u8 = 12;
pub const FGB_COL_DATETIME: u8 = 13;
pub const FGB_COL_BINARY: u8 = 14;

const RTREE_NODE_BYTES: usize = 40;
const HILBERT_MAX: u32 = (1 << 16) - 1;

/// Coordinate reference system metadata from a FlatGeobuf `Header`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FgbCrs {
    pub org: Option<String>,
    pub code: i32,
    pub name: Option<String>,
    pub wkt: Option<String>,
}

/// Column schema entry from a FlatGeobuf `Header` or `Feature`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FgbColumn {
    pub name: String,
    pub col_type: u8,
}

/// Decoded property value from a FlatGeobuf `Feature`.
#[derive(Debug, Clone, PartialEq)]
pub enum FgbPropValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
}

impl FgbPropValue {
    /// Formats the property value as a UTF-8 string.
    pub fn to_string_value(&self) -> String {
        match self {
            Self::Bool(b) => b.to_string(),
            Self::Int(i) => i.to_string(),
            Self::Float(f) => f.to_string(),
            Self::String(s) => s.clone(),
        }
    }
}

/// Decoded FlatGeobuf feature containing polygon parts (`parts -> rings -> (x, y)`)
/// and key-value properties.
#[derive(Debug, Clone, PartialEq)]
pub struct FgbFeature {
    pub parts: Vec<Vec<Vec<(f64, f64)>>>,
    pub properties: Vec<(String, FgbPropValue)>,
}

/// Decoded FlatGeobuf v3 dataset.
#[derive(Debug, Clone, PartialEq)]
pub struct FgbDataset {
    pub features: Vec<FgbFeature>,
    pub crs: Option<FgbCrs>,
    pub geometry_type: u8,
    pub features_count: u64,
}

#[derive(Debug, Clone)]
struct FgbHeader {
    geometry_type: u8,
    columns: Vec<FgbColumn>,
    features_count: u64,
    index_node_size: u16,
    crs: Option<FgbCrs>,
}

// ---------------------------------------------------------------------------
// Bounds-checked little-endian & FlatBuffers reader primitives
// ---------------------------------------------------------------------------

#[inline]
fn geom_err(msg: impl Into<String>) -> CoreError {
    CoreError::InvalidGeometry(msg.into())
}

#[inline]
fn read_u8_at(buf: &[u8], pos: usize) -> Result<u8, CoreError> {
    buf.get(pos)
        .copied()
        .ok_or_else(|| geom_err("unexpected EOF reading FlatBuffers u8"))
}

#[inline]
fn read_i8_at(buf: &[u8], pos: usize) -> Result<i8, CoreError> {
    Ok(read_u8_at(buf, pos)? as i8)
}

#[inline]
fn read_u16_at(buf: &[u8], pos: usize) -> Result<u16, CoreError> {
    let end = pos
        .checked_add(2)
        .ok_or_else(|| geom_err("FlatBuffers u16 offset overflow"))?;
    let s = buf
        .get(pos..end)
        .ok_or_else(|| geom_err("unexpected EOF reading FlatBuffers u16"))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

#[inline]
fn read_i16_at(buf: &[u8], pos: usize) -> Result<i16, CoreError> {
    Ok(read_u16_at(buf, pos)? as i16)
}

#[inline]
fn read_u32_at(buf: &[u8], pos: usize) -> Result<u32, CoreError> {
    let end = pos
        .checked_add(4)
        .ok_or_else(|| geom_err("FlatBuffers u32 offset overflow"))?;
    let s = buf
        .get(pos..end)
        .ok_or_else(|| geom_err("unexpected EOF reading FlatBuffers u32"))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline]
fn read_i32_at(buf: &[u8], pos: usize) -> Result<i32, CoreError> {
    Ok(read_u32_at(buf, pos)? as i32)
}

#[inline]
fn read_u64_at(buf: &[u8], pos: usize) -> Result<u64, CoreError> {
    let end = pos
        .checked_add(8)
        .ok_or_else(|| geom_err("FlatBuffers u64 offset overflow"))?;
    let s = buf
        .get(pos..end)
        .ok_or_else(|| geom_err("unexpected EOF reading FlatBuffers u64"))?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

#[inline]
fn read_i64_at(buf: &[u8], pos: usize) -> Result<i64, CoreError> {
    Ok(read_u64_at(buf, pos)? as i64)
}

#[inline]
fn read_f32_at(buf: &[u8], pos: usize) -> Result<f32, CoreError> {
    let bits = read_u32_at(buf, pos)?;
    Ok(f32::from_le_bytes(bits.to_le_bytes()))
}

#[inline]
fn read_f64_at(buf: &[u8], pos: usize) -> Result<f64, CoreError> {
    let bits = read_u64_at(buf, pos)?;
    Ok(f64::from_le_bytes(bits.to_le_bytes()))
}

/// Borrowed view over a FlatBuffers table within `buf`.
#[derive(Clone, Copy)]
struct FbTable<'a> {
    buf: &'a [u8],
    table_pos: usize,
    vtable_pos: usize,
    vtable_size: usize,
}

impl<'a> FbTable<'a> {
    fn from_root(buf: &'a [u8]) -> Result<Self, CoreError> {
        let root_off = read_u32_at(buf, 0)? as usize;
        Self::at(buf, root_off)
    }

    fn at(buf: &'a [u8], table_pos: usize) -> Result<Self, CoreError> {
        let soff = read_i32_at(buf, table_pos)?;
        let vtable_isize = (table_pos as isize)
            .checked_sub(soff as isize)
            .ok_or_else(|| geom_err("FlatBuffers vtable offset overflow"))?;
        if vtable_isize < 0 {
            return Err(geom_err("negative FlatBuffers vtable offset"));
        }
        let vtable_pos = vtable_isize as usize;
        let vtable_size = usize::from(read_u16_at(buf, vtable_pos)?);
        let _table_inline_size = read_u16_at(buf, vtable_pos + 2)?;
        if vtable_size < 4 || (vtable_size & 1) != 0 {
            return Err(geom_err(format!(
                "invalid FlatBuffers vtable size {vtable_size}"
            )));
        }
        match vtable_pos.checked_add(vtable_size) {
            Some(e) if e <= buf.len() => {}
            _ => return Err(geom_err("FlatBuffers vtable extends past buffer")),
        }
        Ok(Self {
            buf,
            table_pos,
            vtable_pos,
            vtable_size,
        })
    }

    #[inline]
    fn field_pos(&self, field_id: usize) -> Result<Option<usize>, CoreError> {
        let vt_slot = 4 + field_id * 2;
        if vt_slot + 2 > self.vtable_size {
            return Ok(None);
        }
        let rel = usize::from(read_u16_at(self.buf, self.vtable_pos + vt_slot)?);
        if rel == 0 {
            return Ok(None);
        }
        let pos = self
            .table_pos
            .checked_add(rel)
            .ok_or_else(|| geom_err("FlatBuffers field offset overflow"))?;
        if pos >= self.buf.len() {
            return Err(geom_err("FlatBuffers field points past buffer"));
        }
        Ok(Some(pos))
    }

    fn get_u8(&self, field_id: usize, default: u8) -> Result<u8, CoreError> {
        match self.field_pos(field_id)? {
            Some(pos) => read_u8_at(self.buf, pos),
            None => Ok(default),
        }
    }

    fn get_u16(&self, field_id: usize, default: u16) -> Result<u16, CoreError> {
        match self.field_pos(field_id)? {
            Some(pos) => read_u16_at(self.buf, pos),
            None => Ok(default),
        }
    }

    fn get_i32(&self, field_id: usize, default: i32) -> Result<i32, CoreError> {
        match self.field_pos(field_id)? {
            Some(pos) => read_i32_at(self.buf, pos),
            None => Ok(default),
        }
    }

    fn get_u64(&self, field_id: usize, default: u64) -> Result<u64, CoreError> {
        match self.field_pos(field_id)? {
            Some(pos) => read_u64_at(self.buf, pos),
            None => Ok(default),
        }
    }

    fn get_table(&self, field_id: usize) -> Result<Option<FbTable<'a>>, CoreError> {
        let Some(pos) = self.field_pos(field_id)? else {
            return Ok(None);
        };
        let rel = read_u32_at(self.buf, pos)? as usize;
        let target = pos
            .checked_add(rel)
            .ok_or_else(|| geom_err("FlatBuffers table offset overflow"))?;
        Ok(Some(FbTable::at(self.buf, target)?))
    }

    fn get_string(&self, field_id: usize) -> Result<Option<String>, CoreError> {
        let Some(pos) = self.field_pos(field_id)? else {
            return Ok(None);
        };
        let rel = read_u32_at(self.buf, pos)? as usize;
        let str_pos = pos
            .checked_add(rel)
            .ok_or_else(|| geom_err("FlatBuffers string offset overflow"))?;
        let len = read_u32_at(self.buf, str_pos)? as usize;
        let data_start = str_pos
            .checked_add(4)
            .ok_or_else(|| geom_err("FlatBuffers string data overflow"))?;
        let data_end = data_start
            .checked_add(len)
            .ok_or_else(|| geom_err("FlatBuffers string end overflow"))?;
        let raw = self
            .buf
            .get(data_start..data_end)
            .ok_or_else(|| geom_err("FlatBuffers string extends past buffer"))?;
        let s = std::str::from_utf8(raw)
            .map_err(|err| geom_err(format!("invalid UTF-8 in FlatGeobuf string: {err}")))?;
        Ok(Some(s.to_owned()))
    }

    /// Returns `(vec_len, data_start)` for a FlatBuffers vector field.
    fn get_vector_raw(&self, field_id: usize) -> Result<Option<(usize, usize)>, CoreError> {
        let Some(pos) = self.field_pos(field_id)? else {
            return Ok(None);
        };
        let rel = read_u32_at(self.buf, pos)? as usize;
        let vec_pos = pos
            .checked_add(rel)
            .ok_or_else(|| geom_err("FlatBuffers vector offset overflow"))?;
        let len = read_u32_at(self.buf, vec_pos)? as usize;
        let data_start = vec_pos
            .checked_add(4)
            .ok_or_else(|| geom_err("FlatBuffers vector header overflow"))?;
        Ok(Some((len, data_start)))
    }

    fn get_u8_slice(&self, field_id: usize) -> Result<Option<&'a [u8]>, CoreError> {
        let Some((len, start)) = self.get_vector_raw(field_id)? else {
            return Ok(None);
        };
        let end = start
            .checked_add(len)
            .ok_or_else(|| geom_err("FlatBuffers byte vector end overflow"))?;
        let s = self
            .buf
            .get(start..end)
            .ok_or_else(|| geom_err("FlatBuffers byte vector extends past buffer"))?;
        Ok(Some(s))
    }

    fn get_u32_vec(&self, field_id: usize) -> Result<Option<Vec<u32>>, CoreError> {
        let Some((len, start)) = self.get_vector_raw(field_id)? else {
            return Ok(None);
        };
        let byte_len = len
            .checked_mul(4)
            .ok_or_else(|| geom_err("FlatBuffers u32 vector byte length overflow"))?;
        let end = start
            .checked_add(byte_len)
            .ok_or_else(|| geom_err("FlatBuffers u32 vector end overflow"))?;
        let raw = self
            .buf
            .get(start..end)
            .ok_or_else(|| geom_err("FlatBuffers u32 vector extends past buffer"))?;
        let mut out = Vec::with_capacity(len);
        let (chunks, _) = raw.as_chunks::<4>();
        for chunk in chunks {
            out.push(u32::from_le_bytes(*chunk));
        }
        Ok(Some(out))
    }

    fn get_f64_vec(&self, field_id: usize) -> Result<Option<Vec<f64>>, CoreError> {
        let Some((len, start)) = self.get_vector_raw(field_id)? else {
            return Ok(None);
        };
        let byte_len = len
            .checked_mul(8)
            .ok_or_else(|| geom_err("FlatBuffers f64 vector byte length overflow"))?;
        let end = start
            .checked_add(byte_len)
            .ok_or_else(|| geom_err("FlatBuffers f64 vector end overflow"))?;
        let raw = self
            .buf
            .get(start..end)
            .ok_or_else(|| geom_err("FlatBuffers f64 vector extends past buffer"))?;
        let mut out = Vec::with_capacity(len);
        let (chunks, _) = raw.as_chunks::<8>();
        for chunk in chunks {
            out.push(f64::from_le_bytes(*chunk));
        }
        Ok(Some(out))
    }

    fn get_table_vec(&self, field_id: usize) -> Result<Option<Vec<FbTable<'a>>>, CoreError> {
        let Some((len, start)) = self.get_vector_raw(field_id)? else {
            return Ok(None);
        };
        let byte_len = len
            .checked_mul(4)
            .ok_or_else(|| geom_err("FlatBuffers table vector byte length overflow"))?;
        let end = start
            .checked_add(byte_len)
            .ok_or_else(|| geom_err("FlatBuffers table vector end overflow"))?;
        if end > self.buf.len() {
            return Err(geom_err("FlatBuffers table vector extends past buffer"));
        }
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let slot = start + i * 4;
            let rel = read_u32_at(self.buf, slot)? as usize;
            let target = slot
                .checked_add(rel)
                .ok_or_else(|| geom_err("FlatBuffers table element offset overflow"))?;
            out.push(FbTable::at(self.buf, target)?);
        }
        Ok(Some(out))
    }
}

// ---------------------------------------------------------------------------
// Header, Geometry, Properties, and R-Tree decoding
// ---------------------------------------------------------------------------

fn parse_columns_vec(tbl: FbTable<'_>, field_id: usize) -> Result<Vec<FgbColumn>, CoreError> {
    let Some(tables) = tbl.get_table_vec(field_id)? else {
        return Ok(Vec::new());
    };
    let mut cols = Vec::with_capacity(tables.len());
    for col_tbl in tables {
        let name = col_tbl.get_string(0)?.unwrap_or_default();
        let col_type = col_tbl.get_u8(1, FGB_COL_BYTE)?;
        cols.push(FgbColumn { name, col_type });
    }
    Ok(cols)
}

fn decode_header(payload: &[u8]) -> Result<FgbHeader, CoreError> {
    let root = FbTable::from_root(payload)?;
    let geometry_type = root.get_u8(2, FGB_GEOM_UNKNOWN)?;
    let columns = parse_columns_vec(root, 7)?;
    let features_count = root.get_u64(8, 0)?;
    // FlatGeobuf `Header.index_node_size` schema default is 16 when omitted.
    let index_node_size = root.get_u16(9, 16)?;
    if index_node_size == 1 {
        return Err(geom_err(
            "invalid FlatGeobuf index_node_size=1 (must be 0 or >= 2)",
        ));
    }
    let crs = match root.get_table(10)? {
        Some(crs_tbl) => Some(FgbCrs {
            org: crs_tbl.get_string(0)?,
            code: crs_tbl.get_i32(1, 0)?,
            name: crs_tbl.get_string(2)?,
            wkt: crs_tbl.get_string(4)?,
        }),
        None => None,
    };

    Ok(FgbHeader {
        geometry_type,
        columns,
        features_count,
        index_node_size,
        crs,
    })
}

fn decode_single_polygon_rings(geom: FbTable<'_>) -> Result<Vec<Vec<(f64, f64)>>, CoreError> {
    let xy = geom.get_f64_vec(1)?.unwrap_or_default();
    if xy.is_empty() {
        return Ok(Vec::new());
    }
    if xy.len() % 2 != 0 {
        return Err(geom_err(format!(
            "FlatGeobuf xy coordinate length {} is not even",
            xy.len()
        )));
    }
    let total_pts = xy.len() / 2;
    let ends = geom.get_u32_vec(0)?;

    match ends {
        None => {
            let (chunks, _) = xy.as_chunks::<2>();
            let ring = chunks.iter().map(|c| (c[0], c[1])).collect();
            Ok(vec![ring])
        }
        Some(end_list) if end_list.is_empty() => {
            let (chunks, _) = xy.as_chunks::<2>();
            let ring = chunks.iter().map(|c| (c[0], c[1])).collect();
            Ok(vec![ring])
        }
        Some(end_list) => {
            let mut rings = Vec::with_capacity(end_list.len());
            let mut prev = 0usize;
            for end_u32 in end_list {
                let end = end_u32 as usize;
                if end < prev || end > total_pts {
                    return Err(geom_err(format!(
                        "FlatGeobuf ring end index {end} out of bounds [prev={prev}, total_pts={total_pts}]"
                    )));
                }
                let (chunks, _) = xy[prev * 2..end * 2].as_chunks::<2>();
                let ring = chunks.iter().map(|c| (c[0], c[1])).collect();
                rings.push(ring);
                prev = end;
            }
            Ok(rings)
        }
    }
}

fn decode_geometry_parts(
    geom: FbTable<'_>,
    header_geom_type: u8,
    out: &mut Vec<Vec<Vec<(f64, f64)>>>,
) -> Result<(), CoreError> {
    let gtype = {
        let t = geom.get_u8(6, FGB_GEOM_UNKNOWN)?;
        if t == FGB_GEOM_UNKNOWN {
            header_geom_type
        } else {
            t
        }
    };

    match gtype {
        FGB_GEOM_POLYGON => {
            let rings = decode_single_polygon_rings(geom)?;
            if !rings.is_empty() {
                out.push(rings);
            }
        }
        FGB_GEOM_MULTIPOLYGON => {
            if let Some(sub_geoms) = geom.get_table_vec(7)? {
                if !sub_geoms.is_empty() {
                    for sub in sub_geoms {
                        let rings = decode_single_polygon_rings(sub)?;
                        if !rings.is_empty() {
                            out.push(rings);
                        }
                    }
                    return Ok(());
                }
            }
            // Fallback: MultiPolygon encoded directly with `xy` (+ `ends`)
            let rings = decode_single_polygon_rings(geom)?;
            if !rings.is_empty() {
                out.push(rings);
            }
        }
        FGB_GEOM_COLLECTION => {
            if let Some(sub_geoms) = geom.get_table_vec(7)? {
                for sub in sub_geoms {
                    decode_geometry_parts(sub, FGB_GEOM_UNKNOWN, out)?;
                }
            }
        }
        FGB_GEOM_UNKNOWN => {
            // Try `parts` first, then `xy`+`ends`
            if let Some(sub_geoms) = geom.get_table_vec(7)? {
                if !sub_geoms.is_empty() {
                    for sub in sub_geoms {
                        decode_geometry_parts(sub, FGB_GEOM_POLYGON, out)?;
                    }
                    return Ok(());
                }
            }
            let rings = decode_single_polygon_rings(geom)?;
            if !rings.is_empty() {
                out.push(rings);
            }
        }
        other => {
            return Err(geom_err(format!(
                "unsupported FlatGeobuf geometry type {other} (expected Polygon or MultiPolygon)"
            )));
        }
    }
    Ok(())
}

fn decode_properties(
    raw: &[u8],
    columns: &[FgbColumn],
) -> Result<Vec<(String, FgbPropValue)>, CoreError> {
    let mut props = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let col_idx = usize::from(read_u16_at(raw, pos)?);
        pos += 2;
        let col = columns.get(col_idx).ok_or_else(|| {
            geom_err(format!(
                "FlatGeobuf property column index {col_idx} out of bounds (len={})",
                columns.len()
            ))
        })?;

        let val = match col.col_type {
            FGB_COL_BYTE => {
                let v = read_i8_at(raw, pos)?;
                pos += 1;
                FgbPropValue::Int(i64::from(v))
            }
            FGB_COL_UBYTE => {
                let v = read_u8_at(raw, pos)?;
                pos += 1;
                FgbPropValue::Int(i64::from(v))
            }
            FGB_COL_BOOL => {
                let v = read_u8_at(raw, pos)?;
                pos += 1;
                FgbPropValue::Bool(v != 0)
            }
            FGB_COL_SHORT => {
                let v = read_i16_at(raw, pos)?;
                pos += 2;
                FgbPropValue::Int(i64::from(v))
            }
            FGB_COL_USHORT => {
                let v = read_u16_at(raw, pos)?;
                pos += 2;
                FgbPropValue::Int(i64::from(v))
            }
            FGB_COL_INT => {
                let v = read_i32_at(raw, pos)?;
                pos += 4;
                FgbPropValue::Int(i64::from(v))
            }
            FGB_COL_UINT => {
                let v = read_u32_at(raw, pos)?;
                pos += 4;
                FgbPropValue::Int(i64::from(v))
            }
            FGB_COL_LONG => {
                let v = read_i64_at(raw, pos)?;
                pos += 8;
                FgbPropValue::Int(v)
            }
            FGB_COL_ULONG => {
                let v = read_u64_at(raw, pos)?;
                pos += 8;
                match i64::try_from(v) {
                    Ok(iv) => FgbPropValue::Int(iv),
                    Err(_) => FgbPropValue::String(v.to_string()),
                }
            }
            FGB_COL_FLOAT => {
                let v = read_f32_at(raw, pos)?;
                pos += 4;
                FgbPropValue::Float(f64::from(v))
            }
            FGB_COL_DOUBLE => {
                let v = read_f64_at(raw, pos)?;
                pos += 8;
                FgbPropValue::Float(v)
            }
            FGB_COL_STRING | FGB_COL_JSON | FGB_COL_DATETIME => {
                let len = read_u32_at(raw, pos)? as usize;
                pos += 4;
                let end = pos
                    .checked_add(len)
                    .ok_or_else(|| geom_err("FlatGeobuf string property length overflow"))?;
                let bytes = raw
                    .get(pos..end)
                    .ok_or_else(|| geom_err("FlatGeobuf string property extends past buffer"))?;
                pos = end;
                let s = std::str::from_utf8(bytes).map_err(|err| {
                    geom_err(format!("invalid UTF-8 in FlatGeobuf property: {err}"))
                })?;
                FgbPropValue::String(s.to_owned())
            }
            FGB_COL_BINARY => {
                let len = read_u32_at(raw, pos)? as usize;
                pos += 4;
                let end = pos
                    .checked_add(len)
                    .ok_or_else(|| geom_err("FlatGeobuf binary property length overflow"))?;
                let bytes = raw
                    .get(pos..end)
                    .ok_or_else(|| geom_err("FlatGeobuf binary property extends past buffer"))?;
                pos = end;
                let mut hex = String::with_capacity(bytes.len() * 2);
                for b in bytes {
                    use std::fmt::Write as _;
                    let _ = write!(&mut hex, "{b:02x}");
                }
                FgbPropValue::String(hex)
            }
            other => {
                return Err(geom_err(format!(
                    "unsupported FlatGeobuf column type {other}"
                )));
            }
        };
        props.push((col.name.clone(), val));
    }
    Ok(props)
}

fn decode_feature(payload: &[u8], header: &FgbHeader) -> Result<FgbFeature, CoreError> {
    let root = FbTable::from_root(payload)?;
    let mut parts = Vec::new();
    if let Some(geom) = root.get_table(0)? {
        decode_geometry_parts(geom, header.geometry_type, &mut parts)?;
    }

    let feature_cols = parse_columns_vec(root, 2)?;
    let active_cols = if feature_cols.is_empty() {
        &header.columns
    } else {
        &feature_cols
    };

    let properties = match root.get_u8_slice(1)? {
        Some(raw) if !raw.is_empty() => decode_properties(raw, active_cols)?,
        _ => Vec::new(),
    };

    Ok(FgbFeature { parts, properties })
}

fn feature_bbox(parts: &[Vec<Vec<(f64, f64)>>]) -> Option<[f64; 4]> {
    let mut minx = f64::INFINITY;
    let mut miny = f64::INFINITY;
    let mut maxx = f64::NEG_INFINITY;
    let mut maxy = f64::NEG_INFINITY;
    let mut any = false;
    for poly in parts {
        for ring in poly {
            for &(x, y) in ring {
                if x.is_finite() && y.is_finite() {
                    minx = minx.min(x);
                    miny = miny.min(y);
                    maxx = maxx.max(x);
                    maxy = maxy.max(y);
                    any = true;
                }
            }
        }
    }
    if any {
        Some([minx, miny, maxx, maxy])
    } else {
        None
    }
}

#[inline]
fn bboxes_intersect(a: [f64; 4], b: [f64; 4]) -> bool {
    a[0] <= b[2] && a[2] >= b[0] && a[1] <= b[3] && a[3] >= b[1]
}

fn validate_bbox(bbox: [f64; 4]) -> Result<(), CoreError> {
    if !bbox.iter().all(|v| v.is_finite()) {
        return Err(geom_err(
            "FlatGeobuf query bbox must contain finite numbers",
        ));
    }
    Ok(())
}

/// Computes Packed Hilbert R-Tree level bounds `(start_node_idx, end_node_idx)`
/// ordered from leaf level (`[0]`) up to root level (`[last] = (0, 1)`),
/// matching FlatGeobuf `PackedRTree::generateLevelBounds`.
fn compute_level_bounds(num_items: u64, node_size: u16) -> Result<Vec<(usize, usize)>, CoreError> {
    if num_items == 0 || node_size < 2 {
        return Ok(Vec::new());
    }
    let ns = u64::from(node_size);
    let mut level_counts = Vec::new();
    let mut n = num_items;
    level_counts.push(n);
    while n > 1 {
        n = n.div_ceil(ns);
        level_counts.push(n);
    }

    // Place root first (index 0), leaves last.
    // `bounds_top_down` goes root -> leaves; we reverse at the end so [0] = leaf, [last] = root.
    let mut bounds_rev = Vec::with_capacity(level_counts.len());
    let mut cursor = 0usize;
    for &cnt in level_counts.iter().rev() {
        let cnt_usize = usize::try_from(cnt)
            .map_err(|_| geom_err("FlatGeobuf R-tree node count exceeds addressable memory"))?;
        let next = cursor
            .checked_add(cnt_usize)
            .ok_or_else(|| geom_err("FlatGeobuf R-tree node index overflow"))?;
        bounds_rev.push((cursor, next));
        cursor = next;
    }
    bounds_rev.reverse();
    Ok(bounds_rev)
}

fn rtree_byte_len(level_bounds: &[(usize, usize)]) -> Result<usize, CoreError> {
    let Some(&(leaf_start, leaf_end)) = level_bounds.first() else {
        return Ok(0);
    };
    let _ = leaf_start;
    leaf_end
        .checked_mul(RTREE_NODE_BYTES)
        .ok_or_else(|| geom_err("FlatGeobuf R-tree byte length overflow"))
}

fn search_packed_rtree(
    tree_bytes: &[u8],
    level_bounds: &[(usize, usize)],
    node_size: u16,
    query: [f64; 4],
) -> Result<Vec<u64>, CoreError> {
    if level_bounds.is_empty() {
        return Ok(Vec::new());
    }
    let expected_len = rtree_byte_len(level_bounds)?;
    if tree_bytes.len() < expected_len {
        return Err(geom_err("FlatGeobuf R-tree truncated"));
    }

    let root_level = level_bounds.len() - 1;
    let ns = usize::from(node_size);
    let total_nodes = level_bounds[0].1;

    let mut queue = VecDeque::new();
    queue.push_back((0usize, root_level));
    let mut feature_offsets = Vec::new();
    let mut visited_groups = 0usize;

    while let Some((node_idx, level)) = queue.pop_front() {
        visited_groups += 1;
        if visited_groups > total_nodes {
            return Err(geom_err("malformed FlatGeobuf R-tree traversal cycle"));
        }
        let (lvl_start, lvl_end) = level_bounds[level];
        if node_idx < lvl_start || node_idx >= lvl_end {
            return Err(geom_err(format!(
                "FlatGeobuf R-tree node index {node_idx} outside level [{lvl_start}, {lvl_end})"
            )));
        }
        let end = node_idx.saturating_add(ns).min(lvl_end);
        let is_leaf = level == 0;

        for pos in node_idx..end {
            let base = pos * RTREE_NODE_BYTES;
            let n_minx = read_f64_at(tree_bytes, base)?;
            let n_miny = read_f64_at(tree_bytes, base + 8)?;
            let n_maxx = read_f64_at(tree_bytes, base + 16)?;
            let n_maxy = read_f64_at(tree_bytes, base + 24)?;
            let offset = read_u64_at(tree_bytes, base + 32)?;

            if bboxes_intersect([n_minx, n_miny, n_maxx, n_maxy], query) {
                if is_leaf {
                    feature_offsets.push(offset);
                } else {
                    let child_idx = usize::try_from(offset).map_err(|_| {
                        geom_err("FlatGeobuf R-tree child node index exceeds usize")
                    })?;
                    let child_level = level - 1;
                    let (c_start, c_end) = level_bounds[child_level];
                    if child_idx < c_start || child_idx >= c_end {
                        return Err(geom_err(format!(
                            "FlatGeobuf R-tree child offset {child_idx} outside child level [{c_start}, {c_end})"
                        )));
                    }
                    queue.push_back((child_idx, child_level));
                }
            }
        }
    }

    feature_offsets.sort_unstable();
    feature_offsets.dedup();
    Ok(feature_offsets)
}

/// Reads a FlatGeobuf v3 byte buffer into [`FgbDataset`], optionally filtering by `bbox = [minx, miny, maxx, maxy]`.
pub fn read_fgb_bytes(bytes: &[u8], bbox: Option<[f64; 4]>) -> Result<FgbDataset, CoreError> {
    if let Some(q) = bbox {
        validate_bbox(q)?;
    }
    if bytes.len() < 8 {
        return Err(geom_err(
            "FlatGeobuf input shorter than 8-byte magic header",
        ));
    }
    if bytes[..8] != FGB_MAGIC_V3 {
        return Err(geom_err(
            "invalid FlatGeobuf magic header (expected FlatGeobuf v3)",
        ));
    }

    let mut cursor = 8usize;
    let hdr_size = read_u32_at(bytes, cursor)? as usize;
    cursor += 4;
    if hdr_size < 4 {
        return Err(geom_err("FlatGeobuf header size smaller than 4 bytes"));
    }
    let hdr_end = cursor
        .checked_add(hdr_size)
        .ok_or_else(|| geom_err("FlatGeobuf header size overflow"))?;
    let hdr_payload = bytes
        .get(cursor..hdr_end)
        .ok_or_else(|| geom_err("FlatGeobuf header extends past EOF"))?;
    let header = decode_header(hdr_payload)?;
    cursor = hdr_end;

    let has_index = header.index_node_size >= 2 && header.features_count > 0;
    let level_bounds = if has_index {
        compute_level_bounds(header.features_count, header.index_node_size)?
    } else {
        Vec::new()
    };
    let tree_bytes_len = rtree_byte_len(&level_bounds)?;
    let tree_end = cursor
        .checked_add(tree_bytes_len)
        .ok_or_else(|| geom_err("FlatGeobuf R-tree end offset overflow"))?;
    if tree_end > bytes.len() {
        return Err(geom_err("FlatGeobuf R-tree index extends past EOF"));
    }

    let tree_slice = &bytes[cursor..tree_end];
    let features_start = tree_end;

    let mut features = Vec::new();
    if let (Some(q), true) = (bbox, has_index) {
        let offsets = search_packed_rtree(tree_slice, &level_bounds, header.index_node_size, q)?;
        features.reserve(offsets.len());
        for rel_off in offsets {
            let rel_usize = usize::try_from(rel_off)
                .map_err(|_| geom_err("FlatGeobuf feature offset exceeds usize"))?;
            let feat_pos = features_start
                .checked_add(rel_usize)
                .ok_or_else(|| geom_err("FlatGeobuf feature byte offset overflow"))?;
            let feat_size = read_u32_at(bytes, feat_pos)? as usize;
            if feat_size < 4 {
                return Err(geom_err("FlatGeobuf feature size smaller than 4 bytes"));
            }
            let payload_start = feat_pos + 4;
            let payload_end = payload_start
                .checked_add(feat_size)
                .ok_or_else(|| geom_err("FlatGeobuf feature payload overflow"))?;
            let payload = bytes
                .get(payload_start..payload_end)
                .ok_or_else(|| geom_err("FlatGeobuf indexed feature extends past EOF"))?;
            let feat = decode_feature(payload, &header)?;
            if let Some(fb) = feature_bbox(&feat.parts) {
                if bboxes_intersect(fb, q) {
                    features.push(feat);
                }
            }
        }
    } else {
        // Sequential read: skip tree cleanly and decode features
        let mut pos = features_start;
        let known_count = if header.features_count > 0 {
            Some(header.features_count)
        } else {
            None
        };
        let mut read_count = 0u64;
        while pos < bytes.len() {
            if let Some(limit) = known_count {
                if read_count >= limit {
                    break;
                }
            }
            let feat_size = read_u32_at(bytes, pos)? as usize;
            pos += 4;
            if feat_size < 4 {
                return Err(geom_err("FlatGeobuf feature size smaller than 4 bytes"));
            }
            let end = pos
                .checked_add(feat_size)
                .ok_or_else(|| geom_err("FlatGeobuf feature payload overflow"))?;
            let payload = bytes
                .get(pos..end)
                .ok_or_else(|| geom_err("FlatGeobuf feature extends past EOF"))?;
            pos = end;
            read_count += 1;

            let feat = decode_feature(payload, &header)?;
            if let Some(q) = bbox {
                if let Some(fb) = feature_bbox(&feat.parts) {
                    if bboxes_intersect(fb, q) {
                        features.push(feat);
                    }
                }
            } else {
                features.push(feat);
            }
        }
        if let Some(expected) = known_count {
            if read_count < expected {
                return Err(geom_err(format!(
                    "FlatGeobuf EOF after {read_count} features (expected {expected})"
                )));
            }
        }
    }

    Ok(FgbDataset {
        features,
        crs: header.crs,
        geometry_type: header.geometry_type,
        features_count: header.features_count,
    })
}

fn read_exact_u32<R: Read>(r: &mut R) -> Result<Option<u32>, CoreError> {
    let mut buf = [0u8; 4];
    match r.read_exact(&mut buf) {
        Ok(()) => Ok(Some(u32::from_le_bytes(buf))),
        Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => Ok(None),
        Err(err) => Err(geom_err(format!("failed reading FlatGeobuf stream: {err}"))),
    }
}

/// Reads a FlatGeobuf v3 file from disk using seek-based R-tree pushdown when `bbox` is provided.
pub fn read_fgb_file(path: &Path, bbox: Option<[f64; 4]>) -> Result<FgbDataset, CoreError> {
    if let Some(q) = bbox {
        validate_bbox(q)?;
    }

    let file = File::open(path)
        .map_err(|err| geom_err(format!("failed to open '{}': {err}", path.display())))?;
    let file_len = file
        .metadata()
        .map_err(|err| geom_err(format!("failed to stat '{}': {err}", path.display())))?
        .len();
    let mut reader = BufReader::new(file);

    let mut magic = [0u8; 8];
    reader
        .read_exact(&mut magic)
        .map_err(|err| geom_err(format!("failed reading FlatGeobuf magic: {err}")))?;
    if magic != FGB_MAGIC_V3 {
        return Err(geom_err(
            "invalid FlatGeobuf magic header (expected FlatGeobuf v3)",
        ));
    }

    let hdr_size = read_exact_u32(&mut reader)?
        .ok_or_else(|| geom_err("unexpected EOF reading FlatGeobuf header size"))?
        as usize;
    if hdr_size < 4 || (hdr_size as u64) > file_len {
        return Err(geom_err("invalid FlatGeobuf header size"));
    }
    let mut hdr_buf = vec![0u8; hdr_size];
    reader
        .read_exact(&mut hdr_buf)
        .map_err(|err| geom_err(format!("failed reading FlatGeobuf header: {err}")))?;
    let header = decode_header(&hdr_buf)?;

    let has_index = header.index_node_size >= 2 && header.features_count > 0;
    let level_bounds = if has_index {
        compute_level_bounds(header.features_count, header.index_node_size)?
    } else {
        Vec::new()
    };
    let tree_bytes_len = rtree_byte_len(&level_bounds)?;
    let tree_start = 12u64 + (hdr_size as u64);
    let features_start = tree_start
        .checked_add(tree_bytes_len as u64)
        .ok_or_else(|| geom_err("FlatGeobuf features start offset overflow"))?;
    if features_start > file_len {
        return Err(geom_err("FlatGeobuf R-tree index extends past EOF"));
    }

    let mut features = Vec::new();
    if let (Some(q), true) = (bbox, has_index) {
        let mut tree_buf = vec![0u8; tree_bytes_len];
        reader
            .read_exact(&mut tree_buf)
            .map_err(|err| geom_err(format!("failed reading FlatGeobuf R-tree: {err}")))?;
        let offsets = search_packed_rtree(&tree_buf, &level_bounds, header.index_node_size, q)?;
        features.reserve(offsets.len());

        for rel_off in offsets {
            let abs_pos = features_start
                .checked_add(rel_off)
                .ok_or_else(|| geom_err("FlatGeobuf feature file offset overflow"))?;
            reader
                .seek(SeekFrom::Start(abs_pos))
                .map_err(|err| geom_err(format!("failed seeking FlatGeobuf feature: {err}")))?;
            let feat_size = read_exact_u32(&mut reader)?
                .ok_or_else(|| geom_err("unexpected EOF seeking indexed FlatGeobuf feature"))?
                as usize;
            if feat_size < 4 || abs_pos + 4 + (feat_size as u64) > file_len {
                return Err(geom_err("invalid indexed FlatGeobuf feature size"));
            }
            let mut feat_buf = vec![0u8; feat_size];
            reader
                .read_exact(&mut feat_buf)
                .map_err(|err| geom_err(format!("failed reading FlatGeobuf feature: {err}")))?;
            let feat = decode_feature(&feat_buf, &header)?;
            if let Some(fb) = feature_bbox(&feat.parts) {
                if bboxes_intersect(fb, q) {
                    features.push(feat);
                }
            }
        }
    } else {
        if tree_bytes_len > 0 {
            reader
                .seek(SeekFrom::Start(features_start))
                .map_err(|err| geom_err(format!("failed skipping FlatGeobuf R-tree: {err}")))?;
        }
        let known_count = if header.features_count > 0 {
            Some(header.features_count)
        } else {
            None
        };
        let mut read_count = 0u64;
        loop {
            if let Some(limit) = known_count {
                if read_count >= limit {
                    break;
                }
            }
            let Some(feat_size_u32) = read_exact_u32(&mut reader)? else {
                break;
            };
            let feat_size = feat_size_u32 as usize;
            let cur_pos = reader
                .stream_position()
                .map_err(|err| geom_err(format!("failed getting stream position: {err}")))?;
            if feat_size < 4 || cur_pos + (feat_size as u64) > file_len {
                return Err(geom_err("invalid FlatGeobuf feature size"));
            }
            let mut feat_buf = vec![0u8; feat_size];
            reader
                .read_exact(&mut feat_buf)
                .map_err(|err| geom_err(format!("failed reading FlatGeobuf feature: {err}")))?;
            read_count += 1;

            let feat = decode_feature(&feat_buf, &header)?;
            if let Some(q) = bbox {
                if let Some(fb) = feature_bbox(&feat.parts) {
                    if bboxes_intersect(fb, q) {
                        features.push(feat);
                    }
                }
            } else {
                features.push(feat);
            }
        }
        if let Some(expected) = known_count {
            if read_count < expected {
                return Err(geom_err(format!(
                    "FlatGeobuf EOF after {read_count} features (expected {expected})"
                )));
            }
        }
    }

    Ok(FgbDataset {
        features,
        crs: header.crs,
        geometry_type: header.geometry_type,
        features_count: header.features_count,
    })
}

// ---------------------------------------------------------------------------
// Minimal Pure-Rust FlatBuffers Builder & FlatGeobuf Writer
// ---------------------------------------------------------------------------

/// Builds a FlatBuffers buffer backwards in `rev` (reversing at `finish_size_prefixed`).
struct FbBuilder {
    rev: Vec<u8>,
}

impl FbBuilder {
    fn new(capacity: usize) -> Self {
        Self {
            rev: Vec::with_capacity(capacity),
        }
    }

    #[inline]
    fn offset(&self) -> usize {
        self.rev.len()
    }

    #[inline]
    fn push_bytes(&mut self, bytes: &[u8]) {
        self.rev.extend(bytes.iter().rev().copied());
    }

    #[inline]
    fn prep(&mut self, size: usize, additional_bytes: usize) {
        let align_mask = size.saturating_sub(1);
        let projected = self.rev.len() + additional_bytes;
        let pad = (size - (projected & align_mask)) & align_mask;
        self.rev.resize(self.rev.len() + pad, 0);
    }

    #[inline]
    fn push_u8(&mut self, v: u8) {
        self.rev.push(v);
    }

    #[inline]
    fn push_u16(&mut self, v: u16) {
        self.prep(2, 0);
        self.push_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn push_i32(&mut self, v: i32) {
        self.prep(4, 0);
        self.push_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn push_u64(&mut self, v: u64) {
        self.prep(8, 0);
        self.push_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn push_offset(&mut self, target_off: usize) {
        self.prep(4, 0);
        let rel = (self.offset() + 4 - target_off) as u32;
        self.push_bytes(&rel.to_le_bytes());
    }

    fn create_string(&mut self, s: &str) -> usize {
        let b = s.as_bytes();
        self.prep(4, b.len() + 1);
        self.push_u8(0); // NUL terminator
        self.push_bytes(b);
        self.push_bytes(&(b.len() as u32).to_le_bytes());
        self.offset()
    }

    fn create_u8_vector(&mut self, data: &[u8]) -> usize {
        self.prep(4, data.len());
        self.push_bytes(data);
        self.push_bytes(&(data.len() as u32).to_le_bytes());
        self.offset()
    }

    fn create_u32_vector(&mut self, data: &[u32]) -> usize {
        self.prep(4, data.len() * 4);
        for &v in data.iter().rev() {
            self.push_bytes(&v.to_le_bytes());
        }
        self.push_bytes(&(data.len() as u32).to_le_bytes());
        self.offset()
    }

    fn create_f64_vector(&mut self, data: &[f64]) -> usize {
        self.prep(8, data.len() * 8);
        for &v in data.iter().rev() {
            self.push_bytes(&v.to_le_bytes());
        }
        self.prep(4, 0);
        self.push_bytes(&(data.len() as u32).to_le_bytes());
        self.offset()
    }

    fn create_table_offset_vector(&mut self, offsets: &[usize]) -> usize {
        self.prep(4, offsets.len() * 4);
        for &off in offsets.iter().rev() {
            self.push_offset(off);
        }
        self.push_bytes(&(offsets.len() as u32).to_le_bytes());
        self.offset()
    }

    fn finish_size_prefixed(mut self, root_off: usize) -> Vec<u8> {
        self.push_offset(root_off);
        let payload_len = self.rev.len() as u32;
        self.push_bytes(&payload_len.to_le_bytes());
        self.rev.reverse();
        self.rev
    }
}

/// Builds a FlatBuffers table by invoking `fill` to serialize fields and record their end offsets.
fn build_table_with_slots(
    fb: &mut FbBuilder,
    num_fields: usize,
    fill: impl FnOnce(&mut FbBuilder, &mut [usize]),
) -> usize {
    let body_start = fb.offset();
    let mut field_ends = vec![0usize; num_fields];
    fill(fb, &mut field_ends);

    fb.prep(4, 0);
    let soff_slot_start = fb.offset();
    fb.push_bytes(&[0u8; 4]);
    let table_off = fb.offset();
    let table_inline_size = (table_off - body_start) as u16;

    let mut active_len = field_ends.len();
    while active_len > 0 && field_ends[active_len - 1] == 0 {
        active_len -= 1;
    }
    let vtable_size = (4 + active_len * 2) as u16;

    fb.prep(2, 0);
    for &end_off in field_ends[..active_len].iter().rev() {
        let rel = if end_off == 0 {
            0u16
        } else {
            (table_off - end_off) as u16
        };
        fb.push_bytes(&rel.to_le_bytes());
    }
    fb.push_bytes(&table_inline_size.to_le_bytes());
    fb.push_bytes(&vtable_size.to_le_bytes());
    let vtable_off = fb.offset();

    let soffset = (vtable_off - table_off) as i32;
    for (dst, src) in fb.rev[soff_slot_start..table_off]
        .iter_mut()
        .zip(soffset.to_le_bytes().into_iter().rev())
    {
        *dst = src;
    }
    table_off
}

fn build_polygon_geometry(
    fb: &mut FbBuilder,
    rings: &[Vec<(f64, f64)>],
    include_type: bool,
) -> usize {
    let total_pts: usize = rings.iter().map(|r| r.len()).sum();
    let mut xy = Vec::with_capacity(total_pts * 2);
    let mut ends = Vec::with_capacity(rings.len());
    let mut acc = 0u32;
    for ring in rings {
        for &(x, y) in ring {
            xy.push(x);
            xy.push(y);
        }
        acc += ring.len() as u32;
        ends.push(acc);
    }

    let xy_off = if xy.is_empty() {
        None
    } else {
        Some(fb.create_f64_vector(&xy))
    };
    let ends_off = if rings.len() > 1 {
        Some(fb.create_u32_vector(&ends))
    } else {
        None
    };

    build_table_with_slots(fb, 8, |fb, slots| {
        if include_type {
            fb.push_u8(FGB_GEOM_POLYGON);
            slots[6] = fb.offset();
        }
        if let Some(off) = xy_off {
            fb.push_offset(off);
            slots[1] = fb.offset();
        }
        if let Some(off) = ends_off {
            fb.push_offset(off);
            slots[0] = fb.offset();
        }
    })
}

fn encode_feature_bytes(
    parts: &[Vec<Vec<(f64, f64)>>],
    props: &[(String, String)],
    col_index: &HashMap<String, u16>,
    header_geom_type: u8,
) -> Vec<u8> {
    let mut fb = FbBuilder::new(256);

    let geom_off = if header_geom_type == FGB_GEOM_POLYGON && parts.len() == 1 {
        build_polygon_geometry(&mut fb, &parts[0], true)
    } else {
        let mut part_offs = Vec::with_capacity(parts.len());
        for poly in parts {
            part_offs.push(build_polygon_geometry(&mut fb, poly, true));
        }
        let parts_vec_off = fb.create_table_offset_vector(&part_offs);
        build_table_with_slots(&mut fb, 8, |fb, slots| {
            fb.push_u8(FGB_GEOM_MULTIPOLYGON);
            slots[6] = fb.offset();
            fb.push_offset(parts_vec_off);
            slots[7] = fb.offset();
        })
    };

    let mut prop_bytes = Vec::new();
    for (k, v) in props {
        if let Some(&idx) = col_index.get(k) {
            prop_bytes.extend_from_slice(&idx.to_le_bytes());
            let vb = v.as_bytes();
            prop_bytes.extend_from_slice(&(vb.len() as u32).to_le_bytes());
            prop_bytes.extend_from_slice(vb);
        }
    }
    let props_off = if prop_bytes.is_empty() {
        None
    } else {
        Some(fb.create_u8_vector(&prop_bytes))
    };

    let feat_off = build_table_with_slots(&mut fb, 3, |fb, slots| {
        fb.push_offset(geom_off);
        slots[0] = fb.offset();
        if let Some(po) = props_off {
            fb.push_offset(po);
            slots[1] = fb.offset();
        }
    });

    fb.finish_size_prefixed(feat_off)
}

fn encode_header_bytes(
    extent: Option<[f64; 4]>,
    geometry_type: u8,
    col_names: &[String],
    features_count: u64,
    index_node_size: u16,
    crs_epsg: Option<i32>,
) -> Vec<u8> {
    let mut fb = FbBuilder::new(256);

    let crs_off = crs_epsg.map(|code| {
        let org_off = fb.create_string("EPSG");
        let name_off = fb.create_string(&format!("EPSG:{code}"));
        build_table_with_slots(&mut fb, 6, |fb, slots| {
            fb.push_i32(code);
            slots[1] = fb.offset();
            fb.push_offset(name_off);
            slots[2] = fb.offset();
            fb.push_offset(org_off);
            slots[0] = fb.offset();
        })
    });

    let cols_vec_off = if col_names.is_empty() {
        None
    } else {
        let mut col_offs = Vec::with_capacity(col_names.len());
        for name in col_names {
            let name_off = fb.create_string(name);
            let col_off = build_table_with_slots(&mut fb, 2, |fb, slots| {
                fb.push_u8(FGB_COL_STRING);
                slots[1] = fb.offset();
                fb.push_offset(name_off);
                slots[0] = fb.offset();
            });
            col_offs.push(col_off);
        }
        Some(fb.create_table_offset_vector(&col_offs))
    };

    let env_off = extent.map(|e| fb.create_f64_vector(&e));

    let hdr_off = build_table_with_slots(&mut fb, 11, |fb, slots| {
        fb.push_u64(features_count);
        slots[8] = fb.offset();
        fb.push_u16(index_node_size);
        slots[9] = fb.offset();
        fb.push_u8(geometry_type);
        slots[2] = fb.offset();
        if let Some(co) = crs_off {
            fb.push_offset(co);
            slots[10] = fb.offset();
        }
        if let Some(cv) = cols_vec_off {
            fb.push_offset(cv);
            slots[7] = fb.offset();
        }
        if let Some(eo) = env_off {
            fb.push_offset(eo);
            slots[1] = fb.offset();
        }
    });

    fb.finish_size_prefixed(hdr_off)
}

#[inline]
fn hilbert_xy(mut x: u32, mut y: u32) -> u32 {
    let mut d = 0u32;
    let mut s = 1u32 << 15;
    while s > 0 {
        let rx = u32::from((x & s) > 0);
        let ry = u32::from((y & s) > 0);
        d += s * s * ((3 * rx) ^ ry);
        if ry == 0 {
            if rx == 1 {
                x = HILBERT_MAX - x;
                y = HILBERT_MAX - y;
            }
            std::mem::swap(&mut x, &mut y);
        }
        s >>= 1;
    }
    d
}

fn hilbert_bbox(bbox: [f64; 4], extent: [f64; 4]) -> u32 {
    let w = extent[2] - extent[0];
    let h = extent[3] - extent[1];
    let cx = 0.5 * (bbox[0] + bbox[2]);
    let cy = 0.5 * (bbox[1] + bbox[3]);
    let hx = if w > 0.0 {
        ((f64::from(HILBERT_MAX) * (cx - extent[0]) / w).floor()).clamp(0.0, f64::from(HILBERT_MAX))
            as u32
    } else {
        0
    };
    let hy = if h > 0.0 {
        ((f64::from(HILBERT_MAX) * (cy - extent[1]) / h).floor()).clamp(0.0, f64::from(HILBERT_MAX))
            as u32
    } else {
        0
    };
    hilbert_xy(hx, hy)
}

#[derive(Clone, Copy, Default)]
struct TreeNode {
    bbox: [f64; 4],
    offset: u64,
}

fn build_packed_rtree_bytes(
    leaf_items: &[([f64; 4], u64)],
    node_size: u16,
) -> Result<Vec<u8>, CoreError> {
    if leaf_items.is_empty() || node_size < 2 {
        return Ok(Vec::new());
    }
    let level_bounds = compute_level_bounds(leaf_items.len() as u64, node_size)?;
    let total_nodes = level_bounds[0].1;
    let mut nodes = vec![TreeNode::default(); total_nodes];

    let (leaf_start, _) = level_bounds[0];
    for (i, &(bbox, feat_off)) in leaf_items.iter().enumerate() {
        nodes[leaf_start + i] = TreeNode {
            bbox,
            offset: feat_off,
        };
    }

    let ns = usize::from(node_size);
    for lvl in 0..level_bounds.len() - 1 {
        let (child_start, child_end) = level_bounds[lvl];
        let (parent_start, _) = level_bounds[lvl + 1];
        let mut pos = child_start;
        let mut p_idx = parent_start;
        while pos < child_end {
            let group_end = (pos + ns).min(child_end);
            let mut minx = f64::INFINITY;
            let mut miny = f64::INFINITY;
            let mut maxx = f64::NEG_INFINITY;
            let mut maxy = f64::NEG_INFINITY;
            for child in &nodes[pos..group_end] {
                minx = minx.min(child.bbox[0]);
                miny = miny.min(child.bbox[1]);
                maxx = maxx.max(child.bbox[2]);
                maxy = maxy.max(child.bbox[3]);
            }
            nodes[p_idx] = TreeNode {
                bbox: [minx, miny, maxx, maxy],
                offset: pos as u64,
            };
            pos = group_end;
            p_idx += 1;
        }
    }

    let mut out = Vec::with_capacity(total_nodes * RTREE_NODE_BYTES);
    for n in &nodes {
        out.extend_from_slice(&n.bbox[0].to_le_bytes());
        out.extend_from_slice(&n.bbox[1].to_le_bytes());
        out.extend_from_slice(&n.bbox[2].to_le_bytes());
        out.extend_from_slice(&n.bbox[3].to_le_bytes());
        out.extend_from_slice(&n.offset.to_le_bytes());
    }
    Ok(out)
}

/// Writes polygon/multipolygon features with string properties to a valid FlatGeobuf v3 byte buffer,
/// optionally constructing a Packed Hilbert R-Tree spatial index (`index_node_size >= 2`, or `0` to disable).
#[expect(
    clippy::type_complexity,
    reason = "FlatGeobuf feature tuple mirrors nested polygon rings and string property pairs for the public writer API"
)]
pub fn write_fgb_polygons(
    features: &[(Vec<Vec<Vec<(f64, f64)>>>, Vec<(String, String)>)],
    crs_epsg: Option<i32>,
    index_node_size: u16,
) -> Result<Vec<u8>, CoreError> {
    if index_node_size == 1 {
        return Err(geom_err(
            "invalid FlatGeobuf index_node_size=1 (must be 0 or >= 2)",
        ));
    }

    let mut col_names = Vec::new();
    let mut col_index: HashMap<String, u16> = HashMap::new();
    for (_, props) in features {
        for (k, _) in props {
            if !col_index.contains_key(k) {
                let idx = u16::try_from(col_names.len())
                    .map_err(|_| geom_err("FlatGeobuf writer exceeded maximum 65535 columns"))?;
                col_index.insert(k.clone(), idx);
                col_names.push(k.clone());
            }
        }
    }

    let all_single_poly = !features.is_empty() && features.iter().all(|(p, _)| p.len() == 1);
    let geometry_type = if all_single_poly {
        FGB_GEOM_POLYGON
    } else {
        FGB_GEOM_MULTIPOLYGON
    };

    let mut bboxes = Vec::with_capacity(features.len());
    let mut g_minx = f64::INFINITY;
    let mut g_miny = f64::INFINITY;
    let mut g_maxx = f64::NEG_INFINITY;
    let mut g_maxy = f64::NEG_INFINITY;
    let mut has_extent = false;

    for (parts, _) in features {
        let fb = feature_bbox(parts).unwrap_or([0.0, 0.0, 0.0, 0.0]);
        if fb.iter().all(|v| v.is_finite()) && !parts.is_empty() {
            g_minx = g_minx.min(fb[0]);
            g_miny = g_miny.min(fb[1]);
            g_maxx = g_maxx.max(fb[2]);
            g_maxy = g_maxy.max(fb[3]);
            has_extent = true;
        }
        bboxes.push(fb);
    }

    let extent = if has_extent {
        Some([g_minx, g_miny, g_maxx, g_maxy])
    } else {
        None
    };

    let mut order: Vec<usize> = (0..features.len()).collect();
    if index_node_size >= 2 {
        if let Some(ext) = extent {
            order.sort_by_key(|&idx| (hilbert_bbox(bboxes[idx], ext), idx));
        }
    }

    let mut features_buf = Vec::new();
    let mut leaf_items = Vec::with_capacity(features.len());
    for &idx in &order {
        let feat_off = features_buf.len() as u64;
        let (ref parts, ref props) = features[idx];
        let encoded = encode_feature_bytes(parts, props, &col_index, geometry_type);
        features_buf.extend_from_slice(&encoded);
        leaf_items.push((bboxes[idx], feat_off));
    }

    let rtree_buf = if index_node_size >= 2 && !features.is_empty() {
        build_packed_rtree_bytes(&leaf_items, index_node_size)?
    } else {
        Vec::new()
    };

    let header_buf = encode_header_bytes(
        extent,
        geometry_type,
        &col_names,
        features.len() as u64,
        index_node_size,
        crs_epsg,
    );

    let mut out = Vec::with_capacity(
        FGB_MAGIC_V3.len() + header_buf.len() + rtree_buf.len() + features_buf.len(),
    );
    out.extend_from_slice(&FGB_MAGIC_V3);
    out.extend_from_slice(&header_buf);
    out.extend_from_slice(&rtree_buf);
    out.extend_from_slice(&features_buf);
    Ok(out)
}
