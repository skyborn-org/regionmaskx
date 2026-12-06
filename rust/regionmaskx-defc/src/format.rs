//! Deterministic compact binary format (`RMXR` v1 & v2) for compiled `regionmaskx` region packs.

use std::collections::{HashMap, HashSet};
use std::io::Write;
use thiserror::Error;

pub const MAGIC: [u8; 4] = *b"RMXR";
pub const FORMAT_VERSION: u32 = 1;
pub const FORMAT_VERSION_V2: u16 = 2;
pub const DEFAULT_QUANT_SCALE: f64 = 1_000_000.0;

pub const PART_FLAG_ANTIMERIDIAN: u8 = 1 << 0;
pub const PART_FLAG_POLE_NORTH: u8 = 1 << 1;
pub const PART_FLAG_POLE_SOUTH: u8 = 1 << 2;

#[derive(Debug, Error)]
pub enum FormatError {
    #[error("invalid RMXR magic bytes")]
    InvalidMagic,
    #[error("unsupported RMXR format version: {0}")]
    UnsupportedVersion(u32),
    #[error("invalid UTF-8 string in RMXR stream: {0}")]
    Utf8(#[from] std::string::FromUtf8Error),
    #[error("length mismatch or invalid RMXR quantized ring: {0}")]
    InvalidRing(String),
    #[error("invalid quantization scale: {0}")]
    InvalidScale(f64),
    #[error("invalid RMXR dataset structure: {0}")]
    Validation(String),
    #[error("unexpected {0} trailing bytes in RMXR stream")]
    TrailingBytes(usize),
    #[error("BLAKE3 digest mismatch for dataset `{dataset_id}`")]
    ChecksumMismatch { dataset_id: String },
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Header metadata for a single compiled dataset inside an `RMXR` v1 stream.
#[derive(Debug, Clone, PartialEq)]
pub struct DatasetHeader {
    pub magic: [u8; 4],
    pub version: u32,
    pub dataset_id: String,
    pub upstream_version: String,
    pub crs: String,
    pub quant_scale: f64,
    pub blake3_digest: [u8; 32],
    pub region_count: u32,
}

impl DatasetHeader {
    pub fn new(
        dataset_id: impl Into<String>,
        upstream_version: impl Into<String>,
        crs: impl Into<String>,
        quant_scale: f64,
    ) -> Self {
        Self {
            magic: MAGIC,
            version: FORMAT_VERSION,
            dataset_id: dataset_id.into(),
            upstream_version: upstream_version.into(),
            crs: crs.into(),
            quant_scale,
            blake3_digest: [0u8; 32],
            region_count: 0,
        }
    }
}

/// Metadata record for a single region in an `RMXR` dataset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegionMetaEntry {
    pub number: i32,
    pub name: String,
    pub abbrev: String,
    pub iso_a3: Option<String>,
    pub part_start: u32,
    pub part_count: u32,
    /// Quantized bounding box `[min_lon_q, min_lat_q, max_lon_q, max_lat_q]`.
    pub bbox_q: [i32; 4],
    /// Quantized label/centroid coordinate `[lon_q, lat_q]`.
    pub centroid_q: [i32; 2],
}

impl RegionMetaEntry {
    #[inline]
    pub fn bbox_deg(&self, quant_scale: f64) -> [f64; 4] {
        [
            dequantize_coord(self.bbox_q[0], quant_scale),
            dequantize_coord(self.bbox_q[1], quant_scale),
            dequantize_coord(self.bbox_q[2], quant_scale),
            dequantize_coord(self.bbox_q[3], quant_scale),
        ]
    }

    #[inline]
    pub fn centroid_deg(&self, quant_scale: f64) -> [f64; 2] {
        [
            dequantize_coord(self.centroid_q[0], quant_scale),
            dequantize_coord(self.centroid_q[1], quant_scale),
        ]
    }
}

/// Component polygon metadata linking a region to its ring slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PartEntry {
    pub region_idx: u32,
    pub ring_start: u32,
    pub ring_count: u32,
    /// Quantized bounding box `[min_lon_q, min_lat_q, max_lon_q, max_lat_q]`.
    pub bbox_q: [i32; 4],
    pub flags: u8,
}

impl PartEntry {
    #[inline]
    pub fn has_antimeridian(&self) -> bool {
        (self.flags & PART_FLAG_ANTIMERIDIAN) != 0
    }

    #[inline]
    pub fn has_pole_north(&self) -> bool {
        (self.flags & PART_FLAG_POLE_NORTH) != 0
    }

    #[inline]
    pub fn has_pole_south(&self) -> bool {
        (self.flags & PART_FLAG_POLE_SOUTH) != 0
    }

    /// Returns pole-mode bits matching `regionmaskx_core::PoleMode as u8`:
    /// `0 = None`, `1 = North`, `2 = South`, `3 = Both`.
    #[inline]
    pub fn pole_mode_u8(&self) -> u8 {
        let north = u8::from(self.has_pole_north());
        let south = u8::from(self.has_pole_south()) << 1;
        north | south
    }

    #[inline]
    pub fn bbox_deg(&self, quant_scale: f64) -> [f64; 4] {
        [
            dequantize_coord(self.bbox_q[0], quant_scale),
            dequantize_coord(self.bbox_q[1], quant_scale),
            dequantize_coord(self.bbox_q[2], quant_scale),
            dequantize_coord(self.bbox_q[3], quant_scale),
        ]
    }
}

/// Delta-encoded quantized coordinate ring.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantizedRing {
    pub is_hole: bool,
    pub origin_lon_q: i32,
    pub origin_lat_q: i32,
    pub delta_lons: Vec<i32>,
    pub delta_lats: Vec<i32>,
    /// Quantized bounding box `[min_lon_q, min_lat_q, max_lon_q, max_lat_q]`.
    pub bbox_q: [i32; 4],
}

impl QuantizedRing {
    /// Quantizes `(lons, lats)` degree coordinates into a closed delta-encoded ring.
    pub fn from_coords(
        lons: &[f64],
        lats: &[f64],
        is_hole: bool,
        quant_scale: f64,
    ) -> Result<Self, FormatError> {
        validate_quant_scale(quant_scale)?;
        if lons.len() != lats.len() {
            return Err(FormatError::InvalidRing(format!(
                "lon len {} != lat len {}",
                lons.len(),
                lats.len()
            )));
        }
        if lons.len() < 3 {
            return Err(FormatError::InvalidRing(format!(
                "ring needs at least 3 vertices, got {}",
                lons.len()
            )));
        }

        let mut q_lons = Vec::with_capacity(lons.len() + 1);
        let mut q_lats = Vec::with_capacity(lats.len() + 1);
        for (&lon, &lat) in lons.iter().zip(lats.iter()) {
            let qlon = quantize_coord(lon, quant_scale)?;
            let qlat = quantize_coord(lat, quant_scale)?;
            if let (Some(&prev_lon), Some(&prev_lat)) = (q_lons.last(), q_lats.last()) {
                if prev_lon == qlon && prev_lat == qlat {
                    continue;
                }
            }
            q_lons.push(qlon);
            q_lats.push(qlat);
        }

        if q_lons.len() >= 2 && q_lons.first() == q_lons.last() && q_lats.first() == q_lats.last() {
            // Keep explicit closing point, verify at least 3 unique vertices precede it.
            if q_lons.len() < 4 {
                return Err(FormatError::InvalidRing(
                    "ring collapsed below 3 distinct quantized vertices".to_string(),
                ));
            }
        } else {
            if q_lons.len() < 3 {
                return Err(FormatError::InvalidRing(
                    "ring collapsed below 3 distinct quantized vertices".to_string(),
                ));
            }
            q_lons.push(q_lons[0]);
            q_lats.push(q_lats[0]);
        }

        Self::from_quantized(&q_lons, &q_lats, is_hole)
    }

    /// Builds a [`QuantizedRing`] directly from pre-quantized closed coordinates.
    pub fn from_quantized(
        q_lons: &[i32],
        q_lats: &[i32],
        is_hole: bool,
    ) -> Result<Self, FormatError> {
        if q_lons.len() != q_lats.len() {
            return Err(FormatError::InvalidRing(format!(
                "quantized lon len {} != lat len {}",
                q_lons.len(),
                q_lats.len()
            )));
        }
        if q_lons.len() < 3 {
            return Err(FormatError::InvalidRing(format!(
                "quantized ring needs at least 3 vertices, got {}",
                q_lons.len()
            )));
        }

        let origin_lon_q = q_lons[0];
        let origin_lat_q = q_lats[0];
        let mut min_lon_q = origin_lon_q;
        let mut max_lon_q = origin_lon_q;
        let mut min_lat_q = origin_lat_q;
        let mut max_lat_q = origin_lat_q;

        let mut delta_lons = Vec::with_capacity(q_lons.len() - 1);
        let mut delta_lats = Vec::with_capacity(q_lats.len() - 1);
        for i in 1..q_lons.len() {
            let x = q_lons[i];
            let y = q_lats[i];
            min_lon_q = min_lon_q.min(x);
            max_lon_q = max_lon_q.max(x);
            min_lat_q = min_lat_q.min(y);
            max_lat_q = max_lat_q.max(y);
            delta_lons.push(x.saturating_sub(q_lons[i - 1]));
            delta_lats.push(y.saturating_sub(q_lats[i - 1]));
        }

        Ok(Self {
            is_hole,
            origin_lon_q,
            origin_lat_q,
            delta_lons,
            delta_lats,
            bbox_q: [min_lon_q, min_lat_q, max_lon_q, max_lat_q],
        })
    }

    #[inline]
    pub fn vertex_count(&self) -> usize {
        1 + self.delta_lons.len()
    }

    #[inline]
    pub fn bbox_deg(&self, quant_scale: f64) -> [f64; 4] {
        [
            dequantize_coord(self.bbox_q[0], quant_scale),
            dequantize_coord(self.bbox_q[1], quant_scale),
            dequantize_coord(self.bbox_q[2], quant_scale),
            dequantize_coord(self.bbox_q[3], quant_scale),
        ]
    }

    /// Decodes the ring into `(lons, lats)` degree vectors.
    pub fn decode_coords(&self, quant_scale: f64) -> (Vec<f64>, Vec<f64>) {
        let n = self.vertex_count();
        let mut lons = Vec::with_capacity(n);
        let mut lats = Vec::with_capacity(n);
        self.decode_coords_into(quant_scale, &mut lons, &mut lats);
        (lons, lats)
    }

    /// Appends decoded `(lon, lat)` degree vertices into caller-provided buffers.
    pub fn decode_coords_into(&self, quant_scale: f64, lons: &mut Vec<f64>, lats: &mut Vec<f64>) {
        let mut cur_x = self.origin_lon_q as i64;
        let mut cur_y = self.origin_lat_q as i64;
        let inv_scale = 1.0 / quant_scale;
        lons.push((cur_x as f64) * inv_scale);
        lats.push((cur_y as f64) * inv_scale);
        for (&dx, &dy) in self.delta_lons.iter().zip(self.delta_lats.iter()) {
            cur_x += dx as i64;
            cur_y += dy as i64;
            lons.push((cur_x as f64) * inv_scale);
            lats.push((cur_y as f64) * inv_scale);
        }
    }

    /// Computes signed shoelace area and centroid in quantized integer coordinate space.
    pub fn signed_area_and_centroid_q(&self) -> (f64, [f64; 2]) {
        let mut x0 = self.origin_lon_q as f64;
        let mut y0 = self.origin_lat_q as f64;
        let mut area2 = 0.0_f64;
        let mut cx = 0.0_f64;
        let mut cy = 0.0_f64;

        for (&dx, &dy) in self.delta_lons.iter().zip(self.delta_lats.iter()) {
            let x1 = x0 + (dx as f64);
            let y1 = y0 + (dy as f64);
            let cross = x0 * y1 - x1 * y0;
            area2 += cross;
            cx += (x0 + x1) * cross;
            cy += (y0 + y1) * cross;
            x0 = x1;
            y0 = y1;
        }

        // Close if caller constructed unclosed deltas manually.
        let first_x = self.origin_lon_q as f64;
        let first_y = self.origin_lat_q as f64;
        if (x0 - first_x).abs() > 0.5 || (y0 - first_y).abs() > 0.5 {
            let cross = x0 * first_y - first_x * y0;
            area2 += cross;
            cx += (x0 + first_x) * cross;
            cy += (y0 + first_y) * cross;
        }

        if area2.abs() < 1.0 {
            let mid_x = 0.5 * ((self.bbox_q[0] as f64) + (self.bbox_q[2] as f64));
            let mid_y = 0.5 * ((self.bbox_q[1] as f64) + (self.bbox_q[3] as f64));
            return (0.0, [mid_x, mid_y]);
        }

        let area = 0.5 * area2;
        let inv = 1.0 / (3.0 * area2);
        (area, [cx * inv, cy * inv])
    }
}

type DecodedPayload = (Vec<RegionMetaEntry>, Vec<PartEntry>, Vec<QuantizedRing>);

/// Complete compiled dataset payload.
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedDataset {
    pub header: DatasetHeader,
    pub regions: Vec<RegionMetaEntry>,
    pub parts: Vec<PartEntry>,
    pub rings: Vec<QuantizedRing>,
}

/// O(1) hash indices and sorted lookup tables for a dataset's region metadata.
#[derive(Debug, Clone, Default)]
pub struct DatasetMetaIndex {
    pub by_number: HashMap<i32, usize>,
    pub by_abbrev: HashMap<String, Vec<usize>>,
    pub by_name: HashMap<String, Vec<usize>>,
    pub by_iso_a3: HashMap<String, Vec<usize>>,
    pub sorted_numbers: Vec<(i32, usize)>,
    pub sorted_abbrevs: Vec<(String, usize)>,
    pub sorted_names: Vec<(String, usize)>,
    pub sorted_iso_a3: Vec<(String, usize)>,
}

impl DatasetMetaIndex {
    pub fn build(regions: &[RegionMetaEntry]) -> Self {
        let n = regions.len();
        let mut by_number = HashMap::with_capacity(n);
        let mut by_abbrev: HashMap<String, Vec<usize>> = HashMap::with_capacity(n);
        let mut by_name: HashMap<String, Vec<usize>> = HashMap::with_capacity(n);
        let mut by_iso_a3: HashMap<String, Vec<usize>> = HashMap::with_capacity(n);

        let mut sorted_numbers = Vec::with_capacity(n);
        let mut sorted_abbrevs = Vec::with_capacity(n);
        let mut sorted_names = Vec::with_capacity(n);
        let mut sorted_iso_a3 = Vec::with_capacity(n);

        for (idx, r) in regions.iter().enumerate() {
            by_number.insert(r.number, idx);
            sorted_numbers.push((r.number, idx));

            by_abbrev.entry(r.abbrev.clone()).or_default().push(idx);
            sorted_abbrevs.push((r.abbrev.clone(), idx));

            by_name.entry(r.name.clone()).or_default().push(idx);
            sorted_names.push((r.name.clone(), idx));

            if let Some(iso) = &r.iso_a3 {
                by_iso_a3.entry(iso.clone()).or_default().push(idx);
                sorted_iso_a3.push((iso.clone(), idx));
            }
        }

        sorted_numbers.sort_unstable_by_key(|&(num, idx)| (num, idx));
        sorted_abbrevs.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        sorted_names.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        sorted_iso_a3.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        Self {
            by_number,
            by_abbrev,
            by_name,
            by_iso_a3,
            sorted_numbers,
            sorted_abbrevs,
            sorted_names,
            sorted_iso_a3,
        }
    }

    #[inline]
    pub fn get_by_number(&self, number: i32) -> Option<usize> {
        self.by_number.get(&number).copied()
    }

    #[inline]
    pub fn get_all_by_abbrev(&self, abbrev: &str) -> &[usize] {
        self.by_abbrev.get(abbrev).map(Vec::as_slice).unwrap_or(&[])
    }

    #[inline]
    pub fn get_all_by_name(&self, name: &str) -> &[usize] {
        self.by_name.get(name).map(Vec::as_slice).unwrap_or(&[])
    }

    #[inline]
    pub fn get_all_by_iso_a3(&self, iso_a3: &str) -> &[usize] {
        self.by_iso_a3.get(iso_a3).map(Vec::as_slice).unwrap_or(&[])
    }

    #[inline]
    pub fn binary_search_number(&self, number: i32) -> Option<usize> {
        self.sorted_numbers
            .binary_search_by_key(&number, |&(k, _)| k)
            .ok()
            .map(|pos| self.sorted_numbers[pos].1)
    }

    #[inline]
    pub fn binary_search_abbrev(&self, abbrev: &str) -> Option<usize> {
        self.sorted_abbrevs
            .binary_search_by(|(k, _)| k.as_str().cmp(abbrev))
            .ok()
            .map(|pos| self.sorted_abbrevs[pos].1)
    }

    #[inline]
    pub fn binary_search_name(&self, name: &str) -> Option<usize> {
        self.sorted_names
            .binary_search_by(|(k, _)| k.as_str().cmp(name))
            .ok()
            .map(|pos| self.sorted_names[pos].1)
    }

    #[inline]
    pub fn binary_search_iso_a3(&self, iso_a3: &str) -> Option<usize> {
        self.sorted_iso_a3
            .binary_search_by(|(k, _)| k.as_str().cmp(iso_a3))
            .ok()
            .map(|pos| self.sorted_iso_a3[pos].1)
    }
}

impl EncodedDataset {
    /// Serializes the canonical payload (excluding header digest) and computes its BLAKE3 hash.
    pub fn compute_payload_digest(&self) -> Result<[u8; 32], FormatError> {
        let mut buf = Vec::with_capacity(self.regions.len() * 48 + self.rings.len() * 64);
        self.write_payload(&mut buf)?;
        Ok(*blake3::hash(&buf).as_bytes())
    }

    /// Validates internal structural invariants and updates header `region_count` & `blake3_digest`.
    pub fn finalize(&mut self) -> Result<(), FormatError> {
        self.header.magic = MAGIC;
        self.header.version = FORMAT_VERSION;
        self.header.region_count = u32::try_from(self.regions.len()).map_err(|_| {
            FormatError::Validation(format!("too many regions: {}", self.regions.len()))
        })?;
        self.validate_structure()?;
        self.header.blake3_digest = self.compute_payload_digest()?;
        Ok(())
    }

    /// Validates structural bounds and BLAKE3 integrity digest (when non-zero).
    pub fn validate(&self) -> Result<(), FormatError> {
        if self.header.magic != MAGIC {
            return Err(FormatError::InvalidMagic);
        }
        if self.header.version != FORMAT_VERSION
            && self.header.version != u32::from(FORMAT_VERSION_V2)
        {
            return Err(FormatError::UnsupportedVersion(self.header.version));
        }
        if self.header.region_count as usize != self.regions.len() {
            return Err(FormatError::Validation(format!(
                "dataset `{}` header region_count {} != actual {}",
                self.header.dataset_id,
                self.header.region_count,
                self.regions.len()
            )));
        }
        self.validate_structure()?;
        if self.header.blake3_digest != [0u8; 32] {
            let actual = self.compute_payload_digest()?;
            if actual != self.header.blake3_digest {
                return Err(FormatError::ChecksumMismatch {
                    dataset_id: self.header.dataset_id.clone(),
                });
            }
        }
        Ok(())
    }

    fn validate_structure(&self) -> Result<(), FormatError> {
        validate_quant_scale(self.header.quant_scale)?;
        for (r_idx, reg) in self.regions.iter().enumerate() {
            let end = reg
                .part_start
                .checked_add(reg.part_count)
                .ok_or_else(|| FormatError::Validation("part span overflow".to_string()))?;
            if end as usize > self.parts.len() {
                return Err(FormatError::Validation(format!(
                    "region {r_idx} part span {}..{end} exceeds parts len {}",
                    reg.part_start,
                    self.parts.len()
                )));
            }
        }
        for (p_idx, part) in self.parts.iter().enumerate() {
            if part.region_idx as usize >= self.regions.len() {
                return Err(FormatError::Validation(format!(
                    "part {p_idx} references out-of-bounds region_idx {}",
                    part.region_idx
                )));
            }
            let end = part
                .ring_start
                .checked_add(part.ring_count)
                .ok_or_else(|| FormatError::Validation("ring span overflow".to_string()))?;
            if end as usize > self.rings.len() {
                return Err(FormatError::Validation(format!(
                    "part {p_idx} ring span {}..{end} exceeds rings len {}",
                    part.ring_start,
                    self.rings.len()
                )));
            }
        }
        for (ring_idx, ring) in self.rings.iter().enumerate() {
            if ring.delta_lons.len() != ring.delta_lats.len() {
                return Err(FormatError::InvalidRing(format!(
                    "ring {ring_idx}: lon len {} != lat len {}",
                    ring.delta_lons.len(),
                    ring.delta_lats.len()
                )));
            }
        }
        Ok(())
    }

    /// Builds O(1) hash and sorted lookup indices for this dataset.
    pub fn build_index(&self) -> DatasetMetaIndex {
        DatasetMetaIndex::build(&self.regions)
    }

    /// Total quantized vertices across all rings in this dataset.
    pub fn total_vertices(&self) -> usize {
        self.rings.iter().map(QuantizedRing::vertex_count).sum()
    }

    /// Dataset-wide quantized bounding box `[min_lon_q, min_lat_q, max_lon_q, max_lat_q]`.
    pub fn global_bbox_q(&self) -> Option<[i32; 4]> {
        let mut iter = self.regions.iter().filter(|r| r.part_count > 0);
        let first = iter.next()?;
        let mut acc = first.bbox_q;
        for r in iter {
            acc[0] = acc[0].min(r.bbox_q[0]);
            acc[1] = acc[1].min(r.bbox_q[1]);
            acc[2] = acc[2].max(r.bbox_q[2]);
            acc[3] = acc[3].max(r.bbox_q[3]);
        }
        Some(acc)
    }

    fn write_payload<W: Write>(&self, w: &mut W) -> Result<(), FormatError> {
        write_var_u64(w, self.regions.len() as u64)?;
        for r in &self.regions {
            write_var_u64(w, zigzag_enc(r.number as i64))?;
            write_str(w, &r.name)?;
            write_str(w, &r.abbrev)?;
            match &r.iso_a3 {
                Some(iso) => {
                    w.write_all(&[1])?;
                    write_str(w, iso)?;
                }
                None => w.write_all(&[0])?,
            }
            write_var_u64(w, r.part_start as u64)?;
            write_var_u64(w, r.part_count as u64)?;
            for &q in &r.bbox_q {
                write_var_u64(w, zigzag_enc(q as i64))?;
            }
            for &q in &r.centroid_q {
                write_var_u64(w, zigzag_enc(q as i64))?;
            }
        }

        write_var_u64(w, self.parts.len() as u64)?;
        for p in &self.parts {
            write_var_u64(w, p.region_idx as u64)?;
            write_var_u64(w, p.ring_start as u64)?;
            write_var_u64(w, p.ring_count as u64)?;
            for &q in &p.bbox_q {
                write_var_u64(w, zigzag_enc(q as i64))?;
            }
            w.write_all(&[p.flags])?;
        }

        write_var_u64(w, self.rings.len() as u64)?;
        for ring in &self.rings {
            if ring.delta_lons.len() != ring.delta_lats.len() {
                return Err(FormatError::InvalidRing(format!(
                    "lon len {} != lat len {}",
                    ring.delta_lons.len(),
                    ring.delta_lats.len()
                )));
            }
            w.write_all(&[u8::from(ring.is_hole)])?;
            write_var_u64(w, zigzag_enc(ring.origin_lon_q as i64))?;
            write_var_u64(w, zigzag_enc(ring.origin_lat_q as i64))?;
            for &q in &ring.bbox_q {
                write_var_u64(w, zigzag_enc(q as i64))?;
            }
            write_var_u64(w, ring.delta_lons.len() as u64)?;
            for (&dx, &dy) in ring.delta_lons.iter().zip(ring.delta_lats.iter()) {
                write_var_u64(w, zigzag_enc(dx as i64))?;
                write_var_u64(w, zigzag_enc(dy as i64))?;
            }
        }
        Ok(())
    }

    /// Fast zero-copy slice decoder for serialized dataset payloads.
    fn read_payload_slice(bytes: &[u8]) -> Result<DecodedPayload, FormatError> {
        let mut r = SliceReader::new(bytes);
        let regions_len = r.read_var_u64()? as usize;
        let mut regions = Vec::with_capacity(regions_len.min(65_536));
        for _ in 0..regions_len {
            let number = zigzag_dec(r.read_var_u64()?) as i32;
            let name = r.read_str()?;
            let abbrev = r.read_str()?;
            let has_iso = r.read_u8()?;
            let iso_a3 = if has_iso != 0 {
                Some(r.read_str()?)
            } else {
                None
            };
            let part_start = r.read_var_u64()? as u32;
            let part_count = r.read_var_u64()? as u32;
            let mut bbox_q = [0i32; 4];
            for item in &mut bbox_q {
                *item = zigzag_dec(r.read_var_u64()?) as i32;
            }
            let mut centroid_q = [0i32; 2];
            for item in &mut centroid_q {
                *item = zigzag_dec(r.read_var_u64()?) as i32;
            }
            regions.push(RegionMetaEntry {
                number,
                name,
                abbrev,
                iso_a3,
                part_start,
                part_count,
                bbox_q,
                centroid_q,
            });
        }

        let parts_len = r.read_var_u64()? as usize;
        let mut parts = Vec::with_capacity(parts_len.min(131_072));
        for _ in 0..parts_len {
            let region_idx = r.read_var_u64()? as u32;
            let ring_start = r.read_var_u64()? as u32;
            let ring_count = r.read_var_u64()? as u32;
            let mut bbox_q = [0i32; 4];
            for item in &mut bbox_q {
                *item = zigzag_dec(r.read_var_u64()?) as i32;
            }
            let flags = r.read_u8()?;
            parts.push(PartEntry {
                region_idx,
                ring_start,
                ring_count,
                bbox_q,
                flags,
            });
        }

        let rings_len = r.read_var_u64()? as usize;
        let mut rings = Vec::with_capacity(rings_len.min(131_072));
        for _ in 0..rings_len {
            let is_hole = r.read_u8()? != 0;
            let origin_lon_q = zigzag_dec(r.read_var_u64()?) as i32;
            let origin_lat_q = zigzag_dec(r.read_var_u64()?) as i32;
            let mut bbox_q = [0i32; 4];
            for item in &mut bbox_q {
                *item = zigzag_dec(r.read_var_u64()?) as i32;
            }
            let n_deltas = r.read_var_u64()? as usize;
            let mut delta_lons = Vec::with_capacity(n_deltas.min(1_048_576));
            let mut delta_lats = Vec::with_capacity(n_deltas.min(1_048_576));
            for _ in 0..n_deltas {
                delta_lons.push(zigzag_dec(r.read_var_u64()?) as i32);
                delta_lats.push(zigzag_dec(r.read_var_u64()?) as i32);
            }
            rings.push(QuantizedRing {
                is_hole,
                origin_lon_q,
                origin_lat_q,
                delta_lons,
                delta_lats,
                bbox_q,
            });
        }

        if r.remaining() != 0 {
            return Err(FormatError::TrailingBytes(r.remaining()));
        }

        Ok((regions, parts, rings))
    }
}

/// Table-of-contents metadata entry for a single dataset in an `RMXR` v2 (or v1) bundle.
#[derive(Debug, Clone, PartialEq)]
pub struct TocEntry {
    pub dataset_id: String,
    pub upstream_version: String,
    pub crs: String,
    pub quant_scale: f64,
    pub region_count: u32,
    pub blake3_digest: [u8; 32],
    pub frame_offset: u64,
    pub frame_len: u64,
    pub alias_target: Option<String>,
}

impl TocEntry {
    fn write_to<W: Write>(&self, w: &mut W) -> Result<(), std::io::Error> {
        write_str(w, &self.dataset_id)?;
        write_str(w, &self.upstream_version)?;
        write_str(w, &self.crs)?;
        w.write_all(&self.quant_scale.to_le_bytes())?;
        w.write_all(&self.region_count.to_le_bytes())?;
        w.write_all(&self.blake3_digest)?;
        w.write_all(&self.frame_offset.to_le_bytes())?;
        w.write_all(&self.frame_len.to_le_bytes())?;
        match &self.alias_target {
            Some(target) => {
                w.write_all(&[1])?;
                write_str(w, target)?;
            }
            None => w.write_all(&[0])?,
        }
        Ok(())
    }

    fn encoded_len(&self) -> usize {
        var_u64_len(self.dataset_id.len() as u64)
            + self.dataset_id.len()
            + var_u64_len(self.upstream_version.len() as u64)
            + self.upstream_version.len()
            + var_u64_len(self.crs.len() as u64)
            + self.crs.len()
            + 8 // quant_scale
            + 4 // region_count
            + 32 // blake3_digest
            + 8 // frame_offset
            + 8 // frame_len
            + 1 // alias flag
            + self
                .alias_target
                .as_ref()
                .map_or(0, |t| var_u64_len(t.len() as u64) + t.len())
    }
}

/// Lightweight Table of Contents parsed from an `RMXR` v2 (or uncompressed v1) byte stream
/// without decompressing any dataset frames.
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedRegistryToc {
    pub version: u16,
    pub entries: Vec<TocEntry>,
}

impl EncodedRegistryToc {
    /// Parses ONLY the header and Table of Contents in microseconds without decompressing dataset frames.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FormatError> {
        let mut r = SliceReader::new(bytes);
        let magic = r.read_array::<4>()?;
        if magic != MAGIC {
            return Err(FormatError::InvalidMagic);
        }
        let version_u16 = r.read_u16_le()?;
        match version_u16 {
            FORMAT_VERSION_V2 => Self::parse_v2_toc(&mut r, bytes.len()),
            1 => {
                let ver_hi = r.read_u16_le()?;
                if ver_hi != 0 {
                    return Err(FormatError::UnsupportedVersion(
                        (u32::from(ver_hi) << 16) | u32::from(version_u16),
                    ));
                }
                Self::parse_v1_toc(&mut r, bytes.len())
            }
            other => Err(FormatError::UnsupportedVersion(u32::from(other))),
        }
    }

    fn parse_v2_toc(r: &mut SliceReader<'_>, total_len: usize) -> Result<Self, FormatError> {
        let count = r.read_u32_le()? as usize;
        if count > 1_000_000 {
            return Err(FormatError::Validation(format!(
                "unreasonable RMXR v2 dataset_count: {count}"
            )));
        }
        let mut entries = Vec::with_capacity(count.min(4096));
        let mut seen_ids = HashMap::with_capacity(count.min(4096));

        for idx in 0..count {
            let dataset_id = r.read_str()?;
            if seen_ids.insert(dataset_id.clone(), idx).is_some() {
                return Err(FormatError::Validation(format!(
                    "duplicate dataset_id `{dataset_id}` in RMXR v2 TOC"
                )));
            }
            let upstream_version = r.read_str()?;
            let crs = r.read_str()?;
            let quant_scale = f64::from_le_bytes(r.read_array::<8>()?);
            validate_quant_scale(quant_scale)?;
            let region_count = r.read_u32_le()?;
            let blake3_digest = r.read_array::<32>()?;
            let frame_offset = r.read_u64_le()?;
            let frame_len = r.read_u64_le()?;
            let alias_flag = r.read_u8()?;
            let alias_target = match alias_flag {
                0 => None,
                1 => Some(r.read_str()?),
                other => {
                    return Err(FormatError::Validation(format!(
                        "invalid RMXR v2 TOC alias flag {other} for `{dataset_id}`"
                    )));
                }
            };
            entries.push(TocEntry {
                dataset_id,
                upstream_version,
                crs,
                quant_scale,
                region_count,
                blake3_digest,
                frame_offset,
                frame_len,
                alias_target,
            });
        }

        let toc_end = r.pos as u64;
        for entry in &entries {
            if let Some(target) = &entry.alias_target {
                let Some(&target_idx) = seen_ids.get(target) else {
                    return Err(FormatError::Validation(format!(
                        "RMXR v2 alias `{}` targets unknown dataset `{target}`",
                        entry.dataset_id
                    )));
                };
                if target == &entry.dataset_id || entries[target_idx].alias_target.is_some() {
                    return Err(FormatError::Validation(format!(
                        "RMXR v2 alias `{}` -> `{target}` must target a non-alias dataset",
                        entry.dataset_id
                    )));
                }
            } else {
                let end = entry
                    .frame_offset
                    .checked_add(entry.frame_len)
                    .ok_or_else(|| {
                        FormatError::Validation(format!(
                            "RMXR v2 frame span overflow for `{}`",
                            entry.dataset_id
                        ))
                    })?;
                if entry.frame_offset < toc_end || end > total_len as u64 {
                    return Err(FormatError::Validation(format!(
                        "RMXR v2 frame span {}..{end} out of bounds (toc_end={toc_end}, total_len={total_len}) for `{}`",
                        entry.frame_offset, entry.dataset_id
                    )));
                }
            }
        }

        Ok(Self {
            version: FORMAT_VERSION_V2,
            entries,
        })
    }

    fn parse_v1_toc(r: &mut SliceReader<'_>, total_len: usize) -> Result<Self, FormatError> {
        let count = r.read_var_u64()? as usize;
        if count > 1_000_000 {
            return Err(FormatError::Validation(format!(
                "unreasonable RMXR v1 dataset_count: {count}"
            )));
        }
        let mut entries = Vec::with_capacity(count.min(4096));
        for _ in 0..count {
            let dataset_id = r.read_str()?;
            let upstream_version = r.read_str()?;
            let crs = r.read_str()?;
            let quant_scale = f64::from_le_bytes(r.read_array::<8>()?);
            validate_quant_scale(quant_scale)?;
            let blake3_digest = r.read_array::<32>()?;
            let region_count = r.read_u32_le()?;
            let payload_len = r.read_var_u64()?;
            let frame_offset = r.pos as u64;
            let payload_usize = usize::try_from(payload_len).map_err(|_| {
                FormatError::Validation(format!("RMXR v1 payload_len overflow for `{dataset_id}`"))
            })?;
            r.skip(payload_usize)?;
            entries.push(TocEntry {
                dataset_id,
                upstream_version,
                crs,
                quant_scale,
                region_count,
                blake3_digest,
                frame_offset,
                frame_len: payload_len,
                alias_target: None,
            });
        }
        if r.pos != total_len {
            return Err(FormatError::TrailingBytes(total_len - r.pos));
        }
        Ok(Self {
            version: 1,
            entries,
        })
    }

    /// Returns the TOC index of `dataset_id`, if present.
    pub fn index_of(&self, dataset_id: &str) -> Option<usize> {
        self.entries.iter().position(|e| e.dataset_id == dataset_id)
    }

    /// Decompresses (when v2), BLAKE3-verifies, and decodes a single dataset by TOC index.
    pub fn decode_entry(&self, bytes: &[u8], idx: usize) -> Result<EncodedDataset, FormatError> {
        let entry = self.entries.get(idx).ok_or_else(|| {
            FormatError::Validation(format!("TOC entry index {idx} out of bounds"))
        })?;
        let src_entry = match &entry.alias_target {
            Some(target) => {
                let t_idx = self.index_of(target).ok_or_else(|| {
                    FormatError::Validation(format!(
                        "alias `{}` targets missing dataset `{target}`",
                        entry.dataset_id
                    ))
                })?;
                &self.entries[t_idx]
            }
            None => entry,
        };

        let start = usize::try_from(src_entry.frame_offset).map_err(|_| {
            FormatError::Validation(format!("frame offset overflow for `{}`", entry.dataset_id))
        })?;
        let len = usize::try_from(src_entry.frame_len).map_err(|_| {
            FormatError::Validation(format!("frame length overflow for `{}`", entry.dataset_id))
        })?;
        let end = start.checked_add(len).ok_or_else(|| {
            FormatError::Validation(format!("frame end overflow for `{}`", entry.dataset_id))
        })?;
        let frame = bytes.get(start..end).ok_or_else(|| {
            FormatError::Validation(format!(
                "frame slice {start}..{end} out of bounds (len {}) for `{}`",
                bytes.len(),
                entry.dataset_id
            ))
        })?;

        let owned_payload;
        let payload: &[u8] = if self.version == FORMAT_VERSION_V2 {
            owned_payload = decompress_frame(frame)?;
            &owned_payload
        } else {
            frame
        };

        let actual = *blake3::hash(payload).as_bytes();
        if actual != entry.blake3_digest || actual != src_entry.blake3_digest {
            return Err(FormatError::ChecksumMismatch {
                dataset_id: entry.dataset_id.clone(),
            });
        }

        let (regions, parts, rings) = EncodedDataset::read_payload_slice(payload)?;
        let ds = EncodedDataset {
            header: DatasetHeader {
                magic: MAGIC,
                version: u32::from(self.version),
                dataset_id: entry.dataset_id.clone(),
                upstream_version: entry.upstream_version.clone(),
                crs: entry.crs.clone(),
                quant_scale: entry.quant_scale,
                blake3_digest: entry.blake3_digest,
                region_count: entry.region_count,
            },
            regions,
            parts,
            rings,
        };
        ds.validate_structure()?;
        if ds.header.region_count as usize != ds.regions.len() {
            return Err(FormatError::Validation(format!(
                "dataset `{}` header region_count {} != {}",
                ds.header.dataset_id,
                ds.header.region_count,
                ds.regions.len()
            )));
        }
        Ok(ds)
    }

    /// Decompresses, BLAKE3-verifies, and decodes a single dataset by `dataset_id`.
    pub fn decode_dataset(
        &self,
        bytes: &[u8],
        dataset_id: &str,
    ) -> Result<Option<EncodedDataset>, FormatError> {
        let Some(idx) = self.index_of(dataset_id) else {
            return Ok(None);
        };
        self.decode_entry(bytes, idx).map(Some)
    }
}

/// Bundle of one or more compiled `RMXR` datasets (e.g. embedded built-in pack).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EncodedRegistryBundle {
    pub datasets: Vec<EncodedDataset>,
}

impl EncodedRegistryBundle {
    pub fn to_bytes(&self) -> Result<Vec<u8>, FormatError> {
        let mut out = Vec::with_capacity(64 + self.datasets.len() * 1024);
        out.write_all(&MAGIC)?;
        out.write_all(&FORMAT_VERSION.to_le_bytes())?;
        write_var_u64(&mut out, self.datasets.len() as u64)?;

        for ds in &self.datasets {
            ds.validate_structure()?;
            let mut payload = Vec::with_capacity(ds.regions.len() * 48 + ds.rings.len() * 64);
            ds.write_payload(&mut payload)?;
            let digest = *blake3::hash(&payload).as_bytes();
            let region_count = ds.regions.len() as u32;

            write_str(&mut out, &ds.header.dataset_id)?;
            write_str(&mut out, &ds.header.upstream_version)?;
            write_str(&mut out, &ds.header.crs)?;
            out.write_all(&ds.header.quant_scale.to_le_bytes())?;
            out.write_all(&digest)?;
            out.write_all(&region_count.to_le_bytes())?;
            write_var_u64(&mut out, payload.len() as u64)?;
            out.write_all(&payload)?;
        }
        Ok(out)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FormatError> {
        let toc = EncodedRegistryToc::from_bytes(bytes)?;
        let mut datasets = Vec::with_capacity(toc.entries.len());
        for idx in 0..toc.entries.len() {
            datasets.push(toc.decode_entry(bytes, idx)?);
        }
        Ok(Self { datasets })
    }

    /// Encodes the bundle in `RMXR` v2 format with a compact TOC and independent `zstd` frames per dataset.
    pub fn to_v2_bytes(&self, level: i32) -> Result<Vec<u8>, FormatError> {
        let dataset_count = u32::try_from(self.datasets.len()).map_err(|_| {
            FormatError::Validation(format!("too many datasets: {}", self.datasets.len()))
        })?;

        struct PendingDataset {
            toc: TocEntry,
            frame: Option<Vec<u8>>,
        }

        let mut pending = Vec::with_capacity(self.datasets.len());
        let mut seen_ids = HashSet::with_capacity(self.datasets.len());
        let mut dedup: HashMap<([u8; 32], u64), String> =
            HashMap::with_capacity(self.datasets.len());
        let mut toc_bytes_len = 0usize;

        for ds in &self.datasets {
            if !seen_ids.insert(ds.header.dataset_id.clone()) {
                return Err(FormatError::Validation(format!(
                    "duplicate dataset_id `{}` in bundle",
                    ds.header.dataset_id
                )));
            }
            ds.validate_structure()?;
            let region_count = u32::try_from(ds.regions.len()).map_err(|_| {
                FormatError::Validation(format!(
                    "too many regions in `{}`: {}",
                    ds.header.dataset_id,
                    ds.regions.len()
                ))
            })?;

            let mut payload = Vec::with_capacity(ds.regions.len() * 48 + ds.rings.len() * 64);
            ds.write_payload(&mut payload)?;
            let blake3_digest = *blake3::hash(&payload).as_bytes();
            let dedup_key = (blake3_digest, ds.header.quant_scale.to_bits());

            let (alias_target, frame) = if let Some(target_id) = dedup.get(&dedup_key) {
                (Some(target_id.clone()), None)
            } else {
                dedup.insert(dedup_key, ds.header.dataset_id.clone());
                let compressed = zstd::bulk::compress(&payload, level)?;
                (None, Some(compressed))
            };

            let toc = TocEntry {
                dataset_id: ds.header.dataset_id.clone(),
                upstream_version: ds.header.upstream_version.clone(),
                crs: ds.header.crs.clone(),
                quant_scale: ds.header.quant_scale,
                region_count,
                blake3_digest,
                frame_offset: 0,
                frame_len: 0,
                alias_target,
            };
            toc_bytes_len += toc.encoded_len();
            pending.push(PendingDataset { toc, frame });
        }

        let header_len = 4 + 2 + 4; // MAGIC + version(u16) + dataset_count(u32)
        let payload_start = header_len + toc_bytes_len;
        let mut cur_offset = payload_start;
        for item in &mut pending {
            if let Some(frame) = &item.frame {
                item.toc.frame_offset = cur_offset as u64;
                item.toc.frame_len = frame.len() as u64;
                cur_offset += frame.len();
            }
        }

        let mut out = Vec::with_capacity(cur_offset);
        out.write_all(&MAGIC)?;
        out.write_all(&FORMAT_VERSION_V2.to_le_bytes())?;
        out.write_all(&dataset_count.to_le_bytes())?;
        for item in &pending {
            item.toc.write_to(&mut out)?;
        }
        debug_assert_eq!(out.len(), payload_start);
        for item in &pending {
            if let Some(frame) = &item.frame {
                out.write_all(frame)?;
            }
        }
        Ok(out)
    }

    /// Encodes as `RMXR` v1 wrapped in a single outer `zstd` stream (legacy format).
    pub fn to_v1_zstd(&self, level: i32) -> Result<Vec<u8>, FormatError> {
        let raw = self.to_bytes()?;
        Ok(zstd::bulk::compress(&raw, level)?)
    }

    /// Encodes the bundle in `RMXR` v2 (default) or `RMXR` v1 depending on `format_version`.
    pub fn to_zstd_with_version(
        &self,
        level: i32,
        format_version: u16,
    ) -> Result<Vec<u8>, FormatError> {
        match format_version {
            1 => self.to_v1_zstd(level),
            FORMAT_VERSION_V2 => self.to_v2_bytes(level),
            other => Err(FormatError::UnsupportedVersion(u32::from(other))),
        }
    }

    /// Encodes the bundle as `RMXR` v2 (per-dataset TOC + independent `zstd` frames).
    pub fn to_zstd(&self, level: i32) -> Result<Vec<u8>, FormatError> {
        self.to_v2_bytes(level)
    }

    pub fn to_zstd_max(&self) -> Result<Vec<u8>, FormatError> {
        self.to_zstd(19)
    }

    /// Decodes either an `RMXR` v2 pack or a legacy outer-zstd `RMXR` v1 pack.
    pub fn from_zstd(bytes: &[u8]) -> Result<Self, FormatError> {
        if bytes.starts_with(&MAGIC) {
            return Self::from_bytes(bytes);
        }
        let raw = zstd::stream::decode_all(bytes)?;
        Self::from_bytes(&raw)
    }
}

fn decompress_frame(frame: &[u8]) -> Result<Vec<u8>, FormatError> {
    if let Ok(Some(size)) = zstd::zstd_safe::get_frame_content_size(frame) {
        if size <= 256 * 1024 * 1024 {
            return Ok(zstd::bulk::decompress(frame, size as usize)?);
        }
    }
    Ok(zstd::stream::decode_all(frame)?)
}

struct SliceReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> SliceReader<'a> {
    #[inline]
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    #[inline]
    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], FormatError> {
        let end = self.pos.checked_add(len).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "slice read overflow")
        })?;
        let slice = self.buf.get(self.pos..end).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "unexpected EOF in RMXR")
        })?;
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    fn skip(&mut self, len: usize) -> Result<(), FormatError> {
        let _ = self.read_bytes(len)?;
        Ok(())
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8, FormatError> {
        let b = self.buf.get(self.pos).copied().ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "unexpected EOF in RMXR")
        })?;
        self.pos += 1;
        Ok(b)
    }

    #[inline]
    fn read_array<const N: usize>(&mut self) -> Result<[u8; N], FormatError> {
        let slice = self.read_bytes(N)?;
        let mut out = [0u8; N];
        out.copy_from_slice(slice);
        Ok(out)
    }

    #[inline]
    fn read_u16_le(&mut self) -> Result<u16, FormatError> {
        Ok(u16::from_le_bytes(self.read_array::<2>()?))
    }

    #[inline]
    fn read_u32_le(&mut self) -> Result<u32, FormatError> {
        Ok(u32::from_le_bytes(self.read_array::<4>()?))
    }

    #[inline]
    fn read_u64_le(&mut self) -> Result<u64, FormatError> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    #[inline]
    fn read_var_u64(&mut self) -> Result<u64, FormatError> {
        let mut out = 0u64;
        let mut shift = 0u32;
        loop {
            let byte = self.read_u8()?;
            if shift >= 64 || (shift == 63 && byte > 1) {
                return Err(FormatError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "varint overflow",
                )));
            }
            out |= ((byte & 0x7f) as u64) << shift;
            if (byte & 0x80) == 0 {
                return Ok(out);
            }
            shift += 7;
        }
    }

    #[inline]
    fn read_str(&mut self) -> Result<String, FormatError> {
        let len = self.read_var_u64()? as usize;
        let bytes = self.read_bytes(len)?;
        Ok(String::from_utf8(bytes.to_vec())?)
    }
}

#[inline]
fn var_u64_len(mut v: u64) -> usize {
    let mut len = 1usize;
    while v >= 0x80 {
        v >>= 7;
        len += 1;
    }
    len
}

#[inline]
pub fn validate_quant_scale(quant_scale: f64) -> Result<(), FormatError> {
    if !quant_scale.is_finite() || quant_scale <= 0.0 {
        return Err(FormatError::InvalidScale(quant_scale));
    }
    Ok(())
}

#[inline]
pub fn quantize_coord(deg: f64, quant_scale: f64) -> Result<i32, FormatError> {
    if !deg.is_finite() {
        return Err(FormatError::InvalidRing(format!(
            "non-finite coordinate: {deg}"
        )));
    }
    let scaled = (deg * quant_scale).round();
    if scaled < (i32::MIN as f64) || scaled > (i32::MAX as f64) {
        return Err(FormatError::InvalidRing(format!(
            "coordinate {deg} overflows i32 at scale {quant_scale}"
        )));
    }
    Ok(scaled as i32)
}

#[inline]
pub fn dequantize_coord(q: i32, quant_scale: f64) -> f64 {
    (q as f64) / quant_scale
}

/// Detects antimeridian crossing and polar enclosure flags (`PART_FLAG_*`) for a polygon part.
pub fn detect_part_flags(rings: &[QuantizedRing], quant_scale: f64) -> u8 {
    let Some(ext) = rings.iter().find(|r| !r.is_hole).or_else(|| rings.first()) else {
        return 0;
    };

    let inv_scale = 1.0 / quant_scale;
    let min_lon = (ext.bbox_q[0] as f64) * inv_scale;
    let min_lat = (ext.bbox_q[1] as f64) * inv_scale;
    let max_lon = (ext.bbox_q[2] as f64) * inv_scale;
    let max_lat = (ext.bbox_q[3] as f64) * inv_scale;

    let mut flags = 0u8;
    let lon_span = max_lon - min_lon;

    let mut x = ext.origin_lon_q as i64;
    let mut y = ext.origin_lat_q as i64;
    let mut lat_sum = (y as f64) * inv_scale;
    let mut unwrapped_lon_sweep = 0.0_f64;
    let mut has_lon_jump = false;

    for (&dx, &dy) in ext.delta_lons.iter().zip(ext.delta_lats.iter()) {
        let dlon = (dx as f64) * inv_scale;
        if dlon.abs() > 180.0 {
            has_lon_jump = true;
        }
        // Unwrap step to [-180, 180] to measure total polar winding around the globe.
        let mut step = dlon;
        if step > 180.0 {
            step -= 360.0;
        } else if step < -180.0 {
            step += 360.0;
        }
        unwrapped_lon_sweep += step;
        x += dx as i64;
        y += dy as i64;
        lat_sum += (y as f64) * inv_scale;
        let _ = x;
    }

    if has_lon_jump
        || min_lon < -180.0
        || max_lon > 180.0
        || (min_lon <= -179.999 && max_lon >= 179.999)
    {
        flags |= PART_FLAG_ANTIMERIDIAN;
    }

    let n_pts = (1 + ext.delta_lats.len()) as f64;
    let mean_lat = lat_sum / n_pts;

    let wraps_pole_by_sweep = unwrapped_lon_sweep.abs() > 180.0;
    if (lon_span >= 359.0 && max_lat >= 89.0) || (wraps_pole_by_sweep && mean_lat > 0.0) {
        flags |= PART_FLAG_POLE_NORTH;
    }
    if (lon_span >= 359.0 && min_lat <= -89.0) || (wraps_pole_by_sweep && mean_lat < 0.0) {
        flags |= PART_FLAG_POLE_SOUTH;
    }

    flags
}

#[inline]
fn zigzag_enc(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

#[inline]
fn zigzag_dec(v: u64) -> i64 {
    ((v >> 1) as i64) ^ (-((v & 1) as i64))
}

#[inline]
fn write_var_u64<W: Write>(w: &mut W, mut v: u64) -> Result<(), std::io::Error> {
    let mut buf = [0u8; 10];
    let mut idx = 0usize;
    while v >= 0x80 {
        buf[idx] = ((v as u8) & 0x7f) | 0x80;
        idx += 1;
        v >>= 7;
    }
    buf[idx] = v as u8;
    w.write_all(&buf[..=idx])
}

fn write_str<W: Write>(w: &mut W, s: &str) -> Result<(), std::io::Error> {
    write_var_u64(w, s.len() as u64)?;
    w.write_all(s.as_bytes())
}
