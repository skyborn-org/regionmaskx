//! Pure-Rust geometry ingestion into `regionmaskx_core::RegionArena`:
//! `__geo_interface__`, WKB, GeoJSON, Shapefile, `RMXR` datasets, subset, and union.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use geojson::{Feature, GeoJson, GeometryValue, JsonObject};
use numpy::{PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyByteArray, PyBytes, PyDict, PySequence};
use regionmaskx_core::geometry::{
    compute_bbox, gcj02_to_wgs84_in_place, repair_polygon_part, ring_signed_area,
};
use regionmaskx_core::{BBox, PoleMode, PolygonPart, RegionArena, RegionRecord, RingMeta};
use regionmaskx_defc::{
    EncodedDataset, FormatError, PART_FLAG_ANTIMERIDIAN, PART_FLAG_POLE_NORTH, PART_FLAG_POLE_SOUTH,
};
use shapefile::{PolygonRing, Shape};

/// Extra stringified metadata columns preserved alongside region geometries.
pub type MetadataColumns = HashMap<String, Vec<Option<String>>>;

/// In-progress polygon part before packing into `RegionArena`.
pub struct RawPart {
    /// Rings in this part: `(lons, lats, is_hole)`. First ring is exterior.
    pub rings: Vec<(Vec<f64>, Vec<f64>, bool)>,
    pub explicit_pole: Option<PoleMode>,
    pub explicit_antimeridian: Option<bool>,
}

/// Computes polygon centroid `(lon, lat)` from its exterior ring, falling back to bbox center.
fn ring_centroid(lons: &[f64], lats: &[f64], bbox: BBox) -> (f64, f64) {
    let n = lons.len();
    if n < 3 {
        return (
            0.5 * (bbox.min_lon + bbox.max_lon),
            0.5 * (bbox.min_lat + bbox.max_lat),
        );
    }
    let mut area2 = 0.0_f64;
    let mut cx = 0.0_f64;
    let mut cy = 0.0_f64;
    for i in 0..n {
        let j = (i + 1) % n;
        let cross = lons[i] * lats[j] - lons[j] * lats[i];
        area2 += cross;
        cx += (lons[i] + lons[j]) * cross;
        cy += (lats[i] + lats[j]) * cross;
    }
    if area2.abs() < 1e-12 {
        (
            0.5 * (bbox.min_lon + bbox.max_lon),
            0.5 * (bbox.min_lat + bbox.max_lat),
        )
    } else {
        let factor = 1.0 / (3.0 * area2);
        (cx * factor, cy * factor)
    }
}

fn ensure_closed_ring(lons: &mut Vec<f64>, lats: &mut Vec<f64>) {
    if lons.len() >= 3 && (lons[0] != lons[lons.len() - 1] || lats[0] != lats[lats.len() - 1]) {
        lons.push(lons[0]);
        lats.push(lats[0]);
    }
}

fn apply_gcj02_transform(lons: &mut [f64], lats: &mut [f64]) -> Result<(), String> {
    gcj02_to_wgs84_in_place(lons, lats).map_err(|e| e.to_string())
}

fn infer_antimeridian(lons: &[f64]) -> bool {
    for w in lons.windows(2) {
        if (w[1] - w[0]).abs() > 180.0 {
            return true;
        }
    }
    false
}

fn infer_pole_from_ring(lons: &[f64], lats: &[f64], bbox: BBox) -> PoleMode {
    let span = bbox.max_lon - bbox.min_lon;
    if span < 300.0 || lons.len() < 4 {
        return PoleMode::None;
    }
    let has_north = bbox.max_lat >= 89.5;
    let has_south = bbox.min_lat <= -89.5;
    // If ring spans nearly full 360° and reaches a pole, verify winding/pole contact.
    let mut unwrapped_sum = 0.0_f64;
    for w in lons.windows(2) {
        let mut d = w[1] - w[0];
        if d > 180.0 {
            d -= 360.0;
        } else if d < -180.0 {
            d += 360.0;
        }
        unwrapped_sum += d;
    }
    let _ = lats;
    if unwrapped_sum.abs() > 300.0 {
        match (has_north, has_south) {
            (true, true) => PoleMode::Both,
            (true, false) => PoleMode::North,
            (false, true) => PoleMode::South,
            (false, false) => PoleMode::None,
        }
    } else {
        PoleMode::None
    }
}

fn union_bbox(a: Option<BBox>, b: BBox) -> BBox {
    match a {
        None => b,
        Some(prev) => BBox::new(
            prev.min_lon.min(b.min_lon),
            prev.min_lat.min(b.min_lat),
            prev.max_lon.max(b.max_lon),
            prev.max_lat.max(b.max_lat),
        ),
    }
}

/// Appends one logical region (with one or more `RawPart`s) into `arena`,
/// automatically repairing messy real-world ring topology unless disabled for pre-validated archives.
pub fn push_region_parts(
    arena: &mut RegionArena,
    number: i32,
    name: String,
    abbrev: String,
    iso_a3: Option<String>,
    parts: Vec<RawPart>,
    convert_gcj02: bool,
) -> Result<(), String> {
    push_region_parts_inner(
        arena,
        number,
        name,
        abbrev,
        iso_a3,
        parts,
        convert_gcj02,
        true,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal region arena builder takes flat metadata fields, parts, and coordinate/topology flags"
)]
fn push_region_parts_inner(
    arena: &mut RegionArena,
    number: i32,
    name: String,
    abbrev: String,
    iso_a3: Option<String>,
    mut parts: Vec<RawPart>,
    convert_gcj02: bool,
    repair_topology: bool,
) -> Result<(), String> {
    let region_idx = arena.regions.len() as u32;
    let part_start = arena.parts.len() as u32;
    let mut region_bbox: Option<BBox> = None;
    let mut best_area = -1.0_f64;
    let mut centroid = (0.0_f64, 0.0_f64);

    if repair_topology {
        for part in &mut parts {
            if part.rings.is_empty() {
                continue;
            }
            for (lons, lats, _) in &mut part.rings {
                if lons.len() != lats.len() {
                    return Err(format!(
                        "ring coordinate length mismatch: {} != {}",
                        lons.len(),
                        lats.len()
                    ));
                }
                if convert_gcj02 {
                    apply_gcj02_transform(lons, lats)?;
                }
            }
            let valid_rings: Vec<&(Vec<f64>, Vec<f64>, bool)> = part
                .rings
                .iter()
                .filter(|(lons, _, _)| lons.len() >= 3)
                .collect();
            let Some(ext) = valid_rings.first() else {
                continue;
            };
            let hole_slices: Vec<(&[f64], &[f64])> = valid_rings[1..]
                .iter()
                .map(|(hx, hy, _)| (hx.as_slice(), hy.as_slice()))
                .collect();
            let repaired_parts = repair_polygon_part(&ext.0, &ext.1, &hole_slices);
            let single_split = repaired_parts.len() == 1;

            for rpart in repaired_parts {
                let ring_start = arena.rings.len() as u32;
                let mut part_bbox: Option<BBox> = None;
                let mut part_antimeridian = if single_split {
                    part.explicit_antimeridian.unwrap_or(false)
                } else {
                    false
                };
                let mut part_pole = if single_split {
                    part.explicit_pole.unwrap_or(PoleMode::None)
                } else {
                    PoleMode::None
                };

                let mut push_ring = |mut lons: Vec<f64>,
                                     mut lats: Vec<f64>,
                                     is_hole: bool,
                                     ring_i: usize|
                 -> Result<(), String> {
                    ensure_closed_ring(&mut lons, &mut lats);
                    let rbox = compute_bbox(&lons, &lats)
                        .ok_or_else(|| "empty ring after validation".to_string())?;
                    let is_projected = rbox.min_lon < -360.001
                        || rbox.max_lon > 360.001
                        || rbox.min_lat < -90.001
                        || rbox.max_lat > 90.001;
                    if is_projected {
                        part_antimeridian = false;
                        part_pole = PoleMode::None;
                    } else {
                        if !(single_split && part.explicit_antimeridian.is_some())
                            && infer_antimeridian(&lons)
                        {
                            part_antimeridian = true;
                        }
                        if ring_i == 0 && !(single_split && part.explicit_pole.is_some()) {
                            part_pole = infer_pole_from_ring(&lons, &lats, rbox);
                        }
                    }
                    if ring_i == 0 && !is_hole {
                        let area = ring_signed_area(&lons, &lats).abs();
                        if area > best_area {
                            best_area = area;
                            centroid = ring_centroid(&lons, &lats, rbox);
                        }
                    }
                    part_bbox = Some(union_bbox(part_bbox, rbox));
                    let vertex_start = arena.lons.len() as u32;
                    let vertex_len = lons.len() as u32;
                    arena.lons.extend_from_slice(&lons);
                    arena.lats.extend_from_slice(&lats);
                    arena.rings.push(RingMeta {
                        vertex_start,
                        vertex_len,
                        is_hole,
                        bbox: rbox,
                    });
                    Ok(())
                };

                push_ring(rpart.exterior.0, rpart.exterior.1, false, 0)?;
                for (h_idx, (hx, hy)) in rpart.holes.into_iter().enumerate() {
                    push_ring(hx, hy, true, h_idx + 1)?;
                }

                let ring_count = (arena.rings.len() as u32) - ring_start;
                if ring_count == 0 {
                    continue;
                }
                let pbox = part_bbox.unwrap_or(BBox::new(0.0, 0.0, 0.0, 0.0));
                region_bbox = Some(union_bbox(region_bbox, pbox));
                arena.parts.push(PolygonPart {
                    region_idx,
                    ring_start,
                    ring_count,
                    bbox: pbox,
                    pole_mode: part_pole,
                    crosses_antimeridian: part_antimeridian,
                });
            }
        }
    } else {
        for part in &mut parts {
            if part.rings.is_empty() {
                continue;
            }
            let ring_start = arena.rings.len() as u32;
            let mut part_bbox: Option<BBox> = None;
            let mut part_antimeridian = part.explicit_antimeridian.unwrap_or(false);
            let mut part_pole = part.explicit_pole.unwrap_or(PoleMode::None);

            for (ring_i, (lons, lats, is_hole)) in part.rings.iter_mut().enumerate() {
                if lons.len() != lats.len() {
                    return Err(format!(
                        "ring coordinate length mismatch: {} != {}",
                        lons.len(),
                        lats.len()
                    ));
                }
                if lons.len() < 3 {
                    continue;
                }
                if convert_gcj02 {
                    apply_gcj02_transform(lons, lats)?;
                }
                ensure_closed_ring(lons, lats);

                let rbox = compute_bbox(lons, lats)
                    .ok_or_else(|| "empty ring after validation".to_string())?;
                let is_projected = rbox.min_lon < -360.001
                    || rbox.max_lon > 360.001
                    || rbox.min_lat < -90.001
                    || rbox.max_lat > 90.001;
                if is_projected {
                    part_antimeridian = false;
                    part_pole = PoleMode::None;
                } else {
                    if part.explicit_antimeridian.is_none() && infer_antimeridian(lons) {
                        part_antimeridian = true;
                    }
                    if ring_i == 0 && part.explicit_pole.is_none() {
                        part_pole = infer_pole_from_ring(lons, lats, rbox);
                    }
                }
                if ring_i == 0 && !*is_hole {
                    let area = ring_signed_area(lons, lats).abs();
                    if area > best_area {
                        best_area = area;
                        centroid = ring_centroid(lons, lats, rbox);
                    }
                }
                part_bbox = Some(union_bbox(part_bbox, rbox));

                let vertex_start = arena.lons.len() as u32;
                let vertex_len = lons.len() as u32;
                arena.lons.extend_from_slice(lons);
                arena.lats.extend_from_slice(lats);
                arena.rings.push(RingMeta {
                    vertex_start,
                    vertex_len,
                    is_hole: *is_hole,
                    bbox: rbox,
                });
            }

            let ring_count = (arena.rings.len() as u32) - ring_start;
            if ring_count == 0 {
                continue;
            }
            let pbox = part_bbox.unwrap_or(BBox::new(0.0, 0.0, 0.0, 0.0));
            region_bbox = Some(union_bbox(region_bbox, pbox));
            arena.parts.push(PolygonPart {
                region_idx,
                ring_start,
                ring_count,
                bbox: pbox,
                pole_mode: part_pole,
                crosses_antimeridian: part_antimeridian,
            });
        }
    }

    let part_count = (arena.parts.len() as u32) - part_start;
    let final_bbox = region_bbox.unwrap_or(BBox::new(0.0, 0.0, 0.0, 0.0));
    if best_area < 0.0 {
        centroid = (
            0.5 * (final_bbox.min_lon + final_bbox.max_lon),
            0.5 * (final_bbox.min_lat + final_bbox.max_lat),
        );
    }

    arena.regions.push(RegionRecord {
        number,
        name,
        abbrev,
        iso_a3,
        part_start,
        part_count,
        bbox: final_bbox,
        centroid_lon: centroid.0,
        centroid_lat: centroid.1,
    });
    Ok(())
}

/// Decodes an `EncodedDataset` from `RMXR` v1 into a `RegionArena`.
pub fn arena_from_encoded_dataset(ds: &EncodedDataset) -> Result<RegionArena, String> {
    let mut arena = RegionArena::new();
    let inv_scale = if ds.header.quant_scale > 0.0 {
        1.0 / ds.header.quant_scale
    } else {
        return Err("invalid zero quant_scale in RMXR dataset".to_string());
    };

    for r in &ds.regions {
        let p_start = r.part_start as usize;
        let p_end = p_start.saturating_add(r.part_count as usize);
        let part_slice = ds
            .parts
            .get(p_start..p_end)
            .ok_or_else(|| format!("out-of-bounds part slice for region `{}`", r.name))?;

        let mut raw_parts = Vec::with_capacity(part_slice.len());
        for p in part_slice {
            let rg_start = p.ring_start as usize;
            let rg_end = rg_start.saturating_add(p.ring_count as usize);
            let ring_slice = ds
                .rings
                .get(rg_start..rg_end)
                .ok_or_else(|| format!("out-of-bounds ring slice for region `{}`", r.name))?;

            let mut decoded_rings = Vec::with_capacity(ring_slice.len());
            for ring in ring_slice {
                let n = 1 + ring.delta_lons.len();
                let mut lons = Vec::with_capacity(n + 1);
                let mut lats = Vec::with_capacity(n + 1);
                let mut qx = ring.origin_lon_q as i64;
                let mut qy = ring.origin_lat_q as i64;
                lons.push(qx as f64 * inv_scale);
                lats.push(qy as f64 * inv_scale);
                for (&dx, &dy) in ring.delta_lons.iter().zip(ring.delta_lats.iter()) {
                    qx += dx as i64;
                    qy += dy as i64;
                    lons.push(qx as f64 * inv_scale);
                    lats.push(qy as f64 * inv_scale);
                }
                decoded_rings.push((lons, lats, ring.is_hole));
            }

            let north = (p.flags & PART_FLAG_POLE_NORTH) != 0;
            let south = (p.flags & PART_FLAG_POLE_SOUTH) != 0;
            let pole_mode = match (north, south) {
                (true, true) => PoleMode::Both,
                (true, false) => PoleMode::North,
                (false, true) => PoleMode::South,
                (false, false) => PoleMode::None,
            };
            raw_parts.push(RawPart {
                rings: decoded_rings,
                explicit_pole: Some(pole_mode),
                explicit_antimeridian: Some((p.flags & PART_FLAG_ANTIMERIDIAN) != 0),
            });
        }

        push_region_parts_inner(
            &mut arena,
            r.number,
            r.name.clone(),
            r.abbrev.clone(),
            r.iso_a3.clone(),
            raw_parts,
            false,
            false,
        )?;
        // Preserve canonical quantized centroid from RMXR header if present.
        if let Some(rec) = arena.regions.last_mut() {
            if r.centroid_q != [0, 0] || (r.bbox_q[0] <= 0 && r.bbox_q[2] >= 0) {
                rec.centroid_lon = r.centroid_q[0] as f64 * inv_scale;
                rec.centroid_lat = r.centroid_q[1] as f64 * inv_scale;
            }
        }
    }
    Ok(arena)
}

/// Builds a subset `RegionArena` preserving region order in `indices`.
pub fn arena_subset(src: &RegionArena, indices: &[usize]) -> Result<RegionArena, String> {
    let mut out = RegionArena::new();
    for &idx in indices {
        let rec = src
            .regions
            .get(idx)
            .ok_or_else(|| format!("region index {idx} out of range"))?;
        let p_start = rec.part_start as usize;
        let p_end = p_start + rec.part_count as usize;
        let mut raw_parts = Vec::with_capacity(rec.part_count as usize);
        for p in &src.parts[p_start..p_end] {
            let rg_start = p.ring_start as usize;
            let rg_end = rg_start + p.ring_count as usize;
            let mut rings = Vec::with_capacity(p.ring_count as usize);
            for rg_idx in rg_start..rg_end {
                let meta = &src.rings[rg_idx];
                let (lons, lats) = src
                    .ring_coords(rg_idx)
                    .ok_or_else(|| "corrupt ring span in RegionArena".to_string())?;
                rings.push((lons.to_vec(), lats.to_vec(), meta.is_hole));
            }
            raw_parts.push(RawPart {
                rings,
                explicit_pole: Some(p.pole_mode),
                explicit_antimeridian: Some(p.crosses_antimeridian),
            });
        }
        push_region_parts_inner(
            &mut out,
            rec.number,
            rec.name.clone(),
            rec.abbrev.clone(),
            rec.iso_a3.clone(),
            raw_parts,
            false,
            false,
        )?;
        if let Some(dst_rec) = out.regions.last_mut() {
            dst_rec.centroid_lon = rec.centroid_lon;
            dst_rec.centroid_lat = rec.centroid_lat;
        }
    }
    Ok(out)
}

/// Combines two `RegionArena`s into a single `RegionArena` (preserving all regions).
pub fn arena_union(
    a: &RegionArena,
    b: &RegionArena,
    numbers: &[i32],
) -> Result<RegionArena, String> {
    let total = a.len() + b.len();
    if numbers.len() != total {
        return Err(format!(
            "numbers length {} does not match combined region count {}",
            numbers.len(),
            total
        ));
    }
    let mut out = RegionArena::new();
    let mut cursor = 0usize;
    for src in [a, b] {
        for idx in 0..src.len() {
            let rec = &src.regions[idx];
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            let mut raw_parts = Vec::with_capacity(rec.part_count as usize);
            for p in &src.parts[p_start..p_end] {
                let rg_start = p.ring_start as usize;
                let rg_end = rg_start + p.ring_count as usize;
                let mut rings = Vec::with_capacity(p.ring_count as usize);
                for rg_idx in rg_start..rg_end {
                    let meta = &src.rings[rg_idx];
                    let (lons, lats) = src
                        .ring_coords(rg_idx)
                        .ok_or_else(|| "corrupt ring span in RegionArena".to_string())?;
                    rings.push((lons.to_vec(), lats.to_vec(), meta.is_hole));
                }
                raw_parts.push(RawPart {
                    rings,
                    explicit_pole: Some(p.pole_mode),
                    explicit_antimeridian: Some(p.crosses_antimeridian),
                });
            }
            push_region_parts_inner(
                &mut out,
                numbers[cursor],
                rec.name.clone(),
                rec.abbrev.clone(),
                rec.iso_a3.clone(),
                raw_parts,
                false,
                false,
            )?;
            if let Some(dst_rec) = out.regions.last_mut() {
                dst_rec.centroid_lon = rec.centroid_lon;
                dst_rec.centroid_lat = rec.centroid_lat;
            }
            cursor += 1;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Pure-Rust WKB parser (delegated to `regionmaskx-defc`)
// ---------------------------------------------------------------------------

fn format_wkb_error(err: FormatError) -> String {
    match err {
        FormatError::InvalidRing(msg) => msg,
        other => other.to_string(),
    }
}

pub fn parse_wkb_parts(bytes: &[u8]) -> Result<Vec<RawPart>, String> {
    let defc_parts = regionmaskx_defc::parse_wkb_parts(bytes).map_err(format_wkb_error)?;
    let mut parts = Vec::with_capacity(defc_parts.len());
    for part in defc_parts {
        let mut rings = Vec::with_capacity(1 + part.holes.len());
        rings.push((part.exterior.lons, part.exterior.lats, false));
        for hole in part.holes {
            rings.push((hole.lons, hole.lats, true));
        }
        parts.push(RawPart {
            rings,
            explicit_pole: None,
            explicit_antimeridian: None,
        });
    }
    Ok(parts)
}

pub fn arena_from_wkb_list(
    wkb_list: &[&[u8]],
    numbers: &[i32],
    names: &[String],
    abbrevs: &[String],
    iso_a3s: &[Option<String>],
    convert_gcj02: bool,
) -> Result<RegionArena, String> {
    let mut arena = RegionArena::new();
    for i in 0..wkb_list.len() {
        let parts = parse_wkb_parts(wkb_list[i])?;
        push_region_parts(
            &mut arena,
            numbers[i],
            names[i].clone(),
            abbrevs[i].clone(),
            iso_a3s[i].clone(),
            parts,
            convert_gcj02,
        )?;
    }
    Ok(arena)
}

// ---------------------------------------------------------------------------
// Python `__geo_interface__` / ndarray / WKB mixed ingestion
// ---------------------------------------------------------------------------

fn extract_ring_coords(obj: &Bound<'_, PyAny>) -> PyResult<(Vec<f64>, Vec<f64>)> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let shape = arr.shape();
        if shape[1] < 2 {
            return Err(PyValueError::new_err(
                "ring coordinate array must have shape (N, >=2)",
            ));
        }
        let n = shape[0];
        let mut lons = Vec::with_capacity(n);
        let mut lats = Vec::with_capacity(n);
        let view = arr.as_array();
        for row in 0..n {
            lons.push(view[[row, 0]]);
            lats.push(view[[row, 1]]);
        }
        return Ok((lons, lats));
    }

    let seq = obj.cast::<PySequence>()?;
    let n = seq.len()?;
    let mut lons = Vec::with_capacity(n);
    let mut lats = Vec::with_capacity(n);
    for idx in 0..n {
        let pt = seq.get_item(idx)?;
        let pt_seq = pt.cast::<PySequence>()?;
        if pt_seq.len()? < 2 {
            return Err(PyValueError::new_err(
                "coordinate point must have at least 2 elements (lon, lat)",
            ));
        }
        lons.push(pt_seq.get_item(0)?.extract::<f64>()?);
        lats.push(pt_seq.get_item(1)?.extract::<f64>()?);
    }
    Ok((lons, lats))
}

fn parse_geo_interface_dict(dict: &Bound<'_, PyDict>, out: &mut Vec<RawPart>) -> PyResult<()> {
    let gtype: String = dict
        .get_item("type")?
        .ok_or_else(|| PyValueError::new_err("__geo_interface__ missing 'type'"))?
        .extract()?;

    match gtype.as_str() {
        "Polygon" => {
            let coords = dict
                .get_item("coordinates")?
                .ok_or_else(|| PyValueError::new_err("Polygon missing 'coordinates'"))?;
            let rings_seq = coords.cast::<PySequence>()?;
            let n_rings = rings_seq.len()?;
            let mut rings = Vec::with_capacity(n_rings);
            for i in 0..n_rings {
                let (lons, lats) = extract_ring_coords(&rings_seq.get_item(i)?)?;
                rings.push((lons, lats, i > 0));
            }
            out.push(RawPart {
                rings,
                explicit_pole: None,
                explicit_antimeridian: None,
            });
        }
        "MultiPolygon" => {
            let coords = dict
                .get_item("coordinates")?
                .ok_or_else(|| PyValueError::new_err("MultiPolygon missing 'coordinates'"))?;
            let polys_seq = coords.cast::<PySequence>()?;
            for p_idx in 0..polys_seq.len()? {
                let poly_item = polys_seq.get_item(p_idx)?;
                let rings_seq = poly_item.cast::<PySequence>()?;
                let n_rings = rings_seq.len()?;
                let mut rings = Vec::with_capacity(n_rings);
                for r_idx in 0..n_rings {
                    let (lons, lats) = extract_ring_coords(&rings_seq.get_item(r_idx)?)?;
                    rings.push((lons, lats, r_idx > 0));
                }
                out.push(RawPart {
                    rings,
                    explicit_pole: None,
                    explicit_antimeridian: None,
                });
            }
        }
        "GeometryCollection" => {
            let geoms = dict
                .get_item("geometries")?
                .ok_or_else(|| PyValueError::new_err("GeometryCollection missing 'geometries'"))?;
            let geoms_seq = geoms.cast::<PySequence>()?;
            for i in 0..geoms_seq.len()? {
                let item = geoms_seq.get_item(i)?;
                let sub_dict = item.cast::<PyDict>()?;
                parse_geo_interface_dict(sub_dict, out)?;
            }
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported geometry type '{other}' (expected Polygon, MultiPolygon, or GeometryCollection)"
            )));
        }
    }
    Ok(())
}

fn parse_py_geometry(item: &Bound<'_, PyAny>) -> PyResult<Vec<RawPart>> {
    if let Ok(b) = item.cast::<PyBytes>() {
        return parse_wkb_parts(b.as_bytes()).map_err(PyValueError::new_err);
    }
    if let Ok(ba) = item.cast::<PyByteArray>() {
        // SAFETY: GIL is held while reading bytearray slice without re-entering Python.
        let slice = unsafe { ba.as_bytes() };
        return parse_wkb_parts(slice).map_err(PyValueError::new_err);
    }
    if let Ok(dict) = item.cast::<PyDict>() {
        let mut parts = Vec::new();
        parse_geo_interface_dict(dict, &mut parts)?;
        return Ok(parts);
    }
    if item.hasattr("__geo_interface__")? {
        let gi = item.getattr("__geo_interface__")?;
        let dict = gi.cast::<PyDict>()?;
        let mut parts = Vec::new();
        parse_geo_interface_dict(dict, &mut parts)?;
        return Ok(parts);
    }
    // Fallback: coordinate array (N, 2) or sequence of [lon, lat] pairs -> single Polygon
    let (lons, lats) = extract_ring_coords(item)?;
    Ok(vec![RawPart {
        rings: vec![(lons, lats, false)],
        explicit_pole: None,
        explicit_antimeridian: None,
    }])
}

pub fn arena_from_py_geometries(
    geoms: &Bound<'_, PyAny>,
    numbers: &[i32],
    names: &[String],
    abbrevs: &[String],
    iso_a3s: &[Option<String>],
    convert_gcj02: bool,
) -> PyResult<RegionArena> {
    let seq = geoms.cast::<PySequence>()?.len()?;
    if seq != numbers.len() {
        return Err(PyValueError::new_err(format!(
            "geometry count ({seq}) != numbers count ({})",
            numbers.len()
        )));
    }
    let py_seq = geoms.cast::<PySequence>()?;
    let mut arena = RegionArena::new();
    for i in 0..seq {
        let item = py_seq.get_item(i)?;
        let parts = parse_py_geometry(&item)?;
        push_region_parts(
            &mut arena,
            numbers[i],
            names[i].clone(),
            abbrevs[i].clone(),
            iso_a3s[i].clone(),
            parts,
            convert_gcj02,
        )
        .map_err(PyValueError::new_err)?;
    }
    Ok(arena)
}

// ---------------------------------------------------------------------------
// Pure-Rust GeoJSON & Shapefile ingestion
// ---------------------------------------------------------------------------

fn geojson_ring_to_vecs(ring: &[geojson::Position]) -> (Vec<f64>, Vec<f64>) {
    let mut lons = Vec::with_capacity(ring.len());
    let mut lats = Vec::with_capacity(ring.len());
    for pt in ring {
        if pt.len() >= 2 {
            lons.push(pt[0]);
            lats.push(pt[1]);
        }
    }
    (lons, lats)
}

fn geojson_geometry_to_parts(val: &GeometryValue, out: &mut Vec<RawPart>) -> Result<(), String> {
    match val {
        GeometryValue::Polygon { coordinates } => {
            let mut rings = Vec::with_capacity(coordinates.len());
            for (i, ring) in coordinates.iter().enumerate() {
                let (lons, lats) = geojson_ring_to_vecs(ring);
                rings.push((lons, lats, i > 0));
            }
            out.push(RawPart {
                rings,
                explicit_pole: None,
                explicit_antimeridian: None,
            });
        }
        GeometryValue::MultiPolygon { coordinates } => {
            for poly in coordinates {
                let mut rings = Vec::with_capacity(poly.len());
                for (i, ring) in poly.iter().enumerate() {
                    let (lons, lats) = geojson_ring_to_vecs(ring);
                    rings.push((lons, lats, i > 0));
                }
                out.push(RawPart {
                    rings,
                    explicit_pole: None,
                    explicit_antimeridian: None,
                });
            }
        }
        GeometryValue::GeometryCollection { geometries } => {
            for g in geometries {
                geojson_geometry_to_parts(&g.value, out)?;
            }
        }
        other => {
            return Err(format!(
                "unsupported GeoJSON geometry type `{}`",
                other.type_name()
            ));
        }
    }
    Ok(())
}

fn json_val_to_string(v: &serde_json::Value) -> Option<String> {
    match v {
        serde_json::Value::Null => None,
        serde_json::Value::String(s) => Some(s.clone()),
        serde_json::Value::Number(n) => Some(n.to_string()),
        serde_json::Value::Bool(b) => Some(b.to_string()),
        other => Some(other.to_string()),
    }
}

fn json_val_to_i32(v: &serde_json::Value) -> Option<i32> {
    match v {
        serde_json::Value::Number(n) => {
            n.as_i64().and_then(|x| i32::try_from(x).ok()).or_else(|| {
                n.as_f64().and_then(|f| {
                    if f.is_finite()
                        && f.fract() == 0.0
                        && f >= (i32::MIN as f64)
                        && f <= (i32::MAX as f64)
                    {
                        Some(f as i32)
                    } else {
                        None
                    }
                })
            })
        }
        serde_json::Value::String(s) => {
            let trimmed = s.trim();
            trimmed.parse::<i32>().ok().or_else(|| {
                trimmed.parse::<f64>().ok().and_then(|f| {
                    if f.is_finite()
                        && f.fract() == 0.0
                        && f >= (i32::MIN as f64)
                        && f <= (i32::MAX as f64)
                    {
                        Some(f as i32)
                    } else {
                        None
                    }
                })
            })
        }
        _ => None,
    }
}

fn pick_prop_str(props: Option<&JsonObject>, keys: &[&str]) -> Option<String> {
    let map = props?;
    for k in keys {
        if let Some(v) = map.get(*k) {
            if let Some(s) = json_val_to_string(v) {
                if !s.is_empty() {
                    return Some(s);
                }
            }
        }
    }
    None
}

fn pick_prop_i32(props: Option<&JsonObject>, key: Option<&str>) -> Option<i32> {
    let map = props?;
    if let Some(k) = key {
        return map.get(k).and_then(json_val_to_i32);
    }
    for k in [
        "number", "id", "adcode", "ADCODE", "code", "CODE", "OBJECTID", "FID",
    ] {
        if let Some(v) = map.get(k).and_then(json_val_to_i32) {
            return Some(v);
        }
    }
    None
}

/// Ensures unique `number` and `abbrev` keys when compiling packs with duplicate/missing codes.
pub fn disambiguate_arena_keys(arena: &mut RegionArena) {
    let mut used_numbers: HashSet<i32> = HashSet::with_capacity(arena.regions.len());
    let mut used_abbrevs: HashSet<String> = HashSet::with_capacity(arena.regions.len());
    let mut next_free = arena
        .regions
        .iter()
        .map(|r| r.number)
        .max()
        .unwrap_or(-1)
        .saturating_add(1);

    for (idx, rec) in arena.regions.iter_mut().enumerate() {
        if !used_numbers.insert(rec.number) {
            while used_numbers.contains(&next_free) {
                next_free = next_free.saturating_add(1);
            }
            rec.number = next_free;
            used_numbers.insert(next_free);
            next_free = next_free.saturating_add(1);
        }
        if !used_abbrevs.insert(rec.abbrev.clone()) {
            let mut cand = format!("{}_{}", rec.abbrev, rec.number);
            if !used_abbrevs.insert(cand.clone()) {
                cand = format!("{}_{}_{}", rec.abbrev, rec.number, idx);
                while !used_abbrevs.insert(cand.clone()) {
                    cand.push('_');
                }
            }
            rec.abbrev = cand;
        }
    }
}

/// Converts a `RegionArena` into `regionmaskx_defc::RawRegion` records (optionally applying GCJ-02 -> WGS-84).
pub fn arena_to_raw_regions(
    arena: &RegionArena,
    convert_gcj02: bool,
) -> Result<Vec<regionmaskx_defc::RawRegion>, String> {
    use regionmaskx_defc::{RawPolygonPart, RawRegion, RawRing};

    let mut out = Vec::with_capacity(arena.regions.len());
    for rec in &arena.regions {
        let p_start = rec.part_start as usize;
        let p_end = p_start + rec.part_count as usize;
        let mut raw_parts = Vec::with_capacity(rec.part_count as usize);
        for part in &arena.parts[p_start..p_end] {
            let rg_start = part.ring_start as usize;
            let rg_end = rg_start + part.ring_count as usize;
            if rg_start >= rg_end {
                continue;
            }
            let mut ext: Option<RawRing> = None;
            let mut holes = Vec::with_capacity(part.ring_count.saturating_sub(1) as usize);
            for (local_i, rg_idx) in (rg_start..rg_end).enumerate() {
                let meta = &arena.rings[rg_idx];
                let (lons_s, lats_s) = arena
                    .ring_coords(rg_idx)
                    .ok_or_else(|| "corrupt ring span in RegionArena".to_string())?;
                let mut lons = lons_s.to_vec();
                let mut lats = lats_s.to_vec();
                if convert_gcj02 {
                    apply_gcj02_transform(&mut lons, &mut lats)?;
                }
                ensure_closed_ring(&mut lons, &mut lats);
                let ring = RawRing {
                    lons,
                    lats,
                    is_hole: local_i > 0 || meta.is_hole,
                };
                if local_i == 0 && !meta.is_hole && ext.is_none() {
                    ext = Some(ring);
                } else {
                    holes.push(ring);
                }
            }
            if let Some(exterior) = ext {
                raw_parts.push(RawPolygonPart { exterior, holes });
            }
        }
        out.push(RawRegion {
            number: rec.number,
            name: rec.name.clone(),
            abbrev: rec.abbrev.clone(),
            iso_a3: rec.iso_a3.clone(),
            parts: raw_parts,
        });
    }
    Ok(out)
}

pub fn arena_from_geojson(
    geojson_str: &str,
    number_col: Option<&str>,
    name_col: Option<&str>,
    abbrev_col: Option<&str>,
    iso_col: Option<&str>,
    convert_gcj02: bool,
) -> Result<(RegionArena, MetadataColumns), String> {
    let parsed: GeoJson = geojson_str
        .parse()
        .map_err(|err: geojson::Error| format!("failed to parse GeoJSON: {err}"))?;

    let features: Vec<Feature> = match parsed {
        GeoJson::FeatureCollection(fc) => fc.features,
        GeoJson::Feature(f) => vec![f],
        GeoJson::Geometry(g) => vec![Feature {
            bbox: None,
            geometry: Some(g),
            id: None,
            properties: None,
            foreign_members: None,
        }],
    };

    let mut arena = RegionArena::new();
    let mut metadata: MetadataColumns = HashMap::new();
    let mut col_names: Vec<String> = Vec::new();

    for f in &features {
        if let Some(props) = &f.properties {
            for k in props.keys() {
                if !metadata.contains_key(k) {
                    metadata.insert(k.clone(), Vec::new());
                    col_names.push(k.clone());
                }
            }
        }
    }

    for (idx, f) in features.iter().enumerate() {
        let Some(geom) = &f.geometry else {
            continue;
        };
        let mut parts = Vec::new();
        geojson_geometry_to_parts(&geom.value, &mut parts)?;
        if parts.is_empty() {
            continue;
        }
        let props = f.properties.as_ref();
        let row_idx = arena.len();
        let number = pick_prop_i32(props, number_col).unwrap_or(row_idx as i32);
        let name = match name_col {
            Some(col) => pick_prop_str(props, &[col]),
            None => pick_prop_str(
                props,
                &[
                    "name",
                    "NAME",
                    "Name",
                    "ADMIN",
                    "region_name",
                    "省",
                    "市",
                    "县",
                    "区",
                ],
            ),
        }
        .unwrap_or_else(|| format!("Region{row_idx}"));
        let abbrev = match abbrev_col {
            Some(col) => pick_prop_str(props, &[col]),
            None => pick_prop_str(
                props,
                &["abbrev", "ABBREV", "abbr", "ABBR", "ISO_A3", "iso_a3"],
            ),
        }
        .unwrap_or_else(|| format!("r{number}"));
        let iso_a3 = match iso_col {
            Some(col) => pick_prop_str(props, &[col]),
            None => pick_prop_str(props, &["iso_a3", "ISO_A3", "ADM0_A3", "ISO3"]),
        };

        push_region_parts(
            &mut arena,
            number,
            name,
            abbrev,
            iso_a3,
            parts,
            convert_gcj02,
        )?;

        for col in &col_names {
            let val = props.and_then(|p| p.get(col)).and_then(json_val_to_string);
            if let Some(vec) = metadata.get_mut(col) {
                while vec.len() < row_idx {
                    vec.push(None);
                }
                vec.push(val);
            }
        }
        let _ = idx;
    }

    disambiguate_arena_keys(&mut arena);

    let final_len = arena.len();
    for vec in metadata.values_mut() {
        while vec.len() < final_len {
            vec.push(None);
        }
    }

    Ok((arena, metadata))
}

fn shapefile_rings_to_parts<P>(
    rings: &[PolygonRing<P>],
    xy: impl Fn(&P) -> (f64, f64),
) -> Vec<RawPart> {
    let mut parts: Vec<RawPart> = Vec::new();
    for ring in rings {
        let pts = ring.points();
        let mut lons = Vec::with_capacity(pts.len());
        let mut lats = Vec::with_capacity(pts.len());
        for p in pts {
            let (x, y) = xy(p);
            lons.push(x);
            lats.push(y);
        }
        match ring {
            PolygonRing::Outer(_) => {
                parts.push(RawPart {
                    rings: vec![(lons, lats, false)],
                    explicit_pole: None,
                    explicit_antimeridian: None,
                });
            }
            PolygonRing::Inner(_) => {
                if let Some(last) = parts.last_mut() {
                    last.rings.push((lons, lats, true));
                } else {
                    parts.push(RawPart {
                        rings: vec![(lons, lats, false)],
                        explicit_pole: None,
                        explicit_antimeridian: None,
                    });
                }
            }
        }
    }
    parts
}

fn shape_to_parts(shape: Shape) -> Result<Vec<RawPart>, String> {
    match shape {
        Shape::Polygon(p) => Ok(shapefile_rings_to_parts(p.rings(), |pt| (pt.x, pt.y))),
        Shape::PolygonM(p) => Ok(shapefile_rings_to_parts(p.rings(), |pt| (pt.x, pt.y))),
        Shape::PolygonZ(p) => Ok(shapefile_rings_to_parts(p.rings(), |pt| (pt.x, pt.y))),
        Shape::NullShape => Ok(Vec::new()),
        other => Err(format!(
            "unsupported Shapefile geometry type: {:?}",
            other.shapetype()
        )),
    }
}

fn dbase_val_to_string(v: &shapefile::dbase::FieldValue) -> Option<String> {
    use shapefile::dbase::FieldValue;
    match v {
        FieldValue::Character(s) => s
            .as_ref()
            .map(|x| x.trim().to_string())
            .filter(|x| !x.is_empty()),
        FieldValue::Numeric(n) => n.map(|x| {
            if (x.fract()).abs() == 0.0 && x.abs() < 1e15 {
                format!("{}", x as i64)
            } else {
                x.to_string()
            }
        }),
        FieldValue::Float(n) => n.map(|x| x.to_string()),
        FieldValue::Integer(n) => Some(n.to_string()),
        FieldValue::Double(n) => Some(n.to_string()),
        FieldValue::Currency(n) => Some(n.to_string()),
        FieldValue::Logical(b) => b.map(|x| x.to_string()),
        FieldValue::Date(d) => {
            d.map(|x| format!("{:04}-{:02}-{:02}", x.year(), x.month(), x.day()))
        }
        FieldValue::DateTime(dt) => Some(format!("{dt:?}")),
        FieldValue::Memo(s) => Some(s.trim().to_string()).filter(|x| !x.is_empty()),
    }
}

pub fn arena_from_shapefile(
    path: &Path,
    number_col: Option<&str>,
    name_col: Option<&str>,
    abbrev_col: Option<&str>,
    iso_col: Option<&str>,
    convert_gcj02: bool,
) -> Result<(RegionArena, MetadataColumns), String> {
    let mut arena = RegionArena::new();
    let mut metadata: MetadataColumns = HashMap::new();

    let dbf_path = path.with_extension("dbf");
    if dbf_path.exists() {
        let mut reader = shapefile::Reader::from_path(path)
            .map_err(|err| format!("failed to open shapefile `{}`: {err}", path.display()))?;
        let records = reader
            .read()
            .map_err(|err| format!("failed to read shapefile `{}`: {err}", path.display()))?;

        let mut col_names: Vec<String> = Vec::new();
        for (_, rec) in &records {
            for k in rec.as_ref().keys() {
                if !metadata.contains_key(k) {
                    metadata.insert(k.clone(), Vec::new());
                    col_names.push(k.clone());
                }
            }
        }

        for (shape, rec) in records {
            let parts = shape_to_parts(shape)?;
            if parts.is_empty() {
                continue;
            }
            let row_idx = arena.len();
            let row_map: HashMap<&str, Option<String>> = rec
                .as_ref()
                .iter()
                .map(|(k, v)| (k.as_str(), dbase_val_to_string(v)))
                .collect();

            let pick_str = |candidates: &[&str]| -> Option<String> {
                for &k in candidates {
                    if let Some(Some(s)) = row_map.get(k) {
                        if !s.is_empty() {
                            return Some(s.clone());
                        }
                    }
                }
                None
            };

            let number = match number_col {
                Some(col) => pick_str(&[col]).and_then(|s| s.parse::<i32>().ok()),
                None => pick_str(&["number", "NUMBER", "id", "ID", "adcode", "ADCODE"])
                    .and_then(|s| s.parse::<i32>().ok()),
            }
            .unwrap_or(row_idx as i32);

            let name = match name_col {
                Some(col) => pick_str(&[col]),
                None => pick_str(&["NAME", "name", "Name", "ADMIN", "NAME_EN", "NAME_LONG"]),
            }
            .unwrap_or_else(|| format!("Region{row_idx}"));

            let abbrev = match abbrev_col {
                Some(col) => pick_str(&[col]),
                None => pick_str(&["ABBREV", "abbrev", "ABBR", "abbr", "ISO_A3", "ADM0_A3"]),
            }
            .unwrap_or_else(|| format!("r{number}"));

            let iso_a3 = match iso_col {
                Some(col) => pick_str(&[col]),
                None => pick_str(&["ISO_A3", "iso_a3", "ADM0_A3", "ISO3"]),
            };

            push_region_parts(
                &mut arena,
                number,
                name,
                abbrev,
                iso_a3,
                parts,
                convert_gcj02,
            )?;

            for col in &col_names {
                let val = row_map.get(col.as_str()).cloned().flatten();
                if let Some(vec) = metadata.get_mut(col) {
                    vec.push(val);
                }
            }
        }
    } else {
        let reader = shapefile::ShapeReader::from_path(path)
            .map_err(|err| format!("failed to open .shp `{}`: {err}", path.display()))?;
        let shapes = reader
            .read()
            .map_err(|err| format!("failed to read .shp `{}`: {err}", path.display()))?;
        for shape in shapes {
            let parts = shape_to_parts(shape)?;
            if parts.is_empty() {
                continue;
            }
            let row_idx = arena.len();
            push_region_parts(
                &mut arena,
                row_idx as i32,
                format!("Region{row_idx}"),
                format!("r{row_idx}"),
                None,
                parts,
                convert_gcj02,
            )?;
        }
    }

    disambiguate_arena_keys(&mut arena);

    Ok((arena, metadata))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_u32(buf: &mut Vec<u8>, val: u32, le: bool) {
        if le {
            buf.extend_from_slice(&val.to_le_bytes());
        } else {
            buf.extend_from_slice(&val.to_be_bytes());
        }
    }

    fn push_f64(buf: &mut Vec<u8>, val: f64, le: bool) {
        if le {
            buf.extend_from_slice(&val.to_le_bytes());
        } else {
            buf.extend_from_slice(&val.to_be_bytes());
        }
    }

    fn encode_polygon(le: bool, type_word: u32, srid: Option<u32>, rings: &[&[&[f64]]]) -> Vec<u8> {
        let mut out = Vec::new();
        out.push(u8::from(le));
        push_u32(&mut out, type_word, le);
        if let Some(code) = srid {
            push_u32(&mut out, code, le);
        }
        push_u32(&mut out, rings.len() as u32, le);
        for ring in rings {
            push_u32(&mut out, ring.len() as u32, le);
            for pt in *ring {
                for &coord in *pt {
                    push_f64(&mut out, coord, le);
                }
            }
        }
        out
    }

    fn encode_collection(le: bool, type_word: u32, srid: Option<u32>, geoms: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::new();
        out.push(u8::from(le));
        push_u32(&mut out, type_word, le);
        if let Some(code) = srid {
            push_u32(&mut out, code, le);
        }
        push_u32(&mut out, geoms.len() as u32, le);
        for g in geoms {
            out.extend_from_slice(g);
        }
        out
    }

    fn assert_parity_with_defc(wkb: &[u8]) -> Vec<RawPart> {
        let defc_parts = regionmaskx_defc::parse_wkb_parts(wkb).expect("defc parse failed");
        let py_parts = parse_wkb_parts(wkb).expect("py parse failed");
        assert_eq!(py_parts.len(), defc_parts.len());
        for (py_part, defc_part) in py_parts.iter().zip(defc_parts.iter()) {
            assert_eq!(py_part.explicit_pole, None);
            assert_eq!(py_part.explicit_antimeridian, None);
            assert_eq!(py_part.rings.len(), 1 + defc_part.holes.len());
            assert_eq!(py_part.rings[0].0, defc_part.exterior.lons);
            assert_eq!(py_part.rings[0].1, defc_part.exterior.lats);
            assert!(!py_part.rings[0].2);
            for (idx, hole) in defc_part.holes.iter().enumerate() {
                assert_eq!(py_part.rings[idx + 1].0, hole.lons);
                assert_eq!(py_part.rings[idx + 1].1, hole.lats);
                assert!(py_part.rings[idx + 1].2);
            }
        }
        py_parts
    }

    #[test]
    fn wkb_polygon_le_and_be_with_hole() {
        let ext: &[&[f64]] = &[
            &[0.0, 0.0],
            &[10.0, 0.0],
            &[10.0, 10.0],
            &[0.0, 10.0],
            &[0.0, 0.0],
        ];
        let hole: &[&[f64]] = &[
            &[2.0, 2.0],
            &[4.0, 2.0],
            &[4.0, 4.0],
            &[2.0, 4.0],
            &[2.0, 2.0],
        ];
        for le in [true, false] {
            let wkb = encode_polygon(le, 3, None, &[ext, hole]);
            let parts = assert_parity_with_defc(&wkb);
            assert_eq!(parts.len(), 1);
            assert_eq!(parts[0].rings.len(), 2);
            assert_eq!(parts[0].rings[0].0, vec![0.0, 10.0, 10.0, 0.0, 0.0]);
            assert_eq!(parts[0].rings[0].1, vec![0.0, 0.0, 10.0, 10.0, 0.0]);
            assert!(!parts[0].rings[0].2);
            assert_eq!(parts[0].rings[1].0, vec![2.0, 4.0, 4.0, 2.0, 2.0]);
            assert_eq!(parts[0].rings[1].1, vec![2.0, 2.0, 4.0, 4.0, 2.0]);
            assert!(parts[0].rings[1].2);
        }
    }

    #[test]
    fn wkb_combined_ewkb_and_iso_zm_flags_and_srid() {
        let ring_3d: &[&[f64]] = &[
            &[1.0, 2.0, 100.0],
            &[5.0, 2.0, 100.0],
            &[5.0, 6.0, 100.0],
            &[1.0, 2.0, 100.0],
        ];
        let ring_4d: &[&[f64]] = &[
            &[1.0, 2.0, 100.0, 9.0],
            &[5.0, 2.0, 100.0, 9.0],
            &[5.0, 6.0, 100.0, 9.0],
            &[1.0, 2.0, 100.0, 9.0],
        ];

        // Pure ISO Z / M / ZM, pure EWKB Z / M / ZM, and combined EWKB + ISO flags,
        // with and without SRID header, in both byte orders.
        let cases_3d = [
            (1003u32, None),                  // ISO Polygon Z
            (2003u32, None),                  // ISO Polygon M
            (0x8000_0003u32, None),           // EWKB Polygon Z
            (0x4000_0003u32, None),           // EWKB Polygon M
            (0xA000_0003u32, Some(4326)),     // EWKB Polygon Z + SRID
            (0x6000_0003u32, Some(4326)),     // EWKB Polygon M + SRID
            (0x2000_0000 | 1003, Some(4326)), // SRID + ISO Z
        ];
        for le in [true, false] {
            for (type_word, srid) in cases_3d {
                let wkb = encode_polygon(le, type_word, srid, &[ring_3d]);
                let parts = assert_parity_with_defc(&wkb);
                assert_eq!(parts.len(), 1);
                assert_eq!(parts[0].rings[0].0, vec![1.0, 5.0, 5.0, 1.0]);
                assert_eq!(parts[0].rings[0].1, vec![2.0, 2.0, 6.0, 2.0]);
            }
        }

        let cases_4d = [
            (3003u32, None),                                // ISO Polygon ZM
            (0xC000_0003u32, None),                         // EWKB Polygon ZM
            (0xE000_0003u32, Some(4326)),                   // EWKB Polygon ZM + SRID
            (0x8000_0000 | 2003, None),                     // Combined EWKB Z + ISO M
            (0x4000_0000 | 1003, None),                     // Combined EWKB M + ISO Z
            (0x8000_0000 | 0x2000_0000 | 2003, Some(4326)), // Combined EWKB Z + SRID + ISO M
            (0x4000_0000 | 0x2000_0000 | 1003, Some(4326)), // Combined EWKB M + SRID + ISO Z
        ];
        for le in [true, false] {
            for (type_word, srid) in cases_4d {
                let wkb = encode_polygon(le, type_word, srid, &[ring_4d]);
                let parts = assert_parity_with_defc(&wkb);
                assert_eq!(parts.len(), 1);
                assert_eq!(parts[0].rings[0].0, vec![1.0, 5.0, 5.0, 1.0]);
                assert_eq!(parts[0].rings[0].1, vec![2.0, 2.0, 6.0, 2.0]);
            }
        }
    }

    #[test]
    fn wkb_zero_ring_empty_polygon_matches_defc() {
        for le in [true, false] {
            let empty_poly = encode_polygon(le, 3, None, &[]);
            let parts = assert_parity_with_defc(&empty_poly);
            assert!(parts.is_empty());

            let empty_srid = encode_polygon(le, 0x2000_0003, Some(4326), &[]);
            let parts_srid = assert_parity_with_defc(&empty_srid);
            assert!(parts_srid.is_empty());
        }
    }

    #[test]
    fn wkb_multipolygon_and_geometry_collection() {
        let p1_ring: &[&[f64]] = &[&[0.0, 0.0], &[2.0, 0.0], &[2.0, 2.0], &[0.0, 0.0]];
        let p2_ring: &[&[f64]] = &[&[10.0, 10.0], &[14.0, 10.0], &[14.0, 14.0], &[10.0, 10.0]];
        let p1_le = encode_polygon(true, 3, None, &[p1_ring]);
        let empty_be = encode_polygon(false, 3, None, &[]);
        let p2_be = encode_polygon(false, 3, None, &[p2_ring]);

        // MultiPolygon containing a LE polygon, a zero-ring BE polygon, and a BE polygon.
        let mp = encode_collection(true, 0x2000_0006, Some(4326), &[&p1_le, &empty_be, &p2_be]);
        let mp_parts = assert_parity_with_defc(&mp);
        assert_eq!(mp_parts.len(), 2);
        assert_eq!(mp_parts[0].rings[0].0, vec![0.0, 2.0, 2.0, 0.0]);
        assert_eq!(mp_parts[1].rings[0].0, vec![10.0, 14.0, 14.0, 10.0]);

        // GeometryCollection wrapping a Polygon and a MultiPolygon.
        let gc = encode_collection(false, 7, None, &[&p1_le, &mp]);
        let gc_parts = assert_parity_with_defc(&gc);
        assert_eq!(gc_parts.len(), 3);
        assert_eq!(gc_parts[0].rings[0].0, vec![0.0, 2.0, 2.0, 0.0]);
        assert_eq!(gc_parts[1].rings[0].0, vec![0.0, 2.0, 2.0, 0.0]);
        assert_eq!(gc_parts[2].rings[0].0, vec![10.0, 14.0, 14.0, 10.0]);
    }

    #[test]
    fn wkb_invalid_inputs_return_readable_errors() {
        let empty_err = parse_wkb_parts(&[]).err().expect("empty WKB must fail");
        assert!(empty_err.contains("EOF"), "unexpected error: {empty_err}");
        assert!(!empty_err.contains("RMXR"));

        let bad_endian = parse_wkb_parts(&[2, 3, 0, 0, 0])
            .err()
            .expect("invalid endian must fail");
        assert!(
            bad_endian.contains("invalid WKB endian flag"),
            "unexpected error: {bad_endian}"
        );
        assert!(!bad_endian.contains("RMXR"));

        let truncated_u32 = parse_wkb_parts(&[1, 3, 0])
            .err()
            .expect("truncated type word must fail");
        assert!(
            truncated_u32.contains("EOF"),
            "unexpected error: {truncated_u32}"
        );

        let mut truncated_coords = vec![1u8];
        push_u32(&mut truncated_coords, 3, true); // Polygon
        push_u32(&mut truncated_coords, 1, true); // 1 ring
        push_u32(&mut truncated_coords, 1, true); // 1 point
        push_f64(&mut truncated_coords, 1.0, true); // x only, missing y
        let truncated_f64 = parse_wkb_parts(&truncated_coords)
            .err()
            .expect("truncated f64 must fail");
        assert!(
            truncated_f64.contains("EOF"),
            "unexpected error: {truncated_f64}"
        );

        let mut point_wkb = vec![1u8];
        push_u32(&mut point_wkb, 1, true); // Point (unsupported)
        push_f64(&mut point_wkb, 0.0, true);
        push_f64(&mut point_wkb, 0.0, true);
        let unsupported = parse_wkb_parts(&point_wkb)
            .err()
            .expect("Point WKB must fail");
        assert!(
            unsupported.contains("unsupported WKB geometry type 1"),
            "unexpected error: {unsupported}"
        );
        assert!(!unsupported.contains("RMXR"));
    }
}
