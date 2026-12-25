//! Pure-Rust ingestion and compilation of Shapefile, GeoJSON, WKB, and built-in
//! climate region definitions into `RMXR` v1 [`EncodedDataset`] payloads.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::format::{
    detect_part_flags, quantize_coord, DatasetHeader, EncodedDataset, FormatError, PartEntry,
    QuantizedRing, RegionMetaEntry, DEFAULT_QUANT_SCALE,
};

/// Unquantized input ring in `(lon, lat)` degrees.
#[derive(Debug, Clone, PartialEq)]
pub struct RawRing {
    pub lons: Vec<f64>,
    pub lats: Vec<f64>,
    pub is_hole: bool,
}

/// Unquantized polygon part (one exterior ring + zero or more interior holes).
#[derive(Debug, Clone, PartialEq)]
pub struct RawPolygonPart {
    pub exterior: RawRing,
    pub holes: Vec<RawRing>,
}

/// Unquantized region input record before `RMXR` compilation.
#[derive(Debug, Clone, PartialEq)]
pub struct RawRegion {
    pub number: i32,
    pub name: String,
    pub abbrev: String,
    pub iso_a3: Option<String>,
    pub parts: Vec<RawPolygonPart>,
}

/// Input record for WKB-backed region compilation.
#[derive(Debug, Clone)]
pub struct WkbRegionInput<'a> {
    pub number: i32,
    pub name: &'a str,
    pub abbrev: &'a str,
    pub iso_a3: Option<&'a str>,
    pub wkb: &'a [u8],
}

/// Configuration for ingesting Shapefile or GeoJSON vectors into [`EncodedDataset`].
#[derive(Debug, Clone)]
pub struct IngestOptions {
    pub dataset_id: String,
    pub upstream_version: String,
    pub crs: String,
    pub quant_scale: f64,
    pub number_field: Option<String>,
    pub name_field: Option<String>,
    pub abbrev_field: Option<String>,
    pub iso_a3_field: Option<String>,
    pub iso_a3_fallback_field: Option<String>,
    /// Combine all filtered features into a single MultiPolygon region (e.g. `land_110`, `land_50`).
    pub combine_all: bool,
    pub combine_number: i32,
    pub combine_name: String,
    pub combine_abbrev: String,
    /// Optional `[min_lon, min_lat, max_lon, max_lat]` spatial pre-filter (intersects bbox).
    pub bbox_filter: Option<[f64; 4]>,
    /// Optional exact attribute equality filter `(column, value)`.
    pub field_filter: Option<(String, String)>,
    /// Optional substring filter `(column, substring)` (used by `ar6.land` / `ar6.ocean`).
    pub field_contains_filter: Option<(String, String)>,
    /// Reset sequential `0..N-1` numbers after filtering (e.g. `us_states_50`), vs preserving original row index (e.g. `ar6.land`/`ar6.ocean`).
    pub reset_index_numbers: bool,
    /// Optional row-index pairs `(keep_idx, drop_idx)` to merge (e.g. Natural Earth Great Barrier Reef).
    pub merge_row_pairs: Vec<(usize, usize)>,
    /// Optional tolerance for snapping south-pole vertices to `-90.0°` on selected row indices.
    pub snap_90s: Option<(Vec<usize>, f64)>,
    /// Optional tolerance for snapping antimeridian vertices to `+180.0°` where `max_lon > 179.0`.
    pub snap_180e_atol: Option<f64>,
    /// Optional grouping column and `(source_value, abbrev, name)` table (e.g. continents by `CONTINENT`).
    pub group_by_field: Option<String>,
    pub group_by_entries: Vec<(String, String, String)>,
}

impl Default for IngestOptions {
    fn default() -> Self {
        Self {
            dataset_id: "custom".to_string(),
            upstream_version: "1.0.0".to_string(),
            crs: "EPSG:4326".to_string(),
            quant_scale: DEFAULT_QUANT_SCALE,
            number_field: None,
            name_field: None,
            abbrev_field: None,
            iso_a3_field: None,
            iso_a3_fallback_field: None,
            combine_all: false,
            combine_number: 0,
            combine_name: "land".to_string(),
            combine_abbrev: "lnd".to_string(),
            bbox_filter: None,
            field_filter: None,
            field_contains_filter: None,
            reset_index_numbers: false,
            merge_row_pairs: Vec::new(),
            snap_90s: None,
            snap_180e_atol: None,
            group_by_field: None,
            group_by_entries: Vec::new(),
        }
    }
}

/// Parses a GeoJSON string into a `geojson::GeoJson` AST.
pub fn parse_geojson_str(input: &str) -> Result<geojson::GeoJson, FormatError> {
    input
        .parse::<geojson::GeoJson>()
        .map_err(|err| FormatError::InvalidRing(err.to_string()))
}

/// Opens a Shapefile path via `shapefile::Reader` and returns its header file length.
pub fn inspect_shapefile_header(path: &Path) -> Result<usize, FormatError> {
    let reader = shapefile::Reader::from_path(path)
        .map_err(|err| FormatError::InvalidRing(err.to_string()))?;
    Ok(reader.header().file_length as usize)
}

/// Creates a finalized empty [`EncodedDataset`] with the given metadata.
pub fn compile_empty_dataset(dataset_id: &str, upstream_version: &str) -> EncodedDataset {
    let mut ds = EncodedDataset {
        header: DatasetHeader::new(
            dataset_id,
            upstream_version,
            "EPSG:4326",
            DEFAULT_QUANT_SCALE,
        ),
        regions: Vec::new(),
        parts: Vec::new(),
        rings: Vec::new(),
    };
    let _ = ds.finalize();
    ds
}

/// Compiles raw vector regions into a quantized, BLAKE3-verified [`EncodedDataset`].
pub fn compile_dataset(
    dataset_id: &str,
    upstream_version: &str,
    crs: &str,
    quant_scale: f64,
    regions_in: Vec<RawRegion>,
) -> Result<EncodedDataset, FormatError> {
    let mut regions = Vec::with_capacity(regions_in.len());
    let mut parts = Vec::new();
    let mut rings = Vec::new();

    for (region_idx, raw_reg) in regions_in.into_iter().enumerate() {
        let region_idx_u32 = u32::try_from(region_idx)
            .map_err(|_| FormatError::Validation("region index overflow".to_string()))?;
        let part_start = u32::try_from(parts.len())
            .map_err(|_| FormatError::Validation("part index overflow".to_string()))?;

        let mut reg_bbox: Option<[i32; 4]> = None;
        let mut weighted_cx = 0.0_f64;
        let mut weighted_cy = 0.0_f64;
        let mut total_area = 0.0_f64;

        for raw_part in raw_reg.parts {
            let ext_ring = match QuantizedRing::from_coords(
                &raw_part.exterior.lons,
                &raw_part.exterior.lats,
                false,
                quant_scale,
            ) {
                Ok(ring) => ring,
                Err(FormatError::InvalidRing(msg))
                    if msg.contains("collapsed below 3 distinct quantized vertices")
                        && raw_part.exterior.lons.len() >= 3 =>
                {
                    // Skip sub-microscopic (< 1e-6 deg) sliver rings that collapse under quantization.
                    continue;
                }
                Err(e) => return Err(e),
            };

            let ring_start = u32::try_from(rings.len())
                .map_err(|_| FormatError::Validation("ring index overflow".to_string()))?;

            let mut part_bbox = ext_ring.bbox_q;
            let (ext_area, ext_c) = ext_ring.signed_area_and_centroid_q();
            let ext_abs_area = ext_area.abs();
            weighted_cx += ext_c[0] * ext_abs_area;
            weighted_cy += ext_c[1] * ext_abs_area;
            total_area += ext_abs_area;

            let mut part_rings = Vec::with_capacity(1 + raw_part.holes.len());
            part_rings.push(ext_ring);

            for hole in raw_part.holes {
                let hole_ring =
                    match QuantizedRing::from_coords(&hole.lons, &hole.lats, true, quant_scale) {
                        Ok(ring) => ring,
                        Err(FormatError::InvalidRing(msg))
                            if msg.contains("collapsed below 3 distinct quantized vertices")
                                && hole.lons.len() >= 3 =>
                        {
                            continue;
                        }
                        Err(e) => return Err(e),
                    };
                part_bbox = union_bbox_q(part_bbox, hole_ring.bbox_q);
                let (h_area, h_c) = hole_ring.signed_area_and_centroid_q();
                let h_abs_area = h_area.abs();
                weighted_cx -= h_c[0] * h_abs_area;
                weighted_cy -= h_c[1] * h_abs_area;
                total_area -= h_abs_area;
                part_rings.push(hole_ring);
            }

            let flags = detect_part_flags(&part_rings, quant_scale);
            let ring_count = u32::try_from(part_rings.len())
                .map_err(|_| FormatError::Validation("ring count overflow".to_string()))?;
            rings.extend(part_rings);

            reg_bbox = Some(match reg_bbox {
                Some(acc) => union_bbox_q(acc, part_bbox),
                None => part_bbox,
            });

            parts.push(PartEntry {
                region_idx: region_idx_u32,
                ring_start,
                ring_count,
                bbox_q: part_bbox,
                flags,
            });
        }

        let part_count = u32::try_from(parts.len() - part_start as usize)
            .map_err(|_| FormatError::Validation("part count overflow".to_string()))?;

        let bbox_q = reg_bbox.unwrap_or([0, 0, 0, 0]);
        let centroid_q = if total_area > 1.0 {
            [
                (weighted_cx / total_area).round() as i32,
                (weighted_cy / total_area).round() as i32,
            ]
        } else {
            [
                ((bbox_q[0] as i64 + bbox_q[2] as i64) / 2) as i32,
                ((bbox_q[1] as i64 + bbox_q[3] as i64) / 2) as i32,
            ]
        };

        regions.push(RegionMetaEntry {
            number: raw_reg.number,
            name: raw_reg.name,
            abbrev: raw_reg.abbrev,
            iso_a3: raw_reg.iso_a3,
            part_start,
            part_count,
            bbox_q,
            centroid_q,
        });
    }

    let mut ds = EncodedDataset {
        header: DatasetHeader::new(dataset_id, upstream_version, crs, quant_scale),
        regions,
        parts,
        rings,
    };
    ds.finalize()?;
    Ok(ds)
}

/// Compiles a Shapefile (`.shp` + companion `.dbf`) into an [`EncodedDataset`].
pub fn compile_shapefile(path: &Path, opts: &IngestOptions) -> Result<EncodedDataset, FormatError> {
    let mut reader = shapefile::Reader::from_path(path)
        .map_err(|err| FormatError::InvalidRing(format!("shapefile open failed: {err}")))?;

    let mut records_raw: Vec<(usize, RawRegion)> = Vec::new();
    for (row_idx, item) in reader.iter_shapes_and_records().enumerate() {
        let (shape, record) = item.map_err(|err| {
            FormatError::InvalidRing(format!("shapefile record {row_idx} failed: {err}"))
        })?;

        let parts = extract_shapefile_parts(shape)?;
        if parts.is_empty() {
            continue;
        }

        if let Some(bbox) = opts.bbox_filter {
            if !parts_intersect_bbox(&parts, bbox) {
                continue;
            }
        }
        if let Some((col, expected)) = &opts.field_filter {
            let actual = dbf_get_string(&record, col);
            if actual.as_deref() != Some(expected.as_str()) {
                continue;
            }
        }
        if let Some((col, substr)) = &opts.field_contains_filter {
            let actual = dbf_get_string(&record, col);
            let matched = actual
                .as_deref()
                .is_some_and(|val| val.contains(substr.as_str()));
            if !matched {
                continue;
            }
        }

        let group_val = opts
            .group_by_field
            .as_deref()
            .and_then(|col| dbf_get_string(&record, col));
        if opts.group_by_field.is_some()
            && !opts.group_by_entries.is_empty()
            && !group_val.as_deref().is_some_and(|v| {
                opts.group_by_entries
                    .iter()
                    .any(|(key, _, _)| key.eq_ignore_ascii_case(v))
            })
        {
            continue;
        }

        let seq_idx = records_raw.len();
        let default_num = if opts.reset_index_numbers {
            seq_idx as i32
        } else {
            row_idx as i32
        };
        let number = opts
            .number_field
            .as_deref()
            .and_then(|col| dbf_get_i32(&record, col))
            .unwrap_or(default_num);
        let name = group_val
            .filter(|s| !s.is_empty())
            .or_else(|| {
                opts.name_field
                    .as_deref()
                    .and_then(|col| dbf_get_string(&record, col))
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or_else(|| format!("Region{seq_idx}"));
        let abbrev = opts
            .abbrev_field
            .as_deref()
            .and_then(|col| dbf_get_string(&record, col))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("r{seq_idx}"));
        let iso_a3 = extract_iso_a3_from_dbf(
            &record,
            opts.iso_a3_field.as_deref(),
            opts.iso_a3_fallback_field.as_deref(),
        );

        records_raw.push((
            row_idx,
            RawRegion {
                number,
                name,
                abbrev,
                iso_a3,
                parts,
            },
        ));
    }

    finalize_ingested_regions(records_raw, opts)
}

/// Compiles a GeoJSON file on disk into an [`EncodedDataset`].
pub fn compile_geojson_file(
    path: &Path,
    opts: &IngestOptions,
) -> Result<EncodedDataset, FormatError> {
    let text = fs::read_to_string(path)?;
    compile_geojson_str(&text, opts)
}

/// Compiles a GeoJSON string into an [`EncodedDataset`].
pub fn compile_geojson_str(
    input: &str,
    opts: &IngestOptions,
) -> Result<EncodedDataset, FormatError> {
    let gj = parse_geojson_str(input)?;
    let mut records_raw: Vec<(usize, RawRegion)> = Vec::new();

    match gj {
        geojson::GeoJson::FeatureCollection(fc) => {
            for (row_idx, feat) in fc.features.into_iter().enumerate() {
                if let Some(reg) = feature_to_raw_region(row_idx, records_raw.len(), feat, opts)? {
                    records_raw.push((row_idx, reg));
                }
            }
        }
        geojson::GeoJson::Feature(feat) => {
            if let Some(reg) = feature_to_raw_region(0, 0, feat, opts)? {
                records_raw.push((0, reg));
            }
        }
        geojson::GeoJson::Geometry(geom) => {
            let parts = extract_geojson_geometry(&geom)?;
            if !parts.is_empty() {
                records_raw.push((
                    0,
                    RawRegion {
                        number: 0,
                        name: "Region0".to_string(),
                        abbrev: "r0".to_string(),
                        iso_a3: None,
                        parts,
                    },
                ));
            }
        }
    }

    finalize_ingested_regions(records_raw, opts)
}

/// Compiles WKB-encoded geometries with metadata into an [`EncodedDataset`].
pub fn compile_wkb_records(
    records: &[WkbRegionInput<'_>],
    dataset_id: &str,
    upstream_version: &str,
    crs: &str,
    quant_scale: f64,
) -> Result<EncodedDataset, FormatError> {
    let mut regions = Vec::with_capacity(records.len());
    for rec in records {
        let parts = parse_wkb_parts(rec.wkb)?;
        regions.push(RawRegion {
            number: rec.number,
            name: rec.name.to_string(),
            abbrev: rec.abbrev.to_string(),
            iso_a3: rec.iso_a3.map(str::to_string),
            parts,
        });
    }
    compile_dataset(dataset_id, upstream_version, crs, quant_scale, regions)
}

/// Parses an ISO WKB or PostGIS EWKB byte buffer into [`RawPolygonPart`]s.
pub fn parse_wkb_parts(wkb: &[u8]) -> Result<Vec<RawPolygonPart>, FormatError> {
    let mut cursor = WkbCursor { bytes: wkb, pos: 0 };
    let mut parts = Vec::new();
    parse_wkb_geom_into(&mut cursor, &mut parts)?;
    Ok(parts)
}

fn finalize_ingested_regions(
    mut records_raw: Vec<(usize, RawRegion)>,
    opts: &IngestOptions,
) -> Result<EncodedDataset, FormatError> {
    // 1. Optional row merges (e.g. Natural Earth Great Barrier Reef duplicate entries).
    if !opts.merge_row_pairs.is_empty() {
        let mut drop_flags = vec![false; records_raw.len()];
        for &(keep_orig, drop_orig) in &opts.merge_row_pairs {
            let keep_pos = records_raw.iter().position(|(idx, _)| *idx == keep_orig);
            let drop_pos = records_raw.iter().position(|(idx, _)| *idx == drop_orig);
            if let (Some(kp), Some(dp)) = (keep_pos, drop_pos) {
                if kp != dp {
                    let moved_parts = std::mem::take(&mut records_raw[dp].1.parts);
                    records_raw[kp].1.parts.extend(moved_parts);
                    drop_flags[dp] = true;
                }
            }
        }
        let mut filtered = Vec::with_capacity(records_raw.len());
        for (idx, item) in records_raw.into_iter().enumerate() {
            if !drop_flags[idx] {
                filtered.push(item);
            }
        }
        records_raw = filtered;

        // Re-index sequential numbers if no explicit number column was provided.
        if opts.number_field.is_none() {
            for (new_idx, (_, reg)) in records_raw.iter_mut().enumerate() {
                reg.number = new_idx as i32;
            }
        }
    }

    // 2. Optional -90°S snapping (matches regionmask _snap_to_90S).
    if let Some((target_rows, atol)) = &opts.snap_90s {
        for (orig_row, reg) in &mut records_raw {
            if target_rows.contains(orig_row) {
                snap_region_lat(reg, -90.0, *atol);
            }
        }
    }

    // 3. Optional +180°E snapping where max_lon > 179.0 (matches regionmask _snap_to_180E).
    if let Some(atol) = opts.snap_180e_atol {
        for (_, reg) in &mut records_raw {
            let max_lon = reg
                .parts
                .iter()
                .flat_map(|p| p.exterior.lons.iter())
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            if max_lon > 179.0 {
                snap_region_lon(reg, 180.0, atol);
            }
        }
    }

    // 4. Optional combine_all or group_by_field (e.g. Natural Earth land_110 / continents).
    let raw_regions: Vec<RawRegion> = if opts.combine_all {
        let mut all_parts = Vec::new();
        for (_, reg) in records_raw {
            all_parts.extend(reg.parts);
        }
        vec![RawRegion {
            number: opts.combine_number,
            name: opts.combine_name.clone(),
            abbrev: opts.combine_abbrev.clone(),
            iso_a3: None,
            parts: all_parts,
        }]
    } else if opts.group_by_field.is_some() {
        group_regions(records_raw, &opts.group_by_entries)
    } else {
        records_raw.into_iter().map(|(_, reg)| reg).collect()
    };

    compile_dataset(
        &opts.dataset_id,
        &opts.upstream_version,
        &opts.crs,
        opts.quant_scale,
        raw_regions,
    )
}

fn snap_region_lat(reg: &mut RawRegion, target: f64, atol: f64) {
    for part in &mut reg.parts {
        for lat in &mut part.exterior.lats {
            if (*lat - target).abs() <= atol {
                *lat = target;
            }
        }
        for hole in &mut part.holes {
            for lat in &mut hole.lats {
                if (*lat - target).abs() <= atol {
                    *lat = target;
                }
            }
        }
    }
}

fn snap_region_lon(reg: &mut RawRegion, target: f64, atol: f64) {
    for part in &mut reg.parts {
        for lon in &mut part.exterior.lons {
            if (*lon - target).abs() <= atol {
                *lon = target;
            }
        }
        for hole in &mut part.holes {
            for lon in &mut hole.lons {
                if (*lon - target).abs() <= atol {
                    *lon = target;
                }
            }
        }
    }
}

fn parts_intersect_bbox(parts: &[RawPolygonPart], bbox: [f64; 4]) -> bool {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for part in parts {
        for (&x, &y) in part.exterior.lons.iter().zip(part.exterior.lats.iter()) {
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
    }
    !(max_x < bbox[0] || min_x > bbox[2] || max_y < bbox[1] || min_y > bbox[3])
}

fn union_bbox_q(a: [i32; 4], b: [i32; 4]) -> [i32; 4] {
    [
        a[0].min(b[0]),
        a[1].min(b[1]),
        a[2].max(b[2]),
        a[3].max(b[3]),
    ]
}

fn extract_shapefile_parts(shape: shapefile::Shape) -> Result<Vec<RawPolygonPart>, FormatError> {
    match shape {
        shapefile::Shape::Polygon(poly) => rings_to_parts(
            poly.into_inner()
                .into_iter()
                .map(|ring| match ring {
                    shapefile::PolygonRing::Outer(pts) => (
                        false,
                        pts.iter().map(|p| p.x).collect(),
                        pts.iter().map(|p| p.y).collect(),
                    ),
                    shapefile::PolygonRing::Inner(pts) => (
                        true,
                        pts.iter().map(|p| p.x).collect(),
                        pts.iter().map(|p| p.y).collect(),
                    ),
                })
                .collect(),
        ),
        shapefile::Shape::PolygonZ(poly) => rings_to_parts(
            poly.into_inner()
                .into_iter()
                .map(|ring| match ring {
                    shapefile::PolygonRing::Outer(pts) => (
                        false,
                        pts.iter().map(|p| p.x).collect(),
                        pts.iter().map(|p| p.y).collect(),
                    ),
                    shapefile::PolygonRing::Inner(pts) => (
                        true,
                        pts.iter().map(|p| p.x).collect(),
                        pts.iter().map(|p| p.y).collect(),
                    ),
                })
                .collect(),
        ),
        shapefile::Shape::PolygonM(poly) => rings_to_parts(
            poly.into_inner()
                .into_iter()
                .map(|ring| match ring {
                    shapefile::PolygonRing::Outer(pts) => (
                        false,
                        pts.iter().map(|p| p.x).collect(),
                        pts.iter().map(|p| p.y).collect(),
                    ),
                    shapefile::PolygonRing::Inner(pts) => (
                        true,
                        pts.iter().map(|p| p.x).collect(),
                        pts.iter().map(|p| p.y).collect(),
                    ),
                })
                .collect(),
        ),
        shapefile::Shape::NullShape => Ok(Vec::new()),
        other => Err(FormatError::InvalidRing(format!(
            "unsupported shapefile shape type: {:?}",
            other.shapetype()
        ))),
    }
}

fn rings_to_parts(
    classified: Vec<(bool, Vec<f64>, Vec<f64>)>,
) -> Result<Vec<RawPolygonPart>, FormatError> {
    let mut parts: Vec<RawPolygonPart> = Vec::new();
    let mut orphan_holes: Vec<RawRing> = Vec::new();

    for (is_hole, lons, lats) in classified {
        if lons.len() < 3 || lats.len() != lons.len() {
            continue;
        }
        if !is_hole {
            parts.push(RawPolygonPart {
                exterior: RawRing {
                    lons,
                    lats,
                    is_hole: false,
                },
                holes: Vec::new(),
            });
        } else {
            let hole = RawRing {
                lons,
                lats,
                is_hole: true,
            };
            if let Some(last_part) = parts.last_mut() {
                last_part.holes.push(hole);
            } else {
                orphan_holes.push(hole);
            }
        }
    }

    // Attach any leading holes (rare non-standard ring order) to the enclosing exterior ring.
    for hole in orphan_holes {
        if let Some(target) = find_enclosing_part_mut(&mut parts, &hole) {
            target.holes.push(hole);
        }
    }

    Ok(parts)
}

fn find_enclosing_part_mut<'a>(
    parts: &'a mut [RawPolygonPart],
    hole: &RawRing,
) -> Option<&'a mut RawPolygonPart> {
    let px = *hole.lons.first()?;
    let py = *hole.lats.first()?;
    let idx = parts
        .iter()
        .position(|part| point_in_ring(px, py, &part.exterior.lons, &part.exterior.lats))
        .unwrap_or(0);
    parts.get_mut(idx)
}

fn point_in_ring(px: f64, py: f64, lons: &[f64], lats: &[f64]) -> bool {
    let n = lons.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let yi = lats[i];
        let yj = lats[j];
        if (yi > py) != (yj > py) {
            let x_int = lons[j] + (py - yj) * (lons[i] - lons[j]) / (yi - yj);
            if px < x_int {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

fn dbf_get_field_owned(
    record: &shapefile::dbase::Record,
    col: &str,
) -> Option<shapefile::dbase::FieldValue> {
    if let Some(v) = record
        .get(col)
        .or_else(|| record.get(&col.to_ascii_uppercase()))
        .or_else(|| record.get(&col.to_ascii_lowercase()))
    {
        return Some(v.clone());
    }
    for (k, v) in record.clone() {
        if k.eq_ignore_ascii_case(col) {
            return Some(v);
        }
    }
    None
}

fn dbf_get_string(record: &shapefile::dbase::Record, col: &str) -> Option<String> {
    use shapefile::dbase::FieldValue;
    match dbf_get_field_owned(record, col)? {
        FieldValue::Character(Some(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
        FieldValue::Memo(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
        FieldValue::Numeric(Some(v)) => Some(format!("{}", v as i64)),
        FieldValue::Integer(v) => Some(v.to_string()),
        FieldValue::Double(v) => Some(v.to_string()),
        FieldValue::Float(Some(v)) => Some(v.to_string()),
        _ => None,
    }
}

fn dbf_get_i32(record: &shapefile::dbase::Record, col: &str) -> Option<i32> {
    use shapefile::dbase::FieldValue;
    match dbf_get_field_owned(record, col)? {
        FieldValue::Integer(v) => Some(v),
        FieldValue::Numeric(Some(v)) => Some(v.round() as i32),
        FieldValue::Double(v) => Some(v.round() as i32),
        FieldValue::Float(Some(v)) => Some(v.round() as i32),
        FieldValue::Character(Some(s)) => s.trim().parse::<i32>().ok(),
        _ => None,
    }
}

fn extract_iso_a3_from_dbf(
    record: &shapefile::dbase::Record,
    primary: Option<&str>,
    fallback: Option<&str>,
) -> Option<String> {
    let valid_iso = |s: String| -> Option<String> {
        let t = s.trim();
        if t.is_empty() || t == "-99" || t == "-1" || t.eq_ignore_ascii_case("none") {
            None
        } else {
            Some(t.to_string())
        }
    };

    if let Some(col) = primary {
        if let Some(val) = dbf_get_string(record, col).and_then(valid_iso) {
            return Some(val);
        }
    }
    if let Some(col) = fallback {
        if let Some(val) = dbf_get_string(record, col).and_then(valid_iso) {
            return Some(val);
        }
    }
    None
}

fn feature_to_raw_region(
    row_idx: usize,
    seq_idx: usize,
    feat: geojson::Feature,
    opts: &IngestOptions,
) -> Result<Option<RawRegion>, FormatError> {
    let Some(geom) = feat.geometry else {
        return Ok(None);
    };
    let parts = extract_geojson_geometry(&geom)?;
    if parts.is_empty() {
        return Ok(None);
    }

    if let Some(bbox) = opts.bbox_filter {
        if !parts_intersect_bbox(&parts, bbox) {
            return Ok(None);
        }
    }

    let props = feat.properties.as_ref();
    if let Some((col, expected)) = &opts.field_filter {
        let actual = props.and_then(|p| json_get_string(p, col));
        if actual.as_deref() != Some(expected.as_str()) {
            return Ok(None);
        }
    }
    if let Some((col, substr)) = &opts.field_contains_filter {
        let actual = props.and_then(|p| json_get_string(p, col));
        let matched = actual
            .as_deref()
            .is_some_and(|val| val.contains(substr.as_str()));
        if !matched {
            return Ok(None);
        }
    }

    let group_val = opts
        .group_by_field
        .as_deref()
        .and_then(|col| props.and_then(|p| json_get_string(p, col)));
    if opts.group_by_field.is_some()
        && !opts.group_by_entries.is_empty()
        && !group_val.as_deref().is_some_and(|v| {
            opts.group_by_entries
                .iter()
                .any(|(key, _, _)| key.eq_ignore_ascii_case(v))
        })
    {
        return Ok(None);
    }

    let default_num = if opts.reset_index_numbers {
        seq_idx as i32
    } else {
        row_idx as i32
    };
    let number = opts
        .number_field
        .as_deref()
        .and_then(|col| props.and_then(|p| json_get_i32(p, col)))
        .unwrap_or(default_num);
    let name = group_val
        .filter(|s| !s.is_empty())
        .or_else(|| {
            opts.name_field
                .as_deref()
                .and_then(|col| props.and_then(|p| json_get_string(p, col)))
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| format!("Region{seq_idx}"));
    let abbrev = opts
        .abbrev_field
        .as_deref()
        .and_then(|col| props.and_then(|p| json_get_string(p, col)))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| format!("r{seq_idx}"));
    let iso_a3 = opts
        .iso_a3_field
        .as_deref()
        .and_then(|col| props.and_then(|p| json_get_string(p, col)))
        .or_else(|| {
            opts.iso_a3_fallback_field
                .as_deref()
                .and_then(|col| props.and_then(|p| json_get_string(p, col)))
        })
        .filter(|s| !s.is_empty() && s != "-99");

    Ok(Some(RawRegion {
        number,
        name,
        abbrev,
        iso_a3,
        parts,
    }))
}

fn json_find_val<'a>(
    props: &'a serde_json::Map<String, serde_json::Value>,
    col: &str,
) -> Option<&'a serde_json::Value> {
    if let Some(v) = props.get(col) {
        return Some(v);
    }
    props
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(col))
        .map(|(_, v)| v)
}

fn json_get_string(
    props: &serde_json::Map<String, serde_json::Value>,
    col: &str,
) -> Option<String> {
    match json_find_val(props, col)? {
        serde_json::Value::String(s) => Some(s.trim().to_string()),
        serde_json::Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

fn json_get_i32(props: &serde_json::Map<String, serde_json::Value>, col: &str) -> Option<i32> {
    match json_find_val(props, col)? {
        serde_json::Value::Number(n) => n
            .as_i64()
            .and_then(|v| i32::try_from(v).ok())
            .or_else(|| n.as_f64().map(|v| v.round() as i32)),
        serde_json::Value::String(s) => s.trim().parse::<i32>().ok(),
        _ => None,
    }
}

fn extract_geojson_geometry(geom: &geojson::Geometry) -> Result<Vec<RawPolygonPart>, FormatError> {
    use geojson::GeometryValue;
    let mut parts = Vec::new();
    match &geom.value {
        GeometryValue::Polygon { coordinates } => {
            if let Some(part) = geojson_poly_to_part(coordinates)? {
                parts.push(part);
            }
        }
        GeometryValue::MultiPolygon { coordinates } => {
            for poly in coordinates {
                if let Some(part) = geojson_poly_to_part(poly)? {
                    parts.push(part);
                }
            }
        }
        GeometryValue::GeometryCollection { geometries } => {
            for sub in geometries {
                parts.extend(extract_geojson_geometry(sub)?);
            }
        }
        _ => {}
    }
    Ok(parts)
}

fn geojson_poly_to_part(
    rings: &[Vec<geojson::Position>],
) -> Result<Option<RawPolygonPart>, FormatError> {
    if rings.is_empty() || rings[0].len() < 3 {
        return Ok(None);
    }
    let ext = positions_to_raw_ring(&rings[0], false)?;
    let mut holes = Vec::with_capacity(rings.len().saturating_sub(1));
    for r in &rings[1..] {
        if r.len() >= 3 {
            holes.push(positions_to_raw_ring(r, true)?);
        }
    }
    Ok(Some(RawPolygonPart {
        exterior: ext,
        holes,
    }))
}

fn positions_to_raw_ring(
    coords: &[geojson::Position],
    is_hole: bool,
) -> Result<RawRing, FormatError> {
    let mut lons = Vec::with_capacity(coords.len());
    let mut lats = Vec::with_capacity(coords.len());
    for pos in coords {
        if pos.len() < 2 {
            return Err(FormatError::InvalidRing(
                "GeoJSON position has fewer than 2 coordinates".to_string(),
            ));
        }
        lons.push(pos[0]);
        lats.push(pos[1]);
    }
    Ok(RawRing {
        lons,
        lats,
        is_hole,
    })
}

struct WkbCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> WkbCursor<'a> {
    fn read_u8(&mut self) -> Result<u8, FormatError> {
        let &b = self
            .bytes
            .get(self.pos)
            .ok_or_else(|| FormatError::InvalidRing("unexpected EOF in WKB stream".to_string()))?;
        self.pos += 1;
        Ok(b)
    }

    fn read_u32(&mut self, le: bool) -> Result<u32, FormatError> {
        let end = self.pos + 4;
        let slice = self.bytes.get(self.pos..end).ok_or_else(|| {
            FormatError::InvalidRing("unexpected EOF reading WKB u32".to_string())
        })?;
        self.pos = end;
        let arr: [u8; 4] = slice
            .try_into()
            .map_err(|_| FormatError::InvalidRing("invalid WKB u32 slice length".to_string()))?;
        Ok(if le {
            u32::from_le_bytes(arr)
        } else {
            u32::from_be_bytes(arr)
        })
    }

    fn read_f64(&mut self, le: bool) -> Result<f64, FormatError> {
        let end = self.pos + 8;
        let slice = self.bytes.get(self.pos..end).ok_or_else(|| {
            FormatError::InvalidRing("unexpected EOF reading WKB f64".to_string())
        })?;
        self.pos = end;
        let arr: [u8; 8] = slice
            .try_into()
            .map_err(|_| FormatError::InvalidRing("invalid WKB f64 slice length".to_string()))?;
        Ok(if le {
            f64::from_le_bytes(arr)
        } else {
            f64::from_be_bytes(arr)
        })
    }
}

fn parse_wkb_geom_into(
    c: &mut WkbCursor<'_>,
    out: &mut Vec<RawPolygonPart>,
) -> Result<(), FormatError> {
    let endian = c.read_u8()?;
    let le = match endian {
        1 => true,
        0 => false,
        other => {
            return Err(FormatError::InvalidRing(format!(
                "invalid WKB endian flag: {other}"
            )))
        }
    };

    let type_word = c.read_u32(le)?;
    let ewkb_has_z = (type_word & 0x8000_0000) != 0;
    let ewkb_has_m = (type_word & 0x4000_0000) != 0;
    let ewkb_has_srid = (type_word & 0x2000_0000) != 0;
    let raw_type = type_word & 0x0FFF_FFFF;

    if ewkb_has_srid {
        let _srid = c.read_u32(le)?;
    }

    let iso_dim = raw_type / 1000;
    let base_type = raw_type % 1000;
    let has_z = ewkb_has_z || iso_dim == 1 || iso_dim == 3;
    let has_m = ewkb_has_m || iso_dim == 2 || iso_dim == 3;
    let extra_coords = usize::from(has_z) + usize::from(has_m);

    match base_type {
        3 => {
            // Polygon
            let n_rings = c.read_u32(le)? as usize;
            let mut ext: Option<RawRing> = None;
            let mut holes = Vec::with_capacity(n_rings.saturating_sub(1));
            for ring_idx in 0..n_rings {
                let n_pts = c.read_u32(le)? as usize;
                let mut lons = Vec::with_capacity(n_pts);
                let mut lats = Vec::with_capacity(n_pts);
                for _ in 0..n_pts {
                    lons.push(c.read_f64(le)?);
                    lats.push(c.read_f64(le)?);
                    for _ in 0..extra_coords {
                        let _ = c.read_f64(le)?;
                    }
                }
                if ring_idx == 0 {
                    ext = Some(RawRing {
                        lons,
                        lats,
                        is_hole: false,
                    });
                } else {
                    holes.push(RawRing {
                        lons,
                        lats,
                        is_hole: true,
                    });
                }
            }
            if let Some(exterior) = ext {
                out.push(RawPolygonPart { exterior, holes });
            }
        }
        6 | 7 => {
            // MultiPolygon (6) or GeometryCollection (7)
            let n_geoms = c.read_u32(le)? as usize;
            for _ in 0..n_geoms {
                parse_wkb_geom_into(c, out)?;
            }
        }
        other => {
            return Err(FormatError::InvalidRing(format!(
                "unsupported WKB geometry type {other} (expected Polygon/MultiPolygon/GeometryCollection)"
            )));
        }
    }
    Ok(())
}

type StaticPolyDef<'a> = (i32, &'a str, &'a str, &'a [(f64, f64)]);

/// Compiles the built-in Giorgi (21 regions) dataset matching `regionmask.defined_regions.giorgi`.
pub fn compile_giorgi(quant_scale: f64) -> Result<EncodedDataset, FormatError> {
    #[rustfmt::skip]
    let defs: &[StaticPolyDef<'_>] = &[
        (1, "AUS", "Australia", &[(110.0, -45.0), (155.0, -45.0), (155.0, -11.0), (110.0, -11.0)]),
        (2, "AMZ", "Amazon Basin", &[(-82.0, -20.0), (-34.0, -20.0), (-34.0, 12.0), (-82.0, 12.0)]),
        (3, "SSA", "Southern South America", &[(-76.0, -56.0), (-40.0, -56.0), (-40.0, -20.0), (-76.0, -20.0)]),
        (4, "CAM", "Central America", &[(-116.0, 10.0), (-83.0, 10.0), (-83.0, 25.0), (-85.0, 25.0), (-85.0, 30.0), (-116.0, 30.0)]),
        (5, "WNA", "Western North America", &[(-130.0, 30.0), (-103.0, 30.0), (-103.0, 60.0), (-130.0, 60.0)]),
        (6, "CNA", "Central North America", &[(-103.0, 30.0), (-85.0, 30.0), (-85.0, 50.0), (-103.0, 50.0)]),
        (7, "ENA", "Eastern North America", &[(-85.0, 25.0), (-60.0, 25.0), (-60.0, 50.0), (-85.0, 50.0)]),
        (8, "ALA", "Alaska", &[(-170.0, 60.0), (-103.0, 60.0), (-103.0, 72.0), (-170.0, 72.0)]),
        (9, "GRL", "Greenland", &[(-103.0, 50.0), (-10.0, 50.0), (-10.0, 85.0), (-103.0, 85.0)]),
        (10, "MED", "Mediterranean Basin", &[(-10.0, 30.0), (40.0, 30.0), (40.0, 48.0), (-10.0, 48.0)]),
        (11, "NEU", "Northern Europe", &[(-10.0, 48.0), (40.0, 48.0), (40.0, 75.0), (-10.0, 75.0)]),
        (12, "WAF", "Western Africa", &[(-20.0, -12.0), (22.0, -12.0), (22.0, 18.0), (-20.0, 18.0)]),
        (13, "EAF", "Eastern Africa", &[(22.0, -12.0), (52.0, -12.0), (52.0, 18.0), (22.0, 18.0)]),
        (14, "SAF", "Southern Africa", &[(-10.0, -35.0), (52.0, -35.0), (52.0, -12.0), (-10.0, -12.0)]),
        (15, "SAH", "Sahara", &[(-20.0, 18.0), (65.0, 18.0), (65.0, 30.0), (-20.0, 30.0)]),
        (16, "SEA", "Southeast Asia", &[(95.0, -11.0), (155.0, -11.0), (155.0, 20.0), (100.0, 20.0), (100.0, 5.0), (95.0, 5.0)]),
        (17, "EAS", "East Asia", &[(100.0, 20.0), (145.0, 20.0), (145.0, 50.0), (100.0, 50.0)]),
        (18, "SAS", "South Asia", &[(65.0, 5.0), (100.0, 5.0), (100.0, 30.0), (65.0, 30.0)]),
        (19, "CAS", "Central Asia", &[(40.0, 30.0), (75.0, 30.0), (75.0, 50.0), (40.0, 50.0)]),
        (20, "TIB", "Tibet", &[(75.0, 30.0), (100.0, 30.0), (100.0, 50.0), (75.0, 50.0)]),
        (21, "NAS", "North Asia", &[(40.0, 50.0), (180.0, 50.0), (180.0, 70.0), (40.0, 70.0)]),
    ];
    compile_static_polygon_table("giorgi", "giorgi-2000", defs, quant_scale)
}

/// Compiles the built-in SREX (26 regions) dataset matching `regionmask.defined_regions.srex`.
pub fn compile_srex(quant_scale: f64) -> Result<EncodedDataset, FormatError> {
    #[rustfmt::skip]
    let defs: &[StaticPolyDef<'_>] = &[
        (1, "ALA", "Alaska/N.W. Canada", &[(-105.0, 60.0), (-168.022, 60.0), (-168.022, 72.554), (-105.0, 72.554)]),
        (2, "CGI", "Canada/Greenl./Icel.", &[(-10.0, 50.0), (-105.0, 50.0), (-105.0, 85.0), (-10.0, 85.0)]),
        (3, "WNA", "W. North America", &[(-105.0, 28.566), (-130.0, 28.566), (-130.0, 60.0), (-105.0, 60.0)]),
        (4, "CNA", "C. North America", &[(-85.0, 50.0), (-85.0, 28.566), (-105.0, 28.566), (-105.0, 50.0)]),
        (5, "ENA", "E. North America", &[(-60.0, 25.0), (-85.0, 25.0), (-85.0, 50.0), (-60.0, 50.0)]),
        (6, "CAM", "Central America/Mexico", &[(-68.8, 11.439), (-79.729, -1.239), (-118.323, 28.566), (-90.315, 28.566)]),
        (7, "AMZ", "Amazon", &[(-66.377, -20.0), (-79.729, -1.239), (-68.8, 11.439), (-50.0, 11.439), (-50.0, -20.0)]),
        (8, "NEB", "N.E. Brazil", &[(-34.0, -20.0), (-50.0, -20.0), (-50.0, 0.0), (-34.0, 0.0)]),
        (9, "WSA", "Coast South America", &[(-79.729, -1.239), (-66.377, -20.0), (-72.141, -50.0), (-67.348, -56.704), (-82.022, -56.704), (-82.022, 0.53)]),
        (10, "SSA", "S.E. South America", &[(-39.376, -20.0), (-39.376, -56.704), (-67.348, -56.704), (-72.141, -50.0), (-66.377, -20.0)]),
        (11, "NEU", "N. Europe", &[(-10.0, 48.0), (-10.0, 75.0), (40.0, 75.0), (40.0, 61.32)]),
        (12, "CEU", "C. Europe", &[(-10.0, 45.0), (-10.0, 48.0), (40.0, 61.32), (40.0, 45.0)]),
        (13, "MED", "S. Europe/Mediterranean", &[(-10.0, 30.0), (-10.0, 45.0), (40.0, 45.0), (40.0, 30.0)]),
        (14, "SAH", "Sahara", &[(-20.0, 15.0), (-20.0, 30.0), (40.0, 30.0), (40.0, 15.0)]),
        (15, "WAF", "W. Africa", &[(-20.0, -11.365), (-20.0, 15.0), (25.0, 15.0), (25.0, -11.365)]),
        (16, "EAF", "E. Africa", &[(25.0, -11.365), (25.0, 15.0), (51.99, 15.0), (51.99, -11.365)]),
        (17, "SAF", "S. Africa", &[(-10.0, -35.0), (-10.0, -11.365), (51.99, -11.365), (51.99, -35.0)]),
        (18, "NAS", "N. Asia", &[(40.0, 50.0), (40.0, 70.0), (180.0, 70.0), (180.0, 50.0)]),
        (19, "WAS", "W. Asia", &[(40.0, 15.0), (40.0, 50.0), (60.0, 50.0), (60.0, 15.0)]),
        (20, "CAS", "C. Asia", &[(60.0, 30.0), (60.0, 50.0), (75.0, 50.0), (75.0, 30.0)]),
        (21, "TIB", "Tibetan Plateau", &[(75.0, 30.0), (75.0, 50.0), (100.0, 50.0), (100.0, 30.0)]),
        (22, "EAS", "E. Asia", &[(100.0, 20.0), (100.0, 50.0), (145.0, 50.0), (145.0, 20.0)]),
        (23, "SAS", "S. Asia", &[(60.0, 5.0), (60.0, 30.0), (100.0, 30.0), (100.0, 20.0), (95.0, 20.0), (95.0, 5.0)]),
        (24, "SEA", "S.E. Asia", &[(95.0, -10.0), (95.0, 20.0), (155.0, 20.0), (155.0, -10.0)]),
        (25, "NAU", "N. Australia", &[(110.0, -30.0), (110.0, -10.0), (155.0, -10.0), (155.0, -30.0)]),
        (26, "SAU", "S. Australia/New Zealand", &[(110.0, -50.0), (110.0, -30.0), (180.0, -30.0), (180.0, -50.0)]),
    ];
    compile_static_polygon_table("srex", "srex-2012", defs, quant_scale)
}

/// Compiles the built-in PRUDENCE (8 European regions) dataset matching `regionmask.defined_regions.prudence`.
pub fn compile_prudence(quant_scale: f64) -> Result<EncodedDataset, FormatError> {
    #[rustfmt::skip]
    let defs: &[StaticPolyDef<'_>] = &[
        (1, "BI", "British Isles", &[(-10.0, 59.0), (2.0, 59.0), (2.0, 50.0), (-10.0, 50.0)]),
        (2, "IP", "Iberian Peninsula", &[(-10.0, 44.0), (3.0, 44.0), (3.0, 36.0), (-10.0, 36.0)]),
        (3, "FR", "France", &[(-5.0, 50.0), (5.0, 50.0), (5.0, 44.0), (-5.0, 44.0)]),
        (4, "ME", "Mid-Europe", &[(2.0, 55.0), (16.0, 55.0), (16.0, 48.0), (2.0, 48.0)]),
        (5, "SC", "Scandinavia", &[(5.0, 70.0), (30.0, 70.0), (30.0, 55.0), (5.0, 55.0)]),
        (6, "AL", "Alps", &[(5.0, 48.0), (15.0, 48.0), (15.0, 44.0), (5.0, 44.0)]),
        (7, "MD", "Mediterranean", &[(3.0, 44.0), (25.0, 44.0), (25.0, 36.0), (3.0, 36.0)]),
        (8, "EA", "Eastern Europe", &[(16.0, 55.0), (30.0, 55.0), (30.0, 44.0), (16.0, 44.0)]),
    ];
    compile_static_polygon_table("prudence", "prudence-2007", defs, quant_scale)
}

/// Compiles the built-in NOAA/WMO climate oscillation indices (`climate_indices`, 11 regions).
///
/// Antimeridian-crossing boxes (`NINO4`, `PDO`) are encoded in continuous unwrapped longitudes
/// (`[160..210]` and `[110..260]`) with `PART_FLAG_ANTIMERIDIAN` so both `[-180, 180]` and `[0, 360]`
/// grids rasterize cleanly.
pub fn compile_climate_indices(quant_scale: f64) -> Result<EncodedDataset, FormatError> {
    #[rustfmt::skip]
    let defs: &[StaticPolyDef<'_>] = &[
        (0, "NINO12", "Nino 1+2", &[(-90.0, -10.0), (-80.0, -10.0), (-80.0, 0.0), (-90.0, 0.0)]),
        (1, "NINO3", "Nino 3", &[(-150.0, -5.0), (-90.0, -5.0), (-90.0, 5.0), (-150.0, 5.0)]),
        (2, "NINO34", "Nino 3.4", &[(-170.0, -5.0), (-120.0, -5.0), (-120.0, 5.0), (-170.0, 5.0)]),
        (3, "NINO4", "Nino 4", &[(160.0, -5.0), (210.0, -5.0), (210.0, 5.0), (160.0, 5.0)]),
        (4, "IODW", "IOD West", &[(50.0, -10.0), (70.0, -10.0), (70.0, 10.0), (50.0, 10.0)]),
        (5, "IODE", "IOD East", &[(90.0, -10.0), (110.0, -10.0), (110.0, 0.0), (90.0, 0.0)]),
        (6, "TNA", "TNA", &[(-55.0, 5.0), (-15.0, 5.0), (-15.0, 25.0), (-55.0, 25.0)]),
        (7, "TSA", "TSA", &[(-30.0, -20.0), (10.0, -20.0), (10.0, 0.0), (-30.0, 0.0)]),
        (8, "AMO", "AMO", &[(-80.0, 0.0), (0.0, 0.0), (0.0, 60.0), (-80.0, 60.0)]),
        (9, "PDO", "PDO", &[(110.0, 20.0), (260.0, 20.0), (260.0, 70.0), (110.0, 70.0)]),
        (10, "WP", "WP", &[(120.0, -10.0), (160.0, -10.0), (160.0, 10.0), (120.0, 10.0)]),
    ];
    compile_static_polygon_table(
        "climate_indices",
        "noaa-wmo-climate-indices",
        defs,
        quant_scale,
    )
}

/// Compiles the built-in HTAP Tier-1 receptor regions (`htap`, 15 non-overlapping domains).
pub fn compile_htap(quant_scale: f64) -> Result<EncodedDataset, FormatError> {
    #[rustfmt::skip]
    let defs: &[StaticPolyDef<'_>] = &[
        (0, "NAM", "North America", &[(-170.0, 50.0), (-170.0, 66.0), (-40.0, 66.0), (-40.0, 25.0), (-97.0, 25.0), (-106.0, 31.0), (-125.0, 31.0)]),
        (1, "EUR", "Europe", &[(-25.0, 37.0), (11.0, 37.0), (11.0, 35.0), (35.0, 35.0), (35.0, 36.0), (45.0, 36.0), (45.0, 42.0), (30.0, 42.0), (30.0, 45.0), (24.0, 45.0), (24.0, 56.0), (30.0, 56.0), (30.0, 66.0), (-25.0, 66.0)]),
        (2, "SAS", "South Asia", &[(63.0, 5.0), (92.0, 5.0), (92.0, 28.0), (97.0, 28.0), (97.0, 30.0), (75.0, 30.0), (75.0, 35.0), (63.0, 35.0)]),
        (3, "EAS", "East Asia", &[(75.0, 30.0), (97.0, 30.0), (97.0, 18.0), (150.0, 18.0), (150.0, 46.0), (135.0, 46.0), (135.0, 42.0), (130.0, 42.0), (130.0, 48.0), (85.0, 48.0), (85.0, 35.0), (75.0, 35.0)]),
        (4, "SEA", "Southeast Asia", &[(92.0, -12.0), (155.0, -12.0), (155.0, 18.0), (97.0, 18.0), (97.0, 28.0), (92.0, 28.0)]),
        (5, "PAN", "Pacific, Australia and New Zealand", &[(110.0, -60.0), (200.0, -60.0), (200.0, -12.0), (110.0, -12.0)]),
        (6, "NAF", "Northern Africa", &[(-20.0, 15.0), (35.0, 15.0), (35.0, 35.0), (11.0, 35.0), (11.0, 37.0), (-20.0, 37.0)]),
        (7, "SAF", "Sub-Saharan Africa", &[(-20.0, -40.0), (55.0, -40.0), (55.0, 12.0), (43.0, 12.0), (43.0, 15.0), (-20.0, 15.0)]),
        (8, "MDE", "Middle East", &[(35.0, 15.0), (43.0, 15.0), (43.0, 12.0), (63.0, 12.0), (63.0, 37.5), (53.0, 37.5), (53.0, 40.0), (45.0, 40.0), (45.0, 36.0), (35.0, 36.0)]),
        (9, "CAS", "Central Asia", &[(47.0, 40.0), (53.0, 40.0), (53.0, 37.5), (63.0, 37.5), (63.0, 35.0), (85.0, 35.0), (85.0, 55.0), (47.0, 55.0)]),
        (10, "RBU", "Russia, Belarus and Ukraine", &[(24.0, 45.0), (30.0, 45.0), (30.0, 42.0), (45.0, 42.0), (45.0, 40.0), (47.0, 40.0), (47.0, 55.0), (85.0, 55.0), (85.0, 48.0), (130.0, 48.0), (130.0, 42.0), (135.0, 42.0), (135.0, 46.0), (180.0, 46.0), (180.0, 66.0), (30.0, 66.0), (30.0, 56.0), (24.0, 56.0)]),
        (11, "SAM", "South America", &[(-90.0, -60.0), (-30.0, -60.0), (-30.0, 5.0), (-90.0, 5.0)]),
        (12, "MCA", "Mexico and Central America", &[(-125.0, 5.0), (-40.0, 5.0), (-40.0, 25.0), (-97.0, 25.0), (-106.0, 31.0), (-125.0, 31.0)]),
        (13, "ARC", "Arctic", &[(-180.0, 66.0), (180.0, 66.0), (180.0, 90.0), (-180.0, 90.0)]),
        (14, "ANT", "Antarctica", &[(-180.0, -90.0), (180.0, -90.0), (180.0, -60.0), (-180.0, -60.0)]),
    ];
    compile_static_polygon_table("htap", "htap2-tier1", defs, quant_scale)
}

fn group_regions(
    records_raw: Vec<(usize, RawRegion)>,
    entries: &[(String, String, String)],
) -> Vec<RawRegion> {
    if entries.is_empty() {
        let mut order: Vec<String> = Vec::new();
        let mut grouped: HashMap<String, Vec<RawPolygonPart>> = HashMap::new();
        for (_, reg) in records_raw {
            if !grouped.contains_key(&reg.name) {
                order.push(reg.name.clone());
            }
            grouped.entry(reg.name).or_default().extend(reg.parts);
        }
        return order
            .into_iter()
            .enumerate()
            .map(|(idx, name)| {
                let parts = grouped.remove(&name).unwrap_or_default();
                let abbrev = name.clone();
                RawRegion {
                    number: idx as i32,
                    name,
                    abbrev,
                    iso_a3: None,
                    parts,
                }
            })
            .collect();
    }

    let mut buckets: Vec<Vec<RawPolygonPart>> = vec![Vec::new(); entries.len()];
    for (_, reg) in records_raw {
        if let Some(pos) = entries
            .iter()
            .position(|(key, _, _)| key.eq_ignore_ascii_case(&reg.name))
        {
            buckets[pos].extend(reg.parts);
        }
    }
    entries
        .iter()
        .zip(buckets)
        .enumerate()
        .filter(|(_, (_, parts))| !parts.is_empty())
        .map(|(idx, ((_, abbrev, name), parts))| RawRegion {
            number: idx as i32,
            name: name.clone(),
            abbrev: abbrev.clone(),
            iso_a3: None,
            parts,
        })
        .collect()
}

fn compile_static_polygon_table(
    dataset_id: &str,
    upstream_version: &str,
    defs: &[StaticPolyDef<'_>],
    quant_scale: f64,
) -> Result<EncodedDataset, FormatError> {
    let mut regions = Vec::with_capacity(defs.len());
    for &(number, abbrev, name, coords) in defs {
        let mut lons = Vec::with_capacity(coords.len() + 1);
        let mut lats = Vec::with_capacity(coords.len() + 1);
        for &(x, y) in coords {
            lons.push(x);
            lats.push(y);
        }
        if let Some(&(x0, y0)) = coords.first() {
            lons.push(x0);
            lats.push(y0);
        }
        regions.push(RawRegion {
            number,
            name: name.to_string(),
            abbrev: abbrev.to_string(),
            iso_a3: None,
            parts: vec![RawPolygonPart {
                exterior: RawRing {
                    lons,
                    lats,
                    is_hole: false,
                },
                holes: Vec::new(),
            }],
        });
    }
    compile_dataset(
        dataset_id,
        upstream_version,
        "EPSG:4326",
        quant_scale,
        regions,
    )
}

/// Validates and summarizes quantization scale precision without mutating data.
pub fn quantize_bbox(bbox: [f64; 4], quant_scale: f64) -> Result<[i32; 4], FormatError> {
    Ok([
        quantize_coord(bbox[0], quant_scale)?,
        quantize_coord(bbox[1], quant_scale)?,
        quantize_coord(bbox[2], quant_scale)?,
        quantize_coord(bbox[3], quant_scale)?,
    ])
}

/// Helper to build a mapping from `dataset_id` to payload BLAKE3 hex string.
pub fn bundle_digest_map(datasets: &[EncodedDataset]) -> HashMap<String, String> {
    let mut map = HashMap::with_capacity(datasets.len());
    for ds in datasets {
        let digest_hex = ds
            .compute_payload_digest()
            .map(|b| blake3::Hash::from_bytes(b).to_hex().to_string())
            .unwrap_or_default();
        map.insert(ds.header.dataset_id.clone(), digest_hex);
    }
    map
}
