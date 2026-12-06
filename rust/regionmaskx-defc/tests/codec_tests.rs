use regionmaskx_defc::{
    compile_climate_indices, compile_dataset, compile_geojson_str, compile_giorgi, compile_htap,
    compile_prudence, compile_srex, compile_wkb_records, EncodedRegistryBundle, EncodedRegistryToc,
    FormatError, IngestOptions, RawPolygonPart, RawRegion, RawRing, WkbRegionInput,
    DEFAULT_QUANT_SCALE, FORMAT_VERSION_V2, MAGIC, PART_FLAG_ANTIMERIDIAN, PART_FLAG_POLE_NORTH,
    PART_FLAG_POLE_SOUTH,
};

fn build_wkb_polygon_le(rings: &[&[(f64, f64)]]) -> Vec<u8> {
    let mut out = Vec::new();
    out.push(1u8); // Little-endian
    out.extend_from_slice(&3u32.to_le_bytes()); // Polygon
    out.extend_from_slice(&(rings.len() as u32).to_le_bytes());
    for ring in rings {
        out.extend_from_slice(&(ring.len() as u32).to_le_bytes());
        for &(x, y) in *ring {
            out.extend_from_slice(&x.to_le_bytes());
            out.extend_from_slice(&y.to_le_bytes());
        }
    }
    out
}

#[test]
fn builtin_rect_datasets_compile_and_roundtrip() {
    let g = compile_giorgi(DEFAULT_QUANT_SCALE).unwrap();
    let s = compile_srex(DEFAULT_QUANT_SCALE).unwrap();
    let p = compile_prudence(DEFAULT_QUANT_SCALE).unwrap();

    assert_eq!(g.regions.len(), 21);
    assert_eq!(s.regions.len(), 26);
    assert_eq!(p.regions.len(), 8);

    assert_eq!(g.regions[0].abbrev, "AUS");
    assert_eq!(g.regions[0].name, "Australia");
    assert_eq!(g.regions[20].abbrev, "NAS");

    let bundle = EncodedRegistryBundle {
        datasets: vec![g, s, p],
    };
    let zst = bundle.to_zstd(19).unwrap();
    let decoded = EncodedRegistryBundle::from_zstd(&zst).unwrap();
    assert_eq!(decoded.datasets.len(), 3);
    for ds in &decoded.datasets {
        ds.validate().unwrap();
    }

    let idx = decoded.datasets[0].build_index();
    assert_eq!(idx.get_by_number(17), Some(16));
    assert_eq!(idx.get_all_by_abbrev("EAS"), &[16]);
    assert_eq!(idx.binary_search_name("East Asia"), Some(16));

    let ci = compile_climate_indices(DEFAULT_QUANT_SCALE).unwrap();
    assert_eq!(ci.regions.len(), 11);
    assert_eq!(ci.regions[0].abbrev, "NINO12");
    assert_eq!(ci.regions[3].abbrev, "NINO4");
    assert_ne!(
        ci.parts[ci.regions[3].part_start as usize].flags & PART_FLAG_ANTIMERIDIAN,
        0
    );
    assert_eq!(ci.regions[9].abbrev, "PDO");
    assert_ne!(
        ci.parts[ci.regions[9].part_start as usize].flags & PART_FLAG_ANTIMERIDIAN,
        0
    );
    assert_eq!(ci.regions[10].abbrev, "WP");

    let htap = compile_htap(DEFAULT_QUANT_SCALE).unwrap();
    assert_eq!(htap.regions.len(), 15);
    assert_eq!(htap.regions[0].abbrev, "NAM");
    assert_eq!(htap.regions[5].abbrev, "PAN");
    assert_ne!(
        htap.parts[htap.regions[5].part_start as usize].flags & PART_FLAG_ANTIMERIDIAN,
        0
    );
    assert_eq!(htap.regions[13].abbrev, "ARC");
    assert_ne!(
        htap.parts[htap.regions[13].part_start as usize].flags & PART_FLAG_POLE_NORTH,
        0
    );
    assert_eq!(htap.regions[14].abbrev, "ANT");
    assert_ne!(
        htap.parts[htap.regions[14].part_start as usize].flags & PART_FLAG_POLE_SOUTH,
        0
    );
}

#[test]
fn blake3_detects_corruption() {
    let g = compile_giorgi(DEFAULT_QUANT_SCALE).unwrap();
    let bundle = EncodedRegistryBundle { datasets: vec![g] };
    let mut raw = bundle.to_bytes().unwrap();
    let last = raw.len() - 3;
    raw[last] ^= 0x55;
    let err = EncodedRegistryBundle::from_bytes(&raw).unwrap_err();
    assert!(matches!(err, FormatError::ChecksumMismatch { .. }));
}

#[test]
fn flags_detect_antimeridian_and_poles() {
    // South polar cap (-180..+180 at -90S)
    let antarctica = RawRegion {
        number: 0,
        name: "Antarctica".to_string(),
        abbrev: "AQ".to_string(),
        iso_a3: Some("ATA".to_string()),
        parts: vec![RawPolygonPart {
            exterior: RawRing {
                lons: vec![-180.0, 180.0, 180.0, -180.0, -180.0],
                lats: vec![-90.0, -90.0, -65.0, -65.0, -90.0],
                is_hole: false,
            },
            holes: Vec::new(),
        }],
    };
    // North polar cap
    let arctic = RawRegion {
        number: 1,
        name: "Arctic".to_string(),
        abbrev: "ARC".to_string(),
        iso_a3: None,
        parts: vec![RawPolygonPart {
            exterior: RawRing {
                lons: vec![-180.0, 180.0, 180.0, -180.0, -180.0],
                lats: vec![75.0, 75.0, 90.0, 90.0, 75.0],
                is_hole: false,
            },
            holes: Vec::new(),
        }],
    };
    // Antimeridian jump polygon
    let fiji_jump = RawRegion {
        number: 2,
        name: "FijiJump".to_string(),
        abbrev: "FJ".to_string(),
        iso_a3: Some("FJI".to_string()),
        parts: vec![RawPolygonPart {
            exterior: RawRing {
                lons: vec![178.0, -179.0, -179.0, 178.0, 178.0],
                lats: vec![-20.0, -20.0, -16.0, -16.0, -20.0],
                is_hole: false,
            },
            holes: Vec::new(),
        }],
    };

    let ds = compile_dataset(
        "test.flags",
        "1.0",
        "EPSG:4326",
        DEFAULT_QUANT_SCALE,
        vec![antarctica, arctic, fiji_jump],
    )
    .unwrap();

    assert_ne!(ds.parts[0].flags & PART_FLAG_ANTIMERIDIAN, 0);
    assert_ne!(ds.parts[0].flags & PART_FLAG_POLE_SOUTH, 0);
    assert_eq!(ds.parts[0].pole_mode_u8(), 2);

    assert_ne!(ds.parts[1].flags & PART_FLAG_POLE_NORTH, 0);
    assert_eq!(ds.parts[1].pole_mode_u8(), 1);

    assert_ne!(ds.parts[2].flags & PART_FLAG_ANTIMERIDIAN, 0);
    assert_eq!(ds.parts[2].pole_mode_u8(), 0);
}

#[test]
fn geojson_and_wkb_ingest_roundtrip() {
    let gj = r#"{
      "type": "FeatureCollection",
      "features": [
        {
          "type": "Feature",
          "properties": {"id": 10, "NAME": "Alpha", "ABBREV": "ALP", "ISO_A3": "AAA"},
          "geometry": {
            "type": "Polygon",
            "coordinates": [
              [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]],
              [[2.0, 2.0], [4.0, 2.0], [4.0, 4.0], [2.0, 4.0], [2.0, 2.0]]
            ]
          }
        }
      ]
    }"#;
    let opts = IngestOptions {
        dataset_id: "test.gj".to_string(),
        number_field: Some("id".to_string()),
        name_field: Some("NAME".to_string()),
        abbrev_field: Some("ABBREV".to_string()),
        iso_a3_field: Some("ISO_A3".to_string()),
        ..Default::default()
    };
    let ds = compile_geojson_str(gj, &opts).unwrap();
    assert_eq!(ds.regions.len(), 1);
    assert_eq!(ds.regions[0].number, 10);
    assert_eq!(ds.regions[0].abbrev, "ALP");
    assert_eq!(ds.regions[0].iso_a3.as_deref(), Some("AAA"));
    assert_eq!(ds.rings.len(), 2);
    assert!(!ds.rings[0].is_hole);
    assert!(ds.rings[1].is_hole);

    let wkb = build_wkb_polygon_le(&[&[
        (100.0, 20.0),
        (120.0, 20.0),
        (120.0, 40.0),
        (100.0, 40.0),
        (100.0, 20.0),
    ]]);
    let wkb_ds = compile_wkb_records(
        &[WkbRegionInput {
            number: 7,
            name: "East",
            abbrev: "EST",
            iso_a3: Some("CHN"),
            wkb: &wkb,
        }],
        "test.wkb",
        "1.0",
        "EPSG:4326",
        DEFAULT_QUANT_SCALE,
    )
    .unwrap();
    assert_eq!(wkb_ds.regions.len(), 1);
    assert_eq!(wkb_ds.regions[0].number, 7);
    let (xs, ys) = wkb_ds.rings[0].decode_coords(DEFAULT_QUANT_SCALE);
    assert_eq!(xs.len(), 5);
    assert!((xs[0] - 100.0).abs() < 1e-6);
    assert!((ys[2] - 40.0).abs() < 1e-6);
}

#[test]
fn v2_toc_only_parsing_alias_dedup_and_v1_compat() {
    let g = compile_giorgi(DEFAULT_QUANT_SCALE).unwrap();
    let s = compile_srex(DEFAULT_QUANT_SCALE).unwrap();
    let p = compile_prudence(DEFAULT_QUANT_SCALE).unwrap();
    let mut g_alias = g.clone();
    g_alias.header.dataset_id = "giorgi.copy".to_string();
    g_alias.header.upstream_version = "2000-copy".to_string();

    let bundle = EncodedRegistryBundle {
        datasets: vec![g.clone(), s.clone(), p, g_alias],
    };

    // v2 default via to_zstd / to_v2_bytes
    let v2 = bundle.to_zstd(19).unwrap();
    assert!(v2.starts_with(&MAGIC));
    assert_eq!(u16::from_le_bytes([v2[4], v2[5]]), FORMAT_VERSION_V2);

    let toc = EncodedRegistryToc::from_bytes(&v2).unwrap();
    assert_eq!(toc.version, FORMAT_VERSION_V2);
    assert_eq!(toc.entries.len(), 4);
    assert_eq!(toc.entries[0].alias_target, None);
    assert_eq!(toc.entries[3].alias_target.as_deref(), Some("giorgi"));
    assert_eq!(toc.entries[3].frame_len, 0);

    // Single-dataset decode via TOC
    let decoded_s = toc.decode_dataset(&v2, "srex").unwrap().unwrap();
    assert_eq!(decoded_s.regions, s.regions);
    assert_eq!(decoded_s.parts, s.parts);
    assert_eq!(decoded_s.rings, s.rings);

    let decoded_alias = toc.decode_dataset(&v2, "giorgi.copy").unwrap().unwrap();
    assert_eq!(decoded_alias.header.dataset_id, "giorgi.copy");
    assert_eq!(decoded_alias.header.upstream_version, "2000-copy");
    assert_eq!(decoded_alias.regions, g.regions);

    // Backward-compatible v1 zstd roundtrip
    let v1 = bundle.to_v1_zstd(19).unwrap();
    assert!(!v1.starts_with(&MAGIC));
    let dec_v1 = EncodedRegistryBundle::from_zstd(&v1).unwrap();
    let dec_v2 = EncodedRegistryBundle::from_zstd(&v2).unwrap();
    assert_eq!(dec_v1.datasets.len(), dec_v2.datasets.len());
    for (a, b) in dec_v1.datasets.iter().zip(dec_v2.datasets.iter()) {
        assert_eq!(a.header.dataset_id, b.header.dataset_id);
        assert_eq!(a.header.blake3_digest, b.header.blake3_digest);
        assert_eq!(a.regions, b.regions);
    }

    // Corruption inside a v2 frame is caught on decode
    let mut corrupted = v2.clone();
    let target = &toc.entries[1];
    let mid = (target.frame_offset + target.frame_len / 2) as usize;
    corrupted[mid] ^= 0xff;
    assert!(toc.decode_dataset(&corrupted, "srex").is_err());
    // Other independent datasets in the same v2 file still decode cleanly!
    assert!(toc.decode_dataset(&corrupted, "giorgi").is_ok());
}
