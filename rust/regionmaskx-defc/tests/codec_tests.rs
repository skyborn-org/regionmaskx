use regionmaskx_defc::{
    compile_dataset, compile_geojson_str, compile_giorgi, compile_prudence, compile_srex,
    compile_wkb_records, EncodedRegistryBundle, FormatError, IngestOptions, RawPolygonPart,
    RawRegion, RawRing, WkbRegionInput, DEFAULT_QUANT_SCALE, PART_FLAG_ANTIMERIDIAN,
    PART_FLAG_POLE_NORTH, PART_FLAG_POLE_SOUTH,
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
