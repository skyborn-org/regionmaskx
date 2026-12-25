use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use regionmaskx_defc::{
    compile_geojson_str, compile_giorgi, EncodedRegistryBundle, IngestOptions, WkbRegionInput,
    DEFAULT_QUANT_SCALE,
};
use regionmaskx_registry::{
    from_geojson, from_geojson_str, from_rmx_pack, from_rmx_pack_dataset, from_wkb, OverlayStore,
    RegionRegistry, RegistryError,
};

fn unique_temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("regionmaskx_reg_test_{label}_{nanos}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn build_wkb_polygon_le(coords: &[(f64, f64)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.push(1u8);
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(coords.len() as u32).to_le_bytes());
    for &(x, y) in coords {
        out.extend_from_slice(&x.to_le_bytes());
        out.extend_from_slice(&y.to_le_bytes());
    }
    out
}

#[test]
fn registry_o1_lookups_and_overlay_override() {
    let giorgi = compile_giorgi(DEFAULT_QUANT_SCALE).unwrap();
    let custom_gj = r#"{
      "type": "FeatureCollection",
      "features": [
        {
          "type": "Feature",
          "properties": {"num": 1, "NAME": "China", "POSTAL": "CN", "ISO_A3": "CHN"},
          "geometry": {"type": "Polygon", "coordinates": [[[73.0, 18.0], [135.0, 18.0], [135.0, 53.0], [73.0, 53.0], [73.0, 18.0]]]}
        },
        {
          "type": "Feature",
          "properties": {"num": 2, "NAME": "TestDup", "POSTAL": "CN"},
          "geometry": {"type": "Polygon", "coordinates": [[[32.0, 35.0], [34.0, 35.0], [34.0, 36.0], [32.0, 36.0], [32.0, 35.0]]]}
        }
      ]
    }"#;
    let custom_ds = compile_geojson_str(
        custom_gj,
        &IngestOptions {
            dataset_id: "custom.countries".to_string(),
            number_field: Some("num".to_string()),
            name_field: Some("NAME".to_string()),
            abbrev_field: Some("POSTAL".to_string()),
            iso_a3_field: Some("ISO_A3".to_string()),
            ..Default::default()
        },
    )
    .unwrap();

    let bundle = EncodedRegistryBundle {
        datasets: vec![giorgi, custom_ds],
    };
    let zst = bundle.to_zstd(19).unwrap();
    let reg = RegionRegistry::from_zstd(&zst).unwrap();

    assert_eq!(reg.dataset_ids(), vec!["giorgi", "custom.countries"]);
    assert_eq!(reg.lookup_by_number("giorgi", 1).unwrap().abbrev, "AUS");
    assert_eq!(reg.lookup_by_abbrev("giorgi", "EAS").unwrap().number, 17);
    assert_eq!(reg.lookup_by_name("giorgi", "Tibet").unwrap().number, 20);
    assert_eq!(
        reg.lookup_by_iso_a3("custom.countries", "CHN")
            .unwrap()
            .name,
        "China"
    );

    // Duplicate abbreviation lookup reports both matches and resolve_region flags ambiguity
    assert_eq!(reg.lookup_all_by_abbrev("custom.countries", "CN").len(), 2);
    assert!(matches!(
        reg.resolve_region("custom.countries", "CN"),
        Err(RegistryError::AmbiguousKey { matches: 2, .. })
    ));
    assert_eq!(
        reg.resolve_region("custom.countries", "CHN").unwrap().name,
        "China"
    );

    // OverlayStore overrides built-in dataset
    let tmp = unique_temp_dir("overlay");
    let override_ds = from_geojson_str(
        r#"{"type":"Feature","properties":{"NAME":"OverrideOnly","POSTAL":"OVR"},"geometry":{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,1],[0,0]]]}}"#,
        &IngestOptions {
            dataset_id: "giorgi".to_string(),
            name_field: Some("NAME".to_string()),
            abbrev_field: Some("POSTAL".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    let pack_bytes = EncodedRegistryBundle {
        datasets: vec![override_ds],
    }
    .to_zstd(3)
    .unwrap();
    let pack_path = tmp.join("giorgi.rmx.zst");
    fs::write(&pack_path, pack_bytes).unwrap();

    let store = OverlayStore::from_dir(&tmp);
    let listed = store.list_datasets().unwrap();
    assert_eq!(listed, vec!["giorgi"]);
    let loaded = reg
        .load_dataset_with_overlay("giorgi", Some(&store))
        .unwrap();
    assert_eq!(loaded.regions.len(), 1);
    assert_eq!(loaded.regions[0].name, "OverrideOnly");

    let loaded_pack = from_rmx_pack(&pack_path).unwrap();
    assert_eq!(loaded_pack.datasets.len(), 1);
    let single = from_rmx_pack_dataset(&pack_path, Some("giorgi")).unwrap();
    assert_eq!(single.regions[0].abbrev, "OVR");

    let _ = fs::remove_file(&pack_path);
    let _ = fs::remove_dir(&tmp);
}

#[test]
fn pure_rust_file_and_wkb_loaders() {
    let tmp = unique_temp_dir("loaders");
    let gj_path = tmp.join("sample.geojson");
    fs::write(
        &gj_path,
        r#"{"type":"FeatureCollection","features":[{"type":"Feature","properties":{"NAME":"Box","ABBREV":"BX"},"geometry":{"type":"Polygon","coordinates":[[[10,10],[20,10],[20,20],[10,20],[10,10]]]}}]}"#,
    )
    .unwrap();

    let ds_gj = from_geojson(
        &gj_path,
        &IngestOptions {
            dataset_id: "sample.gj".to_string(),
            name_field: Some("NAME".to_string()),
            abbrev_field: Some("ABBREV".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(ds_gj.regions.len(), 1);
    assert_eq!(ds_gj.regions[0].abbrev, "BX");

    let wkb = build_wkb_polygon_le(&[(0.0, 0.0), (5.0, 0.0), (5.0, 5.0), (0.0, 5.0), (0.0, 0.0)]);
    let ds_wkb = from_wkb(
        &[WkbRegionInput {
            number: 42,
            name: "WkbRegion",
            abbrev: "WKB",
            iso_a3: None,
            wkb: &wkb,
        }],
        "sample.wkb",
        "1.0",
        "EPSG:4326",
        DEFAULT_QUANT_SCALE,
    )
    .unwrap();
    assert_eq!(ds_wkb.regions[0].number, 42);
    assert_eq!(ds_wkb.regions[0].name, "WkbRegion");

    let _ = fs::remove_file(&gj_path);
    let _ = fs::remove_dir(&tmp);
}

#[test]
fn global_registry_loads_all_tier1_datasets_cleanly() {
    let t0 = std::time::Instant::now();
    let reg = RegionRegistry::global().unwrap();
    let elapsed = t0.elapsed();
    let info = reg.info();
    eprintln!(
        "RegionRegistry::global() loaded {} datasets ({} regions, {} bytes zst) in {:.2} ms",
        info.dataset_count,
        info.total_regions,
        info.embedded_bytes,
        elapsed.as_secs_f64() * 1000.0
    );

    assert_eq!(info.dataset_count, 16);
    assert_eq!(info.total_regions, 973);
    assert!(
        info.embedded_bytes <= 1_572_864,
        "exceeds 1.5 MiB: {}",
        info.embedded_bytes
    );
    assert!(elapsed.as_secs_f64() < 2.0, "slow load: {:?}", elapsed);

    let expected_counts = [
        ("giorgi", 21),
        ("srex", 26),
        ("prudence", 8),
        ("climate_indices", 11),
        ("continents", 7),
        ("htap", 15),
        ("ar6.all", 58),
        ("ar6.land", 46),
        ("ar6.ocean", 15),
        ("natural_earth_v5_1_2.countries_110", 177),
        ("natural_earth_v5_1_2.land_110", 1),
        ("natural_earth_v5_1_2.countries_50", 242),
        ("natural_earth_v5_1_2.land_50", 1),
        ("natural_earth_v5_1_2.ocean_basins_50", 117),
        ("natural_earth_v5_1_2.us_states_50", 51),
        ("natural_earth_v5_0_0.countries_110", 177),
    ];

    for (ds_id, count) in expected_counts {
        let ds = reg
            .get_dataset(ds_id)
            .unwrap_or_else(|| panic!("missing {ds_id}"));
        assert_eq!(ds.regions.len(), count, "count mismatch for {ds_id}");
        ds.validate().unwrap();
    }

    // Verify AR6 land/ocean preserve original 0..57 numbering from ar6.all
    let ar6_land = reg.get_dataset("ar6.land").unwrap();
    assert_eq!(ar6_land.regions[0].number, 0);
    assert_eq!(ar6_land.regions[0].abbrev, "GIC");
    let ar6_ocean = reg.get_dataset("ar6.ocean").unwrap();
    assert_eq!(ar6_ocean.regions[0].number, 8);

    // Verify Natural Earth v5.1.2 -90S snapping on countries_50 & land_50
    let ant50 = reg
        .lookup_by_name("natural_earth_v5_1_2.countries_50", "Antarctica")
        .unwrap();
    assert_eq!(ant50.bbox_q[1], -90_000_000);
    let ant_parts = &reg
        .get_dataset("natural_earth_v5_1_2.countries_50")
        .unwrap()
        .parts[ant50.part_start as usize..(ant50.part_start + ant50.part_count) as usize];
    assert!(ant_parts.iter().any(|p| p.has_pole_south()));

    let land50 = reg.get_dataset("natural_earth_v5_1_2.land_50").unwrap();
    assert_eq!(land50.regions[0].bbox_q[1], -90_000_000);

    // Verify Natural Earth v5.1.2 ocean_basins_50 +180E snapping & GBR merge
    let ob50 = reg
        .get_dataset("natural_earth_v5_1_2.ocean_basins_50")
        .unwrap();
    assert_eq!(ob50.regions.len(), 117);
    let arctic = reg
        .lookup_by_name("natural_earth_v5_1_2.ocean_basins_50", "Arctic Ocean")
        .unwrap();
    assert_eq!(arctic.bbox_q[2], 180_000_000);

    // Verify US states 50 sequential numbers 0..50 and O(1) lookup
    let ca = reg
        .lookup_by_abbrev("natural_earth_v5_1_2.us_states_50", "CA")
        .unwrap();
    assert_eq!(ca.name, "California");
    assert_eq!(
        reg.lookup_by_number("natural_earth_v5_1_2.us_states_50", 0)
            .unwrap()
            .number,
        0
    );

    // Verify ISO_A3 lookup for China and India in countries_110 & countries_50
    assert_eq!(
        reg.lookup_by_iso_a3("natural_earth_v5_1_2.countries_110", "CHN")
            .unwrap()
            .name,
        "China"
    );
    assert_eq!(
        reg.lookup_by_iso_a3("natural_earth_v5_1_2.countries_110", "IND")
            .unwrap()
            .name,
        "India"
    );
    assert_eq!(
        reg.lookup_by_iso_a3("natural_earth_v5_1_2.countries_50", "FRA")
            .unwrap()
            .name,
        "France"
    );
    // Alias check
    assert!(reg.get_dataset("ar6").is_some());
    assert!(reg.get_dataset("natural_earth.countries_110").is_some());
    assert!(reg.get_dataset("natural_earth_v5_0_0.land_110").is_some());
    assert!(reg.get_dataset("climate_oscillations").is_some());
    assert!(reg.get_dataset("htap2").is_some());

    // Verify climate_indices (11 regions, NINO4/PDO antimeridian flags)
    let ci = reg.get_dataset("climate_indices").unwrap();
    assert_eq!(ci.regions.len(), 11);
    for (num, abbr) in [
        (0, "NINO12"),
        (1, "NINO3"),
        (2, "NINO34"),
        (3, "NINO4"),
        (4, "IODW"),
        (5, "IODE"),
        (6, "TNA"),
        (7, "TSA"),
        (8, "AMO"),
        (9, "PDO"),
        (10, "WP"),
    ] {
        assert_eq!(
            reg.lookup_by_number("climate_indices", num).unwrap().abbrev,
            abbr
        );
    }
    let nino4 = reg.lookup_by_abbrev("climate_indices", "NINO4").unwrap();
    assert!(ci.parts[nino4.part_start as usize].has_antimeridian());
    let pdo = reg.lookup_by_abbrev("climate_indices", "PDO").unwrap();
    assert!(ci.parts[pdo.part_start as usize].has_antimeridian());

    // Verify continents (7 regions, Antarctica -90S snapped)
    let cont = reg.get_dataset("continents").unwrap();
    assert_eq!(cont.regions.len(), 7);
    for (num, abbr) in [
        (0, "AF"),
        (1, "AN"),
        (2, "AS"),
        (3, "EU"),
        (4, "NA"),
        (5, "OC"),
        (6, "SA"),
    ] {
        assert_eq!(
            reg.lookup_by_number("continents", num).unwrap().abbrev,
            abbr
        );
    }
    let ant_cont = reg.lookup_by_abbrev("continents", "AN").unwrap();
    assert_eq!(ant_cont.bbox_q[1], -90_000_000);
    let ant_cont_parts = &cont.parts
        [ant_cont.part_start as usize..(ant_cont.part_start + ant_cont.part_count) as usize];
    assert!(ant_cont_parts.iter().any(|p| p.has_pole_south()));

    // Verify htap (15 Tier-1 regions)
    let htap = reg.get_dataset("htap").unwrap();
    assert_eq!(htap.regions.len(), 15);
    for (num, abbr) in [
        (0, "NAM"),
        (1, "EUR"),
        (2, "SAS"),
        (3, "EAS"),
        (4, "SEA"),
        (5, "PAN"),
        (6, "NAF"),
        (7, "SAF"),
        (8, "MDE"),
        (9, "CAS"),
        (10, "RBU"),
        (11, "SAM"),
        (12, "MCA"),
        (13, "ARC"),
        (14, "ANT"),
    ] {
        assert_eq!(reg.lookup_by_number("htap", num).unwrap().abbrev, abbr);
    }
    let htap_pan = reg.lookup_by_abbrev("htap", "PAN").unwrap();
    assert!(htap.parts[htap_pan.part_start as usize].has_antimeridian());
    let htap_arc = reg.lookup_by_abbrev("htap", "ARC").unwrap();
    assert!(htap.parts[htap_arc.part_start as usize].has_pole_north());
    let htap_ant = reg.lookup_by_abbrev("htap", "ANT").unwrap();
    assert!(htap.parts[htap_ant.part_start as usize].has_pole_south());
}

#[test]
fn lazy_v2_toc_init_and_cold_single_dataset_decode_latency() {
    let embedded: &'static [u8] = include_bytes!("../assets/builtin-regions.rmx.zst");

    // 1. Zero-copy TOC-only init must decompress zero dataset frames.
    let t_init = std::time::Instant::now();
    let reg = RegionRegistry::from_static_bytes(embedded).unwrap();
    let init_ms = t_init.elapsed().as_secs_f64() * 1000.0;

    let info = reg.info();
    assert_eq!(info.dataset_count, 16);
    assert_eq!(info.total_regions, 973);
    for ds_id in reg.dataset_ids() {
        assert!(
            !reg.is_dataset_loaded(ds_id),
            "dataset `{ds_id}` should NOT be decompressed during TOC init"
        );
    }

    // 2. Cold single-dataset load: countries_110
    let t_c110 = std::time::Instant::now();
    let c110 = reg
        .load_dataset("natural_earth_v5_1_2.countries_110")
        .unwrap();
    let c110_ms = t_c110.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(c110.0.regions.len(), 177);
    assert!(reg.is_dataset_loaded("natural_earth_v5_1_2.countries_110"));

    // Other datasets must still remain completely unloaded!
    for ds_id in reg.dataset_ids() {
        if ds_id != "natural_earth_v5_1_2.countries_110" {
            assert!(
                !reg.is_dataset_loaded(ds_id),
                "dataset `{ds_id}` should still be unloaded after loading only countries_110"
            );
        }
    }

    // 3. Cold single-dataset load: ar6.all
    let t_ar6 = std::time::Instant::now();
    let ar6 = reg.load_dataset("ar6.all").unwrap();
    let ar6_ms = t_ar6.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(ar6.0.regions.len(), 58);
    assert!(reg.is_dataset_loaded("ar6.all"));
    assert!(!reg.is_dataset_loaded("natural_earth_v5_1_2.countries_50"));
    assert!(!reg.is_dataset_loaded("natural_earth_v5_1_2.land_50"));

    // 4. TOC alias entry preserves its own upstream_version ("5.0.0")
    let v500 = reg
        .load_dataset("natural_earth_v5_0_0.countries_110")
        .unwrap();
    assert_eq!(
        v500.0.header.dataset_id,
        "natural_earth_v5_0_0.countries_110"
    );
    assert_eq!(v500.0.header.upstream_version, "5.0.0");
    assert_eq!(v500.0.regions.len(), 177);

    // 5. Cold single-dataset loads for climate_indices, continents, htap
    let t_ci = std::time::Instant::now();
    let ci = reg.load_dataset("climate_indices").unwrap();
    let ci_ms = t_ci.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(ci.0.regions.len(), 11);

    let t_cont = std::time::Instant::now();
    let cont = reg.load_dataset("continents").unwrap();
    let cont_ms = t_cont.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(cont.0.regions.len(), 7);

    let t_htap = std::time::Instant::now();
    let htap = reg.load_dataset("htap").unwrap();
    let htap_ms = t_htap.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(htap.0.regions.len(), 15);

    eprintln!(
        "RMXR v2 lazy init={init_ms:.3} ms | cold countries_110={c110_ms:.3} ms | ar6.all={ar6_ms:.3} ms | climate_indices={ci_ms:.3} ms | continents={cont_ms:.3} ms | htap={htap_ms:.3} ms"
    );

    // Take minimum across 3 fresh cold instances to avoid parallel-test allocator/page-fault noise.
    let mut best_init_ms = init_ms;
    let mut best_c110_ms = c110_ms;
    let mut best_ar6_ms = ar6_ms;
    for _ in 0..2 {
        let t0 = std::time::Instant::now();
        let fresh = RegionRegistry::from_static_bytes(embedded).unwrap();
        best_init_ms = best_init_ms.min(t0.elapsed().as_secs_f64() * 1000.0);

        let t1 = std::time::Instant::now();
        let _ = fresh
            .load_dataset("natural_earth_v5_1_2.countries_110")
            .unwrap();
        best_c110_ms = best_c110_ms.min(t1.elapsed().as_secs_f64() * 1000.0);

        let t2 = std::time::Instant::now();
        let _ = fresh.load_dataset("ar6.all").unwrap();
        best_ar6_ms = best_ar6_ms.min(t2.elapsed().as_secs_f64() * 1000.0);
    }

    // Keep a generous CI-safe ceiling so shared VMs never flake while catching eager full-bundle decodes.
    let max_init_ms = if cfg!(debug_assertions) { 25.0 } else { 10.0 };
    let max_decode_ms = if cfg!(debug_assertions) { 50.0 } else { 25.0 };
    assert!(
        best_init_ms < max_init_ms,
        "TOC init took {best_init_ms:.3} ms (expected < {max_init_ms} ms)"
    );
    assert!(
        best_c110_ms < max_decode_ms,
        "cold countries_110 decode took {best_c110_ms:.3} ms (expected < {max_decode_ms} ms)"
    );
    assert!(
        best_ar6_ms < max_decode_ms,
        "cold ar6.all decode took {best_ar6_ms:.3} ms (expected < {max_decode_ms} ms)"
    );
}
