use std::f64::consts::PI;

use regionmaskx_core::geometry::{
    infer_cell_edges, infer_pole_mode, ring_spherical_signed_area, union_bboxes,
};
use regionmaskx_core::{
    gcj02_to_wgs84, wgs84_to_gcj02, AreaMode, BBox, EdgeRule, MaskOptions, PoleMode, PolygonPart,
    PreparedRegions, ReductionKind, RegionArena, RegionArenaBuilder, RegionRecord, RingMeta,
};

fn build_box_regions(boxes: &[(i32, &str, BBox)]) -> PreparedRegions {
    let mut builder = RegionArenaBuilder::new();
    for &(num, name, b) in boxes {
        let xs = [b.min_lon, b.max_lon, b.max_lon, b.min_lon];
        let ys = [b.min_lat, b.min_lat, b.max_lat, b.max_lat];
        builder
            .push_region(num, name, name, None, &[(&xs, &ys, vec![])])
            .unwrap();
    }
    PreparedRegions::new(builder.build()).unwrap()
}

#[test]
fn test_exact_half_open_edge_rule_no_float_offset_f32_and_f64() {
    // Two adjacent boxes sharing x = 10.0 and y = 10.0:
    // Region 0: [0, 10] x [0, 10]
    // Region 1: [10, 20] x [0, 10]
    // Region 2: [0, 10] x [10, 20]
    let regions = build_box_regions(&[
        (0, "BL", BBox::new(0.0, 0.0, 10.0, 10.0)),
        (1, "BR", BBox::new(10.0, 0.0, 20.0, 10.0)),
        (2, "TL", BBox::new(0.0, 10.0, 10.0, 20.0)),
    ]);

    // Test exact boundary coordinates, including f32-represented floats (no 1e-8 drift).
    let lon_f32: [f32; 5] = [0.0, 5.0, 10.0, 15.0, 20.0];
    let lat_f32: [f32; 5] = [0.0, 5.0, 10.0, 15.0, 20.0];
    let lon: Vec<f64> = lon_f32.iter().map(|&v| v as f64).collect();
    let lat: Vec<f64> = lat_f32.iter().map(|&v| v as f64).collect();

    let opts = MaskOptions {
        edge_rule: EdgeRule::Regionmask,
        ..Default::default()
    };
    let mask = regions.mask_rectilinear_i32(&lon, &lat, opts).unwrap();
    // Row 0 (lat=0.0): bottom boundary (lat_min=0) excluded -> all -1
    assert_eq!(&mask[0..5], &[-1, -1, -1, -1, -1]);
    // Row 1 (lat=5.0): lon=0 excluded, lon=5->0, lon=10->0 (right edge of BL), lon=15->1, lon=20->1
    assert_eq!(&mask[5..10], &[-1, 0, 0, 1, 1]);
    // Row 2 (lat=10.0): top edge of BL/BR, bottom edge of TL -> belongs to BL/BR only!
    assert_eq!(&mask[10..15], &[-1, 0, 0, 1, 1]);
    // Row 3 (lat=15.0): lon=5->2, lon=10->2, lon=15->-1
    assert_eq!(&mask[15..20], &[-1, 2, 2, -1, -1]);
    // Row 4 (lat=20.0): top edge of TL
    assert_eq!(&mask[20..25], &[-1, 2, 2, -1, -1]);

    // Check 3D bool has zero double-counting at shared edges (10, 5) and (5, 10) and (10, 10)
    let mask3d = regions.mask_rectilinear_3d_bool(&lon, &lat, opts).unwrap();
    for r in 0..5 {
        for c in 0..5 {
            let sum = mask3d[r * 5 + c] + mask3d[25 + r * 5 + c] + mask3d[2 * 25 + r * 5 + c];
            assert!(sum <= 1, "double count at ({r}, {c}): sum={sum}");
        }
    }

    // Check EdgeRule::Inclusive includes (0, 0) and shared boundaries
    let inc_opts = MaskOptions {
        edge_rule: EdgeRule::Inclusive,
        ..Default::default()
    };
    let inc3d = regions.mask_rectilinear_3d_bool(&lon, &lat, inc_opts).unwrap();
    // (0, 0) is inside BL
    assert_eq!(inc3d[0], 1);
    // (10, 10) is on boundary of all three regions -> 1 in all three
    assert_eq!(inc3d[2 * 5 + 2], 1);
    assert_eq!(inc3d[25 + 2 * 5 + 2], 1);
    assert_eq!(inc3d[50 + 2 * 5 + 2], 1);
}

#[test]
fn test_all_touched_tiny_polygon_and_diagonal() {
    // Tiny polygon strictly inside cell (lon=5, lat=5) with bounds [4, 6] x [4, 6]
    let regions = build_box_regions(&[(0, "TINY", BBox::new(5.1, 5.1, 5.2, 5.2))]);
    let lon = [0.0, 5.0, 10.0];
    let lat = [0.0, 5.0, 10.0];

    let rm = regions
        .mask_rectilinear_i32(
            &lon,
            &lat,
            MaskOptions {
                edge_rule: EdgeRule::Regionmask,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(rm.iter().all(|&v| v == -1));

    let at = regions
        .mask_rectilinear_i32(
            &lon,
            &lat,
            MaskOptions {
                edge_rule: EdgeRule::AllTouched,
                ..Default::default()
            },
        )
        .unwrap();
    // Center cell (row=1, col=1) -> index 4 must be hit!
    assert_eq!(at, vec![-1, -1, -1, -1, 0, -1, -1, -1, -1]);
}

#[test]
fn test_antimeridian_0_360_and_descending_coords() {
    // Polygon crossing antimeridian from 175°E to 175°W (-175°):
    // Stored with jump 175 -> -175 (like unsplit Fiji/Chukotka geometry).
    let mut builder = RegionArenaBuilder::new();
    let xs = [175.0, -175.0, -175.0, 175.0];
    let ys = [-20.0, -20.0, -10.0, -10.0];
    builder
        .push_region(1, "Fiji", "FJ", None, &[(&xs, &ys, vec![])])
        .unwrap();
    let regions = PreparedRegions::new(builder.build()).unwrap();
    let opts = MaskOptions::default();

    // Grid in [-180, 180]
    let lon_180 = [-180.0, -177.0, -175.0, -174.0, 0.0, 175.0, 176.0, 180.0];
    let lat = [-15.0];
    let m180 = regions.mask_rectilinear_i32(&lon_180, &lat, opts).unwrap();
    // (175, 185] -> in [-180, 180], (-185, -175] hits -180, -177, -175; (175, 185] hits 176, 180 (not 175).
    assert_eq!(m180, vec![0, 0, 0, -1, -1, -1, 0, 0]);

    // Grid in [0, 360]
    let lon_360 = [0.0, 175.0, 176.0, 180.0, 183.0, 185.0, 186.0];
    let m360 = regions.mask_rectilinear_i32(&lon_360, &lat, opts).unwrap();
    assert_eq!(m360, vec![-1, -1, 0, 0, 0, 0, -1]);

    // Descending lon & lat on [0, 360]
    let lon_desc = [186.0, 185.0, 183.0, 180.0, 176.0, 175.0, 0.0];
    let lat_desc = [-10.0, -15.0, -20.0];
    let m_desc = regions
        .mask_rectilinear_i32(&lon_desc, &lat_desc, opts)
        .unwrap();
    // lat=-10 (lat_max) included, lat=-15 included, lat=-20 (lat_min) excluded!
    assert_eq!(&m_desc[0..7], &[-1, 0, 0, 0, 0, -1, -1]);
    assert_eq!(&m_desc[7..14], &[-1, 0, 0, 0, 0, -1, -1]);
    assert_eq!(&m_desc[14..21], &[-1, -1, -1, -1, -1, -1, -1]);
}

#[test]
fn test_polar_caps_open_and_closed_both_lon_conventions() {
    // 1) Open South Pole coastline loop around -65° (with a Ross-like bay to -75° between 170° and 190°).
    let mut b1 = RegionArenaBuilder::new();
    let xs_open = [-180.0, -90.0, 0.0, 90.0, 165.0, 170.0, -170.0, -165.0];
    let ys_open = [-65.0, -65.0, -65.0, -65.0, -65.0, -75.0, -75.0, -65.0];
    assert_eq!(infer_pole_mode(&xs_open, &ys_open), PoleMode::South);
    b1.push_region(1, "AntOpen", "AQ1", None, &[(&xs_open, &ys_open, vec![])])
        .unwrap();
    let reg_open = PreparedRegions::new(b1.build()).unwrap();

    // 2) Explicitly closed Antarctica polygon in [-180, 180] touching -90°.
    let xs_closed = [
        -180.0, -90.0, 0.0, 90.0, 165.0, 170.0, 180.0, 180.0, -180.0, -180.0, -170.0, -165.0,
    ];
    let ys_closed = [
        -65.0, -65.0, -65.0, -65.0, -65.0, -75.0, -75.0, -90.0, -90.0, -75.0, -75.0, -65.0,
    ];
    let mut arena2 = RegionArena::new();
    arena2.lons.extend_from_slice(&xs_closed);
    arena2.lats.extend_from_slice(&ys_closed);
    arena2.rings.push(RingMeta {
        vertex_start: 0,
        vertex_len: xs_closed.len() as u32,
        is_hole: false,
        bbox: BBox::new(-180.0, -90.0, 180.0, -65.0),
    });
    arena2.parts.push(PolygonPart {
        region_idx: 0,
        ring_start: 0,
        ring_count: 1,
        bbox: BBox::new(-180.0, -90.0, 180.0, -65.0),
        pole_mode: PoleMode::South,
        crosses_antimeridian: false,
    });
    arena2.regions.push(RegionRecord {
        number: 1,
        name: "AntClosed".into(),
        abbrev: "AQ2".into(),
        iso_a3: None,
        part_start: 0,
        part_count: 1,
        bbox: BBox::new(-180.0, -90.0, 180.0, -65.0),
        centroid_lon: 0.0,
        centroid_lat: -80.0,
    });
    let reg_closed = PreparedRegions::new(arena2).unwrap();

    let lon_180 = [-180.0, -175.0, -90.0, 0.0, 175.0, 180.0];
    let lon_360 = [0.0, 90.0, 175.0, 180.0, 185.0, 270.0];
    let lat = [-90.0, -80.0, -70.0, -60.0];
    let opts = MaskOptions::default();

    for reg in [&reg_open, &reg_closed] {
        let m180 = reg.mask_rectilinear_i32(&lon_180, &lat, opts).unwrap();
        // lat = -90.0: ALL longitudes inside! (solves regionmask#475 / #487)
        assert_eq!(&m180[0..6], &[0, 0, 0, 0, 0, 0]);
        // lat = -80.0: ALL longitudes inside!
        assert_eq!(&m180[6..12], &[0, 0, 0, 0, 0, 0]);
        // lat = -70.0: bay between 170 and 190 (-170) is outside!
        // lon = [-180, -175, -90, 0, 175, 180] -> -180, -175, 175, 180 are in bay => -1
        assert_eq!(&m180[12..18], &[-1, -1, 0, 0, -1, -1]);
        // lat = -60.0: ALL outside!
        assert_eq!(&m180[18..24], &[-1, -1, -1, -1, -1, -1]);

        let m360 = reg.mask_rectilinear_i32(&lon_360, &lat, opts).unwrap();
        assert_eq!(&m360[0..6], &[0, 0, 0, 0, 0, 0]);
        assert_eq!(&m360[6..12], &[0, 0, 0, 0, 0, 0]);
        // lon = [0, 90, 175, 180, 185, 270] at -70 -> 175, 180, 185 in bay => -1
        assert_eq!(&m360[12..18], &[0, 0, -1, -1, -1, 0]);
        assert_eq!(&m360[18..24], &[-1, -1, -1, -1, -1, -1]);
    }
}

#[test]
fn test_fractional_planar_and_spherical_exact_area_preservation() {
    // Diagonal triangle spanning (0, 0) -> (40, 0) -> (20, 60) with a hole [15, 25] x [10, 20].
    let mut builder = RegionArenaBuilder::new();
    let ext_x = [0.0, 40.0, 20.0];
    let ext_y = [0.0, 0.0, 60.0];
    let hole_x = [15.0, 25.0, 25.0, 15.0];
    let hole_y = [10.0, 10.0, 20.0, 20.0];
    builder
        .push_region(
            0,
            "TriHole",
            "TH",
            None,
            &[(&ext_x, &ext_y, vec![(&hole_x, &hole_y)])],
        )
        .unwrap();
    let regions = PreparedRegions::new(builder.build()).unwrap();

    // Non-uniform grid covering [-10, 50] x [-10, 70]
    let lon: Vec<f64> = (0..12).map(|i| -7.5 + (i as f64) * 5.0).collect(); // cell edges [-10, -5, ..., 50]
    let lat: Vec<f64> = (0..16).map(|i| -7.5 + (i as f64) * 5.0).collect(); // cell edges [-10, -5, ..., 70]
    let lon_edges = infer_cell_edges(&lon, None).unwrap();
    let lat_edges = infer_cell_edges(&lat, Some((-90.0, 90.0))).unwrap();

    // 1. Planar exact area preservation
    let frac_planar = regions
        .mask_rectilinear_3d_frac(
            &lon,
            &lat,
            MaskOptions {
                area_mode: AreaMode::Planar,
                ..Default::default()
            },
        )
        .unwrap();
    let mut total_planar = 0.0_f64;
    for (r, &(cy0, cy1)) in lat_edges.iter().enumerate() {
        for (c, &(cx0, cx1)) in lon_edges.iter().enumerate() {
            let f = frac_planar[r * lon.len() + c] as f64;
            assert!((0.0..=1.0).contains(&f));
            total_planar += f * (cx1 - cx0) * (cy1 - cy0);
        }
    }
    let expected_planar = 0.5 * 40.0 * 60.0 - 10.0 * 10.0; // 1200 - 100 = 1100
    assert!(
        (total_planar - expected_planar).abs() < 1e-3,
        "planar area mismatch: got {total_planar}, expected {expected_planar}"
    );

    // 2. Spherical (y = sin(lat)) exact area preservation
    let frac_sph = regions
        .mask_rectilinear_3d_frac(
            &lon,
            &lat,
            MaskOptions {
                area_mode: AreaMode::Spherical,
                ..Default::default()
            },
        )
        .unwrap();
    let deg2rad = PI / 180.0;
    let mut total_sph = 0.0_f64;
    for (r, &(cy0, cy1)) in lat_edges.iter().enumerate() {
        let dsin = (cy1 * deg2rad).sin() - (cy0 * deg2rad).sin();
        for (c, &(cx0, cx1)) in lon_edges.iter().enumerate() {
            let f = frac_sph[r * lon.len() + c] as f64;
            assert!((0.0..=1.0).contains(&f));
            total_sph += f * ((cx1 - cx0) * deg2rad * dsin);
        }
    }
    let expected_sph = ring_spherical_signed_area(&ext_x, &ext_y).abs()
        - ring_spherical_signed_area(&hole_x, &hole_y).abs();
    assert!(
        (total_sph - expected_sph).abs() < 1e-6,
        "spherical area mismatch: got {total_sph}, expected {expected_sph}"
    );

    // Verify sparse fractional matches dense fractional 1:1
    let sparse_frac = regions
        .mask_rectilinear_3d_sparse(
            &lon,
            &lat,
            true,
            MaskOptions {
                area_mode: AreaMode::Spherical,
                ..Default::default()
            },
        )
        .unwrap();
    let sw = sparse_frac.weights.as_ref().unwrap();
    for (&cell, &w) in sparse_frac.cell_indices.iter().zip(sw.iter()) {
        assert!((frac_sph[cell as usize] - w).abs() < 1e-7);
    }
}

#[test]
fn test_curvilinear_8x8_tiles_and_unstructured_grid() {
    let regions = build_box_regions(&[
        (0, "West", BBox::new(10.0, 10.0, 30.0, 30.0)),
        (1, "Inner", BBox::new(15.0, 15.0, 20.0, 20.0)),
    ]);

    // 20x20 curvilinear rotated grid
    let n_lat = 20;
    let n_lon = 20;
    let mut lon2d = Vec::with_capacity(n_lat * n_lon);
    let mut lat2d = Vec::with_capacity(n_lat * n_lon);
    for r in 0..n_lat {
        for c in 0..n_lon {
            lon2d.push(5.0 + (c as f64) * 1.5 + (r as f64) * 0.25);
            lat2d.push(5.0 + (r as f64) * 1.5 - (c as f64) * 0.1);
        }
    }

    let opts = MaskOptions {
        use_overlap_resolution: true,
        ..Default::default()
    };
    let curvi = regions
        .mask_curvilinear_i32(&lon2d, &lat2d, (n_lat, n_lon), opts)
        .unwrap();
    let unstr = regions.mask_unstructured_i32(&lon2d, &lat2d, opts).unwrap();
    assert_eq!(curvi, unstr);

    // Point at (18.0, 18.0) must resolve to Inner (region 1, smaller bbox area)
    let mut found_inner = false;
    for i in 0..curvi.len() {
        if lon2d[i] > 15.0 && lon2d[i] <= 20.0 && lat2d[i] > 15.0 && lat2d[i] <= 20.0 {
            assert_eq!(curvi[i], 1);
            found_inner = true;
        }
    }
    assert!(found_inner);
}

#[test]
fn test_fused_reduction_plan_f32_f64_cos_lat_and_nan() {
    let regions = build_box_regions(&[
        (0, "A", BBox::new(0.0, 0.0, 20.0, 60.0)),
        (1, "B", BBox::new(20.0, 0.0, 40.0, 60.0)),
    ]);
    let lon = [5.0, 15.0, 25.0, 35.0];
    let lat = [10.0, 50.0]; // 2 x 4 = 8 cells; region A covers cols 0,1; B covers cols 2,3

    // Build reusable plan with cos(lat) weights
    let plan = regions
        .build_rectilinear_reduction_plan(&lon, &lat, None, false, true, MaskOptions::default())
        .unwrap();

    // Two timesteps (leading_len = 2), f32 data with NaNs
    let data_f32: Vec<f32> = vec![
        // t = 0: lat=10 -> [10, 20, 100, NaN], lat=50 -> [30, NaN, 200, 300]
        10.0, 20.0, 100.0, f32::NAN, 30.0, f32::NAN, 200.0, 300.0,
        // t = 1: all NaN in A, valid in B
        f32::NAN, f32::NAN, 4.0, 6.0, f32::NAN, f32::NAN, 8.0, 10.0,
    ];

    let means = plan.reduce_f32(&data_f32, 2, ReductionKind::Mean, false).unwrap();
    let w10 = (10.0_f64 * PI / 180.0).cos();
    let w50 = (50.0_f64 * PI / 180.0).cos();

    let expected_a_t0 = (10.0 * w10 + 20.0 * w10 + 30.0 * w50) / (2.0 * w10 + w50);
    let expected_b_t0 = (100.0 * w10 + 200.0 * w50 + 300.0 * w50) / (w10 + 2.0 * w50);
    let expected_b_t1 = (4.0 * w10 + 6.0 * w10 + 8.0 * w50 + 10.0 * w50) / (2.0 * w10 + 2.0 * w50);

    assert!((means[0] - expected_a_t0).abs() < 1e-12);
    assert!((means[1] - expected_b_t0).abs() < 1e-12);
    assert!(means[2].is_nan());
    assert!((means[3] - expected_b_t1).abs() < 1e-12);

    let counts = plan.reduce_f32(&data_f32, 2, ReductionKind::Count, true).unwrap();
    assert_eq!(counts, vec![3.0, 3.0, 0.0, 4.0]);

    // Test frozen reduce_rectilinear_f64 with 1D lat weights
    let data_f64: Vec<f64> = data_f32.iter().map(|&v| v as f64).collect();
    let lat_weights = [w10, w50];
    let sums = regions
        .reduce_rectilinear_f64(
            &data_f64,
            2,
            &lon,
            &lat,
            Some(&lat_weights),
            ReductionKind::Sum,
            MaskOptions::default(),
        )
        .unwrap();
    assert!((sums[0] - (30.0 * w10 + 30.0 * w50)).abs() < 1e-12);
    assert_eq!(sums[2], 0.0);
}

#[test]
fn test_gcj02_roundtrip_and_bbox_union() {
    // Beijing WGS-84 coordinate
    let (w_lon, w_lat) = (116.397128, 39.916527);
    let (g_lon, g_lat) = wgs84_to_gcj02(w_lon, w_lat);
    assert!((g_lon - w_lon).abs() > 1e-3);
    assert!((g_lat - w_lat).abs() > 1e-4);

    let (rt_lon, rt_lat) = gcj02_to_wgs84(g_lon, g_lat);
    assert!((rt_lon - w_lon).abs() < 1e-10);
    assert!((rt_lat - w_lat).abs() < 1e-10);

    // Outside China -> identity
    assert_eq!(wgs84_to_gcj02(-74.0, 40.7), (-74.0, 40.7));
    assert_eq!(gcj02_to_wgs84(-74.0, 40.7), (-74.0, 40.7));

    let u = union_bboxes(&[BBox::new(0.0, 10.0, 5.0, 20.0), BBox::new(3.0, 5.0, 12.0, 15.0)])
        .unwrap();
    assert_eq!(u, BBox::new(0.0, 5.0, 12.0, 20.0));
}

#[test]
fn test_yslab_high_vertex_circle_parallel_and_polar_fractional() {
    // 120-vertex circle centered at (20, 30) with radius 15 -> triggers Y-slab edge index (> 32 edges).
    let n_v = 120usize;
    let mut xs = Vec::with_capacity(n_v);
    let mut ys = Vec::with_capacity(n_v);
    for i in 0..n_v {
        let theta = 2.0 * PI * (i as f64) / (n_v as f64);
        xs.push(20.0 + 15.0 * theta.cos());
        ys.push(30.0 + 15.0 * theta.sin());
    }
    let mut builder = RegionArenaBuilder::new();
    builder
        .push_region(1, "Circle", "C", None, &[(&xs, &ys, vec![])])
        .unwrap();
    let regions = PreparedRegions::new(builder.build()).unwrap();

    // 72x144 grid (>= 64 rows -> exercises parallel scanline & parallel fractional)
    let lon: Vec<f64> = (0..144).map(|c| -178.75 + (c as f64) * 2.5).collect();
    let lat: Vec<f64> = (0..72).map(|r| -88.75 + (r as f64) * 2.5).collect();

    let par_i32 = regions
        .mask_rectilinear_i32(
            &lon,
            &lat,
            MaskOptions {
                parallel: true,
                ..Default::default()
            },
        )
        .unwrap();
    let seq_i32 = regions
        .mask_rectilinear_i32(
            &lon,
            &lat,
            MaskOptions {
                parallel: false,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(par_i32, seq_i32);

    // Unstructured point-in-polygon must agree 100% with rectilinear scanline
    let mut grid_lon = Vec::with_capacity(lat.len() * lon.len());
    let mut grid_lat = Vec::with_capacity(lat.len() * lon.len());
    for &y in &lat {
        for &x in &lon {
            grid_lon.push(x);
            grid_lat.push(y);
        }
    }
    let unstr = regions
        .mask_unstructured_i32(&grid_lon, &grid_lat, MaskOptions::default())
        .unwrap();
    assert_eq!(par_i32, unstr);

    // Parallel fractional vs sequential fractional
    let par_frac = regions
        .mask_rectilinear_3d_frac(
            &lon,
            &lat,
            MaskOptions {
                area_mode: AreaMode::Spherical,
                parallel: true,
                ..Default::default()
            },
        )
        .unwrap();
    let seq_frac = regions
        .mask_rectilinear_3d_frac(
            &lon,
            &lat,
            MaskOptions {
                area_mode: AreaMode::Spherical,
                parallel: false,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(par_frac, seq_frac);

    // North Pole cap fractional area preservation (lat >= 70°N)
    let mut pb = RegionArenaBuilder::new();
    let n_xs = [-180.0, -90.0, 0.0, 90.0, 179.0];
    let n_ys = [70.0, 70.0, 70.0, 70.0, 70.0];
    pb.push_region(1, "ArcticCap", "ARC", None, &[(&n_xs, &n_ys, vec![])])
        .unwrap();
    let arctic = PreparedRegions::new(pb.build()).unwrap();
    assert_eq!(arctic.arena().parts[0].pole_mode, PoleMode::North);

    let arctic_frac = arctic
        .mask_rectilinear_3d_frac(
            &lon,
            &lat,
            MaskOptions {
                area_mode: AreaMode::Spherical,
                ..Default::default()
            },
        )
        .unwrap();
    let lon_edges = infer_cell_edges(&lon, None).unwrap();
    let lat_edges = infer_cell_edges(&lat, Some((-90.0, 90.0))).unwrap();
    let deg2rad = PI / 180.0;
    let mut sph_area = 0.0_f64;
    for (r, &(cy0, cy1)) in lat_edges.iter().enumerate() {
        let dsin = (cy1 * deg2rad).sin() - (cy0 * deg2rad).sin();
        for (c, &(cx0, cx1)) in lon_edges.iter().enumerate() {
            sph_area += (arctic_frac[r * lon.len() + c] as f64) * ((cx1 - cx0) * deg2rad * dsin);
        }
    }
    // Exact spherical cap area above 70°N = 2*pi*(1 - sin(70°))
    let expected_cap = 2.0 * PI * (1.0 - (70.0 * deg2rad).sin());
    assert!(
        (sph_area - expected_cap).abs() < 1e-5,
        "arctic cap spherical area mismatch: got {sph_area}, expected {expected_cap}"
    );
}

#[test]
fn test_region_union_and_unstructured_reduction_into() {
    let base = build_box_regions(&[
        (1, "Left", BBox::new(0.0, 0.0, 10.0, 10.0)),
        (2, "Right", BBox::new(10.0, 0.0, 20.0, 10.0)),
    ]);
    let mut ub = RegionArenaBuilder::new();
    ub.push_region_union(base.arena(), &[0, 1], 10, "Merged", "MRG", None)
        .unwrap();
    let merged = PreparedRegions::new(ub.build()).unwrap();

    let u_lon = [5.0, 15.0, 25.0];
    let u_lat = [5.0, 5.0, 5.0];
    let plan = merged
        .build_unstructured_reduction_plan(&u_lon, &u_lat, None, false, MaskOptions::default())
        .unwrap();
    let data = [2.0_f32, 8.0_f32, 100.0_f32, 4.0_f32, f32::NAN, 200.0_f32];
    let mut out = vec![0.0_f64; 2];
    plan.reduce_f32_into(&data, 2, ReductionKind::Mean, &mut out, false)
        .unwrap();
    assert_eq!(out, vec![5.0, 4.0]);
}

#[test]
fn test_into_apis_and_single_timestep_large_nnz_parallel_reduce() {
    let regions = build_box_regions(&[(0, "Huge", BBox::new(-100.0, -50.0, 100.0, 50.0))]);
    let lon: Vec<f64> = (0..360).map(|c| -179.5 + (c as f64)).collect();
    let lat: Vec<f64> = (0..180).map(|r| -89.5 + (r as f64)).collect();
    let opts = MaskOptions::default();

    let mut buf_i32 = vec![999i32; lon.len() * lat.len()];
    regions
        .mask_rectilinear_i32_into(&lon, &lat, opts, &mut buf_i32)
        .unwrap();
    assert_eq!(
        buf_i32,
        regions.mask_rectilinear_i32(&lon, &lat, opts).unwrap()
    );

    let mut buf_bool = vec![255u8; lon.len() * lat.len()];
    regions
        .mask_rectilinear_3d_bool_into(&lon, &lat, opts, &mut buf_bool)
        .unwrap();
    assert_eq!(
        buf_bool,
        regions.mask_rectilinear_3d_bool(&lon, &lat, opts).unwrap()
    );

    let mut buf_frac = vec![9.0f32; lon.len() * lat.len()];
    regions
        .mask_rectilinear_3d_frac_into(&lon, &lat, opts, &mut buf_frac)
        .unwrap();
    assert_eq!(
        buf_frac,
        regions.mask_rectilinear_3d_frac(&lon, &lat, opts).unwrap()
    );

    // Single timestep (leading_len == 1) with nnz = 200 * 100 = 20_000 >= 16_384
    let plan = regions
        .build_rectilinear_reduction_plan(&lon, &lat, None, false, true, opts)
        .unwrap();
    assert!(plan.nnz() >= 16_384);
    let data: Vec<f64> = (0..lon.len() * lat.len())
        .map(|i| ((i % 97) as f64) * 0.5)
        .collect();
    let par_mean = plan.reduce_f64(&data, 1, ReductionKind::Mean, true).unwrap();
    let seq_mean = plan
        .reduce_f64(&data, 1, ReductionKind::Mean, false)
        .unwrap();
    assert!((par_mean[0] - seq_mean[0]).abs() < 1e-12);

    let par_sum = plan.reduce_f64(&data, 1, ReductionKind::Sum, true).unwrap();
    let seq_sum = plan.reduce_f64(&data, 1, ReductionKind::Sum, false).unwrap();
    assert!((par_sum[0] - seq_sum[0]).abs() < 1e-8);

    let par_cnt = plan
        .reduce_f64(&data, 1, ReductionKind::Count, true)
        .unwrap();
    let seq_cnt = plan
        .reduce_f64(&data, 1, ReductionKind::Count, false)
        .unwrap();
    assert_eq!(par_cnt, seq_cnt);
}
