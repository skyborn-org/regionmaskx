use std::f64::consts::{FRAC_1_SQRT_2, PI};

use regionmaskx_core::geometry::{
    align_hole_lons_to_exterior_branch, infer_cell_edges, infer_pole_mode, ring_signed_area,
    ring_spherical_signed_area, union_bboxes, unwrap_nonpolar_ring_lons,
};
use regionmaskx_core::healpix::{
    healpix_centers, max_pixel_radius_deg, nest2ring, npix, pix2ang_nest, pix2ang_ring,
    pixel_corners_nest, pixel_corners_ring, ring2nest, MAX_NSIDE,
};
use regionmaskx_core::{
    bitpacked_any, bitpacked_count, bitpacked_to_2d_i32, bitpacked_to_u64,
    curvilinear_quad_areas_km2, fill_coastal_halo_f32, fill_coastal_halo_f64, gcj02_to_wgs84,
    healpix_cell_area_km2, infer_curvilinear_bounds, pack_bool_3d, polygonize_2d_mask,
    polygonize_2d_mask_to_arena, read_fgb_bytes, rectilinear_cell_areas_km2, reduce_cell_samples,
    unpack_bitpacked_3d, unpack_bitpacked_region, wgs84_to_gcj02, write_fgb_polygons, AreaMode,
    BBox, CoreError, EdgeRule, FgbPropValue, MaskOptions, MomentAccum, PoleMode, PolygonPart,
    PreparedRegions, ReductionKind, ReductionPlan, RegionArena, RegionArenaBuilder, RegionRecord,
    RingMeta, EARTH_RADIUS_KM,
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
    let inc3d = regions
        .mask_rectilinear_3d_bool(&lon, &lat, inc_opts)
        .unwrap();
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
        10.0,
        20.0,
        100.0,
        f32::NAN,
        30.0,
        f32::NAN,
        200.0,
        300.0,
        // t = 1: all NaN in A, valid in B
        f32::NAN,
        f32::NAN,
        4.0,
        6.0,
        f32::NAN,
        f32::NAN,
        8.0,
        10.0,
    ];

    let means = plan
        .reduce_f32(&data_f32, 2, ReductionKind::Mean, false)
        .unwrap();
    let w10 = (10.0_f64 * PI / 180.0).cos();
    let w50 = (50.0_f64 * PI / 180.0).cos();

    let expected_a_t0 = (10.0 * w10 + 20.0 * w10 + 30.0 * w50) / (2.0 * w10 + w50);
    let expected_b_t0 = (100.0 * w10 + 200.0 * w50 + 300.0 * w50) / (w10 + 2.0 * w50);
    let expected_b_t1 = (4.0 * w10 + 6.0 * w10 + 8.0 * w50 + 10.0 * w50) / (2.0 * w10 + 2.0 * w50);

    assert!((means[0] - expected_a_t0).abs() < 1e-12);
    assert!((means[1] - expected_b_t0).abs() < 1e-12);
    assert!(means[2].is_nan());
    assert!((means[3] - expected_b_t1).abs() < 1e-12);

    let counts = plan
        .reduce_f32(&data_f32, 2, ReductionKind::Count, true)
        .unwrap();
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

    let u = union_bboxes(&[
        BBox::new(0.0, 10.0, 5.0, 20.0),
        BBox::new(3.0, 5.0, 12.0, 15.0),
    ])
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
    let par_mean = plan
        .reduce_f64(&data, 1, ReductionKind::Mean, true)
        .unwrap();
    let seq_mean = plan
        .reduce_f64(&data, 1, ReductionKind::Mean, false)
        .unwrap();
    assert!((par_mean[0] - seq_mean[0]).abs() < 1e-12);

    let par_sum = plan.reduce_f64(&data, 1, ReductionKind::Sum, true).unwrap();
    let seq_sum = plan
        .reduce_f64(&data, 1, ReductionKind::Sum, false)
        .unwrap();
    assert!((par_sum[0] - seq_sum[0]).abs() < 1e-8);

    let par_cnt = plan
        .reduce_f64(&data, 1, ReductionKind::Count, true)
        .unwrap();
    let seq_cnt = plan
        .reduce_f64(&data, 1, ReductionKind::Count, false)
        .unwrap();
    assert_eq!(par_cnt, seq_cnt);
}

#[test]
fn test_rectilinear_3d_bool_and_frac_active_drop_parity() {
    // 10 regions: some active, some bbox-disjoint, some bbox-overlapping yet hitting 0 grid points.
    let mut b = RegionArenaBuilder::new();
    // 0: Disjoint far west
    b.push_region(
        0,
        "FarWest",
        "FW",
        None,
        &[(
            &[-100.0, -90.0, -90.0, -100.0],
            &[0.0, 0.0, 10.0, 10.0],
            vec![],
        )],
    )
    .unwrap();
    // 1: Active box in [0, 20] x [0, 20]
    b.push_region(
        1,
        "Active1",
        "A1",
        None,
        &[(&[0.0, 20.0, 20.0, 0.0], &[0.0, 0.0, 20.0, 20.0], vec![])],
    )
    .unwrap();
    // 2: BBox overlaps grid [0..40], yet tiny island strictly between grid points (5.2..5.4)
    b.push_region(
        2,
        "BetweenGrid",
        "BG",
        None,
        &[(&[5.2, 5.4, 5.4, 5.2], &[5.2, 5.2, 5.4, 5.4], vec![])],
    )
    .unwrap();
    // 3: Active diagonal triangle
    b.push_region(
        3,
        "ActiveTri",
        "A3",
        None,
        &[(&[15.0, 35.0, 25.0], &[10.0, 10.0, 30.0], vec![])],
    )
    .unwrap();
    // 4..9: Disjoint regions to exercise parallel n_regions >= 8 paths
    for idx in 4..10 {
        let x0 = 100.0 + (idx as f64) * 5.0;
        b.push_region(
            idx,
            format!("Empty{idx}"),
            format!("E{idx}"),
            None,
            &[(&[x0, x0 + 2.0, x0 + 2.0, x0], &[0.0, 0.0, 2.0, 2.0], vec![])],
        )
        .unwrap();
    }
    let regions = PreparedRegions::new(b.build()).unwrap();

    let lon: Vec<f64> = (0..40).map(|i| 0.5 + (i as f64)).collect();
    let lat: Vec<f64> = (0..36).map(|i| 0.5 + (i as f64)).collect();
    let plane = lat.len() * lon.len();

    for parallel in [false, true] {
        for rule in [
            EdgeRule::Regionmask,
            EdgeRule::Inclusive,
            EdgeRule::AllTouched,
        ] {
            let opts = MaskOptions {
                edge_rule: rule,
                area_mode: AreaMode::Spherical,
                parallel,
                ..Default::default()
            };

            let dense_bool = regions.mask_rectilinear_3d_bool(&lon, &lat, opts).unwrap();
            let (active_b, packed_b) = regions
                .mask_rectilinear_3d_bool_active(&lon, &lat, opts)
                .unwrap();

            let expected_active_b: Vec<usize> = (0..regions.len())
                .filter(|&r| {
                    dense_bool[r * plane..(r + 1) * plane]
                        .iter()
                        .any(|&v| v != 0)
                })
                .collect();
            assert_eq!(
                active_b, expected_active_b,
                "bool active mismatch for {rule:?}"
            );
            assert_eq!(packed_b.len(), active_b.len() * plane);
            for (k, &r) in active_b.iter().enumerate() {
                assert_eq!(
                    &packed_b[k * plane..(k + 1) * plane],
                    &dense_bool[r * plane..(r + 1) * plane]
                );
            }

            let dense_frac = regions.mask_rectilinear_3d_frac(&lon, &lat, opts).unwrap();
            let (active_f, packed_f) = regions
                .mask_rectilinear_3d_frac_active(&lon, &lat, opts)
                .unwrap();
            let expected_active_f: Vec<usize> = (0..regions.len())
                .filter(|&r| {
                    dense_frac[r * plane..(r + 1) * plane]
                        .iter()
                        .any(|&v| v > 0.0)
                })
                .collect();
            assert_eq!(
                active_f, expected_active_f,
                "frac active mismatch for {rule:?}"
            );
            assert_eq!(packed_f.len(), active_f.len() * plane);
            for (k, &r) in active_f.iter().enumerate() {
                assert_eq!(
                    &packed_f[k * plane..(k + 1) * plane],
                    &dense_frac[r * plane..(r + 1) * plane]
                );
            }
        }
    }

    // Dirty buffer test on _into APIs with < 8 regions and large plane (row-parallel zeroing)
    let single = build_box_regions(&[(0, "Only", BBox::new(5.0, 5.0, 15.0, 15.0))]);
    let big_lon: Vec<f64> = (0..100).map(|i| (i as f64) * 0.5).collect();
    let big_lat: Vec<f64> = (0..70).map(|i| (i as f64) * 0.5).collect();
    let big_plane = big_lon.len() * big_lat.len();
    let opts = MaskOptions {
        parallel: true,
        area_mode: AreaMode::Spherical,
        ..Default::default()
    };
    let mut dirty_b = vec![255u8; big_plane];
    single
        .mask_rectilinear_3d_bool_into(&big_lon, &big_lat, opts, &mut dirty_b)
        .unwrap();
    let (act_s_b, pack_s_b) = single
        .mask_rectilinear_3d_bool_active(&big_lon, &big_lat, opts)
        .unwrap();
    assert_eq!(act_s_b, vec![0]);
    assert_eq!(dirty_b, pack_s_b);

    let mut dirty_f = vec![99.0f32; big_plane];
    single
        .mask_rectilinear_3d_frac_into(&big_lon, &big_lat, opts, &mut dirty_f)
        .unwrap();
    let (act_s_f, pack_s_f) = single
        .mask_rectilinear_3d_frac_active(&big_lon, &big_lat, opts)
        .unwrap();
    assert_eq!(act_s_f, vec![0]);
    assert_eq!(dirty_f, pack_s_f);
}

#[test]
fn test_curvilinear_8x8_arbitrary_polygon_fast_fill_and_3d_overlaps() {
    // Non-rectangular polygon with a hole + overlapping triangle to exercise:
    // 1) arbitrary-polygon 8x8 tile fast-fill (including hole-edge exclusion)
    // 2) overlapping lowest-rank tile fast-fill
    // 3) native 3D curvilinear & unstructured overlap-preserving masks
    // 4) build_curvilinear_reduction_plan parity with build_unstructured_reduction_plan
    let mut b = RegionArenaBuilder::new();
    // Region 0: Large octagon [0..40] x [0..40] with hole [15..25] x [15..25]
    let oct_x = [10.0, 30.0, 40.0, 40.0, 30.0, 10.0, 0.0, 0.0];
    let oct_y = [0.0, 0.0, 10.0, 30.0, 40.0, 40.0, 30.0, 10.0];
    let hole_x = [15.0, 25.0, 25.0, 15.0];
    let hole_y = [15.0, 15.0, 25.0, 25.0];
    b.push_region(
        0,
        "OctHole",
        "OH",
        None,
        &[(&oct_x, &oct_y, vec![(&hole_x, &hole_y)])],
    )
    .unwrap();
    // Region 1: Smaller rotated diamond overlapping inside [5..20] x [5..20]
    let dia_x = [12.5, 20.0, 12.5, 5.0];
    let dia_y = [5.0, 12.5, 20.0, 12.5];
    b.push_region(1, "Diamond", "DM", None, &[(&dia_x, &dia_y, vec![])])
        .unwrap();
    let regions = PreparedRegions::new(b.build()).unwrap();

    // 72x72 curvilinear grid (>= 4096 cells -> exercises parallel path as well)
    let n_lat = 72usize;
    let n_lon = 72usize;
    let total = n_lat * n_lon;
    let mut lon2d = Vec::with_capacity(total);
    let mut lat2d = Vec::with_capacity(total);
    for r in 0..n_lat {
        for c in 0..n_lon {
            lon2d.push(-2.0 + (c as f64) * 0.65 + (r as f64) * 0.05);
            lat2d.push(-2.0 + (r as f64) * 0.65 - (c as f64) * 0.03);
        }
    }

    for use_ov in [true, false] {
        for parallel in [false, true] {
            let opts = MaskOptions {
                use_overlap_resolution: use_ov,
                parallel,
                ..Default::default()
            };
            let curvi_i32 = regions
                .mask_curvilinear_i32(&lon2d, &lat2d, (n_lat, n_lon), opts)
                .unwrap();
            let unstr_i32 = regions.mask_unstructured_i32(&lon2d, &lat2d, opts).unwrap();
            assert_eq!(
                curvi_i32, unstr_i32,
                "2D curvi vs unstr mismatch (use_ov={use_ov})"
            );

            let curvi_3d = regions
                .mask_curvilinear_3d_bool(&lon2d, &lat2d, (n_lat, n_lon), opts)
                .unwrap();
            let unstr_3d = regions
                .mask_unstructured_3d_bool(&lon2d, &lat2d, opts)
                .unwrap();
            assert_eq!(curvi_3d, unstr_3d, "3D curvi vs unstr mismatch");

            // Check overlap preservation at points inside both OctHole and Diamond (e.g. around (10, 12))
            let mut found_overlap = false;
            for i in 0..total {
                let in_r0 = curvi_3d[i];
                let in_r1 = curvi_3d[total + i];
                if in_r0 == 1 && in_r1 == 1 {
                    found_overlap = true;
                    // In 2D: use_ov=true -> smaller bbox (Diamond = 1) wins; use_ov=false -> index 0 wins.
                    assert_eq!(curvi_i32[i], if use_ov { 1 } else { 0 });
                }
            }
            assert!(found_overlap);
        }
    }

    // Verify build_curvilinear_reduction_plan parity with build_unstructured_reduction_plan
    let opts = MaskOptions::default();
    let weights: Vec<f64> = (0..total).map(|i| 1.0 + ((i % 7) as f64) * 0.1).collect();
    let plan_c = regions
        .build_curvilinear_reduction_plan(
            &lon2d,
            &lat2d,
            (n_lat, n_lon),
            Some(&weights),
            true,
            opts,
        )
        .unwrap();
    let plan_u = regions
        .build_unstructured_reduction_plan(&lon2d, &lat2d, Some(&weights), true, opts)
        .unwrap();
    assert_eq!(plan_c, plan_u);

    let data_f32: Vec<f32> = (0..2 * total)
        .map(|i| {
            if i % 19 == 0 {
                f32::NAN
            } else {
                (i % 41) as f32 * 0.25
            }
        })
        .collect();
    let data_f64: Vec<f64> = data_f32.iter().map(|&v| v as f64).collect();
    for kind in [
        ReductionKind::Mean,
        ReductionKind::Sum,
        ReductionKind::Count,
    ] {
        let rc = plan_c.reduce_f32(&data_f32, 2, kind, true).unwrap();
        let ru = plan_u.reduce_f64(&data_f64, 2, kind, false).unwrap();
        for (a, b) in rc.iter().zip(ru.iter()) {
            assert!((a - b).abs() < 1e-10);
        }
    }
}

#[test]
fn test_shared_boundaries_collinear_vertices_and_overlap_tie_breaking() {
    // 1) Shared horizontal, vertical, sloped diagonal edges (opposite winding), triple junction,
    //    and collinear intermediate vertices.
    let mut b = RegionArenaBuilder::new();
    // Region 0 (BL): [0, 10] x [0, 10] with collinear vertices (5, 10) and (10, 5)
    b.push_region(
        0,
        "BL",
        "BL",
        None,
        &[(
            &[0.0, 10.0, 10.0, 10.0, 5.0, 0.0],
            &[0.0, 0.0, 5.0, 10.0, 10.0, 10.0],
            vec![],
        )],
    )
    .unwrap();
    // Region 1 (BR-lower): triangle (10, 0) -> (20, 0) -> (20, 10) -> (10, 0)? Wait:
    // Split [10, 20] x [0, 10] along diagonal (10, 0) <-> (20, 10) in OPPOSITE winding!
    // Lower-right triangle (CCW): (10, 0) -> (20, 0) -> (20, 10)
    b.push_region(
        1,
        "BR_Low",
        "BRL",
        None,
        &[(&[10.0, 20.0, 20.0], &[0.0, 0.0, 10.0], vec![])],
    )
    .unwrap();
    // Upper-left triangle of BR (CW reversed edge (20, 10) -> (10, 0)): (10, 0) -> (20, 10) -> (10, 10) -> (10, 5)
    b.push_region(
        2,
        "BR_High",
        "BRH",
        None,
        &[(&[20.0, 10.0, 10.0, 10.0], &[10.0, 0.0, 5.0, 10.0], vec![])],
    )
    .unwrap();
    // Region 3 (Top): [0, 20] x [10, 20] sharing horizontal y=10 with BL and BR_High
    b.push_region(
        3,
        "Top",
        "TP",
        None,
        &[(
            &[0.0, 5.0, 10.0, 20.0, 20.0, 0.0],
            &[10.0, 10.0, 10.0, 10.0, 20.0, 20.0],
            vec![],
        )],
    )
    .unwrap();
    let part_reg = PreparedRegions::new(b.build()).unwrap();

    let lon = [0.0, 5.0, 10.0, 13.0, 15.0, 20.0];
    let lat = [0.0, 3.0, 5.0, 10.0, 15.0, 20.0];
    let plane = lon.len() * lat.len();
    let opts = MaskOptions {
        edge_rule: EdgeRule::Regionmask,
        ..Default::default()
    };

    let m2d = part_reg.mask_rectilinear_i32(&lon, &lat, opts).unwrap();
    let m3d = part_reg.mask_rectilinear_3d_bool(&lon, &lat, opts).unwrap();

    let mut g_lon = Vec::with_capacity(plane);
    let mut g_lat = Vec::with_capacity(plane);
    for &y in &lat {
        for &x in &lon {
            g_lon.push(x);
            g_lat.push(y);
        }
    }
    let u2d = part_reg
        .mask_unstructured_i32(&g_lon, &g_lat, opts)
        .unwrap();
    let c2d = part_reg
        .mask_curvilinear_i32(&g_lon, &g_lat, (lat.len(), lon.len()), opts)
        .unwrap();
    assert_eq!(m2d, u2d);
    assert_eq!(m2d, c2d);

    // Every point in (0, 20] x (0, 20] must belong to EXACTLY 1 region (0 gaps, 0 overlaps)!
    for (r, &y) in lat.iter().enumerate() {
        for (c, &x) in lon.iter().enumerate() {
            let idx = r * lon.len() + c;
            let count: u8 = (0..4).map(|reg| m3d[reg * plane + idx]).sum();
            if x > 0.0 && x <= 20.0 && y > 0.0 && y <= 20.0 {
                assert_eq!(count, 1, "partition failed at ({x}, {y}): count={count}");
            } else {
                assert_eq!(count, 0, "outside point hit at ({x}, {y})");
            }
        }
    }
    // Check shared diagonal points (13.0, 3.0) and (15.0, 5.0): must belong to BR_High (region 2)!
    assert_eq!(m2d[6 + 3], 2);
    assert_eq!(m2d[2 * 6 + 4], 2);
    // Triple junction (10.0, 10.0) must belong to BL (region 0)!
    assert_eq!(m2d[3 * 6 + 2], 0);
    // Shared horizontal edge (15.0, 10.0) must belong to BR_High/BR_Low (not Top):
    // Wait: at (15.0, 10.0), diagonal is at x=20, so (10, 20] is BR_High (2)!
    assert_eq!(m2d[3 * 6 + 4], 2);

    // 2) Explicit 4-vertex 360° polar cap boxes without intermediate vertices
    let mut pb = RegionArenaBuilder::new();
    pb.push_region(
        0,
        "SouthBox",
        "SB",
        None,
        &[(
            &[-180.0, 180.0, 180.0, -180.0],
            &[-90.0, -90.0, -70.0, -70.0],
            vec![],
        )],
    )
    .unwrap();
    pb.push_region(
        1,
        "NorthBox",
        "NB",
        None,
        &[(&[0.0, 360.0, 360.0, 0.0], &[70.0, 70.0, 90.0, 90.0], vec![])],
    )
    .unwrap();
    let polar_reg = PreparedRegions::new(pb.build()).unwrap();
    let p_lon_180 = [-180.0, -45.0, 0.0, 90.0, 180.0];
    let p_lon_360 = [0.0, 90.0, 180.0, 270.0, 360.0];
    let p_lat = [-90.0, -80.0, -70.0, 0.0, 70.0, 80.0, 90.0];
    for p_lon in [&p_lon_180, &p_lon_360] {
        let pm = polar_reg.mask_rectilinear_i32(p_lon, &p_lat, opts).unwrap();
        // -90, -80, -70 -> SouthBox (0); 0 -> -1; 70 (bottom edge) -> -1; 80, 90 -> NorthBox (1)
        assert_eq!(&pm[0..5], &[0, 0, 0, 0, 0]);
        assert_eq!(&pm[5..10], &[0, 0, 0, 0, 0]);
        assert_eq!(&pm[10..15], &[0, 0, 0, 0, 0]);
        assert_eq!(&pm[15..20], &[-1, -1, -1, -1, -1]);
        assert_eq!(&pm[20..25], &[-1, -1, -1, -1, -1]);
        assert_eq!(&pm[25..30], &[1, 1, 1, 1, 1]);
        assert_eq!(&pm[30..35], &[1, 1, 1, 1, 1]);
    }

    // 3) Non-polar antimeridian ring with explicit +180 -> -180 seam vertices
    let mut ab = RegionArenaBuilder::new();
    ab.push_region(
        0,
        "Seam",
        "SM",
        None,
        &[(
            &[175.0, 180.0, -180.0, -175.0, -175.0, 175.0],
            &[-10.0, -10.0, -10.0, -10.0, 10.0, 10.0],
            vec![],
        )],
    )
    .unwrap();
    let seam_reg = PreparedRegions::new(ab.build()).unwrap();
    let s_lon = [-180.0, -176.0, 0.0, 176.0, 180.0];
    let s_lat = [0.0];
    let sm = seam_reg.mask_rectilinear_i32(&s_lon, &s_lat, opts).unwrap();
    assert_eq!(sm, vec![0, 0, -1, 0, 0]);

    // 4) Overlapping PRUDENCE-style boxes: use_overlap_resolution = true vs false
    let ov_boxes = build_box_regions(&[
        (0, "Outer", BBox::new(0.0, 0.0, 20.0, 20.0)),
        (1, "Inner", BBox::new(5.0, 5.0, 15.0, 15.0)),
    ]);
    let ov_lon = [2.0, 10.0];
    let ov_lat = [2.0, 10.0];
    let m_res_true = ov_boxes
        .mask_rectilinear_i32(
            &ov_lon,
            &ov_lat,
            MaskOptions {
                use_overlap_resolution: true,
                ..Default::default()
            },
        )
        .unwrap();
    let m_res_false = ov_boxes
        .mask_rectilinear_i32(
            &ov_lon,
            &ov_lat,
            MaskOptions {
                use_overlap_resolution: false,
                ..Default::default()
            },
        )
        .unwrap();
    // (2, 2), (10, 2), (2, 10) are in Outer only -> 0;
    // (10, 10) is in both Outer and Inner: true -> Inner (1, smaller bbox), false -> Outer (0, first index)
    assert_eq!(m_res_true, vec![0, 0, 0, 1]);
    assert_eq!(m_res_false, vec![0, 0, 0, 0]);
}

#[test]
fn test_extended_reductions_std_var_min_max_quantile_and_edge_cases() {
    // 3 regions:
    // 0: 4 cells [10, 20, 30, 40] (with NaN testing across slices)
    // 1: 2 cells [10, 20] with non-uniform weights
    // 2: empty region (disjoint from grid)
    let regions = build_box_regions(&[
        (0, "R0", BBox::new(0.0, 0.0, 40.0, 10.0)),
        (1, "R1", BBox::new(40.0, 0.0, 60.0, 10.0)),
        (2, "Empty", BBox::new(120.0, 0.0, 130.0, 10.0)),
    ]);
    let lon = [5.0, 15.0, 25.0, 35.0, 45.0, 55.0];
    let lat = [5.0];
    let n_cells = lon.len();

    // Unweighted plan
    let plan = regions
        .build_rectilinear_reduction_plan(&lon, &lat, None, false, false, MaskOptions::default())
        .unwrap();

    // 4 leading slices -> exercises parallel leading_len >= 4 path as well
    let data: Vec<f64> = vec![
        // t=0: R0=[10, 20, 30, 40], R1=[100, 200]
        10.0,
        20.0,
        30.0,
        40.0,
        100.0,
        200.0,
        // t=1: R0=[1e9+1, 1e9+2, 1e9+3, NaN], R1=[7.0, NaN] (single finite cell)
        1e9 + 1.0,
        1e9 + 2.0,
        1e9 + 3.0,
        f64::NAN,
        7.0,
        f64::NAN,
        // t=2: all NaN in R0 and R1
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        // t=3: identical values [5, 5, 5, 5], R1=[-3, -1]
        5.0,
        5.0,
        5.0,
        5.0,
        -3.0,
        -1.0,
    ];

    for parallel in [false, true] {
        let mut var0 = vec![0.0; 4 * 3];
        plan.reduce_ext_f64_into(
            &data,
            4,
            ReductionKind::Var { ddof: 0 },
            &mut var0,
            parallel,
        )
        .unwrap();
        let var1 = plan
            .reduce_f64(&data, 4, ReductionKind::Var { ddof: 1 }, parallel)
            .unwrap();
        let std1 = plan
            .reduce_f64(&data, 4, ReductionKind::Std { ddof: 1 }, parallel)
            .unwrap();
        let mins = plan
            .reduce_f64(&data, 4, ReductionKind::Min, parallel)
            .unwrap();
        let maxs = plan
            .reduce_f64(&data, 4, ReductionKind::Max, parallel)
            .unwrap();
        let q50 = plan
            .reduce_f64(&data, 4, ReductionKind::Quantile { q: 0.5 }, parallel)
            .unwrap();
        let q25 = plan
            .reduce_f64(&data, 4, ReductionKind::Quantile { q: 0.25 }, parallel)
            .unwrap();

        // t=0, R0 = [10,20,30,40]: mean=25, var0=125, var1=500/3, std1=sqrt(500/3)
        assert!((var0[0] - 125.0).abs() < 1e-12);
        assert!((var1[0] - 500.0 / 3.0).abs() < 1e-12);
        assert!((std1[0] - (500.0_f64 / 3.0).sqrt()).abs() < 1e-12);
        assert_eq!(mins[0], 10.0);
        assert_eq!(maxs[0], 40.0);
        assert!((q50[0] - 25.0).abs() < 1e-12);
        assert!((q25[0] - 17.5).abs() < 1e-12);

        // t=1, R0 = [1e9+1, 1e9+2, 1e9+3]: numerical stability -> var0 = 2/3, var1 = 1.0
        assert!((var0[3] - 2.0 / 3.0).abs() < 1e-12);
        assert!((var1[3] - 1.0).abs() < 1e-12);
        assert!((std1[3] - 1.0).abs() < 1e-12);

        // t=1, R1 = [7.0]: single cell -> var0=0.0, var1=NaN, std1=NaN, min=max=q50=7.0
        assert_eq!(var0[4], 0.0);
        assert!(var1[4].is_nan());
        assert!(std1[4].is_nan());
        assert_eq!(mins[4], 7.0);
        assert_eq!(maxs[4], 7.0);
        assert_eq!(q50[4], 7.0);

        // t=2: all NaN -> NaN for Var/Std/Min/Max/Quantile
        assert!(var0[6].is_nan());
        assert!(var1[6].is_nan());
        assert!(std1[6].is_nan());
        assert!(mins[6].is_nan());
        assert!(maxs[6].is_nan());
        assert!(q50[6].is_nan());

        // Empty region (idx=2): NaN for Var/Std/Min/Max/Quantile, 0.0 for Sum/Count
        assert!(var0[2].is_nan());
        assert!(std1[2].is_nan());
        assert!(mins[2].is_nan());
        assert!(maxs[2].is_nan());
        assert!(q50[2].is_nan());

        // t=3: R0 constant [5,5,5,5] -> var0=0, var1=0, std1=0
        assert_eq!(var0[9], 0.0);
        assert_eq!(var1[9], 0.0);
        assert_eq!(std1[9], 0.0);
        // R1=[-3, -1]
        assert_eq!(mins[10], -3.0);
        assert_eq!(maxs[10], -1.0);
        assert_eq!(q50[10], -2.0);
    }

    // f32 input via reduce_ext_f32_into
    let data_f32: Vec<f32> = data.iter().map(|&v| v as f32).collect();
    let mut out_f32 = vec![0.0_f64; 4 * 3];
    plan.reduce_ext_f32_into(
        &data_f32,
        4,
        ReductionKind::Quantile { q: 0.9 },
        &mut out_f32,
        true,
    )
    .unwrap();
    // [10,20,30,40] at q=0.9: pos = 2.7 -> 30 + 0.7*10 = 37.0 (in f32 precision)
    assert!((out_f32[0] - 37.0).abs() < 1e-5);

    // Weighted variance & quantile
    let w = [1.0, 2.0, 3.0, 4.0, 1.0, 9.0];
    let w_plan = regions
        .build_rectilinear_reduction_plan(
            &lon,
            &lat,
            Some(&w),
            false,
            false,
            MaskOptions::default(),
        )
        .unwrap();
    let w_slice = &data[..n_cells];
    let w_var0 = w_plan
        .reduce_f64(w_slice, 1, ReductionKind::Var { ddof: 0 }, false)
        .unwrap();
    let w_var1 = w_plan
        .reduce_f64(w_slice, 1, ReductionKind::Var { ddof: 1 }, false)
        .unwrap();
    // R0: x=[10,20,30,40], w=[1,2,3,4], W1=10, W2=30, mu=30, M2=1*400 + 2*100 + 3*0 + 4*100 = 1000
    let exp_w_var0 = 100.0;
    let exp_w_var1 = (10.0 / (100.0 - 30.0)) * 1000.0;
    assert!((w_var0[0] - exp_w_var0).abs() < 1e-12);
    assert!((w_var1[0] - exp_w_var1).abs() < 1e-12);

    // Weighted quantile for R1: x=[100, 200], w=[1, 9], cdf=[0.5, 5.5] / 10 -> q=0.5 -> 190.0
    let w_q50 = w_plan
        .reduce_f64(w_slice, 1, ReductionKind::Quantile { q: 0.5 }, false)
        .unwrap();
    assert!((w_q50[1] - 190.0).abs() < 1e-12);

    // Degenerate weights where sum(w)^2 <= sum(w^2) -> NaN for ddof >= 1
    let mut bad_samples = vec![(10.0, 1.0), (20.0, 1e-20)];
    assert!(
        reduce_cell_samples(&mut bad_samples, ReductionKind::Var { ddof: 1 })
            .unwrap()
            .is_nan()
    );
    assert!(
        reduce_cell_samples(&mut bad_samples, ReductionKind::Std { ddof: 1 })
            .unwrap()
            .is_nan()
    );
    // But ddof=0 is still valid (0.0)
    assert!(
        reduce_cell_samples(&mut bad_samples, ReductionKind::Var { ddof: 0 })
            .unwrap()
            .is_finite()
    );

    // Invalid quantile q must error
    assert!(plan
        .reduce_f64(w_slice, 1, ReductionKind::Quantile { q: -0.01 }, false)
        .is_err());
    assert!(plan
        .reduce_f64(w_slice, 1, ReductionKind::Quantile { q: 1.01 }, false)
        .is_err());
    assert!(plan
        .reduce_f64(w_slice, 1, ReductionKind::Quantile { q: f64::NAN }, false)
        .is_err());

    // Large single-timestep region (nnz >= 16_384) parallel vs sequential for Var/Std/Min/Max/Quantile
    let big_reg = build_box_regions(&[(0, "Big", BBox::new(-100.0, -50.0, 100.0, 50.0))]);
    let big_lon: Vec<f64> = (0..360).map(|c| -179.5 + (c as f64)).collect();
    let big_lat: Vec<f64> = (0..180).map(|r| -89.5 + (r as f64)).collect();
    let big_plan = big_reg
        .build_rectilinear_reduction_plan(
            &big_lon,
            &big_lat,
            None,
            false,
            true,
            MaskOptions::default(),
        )
        .unwrap();
    assert!(big_plan.nnz() >= 16_384);
    let big_data: Vec<f64> = (0..big_lon.len() * big_lat.len())
        .map(|i| {
            if i % 23 == 0 {
                f64::NAN
            } else {
                ((i % 101) as f64) * 0.3 - 10.0
            }
        })
        .collect();
    for kind in [
        ReductionKind::Var { ddof: 0 },
        ReductionKind::Var { ddof: 1 },
        ReductionKind::Std { ddof: 1 },
        ReductionKind::Min,
        ReductionKind::Max,
        ReductionKind::Quantile { q: 0.75 },
    ] {
        let p_out = big_plan.reduce_f64(&big_data, 1, kind, true).unwrap();
        let s_out = big_plan.reduce_f64(&big_data, 1, kind, false).unwrap();
        assert!((p_out[0] - s_out[0]).abs() < 1e-12, "mismatch for {kind:?}");
    }
}

#[test]
fn test_native_f64_rectilinear_frac_conservation_and_active_into() {
    let mut builder = RegionArenaBuilder::new();
    let ext_x = [2.0, 38.0, 19.0];
    let ext_y = [3.0, 5.0, 57.0];
    let hole_x = [14.0, 24.0, 22.0, 15.0];
    let hole_y = [12.0, 14.0, 25.0, 23.0];
    builder
        .push_region(
            0,
            "TriHole",
            "TH",
            None,
            &[(&ext_x, &ext_y, vec![(&hole_x, &hole_y)])],
        )
        .unwrap();
    builder
        .push_region(
            1,
            "Disjoint",
            "DJ",
            None,
            &[(
                &[100.0, 110.0, 110.0, 100.0],
                &[0.0, 0.0, 10.0, 10.0],
                vec![],
            )],
        )
        .unwrap();
    let regions = PreparedRegions::new(builder.build()).unwrap();

    let lon: Vec<f64> = (0..24).map(|i| -9.0 + (i as f64) * 2.5).collect();
    let lat: Vec<f64> = (0..32).map(|i| -9.0 + (i as f64) * 2.5).collect();
    let lon_edges = infer_cell_edges(&lon, None).unwrap();
    let lat_edges = infer_cell_edges(&lat, Some((-90.0, 90.0))).unwrap();
    let plane = lon.len() * lat.len();

    for mode in [AreaMode::Planar, AreaMode::Spherical] {
        let opts = MaskOptions {
            area_mode: mode,
            parallel: true,
            ..Default::default()
        };
        let dense = regions
            .mask_rectilinear_3d_frac_f64(&lon, &lat, opts)
            .unwrap();
        let mut into_buf = vec![99.0_f64; regions.len() * plane];
        regions
            .mask_rectilinear_3d_frac_f64_into(&lon, &lat, opts, &mut into_buf)
            .unwrap();
        assert_eq!(dense, into_buf);

        let (active_idx, packed) = regions
            .mask_rectilinear_3d_frac_f64_active(&lon, &lat, opts)
            .unwrap();
        assert_eq!(active_idx, vec![0]);
        assert_eq!(packed, dense[..plane]);

        let deg2rad = PI / 180.0;
        let mut total_area = 0.0_f64;
        for (r, &(cy0, cy1)) in lat_edges.iter().enumerate() {
            for (c, &(cx0, cx1)) in lon_edges.iter().enumerate() {
                let f = packed[r * lon.len() + c];
                assert!((0.0..=1.0).contains(&f));
                let c_area = match mode {
                    AreaMode::Planar => (cx1 - cx0) * (cy1 - cy0),
                    AreaMode::Spherical => {
                        (cx1 - cx0) * deg2rad * ((cy1 * deg2rad).sin() - (cy0 * deg2rad).sin())
                    }
                };
                total_area += f * c_area;
            }
        }
        let expected = match mode {
            AreaMode::Planar => {
                ring_signed_area(&ext_x, &ext_y).abs() - ring_signed_area(&hole_x, &hole_y).abs()
            }
            AreaMode::Spherical => {
                ring_spherical_signed_area(&ext_x, &ext_y).abs()
                    - ring_spherical_signed_area(&hole_x, &hole_y).abs()
            }
        };
        assert!(
            (total_area - expected).abs() < 1e-14 * expected.max(1.0),
            "native f64 conservation mismatch for {mode:?}: got {total_area}, expected {expected}"
        );
    }
}

#[test]
fn test_curvilinear_bounds_inference_and_quad_fractional_conservation() {
    // 1) infer_curvilinear_bounds on rectilinear grid must match infer_cell_edges
    let lon_1d = [10.0, 20.0, 30.0];
    let lat_1d = [0.0, 15.0];
    let mut lon_rect = Vec::new();
    let mut lat_rect = Vec::new();
    for &y in &lat_1d {
        for &x in &lon_1d {
            lon_rect.push(x);
            lat_rect.push(y);
        }
    }
    let (lb, yb) = infer_curvilinear_bounds(&lon_rect, &lat_rect, (2, 3)).unwrap();
    assert_eq!(lb.len(), 3 * 4);
    assert_eq!(yb.len(), 3 * 4);
    let le = infer_cell_edges(&lon_1d, None).unwrap();
    let ye = infer_cell_edges(&lat_1d, Some((-90.0, 90.0))).unwrap();
    for r in 0..=2 {
        let expected_y = if r < 2 { ye[r].0 } else { ye[1].1 };
        for c in 0..=3 {
            let expected_x = if c < 3 { le[c].0 } else { le[2].1 };
            assert!((lb[r * 4 + c] - expected_x).abs() < 1e-12);
            assert!((yb[r * 4 + c] - expected_y).abs() < 1e-12);
        }
    }

    // 2) infer_curvilinear_bounds across antimeridian (178, 179.5, -179, -177.5)
    let am_lon = [178.0, 179.5, -179.0, -177.5, 178.0, 179.5, -179.0, -177.5];
    let am_lat = [10.0, 10.0, 10.0, 10.0, 12.0, 12.0, 12.0, 12.0];
    let (am_lb, _) = infer_curvilinear_bounds(&am_lon, &am_lat, (2, 4)).unwrap();
    // Boundary between col 1 (179.5) and col 2 (-179.0) must be 180.25 (or -179.75), NEVER ~0.25!
    let seam_x = am_lb[2];
    assert!(
        seam_x > 179.0 || seam_x < -179.0,
        "unexpected seam corner {seam_x}"
    );

    // 3) 2D warped curvilinear grid (16x16) with rotated triangle + hole -> exact conservation < 1e-14
    let mut builder = RegionArenaBuilder::new();
    let ext_x = [6.0, 26.0, 15.0];
    let ext_y = [6.0, 8.0, 27.0];
    let hole_x = [13.0, 19.0, 17.0];
    let hole_y = [12.0, 13.0, 19.0];
    builder
        .push_region(
            0,
            "Poly",
            "PL",
            None,
            &[(&ext_x, &ext_y, vec![(&hole_x, &hole_y)])],
        )
        .unwrap();
    builder
        .push_region(
            1,
            "Far",
            "FR",
            None,
            &[(&[80.0, 90.0, 90.0, 80.0], &[0.0, 0.0, 10.0, 10.0], vec![])],
        )
        .unwrap();
    let regions = PreparedRegions::new(builder.build()).unwrap();

    let n_lat = 16usize;
    let n_lon = 16usize;
    let b_cols = n_lon + 1;
    let mut lon_b = Vec::with_capacity((n_lat + 1) * b_cols);
    let mut lat_b = Vec::with_capacity((n_lat + 1) * b_cols);
    for r in 0..=n_lat {
        for c in 0..=n_lon {
            let u = c as f64;
            let v = r as f64;
            // Smooth nonlinear warped curvilinear grid covering [0..36] x [0..36]
            let x = 2.0 * u + 0.15 * v + 0.3 * (0.2 * v).sin();
            let y = 2.0 * v - 0.12 * u + 0.25 * (0.2 * u).cos();
            lon_b.push(x);
            lat_b.push(y);
        }
    }

    let deg2rad = PI / 180.0;
    for mode in [AreaMode::Planar, AreaMode::Spherical] {
        let opts = MaskOptions {
            area_mode: mode,
            parallel: true,
            ..Default::default()
        };
        let frac64 = regions
            .mask_curvilinear_3d_frac_f64(&lon_b, &lat_b, (n_lat, n_lon), opts)
            .unwrap();
        let (act, packed) = regions
            .mask_curvilinear_3d_frac_f64_active(&lon_b, &lat_b, (n_lat, n_lon), opts)
            .unwrap();
        assert_eq!(act, vec![0]);
        assert_eq!(packed, frac64[..n_lat * n_lon]);

        let frac32 = regions
            .mask_curvilinear_3d_frac(&lon_b, &lat_b, (n_lat, n_lon), opts)
            .unwrap();
        for (a, b) in frac64.iter().zip(frac32.iter()) {
            assert!((*a as f32 - *b).abs() <= 1e-6);
        }

        // Compute exact area of each quad via 2 triangles and sum frac * quad_area
        let mut sum_area = 0.0_f64;
        let mut cell_areas = Vec::with_capacity(n_lat * n_lon);
        for r in 0..n_lat {
            for c in 0..n_lon {
                let p0 = (lon_b[r * b_cols + c], lat_b[r * b_cols + c]);
                let p1 = (lon_b[r * b_cols + c + 1], lat_b[r * b_cols + c + 1]);
                let p2 = (
                    lon_b[(r + 1) * b_cols + c + 1],
                    lat_b[(r + 1) * b_cols + c + 1],
                );
                let p3 = (lon_b[(r + 1) * b_cols + c], lat_b[(r + 1) * b_cols + c]);
                let q_area = match mode {
                    AreaMode::Planar => {
                        ring_signed_area(&[p0.0, p1.0, p2.0, p3.0], &[p0.1, p1.1, p2.1, p3.1]).abs()
                    }
                    AreaMode::Spherical => ring_spherical_signed_area(
                        &[p0.0, p1.0, p2.0, p3.0],
                        &[p0.1, p1.1, p2.1, p3.1],
                    )
                    .abs(),
                };
                cell_areas.push(q_area);
                let f = packed[r * n_lon + c];
                assert!((0.0..=1.0).contains(&f));
                sum_area += f * q_area;
            }
        }
        let expected = match mode {
            AreaMode::Planar => {
                ring_signed_area(&ext_x, &ext_y).abs() - ring_signed_area(&hole_x, &hole_y).abs()
            }
            AreaMode::Spherical => {
                ring_spherical_signed_area(&ext_x, &ext_y).abs()
                    - ring_spherical_signed_area(&hole_x, &hole_y).abs()
            }
        };
        assert!(
            (sum_area - expected).abs() < 1e-14 * expected.max(1.0),
            "curvilinear quad conservation mismatch for {mode:?}: got {sum_area}, expected {expected}"
        );

        // Verify build_curvilinear_frac_reduction_plan with use_cell_area=true
        let plan_area = regions
            .build_curvilinear_frac_reduction_plan(
                &lon_b,
                &lat_b,
                (n_lat, n_lon),
                None,
                false,
                true,
                opts,
            )
            .unwrap();
        let data: Vec<f64> = (0..n_lat * n_lon).map(|i| (i as f64) * 0.5 + 1.0).collect();
        let res = plan_area
            .reduce_f64(&data, 1, ReductionKind::Mean, false)
            .unwrap();
        let mut ref_num = 0.0_f64;
        let mut ref_den = 0.0_f64;
        for i in 0..n_lat * n_lon {
            let w = packed[i] * cell_areas[i];
            ref_num += data[i] * w;
            ref_den += w;
        }
        assert!((res[0] - ref_num / ref_den).abs() < 1e-12);
        assert!(res[1].is_nan());
    }

    // 4) Non-convex (arrowhead) quad via mask_quads_3d_frac_f64_into covering [0, 20] x [0, 20]
    let full_box = build_box_regions(&[(0, "Box", BBox::new(0.0, 0.0, 20.0, 20.0))]);
    // Arrowhead concave at v2=(10, 10): (0,0)->(20,0)->(10,10)->(0,20)
    let quads = [0.0, 0.0, 20.0, 0.0, 10.0, 10.0, 0.0, 20.0];
    let mut q_out = [0.0_f64; 1];
    full_box
        .mask_quads_3d_frac_f64_into(&quads, 1, MaskOptions::default(), &mut q_out)
        .unwrap();
    assert!((q_out[0] - 1.0).abs() < 1e-14);
    // Half-covered by [0, 10] x [0, 20] (note symmetric across x=y -> wait: x in [0, 10] covers left half!)
    let left_box = build_box_regions(&[(0, "Left", BBox::new(0.0, 0.0, 10.0, 20.0))]);
    left_box
        .mask_quads_3d_frac_f64_into(&quads, 1, MaskOptions::default(), &mut q_out)
        .unwrap();
    // Area of left half (0,0)-(10,0)-(10,10)-(0,20) = 0.5*10*(20+10)=150; total quad area = 200 -> 0.75!
    assert!((q_out[0] - 0.75).abs() < 1e-14);
    let _ = deg2rad;
}

#[test]
fn test_healpix_gorski_roundtrips_and_geometry() {
    for &nside in &[1u64, 2, 4, 8, 16] {
        let total = npix(nside).unwrap();
        assert_eq!(total, 12 * nside * nside);
        let max_r = max_pixel_radius_deg(nside).unwrap();
        assert!(max_r > 0.0 && max_r < 90.0);

        for ipix in 0..total {
            let r = nest2ring(nside, ipix).unwrap();
            let rt = ring2nest(nside, r).unwrap();
            assert_eq!(
                rt, ipix,
                "nest->ring->nest failed at nside={nside}, ipix={ipix}"
            );

            let (lon_n, lat_n) = pix2ang_nest(nside, ipix).unwrap();
            let (lon_r, lat_r) = pix2ang_ring(nside, r).unwrap();
            assert!(
                lon_n == lon_r && lat_n == lat_r,
                "pix2ang mismatch at nside={nside}, ipix={ipix}: ({lon_n},{lat_n}) vs ({lon_r},{lat_r})"
            );
            assert!((-180.0..180.0).contains(&lon_n));
            assert!((-90.0..=90.0).contains(&lat_n));

            let corners_n = pixel_corners_nest(nside, ipix).unwrap();
            let corners_r = pixel_corners_ring(nside, r).unwrap();
            assert_eq!(corners_n, corners_r);
        }
    }

    // High zoom = 29 (MAX_NSIDE = 2^29) roundtrip without u64/f64 precision loss
    let total_29 = npix(MAX_NSIDE).unwrap();
    let samples = [
        0u64,
        1,
        MAX_NSIDE * MAX_NSIDE - 1,
        total_29 / 2,
        total_29 - 1,
        1_234_567_890_123_456,
    ];
    for &p in &samples {
        let r = nest2ring(MAX_NSIDE, p).unwrap();
        assert_eq!(ring2nest(MAX_NSIDE, r).unwrap(), p);
        let (ln, lt) = pix2ang_nest(MAX_NSIDE, p).unwrap();
        let (lr, ltr) = pix2ang_ring(MAX_NSIDE, r).unwrap();
        assert_eq!((ln, lt), (lr, ltr));
    }
    let rad_29 = max_pixel_radius_deg(MAX_NSIDE).unwrap();
    assert!(rad_29 > 0.0 && rad_29 < 1e-6);

    // Invalid nside / out-of-range pixel ID checks
    assert!(npix(0).is_err());
    assert!(pix2ang_nest(3, 0).is_err());
    assert!(pix2ang_nest(4, 12 * 16).is_err());
    assert!(pix2ang_ring(4, 12 * 16).is_err());
}

#[test]
fn test_healpix_mask_and_reduction_plan_zero_diffs_vs_unstructured() {
    let mut b = RegionArenaBuilder::new();
    // 0: Octagon with hole
    let oct_x = [10.0, 30.0, 40.0, 40.0, 30.0, 10.0, 0.0, 0.0];
    let oct_y = [0.0, 0.0, 10.0, 30.0, 40.0, 40.0, 30.0, 10.0];
    let hole_x = [15.0, 25.0, 25.0, 15.0];
    let hole_y = [15.0, 15.0, 25.0, 25.0];
    b.push_region(
        0,
        "OctHole",
        "OH",
        None,
        &[(&oct_x, &oct_y, vec![(&hole_x, &hole_y)])],
    )
    .unwrap();
    // 1: Overlapping smaller diamond
    b.push_region(
        1,
        "Diamond",
        "DM",
        None,
        &[(&[12.5, 20.0, 12.5, 5.0], &[5.0, 12.5, 20.0, 12.5], vec![])],
    )
    .unwrap();
    // 2: Antimeridian polygon
    b.push_region(
        2,
        "Fiji",
        "FJ",
        None,
        &[(
            &[170.0, -170.0, -170.0, 170.0],
            &[-25.0, -25.0, -5.0, -5.0],
            vec![],
        )],
    )
    .unwrap();
    // 3: South polar cap
    b.push_region(
        3,
        "Antarctica",
        "AQ",
        None,
        &[(
            &[-180.0, -90.0, 0.0, 90.0, 170.0],
            &[-70.0, -70.0, -70.0, -70.0, -70.0],
            vec![],
        )],
    )
    .unwrap();
    // 4: Disjoint tiny island
    b.push_region(
        4,
        "Tiny",
        "TN",
        None,
        &[(
            &[-60.1, -60.05, -60.05, -60.1],
            &[-60.1, -60.1, -60.05, -60.05],
            vec![],
        )],
    )
    .unwrap();
    let regions = PreparedRegions::new(b.build()).unwrap();

    for &nside in &[1u64, 4, 16, 32] {
        for nest in [true, false] {
            let (c_lon, c_lat) = healpix_centers(nside, nest, None).unwrap();
            for use_ov in [true, false] {
                for parallel in [false, true] {
                    for wrap_lon in [true, false] {
                        let opts = MaskOptions {
                            use_overlap_resolution: use_ov,
                            parallel,
                            wrap_lon,
                            edge_rule: EdgeRule::Regionmask,
                            ..Default::default()
                        };
                        let hp_i32 = regions.mask_healpix_i32(nside, nest, None, opts).unwrap();
                        let un_i32 = regions.mask_unstructured_i32(&c_lon, &c_lat, opts).unwrap();
                        assert_eq!(
                            hp_i32, un_i32,
                            "0-diff violation for i32 nside={nside} nest={nest} ov={use_ov} par={parallel} wrap={wrap_lon}"
                        );

                        let hp_3d = regions
                            .mask_healpix_3d_bool(nside, nest, None, opts)
                            .unwrap();
                        let un_3d = regions
                            .mask_unstructured_3d_bool(&c_lon, &c_lat, opts)
                            .unwrap();
                        assert_eq!(
                            hp_3d, un_3d,
                            "0-diff violation for 3d_bool nside={nside} nest={nest}"
                        );
                    }
                }
            }

            // Active drop=True check
            let opts = MaskOptions::default();
            let (act, packed) = regions
                .mask_healpix_3d_bool_active(nside, nest, None, opts)
                .unwrap();
            let dense = regions
                .mask_healpix_3d_bool(nside, nest, None, opts)
                .unwrap();
            let n_cells = c_lon.len();
            let expected_act: Vec<usize> = (0..regions.len())
                .filter(|&r| {
                    dense[r * n_cells..(r + 1) * n_cells]
                        .iter()
                        .any(|&v| v != 0)
                })
                .collect();
            assert_eq!(act, expected_act);
            assert_eq!(packed.len(), act.len() * n_cells);

            // Subset cell_ids parity (unsorted subset)
            let subset: Vec<u64> = (0..n_cells).step_by(7).rev().map(|i| i as u64).collect();
            let (sub_lon, sub_lat) = healpix_centers(nside, nest, Some(&subset)).unwrap();
            let hp_sub_i32 = regions
                .mask_healpix_i32(nside, nest, Some(&subset), opts)
                .unwrap();
            let un_sub_i32 = regions
                .mask_unstructured_i32(&sub_lon, &sub_lat, opts)
                .unwrap();
            assert_eq!(hp_sub_i32, un_sub_i32);

            let hp_sub_3d = regions
                .mask_healpix_3d_bool(nside, nest, Some(&subset), opts)
                .unwrap();
            let un_sub_3d = regions
                .mask_unstructured_3d_bool(&sub_lon, &sub_lat, opts)
                .unwrap();
            assert_eq!(hp_sub_3d, un_sub_3d);

            // ReductionPlan::build_healpix parity with build_unstructured_reduction_plan
            let weights: Vec<f64> = (0..n_cells)
                .map(|i| 1.0 + ((i % 5) as f64) * 0.25)
                .collect();
            let plan_hp = regions
                .build_healpix_reduction_plan(nside, nest, None, Some(&weights), true, opts)
                .unwrap();
            let plan_un = regions
                .build_unstructured_reduction_plan(&c_lon, &c_lat, Some(&weights), true, opts)
                .unwrap();
            // Note: cell order per region for RING/NESTED full-sky is sorted by cell index,
            // verify exact reduction parity across operators
            let data: Vec<f64> = (0..n_cells).map(|i| ((i % 37) as f64) - 5.0).collect();
            for kind in [
                ReductionKind::Mean,
                ReductionKind::Sum,
                ReductionKind::Count,
                ReductionKind::Std { ddof: 1 },
                ReductionKind::Quantile { q: 0.5 },
            ] {
                let r_hp = plan_hp.reduce_f64(&data, 1, kind, true).unwrap();
                let r_un = plan_un.reduce_f64(&data, 1, kind, false).unwrap();
                for (a, b) in r_hp.iter().zip(r_un.iter()) {
                    if a.is_nan() && b.is_nan() {
                        continue;
                    }
                    assert!(
                        (a - b).abs() < 1e-11,
                        "healpix plan mismatch for {kind:?}: {a} vs {b}"
                    );
                }
            }

            let plan_sub_hp = ReductionPlan::build_healpix(
                &regions,
                nside,
                nest,
                Some(&subset),
                None,
                true,
                opts,
            )
            .unwrap();
            let plan_sub_un = regions
                .build_unstructured_reduction_plan(&sub_lon, &sub_lat, None, true, opts)
                .unwrap();
            assert_eq!(plan_sub_hp, plan_sub_un);
        }
    }

    // Medium-large zoom=7 (nside=128, 196,608 cells) full-sky zero-lon/lat-alloc fast-path check
    let opts = MaskOptions::default();
    let m128_nest = regions.mask_healpix_i32(128, true, None, opts).unwrap();
    let m128_ring = regions.mask_healpix_i32(128, false, None, opts).unwrap();
    assert_eq!(m128_nest.len(), 12 * 128 * 128);
    assert_eq!(m128_ring.len(), 12 * 128 * 128);
    // Spot-check nest2ring equivalence on every 100th pixel
    for p in (0..m128_nest.len() as u64).step_by(100) {
        let r = nest2ring(128, p).unwrap() as usize;
        assert_eq!(m128_nest[p as usize], m128_ring[r]);
    }
}

#[test]
fn test_curvilinear_and_unstructured_3d_bool_active_drop_parity() {
    let mut b = RegionArenaBuilder::new();
    // 0: Disjoint far west
    b.push_region(
        0,
        "FarWest",
        "FW",
        None,
        &[(
            &[-100.0, -90.0, -90.0, -100.0],
            &[0.0, 0.0, 10.0, 10.0],
            vec![],
        )],
    )
    .unwrap();
    // 1: Active box overlapping grid
    b.push_region(
        1,
        "Active1",
        "A1",
        None,
        &[(&[0.0, 20.0, 20.0, 0.0], &[0.0, 0.0, 20.0, 20.0], vec![])],
    )
    .unwrap();
    // 2: BBox overlaps grid [0..40], yet tiny island strictly between grid points
    b.push_region(
        2,
        "BetweenGrid",
        "BG",
        None,
        &[(&[5.2, 5.4, 5.4, 5.2], &[5.2, 5.2, 5.4, 5.4], vec![])],
    )
    .unwrap();
    // 3: Overlapping triangle
    b.push_region(
        3,
        "ActiveTri",
        "A3",
        None,
        &[(&[10.0, 30.0, 20.0], &[5.0, 5.0, 25.0], vec![])],
    )
    .unwrap();
    // 4..9: Disjoint regions to exercise >= 8 regions parallel path
    for idx in 4..10 {
        let x0 = 100.0 + (idx as f64) * 5.0;
        b.push_region(
            idx,
            format!("Empty{idx}"),
            format!("E{idx}"),
            None,
            &[(&[x0, x0 + 2.0, x0 + 2.0, x0], &[0.0, 0.0, 2.0, 2.0], vec![])],
        )
        .unwrap();
    }
    let regions = PreparedRegions::new(b.build()).unwrap();

    // 72x72 curvilinear grid (>= 4096 cells)
    let n_lat = 72usize;
    let n_lon = 72usize;
    let plane = n_lat * n_lon;
    let mut lon2d = Vec::with_capacity(plane);
    let mut lat2d = Vec::with_capacity(plane);
    for r in 0..n_lat {
        for c in 0..n_lon {
            lon2d.push((c as f64) * 0.6 + (r as f64) * 0.02);
            lat2d.push((r as f64) * 0.6 - (c as f64) * 0.01);
        }
    }

    for parallel in [false, true] {
        let opts = MaskOptions {
            parallel,
            ..Default::default()
        };
        let dense_c = regions
            .mask_curvilinear_3d_bool(&lon2d, &lat2d, (n_lat, n_lon), opts)
            .unwrap();
        let (act_c, pack_c) = regions
            .mask_curvilinear_3d_bool_active(&lon2d, &lat2d, (n_lat, n_lon), opts)
            .unwrap();
        assert_eq!(act_c, vec![1, 3]);
        assert_eq!(pack_c.len(), 2 * plane);
        assert_eq!(&pack_c[..plane], &dense_c[plane..2 * plane]);
        assert_eq!(&pack_c[plane..], &dense_c[3 * plane..4 * plane]);

        let dense_u = regions
            .mask_unstructured_3d_bool(&lon2d, &lat2d, opts)
            .unwrap();
        let (act_u, pack_u) = regions
            .mask_unstructured_3d_bool_active(&lon2d, &lat2d, opts)
            .unwrap();
        assert_eq!(act_u, vec![1, 3]);
        assert_eq!(pack_u, pack_c);
        assert_eq!(dense_u, dense_c);
    }

    // Also test single active region (< 8 regions path with parallel strip/chunk assembly)
    let single = build_box_regions(&[(0, "Only", BBox::new(5.0, 5.0, 15.0, 15.0))]);
    let opts = MaskOptions {
        parallel: true,
        ..Default::default()
    };
    let (sa_c, sp_c) = single
        .mask_curvilinear_3d_bool_active(&lon2d, &lat2d, (n_lat, n_lon), opts)
        .unwrap();
    let sd_c = single
        .mask_curvilinear_3d_bool(&lon2d, &lat2d, (n_lat, n_lon), opts)
        .unwrap();
    assert_eq!(sa_c, vec![0]);
    assert_eq!(sp_c, sd_c);

    let (sa_u, sp_u) = single
        .mask_unstructured_3d_bool_active(&lon2d, &lat2d, opts)
        .unwrap();
    assert_eq!(sa_u, vec![0]);
    assert_eq!(sp_u, sd_c);
}

#[test]
fn test_rectilinear_active_regions_and_subset_into_apis() {
    let mut b = RegionArenaBuilder::new();
    // 0: Disjoint west
    b.push_region(
        0,
        "West",
        "W",
        None,
        &[(
            &[-100.0, -90.0, -90.0, -100.0],
            &[0.0, 0.0, 10.0, 10.0],
            vec![],
        )],
    )
    .unwrap();
    // 1: Tiny polygon strictly between grid points (5.2..5.4): active ONLY under AllTouched and fractional!
    b.push_region(
        1,
        "Between",
        "BG",
        None,
        &[(&[5.2, 5.4, 5.4, 5.2], &[5.2, 5.2, 5.4, 5.4], vec![])],
    )
    .unwrap();
    // 2..11: 10 active boxes inside [0..40] x [0..36]
    for idx in 2..12 {
        let x0 = (idx as f64) * 2.0;
        b.push_region(
            idx,
            format!("Box{idx}"),
            format!("B{idx}"),
            None,
            &[(
                &[x0, x0 + 5.0, x0 + 5.0, x0],
                &[10.0, 10.0, 25.0, 25.0],
                vec![],
            )],
        )
        .unwrap();
    }
    let regions = PreparedRegions::new(b.build()).unwrap();
    let lon: Vec<f64> = (0..40).map(|i| 0.5 + (i as f64)).collect();
    let lat: Vec<f64> = (0..36).map(|i| 0.5 + (i as f64)).collect();
    let plane = lon.len() * lat.len();

    for rule in [
        EdgeRule::Regionmask,
        EdgeRule::Inclusive,
        EdgeRule::AllTouched,
    ] {
        for parallel in [false, true] {
            let opts = MaskOptions {
                edge_rule: rule,
                area_mode: AreaMode::Spherical,
                parallel,
                ..Default::default()
            };
            let act_b = regions
                .active_rectilinear_regions(&lon, &lat, opts)
                .unwrap();
            let mut sub_b = vec![255u8; act_b.len() * plane];
            regions
                .mask_rectilinear_3d_bool_subset_into(&lon, &lat, opts, &act_b, &mut sub_b)
                .unwrap();
            let (exp_b, exp_pack_b) = regions
                .mask_rectilinear_3d_bool_active(&lon, &lat, opts)
                .unwrap();
            assert_eq!(act_b, exp_b);
            assert_eq!(sub_b, exp_pack_b);
            if rule == EdgeRule::AllTouched {
                assert!(act_b.contains(&1));
            } else {
                assert!(!act_b.contains(&1));
            }

            let act_f32 = regions
                .active_rectilinear_frac_regions(&lon, &lat, opts)
                .unwrap();
            let mut sub_f32 = vec![9.0f32; act_f32.len() * plane];
            regions
                .mask_rectilinear_3d_frac_subset_into(&lon, &lat, opts, &act_f32, &mut sub_f32)
                .unwrap();
            let (exp_f32, exp_pack_f32) = regions
                .mask_rectilinear_3d_frac_active(&lon, &lat, opts)
                .unwrap();
            assert_eq!(act_f32, exp_f32);
            assert_eq!(sub_f32, exp_pack_f32);
            assert!(act_f32.contains(&1));

            let act_f64 = regions
                .active_rectilinear_frac_f64_regions(&lon, &lat, opts)
                .unwrap();
            let mut sub_f64 = vec![9.0f64; act_f64.len() * plane];
            regions
                .mask_rectilinear_3d_frac_f64_subset_into(&lon, &lat, opts, &act_f64, &mut sub_f64)
                .unwrap();
            let (exp_f64, exp_pack_f64) = regions
                .mask_rectilinear_3d_frac_f64_active(&lon, &lat, opts)
                .unwrap();
            assert_eq!(act_f64, exp_f64);
            assert_eq!(sub_f64, exp_pack_f64);
        }
    }
}

#[test]
fn test_tripolar_bounds_polar_cap_and_zero_copy_curvilinear() {
    // Build a synthetic (24, 36) tripolar-like grid with:
    // - antimeridian seam + ±180.00002 float32-like overshoot
    // - north fold y-jumps (> 180 deg) near 89.95°N
    // - degenerate land-pole pinch (NaN neighbor next to finite ocean border)
    let n_lat = 24usize;
    let n_lon = 36usize;
    let plane = n_lat * n_lon;
    let mut lon = vec![0.0_f64; plane];
    let mut lat = vec![0.0_f64; plane];
    for r in 0..n_lat {
        for c in 0..n_lon {
            let idx = r * n_lon + c;
            // Start near +170°E wrapping across ±180° seam to test antimeridian tiles
            let base_lon = 170.0 + (c as f64) * 10.0;
            let wrapped = ((base_lon + 180.0).rem_euclid(360.0)) - 180.0;
            let lx = if c == 1 {
                180.00002
            } else if c == 2 {
                -180.00002
            } else {
                wrapped
            };
            let mut ly = -60.0 + (r as f64) * (149.95 / ((n_lat - 1) as f64));
            // North fold at top row r == n_lat - 1: fold across 89.95°N onto opposite hemisphere
            let final_lon = if r == n_lat - 1 && (c % 2 == 1) {
                ly = 89.95;
                ((lx + 180.0 + 180.0).rem_euclid(360.0)) - 180.0
            } else {
                lx
            };
            lon[idx] = final_lon;
            lat[idx] = ly;
        }
    }
    // Land-pole pinch: NaN neighbor at (r=12, c=10) next to finite coastal cells
    lon[12 * n_lon + 10] = f64::NAN;
    lat[12 * n_lon + 10] = f64::NAN;

    let (lon_b, lat_b) = infer_curvilinear_bounds(&lon, &lat, (n_lat, n_lon)).unwrap();
    assert_eq!(lon_b.len(), (n_lat + 1) * (n_lon + 1));
    // Border cell adjacent to NaN land pinch (r=12, c=11) must remain finite via extrap fallback
    let top_border_idx = n_lat * (n_lon + 1) + 5;
    assert!(lon_b[top_border_idx].is_finite() && lat_b[top_border_idx].is_finite());
    // North fold top corners must stay near 89..90°N (not blown up across pole)
    for c in 0..=n_lon {
        let b_lat = lat_b[n_lat * (n_lon + 1) + c];
        if b_lat.is_finite() {
            assert!(
                (82.0..=90.0).contains(&b_lat),
                "unexpected top bound lat {b_lat}"
            );
        }
    }

    // Regions:
    // 0: Polar cap with >360° coastal wiggle across ±180° (PoleMode::North, >= 68..74°N)
    // 1: Mid-latitude complementary band [-180..180] x [20..68] (Wait: simple open polar cap + box)
    // 2: Far empty region outside grid lat [-89..-80]
    let cap_lons = [-180.0, 176.0, -176.0, -90.0, 0.0, 90.0, 176.0, 180.0];
    let cap_lats = [70.0, 72.0, 74.0, 70.0, 70.0, 70.0, 70.0, 70.0];
    let mut builder = RegionArenaBuilder::new();
    builder
        .push_region(
            0,
            "ArcticCap",
            "AC",
            None,
            &[(&cap_lons, &cap_lats, vec![])],
        )
        .unwrap();
    builder
        .push_region(
            1,
            "MidBox",
            "MB",
            None,
            &[(
                &[165.0, 195.0, 195.0, 165.0],
                &[-10.0, -10.0, 30.0, 30.0],
                vec![],
            )],
        )
        .unwrap();
    builder
        .push_region(
            2,
            "EmptySouth",
            "ES",
            None,
            &[(
                &[0.0, 10.0, 10.0, 0.0],
                &[-88.0, -88.0, -82.0, -82.0],
                vec![],
            )],
        )
        .unwrap();
    let regions = PreparedRegions::new(builder.build()).unwrap();

    for parallel in [false, true] {
        let opts = MaskOptions {
            area_mode: AreaMode::Spherical,
            parallel,
            ..Default::default()
        };

        // 2D bool & 2-phase 3D bool parity
        let dense_b = regions
            .mask_curvilinear_3d_bool(&lon, &lat, (n_lat, n_lon), opts)
            .unwrap();
        let act_b = regions
            .active_curvilinear_bool_regions(&lon, &lat, (n_lat, n_lon), opts)
            .unwrap();
        assert_eq!(act_b, vec![0, 1]);
        let mut sub_b = vec![255u8; act_b.len() * plane];
        regions
            .mask_curvilinear_3d_bool_subset_into(
                &lon,
                &lat,
                (n_lat, n_lon),
                opts,
                &act_b,
                &mut sub_b,
            )
            .unwrap();
        assert_eq!(sub_b, dense_b[..2 * plane]);

        // Polar cap cells at r == n_lat - 2 (~83°N) must be marked inside ArcticCap (0)
        for c in 0..n_lon {
            assert_eq!(sub_b[(n_lat - 2) * n_lon + c], 1);
        }

        // 2-phase 3D frac parity (f32 and f64) & no >1.0 polar double counting
        let dense_f64 = regions
            .mask_curvilinear_3d_frac_f64(&lon_b, &lat_b, (n_lat, n_lon), opts)
            .unwrap();
        for &v in &dense_f64 {
            assert!((0.0..=1.0).contains(&v));
        }
        let act_f64 = regions
            .active_curvilinear_frac_f64_regions(&lon_b, &lat_b, (n_lat, n_lon), opts)
            .unwrap();
        assert_eq!(act_f64, vec![0, 1]);
        let mut sub_f64 = vec![9.0_f64; act_f64.len() * plane];
        regions
            .mask_curvilinear_3d_frac_f64_subset_into(
                &lon_b,
                &lat_b,
                (n_lat, n_lon),
                opts,
                &act_f64,
                &mut sub_f64,
            )
            .unwrap();
        assert_eq!(sub_f64, dense_f64[..2 * plane]);

        let act_f32 = regions
            .active_curvilinear_frac_regions(&lon_b, &lat_b, (n_lat, n_lon), opts)
            .unwrap();
        let mut sub_f32 = vec![9.0_f32; act_f32.len() * plane];
        regions
            .mask_curvilinear_3d_frac_subset_into(
                &lon_b,
                &lat_b,
                (n_lat, n_lon),
                opts,
                &act_f32,
                &mut sub_f32,
            )
            .unwrap();
        for (a, b) in sub_f64.iter().zip(sub_f32.iter()) {
            assert!((*a as f32 - *b).abs() <= 1e-6);
        }

        // Streaming min_frac (including 0.0 -> strictly > 0.0)
        for mf in [0.0, 0.5] {
            let m_i32 = regions
                .mask_curvilinear_i32_min_frac(&lon_b, &lat_b, (n_lat, n_lon), mf, opts)
                .unwrap();
            let mut m_i32_into = vec![99i32; plane];
            regions
                .mask_curvilinear_i32_min_frac_into(
                    &lon_b,
                    &lat_b,
                    (n_lat, n_lon),
                    mf,
                    opts,
                    &mut m_i32_into,
                )
                .unwrap();
            assert_eq!(m_i32, m_i32_into);

            let dense_mf = regions
                .mask_curvilinear_3d_bool_min_frac(&lon_b, &lat_b, (n_lat, n_lon), mf, opts)
                .unwrap();
            let act_mf = regions
                .active_curvilinear_min_frac_regions(&lon_b, &lat_b, (n_lat, n_lon), mf, opts)
                .unwrap();
            let mut sub_mf = vec![255u8; act_mf.len() * plane];
            regions
                .mask_curvilinear_3d_bool_min_frac_subset_into(
                    &lon_b,
                    &lat_b,
                    (n_lat, n_lon),
                    mf,
                    opts,
                    &act_mf,
                    &mut sub_mf,
                )
                .unwrap();
            assert_eq!(act_mf, vec![0, 1]);
            assert_eq!(sub_mf, dense_mf[..2 * plane]);
            for c in 0..plane {
                let pass0 = if mf == 0.0 {
                    dense_f64[c] > 0.0
                } else {
                    dense_f64[c] >= mf - 1e-12
                };
                assert_eq!(dense_mf[c] != 0, pass0);
            }
        }
    }
}

#[test]
fn test_quads_bowtie_guard_and_sequential_unwrap() {
    let mut builder = RegionArenaBuilder::new();
    builder
        .push_region(
            0,
            "All",
            "ALL",
            None,
            &[(
                &[-180.0, 180.0, 180.0, -180.0],
                &[-90.0, -90.0, 90.0, 90.0],
                vec![],
            )],
        )
        .unwrap();
    let regions = PreparedRegions::new(builder.build()).unwrap();
    let opts = MaskOptions {
        area_mode: AreaMode::Planar,
        parallel: false,
        ..Default::default()
    };

    // Cell 0: valid antimeridian-straddling quad (179 -> -179 -> -179 -> 179)
    // Cell 1: self-intersecting bowtie quad (0,0)->(1,1)->(1,0)->(0,1) -> rejected (0.0, no double-count)
    let quads = [
        179.0, 10.0, -179.0, 10.0, -179.0, 12.0, 179.0, 12.0, // valid
        0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, // bowtie
    ];
    let mut out = vec![0.0_f64; 2];
    regions
        .mask_quads_3d_frac_f64_into(&quads, 2, opts, &mut out)
        .unwrap();
    assert!((out[0] - 1.0).abs() < 1e-12);
    assert_eq!(out[1], 0.0);
}

#[test]
fn test_explicit_1d_bounds_frac_and_plan_parity() {
    // Region covering lon=[2.0, 8.0], lat=[10.0, 20.0]
    let regions = build_box_regions(&[(0, "Box", BBox::new(2.0, 10.0, 8.0, 20.0))]);
    let lon = [1.0, 5.0, 9.0];
    let lat = [12.0, 18.0];
    // Stretched 1D edges:
    // Cell (r=0, c=0): lon [0, 3], lat [8, 16] -> overlap lon=[2, 3], lat=[10, 16]
    // Cell (r=0, c=1): lon [3, 10], lat [8, 16] -> overlap lon=[3, 8], lat=[10, 16]
    let lon_b_n1 = [0.0, 3.0, 10.0, 12.0];
    let lat_b_n1 = [8.0, 16.0, 24.0];
    let lon_b_n2 = [0.0, 3.0, 3.0, 10.0, 10.0, 12.0];
    let lat_b_n2_desc = [16.0, 24.0, 8.0, 16.0];
    let lat_desc = [18.0, 12.0];

    let opts = MaskOptions {
        area_mode: AreaMode::Planar,
        parallel: false,
        ..Default::default()
    };

    let mut f_n1 = vec![0.0_f64; 6];
    regions
        .mask_rectilinear_3d_frac_f64_into_with_bounds(
            &lon,
            &lat,
            Some(&lon_b_n1),
            Some(&lat_b_n1),
            opts,
            &mut f_n1,
        )
        .unwrap();
    let mut f_n2 = vec![0.0_f64; 6];
    regions
        .mask_rectilinear_3d_frac_f64_into_with_bounds(
            &lon,
            &lat,
            Some(&lon_b_n2),
            None,
            opts,
            &mut f_n2,
        )
        .unwrap();
    // Row 0 ([8, 16]): c0 has (3-2)*(16-10) / ((3-0)*(16-8)) = 6/24 = 0.25
    assert!((f_n1[0] - 0.25).abs() < 1e-12);
    // Row 0, c1 ([3, 10]x[8, 16]): (8-3)*(16-10) / (7*8) = 30/56
    assert!((f_n1[1] - 30.0 / 56.0).abs() < 1e-12);
    assert_eq!(f_n1[2], 0.0);
    // f_n2 with inferred lat edges matches positive overlap on row 0 c0
    assert!(f_n2[0] > 0.0);

    // Descending lat_b (n*2) matches flipped ascending rows
    let mut f_desc = vec![0.0_f64; 6];
    regions
        .mask_rectilinear_3d_frac_f64_into_with_bounds(
            &lon,
            &lat_desc,
            Some(&lon_b_n1),
            Some(&lat_b_n2_desc),
            opts,
            &mut f_desc,
        )
        .unwrap();
    for c in 0..3 {
        assert!((f_desc[c] - f_n1[3 + c]).abs() < 1e-12);
        assert!((f_desc[3 + c] - f_n1[c]).abs() < 1e-12);
    }

    // ReductionPlan::build_rectilinear_with_bounds matches fractional mask weights
    let plan = regions
        .build_rectilinear_reduction_plan_with_bounds(
            &lon,
            &lat,
            Some(&lon_b_n1),
            Some(&lat_b_n1),
            None,
            true,
            false,
            opts,
        )
        .unwrap();
    let data = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
    let res = plan
        .reduce_f64(&data, 1, ReductionKind::Mean, false)
        .unwrap();
    let expected_f32 = f_n1
        .iter()
        .zip(data.iter())
        .map(|(&w, &d)| ((w as f32) as f64) * d)
        .sum::<f64>()
        / f_n1.iter().map(|&w| (w as f32) as f64).sum::<f64>();
    let expected_f64 = f_n1
        .iter()
        .zip(data.iter())
        .map(|(w, d)| w * d)
        .sum::<f64>()
        / f_n1.iter().sum::<f64>();
    assert!((res[0] - expected_f32).abs() < 1e-12);
    assert!((res[0] - expected_f64).abs() < 1e-6);

    // Invalid bounds length rejected
    assert!(regions
        .mask_rectilinear_3d_frac_with_bounds(&lon, &lat, Some(&[0.0, 1.0]), None, opts)
        .is_err());
}

#[test]
fn test_categorical_value_counts_and_majority() {
    let regions = build_box_regions(&[
        (0, "R0", BBox::new(0.0, 0.0, 2.0, 2.0)),
        (1, "R1", BBox::new(2.0, 0.0, 4.0, 2.0)),
    ]);
    let lon = [0.5, 1.5, 2.5, 3.5];
    let lat = [0.5, 1.5];
    let opts = MaskOptions {
        area_mode: AreaMode::Planar,
        parallel: false,
        ..Default::default()
    };
    let weights = [
        1.0, 2.0, 1.0, 1.0, // row 0
        3.0, 1.0, 1.0, 1.0, // row 1
    ];
    let plan = regions
        .build_rectilinear_reduction_plan(&lon, &lat, Some(&weights), false, false, opts)
        .unwrap();

    // Slice 0: R0 has code 10 (w=1+2=3) vs code 20 (w=3) => tie-break smallest code 10; R1 has code 99 (nodata) & code 5
    // Slice 1: R0 all nodata (99); R1 code 7 (w=3) vs code 8 (w=1)
    let data: Vec<i64> = vec![
        10, 10, 99, 5, 20, 99, 5,
        99, // slice 0 (wait: row1 R0 is [20(w=3), 99(w=1)], R1 is [5, 99])
        99, 99, 7, 7, 99, 99, 7, 8, // slice 1
    ];
    for par in [false, true] {
        let vc = plan
            .reduce_value_counts_i64(&data, 2, Some(99), None, par)
            .unwrap();
        assert_eq!(vc[0], vec![(10, 3.0), (20, 3.0)]);
        assert_eq!(vc[1], vec![(5, 2.0)]);
        assert!(vc[2].is_empty());
        assert_eq!(vc[3], vec![(7, 3.0), (8, 1.0)]);

        let maj = plan
            .reduce_majority_i64(&data, 2, Some(99), None, par)
            .unwrap();
        assert_eq!(maj[0], 10.0); // tie between 10 and 20 broken deterministically to smallest code 10
        assert_eq!(maj[1], 5.0);
        assert!(maj[2].is_nan());
        assert_eq!(maj[3], 7.0);

        // min_valid_frac = 0.9: R0 slice 0 has valid=6/total=7 (~0.857 < 0.9) => NaN
        let maj_mvf = plan
            .reduce_majority_i64(&data, 2, Some(99), Some(0.9), par)
            .unwrap();
        assert!(maj_mvf[0].is_nan());
    }
}

#[test]
fn test_polygonize_2d_mask_holes_saddles_and_roundtrip() {
    // 5x5 grid:
    // - Label 1 forms a square ring (rows 0..5, cols 0..5) with a 2-cell diagonal hole (-1) at (1,1) & (2,2),
    //   EXCEPT let's put label 1 around a 1-cell hole AND a 2-cell diagonal island of label 2!
    // Mask (row 0 = top or bottom depending on lat; use ascending lat [0.5..4.5]):
    #[rustfmt::skip]
    let mask = vec![
        1, 1, 1, 1, 1,
        1,-1, 1, 2,-1,
        1, 1, 1,-1, 2,
        1,-1, 1, 1, 1,
        1, 1,-1, 1, 1,
    ];
    let lon = [0.5, 1.5, 2.5, 3.5, 4.5];
    let lat = [0.5, 1.5, 2.5, 3.5, 4.5];
    let lon_edges = infer_cell_edges(&lon, None).unwrap();
    let lat_edges = infer_cell_edges(&lat, None).unwrap();

    let (labels, poly_regs) =
        polygonize_2d_mask(&mask, (5, 5), &lon_edges, &lat_edges, -1, None).unwrap();
    assert_eq!(labels, vec![1, 2]);
    let remask = poly_regs
        .mask_rectilinear_i32(&lon, &lat, MaskOptions::default())
        .unwrap();
    let expected_mapped: Vec<i32> = mask
        .iter()
        .map(|&v| {
            if v == -1 {
                -1
            } else if v == 1 {
                0
            } else {
                1
            }
        })
        .collect();
    assert_eq!(remask, expected_mapped);

    // Check simplification still produces valid PreparedRegions
    let (labels_simp, simp_regs) =
        polygonize_2d_mask(&mask, (5, 5), &lon_edges, &lat_edges, -1, Some(0.05)).unwrap();
    assert_eq!(labels_simp, vec![1, 2]);
    assert_eq!(simp_regs.len(), 2);
}

#[test]
fn test_curvilinear_adaptive_strip_batching_and_polar_parity() {
    let n_lat = 20usize;
    let n_lon = 36usize;
    let plane = n_lat * n_lon;
    let mut lon = vec![0.0_f64; plane];
    let mut lat = vec![0.0_f64; plane];
    for r in 0..n_lat {
        let py = -88.0 + (r as f64) * (176.0 / ((n_lat - 1) as f64));
        for c in 0..n_lon {
            lon[r * n_lon + c] = -175.0 + (c as f64) * 10.0;
            lat[r * n_lon + c] = py;
        }
    }
    let (lon_b, lat_b) = infer_curvilinear_bounds(&lon, &lat, (n_lat, n_lon)).unwrap();
    let mut builder = RegionArenaBuilder::new();
    let arctic_x = [-180.0, 0.0, 180.0];
    let arctic_y = [65.0, 68.0, 65.0];
    builder
        .push_region(0, "Arctic", "ARO", None, &[(&arctic_x, &arctic_y, vec![])])
        .unwrap();
    let u_x = [-40.0, 40.0, 40.0, 20.0, 20.0, -20.0, -20.0, -40.0];
    let u_y = [-10.0, -10.0, 30.0, 30.0, 10.0, 10.0, 30.0, 30.0];
    builder
        .push_region(1, "Concave", "CON", None, &[(&u_x, &u_y, vec![])])
        .unwrap();
    let regions = PreparedRegions::new(builder.build()).unwrap();

    let opts_seq = MaskOptions {
        area_mode: AreaMode::Spherical,
        parallel: false,
        ..Default::default()
    };
    let opts_par = MaskOptions {
        area_mode: AreaMode::Spherical,
        parallel: true,
        ..Default::default()
    };

    let b_seq = regions
        .mask_curvilinear_3d_bool(&lon, &lat, (n_lat, n_lon), opts_seq)
        .unwrap();
    let b_par = regions
        .mask_curvilinear_3d_bool(&lon, &lat, (n_lat, n_lon), opts_par)
        .unwrap();
    assert_eq!(b_seq, b_par);

    let f_seq = regions
        .mask_curvilinear_3d_frac_f64(&lon_b, &lat_b, (n_lat, n_lon), opts_seq)
        .unwrap();
    let f_par = regions
        .mask_curvilinear_3d_frac_f64(&lon_b, &lat_b, (n_lat, n_lon), opts_par)
        .unwrap();
    assert_eq!(f_seq, f_par);
}

#[test]
fn test_topology_auto_repair_spikes_collinear_bowties_keyholes_and_polar() {
    // 1. Messy box: unclosed, duplicate vertices, NaN vertex, 180-deg fold-back spike,
    //    collinear straight-border points, plus a zero-area degenerate hole.
    let messy_x = [0.0, 5.0, 10.0, 10.0, 14.0, 10.0, 10.0, 5.0, 0.0, f64::NAN];
    let messy_y = [0.0, 0.0, 0.0, 5.0, 5.0, 5.0, 10.0, 10.0, 10.0, 3.0];
    let deg_hole_x = [2.0, 4.0, 6.0];
    let deg_hole_y = [2.0, 2.0, 2.0];
    let mut b1 = RegionArenaBuilder::new();
    b1.push_region(
        1,
        "MessyBox",
        "MBX",
        None,
        &[(&messy_x, &messy_y, vec![(&deg_hole_x, &deg_hole_y)])],
    )
    .unwrap();
    let r1 = PreparedRegions::new(b1.build()).unwrap();
    let lon_cell = [5.0, 15.0];
    let lat_cell = [5.0];
    let opts = MaskOptions {
        area_mode: AreaMode::Planar,
        parallel: false,
        ..Default::default()
    };
    let frac = r1
        .mask_rectilinear_3d_frac_with_bounds(
            &lon_cell,
            &lat_cell,
            Some(&[0.0, 10.0, 20.0]),
            Some(&[0.0, 10.0]),
            opts,
        )
        .unwrap();
    assert!((frac[0] - 1.0).abs() < 1e-6);
    assert_eq!(frac[1], 0.0);

    // 2. X-crossing bowtie covering [0,10]x[0,10]: exact area 50.0 (two triangles of area 25.0)
    let x_bow = [0.0, 10.0, 10.0, 0.0];
    let y_bow = [0.0, 10.0, 0.0, 10.0];
    let mut b2 = RegionArenaBuilder::new();
    b2.push_region(2, "Bowtie", "BOW", None, &[(&x_bow, &y_bow, vec![])])
        .unwrap();
    let r2 = PreparedRegions::new(b2.build()).unwrap();
    let bow_frac = r2
        .mask_rectilinear_3d_frac_with_bounds(
            &[5.0],
            &[5.0],
            Some(&[0.0, 10.0]),
            Some(&[0.0, 10.0]),
            opts,
        )
        .unwrap();
    assert!((bow_frac[0] - 0.5).abs() < 1e-6);

    // 3. Figure-8 pinched at (5,5): left triangle (0,0)-(5,5)-(0,10) & right triangle (10,10)-(5,5)-(10,0)
    let fig_x = [0.0, 5.0, 0.0, 0.0, 5.0, 10.0, 10.0, 5.0];
    let fig_y = [0.0, 5.0, 10.0, 0.0, 5.0, 0.0, 10.0, 5.0];
    let mut b3 = RegionArenaBuilder::new();
    b3.push_region(3, "Figure8", "FG8", None, &[(&fig_x, &fig_y, vec![])])
        .unwrap();
    let r3 = PreparedRegions::new(b3.build()).unwrap();
    let probe_lon = [2.0, 8.0, 5.0, 5.0];
    let probe_lat = [5.0, 8.0];
    let m3 = r3
        .mask_rectilinear_i32(&probe_lon, &probe_lat, opts)
        .unwrap();
    // (row=0, lat=5): lon=2 inside left lobe, lon=8 inside right lobe (region_idx=0)
    assert_eq!(m3[0], 0);
    assert_eq!(m3[1], 0);
    // (row=1, lat=8): lon=5 outside
    assert_eq!(m3[6], -1);

    // 4. ESRI keyhole donut: outer [0..10]x[0..10] pinched to interior cutout [3..7]x[3..7]
    let key_x = [0.0, 10.0, 10.0, 0.0, 0.0, 3.0, 3.0, 7.0, 7.0, 3.0];
    let key_y = [0.0, 0.0, 10.0, 10.0, 0.0, 3.0, 7.0, 7.0, 3.0, 3.0];
    let mut b4 = RegionArenaBuilder::new();
    b4.push_region(4, "Keyhole", "KEY", None, &[(&key_x, &key_y, vec![])])
        .unwrap();
    let r4 = PreparedRegions::new(b4.build()).unwrap();
    let key_m = r4
        .mask_rectilinear_i32(&[1.0, 5.0], &[1.0, 5.0], opts)
        .unwrap();
    assert_eq!(key_m[0], 0); // (1,1) in shell (region_idx=0)
    assert_eq!(key_m[3], -1); // (5,5) inside keyhole cutout -> outside!
    let key_f = r4
        .mask_rectilinear_3d_frac_with_bounds(
            &[5.0],
            &[5.0],
            Some(&[0.0, 10.0]),
            Some(&[0.0, 10.0]),
            opts,
        )
        .unwrap();
    assert!((key_f[0] - 0.84).abs() < 1e-6);

    // 5. Open polar cap coastline preserved + degenerate sliver rejected cleanly
    let arc_x = [-180.0, 0.0, 180.0];
    let arc_y = [65.0, 68.0, 65.0];
    let mut b5 = RegionArenaBuilder::new();
    b5.push_region(5, "Polar", "POL", None, &[(&arc_x, &arc_y, vec![])])
        .unwrap();
    assert_eq!(b5.build().parts[0].pole_mode, PoleMode::North);

    let mut b6 = RegionArenaBuilder::new();
    let bad = b6.push_region(
        6,
        "Degenerate",
        "DEG",
        None,
        &[(&[0.0, 5.0, 10.0], &[0.0, 0.0, 0.0], vec![])],
    );
    assert!(matches!(bad, Err(CoreError::InvalidGeometry(_))));
}

#[test]
fn test_bitpacked_3d_masks_and_helpers_parity() {
    // 65 overlapping boxes across a 10x12 rectilinear grid (exercises 9 byte planes, bit boundaries,
    // padding bit masking, 64-limit u64 error, and active drop=True).
    let mut builder = RegionArenaBuilder::new();
    for i in 0..65_i32 {
        let x0 = (i % 10) as f64 * 1.0;
        let y0 = ((i / 10) % 7) as f64 * 1.0;
        let xs = [x0, x0 + 3.0, x0 + 3.0, x0];
        let ys = [y0, y0, y0 + 3.0, y0 + 3.0];
        builder
            .push_region(
                100 + i,
                format!("R{i}"),
                format!("r{i}"),
                None,
                &[(&xs, &ys, vec![])],
            )
            .unwrap();
    }
    let regions = PreparedRegions::new(builder.build()).unwrap();
    let lon: Vec<f64> = (0..12).map(|c| 0.5 + c as f64).collect();
    let lat: Vec<f64> = (0..10).map(|r| 0.5 + r as f64).collect();
    let plane = lat.len() * lon.len();

    for use_ov in [false, true] {
        let opts = MaskOptions {
            use_overlap_resolution: use_ov,
            parallel: true,
            ..Default::default()
        };
        let dense_bool = regions.mask_rectilinear_3d_bool(&lon, &lat, opts).unwrap();
        let dense_bp = regions
            .mask_rectilinear_3d_bitpacked(&lon, &lat, None, opts)
            .unwrap();
        assert_eq!(dense_bp.len(), 65usize.div_ceil(8) * plane);
        assert_eq!(
            unpack_bitpacked_3d(&dense_bp, 65, plane).unwrap(),
            dense_bool
        );
        assert_eq!(pack_bool_3d(&dense_bool, 65, plane).unwrap(), dense_bp);
        assert!(bitpacked_to_u64(&dense_bp, 65, plane).is_err());

        // Single-region extract matches row slice of dense_bool
        for pos in [0usize, 7, 8, 63, 64] {
            let one = unpack_bitpacked_region(&dense_bp, 65, plane, pos).unwrap();
            assert_eq!(&one[..], &dense_bool[pos * plane..(pos + 1) * plane]);
        }

        // drop=True active parity (3D masks preserve overlaps regardless of use_overlap_resolution)
        let (act_bool_idx, act_bool) = regions
            .mask_rectilinear_3d_bool_active(&lon, &lat, opts)
            .unwrap();
        let (act_bp_idx, act_bp) = regions
            .mask_rectilinear_3d_bitpacked_active(&lon, &lat, None, opts)
            .unwrap();
        assert_eq!(act_bp_idx, act_bool_idx);
        assert_eq!(
            unpack_bitpacked_3d(&act_bp, act_bp_idx.len(), plane).unwrap(),
            act_bool
        );

        // count / any / to_2d parity against dense_bool
        let counts = bitpacked_count(&dense_bp, 65, plane).unwrap();
        let anys = bitpacked_any(&dense_bp, 65, plane).unwrap();
        let nums: Vec<i32> = (100..165).collect();
        let flat = bitpacked_to_2d_i32(&dense_bp, &nums, plane, -1).unwrap();
        for c in 0..plane {
            let mut expected_cnt = 0u16;
            let mut expected_first = -1i32;
            for r in 0..65 {
                if dense_bool[r * plane + c] != 0 {
                    expected_cnt += 1;
                    if expected_first == -1 {
                        expected_first = nums[r];
                    }
                }
            }
            assert_eq!(counts[c], expected_cnt);
            assert_eq!(anys[c], u8::from(expected_cnt > 0));
            assert_eq!(flat[c], expected_first);
        }
    }

    // 64 regions -> exact uint64 2.5D packing (including bit 63) + min_frac + curvilinear + unstructured + healpix
    let mut b64 = RegionArenaBuilder::new();
    for i in 0..64_i32 {
        let xs = [0.0, 4.0, 4.0, 0.0];
        let ys = [0.0, 0.0, 4.0, 4.0];
        b64.push_region(
            i,
            format!("Q{i}"),
            format!("q{i}"),
            None,
            &[(&xs, &ys, vec![])],
        )
        .unwrap();
    }
    let regs64 = PreparedRegions::new(b64.build()).unwrap();
    let opts = MaskOptions {
        use_overlap_resolution: false,
        parallel: false,
        ..Default::default()
    };
    let bp64 = regs64
        .mask_rectilinear_3d_bitpacked(&lon, &lat, Some(0.5), opts)
        .unwrap();
    let u64_25d = bitpacked_to_u64(&bp64, 64, plane).unwrap();
    assert_eq!(u64_25d[0], u64::MAX); // cell (0.5, 0.5) inside all 64 regions
    assert_eq!(u64_25d[plane - 1], 0); // cell (11.5, 9.5) outside

    // Curvilinear / unstructured / HEALPix parity vs dense_bool
    let nlat = lat.len();
    let nlon = lon.len();
    let mut lon2d = Vec::with_capacity(nlat * nlon);
    let mut lat2d = Vec::with_capacity(nlat * nlon);
    for &y in &lat {
        for &x in &lon {
            lon2d.push(x);
            lat2d.push(y);
        }
    }
    let (curv_idx, curv_bp) = regs64
        .mask_curvilinear_3d_bitpacked_active(&lon2d, &lat2d, None, (nlat, nlon), None, opts)
        .unwrap();
    let (curv_b_idx, curv_b) = regs64
        .mask_curvilinear_3d_bool_active(&lon2d, &lat2d, (nlat, nlon), opts)
        .unwrap();
    assert_eq!(curv_idx, curv_b_idx);
    assert_eq!(
        unpack_bitpacked_3d(&curv_bp, curv_idx.len(), plane).unwrap(),
        curv_b
    );

    let (un_idx, un_bp) = regs64
        .mask_unstructured_3d_bitpacked_active(&lon2d, &lat2d, opts)
        .unwrap();
    let (un_b_idx, un_b) = regs64
        .mask_unstructured_3d_bool_active(&lon2d, &lat2d, opts)
        .unwrap();
    assert_eq!(un_idx, un_b_idx);
    assert_eq!(
        unpack_bitpacked_3d(&un_bp, un_idx.len(), plane).unwrap(),
        un_b
    );

    let (hp_idx, hp_bp) = regs64
        .mask_healpix_3d_bitpacked_active(4, true, None, opts)
        .unwrap();
    let (hp_b_idx, hp_b) = regs64
        .mask_healpix_3d_bool_active(4, true, None, opts)
        .unwrap();
    assert_eq!(hp_idx, hp_b_idx);
    assert_eq!(
        unpack_bitpacked_3d(&hp_bp, hp_idx.len(), 12 * 16).unwrap(),
        hp_b
    );
}

#[test]
fn test_coastal_halo_fill_wrap_and_connectivity() {
    // 1) 4-connectivity vs 8-connectivity on a 3x3 grid with single finite corner (0, 0) = 10.0
    #[rustfmt::skip]
    let grid = vec![
        10.0, f64::NAN, f64::NAN,
        f64::NAN, f64::NAN, f64::NAN,
        f64::NAN, f64::NAN, f64::NAN,
    ];
    let c4 = fill_coastal_halo_f64(&grid, 1, 3, 3, 1, false, 4, false).unwrap();
    assert_eq!(c4[0], 10.0);
    assert_eq!(c4[1], 10.0); // (0, 1) filled
    assert_eq!(c4[3], 10.0); // (1, 0) filled
    assert!(c4[4].is_nan()); // (1, 1) diagonal stays NaN under 4-conn
    assert!(c4[2].is_nan());
    assert!(c4[6].is_nan());

    let c8 = fill_coastal_halo_f64(&grid, 1, 3, 3, 1, false, 8, false).unwrap();
    assert_eq!(c8[1], 10.0);
    assert_eq!(c8[3], 10.0);
    assert_eq!(c8[4], 10.0); // (1, 1) diagonal filled under 8-conn
    assert!(c8[2].is_nan());
    assert!(c8[8].is_nan());

    // Multi-iteration (2 passes under 8-conn reaches entire 3x3 grid)
    let c8_2 = fill_coastal_halo_f64(&grid, 1, 3, 3, 2, false, 8, false).unwrap();
    assert!(c8_2.iter().all(|&v| v == 10.0));

    // Zero iterations leaves array unchanged
    let c0 = fill_coastal_halo_f64(&grid, 1, 3, 3, 0, false, 8, false).unwrap();
    assert_eq!(c0[0], 10.0);
    assert!(c0[1..].iter().all(|v| v.is_nan()));

    // 2) Inverse-distance weighting (cardinal weight 1.0 at (0,0) vs diagonal weight 1/sqrt(2) at (1,2) around (0,1))
    #[rustfmt::skip]
    let w_grid = vec![
        10.0, f64::NAN, f64::NAN,
        f64::NAN, f64::NAN, 20.0,
        f64::NAN, f64::NAN, f64::NAN,
    ];
    let w_out64 = fill_coastal_halo_f64(&w_grid, 1, 3, 3, 1, false, 8, false).unwrap();
    let expected = (10.0 + 20.0 * FRAC_1_SQRT_2) / (1.0 + FRAC_1_SQRT_2);
    assert!((w_out64[1] - expected).abs() < 1e-12);

    // f32 parity across 2 leading slices
    let mut w_grid_f32: Vec<f32> = w_grid.iter().map(|&v| v as f32).collect();
    w_grid_f32.extend_from_slice(&w_grid.iter().map(|&v| v as f32).collect::<Vec<f32>>());
    let w_out32 = fill_coastal_halo_f32(&w_grid_f32, 2, 3, 3, 1, false, 8, true).unwrap();
    assert!((w_out32[1] - (expected as f32)).abs() < 1e-5);
    assert!((w_out32[9 + 1] - (expected as f32)).abs() < 1e-5);

    // 3) Global zonal wrap_lon=true vs wrap_lon=false on a 2x4 grid
    #[rustfmt::skip]
    let seam_grid = vec![
        4.0, f64::NAN, f64::NAN, f64::NAN,
        f64::NAN, f64::NAN, f64::NAN, f64::NAN,
    ];
    let wrapped = fill_coastal_halo_f64(&seam_grid, 1, 2, 4, 1, true, 4, false).unwrap();
    assert_eq!(wrapped[1], 4.0);
    assert_eq!(wrapped[3], 4.0); // wrapped across lon seam (c=0 -> c=3)
    assert_eq!(wrapped[4], 4.0);
    let unwrapped = fill_coastal_halo_f64(&seam_grid, 1, 2, 4, 1, false, 4, false).unwrap();
    assert!(unwrapped[3].is_nan());

    // Invalid connectivity errors cleanly
    assert!(matches!(
        fill_coastal_halo_f64(&grid, 1, 3, 3, 1, false, 6, false),
        Err(CoreError::InvalidGrid(_))
    ));
}

#[test]
fn test_mask_points_and_nearest_region_coastal_snapping() {
    let mut builder = RegionArenaBuilder::new();
    // Region 0: [0, 10] x [0, 10] with interior hole [3, 7] x [3, 7]
    let ext_x = [0.0, 10.0, 10.0, 0.0];
    let ext_y = [0.0, 0.0, 10.0, 10.0];
    let hole_x = [3.0, 7.0, 7.0, 3.0];
    let hole_y = [3.0, 3.0, 7.0, 7.0];
    builder
        .push_region(
            0,
            "Shell",
            "SH",
            None,
            &[(&ext_x, &ext_y, vec![(&hole_x, &hole_y)])],
        )
        .unwrap();
    // Region 1: [170, 179] x [0, 10] near antimeridian
    let am_x = [170.0, 179.0, 179.0, 170.0];
    let am_y = [0.0, 0.0, 10.0, 10.0];
    builder
        .push_region(1, "EastEdge", "EE", None, &[(&am_x, &am_y, vec![])])
        .unwrap();
    let regions = PreparedRegions::new(builder.build()).unwrap();

    // Points:
    // 0: (1.0, 1.0) inside shell -> dist=0.0
    // 1: (10.5, 5.0) ~55.4 km east of Region 0
    // 2: (12.0, 5.0) ~221.5 km east of Region 0
    // 3: (5.0, 5.0) inside interior hole -> snaps to hole boundary (2 deg ~222 km)
    // 4: (-179.5, 5.0) 1.5 deg east of Region 1 across antimeridian (~166 km)
    // 5: (NaN, 5.0) -> (-1, NaN)
    let lons = [1.0, 10.5, 12.0, 5.0, -179.5, f64::NAN];
    let lats = [1.0, 5.0, 5.0, 5.0, 5.0, 5.0];

    let opts_wrap = MaskOptions {
        wrap_lon: true,
        parallel: false,
        ..Default::default()
    };

    // Thresholded coastal snapping (max_distance_km = 100 km)
    let (idx_100, dist_100) = regions
        .mask_points_i32_with_distance(&lons, &lats, false, Some(100.0), false, opts_wrap)
        .unwrap();
    assert_eq!(idx_100[0], 0);
    assert_eq!(dist_100[0], 0.0);
    assert_eq!(idx_100[1], 0);
    assert!(dist_100[1] > 50.0 && dist_100[1] < 60.0);
    assert_eq!(idx_100[2], -1);
    assert!(dist_100[2].is_nan());
    assert_eq!(idx_100[3], -1);
    assert!(dist_100[3].is_nan());
    assert_eq!(idx_100[4], -1);
    assert!(dist_100[4].is_nan());
    assert_eq!(idx_100[5], -1);
    assert!(dist_100[5].is_nan());

    // Unbounded nearest snapping (nearest=true, wrap_lon=true)
    let (idx_near, dist_near) = regions
        .mask_points_i32_with_distance(&lons, &lats, true, None, false, opts_wrap)
        .unwrap();
    assert_eq!(idx_near[0], 0);
    assert_eq!(dist_near[0], 0.0);
    assert_eq!(idx_near[1], 0);
    assert_eq!(idx_near[2], 0);
    assert!(dist_near[2] > 210.0 && dist_near[2] < 230.0);
    assert_eq!(idx_near[3], 0); // hole interior snapped to hole boundary
    assert!(dist_near[3] > 210.0 && dist_near[3] < 235.0);
    assert_eq!(idx_near[4], 1); // antimeridian wrap snap to Region 1
    assert!(dist_near[4] > 155.0 && dist_near[4] < 175.0);
    assert_eq!(idx_near[5], -1);
    assert!(dist_near[5].is_nan());

    // Planar hole boundary check (exact Euclidean distance = 2.0) & wrap_lon=false antimeridian check
    let (idx_planar, dist_planar) = regions
        .mask_points_i32_with_distance(&[5.0], &[5.0], true, None, true, opts_wrap)
        .unwrap();
    assert_eq!(idx_planar[0], 0);
    assert!((dist_planar[0] - 2.0).abs() < 1e-12);

    let opts_nowrap = MaskOptions {
        wrap_lon: false,
        parallel: false,
        ..Default::default()
    };
    // Spherical snapping operates on S^2 (inherently periodic mod 360 deg), so (-179.5, 5.0)
    // still matches Region 1 (~166 km) even when wrap_lon=false; planar mode does not wrap.
    let (idx_nowrap, dist_nowrap) = regions
        .mask_points_i32_with_distance(&[-179.5], &[5.0], false, Some(200.0), false, opts_nowrap)
        .unwrap();
    assert_eq!(idx_nowrap[0], 1);
    assert!(dist_nowrap[0] > 155.0 && dist_nowrap[0] < 175.0);

    let (idx_planar_nowrap, dist_planar_nowrap) = regions
        .mask_points_i32_with_distance(&[-179.5], &[5.0], false, Some(10.0), true, opts_nowrap)
        .unwrap();
    assert_eq!(idx_planar_nowrap[0], -1);
    assert!(dist_planar_nowrap[0].is_nan());
}

#[test]
fn test_bitpacked_plan_and_rmxp_persistence_roundtrip() {
    // 10 regions (> 1 byte plane) on an 8x10 rectilinear grid
    let mut boxes = Vec::new();
    for i in 0..10_i32 {
        let x0 = (i % 5) as f64 * 2.0;
        let y0 = (i / 5) as f64 * 20.0 - 20.0;
        boxes.push((i, "R", BBox::new(x0, y0, x0 + 3.0, y0 + 25.0)));
    }
    let regions = build_box_regions(&boxes);
    let lon: Vec<f64> = (0..10).map(|c| 0.5 + c as f64).collect();
    let lat: Vec<f64> = (0..8).map(|r| -35.0 + (r as f64) * 10.0).collect();
    let weights: Vec<f64> = (0..80).map(|k| 1.0 + (k % 5) as f64 * 0.25).collect();
    let opts = MaskOptions {
        use_overlap_resolution: false,
        parallel: true,
        ..Default::default()
    };

    let dense_bool = regions.mask_rectilinear_3d_bool(&lon, &lat, opts).unwrap();
    let dense_bp = regions
        .mask_rectilinear_3d_bitpacked(&lon, &lat, None, opts)
        .unwrap();

    let dense_plan = ReductionPlan::from_dense_mask_3d_bool(
        &dense_bool,
        10,
        &[8, 10],
        Some(&lat),
        Some(&weights),
        true,
    )
    .unwrap();
    let bp_plan = ReductionPlan::from_bitpacked_mask(
        &dense_bp,
        10,
        &[8, 10],
        Some(&lat),
        Some(&weights),
        true,
    )
    .unwrap();
    assert_eq!(bp_plan, dense_plan);

    // Persistence roundtrip via RMXP v1
    let meta = br#"{"grid_kind":"rectilinear","grid_shape":[8,10]}"#;
    let rmxp = bp_plan.to_rmxp_bytes(meta);
    let (rt_plan, rt_meta) = ReductionPlan::from_rmxp_bytes(&rmxp).unwrap();
    assert_eq!(rt_plan, bp_plan);
    assert_eq!(rt_meta, meta);

    // Reduction parity on roundtripped plan
    let data: Vec<f64> = (0..80).map(|k| (k as f64) * 0.5 - 12.0).collect();
    let kinds = [
        ReductionKind::Mean,
        ReductionKind::Skew,
        ReductionKind::Kurtosis,
        ReductionKind::ArgMax,
        ReductionKind::WeightSum,
    ];
    let r1 = bp_plan
        .reduce_multi_f64(&data, 1, &kinds, None, true)
        .unwrap();
    let r2 = rt_plan
        .reduce_multi_f64(&data, 1, &kinds, None, false)
        .unwrap();
    for (a, b) in r1.iter().zip(r2.iter()) {
        assert!((a.is_nan() && b.is_nan()) || (a - b).abs() < 1e-12);
    }

    // Checksum / header corruption detection
    let mut bad_payload = rmxp.clone();
    bad_payload[45] ^= 0x01;
    assert!(ReductionPlan::from_rmxp_bytes(&bad_payload).is_err());

    let mut bad_checksum = rmxp.clone();
    let last = bad_checksum.len() - 1;
    bad_checksum[last] ^= 0x80;
    assert!(ReductionPlan::from_rmxp_bytes(&bad_checksum).is_err());

    let mut bad_magic = rmxp.clone();
    bad_magic[0] = b'X';
    assert!(ReductionPlan::from_rmxp_bytes(&bad_magic).is_err());

    assert!(ReductionPlan::from_rmxp_bytes(&rmxp[..rmxp.len() - 1]).is_err());
}

#[test]
fn test_higher_moments_arg_extrema_and_spherical_cell_areas() {
    // 1) MomentAccum exact formula & parallel chunk merge parity
    let xs = [1.0, 2.0, 2.0, 4.0, 10.0, f64::NAN];
    let ws = [1.0, 2.0, 1.5, 3.0, 0.5, 10.0];
    let mut w_sum = 0.0;
    let mut wx_sum = 0.0;
    for (&x, &w) in xs.iter().zip(ws.iter()) {
        if x.is_finite() && w > 0.0 {
            w_sum += w;
            wx_sum += w * x;
        }
    }
    let mu = wx_sum / w_sum;
    let mut m2 = 0.0;
    let mut m3 = 0.0;
    let mut m4 = 0.0;
    for (&x, &w) in xs.iter().zip(ws.iter()) {
        if x.is_finite() && w > 0.0 {
            let d = x - mu;
            m2 += w * d * d;
            m3 += w * d * d * d;
            m4 += w * d * d * d * d;
        }
    }
    let exact_skew = (m3 / w_sum) / (m2 / w_sum).powf(1.5);
    let exact_kurt = (m4 / w_sum) / (m2 / w_sum).powi(2) - 3.0;

    let mut single = MomentAccum::default();
    for (&x, &w) in xs.iter().zip(ws.iter()) {
        single.push(x, w);
    }
    assert!((single.finalize_skew() - exact_skew).abs() < 1e-12);
    assert!((single.finalize_kurtosis() - exact_kurt).abs() < 1e-12);

    let mut left = MomentAccum::default();
    let mut right = MomentAccum::default();
    for i in 0..2 {
        left.push(xs[i], ws[i]);
    }
    for i in 2..xs.len() {
        right.push(xs[i], ws[i]);
    }
    let merged = left.merge(right);
    assert!((merged.finalize_skew() - exact_skew).abs() < 1e-12);
    assert!((merged.finalize_kurtosis() - exact_kurt).abs() < 1e-12);

    // 2) ReductionPlan Skew/Kurtosis NaN gates, ArgMin/ArgMax tie-breaking, and WeightSum
    // R0: cells 0..5 (5 cells, ties on min=1.0 at cells 1 & 3, max=9.0 at cells 2 & 4)
    // R1: cells 5..8 (3 cells -> Skew finite, Kurtosis NaN)
    // R2: cells 8..10 (2 cells -> Skew NaN, Kurtosis NaN)
    // R3: empty (0 cells)
    let plan = ReductionPlan {
        n_regions: 4,
        n_cells: 10,
        indptr: vec![0, 5, 8, 10, 10],
        cell_indices: (0..10_u32).collect(),
        weights: vec![1.0, 2.0, 1.5, 3.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0],
    };
    let data = [5.0, 1.0, 9.0, 1.0, 9.0, 1.0, 2.0, 6.0, 3.0, 7.0];
    let data_f32: Vec<f32> = data.iter().map(|&v| v as f32).collect();

    for par in [false, true] {
        let (min_v, min_i) = plan
            .reduce_arg_extrema_f64(&data, 1, false, None, par)
            .unwrap();
        let (max_v, max_i) = plan
            .reduce_arg_extrema_f64(&data, 1, true, None, par)
            .unwrap();
        assert_eq!(min_v[0], 1.0);
        assert_eq!(min_i[0], 1); // tie between cell 1 and 3 -> smallest cell_idx 1
        assert_eq!(max_v[0], 9.0);
        assert_eq!(max_i[0], 2); // tie between cell 2 and 4 -> smallest cell_idx 2
        assert!(min_v[3].is_nan());
        assert_eq!(min_i[3], -1);
        assert!(max_v[3].is_nan());
        assert_eq!(max_i[3], -1);

        let (min_v32, min_i32) = plan
            .reduce_arg_extrema_f32(&data_f32, 1, false, None, par)
            .unwrap();
        assert_eq!(min_v32[0], 1.0);
        assert_eq!(min_i32[0], 1);

        let multi = plan
            .reduce_multi_f64(
                &data,
                1,
                &[
                    ReductionKind::Skew,
                    ReductionKind::Kurtosis,
                    ReductionKind::ArgMin,
                    ReductionKind::ArgMax,
                    ReductionKind::WeightSum,
                ],
                None,
                par,
            )
            .unwrap();
        // R0 (5 cells): Skew & Kurtosis finite
        assert!(multi[0].is_finite());
        assert!(multi[4].is_finite());
        assert_eq!(multi[2 * 4], 1.0); // ArgMin R0
        assert_eq!(multi[3 * 4], 2.0); // ArgMax R0
        assert!((multi[4 * 4] - 8.0).abs() < 1e-12); // WeightSum R0 = 1+2+1.5+3+0.5 = 8
                                                     // R1 (3 cells): Skew finite, Kurtosis NaN
        assert!(multi[1].is_finite());
        assert!(multi[4 + 1].is_nan());
        // R2 (2 cells): Skew NaN, Kurtosis NaN
        assert!(multi[2].is_nan());
        assert!(multi[4 + 2].is_nan());
        // R3 (empty): Skew/Kurtosis/ArgMin/ArgMax NaN, WeightSum 0.0
        assert!(multi[3].is_nan());
        assert!(multi[4 + 3].is_nan());
        assert!(multi[2 * 4 + 3].is_nan());
        assert!(multi[3 * 4 + 3].is_nan());
        assert_eq!(multi[4 * 4 + 3], 0.0);
    }

    // Constant values -> Skew & Kurtosis NaN; min_valid_frac gate failure -> NaN
    let const_data = [3.0; 10];
    let sk_const = plan
        .reduce_f64(&const_data, 1, ReductionKind::Skew, false)
        .unwrap();
    let ku_const = plan
        .reduce_f64(&const_data, 1, ReductionKind::Kurtosis, false)
        .unwrap();
    assert!(sk_const[0].is_nan());
    assert!(ku_const[0].is_nan());

    let mut nan_data = data;
    nan_data[1] = f64::NAN;
    nan_data[3] = f64::NAN; // drops 5 of 8 weight -> 3/8 = 0.375 < 0.5
    let gated = plan
        .reduce_f64_with_min_valid_frac(&nan_data, 1, ReductionKind::WeightSum, Some(0.5), false)
        .unwrap();
    assert!(gated[0].is_nan());

    // Large single-region parallel vs sequential parity (nnz >= 16_384)
    let big_n = 20_000usize;
    let big_plan = ReductionPlan {
        n_regions: 1,
        n_cells: big_n,
        indptr: vec![0, big_n],
        cell_indices: (0..big_n as u32).collect(),
        weights: (0..big_n).map(|i| 1.0 + (i % 7) as f64 * 0.1).collect(),
    };
    let big_vals: Vec<f64> = (0..big_n)
        .map(|i| {
            if i == 100 || i == 17_000 {
                -50.0 // tie at 100 vs 17000 -> ArgMin must pick 100
            } else if i == 500 || i == 18_500 {
                99.0 // tie at 500 vs 18500 -> ArgMax must pick 500
            } else {
                ((i % 97) as f64) * 0.25
            }
        })
        .collect();
    for kind in [
        ReductionKind::Skew,
        ReductionKind::Kurtosis,
        ReductionKind::ArgMin,
        ReductionKind::ArgMax,
        ReductionKind::WeightSum,
    ] {
        let p = big_plan.reduce_f64(&big_vals, 1, kind, true).unwrap();
        let s = big_plan.reduce_f64(&big_vals, 1, kind, false).unwrap();
        assert!(
            (p[0] - s[0]).abs() <= 1e-12 * s[0].abs().max(1.0),
            "parallel mismatch for {kind:?}: p={} s={}",
            p[0],
            s[0]
        );
    }
    assert_eq!(
        big_plan
            .reduce_f64(&big_vals, 1, ReductionKind::ArgMin, true)
            .unwrap()[0],
        100.0
    );
    assert_eq!(
        big_plan
            .reduce_f64(&big_vals, 1, ReductionKind::ArgMax, true)
            .unwrap()[0],
        500.0
    );

    // 3) Exact spherical cell-area helpers
    let earth_area = 4.0 * PI * EARTH_RADIUS_KM * EARTH_RADIUS_KM;
    let lon_b: Vec<f64> = (0..=72).map(|i| -180.0 + (i as f64) * 5.0).collect();
    let lat_b: Vec<f64> = (0..=36).map(|i| -90.0 + (i as f64) * 5.0).collect();
    let rect_areas = rectilinear_cell_areas_km2(&lon_b, &lat_b).unwrap();
    assert_eq!(rect_areas.len(), 36 * 72);
    let rect_sum: f64 = rect_areas.iter().sum();
    assert!((rect_sum - earth_area).abs() / earth_area < 1e-12);

    let hp_area = healpix_cell_area_km2(16).unwrap();
    let hp_sum = 12.0 * 16.0 * 16.0 * hp_area;
    assert!((hp_sum - earth_area).abs() / earth_area < 1e-12);
    assert!(healpix_cell_area_km2(0).is_err());

    // Curvilinear Girard quad areas on a 1°x1° patch [0..10] x [0..10] + NaN corner handling
    let q_lon_1d: Vec<f64> = (0..=10).map(|i| i as f64).collect();
    let q_lat_1d: Vec<f64> = (0..=10).map(|i| i as f64).collect();
    let q_rect = rectilinear_cell_areas_km2(&q_lon_1d, &q_lat_1d).unwrap();
    let mut q_lon_2d = Vec::with_capacity(11 * 11);
    let mut q_lat_2d = Vec::with_capacity(11 * 11);
    for &y in &q_lat_1d {
        for &x in &q_lon_1d {
            q_lon_2d.push(x);
            q_lat_2d.push(y);
        }
    }
    let q_curvi = curvilinear_quad_areas_km2(&q_lon_2d, &q_lat_2d, 10, 10).unwrap();
    assert_eq!(q_curvi.len(), 100);
    for (a, b) in q_curvi.iter().zip(q_rect.iter()) {
        assert!((*a - *b).abs() / *b < 1e-4);
    }
    q_lon_2d[0] = f64::NAN;
    let q_nan = curvilinear_quad_areas_km2(&q_lon_2d, &q_lat_2d, 10, 10).unwrap();
    assert_eq!(q_nan[0], 0.0);
    assert!(q_nan[1] > 0.0);
}

#[test]
fn test_fgb_write_read_and_bbox_pushdown() {
    let mut features = Vec::new();
    for i in 0..12_usize {
        let col = i % 4;
        let row = i / 4;
        let x0 = (col as f64) * 20.0;
        let y0 = (row as f64) * 20.0;
        let parts = if i == 0 {
            // Polygon with exterior + interior hole
            vec![vec![
                vec![
                    (x0, y0),
                    (x0 + 10.0, y0),
                    (x0 + 10.0, y0 + 10.0),
                    (x0, y0 + 10.0),
                    (x0, y0),
                ],
                vec![
                    (x0 + 3.0, y0 + 3.0),
                    (x0 + 3.0, y0 + 7.0),
                    (x0 + 7.0, y0 + 7.0),
                    (x0 + 7.0, y0 + 3.0),
                    (x0 + 3.0, y0 + 3.0),
                ],
            ]]
        } else if i == 1 {
            // MultiPolygon with 2 disjoint parts
            vec![
                vec![vec![
                    (x0, y0),
                    (x0 + 4.0, y0),
                    (x0 + 4.0, y0 + 4.0),
                    (x0, y0 + 4.0),
                    (x0, y0),
                ]],
                vec![vec![
                    (x0 + 6.0, y0 + 6.0),
                    (x0 + 10.0, y0 + 6.0),
                    (x0 + 10.0, y0 + 10.0),
                    (x0 + 6.0, y0 + 10.0),
                    (x0 + 6.0, y0 + 6.0),
                ]],
            ]
        } else {
            vec![vec![vec![
                (x0, y0),
                (x0 + 10.0, y0),
                (x0 + 10.0, y0 + 10.0),
                (x0, y0 + 10.0),
                (x0, y0),
            ]]]
        };
        let props = vec![
            ("id".to_string(), i.to_string()),
            ("name".to_string(), format!("Reg_{i}")),
        ];
        features.push((parts, props));
    }

    // Write with multi-level Packed Hilbert R-tree (index_node_size = 4)
    let fgb_bytes = write_fgb_polygons(&features, Some(4326), 4).unwrap();

    // Full read
    let full = read_fgb_bytes(&fgb_bytes, None).unwrap();
    assert_eq!(full.features_count, 12);
    assert_eq!(full.features.len(), 12);
    let crs = full.crs.as_ref().expect("expected EPSG:4326 CRS");
    assert_eq!(crs.org.as_deref(), Some("EPSG"));
    assert_eq!(crs.code, 4326);

    // Verify hole and multipolygon features were preserved
    let f0 = full
        .features
        .iter()
        .find(|f| {
            f.properties
                .iter()
                .any(|(k, v)| k == "id" && v == &FgbPropValue::String("0".to_string()))
        })
        .unwrap();
    assert_eq!(f0.parts.len(), 1);
    assert_eq!(f0.parts[0].len(), 2);

    let f1 = full
        .features
        .iter()
        .find(|f| {
            f.properties
                .iter()
                .any(|(k, v)| k == "id" && v.to_string_value() == "1")
        })
        .unwrap();
    assert_eq!(f1.parts.len(), 2);

    // Selective bbox pushdown: feature 5 lies at col=1, row=1 -> [20..30] x [20..30]
    let sub1 = read_fgb_bytes(&fgb_bytes, Some([21.0, 21.0, 29.0, 29.0])).unwrap();
    assert_eq!(sub1.features.len(), 1);
    assert!(sub1.features[0]
        .properties
        .iter()
        .any(|(k, v)| k == "name" && v.to_string_value() == "Reg_5"));

    // Multi-feature bbox pushdown: features 2 ([40..50]x[0..10]) & 3 ([60..70]x[0..10])
    let sub2 = read_fgb_bytes(&fgb_bytes, Some([42.0, 2.0, 68.0, 8.0])).unwrap();
    let mut ids: Vec<String> = sub2
        .features
        .iter()
        .filter_map(|f| {
            f.properties
                .iter()
                .find(|(k, _)| k == "id")
                .map(|(_, v)| v.to_string_value())
        })
        .collect();
    ids.sort();
    assert_eq!(ids, vec!["2", "3"]);

    // Disjoint bbox returns empty
    let empty = read_fgb_bytes(&fgb_bytes, Some([200.0, 200.0, 210.0, 210.0])).unwrap();
    assert!(empty.features.is_empty());

    // Invalid inputs
    assert!(write_fgb_polygons(&features, None, 1).is_err());
    assert!(read_fgb_bytes(b"not_fgb!", None).is_err());
}

#[test]
fn test_has_overlap_basic_and_adjacent() {
    // Empty and single-region catalogs short-circuit to false.
    let empty = PreparedRegions::new(RegionArenaBuilder::new().build()).unwrap();
    assert!(!empty.has_overlap());

    let single = build_box_regions(&[(0, "ONLY", BBox::new(0.0, 0.0, 10.0, 10.0))]);
    assert!(!single.has_overlap());

    // Disjoint boxes -> false
    let disjoint = build_box_regions(&[
        (0, "A", BBox::new(0.0, 0.0, 10.0, 10.0)),
        (1, "B", BBox::new(20.0, 0.0, 30.0, 10.0)),
    ]);
    assert!(!disjoint.has_overlap());

    // Adjacent boxes sharing an edge or vertex (4-quadrant checkerboard) -> false
    let adjacent = build_box_regions(&[
        (0, "BL", BBox::new(0.0, 0.0, 10.0, 10.0)),
        (1, "BR", BBox::new(10.0, 0.0, 20.0, 10.0)),
        (2, "TL", BBox::new(0.0, 10.0, 10.0, 20.0)),
        (3, "TR", BBox::new(10.0, 10.0, 20.0, 20.0)),
    ]);
    assert!(!adjacent.has_overlap());

    // Adjacent non-rectangular triangles sharing a diagonal edge -> false
    let mut tri_builder = RegionArenaBuilder::new();
    tri_builder
        .push_region(
            0,
            "T0",
            "T0",
            None,
            &[(&[0.0, 10.0, 0.0], &[0.0, 0.0, 10.0], vec![])],
        )
        .unwrap();
    tri_builder
        .push_region(
            1,
            "T1",
            "T1",
            None,
            &[(&[10.0, 10.0, 0.0], &[0.0, 10.0, 10.0], vec![])],
        )
        .unwrap();
    let adjacent_tris = PreparedRegions::new(tri_builder.build()).unwrap();
    assert!(!adjacent_tris.has_overlap());

    // Two overlapping boxes -> true
    let overlapping = build_box_regions(&[
        (0, "A", BBox::new(0.0, 0.0, 10.0, 10.0)),
        (1, "B", BBox::new(5.0, 5.0, 15.0, 15.0)),
    ]);
    assert!(overlapping.has_overlap());
}

#[test]
fn test_has_overlap_crossing_nested_holes_identical_and_inscribed() {
    // 1. Crossing edges (plus-sign / rotated cross) -> true
    let mut cross_b = RegionArenaBuilder::new();
    cross_b
        .push_region(
            0,
            "H",
            "H",
            None,
            &[(&[0.0, 10.0, 10.0, 0.0], &[4.0, 4.0, 6.0, 6.0], vec![])],
        )
        .unwrap();
    cross_b
        .push_region(
            1,
            "V",
            "V",
            None,
            &[(&[4.0, 6.0, 6.0, 4.0], &[0.0, 0.0, 10.0, 10.0], vec![])],
        )
        .unwrap();
    assert!(PreparedRegions::new(cross_b.build()).unwrap().has_overlap());

    // 2. Second region nested strictly inside a hole -> false
    let outer_x = [0.0, 10.0, 10.0, 0.0];
    let outer_y = [0.0, 0.0, 10.0, 10.0];
    let hole_x = [2.0, 8.0, 8.0, 2.0];
    let hole_y = [2.0, 2.0, 8.0, 8.0];
    let mut hole_nested_b = RegionArenaBuilder::new();
    hole_nested_b
        .push_region(
            0,
            "Donut",
            "D",
            None,
            &[(&outer_x, &outer_y, vec![(&hole_x[..], &hole_y[..])])],
        )
        .unwrap();
    hole_nested_b
        .push_region(
            1,
            "IslandInHole",
            "I",
            None,
            &[(&[3.0, 7.0, 7.0, 3.0], &[3.0, 3.0, 7.0, 7.0], vec![])],
        )
        .unwrap();
    assert!(!PreparedRegions::new(hole_nested_b.build())
        .unwrap()
        .has_overlap());

    // 3. Second region filling the exact hole (touching hole boundary) -> false
    let mut hole_exact_b = RegionArenaBuilder::new();
    hole_exact_b
        .push_region(
            0,
            "Donut",
            "D",
            None,
            &[(&outer_x, &outer_y, vec![(&hole_x[..], &hole_y[..])])],
        )
        .unwrap();
    hole_exact_b
        .push_region(1, "ExactPlug", "P", None, &[(&hole_x, &hole_y, vec![])])
        .unwrap();
    assert!(!PreparedRegions::new(hole_exact_b.build())
        .unwrap()
        .has_overlap());

    // 4. Second region nested inside the filled interior (outside the hole) -> true
    let mut filled_nested_b = RegionArenaBuilder::new();
    filled_nested_b
        .push_region(
            0,
            "Donut",
            "D",
            None,
            &[(&outer_x, &outer_y, vec![(&hole_x[..], &hole_y[..])])],
        )
        .unwrap();
    filled_nested_b
        .push_region(
            1,
            "InsideWall",
            "W",
            None,
            &[(&[0.5, 1.5, 1.5, 0.5], &[4.0, 4.0, 6.0, 6.0], vec![])],
        )
        .unwrap();
    assert!(PreparedRegions::new(filled_nested_b.build())
        .unwrap()
        .has_overlap());

    // 5. Identical polygons with holes -> true
    let mut identical_b = RegionArenaBuilder::new();
    identical_b
        .push_region(
            0,
            "D0",
            "D0",
            None,
            &[(&outer_x, &outer_y, vec![(&hole_x[..], &hole_y[..])])],
        )
        .unwrap();
    identical_b
        .push_region(
            1,
            "D1",
            "D1",
            None,
            &[(&outer_x, &outer_y, vec![(&hole_x[..], &hole_y[..])])],
        )
        .unwrap();
    assert!(PreparedRegions::new(identical_b.build())
        .unwrap()
        .has_overlap());

    // 6. Inscribed diamond whose vertices all lie on outer square's boundary -> true
    let mut inscribed_b = RegionArenaBuilder::new();
    inscribed_b
        .push_region(0, "Square", "S", None, &[(&outer_x, &outer_y, vec![])])
        .unwrap();
    inscribed_b
        .push_region(
            1,
            "Diamond",
            "D",
            None,
            &[(&[5.0, 10.0, 5.0, 0.0], &[0.0, 5.0, 10.0, 5.0], vec![])],
        )
        .unwrap();
    assert!(PreparedRegions::new(inscribed_b.build())
        .unwrap()
        .has_overlap());

    // 7. MultiPolygon with two overlapping parts in the SAME region -> false
    let mut same_reg_b = RegionArenaBuilder::new();
    same_reg_b
        .push_region(
            0,
            "Multi",
            "M",
            None,
            &[
                (&[0.0, 10.0, 10.0, 0.0], &[0.0, 0.0, 10.0, 10.0], vec![]),
                (&[5.0, 15.0, 15.0, 5.0], &[5.0, 5.0, 15.0, 15.0], vec![]),
            ],
        )
        .unwrap();
    same_reg_b
        .push_region(
            1,
            "Other",
            "O",
            None,
            &[(&[20.0, 30.0, 30.0, 20.0], &[0.0, 0.0, 10.0, 10.0], vec![])],
        )
        .unwrap();
    assert!(!PreparedRegions::new(same_reg_b.build())
        .unwrap()
        .has_overlap());
}

#[test]
fn test_has_overlap_antimeridian_polar_and_projected() {
    // 1. Antimeridian-crossing polygon [170, -170] x [-10, 10] overlapping [-175, -165] x [-5, 5] -> true
    let mut anti_ov = RegionArenaBuilder::new();
    anti_ov
        .push_region(
            0,
            "Fiji",
            "FJ",
            None,
            &[(
                &[170.0, -170.0, -170.0, 170.0],
                &[-10.0, -10.0, 10.0, 10.0],
                vec![],
            )],
        )
        .unwrap();
    anti_ov
        .push_region(
            1,
            "East",
            "E",
            None,
            &[(
                &[-175.0, -165.0, -165.0, -175.0],
                &[-5.0, -5.0, 5.0, 5.0],
                vec![],
            )],
        )
        .unwrap();
    assert!(PreparedRegions::new(anti_ov.build()).unwrap().has_overlap());

    // 2. Antimeridian-adjacent non-overlapping: [170, 180] and [-180, -170] -> false
    let anti_adj = build_box_regions(&[
        (0, "WestOf180", BBox::new(170.0, -10.0, 180.0, 10.0)),
        (1, "EastOf180", BBox::new(-180.0, -10.0, -170.0, 10.0)),
    ]);
    assert!(!anti_adj.has_overlap());

    // 3. Polar cap (South Pole, lat <= -70) overlapping a box at [-80, -65] -> true
    let mut polar_ov = RegionArenaBuilder::new();
    polar_ov
        .push_region(
            0,
            "Antarctica",
            "ANT",
            None,
            &[(
                &[-180.0, -90.0, 0.0, 90.0, 180.0, 180.0, -180.0],
                &[-70.0, -70.0, -70.0, -70.0, -70.0, -90.0, -90.0],
                vec![],
            )],
        )
        .unwrap();
    polar_ov
        .push_region(
            1,
            "SouthernBox",
            "SB",
            None,
            &[(
                &[10.0, 30.0, 30.0, 10.0],
                &[-80.0, -80.0, -65.0, -65.0],
                vec![],
            )],
        )
        .unwrap();
    assert!(PreparedRegions::new(polar_ov.build())
        .unwrap()
        .has_overlap());

    // 4. Polar cap (South Pole, lat <= -70) adjacent to a box at [-70, -50] -> false
    let mut polar_adj = RegionArenaBuilder::new();
    polar_adj
        .push_region(
            0,
            "Antarctica",
            "ANT",
            None,
            &[(
                &[-180.0, -90.0, 0.0, 90.0, 180.0, 180.0, -180.0],
                &[-70.0, -70.0, -70.0, -70.0, -70.0, -90.0, -90.0],
                vec![],
            )],
        )
        .unwrap();
    polar_adj
        .push_region(
            1,
            "NorthOf70S",
            "N70",
            None,
            &[(
                &[10.0, 30.0, 30.0, 10.0],
                &[-70.0, -70.0, -50.0, -50.0],
                vec![],
            )],
        )
        .unwrap();
    assert!(!PreparedRegions::new(polar_adj.build())
        .unwrap()
        .has_overlap());

    // 5. Projected coordinates separated by exactly 360.0 must NOT wrap-overlap -> false
    let projected = build_box_regions(&[
        (0, "P0", BBox::new(1000.0, 1000.0, 1010.0, 1010.0)),
        (1, "P1", BBox::new(1360.0, 1000.0, 1370.0, 1010.0)),
    ]);
    assert!(!projected.has_overlap());
}

#[test]
fn test_has_overlap_notched_polar_caps_vertex_split_and_prime_meridian_360() {
    fn build_notched_polar_cap(
        pole_sign: f64,
        base_lat: f64,
        notch_lat: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        // Notch at lon=0 and every 45° offset meridian (-157.5, -112.5, ..., +157.5).
        let mut notch_lons = vec![-157.5, -112.5, -67.5, -22.5, 0.0, 22.5, 67.5, 112.5, 157.5];
        notch_lons.sort_by(f64::total_cmp);
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for &m in &notch_lons {
            xs.push(m - 1.5);
            ys.push(pole_sign * base_lat);
            xs.push(m);
            ys.push(pole_sign * notch_lat);
            xs.push(m + 1.5);
            ys.push(pole_sign * base_lat);
        }
        (xs, ys)
    }

    // 1. Identical notched North-Pole and South-Pole caps (open coastal and explicitly closed,
    //    both near-pole and exact-pole notches).
    for pole_sign in [1.0, -1.0] {
        for notch_lat in [89.999_999_5, 90.0] {
            let (xs, ys) = build_notched_polar_cap(pole_sign, 70.0, notch_lat);
            let mut b = RegionArenaBuilder::new();
            b.push_region(0, "Cap0", "C0", None, &[(&xs, &ys, vec![])])
                .unwrap();
            b.push_region(1, "Cap1", "C1", None, &[(&xs, &ys, vec![])])
                .unwrap();
            assert!(
                PreparedRegions::new(b.build()).unwrap().has_overlap(),
                "identical notched polar caps must overlap (pole_sign={pole_sign}, notch_lat={notch_lat})"
            );

            // Explicitly closed variant with ±180 seam edges to ±90 (bypasses fast cap-band check).
            let mut c_xs = vec![-180.0];
            let mut c_ys = vec![pole_sign * 70.0];
            c_xs.extend_from_slice(&xs);
            c_ys.extend_from_slice(&ys);
            c_xs.extend_from_slice(&[180.0, 180.0, -180.0]);
            c_ys.extend_from_slice(&[pole_sign * 70.0, pole_sign * 90.0, pole_sign * 90.0]);
            let mut cb = RegionArenaBuilder::new();
            cb.push_region(0, "ClosedCap0", "CC0", None, &[(&c_xs, &c_ys, vec![])])
                .unwrap();
            cb.push_region(1, "ClosedCap1", "CC1", None, &[(&c_xs, &c_ys, vec![])])
                .unwrap();
            assert!(
                PreparedRegions::new(cb.build()).unwrap().has_overlap(),
                "identical closed notched polar caps must overlap (pole_sign={pole_sign}, notch_lat={notch_lat})"
            );
        }
    }

    // 2. Complementary zigzag North and South polar caps sharing a serrated boundary -> false.
    let zz_x = [-180.0, -120.0, -60.0, 0.0, 60.0, 120.0, 180.0];
    let zz_y = [65.0, 75.0, 65.0, 75.0, 65.0, 75.0, 65.0];
    let mut n_xs = zz_x.to_vec();
    let mut n_ys = zz_y.to_vec();
    n_xs.extend_from_slice(&[180.0, -180.0]);
    n_ys.extend_from_slice(&[90.0, 90.0]);
    let mut s_xs = zz_x.to_vec();
    let mut s_ys = zz_y.to_vec();
    s_xs.extend_from_slice(&[180.0, -180.0]);
    s_ys.extend_from_slice(&[-90.0, -90.0]);
    let mut comp_b = RegionArenaBuilder::new();
    comp_b
        .push_region(0, "NorthCap", "NC", None, &[(&n_xs, &n_ys, vec![])])
        .unwrap();
    comp_b
        .push_region(1, "SouthCap", "SC", None, &[(&s_xs, &s_ys, vec![])])
        .unwrap();
    assert!(!PreparedRegions::new(comp_b.build()).unwrap().has_overlap());

    // 3. Polar-cap edge midpoint pinched by touching vertex (requires polar vertex splitting).
    let cap_x = [-180.0, -90.0, 0.0, 0.0, 10.0, 20.0, 30.0, 40.0, 40.0, 120.0];
    let cap_y = [80.0, 80.0, 80.0, 75.0, 70.0, 75.0, 70.0, 75.0, 80.0, 80.0];
    let m_x = [0.0, 10.0, 20.0, 30.0, 40.0];
    let m_y = [75.0, 70.0, 75.0, 70.0, 75.0];
    let mut split_b = RegionArenaBuilder::new();
    split_b
        .push_region(0, "IndentedCap", "IC", None, &[(&cap_x, &cap_y, vec![])])
        .unwrap();
    split_b
        .push_region(1, "PinchedM", "PM", None, &[(&m_x, &m_y, vec![])])
        .unwrap();
    assert!(PreparedRegions::new(split_b.build()).unwrap().has_overlap());

    // 4. [0, 360] Prime-Meridian-crossing polygon (closed 5-pt and edited with collinear point)
    //    must remain geographic (not misclassified as projected) and detect wrap overlap.
    for (pm_x, pm_y) in [
        (
            vec![350.0, 10.0, 10.0, 350.0, 350.0],
            vec![-10.0, -10.0, 10.0, 10.0, -10.0],
        ),
        (
            vec![350.0, 355.0, 10.0, 10.0, 350.0, 350.0],
            vec![-10.0, -10.0, -10.0, 10.0, 10.0, -10.0],
        ),
    ] {
        let mut pm_ov = RegionArenaBuilder::new();
        pm_ov
            .push_region(0, "PrimeCross", "PM", None, &[(&pm_x, &pm_y, vec![])])
            .unwrap();
        pm_ov
            .push_region(
                1,
                "EastBox",
                "EB",
                None,
                &[(&[5.0, 15.0, 15.0, 5.0], &[-5.0, -5.0, 5.0, 5.0], vec![])],
            )
            .unwrap();
        assert!(PreparedRegions::new(pm_ov.build()).unwrap().has_overlap());

        let mut pm_disjoint = RegionArenaBuilder::new();
        pm_disjoint
            .push_region(0, "PrimeCross", "PM", None, &[(&pm_x, &pm_y, vec![])])
            .unwrap();
        pm_disjoint
            .push_region(
                1,
                "FarEast",
                "FE",
                None,
                &[(&[20.0, 30.0, 30.0, 20.0], &[-5.0, -5.0, 5.0, 5.0], vec![])],
            )
            .unwrap();
        assert!(!PreparedRegions::new(pm_disjoint.build())
            .unwrap()
            .has_overlap());
    }
}

#[test]
fn test_has_overlap_polar_and_global_cut_seam_crossing_holes() {
    // 1. [-180, 180] global ocean with antimeridian-crossing hole [170, -170] x [-20, -10].
    let glob180_x = [-180.0, 180.0, 180.0, -180.0];
    let glob180_y = [-90.0, -90.0, 90.0, 90.0];
    let hole180_x = [170.0, -170.0, -170.0, 170.0];
    let hole180_y = [-20.0, -20.0, -10.0, -10.0];

    // Island strictly inside hole (and exact plug filling hole) -> false.
    for (isl_x, isl_y) in [
        ([175.0, -175.0, -175.0, 175.0], [-18.0, -18.0, -12.0, -12.0]),
        ([170.0, -170.0, -170.0, 170.0], [-20.0, -20.0, -10.0, -10.0]),
    ] {
        let mut b = RegionArenaBuilder::new();
        b.push_region(
            0,
            "Ocean180",
            "O180",
            None,
            &[(
                &glob180_x,
                &glob180_y,
                vec![(&hole180_x[..], &hole180_y[..])],
            )],
        )
        .unwrap();
        b.push_region(1, "Fiji", "FJ", None, &[(&isl_x, &isl_y, vec![])])
            .unwrap();
        assert!(!PreparedRegions::new(b.build()).unwrap().has_overlap());
    }

    // Island extending past hole wall into ocean -> true.
    let mut b_hit = RegionArenaBuilder::new();
    b_hit
        .push_region(
            0,
            "Ocean180",
            "O180",
            None,
            &[(
                &glob180_x,
                &glob180_y,
                vec![(&hole180_x[..], &hole180_y[..])],
            )],
        )
        .unwrap();
    b_hit
        .push_region(
            1,
            "FijiOverlap",
            "FJO",
            None,
            &[(
                &[165.0, -175.0, -175.0, 165.0],
                &[-18.0, -18.0, -12.0, -12.0],
                vec![],
            )],
        )
        .unwrap();
    assert!(PreparedRegions::new(b_hit.build()).unwrap().has_overlap());

    // 2. [0, 360] global ocean with Prime-Meridian hole [350, 10] x [-20, -10].
    let glob360_x = [0.0, 360.0, 360.0, 0.0];
    let glob360_y = [-90.0, -90.0, 90.0, 90.0];
    let hole360_x = [350.0, 10.0, 10.0, 350.0];
    let hole360_y = [-20.0, -20.0, -10.0, -10.0];

    let mut b360_in = RegionArenaBuilder::new();
    b360_in
        .push_region(
            0,
            "Ocean360",
            "O360",
            None,
            &[(
                &glob360_x,
                &glob360_y,
                vec![(&hole360_x[..], &hole360_y[..])],
            )],
        )
        .unwrap();
    b360_in
        .push_region(
            1,
            "PrimeIsland",
            "PI",
            None,
            &[(
                &[355.0, 5.0, 5.0, 355.0],
                &[-18.0, -18.0, -12.0, -12.0],
                vec![],
            )],
        )
        .unwrap();
    assert!(!PreparedRegions::new(b360_in.build()).unwrap().has_overlap());

    let mut b360_hit = RegionArenaBuilder::new();
    b360_hit
        .push_region(
            0,
            "Ocean360",
            "O360",
            None,
            &[(
                &glob360_x,
                &glob360_y,
                vec![(&hole360_x[..], &hole360_y[..])],
            )],
        )
        .unwrap();
    b360_hit
        .push_region(
            1,
            "PrimeOverlap",
            "PO",
            None,
            &[(
                &[355.0, 15.0, 15.0, 355.0],
                &[-18.0, -18.0, -12.0, -12.0],
                vec![],
            )],
        )
        .unwrap();
    assert!(PreparedRegions::new(b360_hit.build())
        .unwrap()
        .has_overlap());

    // 3. Explicitly closed North Polar cap [-180, 180] x [70, 90] with seam-crossing hole
    //    [170, -170] x [75, 85] (including island covering the cut seam midpoint at lon=180).
    let ncap_x = [-180.0, 180.0, 180.0, -180.0];
    let ncap_y = [70.0, 70.0, 90.0, 90.0];
    let nhole_x = [170.0, -170.0, -170.0, 170.0];
    let nhole_y = [75.0, 75.0, 85.0, 85.0];

    let mut bcap_in = RegionArenaBuilder::new();
    bcap_in
        .push_region(
            0,
            "ClosedNorthCap",
            "NC",
            None,
            &[(&ncap_x, &ncap_y, vec![(&nhole_x[..], &nhole_y[..])])],
        )
        .unwrap();
    bcap_in
        .push_region(
            1,
            "PolarHoleIsland",
            "PHI",
            None,
            &[(
                &[175.0, -175.0, -175.0, 175.0],
                &[78.0, 78.0, 82.0, 82.0],
                vec![],
            )],
        )
        .unwrap();
    assert!(!PreparedRegions::new(bcap_in.build()).unwrap().has_overlap());

    let mut bcap_hit = RegionArenaBuilder::new();
    bcap_hit
        .push_region(
            0,
            "ClosedNorthCap",
            "NC",
            None,
            &[(&ncap_x, &ncap_y, vec![(&nhole_x[..], &nhole_y[..])])],
        )
        .unwrap();
    bcap_hit
        .push_region(
            1,
            "PolarHoleWallHit",
            "PHW",
            None,
            &[(
                &[175.0, -175.0, -175.0, 175.0],
                &[78.0, 78.0, 87.0, 87.0],
                vec![],
            )],
        )
        .unwrap();
    assert!(PreparedRegions::new(bcap_hit.build())
        .unwrap()
        .has_overlap());

    // 4. Unpaired vertical coastline cliff at ±180° (step from 70°N on east to 80°N on west):
    //    box touching the real cliff from outside [175, 180] x [72, 78] -> false;
    //    box crossing the real cliff [175, -175] x [72, 78] -> true.
    let cliff_x = [-180.0, 0.0, 0.0, 180.0, 180.0, -180.0];
    let cliff_y = [70.0, 70.0, 80.0, 80.0, 90.0, 90.0];
    let mut bcliff_adj = RegionArenaBuilder::new();
    bcliff_adj
        .push_region(0, "CliffCap", "CC", None, &[(&cliff_x, &cliff_y, vec![])])
        .unwrap();
    bcliff_adj
        .push_region(
            1,
            "OutsideCliff",
            "OC",
            None,
            &[(
                &[175.0, 180.0, 180.0, 175.0],
                &[72.0, 72.0, 78.0, 78.0],
                vec![],
            )],
        )
        .unwrap();
    assert!(!PreparedRegions::new(bcliff_adj.build())
        .unwrap()
        .has_overlap());

    let mut bcliff_cross = RegionArenaBuilder::new();
    bcliff_cross
        .push_region(0, "CliffCap", "CC", None, &[(&cliff_x, &cliff_y, vec![])])
        .unwrap();
    bcliff_cross
        .push_region(
            1,
            "CrossCliff",
            "XC",
            None,
            &[(
                &[175.0, -175.0, -175.0, 175.0],
                &[72.0, 72.0, 78.0, 78.0],
                vec![],
            )],
        )
        .unwrap();
    assert!(PreparedRegions::new(bcliff_cross.build())
        .unwrap()
        .has_overlap());
}

#[test]
fn test_curvilinear_tile_preclip_exact_parity_across_modes_and_edges() {
    let mut b = RegionArenaBuilder::new();

    // 0: High-vertex concave coastal polygon with an interior hole
    let n_v = 600usize;
    let mut ext_x = Vec::with_capacity(n_v + 1);
    let mut ext_y = Vec::with_capacity(n_v + 1);
    for i in 0..n_v {
        let th = 2.0 * std::f64::consts::PI * (i as f64) / (n_v as f64);
        let r = 1.0 + 0.22 * (5.0 * th).sin() + 0.11 * (17.0 * th).cos();
        ext_x.push(-35.0 + 28.0 * r * th.cos());
        ext_y.push(15.0 + 22.0 * r * th.sin());
    }
    ext_x.push(ext_x[0]);
    ext_y.push(ext_y[0]);

    let hole_x = vec![-42.0, -28.0, -28.0, -42.0, -42.0];
    let hole_y = vec![8.0, 8.0, 22.0, 22.0, 8.0];
    b.push_region(
        0,
        "CoastalWithHole",
        "CH",
        None,
        &[(&ext_x, &ext_y, vec![(hole_x.as_slice(), hole_y.as_slice())])],
    )
    .unwrap();

    // 1: Multi-part region with edges exactly collinear with 8x8 tile boundaries
    // On a 24x32 grid over [-120, 120] x [-80, 80], tile boundaries fall at
    // lon = -120 + 8*7.5 = -60, 0, 60 and lat = -80 + 8*(160/24) = -80 + 53.333...
    b.push_region(
        1,
        "MultiPartCollinear",
        "MP",
        None,
        &[
            (
                &[0.0, 60.0, 60.0, 0.0, 0.0],
                &[-40.0, -40.0, 10.0, 10.0, -40.0],
                vec![],
            ),
            (
                &[75.0, 105.0, 105.0, 75.0, 75.0],
                &[20.0, 20.0, 45.0, 45.0, 20.0],
                vec![],
            ),
        ],
    )
    .unwrap();

    // 2: North polar cap
    b.push_region(
        2,
        "Arctic",
        "AR",
        None,
        &[(
            &[-180.0, -90.0, 0.0, 90.0, 170.0],
            &[68.0, 72.0, 66.0, 70.0, 68.0],
            vec![],
        )],
    )
    .unwrap();

    // 3: South polar cap
    b.push_region(
        3,
        "Antarctica",
        "AQ",
        None,
        &[(
            &[-180.0, -90.0, 0.0, 90.0, 170.0],
            &[-68.0, -72.0, -66.0, -70.0, -68.0],
            vec![],
        )],
    )
    .unwrap();

    // 4: Disjoint region outside grid (verifies active-region drop=True)
    b.push_region(
        4,
        "Disjoint",
        "DJ",
        None,
        &[(
            &[150.0, 155.0, 155.0, 150.0, 150.0],
            &[-10.0, -10.0, -5.0, -5.0, -10.0],
            vec![],
        )],
    )
    .unwrap();

    let regions = PreparedRegions::new(b.build()).unwrap();
    let n_regions = regions.len();

    // Build a 24x32 curvilinear grid covering non-straddling and antimeridian-straddling tiles
    // plus a 0..360 wrapped grid.
    let n_lat = 24usize;
    let n_lon = 32usize;
    let n_cells = n_lat * n_lon;
    let b_rows = n_lat + 1;
    let b_cols = n_lon + 1;

    let make_grid = |lon_start: f64, lon_end: f64, warp: bool| -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut lon_b = Vec::with_capacity(b_rows * b_cols);
        let mut lat_b = Vec::with_capacity(b_rows * b_cols);
        for r in 0..b_rows {
            let v = -85.0 + 170.0 * (r as f64) / (n_lat as f64);
            for c in 0..b_cols {
                let u = lon_start + (lon_end - lon_start) * (c as f64) / (n_lon as f64);
                let (x, y) = if warp {
                    (
                        u + 1.2 * (v * 0.05).sin(),
                        (v + 0.8 * (u * 0.03).cos()).clamp(-89.5, 89.5),
                    )
                } else {
                    (u, v)
                };
                lon_b.push(x);
                lat_b.push(y);
            }
        }
        let mut quads = Vec::with_capacity(n_cells * 8);
        for r in 0..n_lat {
            for c in 0..n_lon {
                let i00 = r * b_cols + c;
                let i01 = i00 + 1;
                let i10 = (r + 1) * b_cols + c;
                let i11 = i10 + 1;
                quads.extend_from_slice(&[
                    lon_b[i00], lat_b[i00], lon_b[i01], lat_b[i01], lon_b[i11], lat_b[i11],
                    lon_b[i10], lat_b[i10],
                ]);
            }
        }
        (lon_b, lat_b, quads)
    };

    let grids = [
        // Exact tile-boundary collinear grid
        make_grid(-120.0, 120.0, false),
        // Warped 0..360 curvilinear grid (tests wrap_lon shifts)
        make_grid(200.0, 440.0, true),
    ];

    let data: Vec<f64> = (0..n_cells)
        .map(|i| 1.0 + ((i % 29) as f64) * 0.5)
        .collect();

    for (lon_b, lat_b, quads) in &grids {
        for area_mode in [AreaMode::Planar, AreaMode::Spherical] {
            for parallel in [false, true] {
                let opts = MaskOptions {
                    area_mode,
                    wrap_lon: true,
                    parallel,
                    ..Default::default()
                };

                // Reference: unclipped per-quad evaluation via mask_quads_3d_frac_f64_into
                let mut ref_frac = vec![0.0f64; n_regions * n_cells];
                regionmaskx_core::fractional::mask_quads_3d_frac_f64_into(
                    &regions,
                    quads,
                    n_cells,
                    opts,
                    &mut ref_frac,
                )
                .unwrap();

                // 1. Tile-clipped 3D f64 fractional mask
                let got_frac = regionmaskx_core::fractional::mask_curvilinear_3d_frac_f64(
                    &regions,
                    lon_b,
                    lat_b,
                    (n_lat, n_lon),
                    opts,
                )
                .unwrap();
                let mut max_diff = 0.0f64;
                for (a, b) in got_frac.iter().zip(ref_frac.iter()) {
                    max_diff = max_diff.max((a - b).abs());
                }
                assert!(
                    max_diff <= 1e-12,
                    "tile-clipped 3D frac mismatch ({area_mode:?}, par={parallel}): max_diff={max_diff}"
                );

                // 2. Active-region detection + packed 3D f64 mask
                let (act, packed) =
                    regionmaskx_core::fractional::mask_curvilinear_3d_frac_f64_active(
                        &regions,
                        lon_b,
                        lat_b,
                        (n_lat, n_lon),
                        opts,
                    )
                    .unwrap();
                let expected_act: Vec<usize> = (0..n_regions)
                    .filter(|&r| {
                        ref_frac[r * n_cells..(r + 1) * n_cells]
                            .iter()
                            .any(|&v| v > 0.0)
                    })
                    .collect();
                assert_eq!(act, expected_act);
                for (ai, &r) in act.iter().enumerate() {
                    for c in 0..n_cells {
                        let d = (packed[ai * n_cells + c] - ref_frac[r * n_cells + c]).abs();
                        assert!(d <= 1e-12, "packed active frac mismatch r={r} c={c} d={d}");
                    }
                }

                // 3. 2D i32 min_frac mask
                let min_frac = 0.35;
                let mut got_i32 = vec![-1i32; n_cells];
                regionmaskx_core::fractional::mask_curvilinear_i32_min_frac_into(
                    &regions,
                    lon_b,
                    lat_b,
                    (n_lat, n_lon),
                    min_frac,
                    opts,
                    &mut got_i32,
                )
                .unwrap();
                for c in 0..n_cells {
                    let expected = (0..n_regions)
                        .find(|&r| ref_frac[r * n_cells + c] >= min_frac)
                        .map_or(-1i32, |r| r as i32);
                    assert_eq!(
                        got_i32[c], expected,
                        "2D min_frac mismatch at cell {c} ({area_mode:?}, par={parallel})"
                    );
                }

                // 4. 3D bool min_frac active mask
                let (act_mf, packed_mf) =
                    regionmaskx_core::fractional::mask_curvilinear_3d_bool_min_frac_active(
                        &regions,
                        lon_b,
                        lat_b,
                        (n_lat, n_lon),
                        min_frac,
                        opts,
                    )
                    .unwrap();
                let expected_act_mf: Vec<usize> = (0..n_regions)
                    .filter(|&r| {
                        ref_frac[r * n_cells..(r + 1) * n_cells]
                            .iter()
                            .any(|&v| v >= min_frac)
                    })
                    .collect();
                assert_eq!(act_mf, expected_act_mf);
                for (ai, &r) in act_mf.iter().enumerate() {
                    for c in 0..n_cells {
                        let exp = u8::from(ref_frac[r * n_cells + c] >= min_frac);
                        assert_eq!(packed_mf[ai * n_cells + c], exp);
                    }
                }

                // 5. ReductionPlan::build_curvilinear_frac (cos_lat = false, use_cell_area = false)
                let plan = ReductionPlan::build_curvilinear_frac(
                    &regions,
                    lon_b,
                    lat_b,
                    (n_lat, n_lon),
                    None,
                    false,
                    false,
                    opts,
                )
                .unwrap();
                let got_means = plan
                    .reduce_f64(&data, 1, ReductionKind::Mean, parallel)
                    .unwrap();
                for r in 0..n_regions {
                    let mut num = 0.0;
                    let mut den = 0.0;
                    for c in 0..n_cells {
                        let w = ref_frac[r * n_cells + c];
                        if w > 0.0 {
                            num += w * data[c];
                            den += w;
                        }
                    }
                    if den == 0.0 {
                        assert!(got_means[r].is_nan());
                    } else {
                        let exp_mean = num / den;
                        assert!(
                            (got_means[r] - exp_mean).abs() <= 1e-12,
                            "reduction mean mismatch r={r}: got={} exp={exp_mean}",
                            got_means[r]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn test_unstructured_3d_rtree_edge_cases_and_bitpacked_parity() {
    let mut b = RegionArenaBuilder::new();
    // 0: Standard box [0..20] x [0..20]
    b.push_region(
        0,
        "Base",
        "R0",
        None,
        &[(&[0.0, 20.0, 20.0, 0.0], &[0.0, 0.0, 20.0, 20.0], vec![])],
    )
    .unwrap();
    // 1: Overlapping box [10..30] x [10..30]
    b.push_region(
        1,
        "Overlap",
        "R1",
        None,
        &[(&[10.0, 30.0, 30.0, 10.0], &[10.0, 10.0, 30.0, 30.0], vec![])],
    )
    .unwrap();
    // 2: Multi-part region (two disjoint boxes)
    b.push_region(
        2,
        "MultiPart",
        "R2",
        None,
        &[
            (
                &[-60.0, -40.0, -40.0, -60.0],
                &[-20.0, -20.0, 0.0, 0.0],
                vec![],
            ),
            (&[40.0, 60.0, 60.0, 40.0], &[-20.0, -20.0, 0.0, 0.0], vec![]),
        ],
    )
    .unwrap();
    // 3: Antimeridian-crossing box [170..190] x [-10..10]
    b.push_region(
        3,
        "Antimeridian",
        "R3",
        None,
        &[(
            &[170.0, -170.0, -170.0, 170.0],
            &[-10.0, -10.0, 10.0, 10.0],
            vec![],
        )],
    )
    .unwrap();
    // 4: North polar cap (lat >= 80)
    b.push_region(
        4,
        "NorthPole",
        "R4",
        None,
        &[(
            &[-180.0, -90.0, 0.0, 90.0, 180.0],
            &[80.0, 80.0, 80.0, 80.0, 80.0],
            vec![],
        )],
    )
    .unwrap();
    // 5: Empty region (never hit by test points)
    b.push_region(
        5,
        "NeverHit",
        "R5",
        None,
        &[(
            &[-120.0, -110.0, -110.0, -120.0],
            &[-60.0, -60.0, -50.0, -50.0],
            vec![],
        )],
    )
    .unwrap();
    let regions = PreparedRegions::new(b.build()).unwrap();

    // Build a point cloud with > PAR_CELL_THRESHOLD (4096) points containing:
    // - coherent chunks (span <= 45 deg)
    // - incoherent chunks (span > 45 deg)
    // - antimeridian points in both [-180, 180] and [0, 360] conventions
    // - polar cap points
    // - exact boundary points (testing EdgeRule)
    // - NaN / Inf / -Inf coordinates
    let seed_pts: Vec<(f64, f64)> = vec![
        (5.0, 5.0),
        (15.0, 15.0), // overlap R0 & R1
        (25.0, 25.0),
        (-50.0, -10.0), // R2 part 0
        (50.0, -10.0),  // R2 part 1
        (175.0, 0.0),   // R3 (+lon)
        (-175.0, 0.0),  // R3 (-lon)
        (185.0, 0.0),   // R3 (0..360 wrap)
        (0.0, 85.0),    // R4 polar cap
        (123.0, 89.5),  // R4 polar cap
        (0.0, 0.0),     // boundary of R0
        (20.0, 20.0),   // boundary of R0 & interior of R1
        (f64::NAN, 5.0),
        (5.0, f64::NAN),
        (f64::INFINITY, 0.0),
        (0.0, f64::NEG_INFINITY),
        (-150.0, -40.0), // miss all
    ];

    // First half: coherent blocks (repeat each point 64 times so chunks have span 0 <= 45)
    // Second half: incoherent blocks (interleave all seed points so every 32-pt chunk spans > 45)
    let mut lon = Vec::new();
    let mut lat = Vec::new();
    for &(x, y) in &seed_pts {
        for _ in 0..160 {
            lon.push(x);
            lat.push(y);
        }
    }
    for rep in 0..160 {
        for &(x, y) in &seed_pts {
            let jitter = ((rep % 5) as f64) * 1e-4;
            lon.push(if x.is_finite() { x + jitter } else { x });
            lat.push(y);
        }
    }
    let n = lon.len();
    assert!(n > 4096);

    for edge_rule in [
        EdgeRule::Regionmask,
        EdgeRule::Inclusive,
        EdgeRule::AllTouched,
    ] {
        for wrap_lon in [true, false] {
            let opts_ser = MaskOptions {
                edge_rule,
                wrap_lon,
                parallel: false,
                ..Default::default()
            };
            let opts_par = MaskOptions {
                parallel: true,
                ..opts_ser
            };

            let ref_curv = regions
                .mask_curvilinear_3d_bool(&lon, &lat, (1, n), opts_ser)
                .unwrap();

            for opts in [opts_ser, opts_par] {
                let dense = regions.mask_unstructured_3d_bool(&lon, &lat, opts).unwrap();
                assert_eq!(
                    dense, ref_curv,
                    "dense mismatch for edge_rule={edge_rule:?}, wrap_lon={wrap_lon}, par={}",
                    opts.parallel
                );

                // Verify mask_unstructured_3d_bool_into overwrites pre-filled garbage bytes
                let mut into_buf = vec![0xFFu8; regions.len() * n];
                regions
                    .mask_unstructured_3d_bool_into(&lon, &lat, opts, &mut into_buf)
                    .unwrap();
                assert_eq!(into_buf, dense);

                // Verify active regions & mask_unstructured_3d_bool_active
                let active = regions
                    .active_unstructured_regions(&lon, &lat, opts)
                    .unwrap();
                assert_eq!(active, vec![0, 1, 2, 3, 4]);
                let (act2, packed_active) = regions
                    .mask_unstructured_3d_bool_active(&lon, &lat, opts)
                    .unwrap();
                assert_eq!(act2, active);
                for (plane_idx, &reg_idx) in act2.iter().enumerate() {
                    assert_eq!(
                        &packed_active[plane_idx * n..(plane_idx + 1) * n],
                        &dense[reg_idx * n..(reg_idx + 1) * n]
                    );
                }

                // Verify bitpacked dense & active parity
                let bp = regions
                    .mask_unstructured_3d_bitpacked(&lon, &lat, opts)
                    .unwrap();
                let bp_expected = regionmaskx_core::pack_bool_3d(&dense, regions.len(), n).unwrap();
                assert_eq!(bp, bp_expected);

                let (bp_act, bp_act_buf) = regions
                    .mask_unstructured_3d_bitpacked_active(&lon, &lat, opts)
                    .unwrap();
                assert_eq!(bp_act, active);
                let bp_act_expected =
                    regionmaskx_core::pack_bool_3d(&packed_active, bp_act.len(), n).unwrap();
                assert_eq!(bp_act_buf, bp_act_expected);

                // Verify subset_into with non-contiguous and duplicate indices + dirty buffer
                let subset = [3usize, 1, 5, 1];
                let mut sub_buf = vec![0xAAu8; subset.len() * n];
                regionmaskx_core::unstructured::mask_unstructured_3d_bool_subset_into(
                    &regions,
                    &lon,
                    &lat,
                    opts,
                    &subset,
                    &mut sub_buf,
                )
                .unwrap();
                for (plane_idx, &reg_idx) in subset.iter().enumerate() {
                    assert_eq!(
                        &sub_buf[plane_idx * n..(plane_idx + 1) * n],
                        &dense[reg_idx * n..(reg_idx + 1) * n]
                    );
                }
            }
        }
    }

    // Projected CRS test (large coordinates, wrap_lon = false, chunk span > 45.0)
    let mut pb = RegionArenaBuilder::new();
    pb.push_region(
        0,
        "UTM_A",
        "UA",
        None,
        &[(
            &[500_000.0, 510_000.0, 510_000.0, 500_000.0],
            &[4_000_000.0, 4_000_000.0, 4_010_000.0, 4_010_000.0],
            vec![],
        )],
    )
    .unwrap();
    pb.push_region(
        1,
        "UTM_B",
        "UB",
        None,
        &[(
            &[505_000.0, 515_000.0, 515_000.0, 505_000.0],
            &[4_005_000.0, 4_005_000.0, 4_015_000.0, 4_015_000.0],
            vec![],
        )],
    )
    .unwrap();
    let proj_regions = PreparedRegions::new(pb.build()).unwrap();
    let px = vec![502_000.0, 507_500.0, 512_000.0, 520_000.0, f64::NAN];
    let py = vec![
        4_002_000.0,
        4_007_500.0,
        4_012_000.0,
        4_020_000.0,
        4_005_000.0,
    ];
    let proj_opts = MaskOptions {
        wrap_lon: false,
        parallel: false,
        ..Default::default()
    };
    let pm = proj_regions
        .mask_unstructured_3d_bool(&px, &py, proj_opts)
        .unwrap();
    assert_eq!(pm, vec![1, 1, 0, 0, 0, 0, 1, 1, 0, 0]);
}

#[test]
fn test_unstructured_3d_incoherent_many_regions_parity() {
    // 500 non-overlapping regions on a 25x20 grid across [-180, 180] x [-80, 80]
    let n_regions = 500usize;
    let cols = 25usize;
    let rows = n_regions.div_ceil(cols);
    let dx = 360.0 / (cols as f64);
    let dy = 160.0 / (rows as f64);

    let mut b = RegionArenaBuilder::new();
    let mut idx = 0usize;
    for r in 0..rows {
        for c in 0..cols {
            if idx >= n_regions {
                break;
            }
            let x0 = -180.0 + (c as f64) * dx + 0.5;
            let x1 = -180.0 + ((c + 1) as f64) * dx - 0.5;
            let y0 = -80.0 + (r as f64) * dy + 0.5;
            let y1 = -80.0 + ((r + 1) as f64) * dy - 0.5;
            let name = format!("Reg_{idx}");
            let abbrev = format!("R{idx}");
            b.push_region(
                idx as i32,
                &name,
                &abbrev,
                None,
                &[(&[x0, x1, x1, x0], &[y0, y0, y1, y1], vec![])],
            )
            .unwrap();
            idx += 1;
        }
    }
    let regions = PreparedRegions::new(b.build()).unwrap();

    // Deterministic incoherent 1D point cloud (every 32-pt chunk spans > 45 deg)
    let n = 8_192usize;
    let mut lon = Vec::with_capacity(n);
    let mut lat = Vec::with_capacity(n);
    let mut state: u64 = 0xdead_beef_cafe_babe;
    for _ in 0..n {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let v = ((state >> 11) as f64) / ((1u64 << 53) as f64);
        lon.push(-180.0 + 360.0 * u);
        lat.push(-80.0 + 160.0 * v);
    }

    let opts_ser = MaskOptions {
        parallel: false,
        ..Default::default()
    };
    let opts_par = MaskOptions {
        parallel: true,
        ..Default::default()
    };

    // Compare against mask_unstructured_i32 (non-overlapping regions => unique hit per cell)
    let mask_i32 = regions.mask_unstructured_i32(&lon, &lat, opts_ser).unwrap();
    let dense_ser = regions
        .mask_unstructured_3d_bool(&lon, &lat, opts_ser)
        .unwrap();
    let dense_par = regions
        .mask_unstructured_3d_bool(&lon, &lat, opts_par)
        .unwrap();
    assert_eq!(dense_ser, dense_par);

    for (cell, &hit_reg) in mask_i32.iter().enumerate() {
        for r in 0..n_regions {
            let expected = u8::from(hit_reg == r as i32);
            assert_eq!(dense_ser[r * n + cell], expected);
        }
    }

    // Sparse-hit incoherent cloud: alternate between only 3 distant regions (span > 180 deg)
    let sparse_pts = [
        (-172.0, -76.0), // region 0
        (0.0, 0.0),      // middle region
        (172.0, 76.0),   // region 499
        (f64::NAN, 0.0), // non-finite
    ];
    let mut s_lon = Vec::with_capacity(n);
    let mut s_lat = Vec::with_capacity(n);
    for i in 0..n {
        let (x, y) = sparse_pts[i % sparse_pts.len()];
        s_lon.push(x);
        s_lat.push(y);
    }
    for opts in [opts_ser, opts_par] {
        let active = regions
            .active_unstructured_regions(&s_lon, &s_lat, opts)
            .unwrap();
        assert!(active.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(active.first().copied(), Some(0));
        assert_eq!(active.last().copied(), Some(499));
        assert!(active.len() <= 3);

        let (act2, packed) = regions
            .mask_unstructured_3d_bool_active(&s_lon, &s_lat, opts)
            .unwrap();
        assert_eq!(act2, active);

        let (bp_act, bp_buf) = regions
            .mask_unstructured_3d_bitpacked_active(&s_lon, &s_lat, opts)
            .unwrap();
        assert_eq!(bp_act, active);
        let expected_bp = regionmaskx_core::pack_bool_3d(&packed, bp_act.len(), n).unwrap();
        assert_eq!(bp_buf, expected_bp);
    }
}

fn brute_force_nearest_boundary(
    prepared: &PreparedRegions,
    px: f64,
    py: f64,
    max_distance: Option<f64>,
    planar_metric: bool,
) -> (i32, f64) {
    let spatial = prepared.spatial_index();
    let mut best_dist = f64::INFINITY;
    let mut best_region = -1i32;
    for part in spatial.parts() {
        let reg_idx = part.region_idx as i32;
        for e in spatial.part_edges(part) {
            let d = if planar_metric {
                regionmaskx_core::planar_point_to_segment_dist(px, py, e.x0, e.y0, e.x1, e.y1)
            } else {
                regionmaskx_core::spherical_point_to_segment_km(px, py, e.x0, e.y0, e.x1, e.y1)
            };
            if d < best_dist - 1e-12 {
                best_dist = d;
                best_region = reg_idx;
            } else if (d - best_dist).abs() <= 1e-12 {
                if d < best_dist {
                    best_dist = d;
                }
                if best_region < 0 || reg_idx < best_region {
                    best_region = reg_idx;
                }
            }
        }
    }
    if best_region < 0 {
        return (-1, f64::NAN);
    }
    if let Some(lim) = max_distance {
        if best_dist > lim {
            return (-1, f64::NAN);
        }
    }
    (best_region, best_dist)
}

fn make_ring(cx: f64, cy: f64, rx: f64, ry: f64, n_verts: usize) -> (Vec<f64>, Vec<f64>) {
    let mut xs = Vec::with_capacity(n_verts);
    let mut ys = Vec::with_capacity(n_verts);
    for k in 0..n_verts {
        let theta = std::f64::consts::TAU * (k as f64) / (n_verts as f64);
        let wobble = 1.0 + 0.12 * (3.0 * theta).sin();
        xs.push(cx + rx * wobble * theta.cos());
        ys.push(cy + ry * wobble * theta.sin());
    }
    (xs, ys)
}

#[test]
fn test_bnb_nearest_boundary_matches_brute_force_planar_and_spherical() {
    // 1. Planar multi-region with >64 vertices per ring (activates Y-slabs) + interior hole
    let mut planar_builder = RegionArenaBuilder::new();
    for r in 0..16usize {
        let gx = (r % 4) as f64;
        let gy = (r / 4) as f64;
        let cx = gx * 500.0 - 750.0;
        let cy = gy * 500.0 - 750.0;
        let (ext_x, ext_y) = make_ring(cx, cy, 120.0, 120.0, 96);
        let (hole_x, hole_y) = make_ring(cx, cy, 45.0, 45.0, 64);
        planar_builder
            .push_region(
                r as i32,
                format!("P{r}"),
                format!("P{r}"),
                None,
                &[(&ext_x, &ext_y, vec![(&hole_x, &hole_y)])],
            )
            .unwrap();
    }
    let planar_regions = PreparedRegions::new(planar_builder.build()).unwrap();
    assert!(
        planar_regions
            .spatial_index()
            .parts()
            .iter()
            .all(|p| p.slab_count > 0),
        "expected Y-slabs to be active for 96+64 vertex parts"
    );

    let mut p_xs = Vec::new();
    let mut p_ys = Vec::new();
    // Sample exterior points, points inside holes, and far exterior points.
    for ix in -10..=10 {
        for iy in -10..=10 {
            p_xs.push((ix as f64) * 105.0);
            p_ys.push((iy as f64) * 105.0);
        }
    }
    // Include centers of holes explicitly.
    for r in 0..16usize {
        p_xs.push((r % 4) as f64 * 500.0 - 750.0);
        p_ys.push((r / 4) as f64 * 500.0 - 750.0);
    }

    let opts_seq = MaskOptions {
        wrap_lon: true,
        parallel: false,
        ..Default::default()
    };
    let (p_idx_unb, p_dist_unb) = planar_regions
        .mask_points_i32_with_distance(&p_xs, &p_ys, true, None, true, opts_seq)
        .unwrap();
    let (p_idx_bnd, p_dist_bnd) = planar_regions
        .mask_points_i32_with_distance(&p_xs, &p_ys, false, Some(150.0), true, opts_seq)
        .unwrap();
    let (strict_p, _) = planar_regions
        .mask_points_i32_with_distance(&p_xs, &p_ys, false, None, true, opts_seq)
        .unwrap();

    for i in 0..p_xs.len() {
        if strict_p[i] >= 0 {
            assert_eq!(p_idx_unb[i], strict_p[i]);
            assert_eq!(p_dist_unb[i], 0.0);
            continue;
        }
        let (bf_idx, bf_d) =
            brute_force_nearest_boundary(&planar_regions, p_xs[i], p_ys[i], None, true);
        assert_eq!(p_idx_unb[i], bf_idx, "planar unbounded idx mismatch at {i}");
        assert!(
            (p_dist_unb[i] - bf_d).abs() <= 1e-11,
            "planar unbounded dist mismatch at {i}: {} vs {bf_d}",
            p_dist_unb[i]
        );

        let (bf_b_idx, bf_b_d) =
            brute_force_nearest_boundary(&planar_regions, p_xs[i], p_ys[i], Some(150.0), true);
        assert_eq!(p_idx_bnd[i], bf_b_idx, "planar bounded idx mismatch at {i}");
        if bf_b_idx >= 0 {
            assert!((p_dist_bnd[i] - bf_b_d).abs() <= 1e-11);
        } else {
            assert!(p_dist_bnd[i].is_nan());
        }
    }

    // 2. Spherical wrap_lon=true with multi-vertex coastal rings (Y-slabs active),
    //    antimeridian-adjacent rings, and interior holes.
    let mut geo_builder = RegionArenaBuilder::new();
    let centers = [
        (-177.0, 10.0),
        (177.5, 10.0),
        (-120.0, 35.0),
        (-60.0, -25.0),
        (15.0, 45.0),
        (110.0, -15.0),
        (140.0, 35.0),
        (-10.0, 5.0),
    ];
    for (r, &(cx, cy)) in centers.iter().enumerate() {
        let (ext_x, ext_y) = make_ring(cx, cy, 2.0, 2.0, 96);
        let (hole_x, hole_y) = make_ring(cx, cy, 0.7, 0.7, 64);
        geo_builder
            .push_region(
                r as i32,
                format!("G{r}"),
                format!("G{r}"),
                None,
                &[(&ext_x, &ext_y, vec![(&hole_x, &hole_y)])],
            )
            .unwrap();
    }
    let geo_regions = PreparedRegions::new(geo_builder.build()).unwrap();

    let mut g_lons = Vec::new();
    let mut g_lats = Vec::new();
    for ilon in -12..=12 {
        for ilat in -5..=5 {
            g_lons.push((ilon as f64) * 15.0);
            g_lats.push((ilat as f64) * 13.0);
        }
    }
    // Add antimeridian-wrapping and hole-center points.
    g_lons.extend_from_slice(&[-179.5, 179.8, 180.5, -180.5, -177.0, 177.5, 15.0]);
    g_lats.extend_from_slice(&[10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 45.0]);

    let (g_idx_unb, g_dist_unb) = geo_regions
        .mask_points_i32_with_distance(&g_lons, &g_lats, true, None, false, opts_seq)
        .unwrap();
    let (g_idx_bnd, g_dist_bnd) = geo_regions
        .mask_points_i32_with_distance(&g_lons, &g_lats, false, Some(600.0), false, opts_seq)
        .unwrap();
    let (strict_g, _) = geo_regions
        .mask_points_i32_with_distance(&g_lons, &g_lats, false, None, false, opts_seq)
        .unwrap();

    for i in 0..g_lons.len() {
        if strict_g[i] >= 0 {
            assert_eq!(g_idx_unb[i], strict_g[i]);
            assert_eq!(g_dist_unb[i], 0.0);
            continue;
        }
        let (bf_idx, bf_d) =
            brute_force_nearest_boundary(&geo_regions, g_lons[i], g_lats[i], None, false);
        assert_eq!(
            g_idx_unb[i], bf_idx,
            "spherical wrap_lon=true unbounded idx mismatch at {i} ({}, {})",
            g_lons[i], g_lats[i]
        );
        assert!(
            (g_dist_unb[i] - bf_d).abs() <= 1e-9,
            "spherical wrap_lon=true unbounded dist mismatch at {i}: {} vs {bf_d}",
            g_dist_unb[i]
        );

        let (bf_b_idx, bf_b_d) =
            brute_force_nearest_boundary(&geo_regions, g_lons[i], g_lats[i], Some(600.0), false);
        assert_eq!(
            g_idx_bnd[i], bf_b_idx,
            "spherical wrap_lon=true bounded idx mismatch at {i}"
        );
        if bf_b_idx >= 0 {
            assert!((g_dist_bnd[i] - bf_b_d).abs() <= 1e-9);
        } else {
            assert!(g_dist_bnd[i].is_nan());
        }
    }
}

#[test]
fn test_bnb_spherical_nowrap_antimeridian_polar_caps_and_tie_breaking() {
    // 1. Spherical wrap_lon=false across the antimeridian matches S^2 brute-force:
    //    Region 0 at [170, 179] x [0, 10] is ~166.2 km from (-179.5, 5.0) on the unit sphere,
    //    while Region 1 at [-160, -150] x [0, 10] is ~2,160 km away.
    let mut am_builder = RegionArenaBuilder::new();
    let r0_x = [170.0, 179.0, 179.0, 170.0];
    let r0_y = [0.0, 0.0, 10.0, 10.0];
    let r1_x = [-160.0, -150.0, -150.0, -160.0];
    let r1_y = [0.0, 0.0, 10.0, 10.0];
    am_builder
        .push_region(0, "East", "E", None, &[(&r0_x, &r0_y, vec![])])
        .unwrap();
    am_builder
        .push_region(1, "West", "W", None, &[(&r1_x, &r1_y, vec![])])
        .unwrap();
    let am_regions = PreparedRegions::new(am_builder.build()).unwrap();

    let opts_nowrap = MaskOptions {
        wrap_lon: false,
        parallel: false,
        ..Default::default()
    };
    let opts_wrap = MaskOptions {
        wrap_lon: true,
        parallel: false,
        ..Default::default()
    };

    let (bf_idx, bf_d) = brute_force_nearest_boundary(&am_regions, -179.5, 5.0, None, false);
    assert_eq!(bf_idx, 0);
    assert!(bf_d > 160.0 && bf_d < 170.0);

    for opts in [opts_nowrap, opts_wrap] {
        let (idx_unb, dist_unb) = am_regions
            .mask_points_i32_with_distance(&[-179.5], &[5.0], true, None, false, opts)
            .unwrap();
        assert_eq!(idx_unb[0], bf_idx);
        assert_eq!((dist_unb[0] - bf_d).abs(), 0.0);

        let (idx_bnd, dist_bnd) = am_regions
            .mask_points_i32_with_distance(&[-179.5], &[5.0], false, Some(200.0), false, opts)
            .unwrap();
        assert_eq!(idx_bnd[0], bf_idx);
        assert_eq!((dist_bnd[0] - bf_d).abs(), 0.0);
    }

    // 2. Polar caps (North and South) + mid-latitude polygon: exact agreement with brute-force.
    let mut polar_builder = RegionArenaBuilder::new();
    let n_pts = 72usize;
    let mut ncap_x = Vec::with_capacity(n_pts + 2);
    let mut ncap_y = Vec::with_capacity(n_pts + 2);
    let mut scap_x = Vec::with_capacity(n_pts + 2);
    let mut scap_y = Vec::with_capacity(n_pts + 2);
    for k in 0..=n_pts {
        let lon = -180.0 + 360.0 * (k as f64) / (n_pts as f64);
        ncap_x.push(lon);
        ncap_y.push(80.0);
        scap_x.push(lon);
        scap_y.push(-80.0);
    }
    // Close caps along ±90°
    ncap_x.push(180.0);
    ncap_y.push(90.0);
    ncap_x.push(-180.0);
    ncap_y.push(90.0);
    scap_x.push(180.0);
    scap_y.push(-90.0);
    scap_x.push(-180.0);
    scap_y.push(-90.0);

    polar_builder
        .push_region(0, "NorthCap", "NC", None, &[(&ncap_x, &ncap_y, vec![])])
        .unwrap();
    polar_builder
        .push_region(1, "SouthCap", "SC", None, &[(&scap_x, &scap_y, vec![])])
        .unwrap();
    let (mid_x, mid_y) = make_ring(20.0, 10.0, 3.0, 3.0, 64);
    polar_builder
        .push_region(2, "Mid", "MD", None, &[(&mid_x, &mid_y, vec![])])
        .unwrap();
    let polar_regions = PreparedRegions::new(polar_builder.build()).unwrap();
    assert!(
        !polar_regions
            .spatial_index()
            .polar_part_indices()
            .is_empty(),
        "expected polar_parts to be populated"
    );

    let test_lons = [-170.0, -45.0, 20.0, 135.0, 200.0];
    let test_lats = [75.0, -76.0, 78.0, -72.0, 74.0];
    let (p_idx, p_dist) = polar_regions
        .mask_points_i32_with_distance(&test_lons, &test_lats, true, None, false, opts_wrap)
        .unwrap();
    for i in 0..test_lons.len() {
        let (bf_idx, bf_d) =
            brute_force_nearest_boundary(&polar_regions, test_lons[i], test_lats[i], None, false);
        assert_eq!(p_idx[i], bf_idx, "polar cap idx mismatch at {i}");
        assert!(
            (p_dist[i] - bf_d).abs() <= 1e-9,
            "polar cap dist mismatch at {i}: {} vs {bf_d}",
            p_dist[i]
        );
    }

    // 3. Equal-distance tie-breaking: smaller region_idx must always win (planar and spherical).
    let mut tie_builder = RegionArenaBuilder::new();
    // Region 0 on the right [10, 20] x [-5, 5], Region 1 on the left [-20, -10] x [-5, 5].
    // Query at (0, 0) is equidistant from both -> region 0 must win.
    let r0x = [10.0, 20.0, 20.0, 10.0];
    let r0y = [-5.0, -5.0, 5.0, 5.0];
    let r1x = [-20.0, -10.0, -10.0, -20.0];
    let r1y = [-5.0, -5.0, 5.0, 5.0];
    tie_builder
        .push_region(10, "Right", "R", None, &[(&r0x, &r0y, vec![])])
        .unwrap();
    tie_builder
        .push_region(20, "Left", "L", None, &[(&r1x, &r1y, vec![])])
        .unwrap();
    let tie_regions = PreparedRegions::new(tie_builder.build()).unwrap();

    let (t_idx_p, t_dist_p) = tie_regions
        .mask_points_i32_with_distance(&[0.0], &[0.0], true, None, true, opts_wrap)
        .unwrap();
    assert_eq!(t_idx_p[0], 0);
    assert!((t_dist_p[0] - 10.0).abs() <= 1e-12);

    let (t_idx_s, t_dist_s) = tie_regions
        .mask_points_i32_with_distance(&[0.0], &[0.0], true, None, false, opts_wrap)
        .unwrap();
    assert_eq!(t_idx_s[0], 0);
    let expected_km =
        regionmaskx_core::spherical_point_to_segment_km(0.0, 0.0, 10.0, -5.0, 10.0, 5.0);
    assert!((t_dist_s[0] - expected_km).abs() <= 1e-9);
}

#[test]
fn test_spherical_great_circle_bulge_pruning_exactness() {
    // Top edge (0, 60) -> (60, 60) bulges poleward along its minor great-circle arc to
    // atan(tan(60 deg) / cos(30 deg)) ~= 63.4349488 deg N (+382 km north of planar max_lat=60).
    let apex_lat = (60.0_f64.to_radians().tan() / 30.0_f64.to_radians().cos())
        .atan()
        .to_degrees();
    let q_lon = [30.0];
    let q_lat = [apex_lat];

    // Verify both simple (4-edge) and multi-block (>32-edge) polygon representations.
    for subdivide_bottom in [false, true] {
        let mut r0_x = vec![0.0];
        let mut r0_y = vec![50.0];
        if subdivide_bottom {
            for k in 1..40 {
                r0_x.push(60.0 * (k as f64) / 40.0);
                r0_y.push(50.0);
            }
        }
        r0_x.extend_from_slice(&[60.0, 60.0, 0.0]);
        r0_y.extend_from_slice(&[50.0, 60.0, 60.0]);

        let mut single_b = RegionArenaBuilder::new();
        single_b
            .push_region(0, "WideHighLat", "WH", None, &[(&r0_x, &r0_y, vec![])])
            .unwrap();
        let single_regions = PreparedRegions::new(single_b.build()).unwrap();

        let mut compete_b = RegionArenaBuilder::new();
        compete_b
            .push_region(0, "WideHighLat", "WH", None, &[(&r0_x, &r0_y, vec![])])
            .unwrap();
        // Competing region ~100 km north of the great-circle apex.
        let r1_x = [29.0, 31.0, 31.0, 29.0];
        let r1_y = [64.35, 64.35, 65.0, 65.0];
        compete_b
            .push_region(1, "NorthDecoy", "ND", None, &[(&r1_x, &r1_y, vec![])])
            .unwrap();
        let compete_regions = PreparedRegions::new(compete_b.build()).unwrap();

        for wrap_lon in [true, false] {
            let opts = MaskOptions {
                wrap_lon,
                parallel: false,
                ..Default::default()
            };
            // (a) Thresholded query with max_distance = Some(200.0) must not prune the bulge.
            let (s_idx, s_dist) = single_regions
                .mask_points_i32_with_distance(&q_lon, &q_lat, false, Some(200.0), false, opts)
                .unwrap();
            assert_eq!(s_idx[0], 0);
            assert!(
                s_dist[0] < 1e-6,
                "expected ~0 km at great-circle apex, got {}",
                s_dist[0]
            );

            // (b) Competing decoy region under both max_distance=None and Some(200.0) must select Region 0.
            let (c_idx_unb, c_dist_unb) = compete_regions
                .mask_points_i32_with_distance(&q_lon, &q_lat, true, None, false, opts)
                .unwrap();
            assert_eq!(c_idx_unb[0], 0);
            assert!(c_dist_unb[0] < 1e-6);

            let (c_idx_bnd, c_dist_bnd) = compete_regions
                .mask_points_i32_with_distance(&q_lon, &q_lat, false, Some(200.0), false, opts)
                .unwrap();
            assert_eq!(c_idx_bnd[0], 0);
            assert!(c_dist_bnd[0] < 1e-6);
        }
    }
}

fn great_circle_midpoint_deg(lon0: f64, lat0: f64, lon1: f64, lat1: f64) -> (f64, f64) {
    let to_u = |lon: f64, lat: f64| -> [f64; 3] {
        let phi = lat.to_radians();
        let lam = lon.to_radians();
        [phi.cos() * lam.cos(), phi.cos() * lam.sin(), phi.sin()]
    };
    let a = to_u(lon0, lat0);
    let b = to_u(lon1, lat1);
    let s = [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
    let norm = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
    let u = [s[0] / norm, s[1] / norm, s[2] / norm];
    (
        u[1].atan2(u[0]).to_degrees(),
        u[2].clamp(-1.0, 1.0).asin().to_degrees(),
    )
}

#[test]
fn test_spherical_wide_dlon_high_latitude_and_polar_brute_force_parity() {
    let mut builder = RegionArenaBuilder::new();
    let specs: &[(f64, f64, f64, f64, bool)] = &[
        // (lon0, dlon, lat_edge, lat_other, subdivide_other)
        (-10.0, 10.0, 45.0, 40.0, false),
        (10.0, 60.0, 45.0, 38.0, true),
        (-130.0, 120.0, 70.0, 62.0, false),
        (5.0, 175.0, 70.0, 65.0, true),
        (-170.0, 120.0, -85.0, -78.0, false),
        (15.0, 175.0, -85.0, -80.0, true),
        (140.0, 60.0, 70.0, 64.0, false),
        (-60.0, 10.0, -85.0, -82.0, false),
    ];

    let mut q_lons = Vec::new();
    let mut q_lats = Vec::new();
    for (idx, &(lon0, dlon, lat_e, lat_o, subdiv)) in specs.iter().enumerate() {
        let lon1 = lon0 + dlon;
        let mut xs = vec![lon0];
        let mut ys = vec![lat_o];
        if subdiv {
            for k in 1..36 {
                xs.push(lon0 + dlon * (k as f64) / 36.0);
                ys.push(lat_o);
            }
        }
        xs.extend_from_slice(&[lon1, lon1, lon0]);
        ys.extend_from_slice(&[lat_o, lat_e, lat_e]);
        builder
            .push_region(
                idx as i32,
                format!("Wide{idx}"),
                format!("W{idx}"),
                None,
                &[(&xs, &ys, vec![])],
            )
            .unwrap();

        // Exact great-circle midpoint and slight north/south/east/west perturbations.
        let (mlon, mlat) = great_circle_midpoint_deg(lon0, lat_e, lon1, lat_e);
        q_lons.extend_from_slice(&[mlon, mlon, mlon, lon0, lon1, mlon + 0.4, mlon - 0.4]);
        q_lats.extend_from_slice(&[
            mlat,
            (mlat + 0.5).min(89.9),
            (mlat - 0.5).max(-89.9),
            lat_e,
            lat_e,
            mlat,
            mlat,
        ]);
    }
    // Add exact polar and global off-boundary probes.
    q_lons.extend_from_slice(&[0.0, 90.0, -179.5, 179.5, -45.0, 120.0]);
    q_lats.extend_from_slice(&[90.0, -90.0, 75.0, -86.0, 50.0, 0.0]);

    let regions = PreparedRegions::new(builder.build()).unwrap();

    for wrap_lon in [true, false] {
        let opts = MaskOptions {
            wrap_lon,
            parallel: false,
            ..Default::default()
        };
        let (strict_idx, _) = regions
            .mask_points_i32_with_distance(&q_lons, &q_lats, false, None, false, opts)
            .unwrap();
        let (idx_unb, dist_unb) = regions
            .mask_points_i32_with_distance(&q_lons, &q_lats, true, None, false, opts)
            .unwrap();
        let (idx_bnd, dist_bnd) = regions
            .mask_points_i32_with_distance(&q_lons, &q_lats, false, Some(150.0), false, opts)
            .unwrap();

        let mut region_diffs = 0usize;
        let mut max_abs_diff = 0.0_f64;
        for i in 0..q_lons.len() {
            if strict_idx[i] >= 0 {
                assert_eq!(idx_unb[i], strict_idx[i]);
                assert_eq!(dist_unb[i], 0.0);
                continue;
            }
            let (bf_idx, bf_d) =
                brute_force_nearest_boundary(&regions, q_lons[i], q_lats[i], None, false);
            if idx_unb[i] != bf_idx {
                region_diffs += 1;
            }
            max_abs_diff = max_abs_diff.max((dist_unb[i] - bf_d).abs());

            let (bf_b_idx, bf_b_d) =
                brute_force_nearest_boundary(&regions, q_lons[i], q_lats[i], Some(150.0), false);
            if idx_bnd[i] != bf_b_idx {
                region_diffs += 1;
            }
            if bf_b_idx >= 0 {
                max_abs_diff = max_abs_diff.max((dist_bnd[i] - bf_b_d).abs());
            } else {
                assert!(dist_bnd[i].is_nan());
            }
        }
        assert_eq!(
            region_diffs, 0,
            "expected 0 region diffs for wrap_lon={wrap_lon}"
        );
        assert_eq!(
            max_abs_diff, 0.0,
            "expected bit-exact distance parity for wrap_lon={wrap_lon}, got {max_abs_diff}"
        );
    }
}

#[test]
fn test_spherical_antipodal_edge_endpoint_distance() {
    // Direct standalone segment distance at both antipodal endpoints (equatorial and polar).
    assert_eq!(
        regionmaskx_core::spherical_point_to_segment_km(180.0, 0.0, 0.0, 0.0, 180.0, 0.0),
        0.0
    );
    assert_eq!(
        regionmaskx_core::spherical_point_to_segment_km(0.0, 0.0, 0.0, 0.0, 180.0, 0.0),
        0.0
    );
    assert_eq!(
        regionmaskx_core::spherical_point_to_segment_km(0.0, -90.0, 0.0, 90.0, 0.0, -90.0),
        0.0
    );
    let dist_1deg =
        regionmaskx_core::spherical_point_to_segment_km(179.0, 0.0, 0.0, 0.0, 180.0, 0.0);
    assert!((dist_1deg - (PI / 180.0) * EARTH_RADIUS_KM).abs() < 1e-6);

    // Polygon containing an exact antipodal edge (0, 0) -> (180, 0) queried at (180, 0),
    // (-180, 0), and (0, 0). Under EdgeRule::Regionmask, points on the bottom edge y = 0
    // are outside strict containment and exercise spherical B&B nearest-boundary snapping.
    let mut builder = RegionArenaBuilder::new();
    let xs = [0.0, 180.0, 90.0];
    let ys = [0.0, 0.0, 10.0];
    builder
        .push_region(0, "AntipodalBase", "AB", None, &[(&xs, &ys, vec![])])
        .unwrap();
    let regions = PreparedRegions::new(builder.build()).unwrap();

    let opts = MaskOptions {
        wrap_lon: true,
        parallel: false,
        ..Default::default()
    };
    let (strict_idx, _) = regions
        .mask_points_i32_with_distance(
            &[180.0, -180.0, 0.0],
            &[0.0, 0.0, 0.0],
            false,
            None,
            false,
            opts,
        )
        .unwrap();
    assert_eq!(strict_idx, vec![-1, -1, -1]);

    let (idx, dist) = regions
        .mask_points_i32_with_distance(
            &[180.0, -180.0, 0.0, 179.0],
            &[0.0, 0.0, 0.0, -1.0],
            true,
            None,
            false,
            opts,
        )
        .unwrap();
    assert_eq!(idx, vec![0, 0, 0, 0]);
    assert_eq!(dist[0], 0.0);
    // (-180, 0) and (180, 0) differ by 2*sin(pi)*R_earth ~= 1.56e-12 km in IEEE-754 f64.
    assert!(dist[1] < 1e-11);
    assert_eq!(dist[2], 0.0);
    let (bf_idx, bf_d) = brute_force_nearest_boundary(&regions, 179.0, -1.0, None, false);
    assert_eq!(idx[3], bf_idx);
    assert_eq!((dist[3] - bf_d).abs(), 0.0);
}

#[test]
fn test_spherical_cancellation_near_equatorial_micro_and_near_antipodal_edges() {
    // (a) Near-equatorial arc (0, 0) -> (170, 1e-9 rad) whose normal has |n_hat_z| rounding to 1.0
    //     in naive sqrt(1 - n_z^2), with a competing decoy region 1e-6 km north of the exact arc point
    //     at lon = 90 deg.
    let end_lat_deg = 1e-9_f64.to_degrees();
    let mid_lat_deg = (1e-9_f64.tan() / 170.0_f64.to_radians().sin())
        .atan()
        .to_degrees();
    assert!(
        regionmaskx_core::spherical_point_to_segment_km(
            90.0,
            mid_lat_deg,
            0.0,
            0.0,
            170.0,
            end_lat_deg,
        ) < 1e-12
    );

    let mut eq_builder = RegionArenaBuilder::new();
    let r0_x = [0.0, 170.0, 170.0, 0.0];
    let r0_y = [-1.0, -1.0, end_lat_deg, 0.0];
    eq_builder
        .push_region(0, "NearEquatorial", "NE", None, &[(&r0_x, &r0_y, vec![])])
        .unwrap();
    let offset_deg = (1e-6_f64 / EARTH_RADIUS_KM).to_degrees();
    let r1_x = [89.99, 90.01, 90.01, 89.99];
    let r1_y = [
        mid_lat_deg + offset_deg,
        mid_lat_deg + offset_deg,
        mid_lat_deg + 0.01,
        mid_lat_deg + 0.01,
    ];
    eq_builder
        .push_region(1, "CloseDecoy", "CD", None, &[(&r1_x, &r1_y, vec![])])
        .unwrap();
    let eq_regions = PreparedRegions::new(eq_builder.build()).unwrap();

    let opts = MaskOptions {
        wrap_lon: true,
        parallel: false,
        ..Default::default()
    };
    let (strict_eq, _) = eq_regions
        .mask_points_i32_with_distance(&[90.0], &[mid_lat_deg], false, None, false, opts)
        .unwrap();
    assert_eq!(strict_eq[0], -1);

    for max_dist in [None, Some(1e-5)] {
        let (idx_eq, dist_eq) = eq_regions
            .mask_points_i32_with_distance(&[90.0], &[mid_lat_deg], true, max_dist, false, opts)
            .unwrap();
        assert_eq!(idx_eq[0], 0, "must not falsely prune near-equatorial arc");
        assert!(
            dist_eq[0] < 1e-11,
            "expected ~0 km boundary match, got {}",
            dist_eq[0]
        );
    }

    // (b) Micro-segment (1e-7 deg) and near-antipodal (180 - 1e-7 deg) spherical edges:
    //     assert exact brute-force parity across midpoints, endpoints, and nearby off-boundary points.
    let mut extreme_builder = RegionArenaBuilder::new();
    let eps_deg = 1e-7_f64;
    // Region 0: tiny micro-triangle at (10, 45) with edge length ~1e-7 deg.
    let m_x = [10.0, 10.0 + eps_deg, 10.0 + 0.5 * eps_deg];
    let m_y = [45.0, 45.0, 45.0 + eps_deg];
    extreme_builder
        .push_region(0, "MicroTri", "MT", None, &[(&m_x, &m_y, vec![])])
        .unwrap();

    // Region 1: near-antipodal base edge (0, 0) -> (180 - 1e-7, 0) -> (90, 20).
    let na0_x = [0.0, 180.0 - eps_deg, 90.0];
    let na0_y = [0.0, 0.0, 20.0];
    extreme_builder
        .push_region(
            1,
            "NearAntipodalEq",
            "NAE",
            None,
            &[(&na0_x, &na0_y, vec![])],
        )
        .unwrap();

    // Region 2: inclined near-antipodal edge (0, 30) -> (180 - 1e-7, -30) -> (90, 5).
    let na1_x = [0.0, 180.0 - eps_deg, 90.0];
    let na1_y = [30.0, -30.0, 5.0];
    extreme_builder
        .push_region(
            2,
            "NearAntipodalInclined",
            "NAI",
            None,
            &[(&na1_x, &na1_y, vec![])],
        )
        .unwrap();

    let extreme_regions = PreparedRegions::new(extreme_builder.build()).unwrap();
    let (na_mid_lon, na_mid_lat) = great_circle_midpoint_deg(0.0, 30.0, 180.0 - eps_deg, -30.0);
    let q_lons = [
        10.0 + 0.5 * eps_deg,
        10.0 + 2.0 * eps_deg,
        10.0 - 1e-5,
        90.0,
        180.0 - eps_deg,
        180.0,
        na_mid_lon,
        na_mid_lon + 0.05,
        0.0,
    ];
    let q_lats = [
        45.0 - 0.5 * eps_deg,
        45.0 + 0.5 * eps_deg,
        45.0,
        0.0,
        0.0,
        0.0,
        na_mid_lat,
        (na_mid_lat + 0.05).min(89.9),
        30.0,
    ];

    let (strict_ex, _) = extreme_regions
        .mask_points_i32_with_distance(&q_lons, &q_lats, false, None, false, opts)
        .unwrap();
    for max_dist in [None, Some(1.0)] {
        let (idx_ex, dist_ex) = extreme_regions
            .mask_points_i32_with_distance(&q_lons, &q_lats, true, max_dist, false, opts)
            .unwrap();
        for i in 0..q_lons.len() {
            if strict_ex[i] >= 0 {
                assert_eq!(idx_ex[i], strict_ex[i]);
                assert_eq!(dist_ex[i], 0.0);
                continue;
            }
            let (bf_idx, bf_d) = brute_force_nearest_boundary(
                &extreme_regions,
                q_lons[i],
                q_lats[i],
                max_dist,
                false,
            );
            assert_eq!(
                idx_ex[i], bf_idx,
                "idx mismatch at probe {i} ({}, {}) max_dist={max_dist:?}",
                q_lons[i], q_lats[i]
            );
            if bf_idx >= 0 {
                assert_eq!(
                    (dist_ex[i] - bf_d).abs(),
                    0.0,
                    "dist mismatch at probe {i}: {} vs {bf_d}",
                    dist_ex[i]
                );
            } else {
                assert!(dist_ex[i].is_nan());
            }
        }
    }

    // (c) Large-magnitude Web Mercator (~2e7 m) planar query exercises scale-invariant prune slack.
    let mut merc_b = RegionArenaBuilder::new();
    let mx0 = [1.9e7, 2.0e7, 2.0e7, 1.9e7];
    let my0 = [0.0, 0.0, 1.0e6, 1.0e6];
    let mx1 = [-2.0e7, -1.9e7, -1.9e7, -2.0e7];
    let my1 = [0.0, 0.0, 1.0e6, 1.0e6];
    merc_b
        .push_region(0, "MercEast", "ME", None, &[(&mx0, &my0, vec![])])
        .unwrap();
    merc_b
        .push_region(1, "MercWest", "MW", None, &[(&mx1, &my1, vec![])])
        .unwrap();
    let merc_regions = PreparedRegions::new(merc_b.build()).unwrap();
    let (m_idx, m_dist) = merc_regions
        .mask_points_i32_with_distance(&[0.0], &[5.0e5], true, None, true, opts)
        .unwrap();
    let (bf_m_idx, bf_m_d) = brute_force_nearest_boundary(&merc_regions, 0.0, 5.0e5, None, true);
    assert_eq!(m_idx[0], bf_m_idx);
    assert_eq!(m_idx[0], 0);
    assert_eq!((m_dist[0] - bf_m_d).abs(), 0.0);
}

#[test]
fn test_unwrap_nonpolar_ring_lons_full_circle_and_duplicate_seam_antimeridian() {
    // 4-vertex [-180, 180] and [0, 360] zonal bands in both CCW and CW windings.
    let bands: &[(&[f64], &[f64], f64)] = &[
        (
            &[-180.0, 180.0, 180.0, -180.0],
            &[-20.0, -20.0, 20.0, 20.0],
            360.0,
        ),
        (
            &[180.0, 180.0, -180.0, -180.0],
            &[-20.0, 20.0, 20.0, -20.0],
            360.0,
        ),
        (
            &[0.0, 360.0, 360.0, 0.0],
            &[-20.0, -20.0, 20.0, 20.0],
            360.0,
        ),
        (
            &[360.0, 360.0, 0.0, 0.0],
            &[-20.0, 20.0, 20.0, -20.0],
            360.0,
        ),
        // 5-vertex mixed zonal bands (one 360° jump + one split edge with intermediate 0° vertex).
        (
            &[-180.0, 180.0, 180.0, 0.0, -180.0],
            &[-20.0, -20.0, 20.0, 20.0, 20.0],
            360.0,
        ),
        (
            &[-180.0, -180.0, 0.0, 180.0, 180.0],
            &[-20.0, 20.0, 20.0, 20.0, -20.0],
            360.0,
        ),
        (
            &[0.0, -180.0, -180.0, 180.0, 180.0],
            &[20.0, 20.0, -20.0, -20.0, 20.0],
            360.0,
        ),
    ];
    for (idx, &(xs, ys, expected_span)) in bands.iter().enumerate() {
        assert_eq!(
            infer_pole_mode(xs, ys),
            PoleMode::None,
            "band {idx} must be classified as non-polar"
        );
        let unwrapped = unwrap_nonpolar_ring_lons(xs, ys);
        let min_x = unwrapped.iter().copied().fold(f64::INFINITY, f64::min);
        let max_x = unwrapped.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            ((max_x - min_x) - expected_span).abs() < 1e-9,
            "band {idx} span mismatch: got {}, expected {expected_span}",
            max_x - min_x
        );
        assert!(
            (ring_signed_area(&unwrapped, ys).abs() - 360.0 * 40.0).abs() < 1e-9,
            "band {idx} area mismatch"
        );
    }

    // Antimeridian polygon with duplicate ±180° seam vertices must unwrap to [170, 190] (width 20°).
    let am_xs = [170.0, 180.0, -180.0, -170.0, -170.0, -180.0, 180.0, 170.0];
    let am_ys = [-10.0, -10.0, -10.0, -10.0, 10.0, 10.0, 10.0, 10.0];
    let am_unwrapped = unwrap_nonpolar_ring_lons(&am_xs, &am_ys);
    let am_min = am_unwrapped.iter().copied().fold(f64::INFINITY, f64::min);
    let am_max = am_unwrapped
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    assert!((am_min - 170.0).abs() < 1e-12 && (am_max - 190.0).abs() < 1e-12);
    assert!((ring_signed_area(&am_unwrapped, &am_ys).abs() - 400.0).abs() < 1e-9);
}

#[test]
fn test_full_circle_nonpolar_zonal_band_mask_frac_spherical_distance_and_overlap() {
    let make_single = |xs: &[f64], ys: &[f64]| -> PreparedRegions {
        let mut b = RegionArenaBuilder::new();
        b.push_region(0, "Band", "BD", None, &[(xs, ys, vec![])])
            .unwrap();
        PreparedRegions::new(b.build()).unwrap()
    };

    let ctrl_x = [-180.0, 0.0, 180.0, 180.0, 0.0, -180.0];
    let ctrl_y = [-20.0, -20.0, -20.0, 20.0, 20.0, 20.0];
    let ctrl = make_single(&ctrl_x, &ctrl_y);

    let variants: &[(&str, &[f64], &[f64])] = &[
        (
            "box_180_ccw",
            &[-180.0, 180.0, 180.0, -180.0],
            &[-20.0, -20.0, 20.0, 20.0],
        ),
        (
            "box_180_cw",
            &[180.0, 180.0, -180.0, -180.0],
            &[-20.0, 20.0, 20.0, -20.0],
        ),
        (
            "box_360_ccw",
            &[0.0, 360.0, 360.0, 0.0],
            &[-20.0, -20.0, 20.0, 20.0],
        ),
        (
            "box_360_cw",
            &[360.0, 360.0, 0.0, 0.0],
            &[-20.0, 20.0, 20.0, -20.0],
        ),
        (
            "mixed_5pt_ccw",
            &[-180.0, 180.0, 180.0, 0.0, -180.0],
            &[-20.0, -20.0, 20.0, 20.0, 20.0],
        ),
        (
            "mixed_5pt_cw",
            &[-180.0, -180.0, 0.0, 180.0, 180.0],
            &[-20.0, 20.0, 20.0, 20.0, -20.0],
        ),
    ];

    let lon_bnd = [-180.0, -90.0, 0.0, 15.0, 90.0, 180.0, 270.0, 360.0];
    let lat_bnd = [-25.0, -20.0, 0.0, 20.0, 25.0];
    let opts = MaskOptions {
        wrap_lon: true,
        parallel: false,
        ..Default::default()
    };
    let ctrl_mask = ctrl.mask_rectilinear_i32(&lon_bnd, &lat_bnd, opts).unwrap();
    let ctrl_mask3d = ctrl
        .mask_rectilinear_3d_bool(&lon_bnd, &lat_bnd, opts)
        .unwrap();

    let lon_f: Vec<f64> = (-175..=175).step_by(10).map(|v| v as f64).collect();
    let lat_f: Vec<f64> = (-30..=30).step_by(5).map(|v| v as f64).collect();
    let ctrl_frac_planar = ctrl
        .mask_rectilinear_3d_frac_f64(
            &lon_f,
            &lat_f,
            MaskOptions {
                area_mode: AreaMode::Planar,
                parallel: false,
                ..Default::default()
            },
        )
        .unwrap();
    let ctrl_frac_sph = ctrl
        .mask_rectilinear_3d_frac_f64(
            &lon_f,
            &lat_f,
            MaskOptions {
                area_mode: AreaMode::Spherical,
                parallel: false,
                ..Default::default()
            },
        )
        .unwrap();

    let expected_5deg_km = 5.0 * (PI / 180.0) * EARTH_RADIUS_KM;

    for &(label, xs, ys) in variants {
        let band = make_single(xs, ys);
        let m = band.mask_rectilinear_i32(&lon_bnd, &lat_bnd, opts).unwrap();
        assert_eq!(m, ctrl_mask, "{label} mask_rectilinear_i32 mismatch");
        let m3d = band
            .mask_rectilinear_3d_bool(&lon_bnd, &lat_bnd, opts)
            .unwrap();
        assert_eq!(
            m3d, ctrl_mask3d,
            "{label} mask_rectilinear_3d_bool mismatch"
        );

        // Exact boundary checks: lat=-20 excluded, lat=0 and lat=20 included for all longitudes.
        let n_lon = lon_bnd.len();
        assert!(m[0..n_lon].iter().all(|&v| v == -1), "{label} lat=-25");
        assert!(
            m[n_lon..2 * n_lon].iter().all(|&v| v == -1),
            "{label} lat=-20"
        );
        assert!(
            m[2 * n_lon..3 * n_lon].iter().all(|&v| v == 0),
            "{label} lat=0"
        );
        assert!(
            m[3 * n_lon..4 * n_lon].iter().all(|&v| v == 0),
            "{label} lat=20"
        );
        assert!(
            m[4 * n_lon..5 * n_lon].iter().all(|&v| v == -1),
            "{label} lat=25"
        );

        let fp = band
            .mask_rectilinear_3d_frac_f64(
                &lon_f,
                &lat_f,
                MaskOptions {
                    area_mode: AreaMode::Planar,
                    parallel: false,
                    ..Default::default()
                },
            )
            .unwrap();
        let fs = band
            .mask_rectilinear_3d_frac_f64(
                &lon_f,
                &lat_f,
                MaskOptions {
                    area_mode: AreaMode::Spherical,
                    parallel: false,
                    ..Default::default()
                },
            )
            .unwrap();
        for i in 0..fp.len() {
            assert!(
                (fp[i] - ctrl_frac_planar[i]).abs() <= 1e-12 + 1e-11 * ctrl_frac_planar[i].abs(),
                "{label} planar frac mismatch at {i}: {} vs {}",
                fp[i],
                ctrl_frac_planar[i]
            );
            assert!(
                (fs[i] - ctrl_frac_sph[i]).abs() <= 1e-12 + 1e-11 * ctrl_frac_sph[i].abs(),
                "{label} spherical frac mismatch at {i}: {} vs {}",
                fs[i],
                ctrl_frac_sph[i]
            );
        }

        // Spherical nearest-boundary distance on 360° parallel edges must reflect the
        // 20° parallel (~555.97 km), never degenerating to the ±180° meridian (~15,000 km).
        let q_lons = [0.0, 90.0, -90.0, 180.0];
        let q_lats = if label.starts_with("mixed_5pt") {
            [-25.0, -25.0, -25.0, -25.0]
        } else {
            [25.0, -25.0, 25.0, -25.0]
        };
        let (n_idx, n_dist) = band
            .mask_points_i32_with_distance(&q_lons, &q_lats, true, None, false, opts)
            .unwrap();
        assert_eq!(n_idx, vec![0, 0, 0, 0], "{label} nearest idx");
        for (i, &d) in n_dist.iter().enumerate() {
            assert!(
                (d - expected_5deg_km).abs() < 0.25,
                "{label} spherical distance at probe {i} ({}, {}): got {d} km, expected ~{expected_5deg_km} km",
                q_lons[i],
                q_lats[i]
            );
        }
    }

    // Overlap checks: interior island -> true; disjoint mid-lat & polar cap -> false;
    // island strictly inside seam-crossing hole of a full-360° non-polar band -> false;
    // island crossing hole wall -> true.
    let band_x = [-180.0, 180.0, 180.0, -180.0];
    let band_y = [-20.0, -20.0, 20.0, 20.0];
    let seam_hole_x = [170.0, -170.0, -170.0, 170.0];
    let seam_hole_y = [-10.0, -10.0, 10.0, 10.0];
    let island_in_hole_x = [175.0, -175.0, -175.0, 175.0];
    let island_in_hole_y = [-5.0, -5.0, 5.0, 5.0];
    let west_in_hole_x = [-178.0, -172.0, -172.0, -178.0];
    let west_in_hole_y = [-5.0, -5.0, 5.0, 5.0];
    let island_hit_wall_x = [165.0, -175.0, -175.0, 165.0];
    let island_hit_wall_y = [-5.0, -5.0, 5.0, 5.0];

    let mut b_hole_in = RegionArenaBuilder::new();
    b_hole_in
        .push_region(
            0,
            "BandHole",
            "BH",
            None,
            &[(&band_x, &band_y, vec![(&seam_hole_x, &seam_hole_y)])],
        )
        .unwrap();
    b_hole_in
        .push_region(
            1,
            "IslandInHole",
            "IH",
            None,
            &[(&island_in_hole_x, &island_in_hole_y, vec![])],
        )
        .unwrap();
    let r_hole_in = PreparedRegions::new(b_hole_in.build()).unwrap();
    assert!(!r_hole_in.has_overlap());

    // Mask on band with seam-crossing hole must exclude hole points on both sides of ±180°.
    let m_hole = r_hole_in
        .mask_rectilinear_i32(
            &[165.0, 172.0, 178.0, 180.0, -178.0, -172.0, -165.0],
            &[0.0],
            opts,
        )
        .unwrap();
    assert_eq!(m_hole, vec![0, -1, 1, 1, 1, -1, 0]);

    let mut b_west_in = RegionArenaBuilder::new();
    b_west_in
        .push_region(
            0,
            "BandHole",
            "BH",
            None,
            &[(&band_x, &band_y, vec![(&seam_hole_x, &seam_hole_y)])],
        )
        .unwrap();
    b_west_in
        .push_region(
            1,
            "WestIslandInHole",
            "WH",
            None,
            &[(&west_in_hole_x, &west_in_hole_y, vec![])],
        )
        .unwrap();
    assert!(!PreparedRegions::new(b_west_in.build())
        .unwrap()
        .has_overlap());

    let mut b_hit = RegionArenaBuilder::new();
    b_hit
        .push_region(
            0,
            "BandHole",
            "BH",
            None,
            &[(&band_x, &band_y, vec![(&seam_hole_x, &seam_hole_y)])],
        )
        .unwrap();
    b_hit
        .push_region(
            1,
            "IslandHitWall",
            "IW",
            None,
            &[(&island_hit_wall_x, &island_hit_wall_y, vec![])],
        )
        .unwrap();
    assert!(PreparedRegions::new(b_hit.build()).unwrap().has_overlap());
}

#[test]
fn test_align_hole_lons_to_exterior_branch_unit_cases() {
    // East-branch antimeridian exterior [170, 190] with west-branch hole [-178, -172].
    let mut h1 = vec![-178.0, -178.0, -172.0, -172.0];
    align_hole_lons_to_exterior_branch(&mut h1, 170.0, 190.0);
    assert_eq!(h1, vec![182.0, 182.0, 188.0, 188.0]);

    // West-branch antimeridian exterior [-190, -170] with east-branch hole [172, 178].
    let mut h2 = vec![172.0, 178.0, 178.0, 172.0];
    align_hole_lons_to_exterior_branch(&mut h2, -190.0, -170.0);
    assert_eq!(h2, vec![-188.0, -182.0, -182.0, -188.0]);

    // Prime-meridian [350, 370] exterior with [2, 8] and [-8, -2] holes.
    let mut h3 = vec![2.0, 8.0, 8.0, 2.0];
    align_hole_lons_to_exterior_branch(&mut h3, 350.0, 370.0);
    assert_eq!(h3, vec![362.0, 368.0, 368.0, 362.0]);

    let mut h4 = vec![-8.0, -2.0, -2.0, -8.0];
    align_hole_lons_to_exterior_branch(&mut h4, 350.0, 370.0);
    assert_eq!(h4, vec![352.0, 358.0, 358.0, 352.0]);

    // Asymmetric wide exterior [-10, 290] with hole [352, 358] shifts by -360 -> [-8, -2].
    let mut h5 = vec![352.0, 358.0, 358.0, 352.0];
    align_hole_lons_to_exterior_branch(&mut h5, -10.0, 290.0);
    assert_eq!(h5, vec![-8.0, -2.0, -2.0, -8.0]);
}

#[test]
fn test_antimeridian_and_prime_meridian_interior_hole_branch_alignment() {
    let opts = MaskOptions {
        wrap_lon: true,
        parallel: false,
        ..Default::default()
    };

    // 1. [-180, 180] antimeridian exteriors starting at +170° and -170° with east, west,
    //    and seam-crossing holes.
    let ext_plus_x = [170.0, -170.0, -170.0, 170.0];
    let ext_plus_y = [-20.0, -20.0, 20.0, 20.0];
    let ext_minus_x = [-170.0, 170.0, 170.0, -170.0];
    let ext_minus_y = [-20.0, -20.0, 20.0, 20.0];

    struct HoleCase {
        label: &'static str,
        hx: [f64; 4],
        hy: [f64; 4],
        hole_lon: f64,
        shell_lon: f64,
        width: f64,
        isl_in_x: [f64; 4],
        isl_hit_x: [f64; 4],
    }

    let am_holes = [
        HoleCase {
            label: "west_hole",
            hx: [-178.0, -178.0, -172.0, -172.0],
            hy: [-5.0, 5.0, 5.0, -5.0],
            hole_lon: -175.0,
            shell_lon: 175.0,
            width: 6.0,
            isl_in_x: [-177.0, -173.0, -173.0, -177.0],
            isl_hit_x: [-177.0, -165.0, -165.0, -177.0],
        },
        HoleCase {
            label: "east_hole",
            hx: [172.0, 172.0, 178.0, 178.0],
            hy: [-5.0, 5.0, 5.0, -5.0],
            hole_lon: 175.0,
            shell_lon: -175.0,
            width: 6.0,
            isl_in_x: [173.0, 177.0, 177.0, 173.0],
            isl_hit_x: [165.0, 177.0, 177.0, 165.0],
        },
        HoleCase {
            label: "seam_hole",
            hx: [175.0, -175.0, -175.0, 175.0],
            hy: [-5.0, -5.0, 5.0, 5.0],
            hole_lon: 180.0,
            shell_lon: 172.0,
            width: 10.0,
            isl_in_x: [177.0, -177.0, -177.0, 177.0],
            isl_hit_x: [172.0, -177.0, -177.0, 172.0],
        },
    ];

    let deg2rad = PI / 180.0;
    let ext_planar_area = 20.0 * 40.0;
    let ext_sph_area = (20.0 * deg2rad) * ((20.0 * deg2rad).sin() - (-20.0 * deg2rad).sin());
    let lon_f: Vec<f64> = (0..16).map(|i| 165.0 + (i as f64) * 2.0).collect();
    let lat_f: Vec<f64> = (-25..=25).step_by(5).map(|v| v as f64).collect();
    let lon_edges = infer_cell_edges(&lon_f, None).unwrap();
    let lat_edges = infer_cell_edges(&lat_f, Some((-90.0, 90.0))).unwrap();

    for &(ext_label, ext_x, ext_y) in &[
        ("ext_start_plus170", &ext_plus_x, &ext_plus_y),
        ("ext_start_minus170", &ext_minus_x, &ext_minus_y),
    ] {
        for case in &am_holes {
            let h_label = case.label;
            let hx = case.hx;
            let hy = case.hy;
            let hole_lon = case.hole_lon;
            let shell_lon = case.shell_lon;
            let h_width = case.width;
            let isl_in_x = case.isl_in_x;
            let isl_hit_x = case.isl_hit_x;
            let mut b = RegionArenaBuilder::new();
            b.push_region(0, "Donut", "DN", None, &[(ext_x, ext_y, vec![(&hx, &hy)])])
                .unwrap();
            let reg = PreparedRegions::new(b.build()).unwrap();

            let gb = reg.spatial_index().global_bbox().unwrap();
            assert!(
                ((gb.max_lon - gb.min_lon) - 20.0).abs() < 1e-9,
                "{ext_label}/{h_label} global_bbox ballooned: {gb:?}"
            );
            let rbs = reg.spatial_index().region_bboxes(reg.arena());
            assert!(
                ((rbs[0].max_lon - rbs[0].min_lon) - 20.0).abs() < 1e-9,
                "{ext_label}/{h_label} region_bbox ballooned: {:?}",
                rbs[0]
            );

            // Mask & 3D mask: hole point excluded (-1 / 0), shell point included (0 / 1).
            let m = reg
                .mask_rectilinear_i32(&[hole_lon, hole_lon + 360.0, shell_lon], &[0.0], opts)
                .unwrap();
            assert_eq!(m, vec![-1, -1, 0], "{ext_label}/{h_label} mask");
            let m3d = reg
                .mask_rectilinear_3d_bool(&[hole_lon, shell_lon], &[0.0], opts)
                .unwrap();
            assert_eq!(m3d, vec![0, 1], "{ext_label}/{h_label} mask3d");

            // Exact planar and spherical fractional area conservation within rtol=1e-11, atol=1e-12.
            let hole_planar = h_width * 10.0;
            let hole_sph = (h_width * deg2rad) * ((5.0 * deg2rad).sin() - (-5.0 * deg2rad).sin());
            let fp = reg
                .mask_rectilinear_3d_frac_f64(
                    &lon_f,
                    &lat_f,
                    MaskOptions {
                        area_mode: AreaMode::Planar,
                        parallel: false,
                        ..Default::default()
                    },
                )
                .unwrap();
            let fs = reg
                .mask_rectilinear_3d_frac_f64(
                    &lon_f,
                    &lat_f,
                    MaskOptions {
                        area_mode: AreaMode::Spherical,
                        parallel: false,
                        ..Default::default()
                    },
                )
                .unwrap();
            let mut sum_p = 0.0;
            let mut sum_s = 0.0;
            for (r, &(cy0, cy1)) in lat_edges.iter().enumerate() {
                let dsin = (cy1 * deg2rad).sin() - (cy0 * deg2rad).sin();
                for (c, &(cx0, cx1)) in lon_edges.iter().enumerate() {
                    let idx = r * lon_f.len() + c;
                    sum_p += fp[idx] * (cx1 - cx0) * (cy1 - cy0);
                    sum_s += fs[idx] * ((cx1 - cx0) * deg2rad * dsin);
                }
            }
            let exp_p = ext_planar_area - hole_planar;
            let exp_s = ext_sph_area - hole_sph;
            assert!(
                (sum_p - exp_p).abs() <= 1e-12 + 1e-11 * exp_p.abs(),
                "{ext_label}/{h_label} planar area: {sum_p} vs {exp_p}"
            );
            assert!(
                (sum_s - exp_s).abs() <= 1e-12 + 1e-11 * exp_s.abs(),
                "{ext_label}/{h_label} spherical area: {sum_s} vs {exp_s}"
            );

            // Overlap: island strictly inside hole -> false; crossing hole wall -> true.
            let isl_y = [-3.0, -3.0, 3.0, 3.0];
            let mut b_in = RegionArenaBuilder::new();
            b_in.push_region(0, "Donut", "DN", None, &[(ext_x, ext_y, vec![(&hx, &hy)])])
                .unwrap();
            b_in.push_region(1, "In", "IN", None, &[(&isl_in_x, &isl_y, vec![])])
                .unwrap();
            assert!(
                !PreparedRegions::new(b_in.build()).unwrap().has_overlap(),
                "{ext_label}/{h_label} island inside hole must not overlap"
            );

            let mut b_hit = RegionArenaBuilder::new();
            b_hit
                .push_region(0, "Donut", "DN", None, &[(ext_x, ext_y, vec![(&hx, &hy)])])
                .unwrap();
            b_hit
                .push_region(1, "Hit", "HT", None, &[(&isl_hit_x, &isl_y, vec![])])
                .unwrap();
            assert!(
                PreparedRegions::new(b_hit.build()).unwrap().has_overlap(),
                "{ext_label}/{h_label} island crossing hole wall must overlap"
            );
        }
    }

    // 2. [0, 360] Prime-Meridian exterior [350, 10] with holes in [2, 8], [352, 358],
    //    [-8, -2], and [355, 5].
    let pm_ext_x = [350.0, 10.0, 10.0, 350.0];
    let pm_ext_y = [-20.0, -20.0, 20.0, 20.0];
    let pm_holes = [
        HoleCase {
            label: "pm_east_2_8",
            hx: [2.0, 8.0, 8.0, 2.0],
            hy: [-5.0, -5.0, 5.0, 5.0],
            hole_lon: 5.0,
            shell_lon: 355.0,
            width: 6.0,
            isl_in_x: [3.0, 7.0, 7.0, 3.0],
            isl_hit_x: [3.0, 12.0, 12.0, 3.0],
        },
        HoleCase {
            label: "pm_west_352_358",
            hx: [352.0, 358.0, 358.0, 352.0],
            hy: [-5.0, -5.0, 5.0, 5.0],
            hole_lon: 355.0,
            shell_lon: 5.0,
            width: 6.0,
            isl_in_x: [353.0, 357.0, 357.0, 353.0],
            isl_hit_x: [348.0, 357.0, 357.0, 348.0],
        },
        HoleCase {
            label: "pm_neg_8_2",
            hx: [-8.0, -2.0, -2.0, -8.0],
            hy: [-5.0, -5.0, 5.0, 5.0],
            hole_lon: -5.0,
            shell_lon: 5.0,
            width: 6.0,
            isl_in_x: [-7.0, -3.0, -3.0, -7.0],
            isl_hit_x: [-12.0, -3.0, -3.0, -12.0],
        },
        HoleCase {
            label: "pm_seam_355_5",
            hx: [355.0, 5.0, 5.0, 355.0],
            hy: [-5.0, -5.0, 5.0, 5.0],
            hole_lon: 0.0,
            shell_lon: 352.0,
            width: 10.0,
            isl_in_x: [357.0, 3.0, 3.0, 357.0],
            isl_hit_x: [352.0, 3.0, 3.0, 352.0],
        },
    ];

    for case in &pm_holes {
        let h_label = case.label;
        let hx = case.hx;
        let hy = case.hy;
        let hole_lon = case.hole_lon;
        let shell_lon = case.shell_lon;
        let _ = case.width;
        let isl_in_x = case.isl_in_x;
        let isl_hit_x = case.isl_hit_x;
        let mut b = RegionArenaBuilder::new();
        b.push_region(
            0,
            "PMDonut",
            "PM",
            None,
            &[(&pm_ext_x, &pm_ext_y, vec![(&hx, &hy)])],
        )
        .unwrap();
        let reg = PreparedRegions::new(b.build()).unwrap();
        let rbs = reg.spatial_index().region_bboxes(reg.arena());
        assert!(
            ((rbs[0].max_lon - rbs[0].min_lon) - 20.0).abs() < 1e-9
                && rbs[0].min_lon >= -360.0
                && rbs[0].max_lon <= 360.0,
            "{h_label} region_bbox invalid: {:?}",
            rbs[0]
        );
        let m = reg
            .mask_rectilinear_i32(&[hole_lon, shell_lon], &[0.0], opts)
            .unwrap();
        assert_eq!(m, vec![-1, 0], "{h_label} mask");

        let isl_y = [-3.0, -3.0, 3.0, 3.0];
        let mut b_in = RegionArenaBuilder::new();
        b_in.push_region(
            0,
            "PMDonut",
            "PM",
            None,
            &[(&pm_ext_x, &pm_ext_y, vec![(&hx, &hy)])],
        )
        .unwrap();
        b_in.push_region(1, "In", "IN", None, &[(&isl_in_x, &isl_y, vec![])])
            .unwrap();
        assert!(
            !PreparedRegions::new(b_in.build()).unwrap().has_overlap(),
            "{h_label} island inside hole must not overlap"
        );

        let mut b_hit = RegionArenaBuilder::new();
        b_hit
            .push_region(
                0,
                "PMDonut",
                "PM",
                None,
                &[(&pm_ext_x, &pm_ext_y, vec![(&hx, &hy)])],
            )
            .unwrap();
        b_hit
            .push_region(1, "Hit", "HT", None, &[(&isl_hit_x, &isl_y, vec![])])
            .unwrap();
        assert!(
            PreparedRegions::new(b_hit.build()).unwrap().has_overlap(),
            "{h_label} island crossing hole wall must overlap"
        );
    }

    // 3. Figure-8 split antimeridian exterior with opposite-branch hole must retain the hole
    //    inside the matching lobe and keep coordinates within [-360°, 360°].
    let fig8_x = [
        180.0, 170.0, 170.0, -170.0, -170.0, 180.0, -170.0, -170.0, 170.0, 170.0,
    ];
    let fig8_y = [0.0, -5.0, -20.0, -20.0, -5.0, 0.0, 5.0, 20.0, 20.0, 5.0];
    let north_hole_x = [-178.0, -178.0, -172.0, -172.0];
    let north_hole_y = [8.0, 16.0, 16.0, 8.0];
    let repaired =
        regionmaskx_core::repair_polygon_part(&fig8_x, &fig8_y, &[(&north_hole_x, &north_hole_y)]);
    assert_eq!(repaired.len(), 2, "figure-8 should split into 2 lobes");
    let total_holes: usize = repaired.iter().map(|p| p.holes.len()).sum();
    assert_eq!(
        total_holes, 1,
        "opposite-branch hole must be assigned to northern lobe"
    );
    for p in &repaired {
        for (hxs, _) in &p.holes {
            assert!(hxs.iter().all(|&x| (-360.0..=360.0).contains(&x)));
        }
    }
    let mut b_fig8 = RegionArenaBuilder::new();
    b_fig8
        .push_region(
            0,
            "Fig8",
            "F8",
            None,
            &[(&fig8_x, &fig8_y, vec![(&north_hole_x, &north_hole_y)])],
        )
        .unwrap();
    let reg_fig8 = PreparedRegions::new(b_fig8.build()).unwrap();
    let m_fig8 = reg_fig8
        .mask_rectilinear_i32(&[-175.0, 175.0], &[-12.0, 12.0], opts)
        .unwrap();
    // lat=-12: both inside southern lobe (0, 0); lat=+12: -175 in hole (-1), 175 in shell (0).
    assert_eq!(m_fig8, vec![0, 0, -1, 0]);
}

fn build_single_region(
    ext_x: &[f64],
    ext_y: &[f64],
    holes: &[(&[f64], &[f64])],
) -> PreparedRegions {
    let mut builder = RegionArenaBuilder::new();
    builder
        .push_region(0, "R0", "R0", None, &[(ext_x, ext_y, holes.to_vec())])
        .unwrap();
    PreparedRegions::new(builder.build()).unwrap()
}

fn meshgrid_flat(lon: &[f64], lat: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut lon2d = Vec::with_capacity(lat.len() * lon.len());
    let mut lat2d = Vec::with_capacity(lat.len() * lon.len());
    for &y in lat {
        for &x in lon {
            lon2d.push(x);
            lat2d.push(y);
        }
    }
    (lon2d, lat2d)
}

#[test]
fn test_artificial_cut_seam_hole_edge_rules_and_active_parity() {
    let south_cap_hole = build_single_region(
        &[-180.0, 180.0, 180.0, -180.0],
        &[-90.0, -90.0, -60.0, -60.0],
        &[(
            &[170.0, -170.0, -170.0, 170.0],
            &[-80.0, -80.0, -70.0, -70.0],
        )],
    );
    let north_cap_hole = build_single_region(
        &[-180.0, 180.0, 180.0, -180.0],
        &[60.0, 60.0, 90.0, 90.0],
        &[(&[170.0, -170.0, -170.0, 170.0], &[70.0, 70.0, 80.0, 80.0])],
    );
    let band_180_hole = build_single_region(
        &[-180.0, 180.0, 180.0, -180.0],
        &[-20.0, -20.0, 20.0, 20.0],
        &[(&[170.0, -170.0, -170.0, 170.0], &[-10.0, -10.0, 10.0, 10.0])],
    );
    let band_360_hole = build_single_region(
        &[0.0, 360.0, 360.0, 0.0],
        &[-20.0, -20.0, 20.0, 20.0],
        &[(&[350.0, 10.0, 10.0, 350.0], &[-10.0, -10.0, 10.0, 10.0])],
    );
    let north_cap_360_hole = build_single_region(
        &[0.0, 360.0, 360.0, 0.0],
        &[60.0, 60.0, 90.0, 90.0],
        &[(&[350.0, 10.0, 10.0, 350.0], &[70.0, 70.0, 80.0, 80.0])],
    );

    let lon_180 = [
        -180.0, -175.0, -170.0, -165.0, 0.0, 165.0, 170.0, 175.0, 180.0,
    ];
    let lon_360_am = [0.0, 165.0, 170.0, 175.0, 180.0, 185.0, 190.0, 195.0, 360.0];
    let lon_180_pm = [-180.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 180.0];
    let lon_360_pm = [0.0, 5.0, 10.0, 15.0, 180.0, 345.0, 350.0, 355.0, 360.0];

    let south_lat = [-90.0, -85.0, -80.0, -75.0, -70.0, -65.0, -60.0];
    let north_lat = [60.0, 65.0, 70.0, 75.0, 80.0, 85.0, 90.0];
    let band_lat = [-20.0, -15.0, -10.0, 0.0, 10.0, 15.0, 20.0];

    struct SeamHoleCase<'a> {
        label: &'a str,
        reg: &'a PreparedRegions,
        lon: &'a [f64],
        lat: &'a [f64],
        hole_mid_row: usize,
        expected_hole_row: [i32; 9],
    }

    let cases = [
        SeamHoleCase {
            label: "south_cap_hole_lon180",
            reg: &south_cap_hole,
            lon: &lon_180,
            lat: &south_lat,
            hole_mid_row: 3, // lat = -75
            expected_hole_row: [-1, -1, 0, 0, 0, 0, 0, -1, -1],
        },
        SeamHoleCase {
            label: "south_cap_hole_lon360",
            reg: &south_cap_hole,
            lon: &lon_360_am,
            lat: &south_lat,
            hole_mid_row: 3, // lat = -75
            expected_hole_row: [0, 0, 0, -1, -1, -1, 0, 0, 0],
        },
        SeamHoleCase {
            label: "north_cap_hole_lon180",
            reg: &north_cap_hole,
            lon: &lon_180,
            lat: &north_lat,
            hole_mid_row: 3, // lat = 75
            expected_hole_row: [-1, -1, 0, 0, 0, 0, 0, -1, -1],
        },
        SeamHoleCase {
            label: "north_cap_hole_lon360",
            reg: &north_cap_hole,
            lon: &lon_360_am,
            lat: &north_lat,
            hole_mid_row: 3, // lat = 75
            expected_hole_row: [0, 0, 0, -1, -1, -1, 0, 0, 0],
        },
        SeamHoleCase {
            label: "band_180_hole_lon180",
            reg: &band_180_hole,
            lon: &lon_180,
            lat: &band_lat,
            hole_mid_row: 3, // lat = 0
            expected_hole_row: [-1, -1, 0, 0, 0, 0, 0, -1, -1],
        },
        SeamHoleCase {
            label: "band_180_hole_lon360",
            reg: &band_180_hole,
            lon: &lon_360_am,
            lat: &band_lat,
            hole_mid_row: 3, // lat = 0
            expected_hole_row: [0, 0, 0, -1, -1, -1, 0, 0, 0],
        },
        SeamHoleCase {
            label: "band_360_hole_lon180",
            reg: &band_360_hole,
            lon: &lon_180_pm,
            lat: &band_lat,
            hole_mid_row: 3, // lat = 0
            expected_hole_row: [0, 0, 0, -1, -1, -1, 0, 0, 0],
        },
        SeamHoleCase {
            label: "band_360_hole_lon360",
            reg: &band_360_hole,
            lon: &lon_360_pm,
            lat: &band_lat,
            hole_mid_row: 3, // lat = 0
            expected_hole_row: [-1, -1, 0, 0, 0, 0, 0, -1, -1],
        },
        SeamHoleCase {
            label: "north_cap_360_hole_lon180",
            reg: &north_cap_360_hole,
            lon: &lon_180_pm,
            lat: &north_lat,
            hole_mid_row: 3, // lat = 75
            expected_hole_row: [0, 0, 0, -1, -1, -1, 0, 0, 0],
        },
        SeamHoleCase {
            label: "north_cap_360_hole_lon360",
            reg: &north_cap_360_hole,
            lon: &lon_360_pm,
            lat: &north_lat,
            hole_mid_row: 3, // lat = 75
            expected_hole_row: [-1, -1, 0, 0, 0, 0, 0, -1, -1],
        },
    ];

    for SeamHoleCase {
        label,
        reg,
        lon,
        lat,
        hole_mid_row,
        expected_hole_row,
    } in cases
    {
        let (lon2d, lat2d) = meshgrid_flat(lon, lat);
        let n_lon = lon.len();
        let n_lat = lat.len();
        for rule in [
            EdgeRule::Regionmask,
            EdgeRule::Inclusive,
            EdgeRule::AllTouched,
        ] {
            let opts = MaskOptions {
                edge_rule: rule,
                ..Default::default()
            };
            let m1d = reg.mask_rectilinear_i32(lon, lat, opts).unwrap();
            let m2d = reg
                .mask_curvilinear_i32(&lon2d, &lat2d, (n_lat, n_lon), opts)
                .unwrap();
            let mun = reg.mask_unstructured_i32(&lon2d, &lat2d, opts).unwrap();
            assert_eq!(m1d, m2d, "{label} {rule:?} 1D vs 2D mismatch");
            assert_eq!(m1d, mun, "{label} {rule:?} 1D vs unstructured mismatch");

            let b3d = reg.mask_rectilinear_3d_bool(lon, lat, opts).unwrap();
            let (active, b3d_act) = reg.mask_rectilinear_3d_bool_active(lon, lat, opts).unwrap();
            assert_eq!(active, vec![0], "{label} {rule:?} active regions");
            assert_eq!(b3d, b3d_act, "{label} {rule:?} 3D vs 3D active mismatch");
            let expected_u8: Vec<u8> = m1d.iter().map(|&v| u8::from(v >= 0)).collect();
            assert_eq!(b3d, expected_u8, "{label} {rule:?} 2D vs 3D mismatch");

            let bp = reg
                .mask_rectilinear_3d_bitpacked(lon, lat, None, opts)
                .unwrap();
            assert_eq!(bp, expected_u8, "{label} {rule:?} bitpacked mismatch");

            let sparse = reg
                .mask_rectilinear_3d_sparse(lon, lat, false, opts)
                .unwrap();
            let mut sparse_dense = vec![0u8; n_lat * n_lon];
            for &idx in &sparse.cell_indices {
                sparse_dense[idx as usize] = 1;
            }
            assert_eq!(
                sparse_dense, expected_u8,
                "{label} {rule:?} sparse mismatch"
            );

            if rule != EdgeRule::Regionmask {
                let row_slice = &m1d[hole_mid_row * n_lon..(hole_mid_row + 1) * n_lon];
                assert_eq!(
                    row_slice, &expected_hole_row,
                    "{label} {rule:?} hole center row mismatch"
                );
                // Real coastlines (first and last lat rows) and hole horizontal walls (rows 2 & 4)
                // must be included across all longitudes under Inclusive and AllTouched.
                for r in [0usize, 2, 4, n_lat - 1] {
                    assert!(
                        m1d[r * n_lon..(r + 1) * n_lon].iter().all(|&v| v == 0),
                        "{label} {rule:?} row {r} (lat={}) must be all 0: {:?}",
                        lat[r],
                        &m1d[r * n_lon..(r + 1) * n_lon]
                    );
                }
            }
        }
    }

    // Grids strictly inside seam-crossing holes across ±180° / 0°/360° must yield empty masks
    // AND empty active_rectilinear_regions under Inclusive and AllTouched.
    let hole_only_cases: [(&str, &PreparedRegions, &[f64], &[f64]); 4] = [
        (
            "south_cap_hole_only",
            &south_cap_hole,
            &[177.0, 180.0, 183.0],
            &[-76.0, -74.0],
        ),
        (
            "north_cap_hole_only",
            &north_cap_hole,
            &[177.0, 180.0, 183.0],
            &[74.0, 76.0],
        ),
        (
            "band_180_hole_only",
            &band_180_hole,
            &[177.0, 180.0, 183.0],
            &[-3.0, 3.0],
        ),
        (
            "band_360_hole_only",
            &band_360_hole,
            &[-3.0, 0.0, 3.0],
            &[-3.0, 3.0],
        ),
    ];
    for (label, reg, lon, lat) in hole_only_cases {
        for rule in [
            EdgeRule::Regionmask,
            EdgeRule::Inclusive,
            EdgeRule::AllTouched,
        ] {
            let opts = MaskOptions {
                edge_rule: rule,
                ..Default::default()
            };
            let active = reg.active_rectilinear_regions(lon, lat, opts).unwrap();
            assert!(
                active.is_empty(),
                "{label} {rule:?} must have no active regions"
            );
            let b3d = reg.mask_rectilinear_3d_bool(lon, lat, opts).unwrap();
            assert!(
                b3d.iter().all(|&v| v == 0),
                "{label} {rule:?} 3D must be all 0"
            );
            let (act_idx, act_buf) = reg.mask_rectilinear_3d_bool_active(lon, lat, opts).unwrap();
            assert!(
                act_idx.is_empty() && act_buf.is_empty(),
                "{label} {rule:?} active 3D"
            );
        }
    }

    // Non-regression 1: standalone unpaired vertical coastline cliff at lon = -180° must remain active.
    let west_cliff_box = build_single_region(
        &[-180.0, -100.0, -100.0, -180.0],
        &[-20.0, -20.0, 20.0, 20.0],
        &[],
    );
    for rule in [EdgeRule::Inclusive, EdgeRule::AllTouched] {
        let opts = MaskOptions {
            edge_rule: rule,
            ..Default::default()
        };
        let m_cliff = west_cliff_box
            .mask_rectilinear_i32(&[-180.0, -150.0, 175.0, 180.0], &[0.0], opts)
            .unwrap();
        assert_eq!(m_cliff, vec![0, 0, -1, 0], "unpaired west cliff {rule:?}");
        assert_eq!(
            west_cliff_box
                .active_rectilinear_regions(&[-180.0], &[0.0], opts)
                .unwrap(),
            vec![0]
        );
    }

    // Non-regression 2: partially paired notched full-360° ring with a subdivided opposite seam
    // and a seam-crossing hole in the paired southern half.
    // West side (-180) runs continuously [-20, 20]. East side (+180) is paired on [-20, -10],
    // [-10, 0], and [10, 20], leaving an unpaired real coastline cliff on (0, 10) at lon = ±180.
    let notched_band = build_single_region(
        &[
            -180.0, 0.0, 180.0, 180.0, 180.0, 170.0, 170.0, 180.0, 180.0, 0.0, -180.0,
        ],
        &[
            -20.0, -20.0, -20.0, -10.0, 0.0, 0.0, 10.0, 10.0, 20.0, 20.0, 20.0,
        ],
        &[(&[172.0, -172.0, -172.0, 172.0], &[-16.0, -16.0, -4.0, -4.0])],
    );
    let n_lon = [
        -180.0, -176.0, -172.0, -168.0, 0.0, 166.0, 170.0, 172.0, 176.0, 180.0,
    ];
    let n_lat = [-16.0, -10.0, -4.0, 0.0, 5.0, 10.0];
    let (n_lon2d, n_lat2d) = meshgrid_flat(&n_lon, &n_lat);
    for rule in [EdgeRule::Inclusive, EdgeRule::AllTouched] {
        let opts = MaskOptions {
            edge_rule: rule,
            ..Default::default()
        };
        let m1d = notched_band
            .mask_rectilinear_i32(&n_lon, &n_lat, opts)
            .unwrap();
        let m2d = notched_band
            .mask_curvilinear_i32(&n_lon2d, &n_lat2d, (n_lat.len(), n_lon.len()), opts)
            .unwrap();
        assert_eq!(m1d, m2d, "notched band 1D vs 2D {rule:?}");
        // Row 1 (lat = -10, strictly inside seam-crossing hole in paired [-20, 0] span):
        // ±180 and ±176 are strictly inside hole (-1); ±172 are hole walls (0).
        assert_eq!(
            &m1d[10..20],
            &[-1, -1, 0, 0, 0, 0, 0, 0, -1, -1],
            "notched hole row {rule:?}"
        );
        // Row 4 (lat = 5, strictly inside notch (0, 10)):
        // -180 and +180 lie on the real unpaired west cliff (0); 172 and 176 are inside notch (-1);
        // 170 is the east notch wall (0).
        assert_eq!(
            &m1d[40..50],
            &[0, 0, 0, 0, 0, 0, 0, -1, -1, 0],
            "notched cliff row {rule:?}"
        );
    }
    // Single-cell check right inside the paired hole vs on the unpaired cliff under AllTouched.
    let at_opts = MaskOptions {
        edge_rule: EdgeRule::AllTouched,
        ..Default::default()
    };
    assert!(notched_band
        .active_rectilinear_regions(&[178.0, 180.0, 182.0], &[-12.0, -8.0], at_opts)
        .unwrap()
        .is_empty());
    assert_eq!(
        notched_band
            .active_rectilinear_regions(&[177.0, 179.0, 181.0], &[4.0, 6.0], at_opts)
            .unwrap(),
        vec![0]
    );
}

#[test]
fn test_yslab_fractional_parity_and_reduction_plan_high_vertex() {
    let make_circle = |cx: f64, cy: f64, r: f64, n: usize, cw: bool| -> (Vec<f64>, Vec<f64>) {
        let mut xs = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        for i in 0..n {
            let frac = (i as f64) / (n as f64);
            let theta = if cw {
                -2.0 * PI * frac
            } else {
                2.0 * PI * frac
            };
            xs.push(cx + r * theta.cos());
            ys.push(cy + r * theta.sin());
        }
        (xs, ys)
    };

    // Small box (slab_count == 0) + high-vertex CCW ring with CW hole + high-vertex CW ring
    // + antimeridian ring + polar cap.
    let mut builder = RegionArenaBuilder::new();
    let box_x = [0.0, 10.0, 10.0, 0.0];
    let box_y = [0.0, 0.0, 10.0, 10.0];
    builder
        .push_region(0, "SmallBox", "SB", None, &[(&box_x, &box_y, vec![])])
        .unwrap();

    let (c1_x, c1_y) = make_circle(30.0, 20.0, 12.0, 256, false);
    let (h1_x, h1_y) = make_circle(30.0, 20.0, 5.0, 128, true);
    builder
        .push_region(
            1,
            "AnnulusCCW",
            "AC",
            None,
            &[(&c1_x, &c1_y, vec![(&h1_x[..], &h1_y[..])])],
        )
        .unwrap();

    let (c2_x, c2_y) = make_circle(-40.0, -15.0, 10.0, 256, true);
    builder
        .push_region(2, "DiskCW", "DC", None, &[(&c2_x, &c2_y, vec![])])
        .unwrap();

    let (c3_x, c3_y) = make_circle(178.0, 5.0, 8.0, 192, false);
    let c3_x_wrap: Vec<f64> = c3_x
        .iter()
        .map(|&x| if x > 180.0 { x - 360.0 } else { x })
        .collect();
    builder
        .push_region(
            3,
            "Antimeridian",
            "AM",
            None,
            &[(&c3_x_wrap, &c3_y, vec![])],
        )
        .unwrap();

    let regions = PreparedRegions::new(builder.build()).unwrap();
    let spatial = regions.spatial_index();
    let parts = spatial.parts();

    // Verify slab_range_for_lat_band contract.
    assert_eq!(spatial.slab_range_for_lat_band(&parts[0], 0.0, 10.0), None);
    let r1 = spatial
        .slab_range_for_lat_band(&parts[1], 15.0, 25.0)
        .expect("high-vertex part must have Y-slabs");
    assert!(*r1.start() <= *r1.end());
    assert!(*r1.end() < parts[1].slab_count as usize);
    // Clamping and reversed argument order.
    let r_clamped = spatial
        .slab_range_for_lat_band(&parts[1], 90.0, -90.0)
        .unwrap();
    assert_eq!(r_clamped, 0..=((parts[1].slab_count - 1) as usize));

    let lon: Vec<f64> = (0..180).map(|i| -179.0 + (i as f64) * 2.0).collect();
    let lat: Vec<f64> = (0..90).map(|j| -89.0 + (j as f64) * 2.0).collect();
    let cell_w = 2.0;
    let cell_h = 2.0;

    for area_mode in [AreaMode::Planar, AreaMode::Spherical] {
        let opts = MaskOptions {
            area_mode,
            wrap_lon: true,
            ..Default::default()
        };
        let frac64 = regions
            .mask_rectilinear_3d_frac_f64(&lon, &lat, opts)
            .unwrap();
        let frac32 = regions.mask_rectilinear_3d_frac(&lon, &lat, opts).unwrap();
        let sparse = regionmaskx_core::fractional::mask_rectilinear_3d_sparse_frac(
            &regions, &lon, &lat, opts,
        )
        .unwrap();

        let plane = lat.len() * lon.len();
        // Verify exact f32 vs f64 parity.
        for (&v64, &v32) in frac64.iter().zip(frac32.iter()) {
            assert!((v64 - (v32 as f64)).abs() <= 1e-6);
        }

        // Verify planar area conservation for the annulus (region 1) and CW disk (region 2).
        if area_mode == AreaMode::Planar {
            let sum_annulus: f64 = frac64[plane..2 * plane].iter().sum::<f64>() * cell_w * cell_h;
            let expected_annulus =
                ring_signed_area(&c1_x, &c1_y).abs() - ring_signed_area(&h1_x, &h1_y).abs();
            assert!(
                (sum_annulus - expected_annulus).abs() <= 1e-9,
                "planar annulus area mismatch: got={sum_annulus}, expected={expected_annulus}"
            );

            let sum_disk: f64 = frac64[2 * plane..3 * plane].iter().sum::<f64>() * cell_w * cell_h;
            let expected_disk = ring_signed_area(&c2_x, &c2_y).abs();
            assert!(
                (sum_disk - expected_disk).abs() <= 1e-9,
                "planar CW disk area mismatch: got={sum_disk}, expected={expected_disk}"
            );

            let sum_anti: f64 = frac64[3 * plane..4 * plane].iter().sum::<f64>() * cell_w * cell_h;
            let expected_anti = ring_signed_area(&c3_x, &c3_y).abs();
            assert!(
                (sum_anti - expected_anti).abs() <= 1e-9,
                "planar antimeridian area mismatch: got={sum_anti}, expected={expected_anti}"
            );
        } else {
            // Spherical area conservation via exact spherical cell areas.
            let mut sph_annulus = 0.0_f64;
            let deg2rad = PI / 180.0;
            for (r, &y) in lat.iter().enumerate() {
                let s0 = ((y - 1.0).clamp(-90.0, 90.0) * deg2rad).sin();
                let s1 = ((y + 1.0).clamp(-90.0, 90.0) * deg2rad).sin();
                let ca = (cell_w * deg2rad) * (s1 - s0);
                for c in 0..lon.len() {
                    sph_annulus += frac64[plane + r * lon.len() + c] * ca;
                }
            }
            let expected_sph = ring_spherical_signed_area(&c1_x, &c1_y).abs()
                - ring_spherical_signed_area(&h1_x, &h1_y).abs();
            assert!(
                (sph_annulus - expected_sph).abs() <= 1e-10,
                "spherical annulus area mismatch: got={sph_annulus}, expected={expected_sph}"
            );
        }

        // Verify ReductionPlan::build_rectilinear_with_bounds matches sparse fractional weights.
        let plan = ReductionPlan::build_rectilinear_with_bounds(
            &regions, &lon, &lat, None, None, None, true, false, opts,
        )
        .unwrap();
        let data: Vec<f64> = (0..plane).map(|i| ((i % 97) as f64) * 0.25 + 1.0).collect();
        let reduced_plan = plan
            .reduce_f64(&data, 1, ReductionKind::Mean, false)
            .unwrap();
        let reduced_sparse = ReductionPlan::from_sparse_mask(&sparse, Some(&lat), None, false)
            .unwrap()
            .reduce_f64(&data, 1, ReductionKind::Mean, false)
            .unwrap();
        for (reg_idx, (&a, &b)) in reduced_plan.iter().zip(reduced_sparse.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1e-12,
                "reg={reg_idx} plan={a} vs sparse={b}"
            );
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for cell in 0..plane {
                let w = frac64[reg_idx * plane + cell];
                if w > 0.0 {
                    num += w * data[cell];
                    den += w;
                }
            }
            let expected = num / den;
            assert!(
                (a - expected).abs() <= 1e-6,
                "reg={reg_idx} plan={a} vs dense_frac64={expected}"
            );
        }
    }
}

#[test]
fn test_parallel_spatial_index_build_matches_serial_bit_for_bit() {
    use regionmaskx_core::spatial::RegionSpatialIndex;

    let mut builder = RegionArenaBuilder::new();
    let mut reg_num = 0i32;

    // 1. Simple axis-aligned rectangles (slab_count == 0, is_simple_rect == true).
    for i in 0..8 {
        let x0 = -170.0 + (i as f64) * 10.0;
        let xs = [x0, x0 + 6.0, x0 + 6.0, x0];
        let ys = [-60.0, -60.0, -54.0, -54.0];
        builder
            .push_region(
                reg_num,
                format!("Rect_{i}"),
                format!("R{i}"),
                None,
                &[(&xs, &ys, vec![])],
            )
            .unwrap();
        reg_num += 1;
    }

    // 2. High-vertex wavy polygons with holes (triggering Y-slabs and exceeding parallel threshold).
    let n_wavy = 72usize;
    let verts_per_ring = 160usize;
    for i in 0..n_wavy {
        let row = i / 12;
        let col = i % 12;
        let cx = -150.0 + (col as f64) * 26.0;
        let cy = -40.0 + (row as f64) * 16.0;
        let rx = 9.0;
        let ry = 5.5;
        let mut xs = Vec::with_capacity(verts_per_ring + 1);
        let mut ys = Vec::with_capacity(verts_per_ring + 1);
        for k in 0..verts_per_ring {
            let ang = 2.0 * PI * (k as f64) / (verts_per_ring as f64);
            let wobble = 1.0 + 0.12 * (5.0 * ang).sin();
            xs.push(cx + rx * wobble * ang.cos());
            ys.push(cy + ry * wobble * ang.sin());
        }
        xs.push(xs[0]);
        ys.push(ys[0]);

        // Add a hole to every third wavy polygon.
        let mut hole_xs = Vec::new();
        let mut hole_ys = Vec::new();
        let holes: Vec<(&[f64], &[f64])> = if i % 3 == 0 {
            for k in (0..24).rev() {
                let ang = 2.0 * PI * (k as f64) / 24.0;
                hole_xs.push(cx + 2.0 * ang.cos());
                hole_ys.push(cy + 1.5 * ang.sin());
            }
            vec![(&hole_xs[..], &hole_ys[..])]
        } else {
            vec![]
        };
        builder
            .push_region(
                reg_num,
                format!("Wavy_{i}"),
                format!("W{i}"),
                None,
                &[(&xs, &ys, holes)],
            )
            .unwrap();
        reg_num += 1;
    }

    // 3. Antimeridian-crossing polygon.
    let am_xs = [172.0, -172.0, -172.0, 172.0];
    let am_ys = [55.0, 55.0, 65.0, 65.0];
    builder
        .push_region(
            reg_num,
            "Antimeridian",
            "AM",
            None,
            &[(&am_xs, &am_ys, vec![])],
        )
        .unwrap();
    reg_num += 1;

    // 4. South polar cap polygon (populates polar_parts).
    let polar_n = 72usize;
    let mut p_xs = Vec::with_capacity(polar_n);
    let mut p_ys = Vec::with_capacity(polar_n);
    for k in 0..polar_n {
        let lon = -180.0 + 360.0 * (k as f64) / (polar_n as f64);
        let lat = -75.0 + 2.0 * (3.0 * lon.to_radians()).sin();
        p_xs.push(lon);
        p_ys.push(lat);
    }
    builder
        .push_region(reg_num, "SouthPole", "SP", None, &[(&p_xs, &p_ys, vec![])])
        .unwrap();

    let arena = builder.build();
    assert!(arena.lons.len() > 8_192);
    assert!(arena.parts.len() > 64);

    let serial = RegionSpatialIndex::build_with_parallel(&arena, false);
    let parallel = RegionSpatialIndex::build_with_parallel(&arena, true);
    let auto_idx = RegionSpatialIndex::build(&arena);

    for (label, candidate) in [("parallel", &parallel), ("auto", &auto_idx)] {
        assert_eq!(
            serial.parts(),
            candidate.parts(),
            "{label}: PreparedPart mismatch"
        );
        assert_eq!(
            serial.rings(),
            candidate.rings(),
            "{label}: PreparedRing mismatch"
        );
        assert_eq!(
            serial.all_edges(),
            candidate.all_edges(),
            "{label}: Edge2D mismatch"
        );
        assert_eq!(
            serial.slab_offsets(),
            candidate.slab_offsets(),
            "{label}: slab_offsets mismatch"
        );
        assert_eq!(
            serial.all_slab_edge_ids(),
            candidate.all_slab_edge_ids(),
            "{label}: slab_edge_ids mismatch"
        );
        assert_eq!(
            serial.polar_part_indices(),
            candidate.polar_part_indices(),
            "{label}: polar_parts mismatch"
        );
        assert_eq!(
            serial.global_bbox(),
            candidate.global_bbox(),
            "{label}: global_bbox mismatch"
        );
        for (r_s, r_p) in serial.rings().iter().zip(candidate.rings().iter()) {
            assert_eq!(
                serial.ring_clip_coords(r_s),
                candidate.ring_clip_coords(r_p),
                "{label}: ring_clip_coords mismatch"
            );
        }
    }

    assert!(
        !serial.slab_offsets().is_empty(),
        "expected Y-slabs to be built"
    );
    assert!(
        !serial.polar_part_indices().is_empty(),
        "expected polar parts"
    );

    // Verify masking outputs match between PreparedRegions built via default (parallel) and
    // per-part point queries on the serial index.
    let prepared = PreparedRegions::new(arena.clone()).unwrap();
    let grid_lon: Vec<f64> = (-179..=179).step_by(3).map(f64::from).collect();
    let grid_lat: Vec<f64> = (-85..=85).step_by(3).map(f64::from).collect();
    let opts = MaskOptions::default();
    let mask_par = prepared
        .mask_rectilinear_i32(&grid_lon, &grid_lat, opts)
        .unwrap();
    let mask_ser = prepared
        .mask_rectilinear_i32(
            &grid_lon,
            &grid_lat,
            MaskOptions {
                parallel: false,
                ..opts
            },
        )
        .unwrap();
    assert_eq!(mask_par, mask_ser);
    assert!(
        mask_par.iter().any(|&v| v >= 0),
        "expected non-empty mask hits"
    );
}

#[test]
fn test_polar_cap_seam_crossing_holes_exact_zero_and_parity() {
    let south_ext_x = [-180.0, 180.0, 180.0, -180.0];
    let south_ext_y = [-90.0, -90.0, -60.0, -60.0];
    let south_hole_x = [170.0, -170.0, -170.0, 170.0];
    let south_hole_y = [-80.0, -80.0, -70.0, -70.0];

    let north_ext_x = [-180.0, 180.0, 180.0, -180.0];
    let north_ext_y = [60.0, 60.0, 90.0, 90.0];
    let north_hole_x = [170.0, -170.0, -170.0, 170.0];
    let north_hole_y = [70.0, 70.0, 80.0, 80.0];

    let south360_ext_x = [0.0, 360.0, 360.0, 0.0];
    let south360_hole_x = [350.0, 10.0, 10.0, 350.0];

    let cases = [
        (
            "south_180_west",
            &south_ext_x[..],
            &south_ext_y[..],
            &south_hole_x[..],
            &south_hole_y[..],
            vec![-179.0, -177.0, -175.0, -173.0],
            vec![-76.0, -74.0],
        ),
        (
            "south_180_east",
            &south_ext_x[..],
            &south_ext_y[..],
            &south_hole_x[..],
            &south_hole_y[..],
            vec![173.0, 175.0, 177.0, 179.0],
            vec![-76.0, -74.0],
        ),
        (
            "north_180_west",
            &north_ext_x[..],
            &north_ext_y[..],
            &north_hole_x[..],
            &north_hole_y[..],
            vec![-179.0, -177.0, -175.0, -173.0],
            vec![74.0, 76.0],
        ),
        (
            "north_180_east",
            &north_ext_x[..],
            &north_ext_y[..],
            &north_hole_x[..],
            &north_hole_y[..],
            vec![173.0, 175.0, 177.0, 179.0],
            vec![74.0, 76.0],
        ),
        (
            "south_360_east",
            &south360_ext_x[..],
            &south_ext_y[..],
            &south360_hole_x[..],
            &south_hole_y[..],
            vec![1.0, 3.0, 5.0, 7.0],
            vec![-76.0, -74.0],
        ),
        (
            "south_360_west",
            &south360_ext_x[..],
            &south_ext_y[..],
            &south360_hole_x[..],
            &south_hole_y[..],
            vec![353.0, 355.0, 357.0, 359.0],
            vec![-76.0, -74.0],
        ),
    ];

    for (label, ex, ey, hx, hy, lon, lat) in cases {
        let mut builder = RegionArenaBuilder::new();
        builder
            .push_region(0, label, label, None, &[(ex, ey, vec![(hx, hy)])])
            .unwrap();
        let regions = PreparedRegions::new(builder.build()).unwrap();
        let part = &regions.spatial_index().parts()[0];
        assert_ne!(part.pole_mode, PoleMode::None, "{label}: expected polar");
        assert!(
            part.has_seam_crossing_hole,
            "{label}: expected has_seam_crossing_hole=true"
        );

        let opts = MaskOptions {
            wrap_lon: true,
            ..Default::default()
        };
        let frac = regions
            .mask_rectilinear_3d_frac_f64(&lon, &lat, opts)
            .unwrap();
        for (i, &v) in frac.iter().enumerate() {
            assert_eq!(v, 0.0, "{label}: cell {i} inside hole got frac={v}");
        }
    }
}

#[test]
fn test_polygonize_rtree_nested_rings_and_concave_touching_bboxes() {
    // Grid: 24 rows x 40 cols, all exteriors belong to label 1 (> 16 exteriors to trigger R-tree).
    // 1) Nested rings (rows 1..14, cols 1..14):
    //    - Outer continent (13x13) with an 11x11 lake hole (rows 2..13, cols 2..13)
    //    - Inner island inside the lake (7x7: rows 4..11, cols 4..11)
    //      with a 3x3 pond hole (rows 6..9, cols 6..9)
    //    - Tiny 1x1 islet inside the pond at (7, 7)
    // 2) Concave U-shaped exterior whose AABB encloses a hole belonging to a LARGER exterior:
    //    - U-shaped island (smaller area, rows 1..7, cols 16..25):
    //      bottom bar at row 1 (cols 16..25), left wall at col 16 (rows 1..7),
    //      right wall at col 24 (rows 1..7). AABB is x in [16, 25], y in [1, 7], area = 19.
    //    - Larger peninsula continent (rows 3..13, cols 18..23 connected to rows 8..13, cols 16..25)
    //      extending into the U-shape's bay, with a 1x1 hole at (5, 20) strictly inside the
    //      U-shape's AABB! Because the U-shape has smaller area, the R-tree returns both and
    //      tests the U-shape first; point_in_ring must reject it and assign the hole to the
    //      larger peninsula continent.
    // 3) 20 extra 1x1 islands in rows 16..23 so total exteriors = 3 + 2 + 20 = 25 > 16.
    let n_lat = 24usize;
    let n_lon = 40usize;
    let mut mask = vec![-1_i32; n_lat * n_lon];

    // 1) Nested continent -> lake -> island -> pond -> islet
    for r in 1..14 {
        for c in 1..14 {
            mask[r * n_lon + c] = 1;
        }
    }
    for r in 2..13 {
        for c in 2..13 {
            mask[r * n_lon + c] = -1;
        }
    }
    for r in 4..11 {
        for c in 4..11 {
            mask[r * n_lon + c] = 1;
        }
    }
    for r in 6..9 {
        for c in 6..9 {
            mask[r * n_lon + c] = -1;
        }
    }
    mask[7 * n_lon + 7] = 1;

    // 2a) Concave U-shaped island (area = 9 + 5 + 5 = 19 cells)
    for c in 16..25 {
        mask[1 * n_lon + c] = 1;
    }
    for r in 2..7 {
        mask[r * n_lon + 16] = 1;
        mask[r * n_lon + 24] = 1;
    }

    // 2b) Larger peninsula continent (area > 19) dipping into the U-shape's bay, with hole at (5, 20)
    for r in 8..14 {
        for c in 16..26 {
            mask[r * n_lon + c] = 1;
        }
    }
    for r in 3..8 {
        for c in 18..23 {
            mask[r * n_lon + c] = 1;
        }
    }
    mask[5 * n_lon + 20] = -1;

    // 3) 20 extra isolated 1x1 islands (2 rows x 10 cols, spaced by 2 cells)
    for i in 0..20 {
        let r = 16 + (i / 10) * 3;
        let c = 1 + (i % 10) * 3;
        mask[r * n_lon + c] = 1;
    }

    let lon: Vec<f64> = (0..n_lon).map(|c| c as f64 + 0.5).collect();
    let lat: Vec<f64> = (0..n_lat).map(|r| r as f64 + 0.5).collect();
    let lon_edges = infer_cell_edges(&lon, None).unwrap();
    let lat_edges = infer_cell_edges(&lat, None).unwrap();

    let (labels, arena) =
        polygonize_2d_mask_to_arena(&mask, (n_lat, n_lon), &lon_edges, &lat_edges, -1, None)
            .unwrap();
    assert_eq!(labels, vec![1]);
    // 25 exteriors total: 20 tiny islands + 1 islet + 1 U-shape + 1 inner island + 1 peninsula + 1 outer continent
    assert_eq!(arena.parts.len(), 25);
    // 3 holes total: outer lake (on outer continent), inner pond (on inner island), bay hole (on peninsula)
    assert_eq!(arena.rings.len(), 28);

    // Check per-part hole counts: exactly 3 parts have 1 hole each, and 22 parts have 0 holes.
    let mut hole_counts: Vec<u32> = arena
        .parts
        .iter()
        .map(|p| p.ring_count.saturating_sub(1))
        .collect();
    hole_counts.sort_unstable();
    let mut expected_holes = vec![0u32; 22];
    expected_holes.extend([1u32, 1, 1]);
    assert_eq!(hole_counts, expected_holes);

    // Roundtrip rasterization must reproduce the original mask cell-for-cell.
    let prepared = PreparedRegions::new(arena).unwrap();
    let remask = prepared
        .mask_rectilinear_i32(&lon, &lat, MaskOptions::default())
        .unwrap();
    let expected_mapped: Vec<i32> = mask.iter().map(|&v| if v == -1 { -1 } else { 0 }).collect();
    assert_eq!(remask, expected_mapped);

    // Optional simplification path also succeeds and preserves valid hole assignments.
    let (labels_simp, simp_arena) = polygonize_2d_mask_to_arena(
        &mask,
        (n_lat, n_lon),
        &lon_edges,
        &lat_edges,
        -1,
        Some(0.05),
    )
    .unwrap();
    assert_eq!(labels_simp, vec![1]);
    assert_eq!(simp_arena.parts.len(), 25);
    assert_eq!(simp_arena.rings.len(), 28);
}

#[test]
fn test_polygonize_zero_holes_small_and_large() {
    for &n_islands in &[5usize, 25usize] {
        let n_lat = 4usize;
        let n_lon = n_islands * 2 + 1;
        let mut mask = vec![-1_i32; n_lat * n_lon];
        for i in 0..n_islands {
            mask[1 * n_lon + (i * 2 + 1)] = 7;
        }
        let lon: Vec<f64> = (0..n_lon).map(|c| c as f64 + 0.5).collect();
        let lat: Vec<f64> = (0..n_lat).map(|r| r as f64 + 0.5).collect();
        let lon_edges = infer_cell_edges(&lon, None).unwrap();
        let lat_edges = infer_cell_edges(&lat, None).unwrap();

        let (labels, arena) =
            polygonize_2d_mask_to_arena(&mask, (n_lat, n_lon), &lon_edges, &lat_edges, -1, None)
                .unwrap();
        assert_eq!(labels, vec![7]);
        assert_eq!(arena.parts.len(), n_islands);
        assert_eq!(arena.rings.len(), n_islands);

        let prepared = PreparedRegions::new(arena).unwrap();
        let remask = prepared
            .mask_rectilinear_i32(&lon, &lat, MaskOptions::default())
            .unwrap();
        let expected_mapped: Vec<i32> =
            mask.iter().map(|&v| if v == -1 { -1 } else { 0 }).collect();
        assert_eq!(remask, expected_mapped);
    }
}

#[test]
fn test_polygonize_hole_matching_scaling_no_quadratic_regression() {
    fn build_mask(
        n_islands: usize,
        n_lakes: usize,
    ) -> (Vec<i32>, (usize, usize), Vec<(f64, f64)>, Vec<(f64, f64)>) {
        let cols_per_row = 50usize;
        let island_rows = n_islands.div_ceil(cols_per_row);
        let lake_rows = if n_lakes == 0 {
            1
        } else {
            n_lakes.div_ceil(cols_per_row)
        };
        let n_lon = cols_per_row * 5 + 4;
        let island_section_h = island_rows * 5 + 2;
        let continent_section_h = lake_rows * 3 + 4;
        let n_lat = island_section_h + continent_section_h;
        let mut mask = vec![-1_i32; n_lat * n_lon];

        // Jagged 6-cell islands (12 vertices each)
        for i in 0..n_islands {
            let r0 = (i / cols_per_row) * 5 + 1;
            let c0 = (i % cols_per_row) * 5 + 1;
            for (dr, dc) in [(0, 1), (1, 0), (1, 1), (1, 2), (2, 1), (2, 2)] {
                mask[(r0 + dr) * n_lon + (c0 + dc)] = 1;
            }
        }

        // Large continent with n_lakes interior holes
        let cont_r0 = island_section_h + 1;
        for r in cont_r0..(n_lat - 1) {
            for c in 1..(n_lon - 1) {
                mask[r * n_lon + c] = 1;
            }
        }
        for i in 0..n_lakes {
            let r = cont_r0 + 1 + (i / cols_per_row) * 3;
            let c = 2 + (i % cols_per_row) * 3;
            mask[r * n_lon + c] = -1;
        }

        let lon_edges: Vec<(f64, f64)> = (0..n_lon).map(|c| (c as f64, (c + 1) as f64)).collect();
        let lat_edges: Vec<(f64, f64)> = (0..n_lat).map(|r| (r as f64, (r + 1) as f64)).collect();
        (mask, (n_lat, n_lon), lon_edges, lat_edges)
    }

    let n = 1_500usize;
    let (mask_no_lakes, shape0, lon0, lat0) = build_mask(n, 0);
    let (mask_lakes, shape1, lon1, lat1) = build_mask(n, n);

    let t0 = std::time::Instant::now();
    let (labels0, arena0) =
        polygonize_2d_mask_to_arena(&mask_no_lakes, shape0, &lon0, &lat0, -1, None).unwrap();
    let elapsed_no_lakes = t0.elapsed().as_secs_f64();

    let t1 = std::time::Instant::now();
    let (labels1, arena1) =
        polygonize_2d_mask_to_arena(&mask_lakes, shape1, &lon1, &lat1, -1, None).unwrap();
    let elapsed_with_lakes = t1.elapsed().as_secs_f64();

    assert_eq!(labels0, vec![1]);
    assert_eq!(arena0.parts.len(), n + 1);
    assert_eq!(arena0.rings.len(), n + 1);

    assert_eq!(labels1, vec![1]);
    assert_eq!(arena1.parts.len(), n + 1);
    assert_eq!(arena1.rings.len(), n + 1 + n);

    // Every lake must be assigned to the single largest (continent) part.
    let continent_holes = arena1
        .parts
        .last()
        .map(|p| p.ring_count.saturating_sub(1))
        .unwrap_or(0);
    assert_eq!(continent_holes as usize, n);
    for p in &arena1.parts[..n] {
        assert_eq!(p.ring_count, 1);
    }

    // With R-tree hole matching, adding n lakes increases runtime by ~1.5x (tracing + indexing),
    // whereas unindexed quadratic hole matching takes > 4x-6x.
    let ratio = elapsed_with_lakes / elapsed_no_lakes.max(1e-6);
    assert!(
        ratio < 3.5,
        "hole matching regressed toward quadratic scaling: no_lakes={elapsed_no_lakes:.4}s, with_lakes={elapsed_with_lakes:.4}s, ratio={ratio:.2}x"
    );
}
