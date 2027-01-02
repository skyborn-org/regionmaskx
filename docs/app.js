/* ==========================================================================
   regionmaskx Docs — Theme Switcher, Bilingual EN/中文, Interactive Catalog,
   Benchmark Explorer, 6-Tab Code Switcher, Video Modal & Scroll Ruler
   Apache-2.0
   ========================================================================== */

(function () {
  'use strict';

  var SECTIONS = [
    { id: 'regionmaskx', en: 'REGIONMASKX', zh: 'REGIONMASKX' },
    { id: 'highlights', en: 'HIGHLIGHTS', zh: '核心特性' },
    { id: 'architecture', en: 'ARCHITECTURE', zh: '架构与数据集' },
    { id: 'benchmarks', en: 'BENCHMARKS', zh: '性能基准' },
    { id: 'code', en: 'CODE', zh: '代码示例' },
    { id: 'reference', en: 'API & INSTALL', zh: '接口与安装' }
  ];

  var DATASETS = [
    { id: 'giorgi', regions: 21, cat: 'climate', catLabel: 'Climate', isNew: false, descEn: 'Giorgi & Francisco (2000) classic climate subcontinental regions', descZh: 'Giorgi & Francisco (2000) 经典气候分区' },
    { id: 'srex', regions: 26, cat: 'climate', catLabel: 'Climate', isNew: false, descEn: 'IPCC SREX (Seneviratne et al., 2012) extreme event regions', descZh: 'IPCC SREX (2012) 极端气候分区' },
    { id: 'prudence', regions: 8, cat: 'climate', catLabel: 'Climate', isNew: false, descEn: 'PRUDENCE European regional climate boxes (overlap=True)', descZh: 'PRUDENCE 欧洲区域气候区划（允许重叠）' },
    { id: 'climate_indices', regions: 11, cat: 'climate', catLabel: 'Oscillations', isNew: true, descEn: 'NOAA/WMO climate indices: Nino 1+2, 3, 3.4, 4, IOD W/E, TNA, TSA, AMO, PDO, WP', descZh: 'NOAA/WMO 气候指数：Nino 1+2/3/3.4/4、IOD W/E、TNA、TSA、AMO、PDO、WP' },
    { id: 'continents', regions: 7, cat: 'climate', catLabel: 'Continents', isNew: true, descEn: '7 continents (AF, AN, AS, EU, NA, OC, SA) from Public Domain NE 110m', descZh: '七大洲标准分区（AF, AN, AS, EU, NA, OC, SA）' },
    { id: 'htap', regions: 15, cat: 'climate', catLabel: 'Atmospheric', isNew: true, descEn: 'HTAP Tier-1 receptor regions (NAM, EUR, SAS, EAS, SEA, PAN, NAF, SAF, MDE, CAS, RBU, SAM, MCA, ARC, ANT)', descZh: 'HTAP Tier-1 大气传输受体分区（15 个全球分区）' },
    { id: 'ar6.all', regions: 58, cat: 'climate', catLabel: 'IPCC AR6', isNew: false, descEn: 'IPCC WGI AR6 v4 reference regions (all land + ocean)', descZh: 'IPCC WGI AR6 v4 全部参考分区（陆地 + 海洋）' },
    { id: 'ar6.land', regions: 46, cat: 'climate', catLabel: 'IPCC AR6', isNew: false, descEn: 'IPCC WGI AR6 v4 land reference regions (preserving 0..57 numbering)', descZh: 'IPCC WGI AR6 v4 陆地分区（保留 0..57 原始编号）' },
    { id: 'ar6.ocean', regions: 15, cat: 'climate', catLabel: 'IPCC AR6', isNew: false, descEn: 'IPCC WGI AR6 v4 ocean reference regions', descZh: 'IPCC WGI AR6 v4 海洋分区' },
    { id: 'natural_earth_v5_1_2.countries_110', regions: 177, cat: 'ne512', catLabel: 'NE 5.1.2', isNew: false, descEn: 'Natural Earth v5.1.2 110m countries (NAME, POSTAL, ISO_A3)', descZh: 'Natural Earth v5.1.2 110m 国家边界（含 ISO_A3）' },
    { id: 'natural_earth_v5_1_2.land_110', regions: 1, cat: 'ne512', catLabel: 'NE 5.1.2', isNew: false, descEn: 'Natural Earth v5.1.2 110m combined land mask', descZh: 'Natural Earth v5.1.2 110m 全球陆地掩膜' },
    { id: 'natural_earth_v5_1_2.countries_50', regions: 242, cat: 'ne512', catLabel: 'NE 5.1.2', isNew: false, descEn: 'Natural Earth v5.1.2 50m countries (-90S Antarctica snapped)', descZh: 'Natural Earth v5.1.2 50m 高精度国家边界' },
    { id: 'natural_earth_v5_1_2.land_50', regions: 1, cat: 'ne512', catLabel: 'NE 5.1.2', isNew: false, descEn: 'Natural Earth v5.1.2 50m combined land mask', descZh: 'Natural Earth v5.1.2 50m 高精度陆地掩膜' },
    { id: 'natural_earth_v5_1_2.ocean_basins_50', regions: 117, cat: 'ne512', catLabel: 'NE 5.1.2', isNew: false, descEn: 'Natural Earth v5.1.2 50m marine basins (+180E snapped)', descZh: 'Natural Earth v5.1.2 50m 海盆分区' },
    { id: 'natural_earth_v5_1_2.us_states_50', regions: 51, cat: 'ne512', catLabel: 'NE 5.1.2', isNew: false, descEn: 'Natural Earth v5.1.2 50m US states + DC', descZh: 'Natural Earth v5.1.2 50m 美国州界（含 DC）' },
    { id: 'natural_earth_v5_0_0.countries_110', regions: 177, cat: 'ne500', catLabel: 'NE 5.0.0', isNew: false, descEn: 'Natural Earth v5.0.0 110m countries (legacy parity)', descZh: 'Natural Earth v5.0.0 110m 国家边界（兼容版本）' }
  ];

  var BENCH_MODES = {
    speedup: [
      { name: 'Ensemble AR6 mean (58)', val: '2,070×', pct: 100, sub: '11.06 ms vs 22.91 s · (600, 192, 288) f32' },
      { name: 'Ensemble AR6 std (ddof=1)', val: '1,990×', pct: 96, sub: '23.61 ms vs 46.98 s · max_abs = 4.97e-14' },
      { name: 'Ensemble AR6 quantile (0.9)', val: '269×', pct: 68, sub: '84.07 ms vs 22.65 s · max_abs = 5.68e-14' },
      { name: '0.25° AR6 mask_3D_frac', val: '245×', pct: 64, sub: '0.146 s vs 35.77 s · analytical vs 10×10' },
      { name: '0.1° transposed (lon, lat)', val: '163×', pct: 55, sub: '28.96 ms vs 4.71 s · zero-copy gather' },
      { name: '0.1° countries_50 (242) 2D', val: '56×', pct: 40, sub: '20.4 ms vs 1.15 s · 0 diffs on 6.48M cells' }
    ],
    rss: [
      { name: 'Ensemble AR6 mean RSS', val: '27.2× less', pct: 96, sub: '629.8 MiB vs 17,152.4 MiB (regionmask 0.13.0)' },
      { name: '0.25° AR6 mask_3D_frac RSS', val: '23.0× less', pct: 86, sub: '576.1 MiB vs 13,273.5 MiB (10×10 supersampling)' },
      { name: '0.1° transposed RSS', val: '5.1× less', pct: 44, sub: '462.3 MiB vs 2,370.2 MiB (zero transpose copy)' },
      { name: '0.1° countries_50 2D RSS', val: '2.7× less', pct: 28, sub: '173.1 MiB vs 475.8 MiB (compact int16 mask)' },
      { name: 'Ensemble AR6 std RSS', val: '1.6× less', pct: 20, sub: '599.0 MiB vs 932.3 MiB (fused Welford pass)' },
      { name: 'HEALPix zoom=10 (12.58M)', val: '507 ms / 183 MiB', pct: 18, sub: '0 lon/lat float64 array allocation (~200 MiB saved)' }
    ]
  };

  var CODE_SNIPPETS = {
    migrate: {
      code: [
        'import numpy as np',
        'import regionmaskx as rmx  # drop-in replacement for regionmask',
        '',
        '# Offline RMXR v2 registry (< 0.6 ms cold load, zero pooch/network)',
        'countries = rmx.defined_regions.natural_earth_v5_1_2.countries_110',
        'sub = countries[["China", "India"]]',
        '',
        'lon = np.linspace(-179.5, 179.5, 360)',
        'lat = np.linspace(-89.5, 89.5, 180)',
        '',
        '# Default compact int16 (-1 outside) or string label / float64 NaN parity',
        'mask_i16 = sub.mask(lon, lat)',
        'mask_str = sub.mask(lon, lat, dtype="str", flag="abbrevs")',
        'mask_f64 = sub.mask(lon, lat, dtype="float64")',
        '',
        '# Non-dimension coord indexes for .sel(abbrevs=...) & session defaults',
        'm3d = sub.mask_3D(lon, lat, drop=True, index_coords=True)',
        'rmx.set_options(mask_dtype="float64")'
      ].join('\n'),
      footEn: 'Drop-in import replacement with compact int16 defaults, string label masks (dtype="str"), index_coords=True for xarray .sel(), and global set_options().',
      footZh: '一行替换导入即可迁移：默认紧凑 int16（节省 4× 内存）、支持 dtype="str" 字符串标签掩膜、index_coords=True 与全局 set_options()。'
    },
    zonal: {
      code: [
        'import numpy as np',
        'import regionmaskx as rmx',
        '',
        'ar6 = rmx.defined_regions.ar6.all',
        'lon = np.linspace(-179.375, 179.375, 288)',
        'lat = np.linspace(-89.5, 89.5, 192)',
        'data = np.random.default_rng(0).random((600, 192, 288), dtype=np.float32)',
        '',
        '# Compile reusable ReductionPlan once; run fused GIL-released statistics',
        'plan = ar6.compile_reducer(lon, lat, weights="cos_lat")',
        'ts_mean = plan.mean(data)              # 2,070x faster than .where().mean()',
        'ts_std  = plan.std(data, ddof=1)       # 1,990x faster',
        'ts_p90  = plan.quantile(data, 0.9)     # 269x faster',
        '',
        '# Build a ReductionPlan directly from any existing 2D/3D integer or bool mask',
        'custom_mask = ar6.mask(lon, lat)',
        'from_arr = rmx.ReductionPlan.from_mask_array(custom_mask, lat=lat, weights="cos_lat")',
        'ts_sum = from_arr.sum(data)'
      ].join('\n'),
      footEn: 'Avoids full-tensor .where() copies via ReductionPlan, supports strided (time, lon, lat) views, and converts external masks via ReductionPlan.from_mask_array.',
      footZh: '通过 ReductionPlan 彻底消除 .where() 全张量拷贝，原生支持非连续 (time, lon, lat) 视图，并支持 from_mask_array 直接构建归约计划。'
    },
    dask: {
      code: [
        'import numpy as np',
        'import dask.array as da',
        'import xarray as xr',
        'import regionmaskx as rmx',
        '',
        'ar6 = rmx.defined_regions.ar6.land',
        '',
        '# Lazy Dask DataArray (chunked across time AND spatial lat/lon blocks)',
        'data = da.random.random((600, 192, 288), chunks=(100, 96, 144))',
        'ds_da = xr.DataArray(',
        '    data,',
        '    dims=("time", "lat", "lon"),',
        '    coords={"lat": np.linspace(-89.5, 89.5, 192), "lon": np.linspace(-179.5, 179.5, 288)},',
        ')',
        '',
        '# Streams lazily via dask.array.blockwise without eager .compute()',
        'lazy_mean = ar6.regional_mean(ds_da, weights="area")',
        'lazy_sum  = ar6.regional_sum(ds_da, weights="cos_lat")',
        'result = lazy_mean.compute()'
      ].join('\n'),
      footEn: 'Two-stage lazy dask.array.blockwise execution keeps both data and Dask-backed weights deferred until .compute(), supporting rectilinear, curvilinear, and unstructured chunks.',
      footZh: '两阶段惰性 dask.array.blockwise 流式计算，数据与 Dask 权重均保持惰性图结构直至 .compute()，支持规则、曲线与非结构网格。'
    },
    healpix: {
      code: [
        'import regionmaskx as rmx',
        '',
        'countries = rmx.defined_regions.natural_earth.countries_110',
        'ar6 = rmx.defined_regions.ar6.all',
        '',
        '# Pure-Rust Gorski (2005) HEALPix nested quadtree: 12.58M cells in 507 ms',
        'hp_mask = countries.mask_healpix(nside=1024, nest=True)',
        '',
        '# Subset by cell_ids (xdggs / regional cutout) or query pixel centers',
        'lon_c, lat_c = rmx.healpix_centers(nside=64, nest=True)',
        'sub_mask = ar6.mask_healpix(nside=64, nest=True, cell_ids=[0, 1024, 4096])',
        '',
        '# 2D curvilinear analytical fractional overlap & ICON/MPAS/UGRID auto-detection',
        'frac_curv = ar6.mask_3D_frac(lon2d, lat2d, lon_b=lon_b, lat_b=lat_b, area_mode="spherical")',
        'icon_mask = ar6.mask(icon_da)  # detects clon/clat (radians) automatically'
      ].join('\n'),
      footEn: 'Zero healpy/C dependencies: hierarchical quadtree pruning skips or fast-fills 4^d subtrees without allocating ~200 MiB full-sky lon/lat coordinate arrays.',
      footZh: '零 healpy/C 依赖：Gorski 四叉树裁剪在 O(1) 内跳过或填充整块子树，无需分配约 200 MiB 全天球 lon/lat 数组，并自动识别 ICON/MPAS/UGRID 弧度坐标。'
    },
    china: {
      code: [
        'import cartopy.crs as ccrs',
        'import matplotlib.pyplot as plt',
        'import regionmaskx as rmx',
        '',
        '# Compile GCJ-02 GeoJSON/Shapefile directly to BLAKE3-verified RMXR v2 bundle',
        'rmx.compile_pack(',
        '    "china_provinces_gcj02.geojson",',
        '    "china_provinces.rmx.zst",',
        '    dataset_id="china.provinces",',
        '    gcj02_to_wgs84=True,',
        '    number_col="adcode",',
        ')',
        'provinces = rmx.Regions.from_pack("china_provinces.rmx.zst", dataset_id="china.provinces")',
        '',
        '# Cartographic plotting strictly separated from WGS-84 numerical masking',
        'fig, ax = plt.subplots(subplot_kw={"projection": ccrs.PlateCarree()})',
        'cf = ax.contourf(lon, lat, field, transform=ccrs.PlateCarree())',
        'rmx.clip_by_region(cf, provinces, transform=ccrs.PlateCarree())',
        'mini = rmx.add_mini_axes(ax)',
        'rmx.add_nine_dash_line(mini, review_number="GS(2024)0000")'
      ].join('\n'),
      footEn: 'Vectorized Rust gcj02_to_wgs84/wgs84_to_gcj02, automatic adcode duplicate disambiguation, and lazy Cartopy helpers keeping numerical areas untouched.',
      footZh: '内置纯 Rust gcj02_to_wgs84 转换与 adcode 重名消歧，数值掩膜与地图制图装饰（南海小图、九段线、区域裁剪）严格解耦。'
    },
    oneregion: {
      code: [
        'import numpy as np',
        'import regionmaskx as rmx',
        '',
        'countries = rmx.defined_regions.natural_earth.countries_110',
        'lon = np.linspace(-179.5, 179.5, 360)',
        'lat = np.linspace(-89.5, 89.5, 180)',
        '',
        '# Single-region _OneRegion supports masking, reductions, and plotting directly',
        'china = countries["China"]',
        'cn_mask = china.mask(lon, lat)',
        'cn_mean = china.regional_mean(data_da, weights="cos_lat")',
        '',
        '# Analytical containment threshold: min_frac=1.0 selects only fully contained cells',
        'strict_mask = countries.mask(lon, lat, min_frac=1.0)',
        'majority_3d = countries.mask_3D(lon, lat, min_frac=0.5, drop=True)',
        '',
        '# Lazy CRS reprojection & spatial grid diffing',
        'projected = countries.to_crs("EPSG:3857")',
        'diff = rmx.compare_regions(rmx.defined_regions.srex, rmx.defined_regions.ar6.land, lon, lat)'
      ].join('\n'),
      footEn: 'Direct _OneRegion methods, analytical min_frac containment filtering, lazy pyproj to_crs(), and compare_regions() IoU diagnostics.',
      footZh: '支持单区域 _OneRegion 直接掩膜与统计、基于解析面积比例的 min_frac 严格包含过滤、to_crs 投影转换与 compare_regions 空间差异对比。'
    }
  };

  var I18N = {
    en: {
      'skip.main': 'Skip to main content',
      'nav.hero': 'REGIONMASKX',
      'nav.highlights': 'HIGHLIGHTS',
      'nav.arch': 'ARCHITECTURE',
      'nav.benchmarks': 'BENCHMARKS',
      'nav.code': 'CODE',
      'nav.ref': 'API & INSTALL',
      'nav.docs': 'DOCS',
      'nav.atlas': 'ATLAS ↗',
      'nav.more': 'MORE',
      'eye.hero': '01 / REGIONMASKX',
      'eye.heroMeta': 'PURE RUST · ZERO GDAL/GEOS · V0.1.1',
      'hero.title': 'Spatial masks, <span class="accent">analytical &amp; fused</span> in pure Rust.',
      'hero.sub': 'Drop-in regionmask replacement for NumPy, xarray, Dask, and HEALPix grids—delivering exact spherical fractional overlap, 16 offline RMXR v2 datasets, and up to 2,070× faster fused zonal stats with zero GDAL or GEOS installs.',
      'hero.ctaInstall': 'PIP INSTALL REGIONMASKX',
      'hero.ctaDocs': 'DOCUMENTATION →',
      'hero.ctaAtlas': 'ATLAS ↗',
      'hero.ctaGithub': 'VIEW ON GITHUB ↗',
      'hero.meta': 'APACHE-2.0 · &lt; 4 MIB WHEEL · MACOS · LINUX · WINDOWS',
      'hero.reelLabel': 'LAUNCH REEL · 1080P60',
      'hero.reelMeta': '22.50 S · SOUND ON VIA CONTROLS',
      'hero.reelCap': 'Natural Earth 110m vector regions, curvilinear tripolar grids, Sutherland–Hodgman 8×8 fractional clipping, Gorski nested HEALPix quadtree (12.58M cells in 507 ms), 16 offline RMXR v2 datasets, and up to 2,070× faster AR6 zonal statistics.',
      'eye.highlights': '02 / HIGHLIGHTS',
      'eye.highlightsMeta': 'ZERO C LIBS · 13.6 MS IMPORT',
      'hl.title': 'Built for <span class="accent">climate scale.</span>',
      'hl.lead': 'Eliminates C geospatial stacks, online pooch downloads, and float64 NaN memory blowups.',
      'hl.c1Title': 'Zero GDAL / GEOS / PROJ',
      'hl.c1Desc': '4-crate pure-Rust wheel (&lt; 4 MiB) with numpy as the only required dependency and strict PEP 562 lazy imports (~13.6 ms cold startup).',
      'hl.c2Title': '16 Offline RMXR v2 Packs',
      'hl.c2Desc': 'Bundles AR6, Giorgi, SREX, PRUDENCE, Natural Earth 110m/50m, climate_indices, continents, and htap with BLAKE3 verification and &lt; 0.6 ms lazy decode.',
      'hl.c3Title': 'Exact Fractional &amp; min_frac',
      'hl.c3Desc': 'Analytical Sutherland–Hodgman clipping in planar and spherical (y = sin lat) modes across float32/float64 (&lt; 1e-14 conservation), curvilinear quads, and min_frac thresholds.',
      'hl.c4Title': 'Fused Zonal Stats &amp; Dask',
      'hl.c4Desc': 'GIL-released regional mean, sum, count, std, var, min, max, and quantile over contiguous or strided (t, lon, lat) arrays, ReductionPlan.from_mask_array, and lazy Dask blockwise streaming.',
      'hl.c5Title': 'Native HEALPix &amp; UGRID',
      'hl.c5Desc': 'Gorski nested quadtree (12.58M zoom=10 cells in 507 ms with zero lon/lat alloc), 8×8 curvilinear fast-fill, N-D swaths, and CF/ICON/MPAS/UGRID auto-detection.',
      'hl.c6Title': 'China Maps, Packs &amp; _OneRegion',
      'hl.c6Desc': 'Pure-Rust .shp/.geojson ingestion, compile_pack with gcj02_to_wgs84, clip_by_region, add_mini_axes, add_nine_dash_line, _OneRegion methods, to_crs, and compare_regions.',
      'eye.arch': '03 / ARCHITECTURE',
      'eye.archMeta': '4 RUST CRATES · RMXR V2 · 16 DATASETS',
      'arch.title': 'Pure-Rust <span class="accent">pipeline.</span>',
      'arch.lead': 'Lazy TOC decoding, spatial R-tree pruning, zero-copy strided gathers, and parallel fused reductions.',
      'cat.all': 'ALL (16)',
      'cat.climate': 'CLIMATE & INDICES (9)',
      'cat.ne512': 'NATURAL EARTH 5.1.2 (6)',
      'cat.ne500': 'NATURAL EARTH 5.0.0 (1)',
      'ctab.id': 'Dataset ID / Attribute',
      'ctab.regions': 'Regions',
      'ctab.cat': 'Category',
      'ctab.desc': 'Coverage & Notes',
      'eye.benchmarks': '04 / BENCHMARKS',
      'eye.benchmarksMeta': '40-CORE X86_64 LINUX · ISOLATED RSS',
      'bench.title': '2,070× faster. <span class="accent">27× less RAM.</span>',
      'bench.lead': 'Verified against regionmask 0.13.0 (xarray 2026.2.0, numpy 2.4.2) in isolated child processes on a 40-core x86_64 Linux server.',
      'bexp.title': 'INTERACTIVE BENCHMARK EXPLORER',
      'bexp.speedup': 'SPEEDUP (×)',
      'bexp.rss': 'PEAK RSS (MIB)',
      'btab.workload': 'Workload',
      'btab.legacy': 'regionmask 0.13.0',
      'btab.rmx': 'regionmaskx',
      'btab.speedup': 'Speedup',
      'btab.rss': 'RSS Saving',
      'eye.code': '05 / CODE',
      'eye.codeMeta': '6 WORKFLOWS · DROP-IN TO HEALPIX',
      'code.title': 'Familiar API, <span class="accent">modern primitives.</span>',
      'code.lead': 'Switch examples below to explore drop-in migration, fused reductions, Dask streaming, HEALPix, China cartography, and _OneRegion.',
      'tab.migrate': 'Drop-in Migration',
      'tab.zonal': 'Fused Stats & from_mask_array',
      'tab.dask': 'Lazy Dask',
      'tab.healpix': 'HEALPix & UGRID',
      'tab.china': 'China Map & compile_pack',
      'tab.oneregion': '_OneRegion & min_frac',
      'btn.copy': 'COPY',
      'btn.copied': 'COPIED',
      'status.copied': 'Copied to clipboard',
      'aria.contrastToggle': 'Toggle high contrast mode',
      'aria.themeToggle': 'Toggle color theme',
      'aria.langSwitch': 'Language switcher',
      'aria.mobileNav': 'Toggle navigation menu',
      'aria.moreNav': 'More navigation links',
      'aria.codeTabs': 'Code examples',
      'aria.catalogFilters': 'Dataset category filter',
      'aria.datasetSearch': 'Filter offline datasets',
      'aria.datasetTable': 'Offline dataset catalog',
      'aria.benchMode': 'Benchmark metric mode',
      'aria.benchTable': 'Benchmark comparison table',
      'aria.installExtras': 'Optional installation commands',
      'aria.sectionShortcuts': 'Section shortcuts',
      'aria.scrollRuler': 'Page scroll ruler',
      'eye.ref': '06 / API & INSTALL',
      'eye.refMeta': '4-CRATE ARCHITECTURE · PYPI · APACHE-2.0',
      'ref.title': 'API &amp; <span class="accent">installation.</span>',
      'ref.lead': 'Self-contained wheels for macOS, Linux, and Windows (Python 3.10–3.15). Only numpy required.',
      'ref.apiHead': 'PUBLIC PYTHON API',
      'ref.rustHead': '4-CRATE PURE-RUST WORKSPACE',
      'get.pkgHead': 'PYTHON PACKAGE',
      'get.resHead': 'RESOURCES & LINKS',
      'get.resDesc': 'Browse source crates, architecture guides, upstream notices, and prebuilt release wheels on GitHub and PyPI.',
      'get.docsBtn': 'DOCUMENTATION →',
      'get.repoBtn': 'GITHUB REPO ↗',
      'foot.copy': 'REGIONMASKX · APACHE-2.0 · SKYBORN-ORG',
      'foot.atlas': 'ATLAS ↗',
      'foot.docs': 'DOCS',
      'foot.issues': 'ISSUES'
    },
    zh: {
      'skip.main': '跳至主要内容',
      'nav.hero': 'REGIONMASKX',
      'nav.highlights': '核心特性',
      'nav.arch': '架构与数据集',
      'nav.benchmarks': '性能基准',
      'nav.code': '代码示例',
      'nav.ref': '接口与安装',
      'nav.docs': '文档',
      'nav.atlas': '架构图谱 ↗',
      'nav.more': '更多',
      'eye.hero': '01 / REGIONMASKX',
      'eye.heroMeta': '纯 RUST 内核 · 零 GDAL/GEOS · V0.1.1',
      'hero.title': '气候空间掩膜，<span class="accent">纯 Rust 解析裁剪</span>。',
      'hero.sub': '面向 NumPy、xarray、Dask 与 HEALPix 的 regionmask 无缝替代品——零 GDAL/GEOS 依赖，内置 16 套 RMXR v2 离线数据集，精确球面面积分数裁剪，融合区域统计提速高达 2,070 倍。',
      'hero.ctaInstall': 'PIP INSTALL REGIONMASKX',
      'hero.ctaDocs': '在线文档 →',
      'hero.ctaAtlas': '架构图谱 ↗',
      'hero.ctaGithub': '访问 GITHUB ↗',
      'hero.meta': 'APACHE-2.0 · &lt; 4 MIB 轮子 · MACOS · LINUX · WINDOWS',
      'hero.reelLabel': '发布宣传片 · 1080P60',
      'hero.reelMeta': '22.50 秒 · 播放器内开启原声',
      'hero.reelCap': 'Natural Earth 110m 矢量分区、曲线三极网格、Sutherland–Hodgman 8×8 解析分数裁剪、Gorski 嵌套 HEALPix 四叉树（1258 万格点仅 507 ms）、16 套 RMXR v2 离线分区及 AR6 融合统计 2,070× 加速。',
      'eye.highlights': '02 / 核心特性',
      'eye.highlightsMeta': '零 C 依赖 · 13.6 MS 冷导入',
      'hl.title': '专为<span class="accent">海量气候网格</span>而生。',
      'hl.lead': '彻底消除 C 地理库编译、pooch 联网失败与 float64 NaN 内存爆炸。',
      'hl.c1Title': '零 GDAL / GEOS / PROJ',
      'hl.c1Desc': '4 个纯 Rust crate 打包为 &lt; 4 MiB 独立轮子，仅依赖 numpy，严格 PEP 562 惰性导入（冷启动约 13.6 ms）。',
      'hl.c2Title': '16 套离线 RMXR v2 数据集',
      'hl.c2Desc': '内嵌 AR6、Giorgi、SREX、PRUDENCE、Natural Earth 110m/50m 与 climate_indices、continents、htap，BLAKE3 校验且单库冷解码 &lt; 0.6 ms。',
      'hl.c3Title': '精确解析分数与 min_frac',
      'hl.c3Desc': '平面与球面 (y = sin lat) 双模式 Sutherland–Hodgman 裁剪（&lt; 1e-14 守恒），支持二维曲线四边形及 min_frac 包含阈值。',
      'hl.c4Title': '融合区域统计与懒惰 Dask',
      'hl.c4Desc': '释放 GIL 并行执行 mean/sum/count/std/var/min/max/quantile，原生跨步读取转置数组，支持 from_mask_array 与 Dask 分块流式计算。',
      'hl.c5Title': '原生 HEALPix 与非结构网格',
      'hl.c5Desc': '纯 Rust Gorski 四叉树（zoom=10 1258 万单元仅 507 ms 且零 lon/lat 分配）、8×8 曲线网格快速填充及 ICON/MPAS/UGRID 自动识别。',
      'hl.c6Title': '中国标准地图制图与 _OneRegion',
      'hl.c6Desc': '纯 Rust 读取 .shp/.geojson、compile_pack（支持 gcj02_to_wgs84）、clip_by_region/九段线、_OneRegion 直接方法、to_crs 与 compare_regions。',
      'eye.arch': '03 / 架构与数据集',
      'eye.archMeta': '4 CRATES · RMXR V2 · 16 套离线库',
      'arch.title': '纯 Rust <span class="accent">流水线。</span>',
      'arch.lead': '惰性 TOC 目录解析、R-tree 空间剪枝、零拷贝跨步聚集与并行融合归约。',
      'cat.all': '全部 (16)',
      'cat.climate': '气候与指数 (9)',
      'cat.ne512': 'NATURAL EARTH 5.1.2 (6)',
      'cat.ne500': 'NATURAL EARTH 5.0.0 (1)',
      'ctab.id': '数据集 ID / 属性',
      'ctab.regions': '区域数',
      'ctab.cat': '分类',
      'ctab.desc': '覆盖范围与说明',
      'eye.benchmarks': '04 / 性能基准',
      'eye.benchmarksMeta': '40 核 X86_64 LINUX · 独立子进程 RSS',
      'bench.title': '最高提速 2,070×，<span class="accent">内存降 27×。</span>',
      'bench.lead': '在 40 核 x86_64 Linux 服务器独立子进程中与 regionmask 0.13.0（xarray 2026.2.0, numpy 2.4.2）实测对比。',
      'bexp.title': '交互式性能基准浏览器',
      'bexp.speedup': '加速比 (×)',
      'bexp.rss': '峰值内存 (MIB)',
      'btab.workload': '测试负载',
      'btab.legacy': 'regionmask 0.13.0',
      'btab.rmx': 'regionmaskx',
      'btab.speedup': '加速比',
      'btab.rss': '内存节省',
      'eye.code': '05 / 代码示例',
      'eye.codeMeta': '6 大场景 · 一行迁移至 HEALPIX',
      'code.title': '熟悉的 API，<span class="accent">现代化的原语。</span>',
      'code.lead': '切换下方标签页，查看无缝迁移、融合统计、Dask 流式、HEALPix、中国地图制图与 _OneRegion。',
      'tab.migrate': '无缝迁移',
      'tab.zonal': '融合统计与 from_mask_array',
      'tab.dask': '惰性 Dask 流式',
      'tab.healpix': 'HEALPix 与非结构网格',
      'tab.china': '中国制图与 compile_pack',
      'tab.oneregion': '_OneRegion 与 min_frac',
      'btn.copy': '复制',
      'btn.copied': '已复制',
      'status.copied': '已复制到剪贴板',
      'aria.contrastToggle': '切换高对比度模式',
      'aria.themeToggle': '切换深浅色主题',
      'aria.langSwitch': '语言切换',
      'aria.mobileNav': '切换导航菜单',
      'aria.moreNav': '更多导航链接',
      'aria.codeTabs': '代码示例',
      'aria.catalogFilters': '数据集分类筛选',
      'aria.datasetSearch': '筛选内置离线数据集',
      'aria.datasetTable': '内置离线数据集目录',
      'aria.benchMode': '基准指标模式',
      'aria.benchTable': '性能基准对比表',
      'aria.installExtras': '可选依赖安装命令',
      'aria.sectionShortcuts': '章节快捷导航',
      'aria.scrollRuler': '页面滚动标尺',
      'eye.ref': '06 / 接口与安装',
      'eye.refMeta': '4-CRATE 架构 · PYPI · APACHE-2.0',
      'ref.title': 'API 概览与 <span class="accent">安装。</span>',
      'ref.lead': '提供 macOS、Linux 与 Windows（Python 3.10–3.15）预编译轮子，核心仅需 numpy。',
      'ref.apiHead': 'PYTHON 公共接口',
      'ref.rustHead': '4-CRATE 纯 RUST 工作区',
      'get.pkgHead': 'PYTHON 安装包',
      'get.resHead': '文档与资源链接',
      'get.resDesc': '前往 PyPI 与 GitHub 查阅源码架构、许可证声明与预编译发行版。',
      'get.docsBtn': '在线文档 →',
      'get.repoBtn': 'GITHUB 仓库 ↗',
      'foot.copy': 'REGIONMASKX · APACHE-2.0 · SKYBORN-ORG',
      'foot.atlas': '架构图谱 ↗',
      'foot.docs': '在线文档',
      'foot.issues': '问题反馈'
    }
  };

  function getSavedLang() {
    try {
      var saved = localStorage.getItem('regionmaskx-lang');
      return saved === 'zh' ? 'zh' : 'en';
    } catch (e) {
      return 'en';
    }
  }

  var state = {
    lang: getSavedLang(),
    theme: document.documentElement.getAttribute('data-theme') || 'light',
    contrast: document.documentElement.getAttribute('data-contrast') === 'high' ? 'high' : 'standard',
    tab: 'migrate',
    cat: 'all',
    query: '',
    benchMode: 'speedup',
    activeSectionIdx: 0
  };

  var desktopMQ = window.matchMedia ? window.matchMedia('(min-width: 1024px)') : null;
  var isDraggingRuler = false;

  function escapeHtml(str) {
    return str
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');
  }

  function highlightPython(src) {
    return src
      .split('\n')
      .map(function (line) {
        var commentIdx = -1;
        var inQuote = false;
        var quoteChar = '';
        for (var i = 0; i < line.length; i++) {
          var ch = line[i];
          if (inQuote) {
            if (ch === quoteChar && line[i - 1] !== '\\') {
              inQuote = false;
            }
          } else {
            if (ch === '"' || ch === "'") {
              inQuote = true;
              quoteChar = ch;
            } else if (ch === '#') {
              commentIdx = i;
              break;
            }
          }
        }
        var codePart = commentIdx >= 0 ? line.slice(0, commentIdx) : line;
        var cmtPart = commentIdx >= 0 ? line.slice(commentIdx) : '';

        var html = escapeHtml(codePart)
          .replace(/(&quot;|")([^"]*?)(\1)|'([^']*?)'/g, function (m) {
            return '<span class="syn-str">' + m + '</span>';
          })
          .replace(/\b(import|from|as|for|in|if|True|False|None)\b/g, '<span class="syn-kw">$1</span>')
          .replace(/\b(mask|mask_3D|mask_3D_frac|mask_healpix|healpix_centers|compile_reducer|from_mask_array|regional_mean|regional_sum|mean|std|sum|quantile|compute|compile_pack|from_pack|clip_by_region|add_mini_axes|add_nine_dash_line|set_options|to_crs|compare_regions|linspace|subplots|contourf|DataArray|ReductionPlan|Regions)\b/g, '<span class="syn-fn">$1</span>');

        if (cmtPart) {
          html += '<span class="syn-cmt">' + escapeHtml(cmtPart) + '</span>';
        }
        return html;
      })
      .join('\n');
  }

  function applyTheme(theme) {
    state.theme = theme === 'dark' ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', state.theme);
    try {
      localStorage.setItem('regionmaskx-theme', state.theme);
      localStorage.setItem('regionmaskx-atlas-theme', state.theme);
    } catch (e) {}

    var benchPlate = document.getElementById('bench-plate');
    if (benchPlate) {
      benchPlate.src = state.theme === 'dark' ? 'assets/benchmarks-dark.svg' : 'assets/benchmarks.svg';
    }
    var archPlate = document.getElementById('arch-plate');
    if (archPlate) {
      archPlate.src = state.theme === 'dark' ? 'assets/architecture-pipeline-dark.svg' : 'assets/architecture-pipeline.svg';
    }

    var icon = document.getElementById('theme-icon');
    if (icon) {
      icon.textContent = state.theme === 'dark' ? '☀' : '◐';
    }
    var themeBtn = document.getElementById('theme-toggle');
    if (themeBtn) {
      themeBtn.setAttribute('aria-pressed', state.theme === 'dark' ? 'true' : 'false');
    }
  }

  function applyContrast(contrast, persist) {
    var isHigh = contrast === 'high';
    state.contrast = isHigh ? 'high' : 'standard';
    if (persist) {
      document.documentElement.setAttribute('data-contrast', state.contrast);
      try {
        localStorage.setItem('regionmaskx-contrast', state.contrast);
      } catch (e) {}
    } else if (isHigh) {
      document.documentElement.setAttribute('data-contrast', 'high');
    }
    var btn = document.getElementById('contrast-toggle');
    if (btn) {
      btn.setAttribute('aria-pressed', isHigh ? 'true' : 'false');
    }
    if (navOverflowController) {
      navOverflowController.update();
    }
  }

  function renderCatalog() {
    var tbody = document.getElementById('catalog-tbody');
    if (!tbody) {
      return;
    }
    var q = state.query.trim().toLowerCase();
    var rows = DATASETS.filter(function (ds) {
      if (state.cat !== 'all' && ds.cat !== state.cat) {
        return false;
      }
      if (!q) {
        return true;
      }
      var desc = state.lang === 'zh' ? ds.descZh : ds.descEn;
      return (
        ds.id.toLowerCase().indexOf(q) !== -1 ||
        ds.catLabel.toLowerCase().indexOf(q) !== -1 ||
        desc.toLowerCase().indexOf(q) !== -1
      );
    });

    if (!rows.length) {
      tbody.innerHTML = '<tr><td colspan="4" style="text-align:center;color:var(--faint);">No matching datasets</td></tr>';
      return;
    }

    tbody.innerHTML = rows.map(function (ds) {
      var desc = state.lang === 'zh' ? ds.descZh : ds.descEn;
      var badgeCls = ds.isNew ? 'cat-badge cat-badge--new' : 'cat-badge';
      var badgeTxt = ds.isNew ? ds.catLabel + ' · NEW' : ds.catLabel;
      return [
        '<tr>',
        '<td><code>' + escapeHtml(ds.id) + '</code></td>',
        '<td class="num val-strong">' + ds.regions + '</td>',
        '<td><span class="' + badgeCls + '">' + escapeHtml(badgeTxt) + '</span></td>',
        '<td class="wrap-cell">' + escapeHtml(desc) + '</td>',
        '</tr>'
      ].join('');
    }).join('');
  }

  function renderBenchExplorer(mode) {
    state.benchMode = mode === 'rss' ? 'rss' : 'speedup';
    var btns = document.querySelectorAll('[data-bench-mode]');
    for (var i = 0; i < btns.length; i++) {
      var active = btns[i].getAttribute('data-bench-mode') === state.benchMode;
      btns[i].classList.toggle('is-active', active);
      btns[i].setAttribute('aria-pressed', active ? 'true' : 'false');
    }
    var container = document.getElementById('bench-bars');
    if (!container) {
      return;
    }
    var items = BENCH_MODES[state.benchMode] || [];
    container.innerHTML = items.map(function (item) {
      return [
        '<div class="bbar-item">',
        '<div class="bbar-top">',
        '<span class="bbar-name">' + escapeHtml(item.name) + '</span>',
        '<span class="bbar-val">' + escapeHtml(item.val) + '</span>',
        '</div>',
        '<div class="bbar-track"><div class="bbar-fill" style="width:' + item.pct + '%"></div></div>',
        '<span class="bbar-sub">' + escapeHtml(item.sub) + '</span>',
        '</div>'
      ].join('');
    }).join('');
  }

  function applyLanguage(lang) {
    state.lang = lang === 'zh' ? 'zh' : 'en';
    document.documentElement.lang = state.lang === 'zh' ? 'zh-CN' : 'en';
    try {
      localStorage.setItem('regionmaskx-lang', state.lang);
    } catch (e) {}

    var nodes = document.querySelectorAll('[data-i18n]');
    var dict = I18N[state.lang];
    for (var i = 0; i < nodes.length; i++) {
      var key = nodes[i].getAttribute('data-i18n');
      if (dict[key] !== undefined) {
        nodes[i].innerHTML = dict[key];
      }
    }

    var ariaNodes = document.querySelectorAll('[data-i18n-aria]');
    for (var a = 0; a < ariaNodes.length; a++) {
      var ariaKey = ariaNodes[a].getAttribute('data-i18n-aria');
      if (dict[ariaKey] !== undefined) {
        ariaNodes[a].setAttribute('aria-label', dict[ariaKey]);
      }
    }

    var titleNodes = document.querySelectorAll('[data-i18n-title]');
    for (var k = 0; k < titleNodes.length; k++) {
      var titleKey = titleNodes[k].getAttribute('data-i18n-title');
      if (dict[titleKey] !== undefined) {
        titleNodes[k].setAttribute('title', dict[titleKey]);
      }
    }

    var enBtn = document.getElementById('lang-en');
    var zhBtn = document.getElementById('lang-zh');
    if (enBtn && zhBtn) {
      enBtn.classList.toggle('is-active', state.lang === 'en');
      zhBtn.classList.toggle('is-active', state.lang === 'zh');
      enBtn.setAttribute('aria-pressed', state.lang === 'en' ? 'true' : 'false');
      zhBtn.setAttribute('aria-pressed', state.lang === 'zh' ? 'true' : 'false');
    }

    var searchEl = document.getElementById('dataset-search');
    if (searchEl) {
      searchEl.placeholder = state.lang === 'zh'
        ? '搜索数据集（如 ar6、htap、countries）...'
        : 'Filter datasets (e.g. ar6, htap, countries)...';
    }

    renderCodeTab(state.tab);
    renderCatalog();
    updateRulerLabelsLanguage();
    if (navOverflowController) {
      navOverflowController.update();
    }
  }

  function renderCodeTab(tabName) {
    if (!CODE_SNIPPETS[tabName]) {
      tabName = 'migrate';
    }
    state.tab = tabName;

    var tabs = document.querySelectorAll('.code-tab');
    var activeTabId = '';
    for (var i = 0; i < tabs.length; i++) {
      var active = tabs[i].getAttribute('data-tab') === tabName;
      tabs[i].classList.toggle('is-active', active);
      tabs[i].setAttribute('aria-selected', active ? 'true' : 'false');
      tabs[i].setAttribute('tabindex', active ? '0' : '-1');
      if (active && tabs[i].id) {
        activeTabId = tabs[i].id;
      }
    }

    var panel = document.getElementById('code-tabpanel');
    if (panel && activeTabId) {
      panel.setAttribute('aria-labelledby', activeTabId);
    }

    var snippet = CODE_SNIPPETS[tabName];
    var display = document.getElementById('code-display');
    var foot = document.getElementById('code-foot');
    if (display) {
      display.innerHTML = highlightPython(snippet.code);
    }
    if (foot) {
      foot.textContent = state.lang === 'zh' ? snippet.footZh : snippet.footEn;
    }
  }

  var statusTimer = 0;
  function announceStatus(msg) {
    var el = document.getElementById('a11y-status');
    if (!el || !msg) {
      return;
    }
    if (statusTimer) {
      window.clearTimeout(statusTimer);
    }
    el.textContent = '';
    statusTimer = window.setTimeout(function () {
      statusTimer = 0;
      el.textContent = msg;
    }, 20);
  }

  function copyWithFeedback(btn, text) {
    if (!btn || !text) {
      return;
    }
    var orig = I18N[state.lang]['btn.copy'];
    var copied = I18N[state.lang]['btn.copied'];
    function flash() {
      btn.textContent = copied;
      announceStatus((I18N[state.lang] && I18N[state.lang]['status.copied']) || copied);
      window.setTimeout(function () {
        btn.textContent = I18N[state.lang]['btn.copy'] || orig;
      }, 1400);
    }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(flash, flash);
    } else {
      flash();
    }
  }

  /* ========================================================================
     Interactive Right-Hand Vertical Scroll Ruler & Scroll Reveal
     ======================================================================== */

  var rulerState = {
    normalPxPerPct: 64,
    currentPxPerPct: 64,
    targetPxPerPct: 64,
    pad: 14,
    topbarH: 48,
    zoomRaf: 0,
    dragLerpRaf: 0,
    dragTargetScrollY: 0,
    dragCurrentScrollY: 0,
    dragPointerY: null,
    scrollIdleTimer: 0,
    isScrubbing: false,
    activePointerId: null,
    digits: [],
    sectionMarks: [],
    sectionProgs: [],
    anchorBtns: []
  };

  function collectSections() {
    var nodes = document.querySelectorAll('.section-band[id]');
    if (!nodes.length) {
      return;
    }
    var list = [];
    for (var i = 0; i < nodes.length; i++) {
      var n = nodes[i];
      var id = n.id;
      var en = n.getAttribute('data-anchor-label') || id.toUpperCase();
      var zh = n.getAttribute('data-anchor-label-zh') || en;
      list.push({ id: id, en: en, zh: zh });
    }
    SECTIONS = list;
  }

  function buildOdometer() {
    var odo = document.getElementById('ruler-odometer');
    if (!odo) {
      return;
    }
    odo.innerHTML = '';
    rulerState.digits = [];

    for (var col = 0; col < 3; col++) {
      var box = document.createElement('span');
      box.className = 'odo-digit';
      var strip = document.createElement('span');
      strip.className = 'odo-strip';
      for (var n = 0; n <= 9; n++) {
        var cell = document.createElement('span');
        cell.textContent = String(n);
        strip.appendChild(cell);
      }
      box.appendChild(strip);
      odo.appendChild(box);
      rulerState.digits.push(strip);
    }

    var pct = document.createElement('span');
    pct.textContent = '%';
    odo.appendChild(pct);
  }

  function setOdometer(pctInt) {
    var clamped = Math.max(0, Math.min(100, pctInt));
    var str = String(clamped).padStart(3, '0');
    for (var i = 0; i < 3; i++) {
      var digit = parseInt(str[i], 10);
      if (rulerState.digits[i]) {
        rulerState.digits[i].style.transform = 'translateY(' + (-digit * 12) + 'px)';
      }
    }
  }

  function buildRulerTape() {
    var tape = document.getElementById('ruler-tape');
    if (!tape) {
      return;
    }
    tape.innerHTML = '';
    rulerState.sectionMarks = [];

    tape.style.setProperty('--ruler-step', rulerState.currentPxPerPct.toFixed(3) + 'px');
    tape.style.height = (100 * rulerState.currentPxPerPct + 40) + 'px';

    for (var i = 0; i <= 100; i++) {
      var isMajor = i % 5 === 0;
      var tick = document.createElement('div');
      tick.className = 'ruler-tick ' + (isMajor ? 'ruler-tick--major' : 'ruler-tick--minor');
      tick.style.setProperty('--i', String(i));

      if (isMajor) {
        var num = document.createElement('span');
        num.className = 'ruler-tick-num';
        num.textContent = String(i);
        tick.appendChild(num);
      }
      tape.appendChild(tick);
    }

    for (var s = 0; s < SECTIONS.length; s++) {
      var mark = document.createElement('div');
      mark.className = 'ruler-section-mark';
      tape.appendChild(mark);
      rulerState.sectionMarks.push(mark);
    }
  }

  function buildRulerLabels() {
    var container = document.getElementById('ruler-labels');
    if (!container) {
      return;
    }
    container.innerHTML = '';
    rulerState.anchorBtns = [];

    for (var i = 0; i < SECTIONS.length; i++) {
      (function (idx, sec) {
        var btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'ruler-anchor';
        btn.setAttribute('data-section-target', sec.id);
        btn.textContent = state.lang === 'zh' ? sec.zh : sec.en;
        var suppressClick = false;
        var suppressClickTimer = 0;

        btn.addEventListener('click', function () {
          if (suppressClick) {
            suppressClick = false;
            if (suppressClickTimer) {
              window.clearTimeout(suppressClickTimer);
              suppressClickTimer = 0;
            }
            return;
          }
          var target = document.getElementById(sec.id);
          if (target) {
            target.scrollIntoView({ behavior: 'smooth', block: 'start' });
          }
        });

        btn.addEventListener('pointerdown', function (e) {
          if (e.button !== 0) {
            return;
          }
          suppressClick = false;
          if (suppressClickTimer) {
            window.clearTimeout(suppressClickTimer);
            suppressClickTimer = 0;
          }
          var startY = e.clientY;
          var promoted = false;
          var rulerEl = document.getElementById('scroll-ruler');
          var holdTimer = window.setTimeout(function () {
            promoted = true;
            suppressClick = true;
            enterScrubMode(e.pointerId, rulerEl || btn);
            scrollFromPointer(startY);
          }, 180);

          function onMove(ev) {
            if (!promoted && Math.abs(ev.clientY - startY) >= 5) {
              promoted = true;
              suppressClick = true;
              window.clearTimeout(holdTimer);
              enterScrubMode(ev.pointerId, rulerEl || btn);
            }
            if (promoted) {
              scrollFromPointer(ev.clientY);
            }
          }

          function onUp() {
            window.clearTimeout(holdTimer);
            window.removeEventListener('pointermove', onMove);
            window.removeEventListener('pointerup', onUp);
            window.removeEventListener('pointercancel', onUp);
            if (promoted) {
              exitScrubMode(rulerEl || btn);
              suppressClickTimer = window.setTimeout(function () {
                suppressClick = false;
                suppressClickTimer = 0;
              }, 0);
            }
          }

          window.addEventListener('pointermove', onMove);
          window.addEventListener('pointerup', onUp);
          window.addEventListener('pointercancel', onUp);
        });
        container.appendChild(btn);
        rulerState.anchorBtns.push(btn);
      })(i, SECTIONS[i]);
    }
  }

  function updateRulerLabelsLanguage() {
    for (var i = 0; i < rulerState.anchorBtns.length; i++) {
      var sec = SECTIONS[i];
      rulerState.anchorBtns[i].textContent = state.lang === 'zh' ? sec.zh : sec.en;
    }
  }

  function getMaxScroll() {
    return Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
  }

  function updateSectionMarks() {
    var maxScroll = getMaxScroll();
    var offset = 84;
    var track = document.getElementById('ruler-track');
    var trackH = (track && track.clientHeight) || Math.max(240, window.innerHeight - rulerState.topbarH);
    var pad = rulerState.pad;
    var usable = Math.max(1, trackH - 2 * pad);
    var minY = rulerState.topbarH + 20;
    var maxY = window.innerHeight - 20;
    var lastY = minY - 28;

    rulerState.sectionProgs = [];
    for (var i = 0; i < SECTIONS.length; i++) {
      var el = document.getElementById(SECTIONS[i].id);
      var mark = rulerState.sectionMarks[i];
      var btn = rulerState.anchorBtns[i];
      if (!el || !mark) {
        continue;
      }
      var top = el.getBoundingClientRect().top + window.scrollY - (i === 0 ? 48 : offset);
      var prog = Math.max(0, Math.min(1, top / maxScroll));
      rulerState.sectionProgs[i] = prog;
      mark.style.setProperty('--prog', prog.toFixed(6));

      if (btn) {
        var rawY = rulerState.topbarH + pad + prog * usable;
        var y = Math.max(minY, Math.max(lastY + 28, Math.min(maxY, rawY)));
        lastY = y;
        btn.style.setProperty('--scrub-y', y.toFixed(1) + 'px');
      }
    }
  }

  function updateActiveSection() {
    var probe = window.scrollY + 140;
    var activeIdx = 0;
    for (var i = 0; i < SECTIONS.length; i++) {
      var el = document.getElementById(SECTIONS[i].id);
      if (!el) {
        continue;
      }
      var top = el.getBoundingClientRect().top + window.scrollY;
      if (probe >= top) {
        activeIdx = i;
      }
    }
    state.activeSectionIdx = activeIdx;

    var navLinks = document.querySelectorAll('.nav-link');
    for (var n = 0; n < navLinks.length; n++) {
      var isMatch = navLinks[n].getAttribute('data-section') === SECTIONS[activeIdx].id;
      navLinks[n].classList.toggle('is-active', isMatch);
    }

    for (var b = 0; b < rulerState.anchorBtns.length; b++) {
      var btn = rulerState.anchorBtns[b];
      var isActive = b === activeIdx;
      btn.classList.toggle('is-active', isActive);
      btn.classList.toggle('is-split-bottom', b === activeIdx + 1);
      if (isActive) {
        btn.setAttribute('aria-current', 'location');
      } else {
        btn.removeAttribute('aria-current');
      }
    }
  }

  function getOverviewPxPerPct() {
    var track = document.getElementById('ruler-track');
    var H = (track && track.clientHeight) || Math.max(240, window.innerHeight - rulerState.topbarH);
    return Math.max(2, (H - 2 * rulerState.pad) / 100);
  }

  function stepZoom() {
    var diff = rulerState.targetPxPerPct - rulerState.currentPxPerPct;
    if (Math.abs(diff) < 0.08) {
      rulerState.currentPxPerPct = rulerState.targetPxPerPct;
      rulerState.zoomRaf = 0;
      updateRuler();
      return;
    }
    rulerState.currentPxPerPct += diff * 0.28;
    updateRuler();
    rulerState.zoomRaf = window.requestAnimationFrame(stepZoom);
  }

  function animateZoomTo(target) {
    rulerState.targetPxPerPct = target;
    if (!rulerState.zoomRaf) {
      rulerState.zoomRaf = window.requestAnimationFrame(stepZoom);
    }
  }

  function enterScrubMode(pointerId, captureEl) {
    if (rulerState.isScrubbing) {
      return;
    }
    rulerState.isScrubbing = true;
    isDraggingRuler = true;
    rulerState.dragTargetScrollY = window.scrollY;
    rulerState.dragCurrentScrollY = window.scrollY;
    rulerState.dragPointerY = null;
    rulerState.activePointerId = pointerId;
    if (captureEl && captureEl.setPointerCapture && pointerId != null) {
      try { captureEl.setPointerCapture(pointerId); } catch (e) {}
    }
    document.documentElement.setAttribute('data-ruler-scrub', 'on');
    document.documentElement.classList.add('is-ruler-scrubbing');
    var rulerEl = document.getElementById('scroll-ruler');
    if (rulerEl) {
      rulerEl.classList.add('is-dragging');
    }
    updateSectionMarks();
    animateZoomTo(getOverviewPxPerPct());
  }

  function exitScrubMode(captureEl) {
    if (!rulerState.isScrubbing && !isDraggingRuler) {
      return;
    }
    rulerState.isScrubbing = false;
    isDraggingRuler = false;
    rulerState.dragPointerY = null;
    if (rulerState.dragLerpRaf) {
      window.cancelAnimationFrame(rulerState.dragLerpRaf);
      rulerState.dragLerpRaf = 0;
    }
    if (captureEl && captureEl.releasePointerCapture && rulerState.activePointerId != null) {
      try { captureEl.releasePointerCapture(rulerState.activePointerId); } catch (e) {}
    }
    rulerState.activePointerId = null;
    document.documentElement.removeAttribute('data-ruler-scrub');
    document.documentElement.classList.remove('is-ruler-scrubbing');
    var rulerEl = document.getElementById('scroll-ruler');
    if (rulerEl) {
      rulerEl.classList.remove('is-dragging');
    }
    animateZoomTo(rulerState.normalPxPerPct);
  }

  function stepDragLerp() {
    rulerState.dragLerpRaf = 0;
    if (!rulerState.isScrubbing) {
      return;
    }
    var target = rulerState.dragTargetScrollY;
    var diff = target - rulerState.dragCurrentScrollY;
    if (Math.abs(diff) < 0.75) {
      rulerState.dragCurrentScrollY = target;
    } else {
      rulerState.dragCurrentScrollY += diff * 0.24;
      rulerState.dragLerpRaf = window.requestAnimationFrame(stepDragLerp);
    }
    window.scrollTo({
      top: rulerState.dragCurrentScrollY,
      behavior: 'auto'
    });
    updateRuler();
  }

  function updateRuler() {
    var isDesktop = desktopMQ ? desktopMQ.matches : window.innerWidth >= 1024;
    document.documentElement.setAttribute('data-ruler', isDesktop ? 'on' : 'off');
    if (!isDesktop) {
      return;
    }

    var track = document.getElementById('ruler-track');
    var tape = document.getElementById('ruler-tape');
    var needle = document.getElementById('ruler-needle');
    var scrubBar = document.getElementById('ruler-scrub-bar');
    var band = document.getElementById('ruler-viewport-band');
    var rulerEl = document.getElementById('scroll-ruler');
    if (!track || !tape || !needle || !band || !rulerEl) {
      return;
    }

    var trackH = track.clientHeight || 600;
    var pad = rulerState.pad;
    var usable = Math.max(1, trackH - 2 * pad);
    var p = Math.max(0, Math.min(1, window.scrollY / getMaxScroll()));
    var y = pad + p * usable;
    needle.style.top = y.toFixed(1) + 'px';

    var step = rulerState.currentPxPerPct;
    tape.style.setProperty('--ruler-step', step.toFixed(3) + 'px');
    tape.style.height = (100 * step + 40) + 'px';
    tape.style.transform = 'translateY(' + (y - 100 * p * step).toFixed(2) + 'px)';

    var viewFrac = Math.min(1, window.innerHeight / Math.max(window.innerHeight, document.documentElement.scrollHeight));
    var bandH = Math.max(32, Math.min(usable * 0.42, viewFrac * usable));
    var bandTop = Math.max(0, Math.min(trackH - bandH, y - bandH * p));
    band.style.top = bandTop.toFixed(1) + 'px';
    band.style.height = bandH.toFixed(1) + 'px';

    var scrubY = null;
    if (scrubBar) {
      var barY = rulerState.isScrubbing && rulerState.dragPointerY !== null
        ? rulerState.dragPointerY
        : Math.min(trackH - 2, bandTop + bandH);
      scrubY = Math.max(2, Math.min(trackH - 2, barY));
      scrubBar.style.top = scrubY.toFixed(1) + 'px';
    }

    var odo = document.getElementById('ruler-odometer');
    if (odo) {
      var collidesScrub = scrubY !== null && scrubY >= y - 2 && scrubY <= y + 22;
      var nearBottom = y > trackH - 26;
      odo.classList.toggle('is-flipped', (collidesScrub || nearBottom) && y >= 22);
    }

    var pctInt = Math.round(p * 100);
    setOdometer(pctInt);
    rulerEl.setAttribute('aria-valuenow', String(pctInt));

    updateActiveSection();
  }

  function scrollFromPointer(clientY) {
    var track = document.getElementById('ruler-track');
    if (!track) {
      return;
    }
    var rect = track.getBoundingClientRect();
    var pad = rulerState.pad;
    var usable = Math.max(1, rect.height - 2 * pad);
    var rel = Math.max(0, Math.min(1, (clientY - rect.top - pad) / usable));
    rulerState.dragPointerY = clientY - rect.top;
    rulerState.dragTargetScrollY = rel * getMaxScroll();
    if (!rulerState.dragLerpRaf) {
      rulerState.dragLerpRaf = window.requestAnimationFrame(stepDragLerp);
    }
    updateRuler();
  }

  function bindRulerEvents() {
    var rulerEl = document.getElementById('scroll-ruler');
    if (!rulerEl) {
      return;
    }

    rulerEl.addEventListener('pointerenter', function () {
      document.documentElement.setAttribute('data-ruler-hover', 'on');
    });
    rulerEl.addEventListener('pointerleave', function () {
      if (!rulerState.isScrubbing) {
        document.documentElement.removeAttribute('data-ruler-hover');
      }
    });

    rulerEl.addEventListener('pointerdown', function (e) {
      if (e.button !== 0) {
        return;
      }
      e.preventDefault();
      enterScrubMode(e.pointerId, rulerEl);
      scrollFromPointer(e.clientY);
    });

    rulerEl.addEventListener('pointermove', function (e) {
      if (isDraggingRuler) {
        scrollFromPointer(e.clientY);
      }
    });

    function stopDrag() {
      exitScrubMode(rulerEl);
    }

    rulerEl.addEventListener('pointerup', stopDrag);
    rulerEl.addEventListener('pointercancel', stopDrag);
    window.addEventListener('pointerup', stopDrag);
    window.addEventListener('blur', stopDrag);

    rulerEl.addEventListener('keydown', function (e) {
      var step = 0;
      if (e.key === 'ArrowDown') {
        step = 120;
      } else if (e.key === 'ArrowUp') {
        step = -120;
      } else if (e.key === 'PageDown') {
        step = window.innerHeight * 0.85;
      } else if (e.key === 'PageUp') {
        step = -window.innerHeight * 0.85;
      } else if (e.key === 'Home') {
        window.scrollTo({ top: 0, behavior: 'smooth' });
        e.preventDefault();
        return;
      } else if (e.key === 'End') {
        window.scrollTo({ top: getMaxScroll(), behavior: 'smooth' });
        e.preventDefault();
        return;
      }
      if (step !== 0) {
        e.preventDefault();
        window.scrollBy({ top: step, behavior: 'smooth' });
      }
    });
  }

  function revealAllElements() {
    var all = document.querySelectorAll('[data-reveal]:not(.is-revealed)');
    for (var i = 0; i < all.length; i++) {
      all[i].classList.add('is-revealed');
    }
    var allLines = document.querySelectorAll('.section-band[data-reveal-line]:not(.is-line-revealed)');
    for (var l = 0; l < allLines.length; l++) {
      allLines[l].classList.add('is-line-revealed');
    }
  }

  function revealVisibleElements() {
    var vh = window.innerHeight || 900;
    var items = document.querySelectorAll('[data-reveal]:not(.is-revealed)');
    for (var i = 0; i < items.length; i++) {
      var rect = items[i].getBoundingClientRect();
      if (rect.top < vh * 0.98) {
        items[i].classList.add('is-revealed');
      }
    }
    var lines = document.querySelectorAll('.section-band[data-reveal-line]:not(.is-line-revealed)');
    for (var l = 0; l < lines.length; l++) {
      var lRect = lines[l].getBoundingClientRect();
      if (lRect.top < vh * 0.98) {
        lines[l].classList.add('is-line-revealed');
      }
    }
  }

  function initReveal() {
    var cells = document.querySelectorAll('.hairline-grid [data-reveal], .split-grid [data-reveal]');
    for (var c = 0; c < cells.length; c++) {
      cells[c].style.setProperty('--reveal-delay', ((c % 3) * 70) + 'ms');
    }

    var reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduced || !('IntersectionObserver' in window)) {
      revealAllElements();
      return;
    }

    document.documentElement.classList.add('js-reveal');

    var io = new IntersectionObserver(function (entries) {
      for (var i = 0; i < entries.length; i++) {
        if (entries[i].isIntersecting) {
          var t = entries[i].target;
          if (t.hasAttribute('data-reveal')) {
            t.classList.add('is-revealed');
          }
          if (t.hasAttribute('data-reveal-line')) {
            t.classList.add('is-line-revealed');
          }
          io.unobserve(t);
        }
      }
    }, { threshold: 0.06, rootMargin: '0px 0px -32px 0px' });

    var items = document.querySelectorAll('[data-reveal], .section-band[data-reveal-line]');
    for (var j = 0; j < items.length; j++) {
      io.observe(items[j]);
    }
    revealVisibleElements();
    window.setTimeout(revealVisibleElements, 250);
    window.setTimeout(revealAllElements, 1800);
  }

  function ensureRulerFrost() {
    if (!document.querySelector('.ruler-frost')) {
      var labels = document.getElementById('ruler-labels');
      if (labels && labels.parentNode) {
        var frost = document.createElement('div');
        frost.className = 'ruler-frost';
        frost.setAttribute('aria-hidden', 'true');
        labels.parentNode.insertBefore(frost, labels);
      }
    }
  }

  var navOverflowController = null;

  function initTopbarOverflow(primaryNav) {
    var overflowWrap = document.getElementById('nav-overflow');
    var moreBtn = document.getElementById('nav-more-btn');
    var morePanel = document.getElementById('nav-more-panel');
    if (!primaryNav || !overflowWrap || !moreBtn || !morePanel) {
      return null;
    }

    var allLinks = Array.prototype.slice.call(primaryNav.querySelectorAll('.nav-link'));
    if (!allLinks.length) {
      return null;
    }

    var topbarInner = primaryNav.closest ? primaryNav.closest('.topbar-inner') : null;
    var brandCell = topbarInner ? topbarInner.querySelector('.brand-cell') : null;
    var topbarRight = topbarInner ? topbarInner.querySelector('.topbar-right') : null;
    var desktopMq = window.matchMedia ? window.matchMedia('(min-width: 961px)') : null;
    var rafId = 0;

    primaryNav.classList.add('is-overflow-ready');

    function setOpen(open) {
      morePanel.hidden = !open;
      moreBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
    }

    function restoreAllLinks() {
      for (var i = 0; i < allLinks.length; i++) {
        if (allLinks[i].parentNode !== primaryNav) {
          primaryNav.insertBefore(allLinks[i], overflowWrap);
        }
      }
    }

    function update() {
      if (rafId) {
        window.cancelAnimationFrame(rafId);
        rafId = 0;
      }

      var activeEl = document.activeElement;
      var activeWasInNav = !!(activeEl && primaryNav.contains(activeEl));

      if (desktopMq && !desktopMq.matches) {
        setOpen(false);
        overflowWrap.hidden = true;
        restoreAllLinks();
        if (activeWasInNav && document.activeElement !== activeEl && activeEl.focus) {
          activeEl.focus({ preventScroll: true });
        }
        return;
      }

      var wasOpen = !morePanel.hidden;
      var prevHidden = overflowWrap.hidden;

      restoreAllLinks();
      overflowWrap.hidden = false;
      overflowWrap.style.visibility = 'hidden';

      var navStyle = window.getComputedStyle(primaryNav);
      var padL = parseFloat(navStyle.paddingLeft) || 0;
      var padR = parseFloat(navStyle.paddingRight) || 0;
      var gap = parseFloat(navStyle.columnGap || navStyle.gap) || 0;
      var innerBudget = primaryNav.clientWidth;
      if (topbarInner && brandCell && topbarRight) {
        var computedBudget = topbarInner.clientWidth - brandCell.offsetWidth - topbarRight.offsetWidth;
        if (computedBudget > 0 && computedBudget < innerBudget) {
          innerBudget = computedBudget;
        }
      }
      var avail = Math.max(0, innerBudget - padL - padR - 4);

      var widths = [];
      var totalAll = 0;
      for (var i = 0; i < allLinks.length; i++) {
        var w = Math.ceil(allLinks[i].getBoundingClientRect().width);
        widths.push(w);
        totalAll += w + (i > 0 ? gap : 0);
      }

      var moreStyle = window.getComputedStyle(overflowWrap);
      var moreMarginL = parseFloat(moreStyle.marginLeft) || 0;
      var moreW = Math.ceil(moreBtn.getBoundingClientRect().width) + moreMarginL;

      overflowWrap.style.visibility = '';

      var splitIdx = allLinks.length;
      if (totalAll > avail) {
        var budget = avail - moreW - gap;
        var used = 0;
        splitIdx = 0;
        for (var j = 0; j < allLinks.length; j++) {
          var nextUsed = j === 0 ? widths[j] : used + gap + widths[j];
          if (nextUsed <= budget) {
            used = nextUsed;
            splitIdx = j + 1;
          } else {
            break;
          }
        }
      }

      if (splitIdx < allLinks.length) {
        for (var k = splitIdx; k < allLinks.length; k++) {
          morePanel.appendChild(allLinks[k]);
        }
        overflowWrap.hidden = false;
        setOpen(wasOpen && !prevHidden);
      } else {
        setOpen(false);
        overflowWrap.hidden = true;
      }

      if (activeWasInNav && activeEl) {
        var inClosedPanel = morePanel.hidden && morePanel.contains(activeEl);
        if (inClosedPanel) {
          if (!overflowWrap.hidden) {
            moreBtn.focus({ preventScroll: true });
          }
        } else if (document.activeElement !== activeEl && activeEl.focus) {
          activeEl.focus({ preventScroll: true });
        }
      }
    }

    function scheduleUpdate() {
      if (rafId) {
        return;
      }
      rafId = window.requestAnimationFrame(function () {
        rafId = 0;
        update();
      });
    }

    moreBtn.addEventListener('click', function (e) {
      e.stopPropagation();
      setOpen(morePanel.hidden);
    });

    morePanel.addEventListener('click', function (e) {
      if (e.target && e.target.closest && e.target.closest('a')) {
        setOpen(false);
      }
    });

    document.addEventListener('click', function (e) {
      if (!morePanel.hidden && !overflowWrap.contains(e.target)) {
        setOpen(false);
      }
    });

    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && !morePanel.hidden) {
        setOpen(false);
        moreBtn.focus();
      }
    });

    overflowWrap.addEventListener('focusout', function (e) {
      if (morePanel.hidden) {
        return;
      }
      var next = e.relatedTarget;
      if (next && !overflowWrap.contains(next)) {
        setOpen(false);
      }
    });

    if (typeof window.ResizeObserver === 'function') {
      var ro = new window.ResizeObserver(scheduleUpdate);
      ro.observe(topbarInner || primaryNav);
    }

    window.addEventListener('resize', scheduleUpdate, { passive: true });
    if (document.fonts && document.fonts.ready && typeof document.fonts.ready.then === 'function') {
      document.fonts.ready.then(scheduleUpdate);
    }

    update();
    return { update: update, scheduleUpdate: scheduleUpdate, setOpen: setOpen };
  }

  function init() {
    collectSections();
    ensureRulerFrost();
    applyTheme(state.theme);
    applyContrast(state.contrast, false);
    buildOdometer();
    buildRulerTape();
    buildRulerLabels();
    renderBenchExplorer('speedup');
    applyLanguage(state.lang);

    var contrastBtn = document.getElementById('contrast-toggle');
    if (contrastBtn) {
      contrastBtn.addEventListener('click', function () {
        applyContrast(state.contrast === 'high' ? 'standard' : 'high', true);
      });
    }

    var themeBtn = document.getElementById('theme-toggle');
    if (themeBtn) {
      themeBtn.addEventListener('click', function () {
        applyTheme(state.theme === 'dark' ? 'light' : 'dark');
      });
    }

    var mobileNavBtn = document.getElementById('mobile-nav-toggle');
    var primaryNav = document.getElementById('primary-nav');
    if (mobileNavBtn && primaryNav) {
      var setMobileNav = function (open) {
        primaryNav.classList.toggle('is-open', open);
        mobileNavBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
      };
      mobileNavBtn.addEventListener('click', function (e) {
        e.stopPropagation();
        setMobileNav(!primaryNav.classList.contains('is-open'));
      });
      primaryNav.addEventListener('click', function (e) {
        if (e.target && e.target.closest && e.target.closest('a')) {
          setMobileNav(false);
        }
      });
      document.addEventListener('click', function (e) {
        if (primaryNav.classList.contains('is-open') && !primaryNav.contains(e.target) && !mobileNavBtn.contains(e.target)) {
          setMobileNav(false);
        }
      });
      document.addEventListener('keydown', function (e) {
        if (e.key === 'Escape' && primaryNav.classList.contains('is-open')) {
          setMobileNav(false);
          mobileNavBtn.focus();
        }
      });
      if (window.matchMedia) {
        var desktopNavMq = window.matchMedia('(min-width: 961px)');
        var closeOnDesktop = function (e) {
          if (e.matches && primaryNav.classList.contains('is-open')) {
            setMobileNav(false);
          }
          if (navOverflowController) {
            navOverflowController.update();
          }
        };
        if (desktopNavMq.addEventListener) {
          desktopNavMq.addEventListener('change', closeOnDesktop);
        } else if (desktopNavMq.addListener) {
          desktopNavMq.addListener(closeOnDesktop);
        }
      }
    }

    navOverflowController = initTopbarOverflow(primaryNav);

    var enBtn = document.getElementById('lang-en');
    var zhBtn = document.getElementById('lang-zh');
    if (enBtn) {
      enBtn.addEventListener('click', function () { applyLanguage('en'); });
    }
    if (zhBtn) {
      zhBtn.addEventListener('click', function () { applyLanguage('zh'); });
    }

    var codeTabs = document.querySelectorAll('.code-tab');
    for (var i = 0; i < codeTabs.length; i++) {
      (function (btn, idx) {
        btn.addEventListener('click', function () {
          renderCodeTab(btn.getAttribute('data-tab'));
        });
        btn.addEventListener('keydown', function (e) {
          var nextIdx = -1;
          if (e.key === 'ArrowRight') {
            nextIdx = (idx + 1) % codeTabs.length;
          } else if (e.key === 'ArrowLeft') {
            nextIdx = (idx - 1 + codeTabs.length) % codeTabs.length;
          } else if (e.key === 'Home') {
            nextIdx = 0;
          } else if (e.key === 'End') {
            nextIdx = codeTabs.length - 1;
          }
          if (nextIdx !== -1) {
            e.preventDefault();
            var nextBtn = codeTabs[nextIdx];
            renderCodeTab(nextBtn.getAttribute('data-tab'));
            nextBtn.focus();
          }
        });
      })(codeTabs[i], i);
    }

    var catBtns = document.querySelectorAll('.cat-btn');
    function syncCatButtons() {
      for (var j = 0; j < catBtns.length; j++) {
        var active = (catBtns[j].getAttribute('data-cat') || 'all') === state.cat;
        catBtns[j].classList.toggle('is-active', active);
        catBtns[j].setAttribute('aria-pressed', active ? 'true' : 'false');
      }
    }
    syncCatButtons();
    for (var c = 0; c < catBtns.length; c++) {
      (function (btn) {
        btn.addEventListener('click', function () {
          state.cat = btn.getAttribute('data-cat') || 'all';
          syncCatButtons();
          renderCatalog();
        });
      })(catBtns[c]);
    }

    var searchEl = document.getElementById('dataset-search');
    if (searchEl) {
      searchEl.addEventListener('input', function () {
        state.query = searchEl.value || '';
        renderCatalog();
      });
    }

    var benchBtns = document.querySelectorAll('[data-bench-mode]');
    for (var b = 0; b < benchBtns.length; b++) {
      (function (btn) {
        btn.addEventListener('click', function () {
          renderBenchExplorer(btn.getAttribute('data-bench-mode'));
        });
      })(benchBtns[b]);
    }

    var copyCodeBtn = document.getElementById('copy-code-btn');
    if (copyCodeBtn) {
      copyCodeBtn.addEventListener('click', function () {
        var snippet = CODE_SNIPPETS[state.tab];
        copyWithFeedback(copyCodeBtn, snippet ? snippet.code : '');
      });
    }

    var copyInstallBtn = document.getElementById('copy-install-btn');
    if (copyInstallBtn) {
      copyInstallBtn.addEventListener('click', function () {
        var cmd = document.getElementById('install-cmd');
        copyWithFeedback(copyInstallBtn, cmd ? cmd.textContent : 'pip install regionmaskx');
      });
    }

    bindRulerEvents();
    updateSectionMarks();
    updateRuler();
    initReveal();

    var rafPending = false;
    function scheduleUpdate() {
      if (rafPending) {
        return;
      }
      rafPending = true;
      window.requestAnimationFrame(function () {
        rafPending = false;
        updateRuler();
      });
    }

    window.addEventListener('scroll', function () {
      if (!rulerState.isScrubbing) {
        document.documentElement.setAttribute('data-ruler-scrolling', 'on');
        window.clearTimeout(rulerState.scrollIdleTimer);
        rulerState.scrollIdleTimer = window.setTimeout(function () {
          document.documentElement.removeAttribute('data-ruler-scrolling');
        }, 650);
      }
      scheduleUpdate();
    }, { passive: true });
    window.addEventListener('resize', function () {
      updateSectionMarks();
      scheduleUpdate();
    }, { passive: true });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
