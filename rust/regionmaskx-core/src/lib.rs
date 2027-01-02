//! Pure-Rust geospatial region masking, analytical fractional overlap,
//! and fused regional reduction core for `regionmaskx`.

pub mod bitpack;
pub mod coastal;
pub mod fgb;
pub mod fractional;
pub mod geometry;
pub mod healpix;
mod overlap;
pub mod parallel;
pub mod points;
pub mod polygonize;
pub mod reduce;
pub mod scanline;
pub mod spatial;
pub mod unstructured;

use thiserror::Error;

pub use bitpack::{
    bitpacked_any, bitpacked_count, bitpacked_to_2d_i32, bitpacked_to_u64, pack_bool_3d,
    unpack_bitpacked_3d, unpack_bitpacked_region,
};
pub use coastal::{fill_coastal_halo_f32, fill_coastal_halo_f64};
pub use fgb::{
    read_fgb_bytes, read_fgb_file, write_fgb_polygons, FgbColumn, FgbCrs, FgbDataset, FgbFeature,
    FgbPropValue,
};
pub use fractional::validate_explicit_1d_bounds;
pub use geometry::{
    gcj02_to_wgs84, infer_curvilinear_bounds, repair_polygon_part, repair_polygon_ring,
    union_bboxes, wgs84_to_gcj02, RegionArenaBuilder, RepairedPart,
};
pub use points::{
    mask_points_i32_with_distance, planar_point_to_segment_dist, spherical_point_to_segment_km,
    EARTH_RADIUS_KM,
};
pub use polygonize::{polygonize_2d_mask, polygonize_2d_mask_to_arena};
pub use reduce::{
    curvilinear_quad_areas_km2, finalize_multi_slice, healpix_cell_area_km2,
    rectilinear_cell_areas_km2, reduce_cell_samples, validate_min_valid_frac, MomentAccum,
    MultiAccum, MultiFlags, ReductionPlan, SampleFloat, VarAccum,
};

/// Area computation mode for fractional overlap and regional reductions.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AreaMode {
    /// Planar Cartesian `(lon, lat)` degree-space area.
    #[default]
    Planar = 0,
    /// Exact spherical area using `y = sin(lat)` projection (`cos(phi) dphi dlon = d(sin phi) dlon`).
    Spherical = 1,
}

/// Tie-breaking rule for grid points falling directly on polygon boundaries.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum EdgeRule {
    /// Match upstream `regionmask` boundary conventions.
    #[default]
    Regionmask = 0,
    /// Include boundary points (`<=` / `>=`).
    Inclusive = 1,
    /// Rasterize any cell touched by the polygon boundary or interior.
    AllTouched = 2,
}

/// Polar wrap-around topology for a polygon part.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PoleMode {
    /// Polygon does not enclose either pole.
    #[default]
    None = 0,
    /// Polygon encloses the North Pole (`+90°`).
    North = 1,
    /// Polygon encloses the South Pole (`-90°`).
    South = 2,
    /// Polygon encloses both poles.
    Both = 3,
}

/// Statistical reduction operator for fused regional aggregation.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum ReductionKind {
    /// Weighted or unweighted arithmetic mean (ignoring non-finite values).
    #[default]
    Mean,
    /// Weighted or unweighted sum (ignoring non-finite values).
    Sum,
    /// Valid (finite) cell count per region.
    Count,
    /// Weighted or unweighted standard deviation (ignoring non-finite values) with `ddof`.
    Std { ddof: u8 },
    /// Weighted or unweighted variance (ignoring non-finite values) with `ddof`.
    Var { ddof: u8 },
    /// Minimum finite value per region.
    Min,
    /// Maximum finite value per region.
    Max,
    /// Weighted or unweighted quantile (`0.0 <= q <= 1.0`, ignoring non-finite values).
    Quantile { q: f64 },
    /// Weighted or unweighted excess-moment skewness (ignoring non-finite values).
    Skew,
    /// Weighted or unweighted Fisher excess kurtosis (ignoring non-finite values).
    Kurtosis,
    /// Flat grid cell index (`f64`-encoded integer, `NaN` when empty) of the regional minimum.
    ArgMin,
    /// Flat grid cell index (`f64`-encoded integer, `NaN` when empty) of the regional maximum.
    ArgMax,
    /// Sum of valid finite cell weights (ignoring non-finite grid values).
    WeightSum,
}

impl ReductionKind {
    /// Validates parameters of the reduction operator (e.g. `0.0 <= q <= 1.0` for `Quantile`).
    #[inline]
    pub fn validate(self) -> Result<(), CoreError> {
        if let Self::Quantile { q } = self {
            if !q.is_finite() || !(0.0..=1.0).contains(&q) {
                return Err(CoreError::InvalidGrid(format!(
                    "quantile q ({q}) must be finite and within [0.0, 1.0]"
                )));
            }
        }
        Ok(())
    }
}

/// Options controlling mask rasterization and regional reductions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaskOptions {
    pub area_mode: AreaMode,
    pub edge_rule: EdgeRule,
    pub wrap_lon: bool,
    pub use_overlap_resolution: bool,
    pub parallel: bool,
}

impl Default for MaskOptions {
    fn default() -> Self {
        Self {
            area_mode: AreaMode::Planar,
            edge_rule: EdgeRule::Regionmask,
            wrap_lon: true,
            use_overlap_resolution: true,
            parallel: true,
        }
    }
}

/// Axis-aligned bounding box in `(lon, lat)` degrees.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BBox {
    pub min_lon: f64,
    pub min_lat: f64,
    pub max_lon: f64,
    pub max_lat: f64,
}

impl BBox {
    pub const fn new(min_lon: f64, min_lat: f64, max_lon: f64, max_lat: f64) -> Self {
        Self {
            min_lon,
            min_lat,
            max_lon,
            max_lat,
        }
    }
}

/// Metadata for a single closed ring stored inside [`RegionArena`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RingMeta {
    pub vertex_start: u32,
    pub vertex_len: u32,
    pub is_hole: bool,
    pub bbox: BBox,
}

/// Single polygon component (exterior ring + zero or more interior hole rings).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PolygonPart {
    pub region_idx: u32,
    pub ring_start: u32,
    pub ring_count: u32,
    pub bbox: BBox,
    pub pole_mode: PoleMode,
    pub crosses_antimeridian: bool,
}

/// Metadata and polygon span for a logical region.
#[derive(Debug, Clone, PartialEq)]
pub struct RegionRecord {
    pub number: i32,
    pub name: String,
    pub abbrev: String,
    pub iso_a3: Option<String>,
    pub part_start: u32,
    pub part_count: u32,
    pub bbox: BBox,
    pub centroid_lon: f64,
    pub centroid_lat: f64,
}

/// Contiguous memory arena holding all region polygons and coordinate buffers.
#[derive(Debug, Clone, Default)]
pub struct RegionArena {
    pub lons: Vec<f64>,
    pub lats: Vec<f64>,
    pub rings: Vec<RingMeta>,
    pub parts: Vec<PolygonPart>,
    pub regions: Vec<RegionRecord>,
}

impl RegionArena {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.regions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.regions.is_empty()
    }

    /// Returns `(lons, lats)` coordinate slices for the ring at `ring_idx`.
    pub fn ring_coords(&self, ring_idx: usize) -> Option<(&[f64], &[f64])> {
        let meta = self.rings.get(ring_idx)?;
        let start = meta.vertex_start as usize;
        let end = start.checked_add(meta.vertex_len as usize)?;
        Some((self.lons.get(start..end)?, self.lats.get(start..end)?))
    }
}

/// Sparse CSR representation of a 3D `(region, lat, lon)` mask.
#[derive(Debug, Clone, PartialEq)]
pub struct SparseMask3D {
    pub n_regions: usize,
    pub n_lat: usize,
    pub n_lon: usize,
    pub indptr: Vec<usize>,
    pub cell_indices: Vec<u32>,
    pub weights: Option<Vec<f32>>,
}

impl SparseMask3D {
    pub fn empty(n_regions: usize, n_lat: usize, n_lon: usize, fractional: bool) -> Self {
        Self {
            n_regions,
            n_lat,
            n_lon,
            indptr: vec![0; n_regions + 1],
            cell_indices: Vec::new(),
            weights: if fractional { Some(Vec::new()) } else { None },
        }
    }

    pub fn nnz(&self) -> usize {
        self.cell_indices.len()
    }

    pub fn is_fractional(&self) -> bool {
        self.weights.is_some()
    }

    /// Returns a new [`SparseMask3D`] containing only the specified region row indices.
    pub fn select_rows(&self, rows: &[usize]) -> Result<Self, CoreError> {
        let mut indptr = Vec::with_capacity(rows.len().saturating_add(1));
        let mut cell_indices = Vec::new();
        let mut weights = self.weights.as_ref().map(|_| Vec::new());
        indptr.push(0);
        for &r in rows {
            if r >= self.n_regions {
                return Err(CoreError::InvalidGrid(format!(
                    "active row index {r} out of range for n_regions={}",
                    self.n_regions
                )));
            }
            let start = self.indptr.get(r).copied().unwrap_or(0);
            let end = self
                .indptr
                .get(r.saturating_add(1))
                .copied()
                .unwrap_or(start);
            if let Some(cells) = self.cell_indices.get(start..end) {
                cell_indices.extend_from_slice(cells);
            }
            if let (Some(src_w), Some(dst_w)) = (self.weights.as_ref(), weights.as_mut()) {
                if let Some(slice_w) = src_w.get(start..end) {
                    dst_w.extend_from_slice(slice_w);
                }
            }
            indptr.push(cell_indices.len());
        }
        Ok(Self {
            n_regions: rows.len(),
            n_lat: self.n_lat,
            n_lon: self.n_lon,
            indptr,
            cell_indices,
            weights,
        })
    }
}

/// Errors returned by `regionmaskx-core` operations.
#[derive(Debug, Error)]
pub enum CoreError {
    #[error("invalid grid dimensions: {0}")]
    InvalidGrid(String),
    #[error("invalid polygon geometry: {0}")]
    InvalidGeometry(String),
    #[error("operation not yet implemented: {0}")]
    Unimplemented(&'static str),
}

/// Pre-indexed region collection ready for repeated multi-grid masking and reduction.
#[derive(Debug, Clone)]
pub struct PreparedRegions {
    arena: RegionArena,
    spatial_index: spatial::RegionSpatialIndex,
}

impl PreparedRegions {
    /// Builds spatial indices around `arena`.
    pub fn new(arena: RegionArena) -> Result<Self, CoreError> {
        let spatial_index = spatial::RegionSpatialIndex::build(&arena);
        Ok(Self {
            arena,
            spatial_index,
        })
    }

    pub fn arena(&self) -> &RegionArena {
        &self.arena
    }

    pub fn spatial_index(&self) -> &spatial::RegionSpatialIndex {
        &self.spatial_index
    }

    pub fn len(&self) -> usize {
        self.arena.len()
    }

    pub fn is_empty(&self) -> bool {
        self.arena.is_empty()
    }

    /// Returns `true` if any two polygon parts from different regions have a 2D interior
    /// intersection, using the R-tree spatial index with early exit.
    pub fn has_overlap(&self) -> bool {
        if self.len() <= 1 {
            return false;
        }
        self.spatial_index.has_overlap(self.len())
    }

    /// Computes a compact 2D `i32` region-index mask (`-1` sentinel outside all regions)
    /// over a 1D rectilinear `(lat, lon)` grid.
    pub fn mask_rectilinear_i32(
        &self,
        lon: &[f64],
        lat: &[f64],
        opts: MaskOptions,
    ) -> Result<Vec<i32>, CoreError> {
        scanline::mask_rectilinear_i32(self, lon, lat, opts)
    }

    /// Computes a 2D `i32` region-index mask directly into caller-allocated `out`.
    pub fn mask_rectilinear_i32_into(
        &self,
        lon: &[f64],
        lat: &[f64],
        opts: MaskOptions,
        out: &mut [i32],
    ) -> Result<(), CoreError> {
        scanline::mask_rectilinear_i32_into(self, lon, lat, opts, out)
    }

    /// Computes a dense 3D `(region, lat, lon)` boolean (`0`/`1` `u8`) mask over a 1D rectilinear grid.
    pub fn mask_rectilinear_3d_bool(
        &self,
        lon: &[f64],
        lat: &[f64],
        opts: MaskOptions,
    ) -> Result<Vec<u8>, CoreError> {
        scanline::mask_rectilinear_3d_bool(self, lon, lat, opts)
    }

    /// Computes a dense 3D `(region, lat, lon)` boolean (`0`/`1` `u8`) mask directly into caller-allocated `out`.
    pub fn mask_rectilinear_3d_bool_into(
        &self,
        lon: &[f64],
        lat: &[f64],
        opts: MaskOptions,
        out: &mut [u8],
    ) -> Result<(), CoreError> {
        scanline::mask_rectilinear_3d_bool_into(self, lon, lat, opts, out)
    }

    /// Computes a packed 3D `(active_region, lat, lon)` boolean (`0`/`1` `u8`) mask (`drop=True` fast-path),
    /// returning `(active_region_indices, packed_planes)` without allocating dense planes for empty regions.
    pub fn mask_rectilinear_3d_bool_active(
        &self,
        lon: &[f64],
        lat: &[f64],
        opts: MaskOptions,
    ) -> Result<(Vec<usize>, Vec<u8>), CoreError> {
        scanline::mask_rectilinear_3d_bool_active(self, lon, lat, opts)
    }

    /// Detects active (non-empty) region indices over a 1D rectilinear `(lon, lat)` grid with
    /// early-exit scanning and zero dense-plane allocation.
    pub fn active_rectilinear_regions(
        &self,
        lon: &[f64],
        lat: &[f64],
        opts: MaskOptions,
    ) -> Result<Vec<usize>, CoreError> {
        scanline::active_rectilinear_regions(self, lon, lat, opts)
    }

    /// Rasterizes only `active_indices` regions directly into caller-allocated `out` of shape
    /// `(active_indices.len(), n_lat, n_lon)` (`0`/`1` `u8`).
    pub fn mask_rectilinear_3d_bool_subset_into(
        &self,
        lon: &[f64],
        lat: &[f64],
        opts: MaskOptions,
        active_indices: &[usize],
        out: &mut [u8],
    ) -> Result<(), CoreError> {
        scanline::mask_rectilinear_3d_bool_subset_into(self, lon, lat, opts, active_indices, out)
    }

    /// Computes an analytical 3D `(region, lat, lon)` fractional overlap mask (`f32`).
    pub fn mask_rectilinear_3d_frac(
        &self,
        lon: &[f64],
        lat: &[f64],
        opts: MaskOptions,
    ) -> Result<Vec<f32>, CoreError> {
        fractional::mask_rectilinear_3d_frac(self, lon, lat, opts)
    }

    /// Computes an analytical 3D `(region, lat, lon)` fractional overlap mask directly into caller-allocated `out`.
    pub fn mask_rectilinear_3d_frac_into(
        &self,
        lon: &[f64],
        lat: &[f64],
        opts: MaskOptions,
        out: &mut [f32],
    ) -> Result<(), CoreError> {
        fractional::mask_rectilinear_3d_frac_into(self, lon, lat, opts, out)
    }

    /// Detects active (`f32` > 0.0 fractional overlap) region indices over a 1D rectilinear grid
    /// with early-exit scanning and zero dense-plane allocation.
    pub fn active_rectilinear_frac_regions(
        &self,
        lon: &[f64],
        lat: &[f64],
        opts: MaskOptions,
    ) -> Result<Vec<usize>, CoreError> {
        fractional::active_rectilinear_frac_regions(self, lon, lat, opts)
    }

    /// Detects active (`f64` > 0.0 fractional overlap) region indices over a 1D rectilinear grid
    /// with early-exit scanning and zero dense-plane allocation.
    pub fn active_rectilinear_frac_f64_regions(
        &self,
        lon: &[f64],
        lat: &[f64],
        opts: MaskOptions,
    ) -> Result<Vec<usize>, CoreError> {
        fractional::active_rectilinear_frac_f64_regions(self, lon, lat, opts)
    }

    /// Computes `f32` analytical fractional overlap weights ONLY for `active_indices` directly into
    /// caller-allocated `out` of shape `(active_indices.len(), n_lat, n_lon)`.
    pub fn mask_rectilinear_3d_frac_subset_into(
        &self,
        lon: &[f64],
        lat: &[f64],
        opts: MaskOptions,
        active_indices: &[usize],
        out: &mut [f32],
    ) -> Result<(), CoreError> {
        fractional::mask_rectilinear_3d_frac_subset_into(self, lon, lat, opts, active_indices, out)
    }

    /// Computes a packed 3D `(active_region, lat, lon)` fractional overlap mask (`drop=True` fast-path),
    /// returning `(active_region_indices, packed_planes)` without allocating dense planes for empty regions.
    pub fn mask_rectilinear_3d_frac_active(
        &self,
        lon: &[f64],
        lat: &[f64],
        opts: MaskOptions,
    ) -> Result<(Vec<usize>, Vec<f32>), CoreError> {
        fractional::mask_rectilinear_3d_frac_active(self, lon, lat, opts)
    }

    /// Computes a native `f64` analytical 3D `(region, lat, lon)` fractional overlap mask (`< 1e-14` conservation).
    pub fn mask_rectilinear_3d_frac_f64(
        &self,
        lon: &[f64],
        lat: &[f64],
        opts: MaskOptions,
    ) -> Result<Vec<f64>, CoreError> {
        fractional::mask_rectilinear_3d_frac_f64(self, lon, lat, opts)
    }

    /// Computes a native `f64` analytical 3D `(region, lat, lon)` fractional overlap mask directly into `out`.
    pub fn mask_rectilinear_3d_frac_f64_into(
        &self,
        lon: &[f64],
        lat: &[f64],
        opts: MaskOptions,
        out: &mut [f64],
    ) -> Result<(), CoreError> {
        fractional::mask_rectilinear_3d_frac_f64_into(self, lon, lat, opts, out)
    }

    /// Computes native `f64` analytical fractional overlap weights ONLY for `active_indices` directly
    /// into caller-allocated `out` of shape `(active_indices.len(), n_lat, n_lon)`.
    pub fn mask_rectilinear_3d_frac_f64_subset_into(
        &self,
        lon: &[f64],
        lat: &[f64],
        opts: MaskOptions,
        active_indices: &[usize],
        out: &mut [f64],
    ) -> Result<(), CoreError> {
        fractional::mask_rectilinear_3d_frac_f64_subset_into(
            self,
            lon,
            lat,
            opts,
            active_indices,
            out,
        )
    }

    /// Computes a native `f64` packed 3D `(active_region, lat, lon)` fractional overlap mask (`drop=True` fast-path).
    pub fn mask_rectilinear_3d_frac_f64_active(
        &self,
        lon: &[f64],
        lat: &[f64],
        opts: MaskOptions,
    ) -> Result<(Vec<usize>, Vec<f64>), CoreError> {
        fractional::mask_rectilinear_3d_frac_f64_active(self, lon, lat, opts)
    }

    /// Computes dense `f32` rectilinear fractional overlap weights with optional explicit 1D bounds.
    pub fn mask_rectilinear_3d_frac_with_bounds(
        &self,
        lon: &[f64],
        lat: &[f64],
        lon_b: Option<&[f64]>,
        lat_b: Option<&[f64]>,
        opts: MaskOptions,
    ) -> Result<Vec<f32>, CoreError> {
        fractional::mask_rectilinear_3d_frac_with_bounds(self, lon, lat, lon_b, lat_b, opts)
    }

    /// Computes `f32` active region indices with optional explicit 1D bounds.
    pub fn active_rectilinear_frac_regions_with_bounds(
        &self,
        lon: &[f64],
        lat: &[f64],
        lon_b: Option<&[f64]>,
        lat_b: Option<&[f64]>,
        opts: MaskOptions,
    ) -> Result<Vec<usize>, CoreError> {
        fractional::active_rectilinear_frac_regions_with_bounds(self, lon, lat, lon_b, lat_b, opts)
    }

    /// Computes `f32` fractional overlap subset directly into `out` with optional explicit 1D bounds.
    #[expect(
        clippy::too_many_arguments,
        reason = "PreparedRegions f32 rectilinear fractional subset method preserves flat grid, bounds, active indices, and output slice"
    )]
    pub fn mask_rectilinear_3d_frac_subset_into_with_bounds(
        &self,
        lon: &[f64],
        lat: &[f64],
        lon_b: Option<&[f64]>,
        lat_b: Option<&[f64]>,
        opts: MaskOptions,
        active_indices: &[usize],
        out: &mut [f32],
    ) -> Result<(), CoreError> {
        fractional::mask_rectilinear_3d_frac_subset_into_with_bounds(
            self,
            lon,
            lat,
            lon_b,
            lat_b,
            opts,
            active_indices,
            out,
        )
    }

    /// Computes dense `f64` rectilinear fractional overlap weights directly into `out` with optional explicit 1D bounds.
    pub fn mask_rectilinear_3d_frac_f64_into_with_bounds(
        &self,
        lon: &[f64],
        lat: &[f64],
        lon_b: Option<&[f64]>,
        lat_b: Option<&[f64]>,
        opts: MaskOptions,
        out: &mut [f64],
    ) -> Result<(), CoreError> {
        fractional::mask_rectilinear_3d_frac_f64_into_with_bounds(
            self, lon, lat, lon_b, lat_b, opts, out,
        )
    }

    /// Computes `f64` active region indices with optional explicit 1D bounds.
    pub fn active_rectilinear_frac_f64_regions_with_bounds(
        &self,
        lon: &[f64],
        lat: &[f64],
        lon_b: Option<&[f64]>,
        lat_b: Option<&[f64]>,
        opts: MaskOptions,
    ) -> Result<Vec<usize>, CoreError> {
        fractional::active_rectilinear_frac_f64_regions_with_bounds(
            self, lon, lat, lon_b, lat_b, opts,
        )
    }

    /// Computes `f64` fractional overlap subset directly into `out` with optional explicit 1D bounds.
    #[expect(
        clippy::too_many_arguments,
        reason = "PreparedRegions f64 rectilinear fractional subset method preserves flat grid, bounds, active indices, and output slice"
    )]
    pub fn mask_rectilinear_3d_frac_f64_subset_into_with_bounds(
        &self,
        lon: &[f64],
        lat: &[f64],
        lon_b: Option<&[f64]>,
        lat_b: Option<&[f64]>,
        opts: MaskOptions,
        active_indices: &[usize],
        out: &mut [f64],
    ) -> Result<(), CoreError> {
        fractional::mask_rectilinear_3d_frac_f64_subset_into_with_bounds(
            self,
            lon,
            lat,
            lon_b,
            lat_b,
            opts,
            active_indices,
            out,
        )
    }

    /// Computes a 2D `i32` region-index mask (`-1` sentinel) over 1D rectilinear `(lon, lat)`
    /// filtered by `min_frac` analytical overlap threshold.
    pub fn mask_rectilinear_i32_min_frac(
        &self,
        lon: &[f64],
        lat: &[f64],
        min_frac: f64,
        opts: MaskOptions,
    ) -> Result<Vec<i32>, CoreError> {
        fractional::mask_rectilinear_i32_min_frac(self, lon, lat, min_frac, opts)
    }

    /// Computes a dense 3D `(region, lat, lon)` boolean (`0`/`1` `u8`) mask over 1D rectilinear `(lon, lat)`
    /// filtered by `min_frac` analytical overlap threshold.
    pub fn mask_rectilinear_3d_bool_min_frac(
        &self,
        lon: &[f64],
        lat: &[f64],
        min_frac: f64,
        opts: MaskOptions,
    ) -> Result<Vec<u8>, CoreError> {
        fractional::mask_rectilinear_3d_bool_min_frac(self, lon, lat, min_frac, opts)
    }

    /// Computes a dense 3D `(region, lat, lon)` boolean (`0`/`1` `u8`) mask filtered by `min_frac`
    /// directly into caller-allocated `out`.
    pub fn mask_rectilinear_3d_bool_min_frac_into(
        &self,
        lon: &[f64],
        lat: &[f64],
        min_frac: f64,
        opts: MaskOptions,
        out: &mut [u8],
    ) -> Result<(), CoreError> {
        fractional::mask_rectilinear_3d_bool_min_frac_into(self, lon, lat, min_frac, opts, out)
    }

    /// Detects active region indices satisfying `min_frac` over a 1D rectilinear `(lon, lat)` grid.
    pub fn active_rectilinear_min_frac_regions(
        &self,
        lon: &[f64],
        lat: &[f64],
        min_frac: f64,
        opts: MaskOptions,
    ) -> Result<Vec<usize>, CoreError> {
        fractional::active_rectilinear_min_frac_regions(self, lon, lat, min_frac, opts)
    }

    /// Rasterizes only `active_indices` regions filtered by `min_frac` directly into `out`.
    pub fn mask_rectilinear_3d_bool_min_frac_subset_into(
        &self,
        lon: &[f64],
        lat: &[f64],
        min_frac: f64,
        opts: MaskOptions,
        active_indices: &[usize],
        out: &mut [u8],
    ) -> Result<(), CoreError> {
        fractional::mask_rectilinear_3d_bool_min_frac_subset_into(
            self,
            lon,
            lat,
            min_frac,
            opts,
            active_indices,
            out,
        )
    }

    /// Computes a packed 3D `(active_region, lat, lon)` `0`/`1` `u8` mask filtered by `min_frac`.
    pub fn mask_rectilinear_3d_bool_min_frac_active(
        &self,
        lon: &[f64],
        lat: &[f64],
        min_frac: f64,
        opts: MaskOptions,
    ) -> Result<(Vec<usize>, Vec<u8>), CoreError> {
        fractional::mask_rectilinear_3d_bool_min_frac_active(self, lon, lat, min_frac, opts)
    }

    /// Computes a CSR sparse 3D boolean mask filtered by `min_frac`.
    pub fn mask_rectilinear_3d_sparse_min_frac(
        &self,
        lon: &[f64],
        lat: &[f64],
        min_frac: f64,
        opts: MaskOptions,
    ) -> Result<SparseMask3D, CoreError> {
        fractional::mask_rectilinear_3d_sparse_min_frac(self, lon, lat, min_frac, opts)
    }

    /// Computes a CSR sparse 3D `(region, lat, lon)` mask.
    pub fn mask_rectilinear_3d_sparse(
        &self,
        lon: &[f64],
        lat: &[f64],
        fractional: bool,
        opts: MaskOptions,
    ) -> Result<SparseMask3D, CoreError> {
        self.mask_rectilinear_3d_sparse_with_bounds(lon, lat, None, None, fractional, opts)
    }

    /// Computes a CSR sparse 3D `(region, lat, lon)` mask with optional explicit 1D bounds.
    pub fn mask_rectilinear_3d_sparse_with_bounds(
        &self,
        lon: &[f64],
        lat: &[f64],
        lon_b: Option<&[f64]>,
        lat_b: Option<&[f64]>,
        fractional: bool,
        opts: MaskOptions,
    ) -> Result<SparseMask3D, CoreError> {
        if fractional {
            if lon_b.is_some() || lat_b.is_some() {
                fractional::mask_rectilinear_3d_sparse_frac_with_bounds(
                    self, lon, lat, lon_b, lat_b, opts,
                )
            } else {
                fractional::mask_rectilinear_3d_sparse_frac(self, lon, lat, opts)
            }
        } else {
            if let Some(lb) = lon_b {
                let _ = fractional::validate_explicit_1d_bounds(lb, lon.len(), false)?;
            }
            if let Some(pb) = lat_b {
                let _ = fractional::validate_explicit_1d_bounds(pb, lat.len(), true)?;
            }
            scanline::mask_rectilinear_3d_sparse_bool(self, lon, lat, opts)
        }
    }

    /// Computes a 2D `i32` region-index mask over a 2D curvilinear `(nlat, nlon)` grid.
    pub fn mask_curvilinear_i32(
        &self,
        lon: &[f64],
        lat: &[f64],
        shape: (usize, usize),
        opts: MaskOptions,
    ) -> Result<Vec<i32>, CoreError> {
        unstructured::mask_curvilinear_i32(self, lon, lat, shape, opts)
    }

    /// Computes a dense 3D `(region, nlat, nlon)` boolean (`0`/`1` `u8`) mask over 2D curvilinear coordinates,
    /// preserving all overlapping regions.
    pub fn mask_curvilinear_3d_bool(
        &self,
        lon: &[f64],
        lat: &[f64],
        shape: (usize, usize),
        opts: MaskOptions,
    ) -> Result<Vec<u8>, CoreError> {
        unstructured::mask_curvilinear_3d_bool(self, lon, lat, shape, opts)
    }

    /// Computes a dense 3D `(region, nlat, nlon)` boolean (`0`/`1` `u8`) mask over 2D curvilinear coordinates
    /// directly into caller-allocated `out`, preserving all overlapping regions.
    pub fn mask_curvilinear_3d_bool_into(
        &self,
        lon: &[f64],
        lat: &[f64],
        shape: (usize, usize),
        opts: MaskOptions,
        out: &mut [u8],
    ) -> Result<(), CoreError> {
        unstructured::mask_curvilinear_3d_bool_into(self, lon, lat, shape, opts, out)
    }

    /// Detects active region indices over 2D curvilinear coordinates with early-exit scanning.
    pub fn active_curvilinear_bool_regions(
        &self,
        lon: &[f64],
        lat: &[f64],
        shape: (usize, usize),
        opts: MaskOptions,
    ) -> Result<Vec<usize>, CoreError> {
        unstructured::active_curvilinear_bool_regions(self, lon, lat, shape, opts)
    }

    /// Rasterizes 3D boolean (`0`/`1` `u8`) masks ONLY for `active_indices` directly into `out`.
    pub fn mask_curvilinear_3d_bool_subset_into(
        &self,
        lon: &[f64],
        lat: &[f64],
        shape: (usize, usize),
        opts: MaskOptions,
        active_indices: &[usize],
        out: &mut [u8],
    ) -> Result<(), CoreError> {
        unstructured::mask_curvilinear_3d_bool_subset_into(
            self,
            lon,
            lat,
            shape,
            opts,
            active_indices,
            out,
        )
    }

    /// Computes a packed 3D `(active_region, nlat, nlon)` boolean (`0`/`1` `u8`) mask over 2D curvilinear
    /// coordinates (`drop=True` native fast-path), skipping empty regions without R-tree rebuilds.
    pub fn mask_curvilinear_3d_bool_active(
        &self,
        lon: &[f64],
        lat: &[f64],
        shape: (usize, usize),
        opts: MaskOptions,
    ) -> Result<(Vec<usize>, Vec<u8>), CoreError> {
        unstructured::mask_curvilinear_3d_bool_active(self, lon, lat, shape, opts)
    }

    /// Computes an analytical 3D `(region, nlat, nlon)` `f32` fractional overlap mask over 2D
    /// curvilinear cell corner bounds `(lon_b, lat_b)` of shape `(nlat + 1, nlon + 1)`.
    pub fn mask_curvilinear_3d_frac(
        &self,
        lon_b: &[f64],
        lat_b: &[f64],
        shape: (usize, usize),
        opts: MaskOptions,
    ) -> Result<Vec<f32>, CoreError> {
        fractional::mask_curvilinear_3d_frac(self, lon_b, lat_b, shape, opts)
    }

    /// Computes an analytical 3D `(region, nlat, nlon)` `f32` fractional overlap mask over 2D
    /// curvilinear cell corner bounds `(lon_b, lat_b)` directly into `out`.
    pub fn mask_curvilinear_3d_frac_into(
        &self,
        lon_b: &[f64],
        lat_b: &[f64],
        shape: (usize, usize),
        opts: MaskOptions,
        out: &mut [f32],
    ) -> Result<(), CoreError> {
        fractional::mask_curvilinear_3d_frac_into(self, lon_b, lat_b, shape, opts, out)
    }

    /// Detects active (`f32` > 0.0 fractional overlap) region indices over 2D curvilinear bounds.
    pub fn active_curvilinear_frac_regions(
        &self,
        lon_b: &[f64],
        lat_b: &[f64],
        shape: (usize, usize),
        opts: MaskOptions,
    ) -> Result<Vec<usize>, CoreError> {
        fractional::active_curvilinear_frac_regions(self, lon_b, lat_b, shape, opts)
    }

    /// Computes `f32` analytical fractional overlap weights ONLY for `active_indices` directly into `out`.
    pub fn mask_curvilinear_3d_frac_subset_into(
        &self,
        lon_b: &[f64],
        lat_b: &[f64],
        shape: (usize, usize),
        opts: MaskOptions,
        active_indices: &[usize],
        out: &mut [f32],
    ) -> Result<(), CoreError> {
        fractional::mask_curvilinear_3d_frac_subset_into(
            self,
            lon_b,
            lat_b,
            shape,
            opts,
            active_indices,
            out,
        )
    }

    /// Computes a native `f64` analytical 3D `(region, nlat, nlon)` fractional overlap mask over 2D
    /// curvilinear cell corner bounds `(lon_b, lat_b)` of shape `(nlat + 1, nlon + 1)`.
    pub fn mask_curvilinear_3d_frac_f64(
        &self,
        lon_b: &[f64],
        lat_b: &[f64],
        shape: (usize, usize),
        opts: MaskOptions,
    ) -> Result<Vec<f64>, CoreError> {
        fractional::mask_curvilinear_3d_frac_f64(self, lon_b, lat_b, shape, opts)
    }

    /// Computes a native `f64` analytical 3D `(region, nlat, nlon)` fractional overlap mask over 2D
    /// curvilinear cell corner bounds `(lon_b, lat_b)` directly into `out`.
    pub fn mask_curvilinear_3d_frac_f64_into(
        &self,
        lon_b: &[f64],
        lat_b: &[f64],
        shape: (usize, usize),
        opts: MaskOptions,
        out: &mut [f64],
    ) -> Result<(), CoreError> {
        fractional::mask_curvilinear_3d_frac_f64_into(self, lon_b, lat_b, shape, opts, out)
    }

    /// Detects active (`f64` > 0.0 fractional overlap) region indices over 2D curvilinear bounds.
    pub fn active_curvilinear_frac_f64_regions(
        &self,
        lon_b: &[f64],
        lat_b: &[f64],
        shape: (usize, usize),
        opts: MaskOptions,
    ) -> Result<Vec<usize>, CoreError> {
        fractional::active_curvilinear_frac_f64_regions(self, lon_b, lat_b, shape, opts)
    }

    /// Computes native `f64` analytical fractional overlap weights ONLY for `active_indices` directly into `out`.
    pub fn mask_curvilinear_3d_frac_f64_subset_into(
        &self,
        lon_b: &[f64],
        lat_b: &[f64],
        shape: (usize, usize),
        opts: MaskOptions,
        active_indices: &[usize],
        out: &mut [f64],
    ) -> Result<(), CoreError> {
        fractional::mask_curvilinear_3d_frac_f64_subset_into(
            self,
            lon_b,
            lat_b,
            shape,
            opts,
            active_indices,
            out,
        )
    }

    /// Computes a packed `f32` 3D `(active_region, nlat, nlon)` fractional overlap mask over 2D
    /// curvilinear cell bounds (`drop=True` fast-path).
    pub fn mask_curvilinear_3d_frac_active(
        &self,
        lon_b: &[f64],
        lat_b: &[f64],
        shape: (usize, usize),
        opts: MaskOptions,
    ) -> Result<(Vec<usize>, Vec<f32>), CoreError> {
        fractional::mask_curvilinear_3d_frac_active(self, lon_b, lat_b, shape, opts)
    }

    /// Computes a native `f64` packed 3D `(active_region, nlat, nlon)` fractional overlap mask over 2D
    /// curvilinear cell bounds (`drop=True` fast-path).
    pub fn mask_curvilinear_3d_frac_f64_active(
        &self,
        lon_b: &[f64],
        lat_b: &[f64],
        shape: (usize, usize),
        opts: MaskOptions,
    ) -> Result<(Vec<usize>, Vec<f64>), CoreError> {
        fractional::mask_curvilinear_3d_frac_f64_active(self, lon_b, lat_b, shape, opts)
    }

    /// Computes a 2D `i32` region-index mask over 2D curvilinear cell bounds filtered by `min_frac`.
    pub fn mask_curvilinear_i32_min_frac(
        &self,
        lon_b: &[f64],
        lat_b: &[f64],
        shape: (usize, usize),
        min_frac: f64,
        opts: MaskOptions,
    ) -> Result<Vec<i32>, CoreError> {
        fractional::mask_curvilinear_i32_min_frac(self, lon_b, lat_b, shape, min_frac, opts)
    }

    /// Computes a 2D `i32` region-index mask over 2D curvilinear cell bounds filtered by `min_frac` directly into `out`.
    pub fn mask_curvilinear_i32_min_frac_into(
        &self,
        lon_b: &[f64],
        lat_b: &[f64],
        shape: (usize, usize),
        min_frac: f64,
        opts: MaskOptions,
        out: &mut [i32],
    ) -> Result<(), CoreError> {
        fractional::mask_curvilinear_i32_min_frac_into(
            self, lon_b, lat_b, shape, min_frac, opts, out,
        )
    }

    /// Computes a dense 3D boolean mask over 2D curvilinear cell bounds filtered by `min_frac`.
    pub fn mask_curvilinear_3d_bool_min_frac(
        &self,
        lon_b: &[f64],
        lat_b: &[f64],
        shape: (usize, usize),
        min_frac: f64,
        opts: MaskOptions,
    ) -> Result<Vec<u8>, CoreError> {
        fractional::mask_curvilinear_3d_bool_min_frac(self, lon_b, lat_b, shape, min_frac, opts)
    }

    /// Computes a dense 3D boolean mask over 2D curvilinear cell bounds filtered by `min_frac` directly into `out`.
    pub fn mask_curvilinear_3d_bool_min_frac_into(
        &self,
        lon_b: &[f64],
        lat_b: &[f64],
        shape: (usize, usize),
        min_frac: f64,
        opts: MaskOptions,
        out: &mut [u8],
    ) -> Result<(), CoreError> {
        fractional::mask_curvilinear_3d_bool_min_frac_into(
            self, lon_b, lat_b, shape, min_frac, opts, out,
        )
    }

    /// Detects active region indices satisfying `min_frac` over 2D curvilinear cell bounds.
    pub fn active_curvilinear_min_frac_regions(
        &self,
        lon_b: &[f64],
        lat_b: &[f64],
        shape: (usize, usize),
        min_frac: f64,
        opts: MaskOptions,
    ) -> Result<Vec<usize>, CoreError> {
        fractional::active_curvilinear_min_frac_regions(self, lon_b, lat_b, shape, min_frac, opts)
    }

    /// Rasterizes `min_frac`-filtered masks ONLY for `active_indices` directly into `out`.
    #[expect(
        clippy::too_many_arguments,
        reason = "PreparedRegions curvilinear min-fraction subset method preserves flat corner bounds, shape, threshold, active indices, and output slice"
    )]
    pub fn mask_curvilinear_3d_bool_min_frac_subset_into(
        &self,
        lon_b: &[f64],
        lat_b: &[f64],
        shape: (usize, usize),
        min_frac: f64,
        opts: MaskOptions,
        active_indices: &[usize],
        out: &mut [u8],
    ) -> Result<(), CoreError> {
        fractional::mask_curvilinear_3d_bool_min_frac_subset_into(
            self,
            lon_b,
            lat_b,
            shape,
            min_frac,
            opts,
            active_indices,
            out,
        )
    }

    /// Computes a packed 3D boolean mask over 2D curvilinear cell bounds filtered by `min_frac`.
    pub fn mask_curvilinear_3d_bool_min_frac_active(
        &self,
        lon_b: &[f64],
        lat_b: &[f64],
        shape: (usize, usize),
        min_frac: f64,
        opts: MaskOptions,
    ) -> Result<(Vec<usize>, Vec<u8>), CoreError> {
        fractional::mask_curvilinear_3d_bool_min_frac_active(
            self, lon_b, lat_b, shape, min_frac, opts,
        )
    }

    /// Computes a native `f64` analytical 2D `(region, ncells)` fractional overlap mask from explicit
    /// quadrilateral corners `quads` (`n_cells * 8` flat `[lon0, lat0, ..., lon3, lat3]`).
    pub fn mask_quads_3d_frac_f64_into(
        &self,
        quads: &[f64],
        n_cells: usize,
        opts: MaskOptions,
        out: &mut [f64],
    ) -> Result<(), CoreError> {
        fractional::mask_quads_3d_frac_f64_into(self, quads, n_cells, opts, out)
    }

    /// Computes a 1D `i32` region-index mask over unstructured `(ncells,)` coordinates.
    pub fn mask_unstructured_i32(
        &self,
        lon: &[f64],
        lat: &[f64],
        opts: MaskOptions,
    ) -> Result<Vec<i32>, CoreError> {
        unstructured::mask_unstructured_i32(self, lon, lat, opts)
    }

    /// Computes a dense 2D `(region, ncells)` boolean (`0`/`1` `u8`) mask over 1D unstructured coordinates,
    /// preserving all overlapping regions.
    pub fn mask_unstructured_3d_bool(
        &self,
        lon: &[f64],
        lat: &[f64],
        opts: MaskOptions,
    ) -> Result<Vec<u8>, CoreError> {
        unstructured::mask_unstructured_3d_bool(self, lon, lat, opts)
    }

    /// Computes a dense 2D `(region, ncells)` boolean (`0`/`1` `u8`) mask over 1D unstructured coordinates
    /// directly into caller-allocated `out`, preserving all overlapping regions.
    pub fn mask_unstructured_3d_bool_into(
        &self,
        lon: &[f64],
        lat: &[f64],
        opts: MaskOptions,
        out: &mut [u8],
    ) -> Result<(), CoreError> {
        unstructured::mask_unstructured_3d_bool_into(self, lon, lat, opts, out)
    }

    /// Returns active (non-empty) region indices over 1D unstructured coordinates in O(n_regions)
    /// memory without allocating a dense 2D mask array.
    pub fn active_unstructured_regions(
        &self,
        lon: &[f64],
        lat: &[f64],
        opts: MaskOptions,
    ) -> Result<Vec<usize>, CoreError> {
        unstructured::active_unstructured_bool_regions(self, lon, lat, opts)
    }

    /// Computes a packed 2D `(active_region, ncells)` boolean (`0`/`1` `u8`) mask over 1D unstructured
    /// coordinates (`drop=True` native fast-path), skipping empty regions without R-tree rebuilds.
    pub fn mask_unstructured_3d_bool_active(
        &self,
        lon: &[f64],
        lat: &[f64],
        opts: MaskOptions,
    ) -> Result<(Vec<usize>, Vec<u8>), CoreError> {
        unstructured::mask_unstructured_3d_bool_active(self, lon, lat, opts)
    }

    /// Executes a fused regional weighted reduction directly from raw `(leading, lat, lon)` data.
    #[expect(
        clippy::too_many_arguments,
        reason = "PreparedRegions f64 rectilinear reduction method preserves flat data, grid, weight, and reduction parameters"
    )]
    pub fn reduce_rectilinear_f64(
        &self,
        data: &[f64],
        leading_len: usize,
        lon: &[f64],
        lat: &[f64],
        weights: Option<&[f64]>,
        kind: ReductionKind,
        opts: MaskOptions,
    ) -> Result<Vec<f64>, CoreError> {
        reduce::reduce_rectilinear_f64(self, data, leading_len, lon, lat, weights, kind, opts)
    }

    /// Executes a fused regional weighted reduction from raw `(leading, lat, lon)` `f32` data.
    #[expect(
        clippy::too_many_arguments,
        reason = "PreparedRegions f32 rectilinear reduction method preserves flat data, grid, weight, and reduction parameters"
    )]
    pub fn reduce_rectilinear_f32(
        &self,
        data: &[f32],
        leading_len: usize,
        lon: &[f64],
        lat: &[f64],
        weights: Option<&[f64]>,
        kind: ReductionKind,
        opts: MaskOptions,
    ) -> Result<Vec<f64>, CoreError> {
        reduce::reduce_rectilinear_f32(self, data, leading_len, lon, lat, weights, kind, opts)
    }

    /// Builds a reusable sparse reduction plan over a 1D rectilinear grid.
    pub fn build_rectilinear_reduction_plan(
        &self,
        lon: &[f64],
        lat: &[f64],
        weights: Option<&[f64]>,
        fractional: bool,
        cos_lat: bool,
        opts: MaskOptions,
    ) -> Result<ReductionPlan, CoreError> {
        ReductionPlan::build_rectilinear(self, lon, lat, weights, fractional, cos_lat, opts)
    }

    /// Builds a reusable sparse reduction plan over a 1D rectilinear grid with optional explicit bounds.
    #[expect(
        clippy::too_many_arguments,
        reason = "PreparedRegions rectilinear reduction plan builder preserves flat grid, optional bounds, weights, and mask options"
    )]
    pub fn build_rectilinear_reduction_plan_with_bounds(
        &self,
        lon: &[f64],
        lat: &[f64],
        lon_b: Option<&[f64]>,
        lat_b: Option<&[f64]>,
        weights: Option<&[f64]>,
        fractional: bool,
        cos_lat: bool,
        opts: MaskOptions,
    ) -> Result<ReductionPlan, CoreError> {
        ReductionPlan::build_rectilinear_with_bounds(
            self, lon, lat, lon_b, lat_b, weights, fractional, cos_lat, opts,
        )
    }

    /// Builds a reusable sparse reduction plan over 1D unstructured `(ncells,)` coordinates.
    pub fn build_unstructured_reduction_plan(
        &self,
        lon: &[f64],
        lat: &[f64],
        weights: Option<&[f64]>,
        cos_lat: bool,
        opts: MaskOptions,
    ) -> Result<ReductionPlan, CoreError> {
        ReductionPlan::build_unstructured(self, lon, lat, weights, cos_lat, opts)
    }

    /// Builds a reusable sparse reduction plan over 2D curvilinear `(nlat, nlon)` coordinates.
    pub fn build_curvilinear_reduction_plan(
        &self,
        lon: &[f64],
        lat: &[f64],
        shape: (usize, usize),
        weights: Option<&[f64]>,
        cos_lat: bool,
        opts: MaskOptions,
    ) -> Result<ReductionPlan, CoreError> {
        ReductionPlan::build_curvilinear(self, lon, lat, shape, weights, cos_lat, opts)
    }

    /// Builds a reusable sparse analytical fractional reduction plan over 2D curvilinear
    /// `(nlat + 1, nlon + 1)` cell bounds `(lon_b, lat_b)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "PreparedRegions curvilinear fractional reduction plan builder preserves flat corner bounds, shape, weights, and mask options"
    )]
    pub fn build_curvilinear_frac_reduction_plan(
        &self,
        lon_b: &[f64],
        lat_b: &[f64],
        shape: (usize, usize),
        weights: Option<&[f64]>,
        cos_lat: bool,
        use_cell_area: bool,
        opts: MaskOptions,
    ) -> Result<ReductionPlan, CoreError> {
        ReductionPlan::build_curvilinear_frac(
            self,
            lon_b,
            lat_b,
            shape,
            weights,
            cos_lat,
            use_cell_area,
            opts,
        )
    }

    /// Computes a 1D `i32` region-index mask (`-1` sentinel) over HEALPix pixels (`nest = true|false`,
    /// full-sky or `cell_ids` subset) without allocating full-sky `lon`/`lat` arrays.
    pub fn mask_healpix_i32(
        &self,
        nside: u64,
        nest: bool,
        cell_ids: Option<&[u64]>,
        opts: MaskOptions,
    ) -> Result<Vec<i32>, CoreError> {
        healpix::mask_healpix_i32(self, nside, nest, cell_ids, opts)
    }

    /// Computes a 1D `i32` HEALPix region-index mask directly into caller-allocated `out`.
    pub fn mask_healpix_i32_into(
        &self,
        nside: u64,
        nest: bool,
        cell_ids: Option<&[u64]>,
        opts: MaskOptions,
        out: &mut [i32],
    ) -> Result<(), CoreError> {
        healpix::mask_healpix_i32_into(self, nside, nest, cell_ids, opts, out)
    }

    /// Computes a dense 2D `(region, ncells)` boolean (`0`/`1` `u8`) mask over HEALPix pixels,
    /// preserving all overlapping regions without allocating full-sky `lon`/`lat` arrays.
    pub fn mask_healpix_3d_bool(
        &self,
        nside: u64,
        nest: bool,
        cell_ids: Option<&[u64]>,
        opts: MaskOptions,
    ) -> Result<Vec<u8>, CoreError> {
        healpix::mask_healpix_3d_bool(self, nside, nest, cell_ids, opts)
    }

    /// Computes a dense 2D `(region, ncells)` boolean (`0`/`1` `u8`) mask over HEALPix pixels
    /// directly into caller-allocated `out`, preserving all overlapping regions.
    pub fn mask_healpix_3d_bool_into(
        &self,
        nside: u64,
        nest: bool,
        cell_ids: Option<&[u64]>,
        opts: MaskOptions,
        out: &mut [u8],
    ) -> Result<(), CoreError> {
        healpix::mask_healpix_3d_bool_into(self, nside, nest, cell_ids, opts, out)
    }

    /// Returns active (non-empty) region indices over HEALPix pixels in O(n_regions) memory
    /// without allocating a dense 2D mask array.
    pub fn active_healpix_regions(
        &self,
        nside: u64,
        nest: bool,
        cell_ids: Option<&[u64]>,
        opts: MaskOptions,
    ) -> Result<Vec<usize>, CoreError> {
        healpix::active_healpix_bool_regions(self, nside, nest, cell_ids, opts)
    }

    /// Computes a packed 2D `(active_region, ncells)` boolean (`0`/`1` `u8`) mask over HEALPix
    /// pixels (`drop=True` fast-path).
    pub fn mask_healpix_3d_bool_active(
        &self,
        nside: u64,
        nest: bool,
        cell_ids: Option<&[u64]>,
        opts: MaskOptions,
    ) -> Result<(Vec<usize>, Vec<u8>), CoreError> {
        healpix::mask_healpix_3d_bool_active(self, nside, nest, cell_ids, opts)
    }

    /// Computes dense bitpacked `(ceil(n_regions/8), n_lat, n_lon)` `u8` mask over 1D rectilinear grids.
    pub fn mask_rectilinear_3d_bitpacked(
        &self,
        lon: &[f64],
        lat: &[f64],
        min_frac: Option<f64>,
        opts: MaskOptions,
    ) -> Result<Vec<u8>, CoreError> {
        bitpack::mask_rectilinear_3d_bitpacked(self, lon, lat, min_frac, opts)
    }

    /// Computes active-only (`drop=True`) bitpacked mask over 1D rectilinear grids.
    pub fn mask_rectilinear_3d_bitpacked_active(
        &self,
        lon: &[f64],
        lat: &[f64],
        min_frac: Option<f64>,
        opts: MaskOptions,
    ) -> Result<(Vec<usize>, Vec<u8>), CoreError> {
        bitpack::mask_rectilinear_3d_bitpacked_active(self, lon, lat, min_frac, opts)
    }

    /// Computes dense bitpacked mask over 2D curvilinear grids.
    pub fn mask_curvilinear_3d_bitpacked(
        &self,
        lon: &[f64],
        lat: &[f64],
        bounds_2d: Option<(&[f64], &[f64])>,
        shape: (usize, usize),
        min_frac: Option<f64>,
        opts: MaskOptions,
    ) -> Result<Vec<u8>, CoreError> {
        bitpack::mask_curvilinear_3d_bitpacked(self, lon, lat, bounds_2d, shape, min_frac, opts)
    }

    /// Computes active-only (`drop=True`) bitpacked mask over 2D curvilinear grids.
    pub fn mask_curvilinear_3d_bitpacked_active(
        &self,
        lon: &[f64],
        lat: &[f64],
        bounds_2d: Option<(&[f64], &[f64])>,
        shape: (usize, usize),
        min_frac: Option<f64>,
        opts: MaskOptions,
    ) -> Result<(Vec<usize>, Vec<u8>), CoreError> {
        bitpack::mask_curvilinear_3d_bitpacked_active(
            self, lon, lat, bounds_2d, shape, min_frac, opts,
        )
    }

    /// Computes dense bitpacked mask over 1D unstructured points.
    pub fn mask_unstructured_3d_bitpacked(
        &self,
        lon: &[f64],
        lat: &[f64],
        opts: MaskOptions,
    ) -> Result<Vec<u8>, CoreError> {
        bitpack::mask_unstructured_3d_bitpacked(self, lon, lat, opts)
    }

    /// Computes active-only (`drop=True`) bitpacked mask over 1D unstructured points.
    pub fn mask_unstructured_3d_bitpacked_active(
        &self,
        lon: &[f64],
        lat: &[f64],
        opts: MaskOptions,
    ) -> Result<(Vec<usize>, Vec<u8>), CoreError> {
        bitpack::mask_unstructured_3d_bitpacked_active(self, lon, lat, opts)
    }

    /// Computes dense bitpacked mask over HEALPix pixels.
    pub fn mask_healpix_3d_bitpacked(
        &self,
        nside: u64,
        nest: bool,
        cell_ids: Option<&[u64]>,
        opts: MaskOptions,
    ) -> Result<Vec<u8>, CoreError> {
        bitpack::mask_healpix_3d_bitpacked(self, nside, nest, cell_ids, opts)
    }

    /// Computes active-only (`drop=True`) bitpacked mask over HEALPix pixels.
    pub fn mask_healpix_3d_bitpacked_active(
        &self,
        nside: u64,
        nest: bool,
        cell_ids: Option<&[u64]>,
        opts: MaskOptions,
    ) -> Result<(Vec<usize>, Vec<u8>), CoreError> {
        bitpack::mask_healpix_3d_bitpacked_active(self, nside, nest, cell_ids, opts)
    }

    /// Evaluates point-in-region containment and optional nearest-boundary snapping for `(lons, lats)`.
    pub fn mask_points_i32_with_distance(
        &self,
        lons: &[f64],
        lats: &[f64],
        nearest: bool,
        max_distance_km: Option<f64>,
        planar_metric: bool,
        opts: MaskOptions,
    ) -> Result<(Vec<i32>, Vec<f64>), CoreError> {
        points::mask_points_i32_with_distance(
            self,
            lons,
            lats,
            nearest,
            max_distance_km,
            planar_metric,
            opts,
        )
    }

    /// Builds a reusable sparse reduction plan over HEALPix pixels (`nest = true|false`,
    /// full-sky or `cell_ids` subset) without allocating full-sky `lon`/`lat` arrays.
    pub fn build_healpix_reduction_plan(
        &self,
        nside: u64,
        nest: bool,
        cell_ids: Option<&[u64]>,
        weights: Option<&[f64]>,
        cos_lat: bool,
        opts: MaskOptions,
    ) -> Result<ReductionPlan, CoreError> {
        ReductionPlan::build_healpix(self, nside, nest, cell_ids, weights, cos_lat, opts)
    }
}
