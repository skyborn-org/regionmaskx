from __future__ import annotations

from typing import Any, Sequence, overload

import numpy as np
from numpy.typing import NDArray

__version__: str
PAR_WORK_THRESHOLD: int

class SparseMask3D:
    @property
    def n_regions(self) -> int: ...
    @property
    def n_lat(self) -> int: ...
    @property
    def n_lon(self) -> int: ...
    @property
    def nnz(self) -> int: ...
    @property
    def is_fractional(self) -> bool: ...
    @property
    def indptr(self) -> NDArray[np.uintp]: ...
    @property
    def cell_indices(self) -> NDArray[np.uint32]: ...
    @property
    def weights(self) -> NDArray[np.float32] | None: ...
    def to_dense_bool(self) -> NDArray[np.bool_]: ...
    def to_dense_frac(self) -> NDArray[np.float32]: ...
    def reduce(
        self,
        data: NDArray[np.float32] | NDArray[np.float64],
        weights: NDArray[np.float32] | NDArray[np.float64] | None = None,
        kind: str = "mean",
        ddof: int = 0,
        q: float | None = None,
        parallel: bool = True,
    ) -> NDArray[np.float64]: ...

class ReductionPlan:
    @classmethod
    def from_dense_mask_i32(
        cls,
        mask: NDArray[np.int32],
        spatial_shape: Sequence[int],
        region_numbers: Sequence[int],
        fill_value: int = -1,
        lat: NDArray[np.float32] | NDArray[np.float64] | None = None,
        weights: NDArray[np.float32] | NDArray[np.float64] | None = None,
        cos_lat: bool = False,
    ) -> ReductionPlan: ...
    @classmethod
    def from_dense_mask_3d_bool(
        cls,
        mask: NDArray[np.bool_],
        spatial_shape: Sequence[int],
        lat: NDArray[np.float32] | NDArray[np.float64] | None = None,
        weights: NDArray[np.float32] | NDArray[np.float64] | None = None,
        cos_lat: bool = False,
    ) -> ReductionPlan: ...
    @classmethod
    def from_dense_mask_3d_f64(
        cls,
        mask: NDArray[np.float64],
        spatial_shape: Sequence[int],
        lat: NDArray[np.float32] | NDArray[np.float64] | None = None,
        weights: NDArray[np.float32] | NDArray[np.float64] | None = None,
        cos_lat: bool = False,
    ) -> ReductionPlan: ...
    @classmethod
    def from_bitpacked_mask(
        cls,
        packed: NDArray[np.uint8],
        n_regions: int,
        grid_kind: str = "rectilinear",
        lat: NDArray[np.float32] | NDArray[np.float64] | None = None,
        weights: NDArray[np.float32] | NDArray[np.float64] | None = None,
        cos_lat: bool = False,
    ) -> ReductionPlan: ...
    @classmethod
    def from_sparse_mask(
        cls,
        sparse: SparseMask3D,
        grid_kind: str = "rectilinear",
        lat: NDArray[np.float32] | NDArray[np.float64] | None = None,
        weights: NDArray[np.float32] | NDArray[np.float64] | None = None,
        cos_lat: bool = False,
        active_rows: Sequence[int] | None = None,
    ) -> ReductionPlan: ...
    def to_rmxp_bytes(self, meta_json: str | bytes = "{}") -> bytes: ...
    @classmethod
    def from_rmxp_bytes(
        cls,
        data: bytes | bytearray | memoryview | Any,
        grid_kind: str = "unknown",
        grid_shape: Sequence[int] | None = None,
    ) -> tuple[ReductionPlan, str]: ...
    @property
    def n_regions(self) -> int: ...
    @property
    def n_cells(self) -> int: ...
    @property
    def nnz(self) -> int: ...
    @property
    def grid_kind(self) -> str: ...
    @property
    def grid_shape(self) -> list[int]: ...
    @property
    def indptr(self) -> NDArray[np.uintp]: ...
    @property
    def cell_indices(self) -> NDArray[np.uint32]: ...
    @property
    def weights(self) -> NDArray[np.float64]: ...
    @property
    def region_total_weights(self) -> NDArray[np.float64]: ...
    def reduce(
        self,
        data: NDArray[np.float32] | NDArray[np.float64],
        kind: str = "mean",
        ddof: int = 0,
        q: float | None = None,
        min_valid_frac: float | None = None,
        parallel: bool = True,
    ) -> NDArray[np.float64]: ...
    def reduce_multi(
        self,
        data: NDArray[np.float32] | NDArray[np.float64],
        kinds: list[str],
        ddof: int = 0,
        min_valid_frac: float | None = None,
        parallel: bool = True,
    ) -> NDArray[np.float64]: ...
    def partial_mean(
        self,
        data: NDArray[np.float32] | NDArray[np.float64],
        parallel: bool = True,
    ) -> NDArray[np.float64]: ...
    def reduce_arg_extrema(
        self,
        data: NDArray[np.float32] | NDArray[np.float64],
        is_max: bool = True,
        min_valid_frac: float | None = None,
        parallel: bool = True,
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]: ...
    def slice_rectilinear(
        self,
        row_start: int,
        row_end: int,
        col_start: int,
        col_end: int,
    ) -> ReductionPlan: ...
    def value_counts(
        self,
        data: NDArray[Any],
        nodata: int | None = None,
        normalize: bool = False,
        min_valid_frac: float | None = None,
        parallel: bool = True,
    ) -> Any: ...
    def majority(
        self,
        data: NDArray[Any],
        nodata: int | None = None,
        min_valid_frac: float | None = None,
        parallel: bool = True,
    ) -> NDArray[np.float64]: ...

class PreparedRegions:
    def __len__(self) -> int: ...
    @property
    def numbers(self) -> list[int]: ...
    @property
    def names(self) -> list[str]: ...
    @property
    def abbrevs(self) -> list[str]: ...
    @property
    def iso_a3s(self) -> list[str | None]: ...
    @property
    def bboxes(self) -> list[tuple[float, float, float, float]]: ...
    @property
    def centroids(self) -> list[tuple[float, float]]: ...
    def has_overlap(self) -> bool: ...
    def ring_coords(self, region_idx: int) -> list[list[tuple[list[float], list[float]]]]: ...
    @classmethod
    def from_geo_interfaces(
        cls,
        geoms: Sequence[Any],
        numbers: Sequence[int],
        names: Sequence[str],
        abbrevs: Sequence[str],
        iso_a3s: Sequence[str | None] | None = None,
        gcj02: bool = False,
    ) -> PreparedRegions: ...
    @classmethod
    def from_wkb(
        cls,
        wkb_list: Sequence[bytes],
        numbers: Sequence[int],
        names: Sequence[str],
        abbrevs: Sequence[str],
        iso_a3s: Sequence[str | None] | None = None,
        gcj02: bool = False,
    ) -> PreparedRegions: ...
    @classmethod
    def from_geojson(
        cls,
        geojson_str: str,
        number_col: str | None = None,
        name_col: str | None = None,
        abbrev_col: str | None = None,
        iso_col: str | None = None,
        gcj02: bool = False,
    ) -> tuple[PreparedRegions, dict[str, list[str | None]]]: ...
    @classmethod
    def from_shapefile(
        cls,
        path: str,
        number_col: str | None = None,
        name_col: str | None = None,
        abbrev_col: str | None = None,
        iso_col: str | None = None,
        gcj02: bool = False,
    ) -> tuple[PreparedRegions, dict[str, list[str | None]]]: ...
    @classmethod
    def from_fgb(
        cls,
        path: str,
        bbox: tuple[float, float, float, float] | Sequence[float] | None = None,
        number_col: str | None = None,
        name_col: str | None = None,
        abbrev_col: str | None = None,
        iso_col: str | None = None,
        gcj02: bool = False,
    ) -> tuple[PreparedRegions, str | None, dict[str, list[str | None]]]: ...
    @classmethod
    def from_geoarrow(
        cls,
        obj: Any,
        geom_col: str | None = None,
        number_col: str | None = None,
        name_col: str | None = None,
        abbrev_col: str | None = None,
        iso_col: str | None = None,
        gcj02: bool = False,
    ) -> tuple[PreparedRegions, str | None, dict[str, list[str | None]]]: ...
    def subset(self, indices: Sequence[int]) -> PreparedRegions: ...
    def union(self, other: PreparedRegions, numbers: Sequence[int]) -> PreparedRegions: ...
    @classmethod
    def from_mask_2d(
        cls,
        mask: NDArray[np.int32],
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        lon_b: NDArray[np.float64] | None = None,
        lat_b: NDArray[np.float64] | None = None,
        fill_value: int = -1,
        simplify_tol: float | None = None,
    ) -> tuple[list[int], PreparedRegions]: ...
    def mask_rectilinear_i16(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        map_numbers: bool = True,
        fill_value: int = -1,
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
        min_frac: float | None = None,
    ) -> NDArray[np.int16]: ...
    def mask_rectilinear_i32(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        map_numbers: bool = True,
        fill_value: int = -1,
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
        min_frac: float | None = None,
    ) -> NDArray[np.int32]: ...
    def mask_rectilinear_f64(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        map_numbers: bool = True,
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
        min_frac: float | None = None,
    ) -> NDArray[np.float64]: ...
    def mask_rectilinear_3d_bool(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
        min_frac: float | None = None,
    ) -> NDArray[np.bool_]: ...
    def mask_rectilinear_3d_frac(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
        lon_b: NDArray[np.float64] | None = None,
        lat_b: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float32]: ...
    def mask_rectilinear_3d_sparse(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
        min_frac: float | None = None,
        lon_b: NDArray[np.float64] | None = None,
        lat_b: NDArray[np.float64] | None = None,
    ) -> SparseMask3D: ...
    def active_rectilinear_regions(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
        min_frac: float | None = None,
    ) -> list[int]: ...
    def active_rectilinear_frac_regions(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
        lon_b: NDArray[np.float64] | None = None,
        lat_b: NDArray[np.float64] | None = None,
        f64: bool = False,
    ) -> list[int]: ...
    def active_curvilinear_regions(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
        min_frac: float | None = None,
    ) -> list[int]: ...
    def active_curvilinear_frac_regions(
        self,
        lon: NDArray[np.float64] | None = None,
        lat: NDArray[np.float64] | None = None,
        lon_b: NDArray[np.float64] | None = None,
        lat_b: NDArray[np.float64] | None = None,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
        f64: bool = False,
    ) -> list[int]: ...
    def active_unstructured_regions(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
    ) -> list[int]: ...
    def active_healpix_regions(
        self,
        nside: int,
        nest: bool = True,
        cell_ids: NDArray[np.uint64] | None = None,
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
    ) -> list[int]: ...
    def mask_rectilinear_3d_bool_active(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
        min_frac: float | None = None,
    ) -> tuple[list[int], NDArray[np.bool_]]: ...
    def mask_rectilinear_3d_frac_active(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
        lon_b: NDArray[np.float64] | None = None,
        lat_b: NDArray[np.float64] | None = None,
    ) -> tuple[list[int], NDArray[np.float32]]: ...
    def mask_rectilinear_3d_frac_f64(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
        lon_b: NDArray[np.float64] | None = None,
        lat_b: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]: ...
    def mask_rectilinear_3d_frac_f64_active(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
        lon_b: NDArray[np.float64] | None = None,
        lat_b: NDArray[np.float64] | None = None,
    ) -> tuple[list[int], NDArray[np.float64]]: ...
    def mask_curvilinear_3d_frac(
        self,
        lon: NDArray[np.float64] | None = None,
        lat: NDArray[np.float64] | None = None,
        lon_b: NDArray[np.float64] | None = None,
        lat_b: NDArray[np.float64] | None = None,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
    ) -> NDArray[np.float32]: ...
    def mask_curvilinear_3d_frac_f64(
        self,
        lon: NDArray[np.float64] | None = None,
        lat: NDArray[np.float64] | None = None,
        lon_b: NDArray[np.float64] | None = None,
        lat_b: NDArray[np.float64] | None = None,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
    ) -> NDArray[np.float64]: ...
    def mask_curvilinear_3d_frac_active(
        self,
        lon: NDArray[np.float64] | None = None,
        lat: NDArray[np.float64] | None = None,
        lon_b: NDArray[np.float64] | None = None,
        lat_b: NDArray[np.float64] | None = None,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
    ) -> tuple[list[int], NDArray[np.float32]]: ...
    def mask_curvilinear_3d_frac_f64_active(
        self,
        lon: NDArray[np.float64] | None = None,
        lat: NDArray[np.float64] | None = None,
        lon_b: NDArray[np.float64] | None = None,
        lat_b: NDArray[np.float64] | None = None,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
    ) -> tuple[list[int], NDArray[np.float64]]: ...
    def mask_curvilinear_i16(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        map_numbers: bool = True,
        fill_value: int = -1,
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
        min_frac: float | None = None,
    ) -> NDArray[np.int16]: ...
    def mask_curvilinear_i32(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        map_numbers: bool = True,
        fill_value: int = -1,
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
        min_frac: float | None = None,
    ) -> NDArray[np.int32]: ...
    def mask_curvilinear_f64(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        map_numbers: bool = True,
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
        min_frac: float | None = None,
    ) -> NDArray[np.float64]: ...
    def mask_unstructured_i16(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        map_numbers: bool = True,
        fill_value: int = -1,
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
    ) -> NDArray[np.int16]: ...
    def mask_unstructured_i32(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        map_numbers: bool = True,
        fill_value: int = -1,
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
    ) -> NDArray[np.int32]: ...
    def mask_unstructured_f64(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        map_numbers: bool = True,
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
    ) -> NDArray[np.float64]: ...
    def mask_curvilinear_3d_bool(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
        min_frac: float | None = None,
    ) -> NDArray[np.bool_]: ...
    def mask_unstructured_3d_bool(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
    ) -> NDArray[np.bool_]: ...
    def mask_curvilinear_3d_bool_active(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
        min_frac: float | None = None,
    ) -> tuple[list[int], NDArray[np.bool_]]: ...
    def mask_unstructured_3d_bool_active(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
    ) -> tuple[list[int], NDArray[np.bool_]]: ...
    def mask_healpix_i16(
        self,
        nside: int,
        nest: bool = True,
        cell_ids: NDArray[Any] | None = None,
        map_numbers: bool = True,
        fill_value: int = -1,
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
    ) -> NDArray[np.int16]: ...
    def mask_healpix_i32(
        self,
        nside: int,
        nest: bool = True,
        cell_ids: NDArray[Any] | None = None,
        map_numbers: bool = True,
        fill_value: int = -1,
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
    ) -> NDArray[np.int32]: ...
    def mask_healpix_f64(
        self,
        nside: int,
        nest: bool = True,
        cell_ids: NDArray[Any] | None = None,
        map_numbers: bool = True,
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
    ) -> NDArray[np.float64]: ...
    def mask_healpix_3d_bool(
        self,
        nside: int,
        nest: bool = True,
        cell_ids: NDArray[Any] | None = None,
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
    ) -> NDArray[np.bool_]: ...
    def mask_healpix_3d_bool_active(
        self,
        nside: int,
        nest: bool = True,
        cell_ids: NDArray[Any] | None = None,
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
    ) -> tuple[list[int], NDArray[np.bool_]]: ...
    def reduce_rectilinear(
        self,
        data: NDArray[np.float32] | NDArray[np.float64],
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        weights: NDArray[np.float32] | NDArray[np.float64] | None = None,
        kind: str = "mean",
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        ddof: int = 0,
        q: float | None = None,
        min_valid_frac: float | None = None,
        parallel: bool = True,
    ) -> NDArray[np.float64]: ...
    def reduce_unstructured(
        self,
        data: NDArray[np.float32] | NDArray[np.float64],
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        weights: NDArray[np.float32] | NDArray[np.float64] | None = None,
        kind: str = "mean",
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        ddof: int = 0,
        q: float | None = None,
        min_valid_frac: float | None = None,
        parallel: bool = True,
    ) -> NDArray[np.float64]: ...
    def reduce_curvilinear(
        self,
        data: NDArray[np.float32] | NDArray[np.float64],
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        weights: NDArray[np.float32] | NDArray[np.float64] | None = None,
        kind: str = "mean",
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        ddof: int = 0,
        q: float | None = None,
        min_valid_frac: float | None = None,
        parallel: bool = True,
    ) -> NDArray[np.float64]: ...
    def compile_rectilinear_plan(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        weights: NDArray[np.float32] | NDArray[np.float64] | None = None,
        fractional: bool = False,
        cos_lat: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
        lon_b: NDArray[np.float64] | None = None,
        lat_b: NDArray[np.float64] | None = None,
    ) -> ReductionPlan: ...
    def compile_curvilinear_plan(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        weights: NDArray[np.float32] | NDArray[np.float64] | None = None,
        cos_lat: bool = False,
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
    ) -> ReductionPlan: ...
    def compile_curvilinear_frac_plan(
        self,
        lon: NDArray[np.float64] | None = None,
        lat: NDArray[np.float64] | None = None,
        lon_b: NDArray[np.float64] | None = None,
        lat_b: NDArray[np.float64] | None = None,
        weights: NDArray[np.float32] | NDArray[np.float64] | None = None,
        cos_lat: bool = False,
        use_cell_area: bool = True,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
    ) -> ReductionPlan: ...
    def compile_unstructured_plan(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        weights: NDArray[np.float32] | NDArray[np.float64] | None = None,
        cos_lat: bool = False,
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
    ) -> ReductionPlan: ...
    def compile_healpix_plan(
        self,
        nside: int,
        nest: bool = True,
        cell_ids: NDArray[Any] | None = None,
        weights: NDArray[np.float32] | NDArray[np.float64] | None = None,
        cos_lat: bool = False,
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
    ) -> ReductionPlan: ...
    def reduce_healpix(
        self,
        data: NDArray[np.float32] | NDArray[np.float64],
        nside: int,
        nest: bool = True,
        cell_ids: NDArray[Any] | None = None,
        weights: NDArray[np.float32] | NDArray[np.float64] | None = None,
        kind: str = "mean",
        edge_rule: str = "regionmask",
        use_overlap_resolution: bool = True,
        ddof: int = 0,
        q: float | None = None,
        min_valid_frac: float | None = None,
        parallel: bool = True,
    ) -> NDArray[np.float64]: ...
    def mask_rectilinear_3d_bitpacked(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
        min_frac: float | None = None,
    ) -> NDArray[np.uint8]: ...
    def mask_rectilinear_3d_bitpacked_active(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
        min_frac: float | None = None,
    ) -> tuple[list[int], NDArray[np.uint8]]: ...
    def mask_curvilinear_3d_bitpacked(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
        min_frac: float | None = None,
    ) -> NDArray[np.uint8]: ...
    def mask_curvilinear_3d_bitpacked_active(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
        min_frac: float | None = None,
    ) -> tuple[list[int], NDArray[np.uint8]]: ...
    def mask_unstructured_3d_bitpacked(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
    ) -> NDArray[np.uint8]: ...
    def mask_unstructured_3d_bitpacked_active(
        self,
        lon: NDArray[np.float64],
        lat: NDArray[np.float64],
        area_mode: str = "planar",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        parallel: bool = True,
    ) -> tuple[list[int], NDArray[np.uint8]]: ...
    def mask_healpix_3d_bitpacked(
        self,
        nside: int,
        nest: bool = True,
        cell_ids: NDArray[Any] | None = None,
        edge_rule: str = "regionmask",
        use_overlap_resolution: bool = True,
        parallel: bool = True,
    ) -> NDArray[np.uint8]: ...
    def mask_healpix_3d_bitpacked_active(
        self,
        nside: int,
        nest: bool = True,
        cell_ids: NDArray[Any] | None = None,
        edge_rule: str = "regionmask",
        use_overlap_resolution: bool = True,
        parallel: bool = True,
    ) -> tuple[list[int], NDArray[np.uint8]]: ...
    def mask_points_with_distance(
        self,
        lons: NDArray[np.float64],
        lats: NDArray[np.float64],
        nearest: bool = False,
        max_distance_km: float | None = None,
        planar_metric: bool = False,
        wrap_lon: bool = True,
        edge_rule: str = "regionmask",
        use_overlap_resolution: bool = True,
        map_numbers: bool = True,
        fill_value: int = -1,
        parallel: bool = True,
    ) -> tuple[NDArray[np.int32], NDArray[np.float64]]: ...

def pack_bitmask_3d(mask: NDArray[Any]) -> NDArray[np.uint8]: ...
def unpack_bitmask_3d(packed: NDArray[np.uint8], n_regions: int) -> NDArray[np.bool_]: ...
def unpack_bitmask_region(packed: NDArray[np.uint8], n_regions: int, pos: int) -> NDArray[np.bool_]: ...
def bitmask_to_u64(packed: NDArray[np.uint8], n_regions: int) -> NDArray[np.uint64]: ...
def bitmask_count(packed: NDArray[np.uint8], n_regions: int) -> NDArray[np.uint16]: ...
def bitmask_any(packed: NDArray[np.uint8], n_regions: int) -> NDArray[np.bool_]: ...
def bitmask_to_2d_i32(
    packed: NDArray[np.uint8], region_numbers: Sequence[int], fill_value: int = -1
) -> NDArray[np.int32]: ...
def fill_coastal_halo_f64(
    data: NDArray[np.float64],
    iterations: int = 2,
    wrap_lon: bool = True,
    connectivity: int = 8,
    parallel: bool = True,
) -> NDArray[np.float64]: ...
def fill_coastal_halo_f32(
    data: NDArray[np.float32],
    iterations: int = 2,
    wrap_lon: bool = True,
    connectivity: int = 8,
    parallel: bool = True,
) -> NDArray[np.float32]: ...
def rectilinear_cell_areas_km2(
    lon_b: NDArray[np.float64],
    lat_b: NDArray[np.float64],
) -> NDArray[np.float64]: ...
def curvilinear_quad_areas_km2(
    lon_b: NDArray[np.float64],
    lat_b: NDArray[np.float64],
) -> NDArray[np.float64]: ...
def healpix_cell_area_km2(nside: int) -> float: ...
def write_fgb_polygons(
    features: Sequence[tuple[Any, dict[str, Any] | Sequence[tuple[str, Any]] | None]],
    crs_epsg: int | None = 4326,
    index_node_size: int = 16,
) -> bytes: ...
def registry_info() -> dict[str, Any]: ...
def core_capabilities() -> dict[str, Any]: ...
def list_builtin_datasets() -> list[str]: ...
def load_builtin_dataset(dataset_id: str) -> tuple[PreparedRegions, dict[str, Any]]: ...
def list_rmx_pack(path: str) -> list[str]: ...
def load_rmx_pack(path: str, dataset_id: str | None = None) -> tuple[PreparedRegions, dict[str, Any]]: ...
def compile_rmx_pack_from_file(
    source_path: str,
    output_path: str,
    dataset_id: str,
    upstream_version: str = "1.0",
    gcj02_to_wgs84: bool = False,
    number_col: str | None = None,
    name_col: str | None = None,
    abbrev_col: str | None = None,
    iso_col: str | None = None,
) -> None: ...
def compile_rmx_pack_from_prepared(
    prepared: PreparedRegions,
    output_path: str,
    dataset_id: str,
    upstream_version: str = "1.0",
    crs: str = "EPSG:4326",
    gcj02_to_wgs84: bool = False,
) -> None: ...
def healpix_centers(
    nside: int,
    nest: bool = True,
    cell_ids: NDArray[Any] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
@overload
def gcj02_to_wgs84(lon: float, lat: float) -> tuple[float, float]: ...
@overload
def gcj02_to_wgs84(
    lon: NDArray[np.float64], lat: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
@overload
def wgs84_to_gcj02(lon: float, lat: float) -> tuple[float, float]: ...
@overload
def wgs84_to_gcj02(
    lon: NDArray[np.float64], lat: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def _validate_coord_pair_stub(lon: NDArray[np.float64], lat: NDArray[np.float64]) -> tuple[int, int]: ...
