//! Offline compiler and `RMXR` v1/v2 binary format parser for `regionmaskx`.

pub mod format;
pub mod ingest;

pub use format::{
    dequantize_coord, detect_part_flags, quantize_coord, validate_quant_scale, DatasetHeader,
    DatasetMetaIndex, EncodedDataset, EncodedRegistryBundle, EncodedRegistryToc, FormatError,
    PartEntry, QuantizedRing, RegionMetaEntry, TocEntry, DEFAULT_QUANT_SCALE, FORMAT_VERSION,
    FORMAT_VERSION_V2, MAGIC, PART_FLAG_ANTIMERIDIAN, PART_FLAG_POLE_NORTH, PART_FLAG_POLE_SOUTH,
};
pub use ingest::{
    bundle_digest_map, compile_climate_indices, compile_dataset, compile_empty_dataset,
    compile_geojson_file, compile_geojson_str, compile_giorgi, compile_htap, compile_prudence,
    compile_shapefile, compile_srex, compile_wkb_records, parse_geojson_str, parse_wkb_parts,
    IngestOptions, RawPolygonPart, RawRegion, RawRing, WkbRegionInput,
};
