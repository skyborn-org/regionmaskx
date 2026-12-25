//! Offline region-pack compiler CLI (`regionmaskx-defc`).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use regionmaskx_defc::{
    compile_climate_indices, compile_geojson_file, compile_giorgi, compile_htap, compile_prudence,
    compile_shapefile, compile_srex, DatasetHeader, EncodedDataset, EncodedRegistryBundle,
    EncodedRegistryToc, IngestOptions, DEFAULT_QUANT_SCALE, FORMAT_VERSION_V2, MAGIC,
};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct BundleManifest {
    #[serde(default = "default_zstd_level")]
    zstd_level: i32,
    #[serde(default = "default_format_version")]
    format_version: u16,
    #[serde(default)]
    max_bytes: Option<usize>,
    datasets: Vec<ManifestDatasetEntry>,
}

fn default_zstd_level() -> i32 {
    19
}

fn default_format_version() -> u16 {
    FORMAT_VERSION_V2
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum ManifestDatasetEntry {
    Giorgi,
    Srex,
    Prudence,
    ClimateIndices,
    Htap,
    Shapefile(FileDatasetSpec),
    Geojson(FileDatasetSpec),
}

#[derive(Debug, Deserialize)]
struct FileDatasetSpec {
    path: String,
    dataset_id: String,
    #[serde(default = "default_version")]
    upstream_version: String,
    #[serde(default = "default_crs")]
    crs: String,
    #[serde(default = "default_scale")]
    quant_scale: f64,
    #[serde(default)]
    number_field: Option<String>,
    #[serde(default)]
    name_field: Option<String>,
    #[serde(default)]
    abbrev_field: Option<String>,
    #[serde(default)]
    iso_a3_field: Option<String>,
    #[serde(default)]
    iso_a3_fallback_field: Option<String>,
    #[serde(default)]
    combine_all: bool,
    #[serde(default)]
    combine_number: Option<i32>,
    #[serde(default)]
    combine_name: Option<String>,
    #[serde(default)]
    combine_abbrev: Option<String>,
    #[serde(default)]
    bbox_filter: Option<[f64; 4]>,
    #[serde(default)]
    field_filter: Option<[String; 2]>,
    #[serde(default)]
    field_contains_filter: Option<[String; 2]>,
    #[serde(default)]
    reset_index_numbers: bool,
    #[serde(default)]
    merge_row_pairs: Vec<[usize; 2]>,
    #[serde(default)]
    snap_90s_rows: Vec<usize>,
    #[serde(default)]
    snap_90s_atol: Option<f64>,
    #[serde(default)]
    snap_180e_atol: Option<f64>,
    #[serde(default)]
    group_by_field: Option<String>,
    #[serde(default)]
    group_by_entries: Vec<[String; 3]>,
}

fn default_version() -> String {
    "1.0.0".to_string()
}

fn default_crs() -> String {
    "EPSG:4326".to_string()
}

fn default_scale() -> f64 {
    DEFAULT_QUANT_SCALE
}

impl FileDatasetSpec {
    fn to_ingest_options(&self) -> IngestOptions {
        let mut opts = IngestOptions {
            dataset_id: self.dataset_id.clone(),
            upstream_version: self.upstream_version.clone(),
            crs: self.crs.clone(),
            quant_scale: self.quant_scale,
            number_field: self.number_field.clone(),
            name_field: self.name_field.clone(),
            abbrev_field: self.abbrev_field.clone(),
            iso_a3_field: self.iso_a3_field.clone(),
            iso_a3_fallback_field: self.iso_a3_fallback_field.clone(),
            combine_all: self.combine_all,
            combine_number: self.combine_number.unwrap_or(0),
            combine_name: self
                .combine_name
                .clone()
                .unwrap_or_else(|| "land".to_string()),
            combine_abbrev: self
                .combine_abbrev
                .clone()
                .unwrap_or_else(|| "lnd".to_string()),
            bbox_filter: self.bbox_filter,
            field_filter: self
                .field_filter
                .as_ref()
                .map(|[k, v]| (k.clone(), v.clone())),
            field_contains_filter: self
                .field_contains_filter
                .as_ref()
                .map(|[k, v]| (k.clone(), v.clone())),
            reset_index_numbers: self.reset_index_numbers,
            merge_row_pairs: self.merge_row_pairs.iter().map(|&[a, b]| (a, b)).collect(),
            snap_90s: None,
            snap_180e_atol: self.snap_180e_atol,
            group_by_field: self.group_by_field.clone(),
            group_by_entries: self
                .group_by_entries
                .iter()
                .map(|[k, a, n]| (k.clone(), a.clone(), n.clone()))
                .collect(),
        };
        if !self.snap_90s_rows.is_empty() {
            opts.snap_90s = Some((
                self.snap_90s_rows.clone(),
                self.snap_90s_atol.unwrap_or(1.1e-3),
            ));
        }
        opts
    }
}

fn write_atomic(out_path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {e}"))?;
    }
    let tmp_name = format!(
        ".{}.tmp.{}",
        out_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("pack"),
        std::process::id()
    );
    let tmp_path = out_path.with_file_name(tmp_name);
    fs::write(&tmp_path, bytes).map_err(|e| format!("write temp failed: {e}"))?;
    fs::rename(&tmp_path, out_path).map_err(|e| format!("rename failed: {e}"))?;
    Ok(())
}

struct CliErr {
    code: u8,
    msg: String,
}

impl CliErr {
    fn fail(msg: impl Into<String>) -> Self {
        Self {
            code: 1,
            msg: msg.into(),
        }
    }

    fn usage(msg: impl Into<String>) -> Self {
        Self {
            code: 2,
            msg: msg.into(),
        }
    }
}

fn parse_format_version(raw: &str) -> Result<u16, CliErr> {
    let ver = raw
        .parse::<u16>()
        .map_err(|_| CliErr::usage("invalid --format-version (expected 1 or 2)"))?;
    if ver != 1 && ver != 2 {
        return Err(CliErr::usage(format!(
            "Unsupported --format-version {ver}; expected 1 or 2"
        )));
    }
    Ok(ver)
}

fn cmd_emit_placeholder(out_path: &Path, format_version: u16) -> Result<(), CliErr> {
    let header = DatasetHeader::new(
        "builtin.placeholder",
        "0.0.0",
        "EPSG:4326",
        DEFAULT_QUANT_SCALE,
    );
    let bundle = EncodedRegistryBundle {
        datasets: vec![EncodedDataset {
            header,
            regions: Vec::new(),
            parts: Vec::new(),
            rings: Vec::new(),
        }],
    };
    let bytes = bundle
        .to_zstd_with_version(19, format_version)
        .map_err(|e| CliErr::fail(format!("failed to encode placeholder RMXR bundle: {e}")))?;
    write_atomic(out_path, &bytes)
        .map_err(|e| CliErr::fail(format!("failed to write placeholder RMXR file: {e}")))?;
    Ok(())
}

fn cmd_inspect(in_path: &Path) -> Result<(), CliErr> {
    let raw =
        fs::read(in_path).map_err(|e| CliErr::fail(format!("failed to read RMXR file: {e}")))?;
    let file_hash = blake3::hash(&raw);
    let toc = if raw.starts_with(&MAGIC) {
        Some(
            EncodedRegistryToc::from_bytes(&raw)
                .map_err(|e| CliErr::fail(format!("invalid RMXR TOC: {e}")))?,
        )
    } else {
        None
    };
    let bundle = EncodedRegistryBundle::from_zstd(&raw)
        .map_err(|e| CliErr::fail(format!("invalid RMXR bundle: {e}")))?;
    let total_regions: usize = bundle.datasets.iter().map(|d| d.regions.len()).sum();
    let version = toc.as_ref().map_or(1, |t| t.version);
    println!(
        "file={} version={} bytes={} blake3={} datasets={} total_regions={}",
        in_path.display(),
        version,
        raw.len(),
        file_hash.to_hex(),
        bundle.datasets.len(),
        total_regions
    );
    for (idx, ds) in bundle.datasets.iter().enumerate() {
        let digest_hex = blake3::Hash::from_bytes(ds.header.blake3_digest).to_hex();
        let total_verts = ds.total_vertices();
        let antimeridian_parts = ds.parts.iter().filter(|p| p.has_antimeridian()).count();
        let pole_n = ds.parts.iter().filter(|p| p.has_pole_north()).count();
        let pole_s = ds.parts.iter().filter(|p| p.has_pole_south()).count();
        let extra = match toc.as_ref().and_then(|t| t.entries.get(idx)) {
            Some(entry) if entry.alias_target.is_some() => {
                format!(", alias={}", entry.alias_target.as_deref().unwrap_or(""))
            }
            Some(entry) => format!(", frame_bytes={}", entry.frame_len),
            None => String::new(),
        };
        println!(
            "  {} (upstream={}, crs={}, regions={}, parts={}, rings={}, vertices={}, anti={}, poleN={}, poleS={}{}, blake3={})",
            ds.header.dataset_id,
            ds.header.upstream_version,
            ds.header.crs,
            ds.header.region_count,
            ds.parts.len(),
            ds.rings.len(),
            total_verts,
            antimeridian_parts,
            pole_n,
            pole_s,
            extra,
            &digest_hex.as_str()[..16]
        );
    }
    Ok(())
}

fn cmd_verify(in_path: &Path) -> Result<(), CliErr> {
    let raw =
        fs::read(in_path).map_err(|e| CliErr::fail(format!("failed to read RMXR file: {e}")))?;
    let version = if raw.starts_with(&MAGIC) {
        let toc = EncodedRegistryToc::from_bytes(&raw)
            .map_err(|e| CliErr::fail(format!("RMXR TOC verification failed: {e}")))?;
        toc.version
    } else {
        1
    };
    let bundle = EncodedRegistryBundle::from_zstd(&raw)
        .map_err(|e| CliErr::fail(format!("RMXR verification failed: {e}")))?;
    for ds in &bundle.datasets {
        ds.validate().map_err(|e| {
            CliErr::fail(format!(
                "dataset `{}` validation failed: {e}",
                ds.header.dataset_id
            ))
        })?;
    }
    println!(
        "VERIFIED OK: {} (version={}, {} bytes, {} datasets)",
        in_path.display(),
        version,
        raw.len(),
        bundle.datasets.len()
    );
    Ok(())
}

fn cmd_compile_manifest(
    manifest_path: &Path,
    out_path: &Path,
    cli_max_bytes: Option<usize>,
    cli_level: Option<i32>,
    cli_format_version: Option<u16>,
) -> Result<(), CliErr> {
    let text = fs::read_to_string(manifest_path)
        .map_err(|e| CliErr::fail(format!("failed to read manifest JSON: {e}")))?;
    let manifest: BundleManifest = serde_json::from_str(&text)
        .map_err(|e| CliErr::fail(format!("failed to parse manifest JSON: {e}")))?;

    let mut datasets = Vec::with_capacity(manifest.datasets.len());
    for entry in manifest.datasets {
        let ds = match entry {
            ManifestDatasetEntry::Giorgi => compile_giorgi(DEFAULT_QUANT_SCALE)
                .map_err(|e| CliErr::fail(format!("failed to compile giorgi: {e}")))?,
            ManifestDatasetEntry::Srex => compile_srex(DEFAULT_QUANT_SCALE)
                .map_err(|e| CliErr::fail(format!("failed to compile srex: {e}")))?,
            ManifestDatasetEntry::Prudence => compile_prudence(DEFAULT_QUANT_SCALE)
                .map_err(|e| CliErr::fail(format!("failed to compile prudence: {e}")))?,
            ManifestDatasetEntry::ClimateIndices => compile_climate_indices(DEFAULT_QUANT_SCALE)
                .map_err(|e| CliErr::fail(format!("failed to compile climate_indices: {e}")))?,
            ManifestDatasetEntry::Htap => compile_htap(DEFAULT_QUANT_SCALE)
                .map_err(|e| CliErr::fail(format!("failed to compile htap: {e}")))?,
            ManifestDatasetEntry::Shapefile(spec) => {
                let opts = spec.to_ingest_options();
                compile_shapefile(Path::new(&spec.path), &opts).map_err(|e| {
                    CliErr::fail(format!("failed to compile shapefile `{}`: {e}", spec.path))
                })?
            }
            ManifestDatasetEntry::Geojson(spec) => {
                let opts = spec.to_ingest_options();
                compile_geojson_file(Path::new(&spec.path), &opts).map_err(|e| {
                    CliErr::fail(format!("failed to compile geojson `{}`: {e}", spec.path))
                })?
            }
        };
        datasets.push(ds);
    }

    let bundle = EncodedRegistryBundle { datasets };
    let level = cli_level.unwrap_or(manifest.zstd_level);
    let format_version = cli_format_version.unwrap_or(manifest.format_version);
    let bytes = bundle
        .to_zstd_with_version(level, format_version)
        .map_err(|e| CliErr::fail(format!("failed to compress RMXR bundle: {e}")))?;

    let max_bytes = cli_max_bytes.or(manifest.max_bytes);
    if let Some(limit) = max_bytes {
        if bytes.len() > limit {
            return Err(CliErr::fail(format!(
                "ERROR: compiled RMXR bundle size {} bytes exceeds limit {} bytes",
                bytes.len(),
                limit
            )));
        }
    }

    write_atomic(out_path, &bytes)
        .map_err(|e| CliErr::fail(format!("failed to write compiled RMXR bundle: {e}")))?;
    let decoded = EncodedRegistryBundle::from_zstd(&bytes)
        .map_err(|e| CliErr::fail(format!("roundtrip verify failed: {e}")))?;
    println!(
        "COMPILED OK: {} (version={}, {} bytes, {} datasets, {} regions)",
        out_path.display(),
        format_version,
        bytes.len(),
        decoded.datasets.len(),
        decoded
            .datasets
            .iter()
            .map(|d| d.regions.len())
            .sum::<usize>()
    );
    Ok(())
}

fn cmd_repack(
    in_path: &Path,
    out_path: &Path,
    level: i32,
    format_version: u16,
    max_bytes: Option<usize>,
) -> Result<(), CliErr> {
    let raw = fs::read(in_path)
        .map_err(|e| CliErr::fail(format!("failed to read input RMXR file: {e}")))?;
    let bundle = EncodedRegistryBundle::from_zstd(&raw)
        .map_err(|e| CliErr::fail(format!("failed to decode input RMXR: {e}")))?;
    let bytes = bundle
        .to_zstd_with_version(level, format_version)
        .map_err(|e| CliErr::fail(format!("failed to encode output RMXR: {e}")))?;
    if let Some(limit) = max_bytes {
        if bytes.len() > limit {
            return Err(CliErr::fail(format!(
                "ERROR: repacked RMXR bundle size {} bytes exceeds limit {} bytes",
                bytes.len(),
                limit
            )));
        }
    }
    write_atomic(out_path, &bytes)
        .map_err(|e| CliErr::fail(format!("failed to write repacked RMXR bundle: {e}")))?;
    let decoded = EncodedRegistryBundle::from_zstd(&bytes)
        .map_err(|e| CliErr::fail(format!("roundtrip verify failed: {e}")))?;
    println!(
        "REPACKED OK: {} -> {} (version={}, {} bytes, {} datasets, {} regions)",
        in_path.display(),
        out_path.display(),
        format_version,
        bytes.len(),
        decoded.datasets.len(),
        decoded
            .datasets
            .iter()
            .map(|d| d.regions.len())
            .sum::<usize>()
    );
    Ok(())
}

fn cmd_compile_file(args: &[String]) -> Result<(), CliErr> {
    let input = PathBuf::from(&args[2]);
    let mut out_path: Option<PathBuf> = None;
    let mut opts = IngestOptions::default();
    let mut level = 19i32;
    let mut format_version = FORMAT_VERSION_V2;

    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--out" if i + 1 < args.len() => {
                out_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--id" if i + 1 < args.len() => {
                opts.dataset_id = args[i + 1].clone();
                i += 2;
            }
            "--version" if i + 1 < args.len() => {
                opts.upstream_version = args[i + 1].clone();
                i += 2;
            }
            "--name-col" if i + 1 < args.len() => {
                opts.name_field = Some(args[i + 1].clone());
                i += 2;
            }
            "--abbrev-col" if i + 1 < args.len() => {
                opts.abbrev_field = Some(args[i + 1].clone());
                i += 2;
            }
            "--number-col" if i + 1 < args.len() => {
                opts.number_field = Some(args[i + 1].clone());
                i += 2;
            }
            "--iso-col" if i + 1 < args.len() => {
                opts.iso_a3_field = Some(args[i + 1].clone());
                i += 2;
            }
            "--combine-all" => {
                opts.combine_all = true;
                i += 1;
            }
            "--level" if i + 1 < args.len() => {
                level = args[i + 1]
                    .parse::<i32>()
                    .map_err(|_| CliErr::usage("invalid --level"))?;
                i += 2;
            }
            "--format-version" if i + 1 < args.len() => {
                format_version = parse_format_version(&args[i + 1])?;
                i += 2;
            }
            other => {
                return Err(CliErr::usage(format!("Unknown argument: {other}")));
            }
        }
    }

    let out_path = out_path.ok_or_else(|| CliErr::usage("--out <out.rmx.zst> is required"))?;
    let ext = input
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let ds = match ext.as_str() {
        "shp" => compile_shapefile(&input, &opts)
            .map_err(|e| CliErr::fail(format!("shapefile compile failed: {e}")))?,
        "geojson" | "json" => compile_geojson_file(&input, &opts)
            .map_err(|e| CliErr::fail(format!("geojson compile failed: {e}")))?,
        other => {
            return Err(CliErr::usage(format!(
                "unsupported input extension `.{other}`"
            )))
        }
    };
    let bundle = EncodedRegistryBundle { datasets: vec![ds] };
    let bytes = bundle
        .to_zstd_with_version(level, format_version)
        .map_err(|e| CliErr::fail(format!("zstd compression failed: {e}")))?;
    write_atomic(&out_path, &bytes)
        .map_err(|e| CliErr::fail(format!("failed to write output pack: {e}")))?;
    println!(
        "COMPILED FILE OK: {} -> {} (version={}, {} bytes)",
        input.display(),
        out_path.display(),
        format_version,
        bytes.len()
    );
    Ok(())
}

fn run() -> Result<(), CliErr> {
    let args: Vec<String> = env::args().collect();
    if args.len() >= 3 && args[1] == "--emit-placeholder" {
        let mut format_version = FORMAT_VERSION_V2;
        let mut i = 3;
        while i < args.len() {
            match args[i].as_str() {
                "--format-version" if i + 1 < args.len() => {
                    format_version = parse_format_version(&args[i + 1])?;
                    i += 2;
                }
                other => {
                    return Err(CliErr::usage(format!("Unknown argument: {other}")));
                }
            }
        }
        return cmd_emit_placeholder(Path::new(&args[2]), format_version);
    }
    if args.len() >= 3 && args[1] == "--inspect" {
        return cmd_inspect(Path::new(&args[2]));
    }
    if args.len() >= 3 && args[1] == "--verify" {
        return cmd_verify(Path::new(&args[2]));
    }
    if args.len() >= 3 && args[1] == "--repack" {
        let in_path = PathBuf::from(&args[2]);
        let mut out_path: Option<PathBuf> = None;
        let mut max_bytes: Option<usize> = None;
        let mut level = 19i32;
        let mut format_version = FORMAT_VERSION_V2;
        let mut i = 3;
        while i < args.len() {
            match args[i].as_str() {
                "--out" if i + 1 < args.len() => {
                    out_path = Some(PathBuf::from(&args[i + 1]));
                    i += 2;
                }
                "--max-bytes" if i + 1 < args.len() => {
                    max_bytes = Some(
                        args[i + 1]
                            .parse::<usize>()
                            .map_err(|_| CliErr::usage("invalid --max-bytes"))?,
                    );
                    i += 2;
                }
                "--level" if i + 1 < args.len() => {
                    level = args[i + 1]
                        .parse::<i32>()
                        .map_err(|_| CliErr::usage("invalid --level"))?;
                    i += 2;
                }
                "--format-version" if i + 1 < args.len() => {
                    format_version = parse_format_version(&args[i + 1])?;
                    i += 2;
                }
                other => {
                    return Err(CliErr::usage(format!("Unknown argument: {other}")));
                }
            }
        }
        let out_path = out_path.ok_or_else(|| CliErr::usage("--out <out.rmx.zst> is required"))?;
        return cmd_repack(&in_path, &out_path, level, format_version, max_bytes);
    }
    if args.len() >= 3 && args[1] == "--compile-manifest" {
        let manifest_path = PathBuf::from(&args[2]);
        let mut out_path: Option<PathBuf> = None;
        let mut max_bytes: Option<usize> = None;
        let mut level: Option<i32> = None;
        let mut format_version: Option<u16> = None;
        let mut i = 3;
        while i < args.len() {
            match args[i].as_str() {
                "--out" if i + 1 < args.len() => {
                    out_path = Some(PathBuf::from(&args[i + 1]));
                    i += 2;
                }
                "--max-bytes" if i + 1 < args.len() => {
                    max_bytes = Some(
                        args[i + 1]
                            .parse::<usize>()
                            .map_err(|_| CliErr::usage("invalid --max-bytes"))?,
                    );
                    i += 2;
                }
                "--level" if i + 1 < args.len() => {
                    level = Some(
                        args[i + 1]
                            .parse::<i32>()
                            .map_err(|_| CliErr::usage("invalid --level"))?,
                    );
                    i += 2;
                }
                "--format-version" if i + 1 < args.len() => {
                    format_version = Some(parse_format_version(&args[i + 1])?);
                    i += 2;
                }
                other => {
                    return Err(CliErr::usage(format!("Unknown argument: {other}")));
                }
            }
        }
        let out_path = out_path.ok_or_else(|| CliErr::usage("--out <out.rmx.zst> is required"))?;
        return cmd_compile_manifest(&manifest_path, &out_path, max_bytes, level, format_version);
    }
    if args.len() >= 3 && args[1] == "--compile-file" {
        return cmd_compile_file(&args);
    }

    Err(CliErr::usage(format!(
        "regionmaskx-defc v{}\nUsage:\n  regionmaskx-defc --emit-placeholder <out.rmx.zst> [--format-version 1|2]\n  regionmaskx-defc --inspect <in.rmx.zst>\n  regionmaskx-defc --verify <in.rmx.zst>\n  regionmaskx-defc --repack <in.rmx.zst> --out <out.rmx.zst> [--max-bytes N] [--level 19] [--format-version 1|2]\n  regionmaskx-defc --compile-manifest <manifest.json> --out <out.rmx.zst> [--max-bytes N] [--level 19] [--format-version 1|2]\n  regionmaskx-defc --compile-file <in.shp|in.geojson> --out <out.rmx.zst> --id <dataset_id> [--format-version 1|2] [...]",
        env!("CARGO_PKG_VERSION")
    )))
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{}", err.msg);
            ExitCode::from(err.code)
        }
    }
}
