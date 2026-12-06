//! Offline region-pack compiler CLI (`regionmaskx-defc`).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;

use regionmaskx_defc::{
    compile_geojson_file, compile_giorgi, compile_prudence, compile_shapefile, compile_srex,
    DatasetHeader, EncodedDataset, EncodedRegistryBundle, IngestOptions, DEFAULT_QUANT_SCALE,
};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct BundleManifest {
    #[serde(default = "default_zstd_level")]
    zstd_level: i32,
    #[serde(default)]
    max_bytes: Option<usize>,
    datasets: Vec<ManifestDatasetEntry>,
}

fn default_zstd_level() -> i32 {
    19
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum ManifestDatasetEntry {
    Giorgi,
    Srex,
    Prudence,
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
        process::id()
    );
    let tmp_path = out_path.with_file_name(tmp_name);
    fs::write(&tmp_path, bytes).map_err(|e| format!("write temp failed: {e}"))?;
    fs::rename(&tmp_path, out_path).map_err(|e| format!("rename failed: {e}"))?;
    Ok(())
}

fn cmd_emit_placeholder(out_path: &Path) {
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
        .to_zstd(19)
        .expect("failed to encode placeholder RMXR bundle");
    write_atomic(out_path, &bytes).expect("failed to write placeholder RMXR file");
}

fn cmd_inspect(in_path: &Path) {
    let raw = fs::read(in_path).expect("failed to read RMXR file");
    let file_hash = blake3::hash(&raw);
    let bundle = EncodedRegistryBundle::from_zstd(&raw).expect("invalid RMXR bundle");
    let total_regions: usize = bundle.datasets.iter().map(|d| d.regions.len()).sum();
    println!(
        "file={} bytes={} blake3={} datasets={} total_regions={}",
        in_path.display(),
        raw.len(),
        file_hash.to_hex(),
        bundle.datasets.len(),
        total_regions
    );
    for ds in &bundle.datasets {
        let digest_hex = blake3::Hash::from_bytes(ds.header.blake3_digest).to_hex();
        let total_verts = ds.total_vertices();
        let antimeridian_parts = ds.parts.iter().filter(|p| p.has_antimeridian()).count();
        let pole_n = ds.parts.iter().filter(|p| p.has_pole_north()).count();
        let pole_s = ds.parts.iter().filter(|p| p.has_pole_south()).count();
        println!(
            "  {} (upstream={}, crs={}, regions={}, parts={}, rings={}, vertices={}, anti={}, poleN={}, poleS={}, blake3={})",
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
            &digest_hex.as_str()[..16]
        );
    }
}

fn cmd_verify(in_path: &Path) {
    let raw = fs::read(in_path).expect("failed to read RMXR file");
    let bundle = EncodedRegistryBundle::from_zstd(&raw).expect("RMXR verification failed");
    for ds in &bundle.datasets {
        ds.validate()
            .unwrap_or_else(|e| panic!("dataset `{}` validation failed: {e}", ds.header.dataset_id));
    }
    println!(
        "VERIFIED OK: {} ({} bytes, {} datasets)",
        in_path.display(),
        raw.len(),
        bundle.datasets.len()
    );
}

fn cmd_compile_manifest(
    manifest_path: &Path,
    out_path: &Path,
    cli_max_bytes: Option<usize>,
    cli_level: Option<i32>,
) {
    let text = fs::read_to_string(manifest_path).expect("failed to read manifest JSON");
    let manifest: BundleManifest =
        serde_json::from_str(&text).expect("failed to parse manifest JSON");

    let mut datasets = Vec::with_capacity(manifest.datasets.len());
    for entry in manifest.datasets {
        let ds = match entry {
            ManifestDatasetEntry::Giorgi => {
                compile_giorgi(DEFAULT_QUANT_SCALE).expect("failed to compile giorgi")
            }
            ManifestDatasetEntry::Srex => {
                compile_srex(DEFAULT_QUANT_SCALE).expect("failed to compile srex")
            }
            ManifestDatasetEntry::Prudence => {
                compile_prudence(DEFAULT_QUANT_SCALE).expect("failed to compile prudence")
            }
            ManifestDatasetEntry::Shapefile(spec) => {
                let opts = spec.to_ingest_options();
                compile_shapefile(Path::new(&spec.path), &opts).unwrap_or_else(|e| {
                    panic!("failed to compile shapefile `{}`: {e}", spec.path)
                })
            }
            ManifestDatasetEntry::Geojson(spec) => {
                let opts = spec.to_ingest_options();
                compile_geojson_file(Path::new(&spec.path), &opts).unwrap_or_else(|e| {
                    panic!("failed to compile geojson `{}`: {e}", spec.path)
                })
            }
        };
        datasets.push(ds);
    }

    let bundle = EncodedRegistryBundle { datasets };
    let level = cli_level.unwrap_or(manifest.zstd_level);
    let bytes = bundle
        .to_zstd(level)
        .expect("failed to compress RMXR bundle");

    let max_bytes = cli_max_bytes.or(manifest.max_bytes);
    if let Some(limit) = max_bytes {
        if bytes.len() > limit {
            eprintln!(
                "ERROR: compiled RMXR bundle size {} bytes exceeds limit {} bytes",
                bytes.len(),
                limit
            );
            process::exit(1);
        }
    }

    write_atomic(out_path, &bytes).expect("failed to write compiled RMXR bundle");
    let decoded = EncodedRegistryBundle::from_zstd(&bytes).expect("roundtrip verify failed");
    println!(
        "COMPILED OK: {} ({} bytes, {} datasets, {} regions)",
        out_path.display(),
        bytes.len(),
        decoded.datasets.len(),
        decoded.datasets.iter().map(|d| d.regions.len()).sum::<usize>()
    );
}

fn cmd_compile_file(args: &[String]) {
    let input = PathBuf::from(&args[2]);
    let mut out_path: Option<PathBuf> = None;
    let mut opts = IngestOptions::default();
    let mut level = 19i32;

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
                level = args[i + 1].parse::<i32>().expect("invalid --level");
                i += 2;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                process::exit(2);
            }
        }
    }

    let out_path = out_path.expect("--out <out.rmx.zst> is required");
    let ext = input
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let ds = match ext.as_str() {
        "shp" => compile_shapefile(&input, &opts).expect("shapefile compile failed"),
        "geojson" | "json" => compile_geojson_file(&input, &opts).expect("geojson compile failed"),
        other => panic!("unsupported input extension `.{other}`"),
    };
    let bundle = EncodedRegistryBundle { datasets: vec![ds] };
    let bytes = bundle.to_zstd(level).expect("zstd compression failed");
    write_atomic(&out_path, &bytes).expect("failed to write output pack");
    println!(
        "COMPILED FILE OK: {} -> {} ({} bytes)",
        input.display(),
        out_path.display(),
        bytes.len()
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() >= 3 && args[1] == "--emit-placeholder" {
        cmd_emit_placeholder(Path::new(&args[2]));
        return;
    }
    if args.len() >= 3 && args[1] == "--inspect" {
        cmd_inspect(Path::new(&args[2]));
        return;
    }
    if args.len() >= 3 && args[1] == "--verify" {
        cmd_verify(Path::new(&args[2]));
        return;
    }
    if args.len() >= 3 && args[1] == "--compile-manifest" {
        let manifest_path = PathBuf::from(&args[2]);
        let mut out_path: Option<PathBuf> = None;
        let mut max_bytes: Option<usize> = None;
        let mut level: Option<i32> = None;
        let mut i = 3;
        while i < args.len() {
            match args[i].as_str() {
                "--out" if i + 1 < args.len() => {
                    out_path = Some(PathBuf::from(&args[i + 1]));
                    i += 2;
                }
                "--max-bytes" if i + 1 < args.len() => {
                    max_bytes = Some(args[i + 1].parse::<usize>().expect("invalid --max-bytes"));
                    i += 2;
                }
                "--level" if i + 1 < args.len() => {
                    level = Some(args[i + 1].parse::<i32>().expect("invalid --level"));
                    i += 2;
                }
                other => {
                    eprintln!("Unknown argument: {other}");
                    process::exit(2);
                }
            }
        }
        let out_path = out_path.expect("--out <out.rmx.zst> is required");
        cmd_compile_manifest(&manifest_path, &out_path, max_bytes, level);
        return;
    }
    if args.len() >= 3 && args[1] == "--compile-file" {
        cmd_compile_file(&args);
        return;
    }

    eprintln!(
        "regionmaskx-defc v{}\nUsage:\n  regionmaskx-defc --emit-placeholder <out.rmx.zst>\n  regionmaskx-defc --inspect <in.rmx.zst>\n  regionmaskx-defc --verify <in.rmx.zst>\n  regionmaskx-defc --compile-manifest <manifest.json> --out <out.rmx.zst> [--max-bytes N] [--level 19]\n  regionmaskx-defc --compile-file <in.shp|in.geojson> --out <out.rmx.zst> --id <dataset_id> [...]",
        env!("CARGO_PKG_VERSION")
    );
    process::exit(2);
}
