//! Embedded `RMXR` v1/v2 region pack registry, overlay store, O(1) lookup indices,
//! and pure-Rust Shapefile/GeoJSON/WKB/`RMXR` loaders for `regionmaskx`.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use regionmaskx_defc::{
    compile_geojson_file, compile_geojson_str, compile_shapefile, compile_wkb_records,
    DatasetMetaIndex, EncodedDataset, EncodedRegistryBundle, EncodedRegistryToc, FormatError,
    IngestOptions, RegionMetaEntry, TocEntry, WkbRegionInput, FORMAT_VERSION, FORMAT_VERSION_V2,
    MAGIC,
};
use thiserror::Error;

pub use regionmaskx_defc::{
    DatasetHeader, PartEntry, QuantizedRing, DEFAULT_QUANT_SCALE, PART_FLAG_ANTIMERIDIAN,
    PART_FLAG_POLE_NORTH, PART_FLAG_POLE_SOUTH,
};

pub const ENV_DATA_DIR: &str = "REGIONMASKX_DATA_DIR";

static EMBEDDED_ZST: &[u8] = include_bytes!("../assets/builtin-regions.rmx.zst");
static GLOBAL_REGISTRY: OnceLock<Result<RegionRegistry, String>> = OnceLock::new();

#[derive(Debug, Error)]
pub enum RegistryError {
    #[error("failed to decode embedded/external RMXR registry: {0}")]
    Format(#[from] FormatError),
    #[error("global registry initialization failed: {0}")]
    Init(String),
    #[error("unknown built-in region dataset `{0}`")]
    UnknownDataset(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("ambiguous region key `{key}` in dataset `{dataset_id}` ({matches} matches)")]
    AmbiguousKey {
        dataset_id: String,
        key: String,
        matches: usize,
    },
    #[error("unknown region key `{key}` in dataset `{dataset_id}`")]
    UnknownRegion { dataset_id: String, key: String },
}

/// Summary metadata for the loaded built-in region registry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegistryInfo {
    pub dataset_count: usize,
    pub total_regions: usize,
    pub embedded_bytes: usize,
}

#[derive(Debug, Clone)]
enum BackingBytes {
    Static(&'static [u8]),
    Shared(Arc<[u8]>),
}

impl BackingBytes {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Static(s) => s,
            Self::Shared(a) => a,
        }
    }
}

#[derive(Debug, Clone)]
struct DatasetSlot {
    toc: TocEntry,
    alias_idx: Option<usize>,
    loaded: OnceLock<Result<Arc<(EncodedDataset, DatasetMetaIndex)>, String>>,
}

/// In-memory compiled region registry loaded from `RMXR` v2 (lazy per-dataset TOC)
/// or legacy `RMXR` v1 zstd bytes with O(1) hash and sorted lookup tables per dataset.
#[derive(Debug, Clone)]
pub struct RegionRegistry {
    slots: Vec<DatasetSlot>,
    by_id: HashMap<String, usize>,
    aliases: HashMap<String, usize>,
    toc: Option<EncodedRegistryToc>,
    backing: Option<BackingBytes>,
    format_version: u16,
}

fn build_default_aliases(by_id: &HashMap<String, usize>) -> HashMap<String, usize> {
    let mut aliases = HashMap::new();
    let alias_pairs = [
        ("ar6", "ar6.all"),
        (
            "natural_earth.countries_110",
            "natural_earth_v5_1_2.countries_110",
        ),
        ("natural_earth.land_110", "natural_earth_v5_1_2.land_110"),
        (
            "natural_earth.countries_50",
            "natural_earth_v5_1_2.countries_50",
        ),
        ("natural_earth.land_50", "natural_earth_v5_1_2.land_50"),
        (
            "natural_earth.ocean_basins_50",
            "natural_earth_v5_1_2.ocean_basins_50",
        ),
        (
            "natural_earth.us_states_50",
            "natural_earth_v5_1_2.us_states_50",
        ),
        (
            "natural_earth_v5_1_2.countries_110m",
            "natural_earth_v5_1_2.countries_110",
        ),
        (
            "natural_earth_v5_1_2.countries_50m",
            "natural_earth_v5_1_2.countries_50",
        ),
        (
            "natural_earth_v5_0_0.land_110",
            "natural_earth_v5_1_2.land_110",
        ),
        ("climate_oscillations", "climate_indices"),
        ("htap2", "htap"),
    ];
    for (alias, target) in alias_pairs {
        if let Some(&idx) = by_id.get(target) {
            aliases.insert(alias.to_string(), idx);
        }
    }
    aliases
}

impl RegionRegistry {
    fn from_toc_backing(toc: EncodedRegistryToc, backing: BackingBytes) -> Self {
        let mut by_id = HashMap::with_capacity(toc.entries.len());
        for (idx, entry) in toc.entries.iter().enumerate() {
            by_id.insert(entry.dataset_id.clone(), idx);
        }
        let slots = toc
            .entries
            .iter()
            .map(|entry| {
                let alias_idx = entry
                    .alias_target
                    .as_ref()
                    .and_then(|t| by_id.get(t).copied());
                DatasetSlot {
                    toc: entry.clone(),
                    alias_idx,
                    loaded: OnceLock::new(),
                }
            })
            .collect();
        let aliases = build_default_aliases(&by_id);
        let format_version = toc.version;
        Self {
            slots,
            by_id,
            aliases,
            toc: Some(toc),
            backing: Some(backing),
            format_version,
        }
    }

    /// Initializes a lazy registry from an owned `RMXR` v2 (or v1) byte vector.
    /// For `RMXR` v2, parses ONLY the Table of Contents with zero dataset decompression.
    pub fn from_vec(bytes: Vec<u8>) -> Result<Self, RegistryError> {
        if bytes.len() >= 6 && bytes[..4] == MAGIC {
            let ver16 = u16::from_le_bytes([bytes[4], bytes[5]]);
            if ver16 == FORMAT_VERSION_V2 {
                let toc = EncodedRegistryToc::from_bytes(&bytes)?;
                return Ok(Self::from_toc_backing(
                    toc,
                    BackingBytes::Shared(Arc::from(bytes)),
                ));
            }
        }
        let bundle = EncodedRegistryBundle::from_zstd(&bytes)?;
        Self::from_bundle(bundle)
    }

    /// Initializes a lazy registry from an `RMXR` v2 (or v1) byte slice.
    /// For `RMXR` v2, parses ONLY the Table of Contents with zero dataset decompression.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, RegistryError> {
        if bytes.len() >= 6 && bytes[..4] == MAGIC {
            let ver16 = u16::from_le_bytes([bytes[4], bytes[5]]);
            if ver16 == FORMAT_VERSION_V2 {
                let toc = EncodedRegistryToc::from_bytes(bytes)?;
                return Ok(Self::from_toc_backing(
                    toc,
                    BackingBytes::Shared(Arc::from(bytes)),
                ));
            }
        }
        let bundle = EncodedRegistryBundle::from_bytes(bytes)?;
        Self::from_bundle(bundle)
    }

    /// Zero-copy initialization from a `'static` `RMXR` v2 (or v1) byte slice.
    /// For `RMXR` v2, parses ONLY the Table of Contents in microseconds with zero decompression.
    pub fn from_static_bytes(bytes: &'static [u8]) -> Result<Self, RegistryError> {
        if bytes.len() >= 6 && bytes[..4] == MAGIC {
            let ver16 = u16::from_le_bytes([bytes[4], bytes[5]]);
            if ver16 == FORMAT_VERSION_V2 {
                let toc = EncodedRegistryToc::from_bytes(bytes)?;
                return Ok(Self::from_toc_backing(toc, BackingBytes::Static(bytes)));
            }
        }
        let bundle = EncodedRegistryBundle::from_zstd(bytes)?;
        Self::from_bundle(bundle)
    }

    /// Initializes a registry from `RMXR` v2 bytes (TOC-only, lazy per-dataset)
    /// or legacy `RMXR` v1 zstd-compressed bytes.
    pub fn from_zstd(bytes: &[u8]) -> Result<Self, RegistryError> {
        if bytes.starts_with(&MAGIC) {
            return Self::from_bytes(bytes);
        }
        let bundle = EncodedRegistryBundle::from_zstd(bytes)?;
        Self::from_bundle(bundle)
    }

    /// Builds an indexed registry from an already-decoded [`EncodedRegistryBundle`].
    pub fn from_bundle(bundle: EncodedRegistryBundle) -> Result<Self, RegistryError> {
        let mut by_id = HashMap::with_capacity(bundle.datasets.len());
        let mut slots = Vec::with_capacity(bundle.datasets.len());
        for (idx, ds) in bundle.datasets.into_iter().enumerate() {
            ds.validate()?;
            by_id.insert(ds.header.dataset_id.clone(), idx);
            let toc = TocEntry {
                dataset_id: ds.header.dataset_id.clone(),
                upstream_version: ds.header.upstream_version.clone(),
                crs: ds.header.crs.clone(),
                quant_scale: ds.header.quant_scale,
                region_count: ds.header.region_count,
                blake3_digest: ds.header.blake3_digest,
                frame_offset: 0,
                frame_len: 0,
                alias_target: None,
            };
            let index = ds.build_index();
            let loaded = OnceLock::new();
            let _ = loaded.set(Ok(Arc::new((ds, index))));
            slots.push(DatasetSlot {
                toc,
                alias_idx: None,
                loaded,
            });
        }

        let aliases = build_default_aliases(&by_id);

        Ok(Self {
            slots,
            by_id,
            aliases,
            toc: None,
            backing: None,
            format_version: FORMAT_VERSION as u16,
        })
    }

    /// Returns the shared process-wide registry backed by embedded `RMXR` assets.
    /// When backed by `RMXR` v2, only the TOC is parsed on initialization.
    pub fn global() -> Result<&'static Self, RegistryError> {
        let res = GLOBAL_REGISTRY
            .get_or_init(|| Self::from_static_bytes(EMBEDDED_ZST).map_err(|err| err.to_string()));
        match res {
            Ok(reg) => Ok(reg),
            Err(msg) => Err(RegistryError::Init(msg.clone())),
        }
    }

    /// Returns all registered canonical dataset identifiers in bundle order.
    pub fn dataset_ids(&self) -> Vec<&str> {
        self.slots
            .iter()
            .map(|s| s.toc.dataset_id.as_str())
            .collect()
    }

    /// Returns TOC metadata for `dataset_id` without decompressing the dataset frame.
    pub fn toc_entry(&self, dataset_id: &str) -> Option<&TocEntry> {
        let idx = self.resolve_dataset_idx(dataset_id)?;
        self.slots.get(idx).map(|s| &s.toc)
    }

    /// Returns `true` if `dataset_id` has already been decompressed and indexed in memory.
    pub fn is_dataset_loaded(&self, dataset_id: &str) -> bool {
        let Some(idx) = self.resolve_dataset_idx(dataset_id) else {
            return false;
        };
        self.slots
            .get(idx)
            .is_some_and(|s| s.loaded.get().is_some())
    }

    fn resolve_dataset_idx(&self, dataset_id: &str) -> Option<usize> {
        self.by_id
            .get(dataset_id)
            .copied()
            .or_else(|| self.aliases.get(dataset_id).copied())
    }

    fn load_slot_by_idx(
        &self,
        idx: usize,
    ) -> Result<&Arc<(EncodedDataset, DatasetMetaIndex)>, RegistryError> {
        let slot = self.slots.get(idx).ok_or_else(|| {
            RegistryError::Init(format!("dataset slot index {idx} out of bounds"))
        })?;
        let res = slot.loaded.get_or_init(|| {
            if let Some(target_idx) = slot.alias_idx {
                let target_arc = self
                    .load_slot_by_idx(target_idx)
                    .map_err(|err| err.to_string())?;
                let ds = EncodedDataset {
                    header: DatasetHeader {
                        magic: MAGIC,
                        version: u32::from(self.format_version),
                        dataset_id: slot.toc.dataset_id.clone(),
                        upstream_version: slot.toc.upstream_version.clone(),
                        crs: slot.toc.crs.clone(),
                        quant_scale: slot.toc.quant_scale,
                        blake3_digest: slot.toc.blake3_digest,
                        region_count: slot.toc.region_count,
                    },
                    regions: target_arc.0.regions.clone(),
                    parts: target_arc.0.parts.clone(),
                    rings: target_arc.0.rings.clone(),
                };
                let index = target_arc.1.clone();
                return Ok(Arc::new((ds, index)));
            }

            let backing = self.backing.as_ref().ok_or_else(|| {
                format!(
                    "dataset `{}` has no backing bytes and was not preloaded",
                    slot.toc.dataset_id
                )
            })?;
            let toc = self
                .toc
                .as_ref()
                .ok_or_else(|| "missing RMXR TOC for lazy slot".to_string())?;
            let ds = toc
                .decode_entry(backing.as_slice(), idx)
                .map_err(|err| err.to_string())?;
            let index = ds.build_index();
            Ok(Arc::new((ds, index)))
        });
        match res {
            Ok(arc) => Ok(arc),
            Err(msg) => Err(RegistryError::Init(msg.clone())),
        }
    }

    /// Decompresses, BLAKE3-verifies, and indexes only the requested dataset on first access.
    pub fn load_dataset(
        &self,
        dataset_id: &str,
    ) -> Result<Arc<(EncodedDataset, DatasetMetaIndex)>, RegistryError> {
        let idx = self
            .resolve_dataset_idx(dataset_id)
            .ok_or_else(|| RegistryError::UnknownDataset(dataset_id.to_string()))?;
        self.load_slot_by_idx(idx).map(Arc::clone)
    }

    /// Looks up a compiled dataset by canonical `dataset_id` or registered alias.
    pub fn get_dataset(&self, dataset_id: &str) -> Option<&EncodedDataset> {
        let idx = self.resolve_dataset_idx(dataset_id)?;
        self.load_slot_by_idx(idx).ok().map(|arc| &arc.0)
    }

    /// Looks up the precomputed O(1) metadata index for `dataset_id`.
    pub fn get_index(&self, dataset_id: &str) -> Option<&DatasetMetaIndex> {
        let idx = self.resolve_dataset_idx(dataset_id)?;
        self.load_slot_by_idx(idx).ok().map(|arc| &arc.1)
    }

    /// Resolves a dataset by checking `overlay` (or `REGIONMASKX_DATA_DIR`) first,
    /// then falling back to the embedded registry.
    pub fn load_dataset_with_overlay(
        &self,
        dataset_id: &str,
        overlay: Option<&OverlayStore>,
    ) -> Result<EncodedDataset, RegistryError> {
        if let Some(store) = overlay {
            if let Some(ds) = store.get_dataset(dataset_id)? {
                return Ok(ds);
            }
        }
        self.load_dataset(dataset_id).map(|arc| arc.0.clone())
    }

    /// Resolves a dataset checking `REGIONMASKX_DATA_DIR` if set, otherwise returning built-in.
    pub fn load_dataset_or_env(&self, dataset_id: &str) -> Result<EncodedDataset, RegistryError> {
        let overlay = OverlayStore::from_env();
        self.load_dataset_with_overlay(dataset_id, overlay.as_ref())
    }

    /// O(1) lookup of a region by numeric ID.
    pub fn lookup_by_number(&self, dataset_id: &str, number: i32) -> Option<&RegionMetaEntry> {
        let idx = self.resolve_dataset_idx(dataset_id)?;
        let loaded = self.load_slot_by_idx(idx).ok()?;
        let reg_pos = loaded.1.get_by_number(number)?;
        loaded.0.regions.get(reg_pos)
    }

    /// O(1) lookup of a region by exact abbreviation (returns `None` if absent).
    /// When duplicate abbreviations exist (e.g., Natural Earth `POSTAL="CN"`),
    /// use [`Self::lookup_all_by_abbrev`] to inspect all matches.
    pub fn lookup_by_abbrev(&self, dataset_id: &str, abbrev: &str) -> Option<&RegionMetaEntry> {
        let idx = self.resolve_dataset_idx(dataset_id)?;
        let loaded = self.load_slot_by_idx(idx).ok()?;
        let &reg_pos = loaded.1.get_all_by_abbrev(abbrev).first()?;
        loaded.0.regions.get(reg_pos)
    }

    /// O(1) lookup returning all regions matching `abbrev` inside `dataset_id`.
    pub fn lookup_all_by_abbrev(&self, dataset_id: &str, abbrev: &str) -> Vec<&RegionMetaEntry> {
        let Some(idx) = self.resolve_dataset_idx(dataset_id) else {
            return Vec::new();
        };
        let Ok(loaded) = self.load_slot_by_idx(idx) else {
            return Vec::new();
        };
        loaded
            .1
            .get_all_by_abbrev(abbrev)
            .iter()
            .filter_map(|&pos| loaded.0.regions.get(pos))
            .collect()
    }

    /// O(1) lookup of a region by exact name.
    pub fn lookup_by_name(&self, dataset_id: &str, name: &str) -> Option<&RegionMetaEntry> {
        let idx = self.resolve_dataset_idx(dataset_id)?;
        let loaded = self.load_slot_by_idx(idx).ok()?;
        let &reg_pos = loaded.1.get_all_by_name(name).first()?;
        loaded.0.regions.get(reg_pos)
    }

    /// O(1) lookup of a region by ISO 3166-1 alpha-3 code (`iso_a3`).
    pub fn lookup_by_iso_a3(&self, dataset_id: &str, iso_a3: &str) -> Option<&RegionMetaEntry> {
        let idx = self.resolve_dataset_idx(dataset_id)?;
        let loaded = self.load_slot_by_idx(idx).ok()?;
        let &reg_pos = loaded.1.get_all_by_iso_a3(iso_a3).first()?;
        loaded.0.regions.get(reg_pos)
    }

    /// Resolves a string key across `abbrev`, `name`, `iso_a3`, or numeric string.
    /// Returns an unambiguous region reference or [`RegistryError::AmbiguousKey`] / [`RegistryError::UnknownRegion`].
    pub fn resolve_region<'a>(
        &'a self,
        dataset_id: &str,
        key: &str,
    ) -> Result<&'a RegionMetaEntry, RegistryError> {
        let idx = self
            .resolve_dataset_idx(dataset_id)
            .ok_or_else(|| RegistryError::UnknownDataset(dataset_id.to_string()))?;
        let loaded = self.load_slot_by_idx(idx)?;
        let ds = &loaded.0;
        let index = &loaded.1;

        let mut hits: Vec<usize> = Vec::new();
        let abbrev_hits = index.get_all_by_abbrev(key);
        if !abbrev_hits.is_empty() {
            hits.extend_from_slice(abbrev_hits);
        } else {
            let name_hits = index.get_all_by_name(key);
            if !name_hits.is_empty() {
                hits.extend_from_slice(name_hits);
            } else {
                let iso_hits = index.get_all_by_iso_a3(key);
                if !iso_hits.is_empty() {
                    hits.extend_from_slice(iso_hits);
                } else if let Ok(num) = key.parse::<i32>() {
                    if let Some(pos) = index.get_by_number(num) {
                        hits.push(pos);
                    }
                }
            }
        }

        match hits.len() {
            0 => Err(RegistryError::UnknownRegion {
                dataset_id: dataset_id.to_string(),
                key: key.to_string(),
            }),
            1 => Ok(&ds.regions[hits[0]]),
            n => Err(RegistryError::AmbiguousKey {
                dataset_id: dataset_id.to_string(),
                key: key.to_string(),
                matches: n,
            }),
        }
    }

    /// Returns high-level registry statistics without decompressing lazy v2 datasets.
    pub fn info(&self) -> RegistryInfo {
        RegistryInfo {
            dataset_count: self.slots.len(),
            total_regions: self.slots.iter().map(|s| s.toc.region_count as usize).sum(),
            embedded_bytes: EMBEDDED_ZST.len(),
        }
    }
}

/// Optional filesystem override/extension store configured via `REGIONMASKX_DATA_DIR`.
#[derive(Debug, Clone)]
pub struct OverlayStore {
    root: PathBuf,
}

impl OverlayStore {
    /// Creates an [`OverlayStore`] from `REGIONMASKX_DATA_DIR` if set and non-empty.
    pub fn from_env() -> Option<Self> {
        let val = env::var_os(ENV_DATA_DIR)?;
        if val.is_empty() {
            return None;
        }
        Some(Self {
            root: PathBuf::from(val),
        })
    }

    /// Creates an [`OverlayStore`] rooted at `root`.
    pub fn from_dir(root: impl AsRef<Path>) -> Self {
        Self {
            root: root.as_ref().to_path_buf(),
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Attempts to load `dataset_id` from `.rmx.zst` packs in [`Self::root`].
    pub fn get_dataset(&self, dataset_id: &str) -> Result<Option<EncodedDataset>, RegistryError> {
        if !self.root.is_dir() {
            return Ok(None);
        }

        // Fast direct filename probes first.
        let candidates = [
            self.root.join(format!("{dataset_id}.rmx.zst")),
            self.root
                .join(format!("{}.rmx.zst", dataset_id.replace('.', "/"))),
        ];
        for path in &candidates {
            if path.is_file() {
                if let Some(ds) = load_single_dataset_from_pack(path, Some(dataset_id))? {
                    return Ok(Some(ds));
                }
            }
        }

        // Fallback: scan top-level *.rmx.zst pack files in the overlay directory.
        let mut entries: Vec<PathBuf> = fs::read_dir(&self.root)?
            .filter_map(|e| e.ok().map(|entry| entry.path()))
            .filter(|p| p.is_file() && p.to_string_lossy().ends_with(".rmx.zst"))
            .collect();
        entries.sort();

        for path in entries {
            if let Some(ds) = load_single_dataset_from_pack(&path, Some(dataset_id))? {
                return Ok(Some(ds));
            }
        }

        Ok(None)
    }

    /// Lists all dataset IDs available in `.rmx.zst` packs under [`Self::root`].
    pub fn list_datasets(&self) -> Result<Vec<String>, RegistryError> {
        if !self.root.is_dir() {
            return Ok(Vec::new());
        }
        let mut ids = Vec::new();
        let mut entries: Vec<PathBuf> = fs::read_dir(&self.root)?
            .filter_map(|e| e.ok().map(|entry| entry.path()))
            .filter(|p| p.is_file() && p.to_string_lossy().ends_with(".rmx.zst"))
            .collect();
        entries.sort();
        for path in entries {
            let bytes = fs::read(&path)?;
            if bytes.starts_with(&MAGIC) {
                let toc = EncodedRegistryToc::from_bytes(&bytes)?;
                for entry in toc.entries {
                    ids.push(entry.dataset_id);
                }
            } else {
                let bundle = EncodedRegistryBundle::from_zstd(&bytes)?;
                for ds in bundle.datasets {
                    ids.push(ds.header.dataset_id);
                }
            }
        }
        Ok(ids)
    }
}

fn load_single_dataset_from_pack(
    path: &Path,
    dataset_id: Option<&str>,
) -> Result<Option<EncodedDataset>, RegistryError> {
    let bytes = fs::read(path)?;
    if bytes.starts_with(&MAGIC) {
        let toc = EncodedRegistryToc::from_bytes(&bytes)?;
        return match dataset_id {
            Some(id) => Ok(toc.decode_dataset(&bytes, id)?),
            None => {
                if toc.entries.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(toc.decode_entry(&bytes, 0)?))
                }
            }
        };
    }
    let bundle = EncodedRegistryBundle::from_zstd(&bytes)?;
    Ok(match dataset_id {
        Some(id) => bundle
            .datasets
            .into_iter()
            .find(|ds| ds.header.dataset_id == id),
        None => bundle.datasets.into_iter().next(),
    })
}

/// Pure-Rust loader for an ESRI Shapefile (`.shp` + `.dbf`).
pub fn from_shapefile(
    path: impl AsRef<Path>,
    opts: &IngestOptions,
) -> Result<EncodedDataset, RegistryError> {
    Ok(compile_shapefile(path.as_ref(), opts)?)
}

/// Pure-Rust loader for a GeoJSON file.
pub fn from_geojson(
    path: impl AsRef<Path>,
    opts: &IngestOptions,
) -> Result<EncodedDataset, RegistryError> {
    Ok(compile_geojson_file(path.as_ref(), opts)?)
}

/// Pure-Rust loader for an in-memory GeoJSON string.
pub fn from_geojson_str(json: &str, opts: &IngestOptions) -> Result<EncodedDataset, RegistryError> {
    Ok(compile_geojson_str(json, opts)?)
}

/// Pure-Rust loader for ISO WKB / PostGIS EWKB geometry records.
pub fn from_wkb(
    records: &[WkbRegionInput<'_>],
    dataset_id: &str,
    upstream_version: &str,
    crs: &str,
    quant_scale: f64,
) -> Result<EncodedDataset, RegistryError> {
    Ok(compile_wkb_records(
        records,
        dataset_id,
        upstream_version,
        crs,
        quant_scale,
    )?)
}

/// Pure-Rust loader for an external `.rmx.zst` bundle file (with BLAKE3 verification).
pub fn from_rmx_pack(path: impl AsRef<Path>) -> Result<EncodedRegistryBundle, RegistryError> {
    let bytes = fs::read(path.as_ref())?;
    Ok(EncodedRegistryBundle::from_zstd(&bytes)?)
}

/// Loads a single dataset from an external `.rmx.zst` bundle file.
/// If `dataset_id` is `None`, returns the first dataset in the pack.
/// For `RMXR` v2 packs, decompresses only the requested dataset frame.
pub fn from_rmx_pack_dataset(
    path: impl AsRef<Path>,
    dataset_id: Option<&str>,
) -> Result<EncodedDataset, RegistryError> {
    let missing_label = dataset_id.unwrap_or("<empty pack>").to_string();
    load_single_dataset_from_pack(path.as_ref(), dataset_id)?
        .ok_or(RegistryError::UnknownDataset(missing_label))
}
