//! Embedded `RMXR` v1 region pack registry, overlay store, O(1) lookup indices,
//! and pure-Rust Shapefile/GeoJSON/WKB/`RMXR` loaders for `regionmaskx`.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use regionmaskx_defc::{
    compile_geojson_file, compile_geojson_str, compile_shapefile, compile_wkb_records,
    DatasetMetaIndex, EncodedDataset, EncodedRegistryBundle, FormatError, IngestOptions,
    RegionMetaEntry, WkbRegionInput,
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

/// In-memory compiled region registry loaded from `RMXR` v1 zstd bytes
/// with O(1) hash and sorted lookup tables per dataset.
#[derive(Debug, Clone)]
pub struct RegionRegistry {
    datasets: Vec<EncodedDataset>,
    indices: Vec<DatasetMetaIndex>,
    by_id: HashMap<String, usize>,
    aliases: HashMap<String, usize>,
}

impl RegionRegistry {
    /// Decodes an `RMXR` v1 zstd-compressed bundle into an indexed registry.
    pub fn from_zstd(bytes: &[u8]) -> Result<Self, RegistryError> {
        let bundle = EncodedRegistryBundle::from_zstd(bytes)?;
        Self::from_bundle(bundle)
    }

    /// Builds an indexed registry from an already-decoded [`EncodedRegistryBundle`].
    pub fn from_bundle(bundle: EncodedRegistryBundle) -> Result<Self, RegistryError> {
        let mut by_id = HashMap::with_capacity(bundle.datasets.len());
        let mut indices = Vec::with_capacity(bundle.datasets.len());
        for (idx, ds) in bundle.datasets.iter().enumerate() {
            ds.validate()?;
            by_id.insert(ds.header.dataset_id.clone(), idx);
            indices.push(ds.build_index());
        }

        let mut aliases = HashMap::new();
        let alias_pairs = [
            ("ar6", "ar6.all"),
            ("natural_earth.countries_110", "natural_earth_v5_1_2.countries_110"),
            ("natural_earth.land_110", "natural_earth_v5_1_2.land_110"),
            ("natural_earth.countries_50", "natural_earth_v5_1_2.countries_50"),
            ("natural_earth.land_50", "natural_earth_v5_1_2.land_50"),
            ("natural_earth.ocean_basins_50", "natural_earth_v5_1_2.ocean_basins_50"),
            ("natural_earth.us_states_50", "natural_earth_v5_1_2.us_states_50"),
            ("natural_earth_v5_1_2.countries_110m", "natural_earth_v5_1_2.countries_110"),
            ("natural_earth_v5_1_2.countries_50m", "natural_earth_v5_1_2.countries_50"),
            ("natural_earth_v5_0_0.land_110", "natural_earth_v5_1_2.land_110"),
        ];
        for (alias, target) in alias_pairs {
            if let Some(&idx) = by_id.get(target) {
                aliases.insert(alias.to_string(), idx);
            }
        }

        Ok(Self {
            datasets: bundle.datasets,
            indices,
            by_id,
            aliases,
        })
    }

    /// Returns the shared process-wide registry decoded from embedded `RMXR` assets.
    pub fn global() -> Result<&'static Self, RegistryError> {
        let res = GLOBAL_REGISTRY
            .get_or_init(|| Self::from_zstd(EMBEDDED_ZST).map_err(|err| err.to_string()));
        match res {
            Ok(reg) => Ok(reg),
            Err(msg) => Err(RegistryError::Init(msg.clone())),
        }
    }

    /// Returns all registered canonical dataset identifiers in bundle order.
    pub fn dataset_ids(&self) -> Vec<&str> {
        self.datasets
            .iter()
            .map(|ds| ds.header.dataset_id.as_str())
            .collect()
    }

    fn resolve_dataset_idx(&self, dataset_id: &str) -> Option<usize> {
        self.by_id
            .get(dataset_id)
            .copied()
            .or_else(|| self.aliases.get(dataset_id).copied())
    }

    /// Looks up a compiled dataset by canonical `dataset_id` or registered alias.
    pub fn get_dataset(&self, dataset_id: &str) -> Option<&EncodedDataset> {
        let idx = self.resolve_dataset_idx(dataset_id)?;
        self.datasets.get(idx)
    }

    /// Looks up the precomputed O(1) metadata index for `dataset_id`.
    pub fn get_index(&self, dataset_id: &str) -> Option<&DatasetMetaIndex> {
        let idx = self.resolve_dataset_idx(dataset_id)?;
        self.indices.get(idx)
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
        self.get_dataset(dataset_id)
            .cloned()
            .ok_or_else(|| RegistryError::UnknownDataset(dataset_id.to_string()))
    }

    /// Resolves a dataset checking `REGIONMASKX_DATA_DIR` if set, otherwise returning built-in.
    pub fn load_dataset_or_env(&self, dataset_id: &str) -> Result<EncodedDataset, RegistryError> {
        let overlay = OverlayStore::from_env();
        self.load_dataset_with_overlay(dataset_id, overlay.as_ref())
    }

    /// O(1) lookup of a region by numeric ID.
    pub fn lookup_by_number(&self, dataset_id: &str, number: i32) -> Option<&RegionMetaEntry> {
        let idx = self.resolve_dataset_idx(dataset_id)?;
        let reg_pos = self.indices[idx].get_by_number(number)?;
        self.datasets[idx].regions.get(reg_pos)
    }

    /// O(1) lookup of a region by exact abbreviation (returns `None` if absent).
    /// When duplicate abbreviations exist (e.g., Natural Earth `POSTAL="CN"`),
    /// use [`Self::lookup_all_by_abbrev`] to inspect all matches.
    pub fn lookup_by_abbrev(&self, dataset_id: &str, abbrev: &str) -> Option<&RegionMetaEntry> {
        let idx = self.resolve_dataset_idx(dataset_id)?;
        let &reg_pos = self.indices[idx].get_all_by_abbrev(abbrev).first()?;
        self.datasets[idx].regions.get(reg_pos)
    }

    /// O(1) lookup returning all regions matching `abbrev` inside `dataset_id`.
    pub fn lookup_all_by_abbrev(&self, dataset_id: &str, abbrev: &str) -> Vec<&RegionMetaEntry> {
        let Some(idx) = self.resolve_dataset_idx(dataset_id) else {
            return Vec::new();
        };
        self.indices[idx]
            .get_all_by_abbrev(abbrev)
            .iter()
            .filter_map(|&pos| self.datasets[idx].regions.get(pos))
            .collect()
    }

    /// O(1) lookup of a region by exact name.
    pub fn lookup_by_name(&self, dataset_id: &str, name: &str) -> Option<&RegionMetaEntry> {
        let idx = self.resolve_dataset_idx(dataset_id)?;
        let &reg_pos = self.indices[idx].get_all_by_name(name).first()?;
        self.datasets[idx].regions.get(reg_pos)
    }

    /// O(1) lookup of a region by ISO 3166-1 alpha-3 code (`iso_a3`).
    pub fn lookup_by_iso_a3(&self, dataset_id: &str, iso_a3: &str) -> Option<&RegionMetaEntry> {
        let idx = self.resolve_dataset_idx(dataset_id)?;
        let &reg_pos = self.indices[idx].get_all_by_iso_a3(iso_a3).first()?;
        self.datasets[idx].regions.get(reg_pos)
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
        let index = &self.indices[idx];
        let ds = &self.datasets[idx];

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

    /// Returns high-level registry statistics.
    pub fn info(&self) -> RegistryInfo {
        RegistryInfo {
            dataset_count: self.datasets.len(),
            total_regions: self.datasets.iter().map(|d| d.regions.len()).sum(),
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
                let bundle = from_rmx_pack(path)?;
                if let Some(ds) = bundle
                    .datasets
                    .into_iter()
                    .find(|d| d.header.dataset_id == dataset_id)
                {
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
            let bundle = from_rmx_pack(&path)?;
            if let Some(ds) = bundle
                .datasets
                .into_iter()
                .find(|d| d.header.dataset_id == dataset_id)
            {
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
            let bundle = from_rmx_pack(&path)?;
            for ds in bundle.datasets {
                ids.push(ds.header.dataset_id);
            }
        }
        Ok(ids)
    }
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
pub fn from_geojson_str(
    json: &str,
    opts: &IngestOptions,
) -> Result<EncodedDataset, RegistryError> {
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
pub fn from_rmx_pack_dataset(
    path: impl AsRef<Path>,
    dataset_id: Option<&str>,
) -> Result<EncodedDataset, RegistryError> {
    let bundle = from_rmx_pack(path)?;
    match dataset_id {
        Some(id) => bundle
            .datasets
            .into_iter()
            .find(|ds| ds.header.dataset_id == id)
            .ok_or_else(|| RegistryError::UnknownDataset(id.to_string())),
        None => bundle
            .datasets
            .into_iter()
            .next()
            .ok_or_else(|| RegistryError::UnknownDataset("<empty pack>".to_string())),
    }
}
