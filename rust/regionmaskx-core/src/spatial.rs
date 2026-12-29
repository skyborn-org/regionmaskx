//! Spatial indexing (`rstar::RTree`) over polygon parts, unwrapped edge storage,
//! and per-part Y-slab edge indices for sub-linear scanline and point queries.

use std::f64::consts::PI;
use std::ops::Range;
use std::sync::OnceLock;

use rstar::{ParentNode, RTree, RTreeObject, AABB};

use crate::geometry::{
    compute_bbox, infer_pole_mode, lon_wrap_shift_range, ring_crosses_antimeridian,
    ring_signed_area, ring_unwrapped_dlon_sum, unwrap_ring_lons_with_pole, wrap_delta_lon_180,
};
use crate::scanline::segment_intersects_aabb;
use crate::{BBox, EdgeRule, PoleMode, RegionArena};

/// Threshold edge count above which a `PolygonPart` builds a multi-slab Y-index.
const Y_SLAB_EDGE_THRESHOLD: usize = 32;
/// Maximum number of Y-slabs per `PolygonPart`.
const MAX_Y_SLABS: usize = 256;

/// R-tree entry indexing a single [`crate::PolygonPart`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IndexedPart {
    pub part_idx: u32,
    pub region_idx: u32,
    pub bbox: BBox,
}

impl RTreeObject for IndexedPart {
    type Envelope = AABB<[f64; 2]>;

    fn envelope(&self) -> Self::Envelope {
        AABB::from_corners(
            [self.bbox.min_lon, self.bbox.min_lat],
            [self.bbox.max_lon, self.bbox.max_lat],
        )
    }
}

/// Directed edge of a ring in unwrapped `(lon, lat)` degree space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Edge2D {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
    pub y_min: f64,
    pub y_max: f64,
    pub x_min: f64,
    pub x_max: f64,
}

impl Edge2D {
    #[inline]
    pub fn new(x0: f64, y0: f64, x1: f64, y1: f64) -> Self {
        let (y_min, y_max) = if y0 <= y1 { (y0, y1) } else { (y1, y0) };
        let (x_min, x_max) = if x0 <= x1 { (x0, x1) } else { (x1, x0) };
        Self {
            x0,
            y0,
            x1,
            y1,
            y_min,
            y_max,
            x_min,
            x_max,
        }
    }
}

/// Preprocessed ring metadata pointing into unwrapped coordinates and edges.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreparedRing {
    pub is_hole: bool,
    pub pole_mode: PoleMode,
    pub orient_sign: f64,
    pub bbox: BBox,
    /// Closed unwrapped polygon vertices for Sutherland–Hodgman clipping.
    pub clip_v_start: u32,
    pub clip_v_len: u32,
    /// Directed edges for scanline and point-in-polygon tests.
    pub edge_start: u32,
    pub edge_len: u32,
}

/// Preprocessed polygon part with unwrapped bbox, Y-slab index, and overlap metadata.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreparedPart {
    pub region_idx: u32,
    pub pole_mode: PoleMode,
    pub crosses_antimeridian: bool,
    pub is_simple_rect: bool,
    pub bbox: BBox,
    pub bbox_area: f64,
    pub edge_min_lat: f64,
    pub edge_max_lat: f64,
    pub ring_start: u32,
    pub ring_len: u32,
    pub edge_start: u32,
    pub edge_len: u32,
    pub slab_offset_start: u32,
    pub slab_count: u32,
    pub slab_lat_min: f64,
    pub slab_inv_height: f64,
}

const DEG2RAD: f64 = PI / 180.0;

/// Lazily cached 3D unit-sphere arc geometry for a single [`Edge2D`],
/// avoiding repeated `sin`/`cos` evaluations during spherical nearest-boundary queries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SphericalEdgeArc {
    pub a: [f64; 3],
    pub b: [f64; 3],
    pub n_hat: [f64; 3],
    pub w_a: [f64; 3],
    pub w_b: [f64; 3],
    pub degenerate: bool,
}

impl SphericalEdgeArc {
    #[inline]
    pub fn from_edge(e: &Edge2D) -> Self {
        let to_unit = |lon_deg: f64, lat_deg: f64| -> [f64; 3] {
            let phi = lat_deg.clamp(-90.0, 90.0) * DEG2RAD;
            let lam = lon_deg * DEG2RAD;
            let cphi = phi.cos();
            [cphi * lam.cos(), cphi * lam.sin(), phi.sin()]
        };
        let cross3 = |u: [f64; 3], v: [f64; 3]| -> [f64; 3] {
            [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ]
        };
        let a = to_unit(e.x0, e.y0);
        let b = to_unit(e.x1, e.y1);
        let n = cross3(a, b);
        let n_norm2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
        if n_norm2 < 1e-24 {
            return Self {
                a,
                b,
                n_hat: [0.0; 3],
                w_a: [0.0; 3],
                w_b: [0.0; 3],
                degenerate: true,
            };
        }
        let inv_n = 1.0 / n_norm2.sqrt();
        let n_hat = [n[0] * inv_n, n[1] * inv_n, n[2] * inv_n];
        let w_a = cross3(n_hat, a);
        let w_b = cross3(b, n_hat);
        Self {
            a,
            b,
            n_hat,
            w_a,
            w_b,
            degenerate: false,
        }
    }
}

/// Spatial index supporting fast candidate-part pruning, Y-slab edge lookups,
/// antimeridian wrapping, and polar-cap topology.
#[derive(Debug, Clone)]
pub struct RegionSpatialIndex {
    tree: RTree<IndexedPart>,
    parts: Vec<PreparedPart>,
    rings: Vec<PreparedRing>,
    edges: Vec<Edge2D>,
    clip_lons: Vec<f64>,
    clip_lats: Vec<f64>,
    slab_offsets: Vec<u32>,
    slab_edge_ids: Vec<u32>,
    polar_parts: Vec<u32>,
    global_bbox: Option<BBox>,
    spherical_edges: OnceLock<Vec<SphericalEdgeArc>>,
}

impl RegionSpatialIndex {
    /// Builds an R-tree, unwrapped edge table, and Y-slab edge indices over `arena`.
    pub fn build(arena: &RegionArena) -> Self {
        let mut entries = Vec::with_capacity(arena.parts.len());
        let mut parts = Vec::with_capacity(arena.parts.len());
        let mut rings = Vec::with_capacity(arena.rings.len());
        let mut edges = Vec::new();
        let mut clip_lons = Vec::new();
        let mut clip_lats = Vec::new();
        let mut slab_offsets = Vec::new();
        let mut slab_edge_ids = Vec::new();
        let mut polar_parts = Vec::new();
        let mut global_bbox: Option<BBox> = None;

        let arena_is_projected = arena.parts.iter().any(|p| {
            p.bbox.min_lon < -360.001
                || p.bbox.max_lon > 360.001
                || p.bbox.min_lat < -90.001
                || p.bbox.max_lat > 90.001
        });

        for (part_idx, part) in arena.parts.iter().enumerate() {
            let p_ring_start = rings.len() as u32;
            let p_edge_start = edges.len() as u32;

            let r_start = part.ring_start as usize;
            let r_end = (r_start + part.ring_count as usize).min(arena.rings.len());

            // Determine effective pole mode (skip geographic pole/antimeridian unwrapping for projected CRSs).
            let mut effective_pole = if arena_is_projected {
                PoleMode::None
            } else {
                part.pole_mode
            };
            if !arena_is_projected && effective_pole == PoleMode::None {
                for r_idx in r_start..r_end {
                    let r_meta = arena.rings[r_idx];
                    if !r_meta.is_hole {
                        if let Some((xs, ys)) = arena.ring_coords(r_idx) {
                            let inferred = infer_pole_mode(xs, ys);
                            if inferred != PoleMode::None {
                                effective_pole = inferred;
                                break;
                            }
                        }
                    }
                }
            }

            let mut part_bbox: Option<BBox> = None;
            let mut any_antimeridian = if arena_is_projected {
                false
            } else {
                part.crosses_antimeridian
            };
            let mut ext_ring_count = 0usize;
            let mut hole_count = 0usize;

            for r_idx in r_start..r_end {
                let Some((raw_xs, raw_ys)) = arena.ring_coords(r_idx) else {
                    continue;
                };
                if raw_xs.len() < 3 || raw_xs.len() != raw_ys.len() {
                    continue;
                }
                let is_hole = arena.rings[r_idx].is_hole;
                if is_hole {
                    hole_count += 1;
                } else {
                    ext_ring_count += 1;
                }

                let ring_pole = if is_hole {
                    PoleMode::None
                } else {
                    effective_pole
                };

                // Strip duplicate closing vertex if present so edge loop logic is uniform.
                let mut n_unique = raw_xs.len();
                if n_unique > 3
                    && (raw_xs[0] - raw_xs[n_unique - 1]).abs() < 1e-12
                    && (raw_ys[0] - raw_ys[n_unique - 1]).abs() < 1e-12
                {
                    n_unique -= 1;
                }
                let xs_slice = &raw_xs[..n_unique];
                let ys_slice = &raw_ys[..n_unique];

                if !arena_is_projected && !any_antimeridian && ring_crosses_antimeridian(xs_slice) {
                    any_antimeridian = true;
                }

                let unwrapped_xs = if arena_is_projected {
                    xs_slice.to_vec()
                } else {
                    unwrap_ring_lons_with_pole(xs_slice, ring_pole != PoleMode::None)
                };
                let ring_edge_start = edges.len() as u32;
                let clip_v_start = clip_lons.len() as u32;

                if ring_pole != PoleMode::None {
                    // Build coastal edges; close open polar loop at +/-90° for clipping.
                    let sum_dlon = ring_unwrapped_dlon_sum(xs_slice);
                    let has_explicit_pole_cap = match ring_pole {
                        PoleMode::South => ys_slice.iter().any(|&y| y <= -89.999),
                        PoleMode::North => ys_slice.iter().any(|&y| y >= 89.999),
                        PoleMode::Both => {
                            ys_slice.iter().any(|&y| y <= -89.999)
                                && ys_slice.iter().any(|&y| y >= 89.999)
                        }
                        PoleMode::None => false,
                    };

                    if sum_dlon.abs() > 180.0 && !has_explicit_pole_cap {
                        // Open coastal loop: all consecutive edges + wrapped closing step.
                        for i in 0..(n_unique - 1) {
                            edges.push(Edge2D::new(
                                unwrapped_xs[i],
                                ys_slice[i],
                                unwrapped_xs[i + 1],
                                ys_slice[i + 1],
                            ));
                        }
                        let last_x = unwrapped_xs[n_unique - 1];
                        let last_y = ys_slice[n_unique - 1];
                        let close_dx = wrap_delta_lon_180(unwrapped_xs[0] - last_x);
                        let end_x = last_x + close_dx;
                        edges.push(Edge2D::new(last_x, last_y, end_x, ys_slice[0]));

                        // Build closed polygon for Sutherland–Hodgman clipping by dropping to pole lat.
                        clip_lons.extend_from_slice(&unwrapped_xs);
                        clip_lats.extend_from_slice(ys_slice);
                        clip_lons.push(end_x);
                        clip_lats.push(ys_slice[0]);

                        let cap_lat = match ring_pole {
                            PoleMode::North => 90.0,
                            PoleMode::South => -90.0,
                            PoleMode::Both => {
                                let mean_y = ys_slice.iter().sum::<f64>() / (ys_slice.len() as f64);
                                if mean_y >= 0.0 {
                                    90.0
                                } else {
                                    -90.0
                                }
                            }
                            PoleMode::None => unreachable!(),
                        };
                        clip_lons.push(end_x);
                        clip_lats.push(cap_lat);
                        clip_lons.push(unwrapped_xs[0]);
                        clip_lats.push(cap_lat);
                    } else {
                        // Already explicitly closed in lon/lat (e.g. -180..180 with ±90 cap).
                        for i in 0..n_unique {
                            let j = (i + 1) % n_unique;
                            edges.push(Edge2D::new(
                                unwrapped_xs[i],
                                ys_slice[i],
                                unwrapped_xs[j],
                                ys_slice[j],
                            ));
                        }
                        clip_lons.extend_from_slice(&unwrapped_xs);
                        clip_lats.extend_from_slice(ys_slice);
                    }
                } else {
                    for i in 0..n_unique {
                        let j = (i + 1) % n_unique;
                        let x0 = unwrapped_xs[i];
                        let y0 = ys_slice[i];
                        let mut x1 = unwrapped_xs[j];
                        let y1 = ys_slice[j];
                        if j == 0 {
                            let dx = x1 - x0;
                            if dx.abs() > 270.0 && dx.abs() < 359.999 {
                                x1 = x0 + wrap_delta_lon_180(dx);
                            }
                        }
                        edges.push(Edge2D::new(x0, y0, x1, y1));
                    }
                    clip_lons.extend_from_slice(&unwrapped_xs);
                    clip_lats.extend_from_slice(ys_slice);
                }

                let clip_v_len = (clip_lons.len() as u32) - clip_v_start;
                let edge_len = (edges.len() as u32) - ring_edge_start;

                let c_start = clip_v_start as usize;
                let mut ring_bbox =
                    compute_bbox(&clip_lons[c_start..], &clip_lats[c_start..]).unwrap_or(part.bbox);
                let orient_sign =
                    if ring_signed_area(&clip_lons[c_start..], &clip_lats[c_start..]) >= 0.0 {
                        1.0
                    } else {
                        -1.0
                    };
                if ring_pole == PoleMode::South || ring_pole == PoleMode::Both {
                    ring_bbox.min_lat = ring_bbox.min_lat.min(-90.0);
                }
                if ring_pole == PoleMode::North || ring_pole == PoleMode::Both {
                    ring_bbox.max_lat = ring_bbox.max_lat.max(90.0);
                }

                part_bbox = Some(match part_bbox {
                    Some(b) => b.union(&ring_bbox),
                    None => ring_bbox,
                });

                rings.push(PreparedRing {
                    is_hole,
                    pole_mode: ring_pole,
                    orient_sign,
                    bbox: ring_bbox,
                    clip_v_start,
                    clip_v_len,
                    edge_start: ring_edge_start,
                    edge_len,
                });
            }

            let p_bbox = part_bbox.unwrap_or(part.bbox);
            let p_ring_len = (rings.len() as u32) - p_ring_start;
            let p_edge_len = (edges.len() as u32) - p_edge_start;
            let part_edges_slice = &edges[(p_edge_start as usize)..(edges.len())];
            let (edge_min_lat, edge_max_lat) = if part_edges_slice.is_empty() {
                (p_bbox.min_lat, p_bbox.max_lat)
            } else {
                let mut emin = f64::INFINITY;
                let mut emax = f64::NEG_INFINITY;
                for e in part_edges_slice {
                    if e.y_min < emin {
                        emin = e.y_min;
                    }
                    if e.y_max > emax {
                        emax = e.y_max;
                    }
                }
                (emin, emax)
            };

            // Detect simple axis-aligned 4-edge rectangle without holes (enables O(1) tile fill).
            let is_simple_rect = effective_pole == PoleMode::None
                && ext_ring_count == 1
                && hole_count == 0
                && p_edge_len == 4
                && edges[(p_edge_start as usize)..(edges.len())]
                    .iter()
                    .all(|e| e.x0 == e.x1 || e.y0 == e.y1);

            // Build Y-slab edge index for this part.
            let slab_offset_start = slab_offsets.len() as u32;
            let n_edges_usize = p_edge_len as usize;
            let (slab_count, slab_lat_min, slab_inv_height) = if n_edges_usize
                > Y_SLAB_EDGE_THRESHOLD
                && p_bbox.max_lat > p_bbox.min_lat
            {
                let s_count = (n_edges_usize / 16).clamp(8, MAX_Y_SLABS);
                let lat_span = p_bbox.max_lat - p_bbox.min_lat;
                let inv_h = (s_count as f64) / lat_span;
                let slab_h = lat_span / (s_count as f64);

                let mut counts = vec![0u32; s_count];
                let part_edges = &edges[(p_edge_start as usize)..(edges.len())];
                for e in part_edges {
                    let s0 = (((e.y_min - p_bbox.min_lat) * inv_h).floor() as isize)
                        .clamp(0, (s_count - 1) as isize) as usize;
                    let s1 = (((e.y_max - p_bbox.min_lat) * inv_h).floor() as isize)
                        .clamp(0, (s_count - 1) as isize) as usize;
                    for c in &mut counts[s0..=s1] {
                        *c += 1;
                    }
                }

                let base = slab_edge_ids.len() as u32;
                let mut running = base;
                for &c in &counts {
                    slab_offsets.push(running);
                    running += c;
                }
                slab_offsets.push(running);

                let total_refs = (running - base) as usize;
                slab_edge_ids.resize(base as usize + total_refs, 0);
                let mut write_pos: Vec<u32> = slab_offsets
                    [(slab_offset_start as usize)..(slab_offset_start as usize + s_count)]
                    .to_vec();

                for (local_e_idx, e) in part_edges.iter().enumerate() {
                    let global_e_idx = p_edge_start + (local_e_idx as u32);
                    let s0 = (((e.y_min - p_bbox.min_lat) * inv_h).floor() as isize)
                        .clamp(0, (s_count - 1) as isize) as usize;
                    let s1 = (((e.y_max - p_bbox.min_lat) * inv_h).floor() as isize)
                        .clamp(0, (s_count - 1) as isize) as usize;
                    // Adjust if exact boundary touches slab border.
                    let _ = slab_h;
                    for wp in &mut write_pos[s0..=s1] {
                        let pos = *wp as usize;
                        slab_edge_ids[pos] = global_e_idx;
                        *wp += 1;
                    }
                }

                (s_count as u32, p_bbox.min_lat, inv_h)
            } else {
                (0, p_bbox.min_lat, 0.0)
            };

            if effective_pole != PoleMode::None {
                polar_parts.push(part_idx as u32);
            }

            global_bbox = Some(match global_bbox {
                Some(g) => g.union(&p_bbox),
                None => p_bbox,
            });

            entries.push(IndexedPart {
                part_idx: part_idx as u32,
                region_idx: part.region_idx,
                bbox: p_bbox,
            });
            parts.push(PreparedPart {
                region_idx: part.region_idx,
                pole_mode: effective_pole,
                crosses_antimeridian: any_antimeridian,
                is_simple_rect,
                bbox: p_bbox,
                bbox_area: p_bbox.area(),
                edge_min_lat,
                edge_max_lat,
                ring_start: p_ring_start,
                ring_len: p_ring_len,
                edge_start: p_edge_start,
                edge_len: p_edge_len,
                slab_offset_start,
                slab_count,
                slab_lat_min,
                slab_inv_height,
            });
        }

        Self {
            tree: RTree::bulk_load(entries),
            parts,
            rings,
            edges,
            clip_lons,
            clip_lats,
            slab_offsets,
            slab_edge_ids,
            polar_parts,
            global_bbox,
            spherical_edges: OnceLock::new(),
        }
    }

    /// Returns candidate polygon parts intersecting the given `(min_lon, min_lat, max_lon, max_lat)` box.
    pub fn query_bbox(&self, bbox: BBox) -> impl Iterator<Item = &IndexedPart> {
        let env = AABB::from_corners([bbox.min_lon, bbox.min_lat], [bbox.max_lon, bbox.max_lat]);
        self.tree.locate_in_envelope_intersecting(env)
    }

    #[inline]
    pub fn parts(&self) -> &[PreparedPart] {
        &self.parts
    }

    #[inline]
    pub fn part(&self, part_idx: usize) -> Option<&PreparedPart> {
        self.parts.get(part_idx)
    }

    #[inline]
    pub fn part_rings(&self, part: &PreparedPart) -> &[PreparedRing] {
        let start = part.ring_start as usize;
        let end = start + part.ring_len as usize;
        &self.rings[start..end]
    }

    #[inline]
    pub fn ring_edges(&self, ring: &PreparedRing) -> &[Edge2D] {
        let start = ring.edge_start as usize;
        let end = start + ring.edge_len as usize;
        &self.edges[start..end]
    }

    #[inline]
    pub fn part_edges(&self, part: &PreparedPart) -> &[Edge2D] {
        let start = part.edge_start as usize;
        let end = start + part.edge_len as usize;
        &self.edges[start..end]
    }

    #[inline]
    pub fn ring_clip_coords(&self, ring: &PreparedRing) -> (&[f64], &[f64]) {
        let start = ring.clip_v_start as usize;
        let end = start + ring.clip_v_len as usize;
        (&self.clip_lons[start..end], &self.clip_lats[start..end])
    }

    #[inline]
    pub fn all_edges(&self) -> &[Edge2D] {
        &self.edges
    }

    #[inline]
    pub fn polar_part_indices(&self) -> &[u32] {
        &self.polar_parts
    }

    #[inline]
    pub fn global_bbox(&self) -> Option<BBox> {
        self.global_bbox
    }

    #[inline]
    pub(crate) fn tree_root(&self) -> &ParentNode<IndexedPart> {
        self.tree.root()
    }

    /// Lazily builds and returns per-edge 3D spherical arc vectors aligned 1:1 with `all_edges()`.
    #[inline]
    pub fn spherical_edges(&self) -> &[SphericalEdgeArc] {
        self.spherical_edges
            .get_or_init(|| self.edges.iter().map(SphericalEdgeArc::from_edge).collect())
    }

    /// Returns the global edge indices stored in slab `slab_idx` of `part`.
    #[inline]
    pub fn slab_edge_ids(&self, part: &PreparedPart, slab_idx: usize) -> &[u32] {
        let off_idx = (part.slab_offset_start as usize) + slab_idx;
        let start = self.slab_offsets[off_idx] as usize;
        let end = self.slab_offsets[off_idx + 1] as usize;
        &self.slab_edge_ids[start..end]
    }

    /// Returns the slice of global edge indices stored in the Y-slab covering latitude `y`
    /// if the part uses a Y-slab index, or `None` when the part has few enough edges to scan directly.
    #[inline]
    pub fn slab_edge_ids_for_lat(&self, part: &PreparedPart, y: f64) -> Option<&[u32]> {
        if part.slab_count == 0 {
            return None;
        }
        if y < part.bbox.min_lat || y > part.bbox.max_lat {
            return Some(&[]);
        }
        let s = (((y - part.slab_lat_min) * part.slab_inv_height).floor() as isize)
            .clamp(0, (part.slab_count - 1) as isize) as usize;
        let off_idx = (part.slab_offset_start as usize) + s;
        let start = self.slab_offsets[off_idx] as usize;
        let end = self.slab_offsets[off_idx + 1] as usize;
        Some(&self.slab_edge_ids[start..end])
    }

    /// Appends candidate `part_idx` values intersecting `[min_lon, max_lon] × [min_lat, max_lat]`,
    /// accounting for `360°` longitude wrap shifts when `wrap_lon == true` as well as polar caps.
    /// Reuses `out` without allocating when capacity is sufficient.
    pub fn query_candidates_into(
        &self,
        min_lon: f64,
        min_lat: f64,
        max_lon: f64,
        max_lat: f64,
        wrap_lon: bool,
        out: &mut Vec<u32>,
    ) {
        self.query_candidates_boxes_into(&[(min_lon, max_lon)], min_lat, max_lat, wrap_lon, out);
    }

    /// Appends candidate `part_idx` values intersecting any of the `(min_lon, max_lon)` intervals
    /// crossed with `[min_lat, max_lat]`, accounting for `360°` longitude wrap shifts and polar caps.
    pub fn query_candidates_boxes_into(
        &self,
        lon_ranges: &[(f64, f64)],
        min_lat: f64,
        max_lat: f64,
        wrap_lon: bool,
        out: &mut Vec<u32>,
    ) {
        out.clear();
        let Some(gb) = self.global_bbox else {
            return;
        };
        if max_lat < gb.min_lat || min_lat > gb.max_lat || lon_ranges.is_empty() {
            return;
        }

        for &(min_lon, max_lon) in lon_ranges {
            let shifts = lon_wrap_shift_range(gb.min_lon, gb.max_lon, min_lon, max_lon, wrap_lon);
            for k in shifts {
                let delta = (k as f64) * 360.0;
                let q = BBox::new(min_lon - delta, min_lat, max_lon - delta, max_lat);
                for item in self.query_bbox(q) {
                    out.push(item.part_idx);
                }
            }
        }
        for &p_idx in &self.polar_parts {
            let p = &self.parts[p_idx as usize];
            if max_lat >= p.bbox.min_lat && min_lat <= p.bbox.max_lat {
                out.push(p_idx);
            }
        }
        if out.len() > 1 {
            out.sort_unstable();
            out.dedup();
        }
    }

    /// Returns `true` if any edge (exterior or hole) of `part` intersects the closed box
    /// `[rx0, rx1] × [ry0, ry1]` in unwrapped `(lon, lat)` space.
    pub(crate) fn part_any_edge_intersects_aabb(
        &self,
        part: &PreparedPart,
        rx0: f64,
        ry0: f64,
        rx1: f64,
        ry1: f64,
    ) -> bool {
        if part.slab_count == 0 {
            for e in self.part_edges(part) {
                if e.y_max < ry0 || e.y_min > ry1 || e.x_max < rx0 || e.x_min > rx1 {
                    continue;
                }
                if segment_intersects_aabb(e.x0, e.y0, e.x1, e.y1, rx0, ry0, rx1, ry1) {
                    return true;
                }
            }
            return false;
        }
        let s0 = (((ry0 - part.slab_lat_min) * part.slab_inv_height).floor() as isize)
            .clamp(0, (part.slab_count - 1) as isize) as usize;
        let s1 = (((ry1 - part.slab_lat_min) * part.slab_inv_height).floor() as isize)
            .clamp(0, (part.slab_count - 1) as isize) as usize;
        for s in s0..=s1 {
            let off_idx = (part.slab_offset_start as usize) + s;
            let start = self.slab_offsets[off_idx] as usize;
            let end = self.slab_offsets[off_idx + 1] as usize;
            for &e_idx in &self.slab_edge_ids[start..end] {
                let e = &self.edges[e_idx as usize];
                if e.y_max < ry0 || e.y_min > ry1 || e.x_max < rx0 || e.x_min > rx1 {
                    continue;
                }
                if segment_intersects_aabb(e.x0, e.y0, e.x1, e.y1, rx0, ry0, rx1, ry1) {
                    return true;
                }
            }
        }
        false
    }

    /// Returns candidate edge range or Y-slab indices for `part` at latitude `y`.
    #[inline]
    pub fn part_edge_range(&self, part: &PreparedPart) -> Range<usize> {
        let start = part.edge_start as usize;
        start..(start + part.edge_len as usize)
    }

    /// Computes whether `(lon = 0+, lat = y - δ²)` is inside the exterior ring of a polar-cap
    /// `PreparedPart` by vertical ray casting against its coastal edges.
    pub fn polar_initial_inside_at_zero_plus(
        &self,
        part: &PreparedPart,
        y: f64,
        rule: EdgeRule,
    ) -> bool {
        match part.pole_mode {
            PoleMode::South if y <= -90.0 => return y == -90.0,
            PoleMode::North if y >= 90.0 => return y == 90.0,
            PoleMode::Both if y <= -90.0 || y >= 90.0 => return y == -90.0 || y == 90.0,
            _ => {}
        }

        let mut crossings_above = 0u32;
        let mut crossings_below = 0u32;

        for ring in self.part_rings(part) {
            if ring.is_hole || ring.pole_mode == PoleMode::None {
                continue;
            }
            for e in self.ring_edges(ring) {
                let dx = e.x1 - e.x0;
                // Skip degenerate vertical-in-lon zero spans and sloped 360° seam jumps,
                // while keeping genuine horizontal 360° parallel edges (e.g. [-180, 180] at const lat).
                if dx == 0.0 || (dx.abs() >= 359.999 && e.y0 != e.y1) {
                    continue;
                }
                let mut u0 = e.x0.rem_euclid(360.0);
                if u0 == 0.0 && dx < 0.0 {
                    u0 = 360.0;
                }
                let u1 = u0 + dx;

                // Vertical ray at lon = 0+ (equivalently 360+) crosses if min(u) <= 0 < max(u)
                // or min(u) <= 360 < max(u).
                let (u_min, u_max) = if u0 <= u1 { (u0, u1) } else { (u1, u0) };
                let u_cross = if u_min <= 0.0 && 0.0 < u_max {
                    Some(0.0)
                } else if u_min <= 360.0 && 360.0 < u_max {
                    Some(360.0)
                } else {
                    None
                };

                if let Some(uc) = u_cross {
                    let t = (uc - u0) / dx;
                    let y_int = e.y0 + t * (e.y1 - e.y0);
                    match rule {
                        EdgeRule::Regionmask => {
                            // Test at y - δ²: crossings >= y are strictly above y - δ².
                            if y_int >= y {
                                crossings_above += 1;
                            } else {
                                crossings_below += 1;
                            }
                        }
                        EdgeRule::Inclusive | EdgeRule::AllTouched => {
                            if y_int >= y {
                                crossings_above += 1;
                            } else {
                                crossings_below += 1;
                            }
                        }
                    }
                }
            }
        }

        match part.pole_mode {
            PoleMode::South => (crossings_above & 1) == 1,
            PoleMode::North => (crossings_below & 1) == 1,
            PoleMode::Both => ((crossings_above & 1) == 1) || ((crossings_below & 1) == 1),
            PoleMode::None => false,
        }
    }
}
