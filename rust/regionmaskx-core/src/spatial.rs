//! Spatial indexing (`rstar::RTree`) over polygon parts, unwrapped edge storage,
//! and per-part Y-slab edge indices for sub-linear scanline and point queries.

use std::ops::Range;
use std::sync::OnceLock;

use rstar::{ParentNode, RTree, RTreeNode, RTreeObject, AABB};

use crate::geometry::{
    compute_bbox, cross3, dot3, infer_pole_mode, lon_lat_to_unit, lon_wrap_shift_range,
    ring_crosses_antimeridian, ring_signed_area, ring_unwrapped_dlon_sum, unit_arc_cross,
    unwrap_ring_lons_with_pole, wrap_delta_lon_180, SphericalAabb3, DEGENERATE_CROSS_NORM2_EPS,
};
use crate::scanline::{point_in_part, segment_intersects_aabb};
use crate::{BBox, EdgeRule, MaskOptions, PoleMode, RegionArena};

/// Threshold edge count above which a `PolygonPart` builds a multi-slab Y-index.
const Y_SLAB_EDGE_THRESHOLD: usize = 32;
/// Maximum number of Y-slabs per `PolygonPart`.
const MAX_Y_SLABS: usize = 256;
/// Minimum projected axis-extremum length in the great-circle plane for interior arc extrema.
const ARC_EXTREMUM_SIN_EPS: f64 = 1e-15;
/// Angular sector tolerance (radians, unit-normal frame) when checking whether a great-circle
/// coordinate extremum lies inside the minor arc sector.
const ARC_SECTOR_EPS: f64 = 1e-12;
/// Number of contiguous spherical edges grouped into each per-part 3D AABB block.
pub(crate) const SPHERICAL_EDGE_BLOCK_SIZE: usize = 16;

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

/// Lazily cached 3D unit-sphere arc geometry and exact tight 3D AABB for a single [`Edge2D`],
/// avoiding repeated `sin`/`cos` evaluations during spherical nearest-boundary queries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SphericalEdgeArc {
    pub a: [f64; 3],
    pub b: [f64; 3],
    pub n_hat: [f64; 3],
    pub w_a: [f64; 3],
    pub w_b: [f64; 3],
    pub(crate) aabb: SphericalAabb3,
    pub degenerate: bool,
}

impl SphericalEdgeArc {
    #[inline]
    pub fn from_edge(e: &Edge2D) -> Self {
        let a = lon_lat_to_unit(e.x0, e.y0);
        let b = lon_lat_to_unit(e.x1, e.y1);
        let n = unit_arc_cross(a, b);
        let n_norm2 = dot3(n, n);
        if n_norm2 < DEGENERATE_CROSS_NORM2_EPS {
            let aabb = if dot3(a, b) < 0.0 {
                SphericalAabb3::FULL_SPHERE
            } else {
                SphericalAabb3::from_point(a).union(&SphericalAabb3::from_point(b))
            };
            return Self {
                a,
                b,
                n_hat: [0.0; 3],
                w_a: [0.0; 3],
                w_b: [0.0; 3],
                aabb,
                degenerate: true,
            };
        }
        let inv_n = 1.0 / n_norm2.sqrt();
        let n_hat = [n[0] * inv_n, n[1] * inv_n, n[2] * inv_n];
        let w_a = cross3(n_hat, a);
        let w_b = cross3(b, n_hat);

        let mut min = [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])];
        let mut max = [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])];

        for k in 0..3 {
            let s_k = n_hat[(k + 1) % 3].hypot(n_hat[(k + 2) % 3]);
            if s_k > ARC_EXTREMUM_SIN_EPS {
                let inv_s = 1.0 / s_k;
                let mut v_pos = [
                    -n_hat[k] * n_hat[0] * inv_s,
                    -n_hat[k] * n_hat[1] * inv_s,
                    -n_hat[k] * n_hat[2] * inv_s,
                ];
                v_pos[k] = s_k;

                // Cyclic scalar triple product: (a x v) . n_hat == w_a . v and (v x b) . n_hat == w_b . v.
                let sa = dot3(w_a, v_pos);
                let sb = dot3(w_b, v_pos);
                if sa >= -ARC_SECTOR_EPS && sb >= -ARC_SECTOR_EPS {
                    max[k] = max[k].max(s_k.min(1.0));
                }
                if sa <= ARC_SECTOR_EPS && sb <= ARC_SECTOR_EPS {
                    min[k] = min[k].min((-s_k).max(-1.0));
                }
            }
        }

        Self {
            a,
            b,
            n_hat,
            w_a,
            w_b,
            aabb: SphericalAabb3 { min, max },
            degenerate: false,
        }
    }
}

/// Flat 3D unit-sphere BVH node mirroring the topology of `RegionSpatialIndex::tree`.
#[derive(Debug, Clone, Copy)]
pub(crate) enum SphericalBvhNode {
    Internal {
        aabb: SphericalAabb3,
        child_start: u32,
        child_len: u32,
    },
    Leaf {
        aabb: SphericalAabb3,
        part_idx: u32,
    },
}

impl SphericalBvhNode {
    #[inline]
    pub(crate) fn aabb(&self) -> &SphericalAabb3 {
        match self {
            Self::Internal { aabb, .. } | Self::Leaf { aabb, .. } => aabb,
        }
    }
}

/// Lazily constructed 3D unit-sphere acceleration structure for exact spherical nearest-boundary
/// queries. Planar callers never allocate or build this structure.
#[derive(Debug, Clone)]
pub(crate) struct SphericalIndex {
    pub(crate) edges: Vec<SphericalEdgeArc>,
    pub(crate) block_aabbs: Vec<SphericalAabb3>,
    pub(crate) part_block_offsets: Vec<u32>,
    pub(crate) bvh_nodes: Vec<SphericalBvhNode>,
}

fn build_spherical_bvh_parent(
    parent: &ParentNode<IndexedPart>,
    part_aabbs: &[SphericalAabb3],
    nodes: &mut Vec<SphericalBvhNode>,
) -> SphericalAabb3 {
    let children = parent.children();
    let child_start = nodes.len();
    nodes.resize(
        child_start + children.len(),
        SphericalBvhNode::Leaf {
            aabb: SphericalAabb3::EMPTY,
            part_idx: 0,
        },
    );
    let mut parent_aabb = SphericalAabb3::EMPTY;
    for (i, child) in children.iter().enumerate() {
        let slot = child_start + i;
        let child_aabb = match child {
            RTreeNode::Leaf(item) => {
                let aabb = part_aabbs[item.part_idx as usize];
                nodes[slot] = SphericalBvhNode::Leaf {
                    aabb,
                    part_idx: item.part_idx,
                };
                aabb
            }
            RTreeNode::Parent(sub_parent) => {
                let sub_start = nodes.len() as u32;
                let sub_len = sub_parent.children().len() as u32;
                let aabb = build_spherical_bvh_parent(sub_parent, part_aabbs, nodes);
                nodes[slot] = SphericalBvhNode::Internal {
                    aabb,
                    child_start: sub_start,
                    child_len: sub_len,
                };
                aabb
            }
        };
        parent_aabb = parent_aabb.union(&child_aabb);
    }
    parent_aabb
}

impl SphericalIndex {
    fn build(
        tree_root: &ParentNode<IndexedPart>,
        parts: &[PreparedPart],
        raw_edges: &[Edge2D],
    ) -> Self {
        let edges: Vec<SphericalEdgeArc> =
            raw_edges.iter().map(SphericalEdgeArc::from_edge).collect();
        let mut part_aabbs = Vec::with_capacity(parts.len());
        let mut part_block_offsets = Vec::with_capacity(parts.len() + 1);
        let mut block_aabbs = Vec::new();

        for part in parts {
            part_block_offsets.push(block_aabbs.len() as u32);
            let e_start = part.edge_start as usize;
            let e_end = e_start + (part.edge_len as usize);
            let mut part_aabb = SphericalAabb3::EMPTY;
            if (part.edge_len as usize) > SPHERICAL_EDGE_BLOCK_SIZE {
                for chunk in edges[e_start..e_end].chunks(SPHERICAL_EDGE_BLOCK_SIZE) {
                    let mut block_aabb = SphericalAabb3::EMPTY;
                    for arc in chunk {
                        block_aabb = block_aabb.union(&arc.aabb);
                    }
                    block_aabbs.push(block_aabb);
                    part_aabb = part_aabb.union(&block_aabb);
                }
            } else {
                for arc in &edges[e_start..e_end] {
                    part_aabb = part_aabb.union(&arc.aabb);
                }
            }
            part_aabbs.push(part_aabb);
        }
        part_block_offsets.push(block_aabbs.len() as u32);

        let mut bvh_nodes = Vec::new();
        if !tree_root.children().is_empty() {
            bvh_nodes.push(SphericalBvhNode::Leaf {
                aabb: SphericalAabb3::EMPTY,
                part_idx: 0,
            });
            let root_aabb = build_spherical_bvh_parent(tree_root, &part_aabbs, &mut bvh_nodes);
            bvh_nodes[0] = SphericalBvhNode::Internal {
                aabb: root_aabb,
                child_start: 1,
                child_len: tree_root.children().len() as u32,
            };
        }

        Self {
            edges,
            block_aabbs,
            part_block_offsets,
            bvh_nodes,
        }
    }

    #[inline]
    pub(crate) fn part_block_aabbs(&self, part_idx: usize) -> &[SphericalAabb3] {
        let start = self.part_block_offsets[part_idx] as usize;
        let end = self.part_block_offsets[part_idx + 1] as usize;
        &self.block_aabbs[start..end]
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
    is_projected: bool,
    spherical_index: OnceLock<SphericalIndex>,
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
            is_projected: arena_is_projected,
            spherical_index: OnceLock::new(),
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

    /// Lazily builds and returns the 3D unit-sphere acceleration index for nearest-boundary queries.
    #[inline]
    pub(crate) fn spherical_index(&self) -> &SphericalIndex {
        self.spherical_index
            .get_or_init(|| SphericalIndex::build(self.tree.root(), &self.parts, &self.edges))
    }

    /// Lazily builds and returns per-edge 3D spherical arc vectors aligned 1:1 with `all_edges()`.
    #[inline]
    pub fn spherical_edges(&self) -> &[SphericalEdgeArc] {
        &self.spherical_index().edges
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

    /// Returns `true` if any two polygon parts belonging to **different** regions have a
    /// non-empty 2D interior intersection (positive-area overlap), using the R-tree to prune
    /// candidate pairs and exiting early on the first confirmed overlap.
    ///
    /// Adjacent polygons that only touch along shared edges or vertices return `false`.
    /// Accounts for holes, geographic `360°` antimeridian wrapping, and polar-cap parts.
    pub fn has_overlap(&self, n_regions: usize) -> bool {
        if n_regions <= 1 || self.parts.len() <= 1 {
            return false;
        }
        let Some(gb) = self.global_bbox else {
            return false;
        };
        let wrap_lon = !self.is_projected;
        let mut candidates: Vec<u32> = Vec::new();
        let mut crossings: Vec<f64> = Vec::new();
        let mut splits: Vec<f64> = Vec::new();

        for part_a_idx in 0..self.parts.len() {
            let part_a = &self.parts[part_a_idx];
            if part_a.edge_len == 0 {
                continue;
            }
            candidates.clear();

            if part_a.pole_mode != PoleMode::None {
                let q = BBox::new(
                    gb.min_lon,
                    part_a.bbox.min_lat,
                    gb.max_lon,
                    part_a.bbox.max_lat,
                );
                for item in self.query_bbox(q) {
                    if (item.part_idx as usize) > part_a_idx && item.region_idx != part_a.region_idx
                    {
                        candidates.push(item.part_idx);
                    }
                }
            } else {
                let shifts = lon_wrap_shift_range(
                    gb.min_lon,
                    gb.max_lon,
                    part_a.bbox.min_lon,
                    part_a.bbox.max_lon,
                    wrap_lon,
                );
                for k in shifts {
                    let delta = (k as f64) * 360.0;
                    let q = BBox::new(
                        part_a.bbox.min_lon - delta,
                        part_a.bbox.min_lat,
                        part_a.bbox.max_lon - delta,
                        part_a.bbox.max_lat,
                    );
                    for item in self.query_bbox(q) {
                        if (item.part_idx as usize) > part_a_idx
                            && item.region_idx != part_a.region_idx
                        {
                            candidates.push(item.part_idx);
                        }
                    }
                }
            }

            for &p_idx in &self.polar_parts {
                if (p_idx as usize) <= part_a_idx {
                    continue;
                }
                let p = &self.parts[p_idx as usize];
                if p.region_idx != part_a.region_idx
                    && part_a.bbox.max_lat > p.bbox.min_lat
                    && part_a.bbox.min_lat < p.bbox.max_lat
                {
                    candidates.push(p_idx);
                }
            }

            if candidates.is_empty() {
                continue;
            }
            if candidates.len() > 1 {
                candidates.sort_unstable();
                candidates.dedup();
            }

            for &part_b_idx in &candidates {
                let part_b = &self.parts[part_b_idx as usize];
                if part_b.edge_len == 0 {
                    continue;
                }
                if self.parts_have_interior_overlap(
                    part_a,
                    part_b,
                    wrap_lon,
                    &mut crossings,
                    &mut splits,
                ) {
                    return true;
                }
            }
        }
        false
    }

    fn parts_have_interior_overlap(
        &self,
        part_a: &PreparedPart,
        part_b: &PreparedPart,
        wrap_lon: bool,
        crossings: &mut Vec<f64>,
        splits: &mut Vec<f64>,
    ) -> bool {
        let ov_min_y = part_a.bbox.min_lat.max(part_b.bbox.min_lat);
        let ov_max_y = part_a.bbox.max_lat.min(part_b.bbox.max_lat);
        if ov_min_y >= ov_max_y {
            return false;
        }

        if part_a.pole_mode != PoleMode::None || part_b.pole_mode != PoleMode::None {
            return self
                .polar_parts_have_interior_overlap(part_a, part_b, ov_min_y, ov_max_y, crossings);
        }

        let shifts = lon_wrap_shift_range(
            part_b.bbox.min_lon,
            part_b.bbox.max_lon,
            part_a.bbox.min_lon,
            part_a.bbox.max_lon,
            wrap_lon,
        );
        for k in shifts {
            let delta = (k as f64) * 360.0;
            let b_min_x = part_b.bbox.min_lon + delta;
            let b_max_x = part_b.bbox.max_lon + delta;
            let ov_min_x = part_a.bbox.min_lon.max(b_min_x);
            let ov_max_x = part_a.bbox.max_lon.min(b_max_x);
            if ov_min_x >= ov_max_x {
                continue;
            }
            if part_a.is_simple_rect && part_b.is_simple_rect {
                return true;
            }
            let ov_bbox = BBox::new(ov_min_x, ov_min_y, ov_max_x, ov_max_y);
            if self
                .nonpolar_parts_overlap_unwrapped(part_a, part_b, delta, ov_bbox, crossings, splits)
            {
                return true;
            }
        }
        false
    }

    fn nonpolar_parts_overlap_unwrapped(
        &self,
        part_a: &PreparedPart,
        part_b: &PreparedPart,
        delta: f64,
        ov_bbox: BBox,
        crossings: &mut Vec<f64>,
        splits: &mut Vec<f64>,
    ) -> bool {
        // 1. Proper edge-edge crossings (pruned by overlap bbox and Y-slabs).
        if self.any_proper_edge_crossing(part_a, part_b, delta, ov_bbox) {
            return true;
        }

        // 2. Any vertex or sub-segment midpoint of A strictly inside B (shifted by delta).
        for e_a in self.part_edges(part_a) {
            if e_a.x_max < ov_bbox.min_lon
                || e_a.x_min > ov_bbox.max_lon
                || e_a.y_max < ov_bbox.min_lat
                || e_a.y_min > ov_bbox.max_lat
            {
                continue;
            }
            if ov_bbox.contains_point(e_a.x0, e_a.y0)
                && self.point_strictly_in_nonpolar_part(part_b, e_a.x0 - delta, e_a.y0)
            {
                return true;
            }
            if self.edge_has_interior_point_in_nonpolar_part(e_a, 0.0, part_b, delta, splits) {
                return true;
            }
        }

        // 3. Symmetrically, any vertex or sub-segment midpoint of B (shifted by delta) strictly inside A.
        for e_b in self.part_edges(part_b) {
            let bx_min = e_b.x_min + delta;
            let bx_max = e_b.x_max + delta;
            if bx_max < ov_bbox.min_lon
                || bx_min > ov_bbox.max_lon
                || e_b.y_max < ov_bbox.min_lat
                || e_b.y_min > ov_bbox.max_lat
            {
                continue;
            }
            let bx0 = e_b.x0 + delta;
            if ov_bbox.contains_point(bx0, e_b.y0)
                && self.point_strictly_in_nonpolar_part(part_a, bx0, e_b.y0)
            {
                return true;
            }
            if self.edge_has_interior_point_in_nonpolar_part(e_b, delta, part_a, 0.0, splits) {
                return true;
            }
        }

        // 4. Interior witness points (handles identical polygons and boundary-coincident containment).
        if self.has_interior_witness_in_other(part_a, 0.0, part_b, delta, ov_bbox, crossings) {
            return true;
        }
        if self.has_interior_witness_in_other(part_b, delta, part_a, 0.0, ov_bbox, crossings) {
            return true;
        }

        false
    }

    fn polar_parts_have_interior_overlap(
        &self,
        part_a: &PreparedPart,
        part_b: &PreparedPart,
        ov_min_y: f64,
        ov_max_y: f64,
        crossings: &mut Vec<f64>,
    ) -> bool {
        // 1. Check pole neighborhood when both parts enclose the same pole.
        let both_south = matches!(part_a.pole_mode, PoleMode::South | PoleMode::Both)
            && matches!(part_b.pole_mode, PoleMode::South | PoleMode::Both);
        if both_south {
            let py = -89.999_999;
            if self.point_strictly_in_part_geo(part_a, 0.0, py)
                && self.point_strictly_in_part_geo(part_b, 0.0, py)
            {
                return true;
            }
        }
        let both_north = matches!(part_a.pole_mode, PoleMode::North | PoleMode::Both)
            && matches!(part_b.pole_mode, PoleMode::North | PoleMode::Both);
        if both_north {
            let py = 89.999_999;
            if self.point_strictly_in_part_geo(part_a, 0.0, py)
                && self.point_strictly_in_part_geo(part_b, 0.0, py)
            {
                return true;
            }
        }

        // 2. Proper edge crossings across relevant 360° shifts.
        let k_start = ((part_a.bbox.min_lon - part_b.bbox.max_lon) / 360.0).floor() as i32 - 1;
        let k_end = ((part_a.bbox.max_lon - part_b.bbox.min_lon) / 360.0).ceil() as i32 + 1;
        let ov_y_bbox = BBox::new(f64::NEG_INFINITY, ov_min_y, f64::INFINITY, ov_max_y);
        for k in k_start..=k_end {
            let delta = (k as f64) * 360.0;
            if self.any_proper_edge_crossing(part_a, part_b, delta, ov_y_bbox) {
                return true;
            }
        }

        // 3. Vertices and edge midpoints of A strictly inside B, and vice versa.
        for e_a in self.part_edges(part_a) {
            if e_a.y_max < ov_min_y || e_a.y_min > ov_max_y {
                continue;
            }
            if self.point_strictly_in_part_geo(part_b, e_a.x0, e_a.y0) {
                return true;
            }
            let mx = 0.5 * (e_a.x0 + e_a.x1);
            let my = 0.5 * (e_a.y0 + e_a.y1);
            if self.point_strictly_in_part_geo(part_b, mx, my) {
                return true;
            }
        }
        for e_b in self.part_edges(part_b) {
            if e_b.y_max < ov_min_y || e_b.y_min > ov_max_y {
                continue;
            }
            if self.point_strictly_in_part_geo(part_a, e_b.x0, e_b.y0) {
                return true;
            }
            let mx = 0.5 * (e_b.x0 + e_b.x1);
            let my = 0.5 * (e_b.y0 + e_b.y1);
            if self.point_strictly_in_part_geo(part_a, mx, my) {
                return true;
            }
        }

        // 4. Interior witness points on a non-vertex latitude inside (ov_min_y, ov_max_y).
        if let Some(y_scan) = self.pick_scanline_y(part_a, ov_min_y, ov_max_y) {
            if part_a.pole_mode == PoleMode::None {
                self.collect_nonpolar_scanline_crossings(part_a, 0.0, y_scan, crossings);
                for pair in crossings.as_chunks::<2>().0 {
                    if pair[1] > pair[0] {
                        let wx = 0.5 * (pair[0] + pair[1]);
                        if self.point_strictly_in_part_geo(part_b, wx, y_scan) {
                            return true;
                        }
                    }
                }
            } else if part_b.pole_mode == PoleMode::None {
                if let Some(y_scan_b) = self.pick_scanline_y(part_b, ov_min_y, ov_max_y) {
                    self.collect_nonpolar_scanline_crossings(part_b, 0.0, y_scan_b, crossings);
                    for pair in crossings.as_chunks::<2>().0 {
                        if pair[1] > pair[0] {
                            let wx = 0.5 * (pair[0] + pair[1]);
                            if self.point_strictly_in_part_geo(part_a, wx, y_scan_b) {
                                return true;
                            }
                        }
                    }
                }
            } else {
                // Both are polar: probe a few longitudes at y_scan.
                for step in 0..8 {
                    let wx = -157.5 + (step as f64) * 45.0;
                    if self.point_strictly_in_part_geo(part_a, wx, y_scan)
                        && self.point_strictly_in_part_geo(part_b, wx, y_scan)
                    {
                        return true;
                    }
                }
            }
        }

        false
    }

    fn any_proper_edge_crossing(
        &self,
        part_a: &PreparedPart,
        part_b: &PreparedPart,
        delta: f64,
        ov_bbox: BBox,
    ) -> bool {
        let b_edges = self.part_edges(part_b);
        for e_a in self.part_edges(part_a) {
            if e_a.x_max < ov_bbox.min_lon
                || e_a.x_min > ov_bbox.max_lon
                || e_a.y_max < ov_bbox.min_lat
                || e_a.y_min > ov_bbox.max_lat
            {
                continue;
            }
            if part_b.slab_count > 0 {
                let s0 = (((e_a.y_min - part_b.slab_lat_min) * part_b.slab_inv_height).floor()
                    as isize)
                    .clamp(0, (part_b.slab_count - 1) as isize) as usize;
                let s1 = (((e_a.y_max - part_b.slab_lat_min) * part_b.slab_inv_height).floor()
                    as isize)
                    .clamp(0, (part_b.slab_count - 1) as isize) as usize;
                for s in s0..=s1 {
                    let off_idx = (part_b.slab_offset_start as usize) + s;
                    let start = self.slab_offsets[off_idx] as usize;
                    let end = self.slab_offsets[off_idx + 1] as usize;
                    for &e_idx in &self.slab_edge_ids[start..end] {
                        let e_b = &self.edges[e_idx as usize];
                        if e_a.y_max < e_b.y_min
                            || e_a.y_min > e_b.y_max
                            || e_a.x_max < e_b.x_min + delta
                            || e_a.x_min > e_b.x_max + delta
                        {
                            continue;
                        }
                        if segments_properly_cross(
                            e_a,
                            e_b.x0 + delta,
                            e_b.y0,
                            e_b.x1 + delta,
                            e_b.y1,
                        ) {
                            return true;
                        }
                    }
                }
            } else {
                for e_b in b_edges {
                    if e_a.y_max < e_b.y_min
                        || e_a.y_min > e_b.y_max
                        || e_a.x_max < e_b.x_min + delta
                        || e_a.x_min > e_b.x_max + delta
                    {
                        continue;
                    }
                    if segments_properly_cross(e_a, e_b.x0 + delta, e_b.y0, e_b.x1 + delta, e_b.y1)
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Tests whether any point in the open interior of `edge` (shifted by `edge_shift`) lies
    /// strictly inside `target` (shifted by `target_shift`). Splits `edge` at any vertex of
    /// `target` that touches `edge`'s interior so touching vertices cannot mask an interior sub-segment.
    fn edge_has_interior_point_in_nonpolar_part(
        &self,
        edge: &Edge2D,
        edge_shift: f64,
        target: &PreparedPart,
        target_shift: f64,
        splits: &mut Vec<f64>,
    ) -> bool {
        let rel = edge_shift - target_shift;
        let ax0 = edge.x0 + rel;
        let ay0 = edge.y0;
        let ax1 = edge.x1 + rel;
        let ay1 = edge.y1;
        let dx = ax1 - ax0;
        let dy = ay1 - ay0;
        let len_sq = dx * dx + dy * dy;
        if len_sq == 0.0 {
            return false;
        }

        // Fast check: test the edge midpoint first.
        let mid_x = 0.5 * (ax0 + ax1);
        let mid_y = 0.5 * (ay0 + ay1);
        if self.point_strictly_in_nonpolar_part(target, mid_x, mid_y) {
            return true;
        }

        // Collect any vertices of `target` lying strictly on the open segment `(a0, a1)`.
        splits.clear();
        let ex_min = ax0.min(ax1);
        let ex_max = ax0.max(ax1);
        let ey_min = ay0.min(ay1);
        let ey_max = ay0.max(ay1);

        let mut check_vertex = |vx: f64, vy: f64| {
            if point_on_segment_coords(vx, vy, ax0, ay0, ax1, ay1, ex_min, ex_max, ey_min, ey_max) {
                let t = ((vx - ax0) * dx + (vy - ay0) * dy) / len_sq;
                if t > 1e-9 && t < 1.0 - 1e-9 {
                    splits.push(t);
                }
            }
        };

        if target.slab_count > 0 {
            let s0 = (((ey_min - target.slab_lat_min) * target.slab_inv_height).floor() as isize)
                .clamp(0, (target.slab_count - 1) as isize) as usize;
            let s1 = (((ey_max - target.slab_lat_min) * target.slab_inv_height).floor() as isize)
                .clamp(0, (target.slab_count - 1) as isize) as usize;
            for s in s0..=s1 {
                let off_idx = (target.slab_offset_start as usize) + s;
                let start = self.slab_offsets[off_idx] as usize;
                let end = self.slab_offsets[off_idx + 1] as usize;
                for &e_idx in &self.slab_edge_ids[start..end] {
                    let te = &self.edges[e_idx as usize];
                    check_vertex(te.x0, te.y0);
                }
            }
        } else {
            for te in self.part_edges(target) {
                check_vertex(te.x0, te.y0);
            }
        }

        if splits.is_empty() {
            return false;
        }
        splits.sort_unstable_by(f64::total_cmp);

        let mut prev_t = 0.0_f64;
        for &t in splits.iter() {
            if t - prev_t > 1e-9 {
                let tm = 0.5 * (prev_t + t);
                if self.point_strictly_in_nonpolar_part(target, ax0 + tm * dx, ay0 + tm * dy) {
                    return true;
                }
            }
            prev_t = t;
        }
        if 1.0 - prev_t > 1e-9 {
            let tm = 0.5 * (prev_t + 1.0);
            if self.point_strictly_in_nonpolar_part(target, ax0 + tm * dx, ay0 + tm * dy) {
                return true;
            }
        }
        false
    }

    fn has_interior_witness_in_other(
        &self,
        src: &PreparedPart,
        src_shift: f64,
        dst: &PreparedPart,
        dst_shift: f64,
        ov_bbox: BBox,
        crossings: &mut Vec<f64>,
    ) -> bool {
        let Some(y_scan) = self.pick_scanline_y(src, ov_bbox.min_lat, ov_bbox.max_lat) else {
            return false;
        };
        self.collect_nonpolar_scanline_crossings(src, src_shift, y_scan, crossings);
        for pair in crossings.as_chunks::<2>().0 {
            let lo = pair[0].max(ov_bbox.min_lon);
            let hi = pair[1].min(ov_bbox.max_lon);
            if hi > lo {
                let wx = 0.5 * (lo + hi);
                if self.point_strictly_in_nonpolar_part(dst, wx - dst_shift, y_scan) {
                    return true;
                }
            }
        }
        false
    }

    /// Selects a latitude strictly inside `(min_y, max_y)` that does not coincide with any vertex
    /// latitude of `part`, ensuring clean even-odd scanline crossings.
    fn pick_scanline_y(&self, part: &PreparedPart, min_y: f64, max_y: f64) -> Option<f64> {
        if !min_y.is_finite() || !max_y.is_finite() || min_y >= max_y {
            return None;
        }
        let mut y_lo = min_y;
        let mut y_hi = max_y;

        // Prefer a bracket spanned by an actual non-horizontal edge of `part` so `part` is
        // guaranteed to have crossings at the chosen scanline.
        for e in self.part_edges(part) {
            if e.y_min < max_y && e.y_max > min_y && e.y_max > e.y_min {
                let ey0 = e.y_min.max(min_y);
                let ey1 = e.y_max.min(max_y);
                if ey1 > ey0 {
                    y_lo = ey0;
                    y_hi = ey1;
                    break;
                }
            }
        }

        // Narrow `(y_lo, y_hi)` so no vertex latitude of `part` falls strictly inside it.
        for e in self.part_edges(part) {
            if e.y0 > y_lo && e.y0 < y_hi {
                if e.y0 - y_lo >= y_hi - e.y0 {
                    y_hi = e.y0;
                } else {
                    y_lo = e.y0;
                }
            }
        }
        let y_mid = 0.5 * (y_lo + y_hi);
        if y_mid > y_lo && y_mid < y_hi {
            Some(y_mid)
        } else {
            None
        }
    }

    fn collect_nonpolar_scanline_crossings(
        &self,
        part: &PreparedPart,
        shift_x: f64,
        y: f64,
        crossings: &mut Vec<f64>,
    ) {
        crossings.clear();
        if let Some(ids) = self.slab_edge_ids_for_lat(part, y) {
            for &e_idx in ids {
                let e = &self.edges[e_idx as usize];
                if (e.y0 > y) != (e.y1 > y) {
                    let t = (y - e.y0) / (e.y1 - e.y0);
                    crossings.push((e.x0 + t * (e.x1 - e.x0)) + shift_x);
                }
            }
        } else {
            for e in self.part_edges(part) {
                if (e.y0 > y) != (e.y1 > y) {
                    let t = (y - e.y0) / (e.y1 - e.y0);
                    crossings.push((e.x0 + t * (e.x1 - e.x0)) + shift_x);
                }
            }
        }
        crossings.sort_unstable_by(f64::total_cmp);
    }

    /// Returns `true` iff `(px, py)` lies strictly inside `part` (not on any exterior or hole edge)
    /// in unwrapped coordinates.
    fn point_strictly_in_nonpolar_part(&self, part: &PreparedPart, px: f64, py: f64) -> bool {
        if px <= part.bbox.min_lon
            || px >= part.bbox.max_lon
            || py <= part.bbox.min_lat
            || py >= part.bbox.max_lat
        {
            return false;
        }
        let mut inside = false;
        if let Some(ids) = self.slab_edge_ids_for_lat(part, py) {
            for &e_idx in ids {
                let e = &self.edges[e_idx as usize];
                if point_on_edge(px, py, e) {
                    return false;
                }
                if (e.y0 > py) != (e.y1 > py) {
                    let x_int = e.x0 + (py - e.y0) * (e.x1 - e.x0) / (e.y1 - e.y0);
                    if px < x_int {
                        inside = !inside;
                    }
                }
            }
        } else {
            for e in self.part_edges(part) {
                if point_on_edge(px, py, e) {
                    return false;
                }
                if (e.y0 > py) != (e.y1 > py) {
                    let x_int = e.x0 + (py - e.y0) * (e.x1 - e.x0) / (e.y1 - e.y0);
                    if px < x_int {
                        inside = !inside;
                    }
                }
            }
        }
        inside
    }

    /// Geographic strict point-in-part test supporting both polar and non-polar parts with `360°`
    /// longitude wrapping.
    fn point_strictly_in_part_geo(&self, part: &PreparedPart, px: f64, py: f64) -> bool {
        if !px.is_finite() || !py.is_finite() || py <= part.bbox.min_lat || py >= part.bbox.max_lat
        {
            return false;
        }
        if part.pole_mode == PoleMode::None {
            let shifts = lon_wrap_shift_range(part.bbox.min_lon, part.bbox.max_lon, px, px, true);
            for k in shifts {
                let qx = px - (k as f64) * 360.0;
                if self.point_strictly_in_nonpolar_part(part, qx, py) {
                    return true;
                }
            }
            return false;
        }

        // Reject points lying directly on any edge of the polar part (under 360° wrapping).
        for e in self.part_edges(part) {
            if py < e.y_min - 1e-9 || py > e.y_max + 1e-9 {
                continue;
            }
            let shifts = lon_wrap_shift_range(e.x_min, e.x_max, px, px, true);
            for k in shifts {
                let qx = px - (k as f64) * 360.0;
                if point_on_edge(qx, py, e) {
                    return false;
                }
            }
        }

        let opts = MaskOptions {
            edge_rule: EdgeRule::Regionmask,
            wrap_lon: true,
            ..Default::default()
        };
        point_in_part(self, part, px, py, opts)
    }
}

#[inline]
fn orient_2d(px: f64, py: f64, qx: f64, qy: f64, rx: f64, ry: f64) -> f64 {
    (qx - px) * (ry - py) - (qy - py) * (rx - px)
}

/// Returns `true` iff segment `a` and segment `(bx0, by0) -> (bx1, by1)` properly cross at a single
/// point strictly interior to both segments (excluding shared endpoints, T-junctions, and
/// collinear overlaps).
#[inline]
fn segments_properly_cross(a: &Edge2D, bx0: f64, by0: f64, bx1: f64, by1: f64) -> bool {
    let len_a = (a.x1 - a.x0).hypot(a.y1 - a.y0);
    let len_b = (bx1 - bx0).hypot(by1 - by0);
    if len_a == 0.0 || len_b == 0.0 {
        return false;
    }
    let tol = 1e-12 * (len_a * len_b).max(1e-24);

    let o1 = orient_2d(a.x0, a.y0, a.x1, a.y1, bx0, by0);
    let o2 = orient_2d(a.x0, a.y0, a.x1, a.y1, bx1, by1);
    let straddles_a = (o1 > tol && o2 < -tol) || (o1 < -tol && o2 > tol);
    if !straddles_a {
        return false;
    }

    let o3 = orient_2d(bx0, by0, bx1, by1, a.x0, a.y0);
    let o4 = orient_2d(bx0, by0, bx1, by1, a.x1, a.y1);
    (o3 > tol && o4 < -tol) || (o3 < -tol && o4 > tol)
}

#[inline]
fn point_on_edge(px: f64, py: f64, e: &Edge2D) -> bool {
    point_on_segment_coords(
        px, py, e.x0, e.y0, e.x1, e.y1, e.x_min, e.x_max, e.y_min, e.y_max,
    )
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "inline geometric primitive taking precomputed segment bounds"
)]
fn point_on_segment_coords(
    px: f64,
    py: f64,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
) -> bool {
    let scale = 1.0_f64
        .max(x0.abs())
        .max(y0.abs())
        .max(x1.abs())
        .max(y1.abs());
    let eps = 1e-12 * scale;
    if px < x_min - eps || px > x_max + eps || py < y_min - eps || py > y_max + eps {
        return false;
    }
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len_sq = dx * dx + dy * dy;
    if len_sq == 0.0 {
        return (px - x0).hypot(py - y0) <= eps;
    }
    let cross = (px - x0) * dy - (py - y0) * dx;
    if cross * cross > eps * eps * len_sq {
        return false;
    }
    let dot = (px - x0) * dx + (py - y0) * dy;
    let margin = eps * len_sq.sqrt();
    dot >= -margin && dot <= len_sq + margin
}
