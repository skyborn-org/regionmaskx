//! Spatial indexing (`rstar::RTree`) over polygon parts, unwrapped edge storage,
//! and per-part Y-slab edge indices for sub-linear scanline and point queries.

use std::ops::{Range, RangeInclusive};
use std::sync::OnceLock;

use rayon::prelude::*;
use rstar::{ParentNode, RTree, RTreeNode, RTreeObject, AABB};

use crate::geometry::{
    align_hole_lons_to_exterior_branch, compute_bbox, cross3, dot3, geo_360_clamp_shift,
    infer_pole_mode, lon_lat_to_unit, lon_min_max, lon_wrap_shift_range, ring_crosses_antimeridian,
    ring_signed_area, ring_unwrapped_dlon_sum, unit_arc_cross, unwrap_nonpolar_ring_lons,
    unwrap_ring_lons_with_pole, wrap_delta_lon_180, SphericalAabb3, DEGENERATE_CROSS_NORM2_EPS,
};
use crate::scanline::segment_intersects_aabb;
use crate::{BBox, EdgeRule, PoleMode, RegionArena};

/// Threshold edge count above which a `PolygonPart` builds a multi-slab Y-index.
const Y_SLAB_EDGE_THRESHOLD: usize = 32;
/// Maximum number of Y-slabs per `PolygonPart`.
const MAX_Y_SLABS: usize = 256;
/// Minimum total arena vertices before parallelizing `RegionSpatialIndex::build`.
const PAR_INDEX_VERTEX_THRESHOLD: usize = 8_192;
/// Minimum polygon parts before parallelizing `RegionSpatialIndex::build`.
const PAR_INDEX_PART_THRESHOLD: usize = 64;
/// Minimum projected axis-extremum length in the great-circle plane for interior arc extrema.
const ARC_EXTREMUM_SIN_EPS: f64 = 1e-15;
/// Angular sector tolerance (radians, unit-normal frame) when checking whether a great-circle
/// coordinate extremum lies inside the minor arc sector.
const ARC_SECTOR_EPS: f64 = 1e-12;
/// Number of contiguous spherical edges grouped into each per-part 3D AABB block.
pub(crate) const SPHERICAL_EDGE_BLOCK_SIZE: usize = 16;
/// Longitude span (degrees) strictly above which a geographic edge cannot be represented by a
/// single minor great-circle arc (e.g. full-`360°` zonal-band parallels) and is subdivided.
const SUPER_HEMISPHERIC_DLON_DEG: f64 = 180.0;
/// Maximum longitude span (degrees) per subdivided great-circle sub-arc for super-hemispheric edges.
const SPHERICAL_SUBDIVIDE_STEP_DEG: f64 = 1.0;
/// Latitude threshold above which a constant-pole edge collapses to a single point on `S^2`.
const POLE_LAT_COLLAPSE_DEG: f64 = 89.999_999;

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
    pub has_seam_crossing_hole: bool,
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
    pub(crate) part_edge_offsets: Vec<u32>,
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
        is_projected: bool,
    ) -> Self {
        let mut edges = Vec::with_capacity(raw_edges.len());
        let mut part_edge_offsets = Vec::with_capacity(parts.len() + 1);
        let mut part_aabbs = Vec::with_capacity(parts.len());
        let mut part_block_offsets = Vec::with_capacity(parts.len() + 1);
        let mut block_aabbs = Vec::new();

        for part in parts {
            part_edge_offsets.push(edges.len() as u32);
            part_block_offsets.push(block_aabbs.len() as u32);
            let raw_start = part.edge_start as usize;
            let raw_end = raw_start + (part.edge_len as usize);
            let e_start = edges.len();

            for e in &raw_edges[raw_start..raw_end] {
                let dx = e.x1 - e.x0;
                let both_at_same_pole = e.y0.abs() >= POLE_LAT_COLLAPSE_DEG
                    && e.y1.abs() >= POLE_LAT_COLLAPSE_DEG
                    && (e.y0 * e.y1 > 0.0);
                if !is_projected && dx.abs() > SUPER_HEMISPHERIC_DLON_DEG && !both_at_same_pole {
                    let n_sub = (dx.abs() / SPHERICAL_SUBDIVIDE_STEP_DEG).ceil() as usize;
                    let inv_n = 1.0 / (n_sub as f64);
                    let dy = e.y1 - e.y0;
                    let mut prev_x = e.x0;
                    let mut prev_y = e.y0;
                    for step in 1..=n_sub {
                        let (next_x, next_y) = if step == n_sub {
                            (e.x1, e.y1)
                        } else {
                            let t = (step as f64) * inv_n;
                            (e.x0 + t * dx, e.y0 + t * dy)
                        };
                        let sub_edge = Edge2D::new(prev_x, prev_y, next_x, next_y);
                        edges.push(SphericalEdgeArc::from_edge(&sub_edge));
                        prev_x = next_x;
                        prev_y = next_y;
                    }
                } else {
                    edges.push(SphericalEdgeArc::from_edge(e));
                }
            }

            let e_end = edges.len();
            let mut part_aabb = SphericalAabb3::EMPTY;
            if (e_end - e_start) > SPHERICAL_EDGE_BLOCK_SIZE {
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
        part_edge_offsets.push(edges.len() as u32);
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
            part_edge_offsets,
            block_aabbs,
            part_block_offsets,
            bvh_nodes,
        }
    }

    #[inline]
    pub(crate) fn part_edge_range(&self, part_idx: usize) -> (usize, usize) {
        let start = self.part_edge_offsets[part_idx] as usize;
        let end = self.part_edge_offsets[part_idx + 1] as usize;
        (start, end)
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

/// Reusable flat buffers populated per part during `RegionSpatialIndex` construction.
#[derive(Default)]
struct PartBuildBuffers {
    rings: Vec<PreparedRing>,
    edges: Vec<Edge2D>,
    clip_lons: Vec<f64>,
    clip_lats: Vec<f64>,
    slab_offsets: Vec<u32>,
    slab_edge_ids: Vec<u32>,
}

fn build_part_into(
    arena: &RegionArena,
    part_idx: usize,
    part: &crate::PolygonPart,
    arena_is_projected: bool,
    buf: &mut PartBuildBuffers,
) -> (PreparedPart, IndexedPart, bool) {
    let p_ring_start = buf.rings.len() as u32;
    let p_edge_start = buf.edges.len() as u32;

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
    let mut ext_lon_bounds: Option<(f64, f64)> = None;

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

        let mut unwrapped_xs = if arena_is_projected {
            xs_slice.to_vec()
        } else if ring_pole != PoleMode::None {
            unwrap_ring_lons_with_pole(xs_slice, true)
        } else {
            unwrap_nonpolar_ring_lons(xs_slice, ys_slice)
        };

        if !arena_is_projected && effective_pole == PoleMode::None {
            if !is_hole {
                if let Some((r_min, r_max)) = lon_min_max(&unwrapped_xs) {
                    ext_lon_bounds = Some(match ext_lon_bounds {
                        Some((lo, hi)) => (lo.min(r_min), hi.max(r_max)),
                        None => (r_min, r_max),
                    });
                }
            } else {
                if ext_lon_bounds.is_none() {
                    for probe_idx in (r_idx + 1)..r_end {
                        if !arena.rings[probe_idx].is_hole {
                            if let Some((pxs, pys)) = arena.ring_coords(probe_idx) {
                                if pxs.len() >= 3 && pxs.len() == pys.len() {
                                    let mut pn = pxs.len();
                                    if pn > 3
                                        && (pxs[0] - pxs[pn - 1]).abs() < 1e-12
                                        && (pys[0] - pys[pn - 1]).abs() < 1e-12
                                    {
                                        pn -= 1;
                                    }
                                    let p_unw = unwrap_nonpolar_ring_lons(&pxs[..pn], &pys[..pn]);
                                    if let Some(bounds) = lon_min_max(&p_unw) {
                                        ext_lon_bounds = Some(bounds);
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some((ext_min_x, ext_max_x)) = ext_lon_bounds {
                    align_hole_lons_to_exterior_branch(&mut unwrapped_xs, ext_min_x, ext_max_x);
                }
            }
        }
        let ring_edge_start = buf.edges.len() as u32;
        let clip_v_start = buf.clip_lons.len() as u32;

        if ring_pole != PoleMode::None {
            // Build coastal edges; close open polar loop at +/-90° for clipping.
            let sum_dlon = ring_unwrapped_dlon_sum(xs_slice);
            let has_explicit_pole_cap = match ring_pole {
                PoleMode::South => ys_slice.iter().any(|&y| y <= -89.999),
                PoleMode::North => ys_slice.iter().any(|&y| y >= 89.999),
                PoleMode::Both => {
                    ys_slice.iter().any(|&y| y <= -89.999) && ys_slice.iter().any(|&y| y >= 89.999)
                }
                PoleMode::None => false,
            };

            if sum_dlon.abs() > 180.0 && !has_explicit_pole_cap {
                // Open coastal loop: all consecutive edges + wrapped closing step.
                for i in 0..(n_unique - 1) {
                    buf.edges.push(Edge2D::new(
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
                buf.edges
                    .push(Edge2D::new(last_x, last_y, end_x, ys_slice[0]));

                // Build closed polygon for Sutherland–Hodgman clipping by dropping to pole lat.
                buf.clip_lons.extend_from_slice(&unwrapped_xs);
                buf.clip_lats.extend_from_slice(ys_slice);
                buf.clip_lons.push(end_x);
                buf.clip_lats.push(ys_slice[0]);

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
                buf.clip_lons.push(end_x);
                buf.clip_lats.push(cap_lat);
                buf.clip_lons.push(unwrapped_xs[0]);
                buf.clip_lats.push(cap_lat);
            } else {
                // Already explicitly closed in lon/lat (e.g. -180..180 with ±90 cap).
                for i in 0..n_unique {
                    let j = (i + 1) % n_unique;
                    buf.edges.push(Edge2D::new(
                        unwrapped_xs[i],
                        ys_slice[i],
                        unwrapped_xs[j],
                        ys_slice[j],
                    ));
                }
                buf.clip_lons.extend_from_slice(&unwrapped_xs);
                buf.clip_lats.extend_from_slice(ys_slice);
            }
        } else {
            for i in 0..n_unique {
                let j = (i + 1) % n_unique;
                let x0 = unwrapped_xs[i];
                let y0 = ys_slice[i];
                let mut x1 = unwrapped_xs[j];
                let y1 = ys_slice[j];
                if !arena_is_projected && j == 0 {
                    let dx = x1 - x0;
                    if dx.abs() > 270.0 && dx.abs() < 359.999 {
                        x1 = x0 + wrap_delta_lon_180(dx);
                    }
                }
                buf.edges.push(Edge2D::new(x0, y0, x1, y1));
            }
            buf.clip_lons.extend_from_slice(&unwrapped_xs);
            buf.clip_lats.extend_from_slice(ys_slice);
        }

        let clip_v_len = (buf.clip_lons.len() as u32) - clip_v_start;
        let edge_len = (buf.edges.len() as u32) - ring_edge_start;

        let c_start = clip_v_start as usize;
        let mut ring_bbox =
            compute_bbox(&buf.clip_lons[c_start..], &buf.clip_lats[c_start..]).unwrap_or(part.bbox);
        let orient_sign =
            if ring_signed_area(&buf.clip_lons[c_start..], &buf.clip_lats[c_start..]) >= 0.0 {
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

        buf.rings.push(PreparedRing {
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
    let p_ring_len = (buf.rings.len() as u32) - p_ring_start;
    let p_edge_len = (buf.edges.len() as u32) - p_edge_start;
    let part_edges_slice = &buf.edges[(p_edge_start as usize)..(buf.edges.len())];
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
        && buf.edges[(p_edge_start as usize)..(buf.edges.len())]
            .iter()
            .all(|e| e.x0 == e.x1 || e.y0 == e.y1);

    // Detect non-polar geographic parts with a hole extending beyond the exterior
    // ring's unwrapped longitude bounds (e.g. seam-crossing hole in a full-360° band).
    let has_seam_crossing_hole = if !arena_is_projected
        && effective_pole == PoleMode::None
        && hole_count > 0
        && ext_ring_count > 0
    {
        let part_rings_slice = &buf.rings[(p_ring_start as usize)..];
        let mut ext_min = f64::INFINITY;
        let mut ext_max = f64::NEG_INFINITY;
        for r in part_rings_slice {
            if !r.is_hole {
                ext_min = ext_min.min(r.bbox.min_lon);
                ext_max = ext_max.max(r.bbox.max_lon);
            }
        }
        part_rings_slice.iter().any(|r| {
            r.is_hole && (r.bbox.min_lon < ext_min - 1e-6 || r.bbox.max_lon > ext_max + 1e-6)
        })
    } else {
        false
    };

    // Build Y-slab edge index for this part.
    let slab_offset_start = buf.slab_offsets.len() as u32;
    let n_edges_usize = p_edge_len as usize;
    let (slab_count, slab_lat_min, slab_inv_height) =
        if n_edges_usize > Y_SLAB_EDGE_THRESHOLD && p_bbox.max_lat > p_bbox.min_lat {
            let s_count = (n_edges_usize / 16).clamp(8, MAX_Y_SLABS);
            let lat_span = p_bbox.max_lat - p_bbox.min_lat;
            let inv_h = (s_count as f64) / lat_span;
            let slab_h = lat_span / (s_count as f64);

            let mut counts = vec![0u32; s_count];
            let part_edges = &buf.edges[(p_edge_start as usize)..(buf.edges.len())];
            for e in part_edges {
                let s0 = (((e.y_min - p_bbox.min_lat) * inv_h).floor() as isize)
                    .clamp(0, (s_count - 1) as isize) as usize;
                let s1 = (((e.y_max - p_bbox.min_lat) * inv_h).floor() as isize)
                    .clamp(0, (s_count - 1) as isize) as usize;
                for c in &mut counts[s0..=s1] {
                    *c += 1;
                }
            }

            let base = buf.slab_edge_ids.len() as u32;
            let mut running = base;
            for &c in &counts {
                buf.slab_offsets.push(running);
                running += c;
            }
            buf.slab_offsets.push(running);

            let total_refs = (running - base) as usize;
            buf.slab_edge_ids.resize(base as usize + total_refs, 0);
            let mut write_pos: Vec<u32> = buf.slab_offsets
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
                    buf.slab_edge_ids[pos] = global_e_idx;
                    *wp += 1;
                }
            }

            (s_count as u32, p_bbox.min_lat, inv_h)
        } else {
            (0, p_bbox.min_lat, 0.0)
        };

    let is_polar = effective_pole != PoleMode::None;
    let indexed = IndexedPart {
        part_idx: part_idx as u32,
        region_idx: part.region_idx,
        bbox: p_bbox,
    };
    let prepared = PreparedPart {
        region_idx: part.region_idx,
        pole_mode: effective_pole,
        crosses_antimeridian: any_antimeridian,
        is_simple_rect,
        has_seam_crossing_hole,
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
    };
    (prepared, indexed, is_polar)
}

impl RegionSpatialIndex {
    /// Builds an R-tree, unwrapped edge table, and Y-slab edge indices over `arena`,
    /// automatically parallelizing per-part preprocessing when the arena exceeds
    /// vertex or part-count thresholds.
    pub fn build(arena: &RegionArena) -> Self {
        let parallel = arena.parts.len() > 1
            && (arena.lons.len() >= PAR_INDEX_VERTEX_THRESHOLD
                || arena.parts.len() >= PAR_INDEX_PART_THRESHOLD);
        Self::build_with_parallel(arena, parallel)
    }

    /// Builds an R-tree, unwrapped edge table, and Y-slab edge indices over `arena`
    /// using either serial or parallel per-part preprocessing (producing bit-for-bit
    /// identical output in deterministic `part_idx` order).
    pub fn build_with_parallel(arena: &RegionArena, parallel: bool) -> Self {
        let arena_is_projected = arena.parts.iter().any(|p| {
            p.bbox.min_lon < -360.001
                || p.bbox.max_lon > 360.001
                || p.bbox.min_lat < -90.001
                || p.bbox.max_lat > 90.001
        });

        if !parallel || arena.parts.len() <= 1 {
            let mut entries = Vec::with_capacity(arena.parts.len());
            let mut parts = Vec::with_capacity(arena.parts.len());
            let mut buf = PartBuildBuffers {
                rings: Vec::with_capacity(arena.rings.len()),
                ..PartBuildBuffers::default()
            };
            let mut polar_parts = Vec::new();
            let mut global_bbox: Option<BBox> = None;

            for (part_idx, part) in arena.parts.iter().enumerate() {
                let (prepared, indexed, is_polar) =
                    build_part_into(arena, part_idx, part, arena_is_projected, &mut buf);
                if is_polar {
                    polar_parts.push(part_idx as u32);
                }
                global_bbox = Some(match global_bbox {
                    Some(g) => g.union(&prepared.bbox),
                    None => prepared.bbox,
                });
                entries.push(indexed);
                parts.push(prepared);
            }

            return Self {
                tree: RTree::bulk_load(entries),
                parts,
                rings: buf.rings,
                edges: buf.edges,
                clip_lons: buf.clip_lons,
                clip_lats: buf.clip_lats,
                slab_offsets: buf.slab_offsets,
                slab_edge_ids: buf.slab_edge_ids,
                polar_parts,
                global_bbox,
                is_projected: arena_is_projected,
                spherical_index: OnceLock::new(),
            };
        }

        let per_part: Vec<(PreparedPart, IndexedPart, bool, PartBuildBuffers)> = arena
            .parts
            .par_iter()
            .enumerate()
            .map(|(part_idx, part)| {
                let mut buf = PartBuildBuffers::default();
                let (prepared, indexed, is_polar) =
                    build_part_into(arena, part_idx, part, arena_is_projected, &mut buf);
                (prepared, indexed, is_polar, buf)
            })
            .collect();

        let mut total_rings = 0usize;
        let mut total_edges = 0usize;
        let mut total_clip = 0usize;
        let mut total_slab_offsets = 0usize;
        let mut total_slab_edge_ids = 0usize;
        for (_, _, _, buf) in &per_part {
            total_rings += buf.rings.len();
            total_edges += buf.edges.len();
            total_clip += buf.clip_lons.len();
            total_slab_offsets += buf.slab_offsets.len();
            total_slab_edge_ids += buf.slab_edge_ids.len();
        }

        let mut entries = Vec::with_capacity(per_part.len());
        let mut parts = Vec::with_capacity(per_part.len());
        let mut rings = Vec::with_capacity(total_rings);
        let mut edges = Vec::with_capacity(total_edges);
        let mut clip_lons = Vec::with_capacity(total_clip);
        let mut clip_lats = Vec::with_capacity(total_clip);
        let mut slab_offsets = Vec::with_capacity(total_slab_offsets);
        let mut slab_edge_ids = Vec::with_capacity(total_slab_edge_ids);
        let mut polar_parts = Vec::new();
        let mut global_bbox: Option<BBox> = None;

        for (mut prepared, indexed, is_polar, buf) in per_part {
            let ring_base = rings.len() as u32;
            let edge_base = edges.len() as u32;
            let clip_base = clip_lons.len() as u32;
            let slab_offset_base = slab_offsets.len() as u32;
            let slab_edge_base = slab_edge_ids.len() as u32;

            rings.extend(buf.rings.into_iter().map(|mut r| {
                r.clip_v_start += clip_base;
                r.edge_start += edge_base;
                r
            }));
            edges.extend(buf.edges);
            clip_lons.extend(buf.clip_lons);
            clip_lats.extend(buf.clip_lats);
            slab_offsets.extend(buf.slab_offsets.into_iter().map(|o| o + slab_edge_base));
            slab_edge_ids.extend(buf.slab_edge_ids.into_iter().map(|e| e + edge_base));

            prepared.ring_start = ring_base;
            prepared.edge_start = edge_base;
            prepared.slab_offset_start = slab_offset_base;

            if is_polar {
                polar_parts.push(indexed.part_idx);
            }
            global_bbox = Some(match global_bbox {
                Some(g) => g.union(&prepared.bbox),
                None => prepared.bbox,
            });
            entries.push(indexed);
            parts.push(prepared);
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
    pub fn rings(&self) -> &[PreparedRing] {
        &self.rings
    }

    #[inline]
    pub fn slab_offsets(&self) -> &[u32] {
        &self.slab_offsets
    }

    #[inline]
    pub fn all_slab_edge_ids(&self) -> &[u32] {
        &self.slab_edge_ids
    }

    #[inline]
    pub fn polar_part_indices(&self) -> &[u32] {
        &self.polar_parts
    }

    #[inline]
    pub fn global_bbox(&self) -> Option<BBox> {
        self.global_bbox
    }

    /// Computes per-region bounding boxes from unwrapped, branch-aligned part extents
    /// (normalizing geographic part bboxes exceeding `±360°` back into `[-360°, 360°]`
    /// so `[0, 360]` seam-crossing polygons remain valid geographic bounds).
    pub fn region_bboxes(&self, arena: &RegionArena) -> Vec<BBox> {
        let mut out = Vec::with_capacity(arena.regions.len());
        for rec in &arena.regions {
            let p_start = rec.part_start as usize;
            let p_end = (p_start + rec.part_count as usize).min(self.parts.len());
            let mut acc: Option<BBox> = None;
            for part in &self.parts[p_start..p_end] {
                let mut b = part.bbox;
                if !self.is_projected {
                    let shift = geo_360_clamp_shift(b.min_lon, b.max_lon);
                    if shift != 0.0 {
                        b = b.shifted_lon(shift);
                    }
                }
                acc = Some(match acc {
                    Some(prev) => prev.union(&b),
                    None => b,
                });
            }
            out.push(acc.unwrap_or(rec.bbox));
        }
        out
    }

    #[inline]
    pub(crate) fn is_projected(&self) -> bool {
        self.is_projected
    }

    #[inline]
    pub(crate) fn tree_root(&self) -> &ParentNode<IndexedPart> {
        self.tree.root()
    }

    /// Lazily builds and returns the 3D unit-sphere acceleration index for nearest-boundary queries.
    #[inline]
    pub(crate) fn spherical_index(&self) -> &SphericalIndex {
        self.spherical_index.get_or_init(|| {
            SphericalIndex::build(
                self.tree.root(),
                &self.parts,
                &self.edges,
                self.is_projected,
            )
        })
    }

    /// Lazily builds and returns per-edge 3D spherical arc vectors (subdividing geographic
    /// super-hemispheric edges with `|Δlon| > 180°` into minor great-circle sub-arcs).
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

    /// Returns the inclusive Y-slab index range covering the latitude band `[y0, y1]`
    /// if the part uses a Y-slab index, or `None` when `part.slab_count == 0`.
    #[inline]
    pub fn slab_range_for_lat_band(
        &self,
        part: &PreparedPart,
        y0: f64,
        y1: f64,
    ) -> Option<RangeInclusive<usize>> {
        if part.slab_count == 0 {
            return None;
        }
        let (lo, hi) = if y0 <= y1 { (y0, y1) } else { (y1, y0) };
        let max_s = (part.slab_count - 1) as isize;
        let s0 = (((lo - part.slab_lat_min) * part.slab_inv_height).floor() as isize)
            .clamp(0, max_s) as usize;
        let s1 = (((hi - part.slab_lat_min) * part.slab_inv_height).floor() as isize)
            .clamp(0, max_s) as usize;
        Some(s0..=s1)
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

    /// Visits candidate edges of `part` from the Y-slabs covering `[y_min, y_max]`
    /// (or all part edges when unslabbed), stopping early when `visit` returns `true`.
    ///
    /// When `y_min == y_max`, at most one slab is scanned so every edge is visited at most once.
    #[inline]
    pub(crate) fn for_each_part_edge_in_y_range<F>(
        &self,
        part: &PreparedPart,
        y_min: f64,
        y_max: f64,
        mut visit: F,
    ) -> bool
    where
        F: FnMut(&Edge2D) -> bool,
    {
        if y_max < part.bbox.min_lat || y_min > part.bbox.max_lat {
            return false;
        }
        if part.slab_count == 0 {
            for e in self.part_edges(part) {
                if visit(e) {
                    return true;
                }
            }
            return false;
        }
        let s0 = (((y_min - part.slab_lat_min) * part.slab_inv_height).floor() as isize)
            .clamp(0, (part.slab_count - 1) as isize) as usize;
        let s1 = (((y_max - part.slab_lat_min) * part.slab_inv_height).floor() as isize)
            .clamp(0, (part.slab_count - 1) as isize) as usize;
        for s in s0..=s1 {
            for &e_idx in self.slab_edge_ids(part, s) {
                if visit(&self.edges[e_idx as usize]) {
                    return true;
                }
            }
        }
        false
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
        self.for_each_part_edge_in_y_range(part, ry0, ry1, |e| {
            e.y_max >= ry0
                && e.y_min <= ry1
                && e.x_max >= rx0
                && e.x_min <= rx1
                && segment_intersects_aabb(e.x0, e.y0, e.x1, e.y1, rx0, ry0, rx1, ry1)
        })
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
        crate::overlap::has_overlap(self, n_regions)
    }
}
