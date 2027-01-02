//! Pure-Rust 2D discrete raster mask polygonization into `PreparedRegions` (zero GDAL/GeoPandas deps).

use std::collections::HashMap;

use rstar::{Envelope, PointDistance, RTree, RTreeObject, AABB};

use crate::geometry::{PolygonPartInput, RegionArenaBuilder};
use crate::{CoreError, PreparedRegions, RegionArena};

/// Minimum exterior ring count before building an `rstar::RTree` for hole matching.
const HOLE_RTREE_EXTERIOR_THRESHOLD: usize = 16;

#[derive(Clone, Copy)]
struct IndexedExterior {
    ext_idx: usize,
    area2: f64,
    bbox: AABB<[f64; 2]>,
}

impl RTreeObject for IndexedExterior {
    type Envelope = AABB<[f64; 2]>;

    #[inline]
    fn envelope(&self) -> Self::Envelope {
        self.bbox
    }
}

impl PointDistance for IndexedExterior {
    #[inline]
    fn distance_2(&self, point: &[f64; 2]) -> f64 {
        self.bbox.distance_2(point)
    }

    #[inline]
    fn contains_point(&self, point: &[f64; 2]) -> bool {
        self.bbox.contains_point(point)
    }
}

/// Traces closed boundaries from a discrete 2D `i32` region label grid into a [`RegionArena`].
///
/// - Skips `fill_value` cells.
/// - Emits clean CCW exterior boundaries and CW interior holes using a deterministic
///   right-most turn rule at diagonal saddle corners.
/// - Collapses collinear staircase edges and optionally runs Douglas–Peucker simplification.
pub fn polygonize_2d_mask_to_arena(
    mask: &[i32],
    shape: (usize, usize),
    lon_edges: &[(f64, f64)],
    lat_edges: &[(f64, f64)],
    fill_value: i32,
    simplify_tol: Option<f64>,
) -> Result<(Vec<i32>, RegionArena), CoreError> {
    let (n_lat, n_lon) = shape;
    let total = n_lat
        .checked_mul(n_lon)
        .ok_or_else(|| CoreError::InvalidGrid("mask dimensions overflow".to_string()))?;
    if mask.len() != total {
        return Err(CoreError::InvalidGrid(format!(
            "mask length ({}) does not match shape ({n_lat}, {n_lon})",
            mask.len()
        )));
    }
    if lon_edges.len() != n_lon || lat_edges.len() != n_lat {
        return Err(CoreError::InvalidGrid(
            "lon_edges/lat_edges lengths must match mask shape".to_string(),
        ));
    }
    if let Some(tol) = simplify_tol {
        if !tol.is_finite() || tol < 0.0 {
            return Err(CoreError::InvalidGrid(format!(
                "simplify_tol must be finite and >= 0, got {tol}"
            )));
        }
    }

    if total == 0 {
        let builder = RegionArenaBuilder::new();
        return Ok((Vec::new(), builder.build()));
    }

    let lon_asc = n_lon < 2 || lon_edges[1].0 >= lon_edges[0].0;
    let lat_asc = n_lat < 2 || lat_edges[1].0 >= lat_edges[0].0;

    // Canonicalize discrete node axes (0..=n_lon, 0..=n_lat) in strictly ascending index order.
    let mut lon_nodes = vec![0.0_f64; n_lon + 1];
    let mut lat_nodes = vec![0.0_f64; n_lat + 1];
    for (c, &(x0, x1)) in lon_edges.iter().enumerate().take(n_lon) {
        let (lo, hi) = if x0 <= x1 { (x0, x1) } else { (x1, x0) };
        let ix = if lon_asc { c } else { n_lon - 1 - c };
        lon_nodes[ix] = lo;
        lon_nodes[ix + 1] = hi;
    }
    for (r, &(y0, y1)) in lat_edges.iter().enumerate().take(n_lat) {
        let (lo, hi) = if y0 <= y1 { (y0, y1) } else { (y1, y0) };
        let iy = if lat_asc { r } else { n_lat - 1 - r };
        lat_nodes[iy] = lo;
        lat_nodes[iy + 1] = hi;
    }

    // Reorder labels into canonical ascending `(iy, ix)` lattice for clean edge indexing.
    let mut grid = vec![fill_value; total];
    let mut unique_labels: Vec<i32> = Vec::new();
    let mut seen: HashMap<i32, usize> = HashMap::new();
    for r in 0..n_lat {
        let iy = if lat_asc { r } else { n_lat - 1 - r };
        for c in 0..n_lon {
            let v = mask[r * n_lon + c];
            if v == fill_value {
                continue;
            }
            let ix = if lon_asc { c } else { n_lon - 1 - c };
            grid[iy * n_lon + ix] = v;
            if let std::collections::hash_map::Entry::Vacant(e) = seen.entry(v) {
                e.insert(unique_labels.len());
                unique_labels.push(v);
            }
        }
    }

    if unique_labels.is_empty() {
        let builder = RegionArenaBuilder::new();
        return Ok((Vec::new(), builder.build()));
    }
    unique_labels.sort_unstable();
    let label_to_idx: HashMap<i32, usize> = unique_labels
        .iter()
        .enumerate()
        .map(|(i, &lbl)| (lbl, i))
        .collect();

    // Directions: 0 = +x (Right), 1 = +y (Up), 2 = -x (Left), 3 = -y (Down)
    #[derive(Clone, Copy)]
    struct Edge {
        end: (usize, usize),
        dir: u8,
        used: bool,
    }

    let n_regions = unique_labels.len();
    let mut region_edges: Vec<HashMap<(usize, usize), Vec<Edge>>> = vec![HashMap::new(); n_regions];

    for iy in 0..n_lat {
        for ix in 0..n_lon {
            let lbl = grid[iy * n_lon + ix];
            if lbl == fill_value {
                continue;
            }
            let ridx = label_to_idx[&lbl];
            let adj = &mut region_edges[ridx];
            // Bottom edge (ix, iy) -> (ix+1, iy), dir=0 (+x)
            if iy == 0 || grid[(iy - 1) * n_lon + ix] != lbl {
                adj.entry((ix, iy)).or_default().push(Edge {
                    end: (ix + 1, iy),
                    dir: 0,
                    used: false,
                });
            }
            // Right edge (ix+1, iy) -> (ix+1, iy+1), dir=1 (+y)
            if ix + 1 == n_lon || grid[iy * n_lon + (ix + 1)] != lbl {
                adj.entry((ix + 1, iy)).or_default().push(Edge {
                    end: (ix + 1, iy + 1),
                    dir: 1,
                    used: false,
                });
            }
            // Top edge (ix+1, iy+1) -> (ix, iy+1), dir=2 (-x)
            if iy + 1 == n_lat || grid[(iy + 1) * n_lon + ix] != lbl {
                adj.entry((ix + 1, iy + 1)).or_default().push(Edge {
                    end: (ix, iy + 1),
                    dir: 2,
                    used: false,
                });
            }
            // Left edge (ix, iy+1) -> (ix, iy), dir=3 (-y)
            if ix == 0 || grid[iy * n_lon + (ix - 1)] != lbl {
                adj.entry((ix, iy + 1)).or_default().push(Edge {
                    end: (ix, iy),
                    dir: 3,
                    used: false,
                });
            }
        }
    }

    let mut builder = RegionArenaBuilder::new();
    let mut emitted_labels = Vec::with_capacity(unique_labels.len());
    for (ridx, &label) in unique_labels.iter().enumerate() {
        let mut adj = std::mem::take(&mut region_edges[ridx]);
        let mut start_keys: Vec<(usize, usize)> = adj.keys().copied().collect();
        start_keys.sort_unstable();

        let mut exteriors: Vec<(Vec<(f64, f64)>, f64)> = Vec::new();
        let mut holes: Vec<Vec<(f64, f64)>> = Vec::new();

        for start_v in start_keys {
            loop {
                let first_opt = adj
                    .get_mut(&start_v)
                    .and_then(|list| list.iter_mut().find(|e| !e.used))
                    .map(|e| {
                        e.used = true;
                        (e.end, e.dir)
                    });
                let Some((cur_v, first_dir)) = first_opt else {
                    break;
                };

                // Trace directed boundary edges with stack-based saddle cycle splitting so
                // every emitted ring is simple (no bowtie / figure-8 self-intersections).
                let mut stack_v: Vec<(usize, usize)> = vec![start_v, cur_v];
                let mut stack_dir: Vec<u8> = vec![first_dir];
                let mut pos_map: HashMap<(usize, usize), usize> = HashMap::new();
                pos_map.insert(start_v, 0);
                pos_map.insert(cur_v, 1);

                while stack_v.len() > 1 {
                    let (Some(&tip_v), Some(&cur_dir)) = (stack_v.last(), stack_dir.last()) else {
                        break;
                    };
                    let next_opt = adj.get_mut(&tip_v).and_then(|list| {
                        // Prefer sharpest right turn: (cur_dir + 3) % 4, cur_dir, (cur_dir + 1) % 4, (cur_dir + 2) % 4
                        let pref = [
                            (cur_dir + 3) & 3,
                            cur_dir,
                            (cur_dir + 1) & 3,
                            (cur_dir + 2) & 3,
                        ];
                        for want in pref {
                            if let Some(edge) = list.iter_mut().find(|e| !e.used && e.dir == want) {
                                edge.used = true;
                                return Some((edge.end, edge.dir));
                            }
                        }
                        None
                    });
                    let Some((nxt, ndir)) = next_opt else {
                        break;
                    };

                    if let Some(&idx) = pos_map.get(&nxt) {
                        // Extract simple closed sub-cycle `stack_v[idx..] -> nxt` and collapse collinear segments.
                        let mut grid_pts: Vec<(usize, usize)> = Vec::new();
                        let mut edge_dirs: Vec<u8> = Vec::new();
                        let m = stack_v.len() - idx;
                        for k in 0..m {
                            let d = if k + 1 < m { stack_dir[idx + k] } else { ndir };
                            let v0 = stack_v[idx + k];
                            let v1 = if k + 1 < m { stack_v[idx + k + 1] } else { nxt };
                            if edge_dirs.last() == Some(&d) {
                                if let Some(last_pt) = grid_pts.last_mut() {
                                    *last_pt = v1;
                                }
                            } else {
                                if grid_pts.is_empty() {
                                    grid_pts.push(v0);
                                }
                                grid_pts.push(v1);
                                edge_dirs.push(d);
                            }
                        }
                        if edge_dirs.len() >= 2 && edge_dirs.first() == edge_dirs.last() {
                            grid_pts.pop();
                            if let Some(&last_pt) = grid_pts.last() {
                                grid_pts[0] = last_pt;
                            }
                        }

                        if grid_pts.len() >= 4 {
                            let mut ring: Vec<(f64, f64)> = grid_pts
                                .into_iter()
                                .map(|(vx, vy)| (lon_nodes[vx], lat_nodes[vy]))
                                .collect();
                            if let Some(tol) = simplify_tol {
                                if tol > 0.0 && ring.len() > 5 {
                                    ring = simplify_closed_ring(&ring, tol);
                                }
                            }
                            let area2 = signed_area_2(&ring);
                            if area2.abs() > 1e-18 {
                                if area2 > 0.0 {
                                    exteriors.push((ring, area2));
                                } else {
                                    holes.push(ring);
                                }
                            }
                        }

                        for v in &stack_v[idx + 1..] {
                            pos_map.remove(v);
                        }
                        stack_v.truncate(idx + 1);
                        stack_dir.truncate(idx);
                    } else {
                        let new_idx = stack_v.len();
                        stack_v.push(nxt);
                        stack_dir.push(ndir);
                        pos_map.insert(nxt, new_idx);
                    }
                }
            }
        }

        if exteriors.is_empty() {
            continue;
        }

        // Assign each hole ring to its smallest enclosing exterior ring.
        exteriors.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut part_holes: Vec<Vec<Vec<(f64, f64)>>> = vec![Vec::new(); exteriors.len()];
        if !holes.is_empty() {
            if exteriors.len() <= HOLE_RTREE_EXTERIOR_THRESHOLD {
                for h in holes {
                    if let Some(test_pt) = ring_test_point(&h) {
                        for (e_idx, (ext, _)) in exteriors.iter().enumerate() {
                            if point_in_ring(test_pt.0, test_pt.1, ext) {
                                part_holes[e_idx].push(h);
                                break;
                            }
                        }
                    }
                }
            } else {
                let entries: Vec<IndexedExterior> = exteriors
                    .iter()
                    .enumerate()
                    .map(|(ext_idx, (ext, area2))| IndexedExterior {
                        ext_idx,
                        area2: *area2,
                        bbox: ring_aabb(ext),
                    })
                    .collect();
                let tree = RTree::bulk_load(entries);
                let mut candidates: Vec<(usize, f64)> = Vec::new();
                for h in holes {
                    if let Some(test_pt) = ring_test_point(&h) {
                        candidates.clear();
                        candidates.extend(
                            tree.locate_all_at_point([test_pt.0, test_pt.1])
                                .map(|entry| (entry.ext_idx, entry.area2)),
                        );
                        if candidates.len() > 1 {
                            candidates.sort_unstable_by(|a, b| {
                                a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0))
                            });
                        }
                        for &(e_idx, _) in &candidates {
                            if point_in_ring(test_pt.0, test_pt.1, &exteriors[e_idx].0) {
                                part_holes[e_idx].push(h);
                                break;
                            }
                        }
                    }
                }
            }
        }
        type PartCoords = (Vec<f64>, Vec<f64>, Vec<(Vec<f64>, Vec<f64>)>);
        let part_storage: Vec<PartCoords> = exteriors
            .into_iter()
            .zip(part_holes)
            .map(|((ext, _), h_list)| {
                let ext_x: Vec<f64> = ext.iter().map(|p| p.0).collect();
                let ext_y: Vec<f64> = ext.iter().map(|p| p.1).collect();
                let hole_pairs: Vec<(Vec<f64>, Vec<f64>)> = h_list
                    .into_iter()
                    .map(|hr| {
                        let hx = hr.iter().map(|p| p.0).collect();
                        let hy = hr.iter().map(|p| p.1).collect();
                        (hx, hy)
                    })
                    .collect();
                (ext_x, ext_y, hole_pairs)
            })
            .collect();

        let parts: Vec<PolygonPartInput<'_>> = part_storage
            .iter()
            .map(|(ext_x, ext_y, hole_pairs)| {
                let hole_refs: Vec<(&[f64], &[f64])> = hole_pairs
                    .iter()
                    .map(|(hx, hy)| (hx.as_slice(), hy.as_slice()))
                    .collect();
                (ext_x.as_slice(), ext_y.as_slice(), hole_refs)
            })
            .collect();

        let name = format!("Region{label}");
        let abbrev = format!("r{label}");
        builder.push_region(label, &name, &abbrev, None, &parts)?;
        emitted_labels.push(label);
    }

    Ok((emitted_labels, builder.build()))
}

/// Polygonizes a 2D discrete raster mask directly into [`PreparedRegions`].
pub fn polygonize_2d_mask(
    mask: &[i32],
    shape: (usize, usize),
    lon_edges: &[(f64, f64)],
    lat_edges: &[(f64, f64)],
    fill_value: i32,
    simplify_tol: Option<f64>,
) -> Result<(Vec<i32>, PreparedRegions), CoreError> {
    let (labels, arena) =
        polygonize_2d_mask_to_arena(mask, shape, lon_edges, lat_edges, fill_value, simplify_tol)?;
    let prepared = PreparedRegions::new(arena)?;
    Ok((labels, prepared))
}

#[inline]
fn signed_area_2(ring: &[(f64, f64)]) -> f64 {
    let mut sum = 0.0;
    for w in ring.windows(2) {
        sum += w[0].0 * w[1].1 - w[1].0 * w[0].1;
    }
    sum
}

#[inline]
fn ring_aabb(ring: &[(f64, f64)]) -> AABB<[f64; 2]> {
    let Some(&(x0, y0)) = ring.first() else {
        return AABB::from_corners([0.0, 0.0], [0.0, 0.0]);
    };
    let mut min_x = x0;
    let mut max_x = x0;
    let mut min_y = y0;
    let mut max_y = y0;
    for &(x, y) in &ring[1..] {
        if x < min_x {
            min_x = x;
        } else if x > max_x {
            max_x = x;
        }
        if y < min_y {
            min_y = y;
        } else if y > max_y {
            max_y = y;
        }
    }
    AABB::from_corners([min_x, min_y], [max_x, max_y])
}

#[inline]
fn ring_test_point(ring: &[(f64, f64)]) -> Option<(f64, f64)> {
    if ring.len() < 2 {
        return None;
    }
    Some((0.5 * (ring[0].0 + ring[1].0), 0.5 * (ring[0].1 + ring[1].1)))
}

#[inline]
fn point_in_ring(px: f64, py: f64, ring: &[(f64, f64)]) -> bool {
    let mut inside = false;
    for w in ring.windows(2) {
        let (x0, y0) = w[0];
        let (x1, y1) = w[1];
        let cond = (y0 > py) != (y1 > py);
        if cond {
            let x_int = (x1 - x0) * (py - y0) / (y1 - y0) + x0;
            if px < x_int {
                inside = !inside;
            }
        }
    }
    inside
}

fn dp_simplify_open(pts: &[(f64, f64)], tol2: f64, out: &mut Vec<(f64, f64)>) {
    if pts.len() <= 2 {
        out.extend_from_slice(pts);
        return;
    }
    let a = pts[0];
    let b = pts[pts.len() - 1];
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let len2 = dx * dx + dy * dy;

    let mut max_d2 = -1.0_f64;
    let mut max_i = 0usize;
    for (i, &p) in pts.iter().enumerate().take(pts.len() - 1).skip(1) {
        let d2 = if len2 <= 0.0 {
            let px = p.0 - a.0;
            let py = p.1 - a.1;
            px * px + py * py
        } else {
            let t = ((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len2;
            let proj_x = a.0 + t * dx;
            let proj_y = a.1 + t * dy;
            let ex = p.0 - proj_x;
            let ey = p.1 - proj_y;
            ex * ex + ey * ey
        };
        if d2 > max_d2 {
            max_d2 = d2;
            max_i = i;
        }
    }
    if max_d2 > tol2 {
        dp_simplify_open(&pts[..=max_i], tol2, out);
        out.pop();
        dp_simplify_open(&pts[max_i..], tol2, out);
    } else {
        out.push(a);
        out.push(b);
    }
}

fn simplify_closed_ring(ring: &[(f64, f64)], tol: f64) -> Vec<(f64, f64)> {
    let n = ring.len();
    if n <= 5 {
        return ring.to_vec();
    }
    let unique = &ring[..n - 1];
    let split = unique.len() / 2;
    let mut first_half = Vec::with_capacity(split + 1);
    first_half.extend_from_slice(&unique[..=split]);
    let mut second_half = Vec::with_capacity(unique.len() - split + 1);
    second_half.extend_from_slice(&unique[split..]);
    second_half.push(unique[0]);

    let tol2 = tol * tol;
    let mut out1 = Vec::new();
    dp_simplify_open(&first_half, tol2, &mut out1);
    let mut out2 = Vec::new();
    dp_simplify_open(&second_half, tol2, &mut out2);
    out1.pop();
    out1.extend(out2);
    if out1.len() < 4 || out1.first() != out1.last() {
        return ring.to_vec();
    }
    out1
}
