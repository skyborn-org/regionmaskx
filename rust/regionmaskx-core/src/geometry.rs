//! Geometry normalization, antimeridian unwrapping, polar-cap detection,
//! GCJ-02/WGS-84 datum transforms, and bounding-box / cell-edge utilities.

use std::f64::consts::PI;

use crate::{BBox, CoreError, PoleMode, PolygonPart, RegionArena, RegionRecord, RingMeta};

const KRASOVSKY_A: f64 = 6_378_245.0;
const KRASOVSKY_EE: f64 = 0.006_693_421_622_965_943;

/// Degrees-to-radians conversion factor (`pi / 180`).
pub(crate) const DEG2RAD: f64 = PI / 180.0;

/// Squared cross-product norm threshold below which two unit-sphere endpoints are treated
/// as degenerate (coincident or antipodal).
pub(crate) const DEGENERATE_CROSS_NORM2_EPS: f64 = 1e-24;

/// Converts geographic `(lon_deg, lat_deg)` to a 3D unit vector on `S^2`.
#[inline]
pub(crate) fn lon_lat_to_unit(lon_deg: f64, lat_deg: f64) -> [f64; 3] {
    let phi = lat_deg.clamp(-90.0, 90.0) * DEG2RAD;
    let lam = lon_deg * DEG2RAD;
    let cphi = phi.cos();
    [cphi * lam.cos(), cphi * lam.sin(), phi.sin()]
}

/// 3D Euclidean dot product.
#[inline]
pub(crate) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// 3D Euclidean cross product.
#[inline]
pub(crate) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Cancellation-resistant 3D cross product `a x b` for unit vectors on `S^2`,
/// preserving full precision on both micro-segments (`b ~= a`) and near-antipodal arcs (`b ~= -a`).
#[inline]
pub(crate) fn unit_arc_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    let d = if dot3(a, b) >= 0.0 {
        [b[0] - a[0], b[1] - a[1], b[2] - a[2]]
    } else {
        [b[0] + a[0], b[1] + a[1], b[2] + a[2]]
    };
    cross3(a, d)
}

/// Squared 3D chord distance between two points on `S^2`.
#[inline]
pub(crate) fn chord_dist2(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

/// Exact great-circle central angle in radians corresponding to a squared 3D chord distance.
#[inline]
pub(crate) fn chord_dist2_to_angle_rad(d2: f64) -> f64 {
    let chord_half = 0.5 * d2.max(0.0).sqrt();
    2.0 * chord_half.clamp(0.0, 1.0).asin()
}

/// Exact great-circle central angle in radians between two unit vectors on `S^2`.
#[inline]
pub(crate) fn chord_angle_rad(a: [f64; 3], b: [f64; 3]) -> f64 {
    chord_dist2_to_angle_rad(chord_dist2(a, b))
}

/// Axis-aligned bounding box in 3D unit-sphere coordinates (`S^2` subset of `[-1, 1]^3`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SphericalAabb3 {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

impl SphericalAabb3 {
    pub const FULL_SPHERE: Self = Self {
        min: [-1.0; 3],
        max: [1.0; 3],
    };

    pub const EMPTY: Self = Self {
        min: [f64::INFINITY; 3],
        max: [f64::NEG_INFINITY; 3],
    };

    #[inline]
    pub const fn from_point(p: [f64; 3]) -> Self {
        Self { min: p, max: p }
    }

    #[inline]
    pub fn union(&self, other: &Self) -> Self {
        Self {
            min: [
                self.min[0].min(other.min[0]),
                self.min[1].min(other.min[1]),
                self.min[2].min(other.min[2]),
            ],
            max: [
                self.max[0].max(other.max[0]),
                self.max[1].max(other.max[1]),
                self.max[2].max(other.max[2]),
            ],
        }
    }

    /// Squared Euclidean (chord) distance from unit vector `p` to this 3D AABB.
    #[inline]
    pub fn min_chord_dist2(&self, p: [f64; 3]) -> f64 {
        let dx = (self.min[0] - p[0]).max(p[0] - self.max[0]).max(0.0);
        let dy = (self.min[1] - p[1]).max(p[1] - self.max[1]).max(0.0);
        let dz = (self.min[2] - p[2]).max(p[2] - self.max[2]).max(0.0);
        dx * dx + dy * dy + dz * dz
    }
}

impl BBox {
    /// Returns the union (smallest enclosing bounding box) of `self` and `other`.
    #[inline]
    pub const fn union(&self, other: &Self) -> Self {
        Self {
            min_lon: if self.min_lon < other.min_lon {
                self.min_lon
            } else {
                other.min_lon
            },
            min_lat: if self.min_lat < other.min_lat {
                self.min_lat
            } else {
                other.min_lat
            },
            max_lon: if self.max_lon > other.max_lon {
                self.max_lon
            } else {
                other.max_lon
            },
            max_lat: if self.max_lat > other.max_lat {
                self.max_lat
            } else {
                other.max_lat
            },
        }
    }

    /// Returns `true` if `self` and `other` intersect (closed bounds).
    #[inline]
    pub fn intersects(&self, other: &Self) -> bool {
        self.min_lon <= other.max_lon
            && self.max_lon >= other.min_lon
            && self.min_lat <= other.max_lat
            && self.max_lat >= other.min_lat
    }

    /// Returns `true` if `(lon, lat)` lies within the closed bounding box.
    #[inline]
    pub fn contains_point(&self, lon: f64, lat: f64) -> bool {
        lon >= self.min_lon && lon <= self.max_lon && lat >= self.min_lat && lat <= self.max_lat
    }

    /// Returns the planar degree-space area of the bounding box (`0.0` if degenerate).
    #[inline]
    pub fn area(&self) -> f64 {
        (self.max_lon - self.min_lon).max(0.0) * (self.max_lat - self.min_lat).max(0.0)
    }

    /// Returns `self` shifted in longitude by `delta_lon`.
    #[inline]
    pub const fn shifted_lon(&self, delta_lon: f64) -> Self {
        Self {
            min_lon: self.min_lon + delta_lon,
            min_lat: self.min_lat,
            max_lon: self.max_lon + delta_lon,
            max_lat: self.max_lat,
        }
    }
}

/// Computes the union of a non-empty sequence of bounding boxes.
pub fn union_bboxes<'a>(bboxes: impl IntoIterator<Item = &'a BBox>) -> Option<BBox> {
    let mut iter = bboxes.into_iter();
    let mut acc = *iter.next()?;
    for b in iter {
        acc = acc.union(b);
    }
    Some(acc)
}

/// Normalizes a longitude into `[-180.0, 180.0]` or `[0.0, 360.0)` depending on `zero_to_360`.
#[inline]
pub fn normalize_lon(lon: f64, zero_to_360: bool) -> f64 {
    if zero_to_360 {
        let mut wrapped = lon.rem_euclid(360.0);
        if wrapped == 360.0 {
            wrapped = 0.0;
        }
        wrapped
    } else {
        let wrapped = (lon + 180.0).rem_euclid(360.0) - 180.0;
        if wrapped == -180.0 && lon > 0.0 {
            180.0
        } else {
            wrapped
        }
    }
}

/// Wraps a longitude difference into `(-180.0, 180.0]`.
#[inline]
pub fn wrap_delta_lon_180(dlon: f64) -> f64 {
    let wrapped = (dlon + 180.0).rem_euclid(360.0) - 180.0;
    if wrapped == -180.0 && dlon > 0.0 {
        180.0
    } else {
        wrapped
    }
}

/// Computes the signed planar area of a closed ring (`> 0` counter-clockwise, `< 0` clockwise).
pub fn ring_signed_area(lons: &[f64], lats: &[f64]) -> f64 {
    if lons.len() < 3 || lons.len() != lats.len() {
        return 0.0;
    }
    let x0 = lons[0];
    let y0 = lats[0];
    let mut acc = 0.0;
    for i in 0..lons.len() {
        let j = (i + 1) % lons.len();
        let ax = lons[i] - x0;
        let ay = lats[i] - y0;
        let bx = lons[j] - x0;
        let by = lats[j] - y0;
        acc += ax * by - bx * ay;
    }
    0.5 * acc
}

/// Computes the exact spherical signed area (`∮ sin(lat) dlon`, radians²) of a closed ring
/// with linear edges in `(lon_deg, lat_deg)`.
pub fn ring_spherical_signed_area(lons: &[f64], lats: &[f64]) -> f64 {
    if lons.len() < 3 || lons.len() != lats.len() {
        return 0.0;
    }
    let mut acc = 0.0;
    for i in 0..lons.len() {
        let j = (i + 1) % lons.len();
        let dlon = (lons[j] - lons[i]) * DEG2RAD;
        if dlon == 0.0 {
            continue;
        }
        let phi0 = (lats[i].clamp(-90.0, 90.0)) * DEG2RAD;
        let phi1 = (lats[j].clamp(-90.0, 90.0)) * DEG2RAD;
        let mid_phi = 0.5 * (phi0 + phi1);
        let half_dphi = 0.5 * (phi1 - phi0);
        let sinc = if half_dphi.abs() < 1e-6 {
            let h2 = half_dphi * half_dphi;
            1.0 - h2 / 6.0 + (h2 * h2) / 120.0
        } else {
            half_dphi.sin() / half_dphi
        };
        acc += dlon * mid_phi.sin() * sinc;
    }
    acc
}

/// Computes the total unwrapped longitudinal winding (`∑ wrap_delta_lon_180(lon[i+1] - lon[i])`)
/// of a ring. Non-polar closed rings yield `~0.0`; polar rings yield `±360.0`.
pub fn ring_unwrapped_dlon_sum(lons: &[f64]) -> f64 {
    if lons.len() < 2 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..lons.len() {
        let j = (i + 1) % lons.len();
        let raw = lons[j] - lons[i];
        // A full 360-degree seam jump (e.g. +180 -> -180 along a pole edge) has zero angular change.
        let step = if (raw.abs() - 360.0).abs() < 1e-6 {
            0.0
        } else {
            wrap_delta_lon_180(raw)
        };
        sum += step;
    }
    sum
}

/// Classifies polar wrap-around topology for a closed ring.
///
/// Detects both open polar coastline loops (`|∑ dlon| > 180°`) and explicitly closed
/// full-`360°` polar caps touching `±90°`.
pub fn infer_pole_mode(lons: &[f64], lats: &[f64]) -> PoleMode {
    if lons.len() < 3 || lons.len() != lats.len() {
        return PoleMode::None;
    }
    let sum_dlon = ring_unwrapped_dlon_sum(lons);
    let mut min_lat = f64::INFINITY;
    let mut max_lat = f64::NEG_INFINITY;
    let mut min_lon = f64::INFINITY;
    let mut max_lon = f64::NEG_INFINITY;
    let mut lat_sum = 0.0;
    for (&x, &y) in lons.iter().zip(lats.iter()) {
        if x < min_lon {
            min_lon = x;
        }
        if x > max_lon {
            max_lon = x;
        }
        if y < min_lat {
            min_lat = y;
        }
        if y > max_lat {
            max_lat = y;
        }
        lat_sum += y;
    }

    let full_lon_span = (max_lon - min_lon) >= 359.999;
    let touches_north = max_lat >= 89.999;
    let touches_south = min_lat <= -89.999;

    if sum_dlon.abs() > 180.0 {
        // A non-polar full-360° zonal band with mixed edge granularity (e.g. a 360° south edge
        // paired with subdivided north edges) produces |sum_dlon| ~= 360° because
        // `ring_unwrapped_dlon_sum` zeros exact ±360° jumps, yet closes cleanly as a non-polar
        // band with paired vertical cut-seam spans at `min_lon` and `max_lon`.
        if full_lon_span && !touches_north && !touches_south {
            let mut min_lon_ymin = f64::INFINITY;
            let mut min_lon_ymax = f64::NEG_INFINITY;
            let mut max_lon_ymin = f64::INFINITY;
            let mut max_lon_ymax = f64::NEG_INFINITY;
            for (&x, &y) in lons.iter().zip(lats.iter()) {
                if (x - min_lon).abs() <= 1e-6 {
                    min_lon_ymin = min_lon_ymin.min(y);
                    min_lon_ymax = min_lon_ymax.max(y);
                }
                if (x - max_lon).abs() <= 1e-6 {
                    max_lon_ymin = max_lon_ymin.min(y);
                    max_lon_ymax = max_lon_ymax.max(y);
                }
            }
            if (min_lon_ymax - min_lon_ymin) > 1e-6
                && (max_lon_ymax - max_lon_ymin) > 1e-6
                && try_unwrap_full_circle_closed_ring(lons, lats).is_some()
            {
                return PoleMode::None;
            }
        }
        let mean_lat = lat_sum / (lons.len() as f64);
        return if mean_lat >= 0.0 {
            PoleMode::North
        } else {
            PoleMode::South
        };
    }

    if full_lon_span {
        match (touches_north, touches_south) {
            (true, true) => PoleMode::Both,
            (true, false) => PoleMode::North,
            (false, true) => PoleMode::South,
            (false, false) => PoleMode::None,
        }
    } else {
        PoleMode::None
    }
}

/// Returns `true` if the ring has any antimeridian seam jump (`270° < |dx| < 360°`)
/// or unwrapped coordinates extending beyond `[-180°, 180°]`.
pub fn ring_crosses_antimeridian(lons: &[f64]) -> bool {
    if lons.len() < 2 {
        return false;
    }
    let mut min_lon = f64::INFINITY;
    let mut max_lon = f64::NEG_INFINITY;
    for i in 0..lons.len() {
        let x0 = lons[i];
        let x1 = lons[(i + 1) % lons.len()];
        if x0 < min_lon {
            min_lon = x0;
        }
        if x0 > max_lon {
            max_lon = x0;
        }
        let d = (x1 - x0).abs();
        if d > 270.0 && d < 359.999 {
            return true;
        }
    }
    min_lon < -180.0 || max_lon > 180.0
}

/// Unwraps a ring's longitudes continuously so antimeridian seam jumps (`270° < |dlon| < 360°`)
/// become smooth steps in unwrapped `(lon, lat)` space without distorting wide prime-meridian boxes.
pub fn unwrap_ring_lons(lons: &[f64]) -> Vec<f64> {
    unwrap_ring_lons_with_pole(lons, true)
}

#[inline]
fn unwrap_lon_step(diff: f64, preserve_full_circle: bool) -> f64 {
    if preserve_full_circle && (diff.abs() - 360.0).abs() < 1e-6 {
        diff
    } else if diff.abs() > 270.0 {
        wrap_delta_lon_180(diff)
    } else {
        diff
    }
}

/// Unwraps a ring's longitudes continuously. When `preserve_full_circle` is `false` (non-polar
/// rings), exact `±360°` seam jumps (`+180° <-> -180°`) collapse to `0°` via `wrap_delta_lon_180`.
pub fn unwrap_ring_lons_with_pole(lons: &[f64], preserve_full_circle: bool) -> Vec<f64> {
    if lons.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(lons.len());
    out.push(lons[0]);
    let mut prev_raw = lons[0];
    let mut prev_unwrapped = lons[0];
    for &raw in &lons[1..] {
        let step = unwrap_lon_step(raw - prev_raw, preserve_full_circle);
        prev_unwrapped += step;
        out.push(prev_unwrapped);
        prev_raw = raw;
    }
    out
}

/// Unwraps `lons` preserving exact `±360°` jumps and returns `Some(full)` iff the ring closes
/// back to `full[0]` on the closing edge with non-degenerate planar area.
fn try_unwrap_full_circle_closed_ring(lons: &[f64], lats: &[f64]) -> Option<Vec<f64>> {
    let n = lons.len();
    if n < 3 || lats.len() != n {
        return None;
    }
    let full = unwrap_ring_lons_with_pole(lons, true);
    let close_diff = lons[0] - lons[n - 1];
    let full_end_x = full[n - 1] + unwrap_lon_step(close_diff, true);
    if (full_end_x - full[0]).abs() <= 1e-6 && ring_signed_area(&full, lats).abs() > 1e-12 {
        Some(full)
    } else {
        None
    }
}

/// Unwraps a non-polar ring's longitudes continuously while preserving full-`360°`
/// zonal bands (e.g. `[-180, 180]` or `[0, 360]`, including mixed 4- or 5-vertex rings)
/// without disturbing antimeridian rings that contain duplicate `±180°` seam vertices.
pub fn unwrap_nonpolar_ring_lons(lons: &[f64], lats: &[f64]) -> Vec<f64> {
    let cand = unwrap_ring_lons_with_pole(lons, false);
    let n = lons.len();
    if n < 3 || lats.len() != n {
        return cand;
    }
    let close_diff = lons[0] - lons[n - 1];
    let end_x = cand[n - 1] + unwrap_lon_step(close_diff, false);
    let closes = (end_x - cand[0]).abs() <= 1e-6;
    let area_collapsed = if closes {
        lon_min_max(lons).is_some_and(|(raw_min, raw_max)| {
            (raw_max - raw_min) >= 359.999 && ring_signed_area(&cand, lats).abs() <= 1e-12
        })
    } else {
        false
    };
    if !closes || area_collapsed {
        if let Some(full) = try_unwrap_full_circle_closed_ring(lons, lats) {
            return full;
        }
    }
    cand
}

/// Computes `(min_lon, max_lon)` of a non-empty longitude slice.
#[inline]
pub(crate) fn lon_min_max(lons: &[f64]) -> Option<(f64, f64)> {
    let &first = lons.first()?;
    let mut min_x = first;
    let mut max_x = first;
    for &x in &lons[1..] {
        if x < min_x {
            min_x = x;
        }
        if x > max_x {
            max_x = x;
        }
    }
    if min_x.is_finite() && max_x.is_finite() {
        Some((min_x, max_x))
    } else {
        None
    }
}

/// Returns the integer `360°` shift needed to bring `[min_x, max_x]` within `[-360°, 360°]`
/// (or `0.0` when already inside `[-360°, 360°]`).
#[inline]
pub(crate) fn geo_360_clamp_shift(min_x: f64, max_x: f64) -> f64 {
    if max_x > 360.0 || min_x < -360.0 {
        -360.0 * (0.5 * (min_x + max_x) / 360.0).round()
    } else {
        0.0
    }
}

/// Keeps a repaired geographic ring's longitudes within `[-360°, 360°]` by shifting an integer
/// multiple of `360°` if its unwrapped span exceeds `±360°` (e.g. `[350°, 370°]` -> `[-10°, 10°]`),
/// preventing misclassification as projected coordinates.
fn clamp_geo_lons_to_360_range(xs: &mut [f64]) {
    let Some((min_x, max_x)) = lon_min_max(xs) else {
        return;
    };
    let shift = geo_360_clamp_shift(min_x, max_x);
    if shift != 0.0 {
        for x in xs.iter_mut() {
            *x += shift;
        }
    }
}

/// Shifts a continuously unwrapped hole ring's longitudes in-place by an integer multiple of
/// `360°` so its longitudinal span aligns with (maximizing overlap/containment within) its
/// enclosing non-polar exterior ring's unwrapped interval `[ext_min_x, ext_max_x]`.
pub fn align_hole_lons_to_exterior_branch(hole_lons: &mut [f64], ext_min_x: f64, ext_max_x: f64) {
    if !ext_min_x.is_finite() || !ext_max_x.is_finite() {
        return;
    }
    let Some((h_min, h_max)) = lon_min_max(hole_lons) else {
        return;
    };
    let ext_mid = 0.5 * (ext_min_x + ext_max_x);
    let h_mid = 0.5 * (h_min + h_max);
    let k0 = ((ext_mid - h_mid) / 360.0).round() as i64;

    let mut best_k = k0;
    let mut best_overlap = f64::NEG_INFINITY;
    let mut best_contained = false;
    let mut best_mid_dist = f64::INFINITY;

    for k in (k0 - 1)..=(k0 + 1) {
        let shift = (k as f64) * 360.0;
        let s_min = h_min + shift;
        let s_max = h_max + shift;
        let overlap = (s_max.min(ext_max_x) - s_min.max(ext_min_x)).max(0.0);
        let contained = s_min >= ext_min_x - 1e-9 && s_max <= ext_max_x + 1e-9;
        let mid_dist = ((h_mid + shift) - ext_mid).abs();
        let better = if (overlap - best_overlap).abs() > 1e-9 {
            overlap > best_overlap
        } else if contained != best_contained {
            contained
        } else {
            mid_dist < best_mid_dist
        };
        if better {
            best_k = k;
            best_overlap = overlap;
            best_contained = contained;
            best_mid_dist = mid_dist;
        }
    }

    if best_k != 0 {
        let shift = (best_k as f64) * 360.0;
        for x in hole_lons.iter_mut() {
            *x += shift;
        }
    }
}

/// Computes the axis-aligned bounding box of coordinate slices.
pub fn compute_bbox(lons: &[f64], lats: &[f64]) -> Option<BBox> {
    if lons.is_empty() || lons.len() != lats.len() {
        return None;
    }
    let mut min_lon = f64::INFINITY;
    let mut min_lat = f64::INFINITY;
    let mut max_lon = f64::NEG_INFINITY;
    let mut max_lat = f64::NEG_INFINITY;
    for (&x, &y) in lons.iter().zip(lats.iter()) {
        if x < min_lon {
            min_lon = x;
        }
        if x > max_lon {
            max_lon = x;
        }
        if y < min_lat {
            min_lat = y;
        }
        if y > max_lat {
            max_lat = y;
        }
    }
    Some(BBox::new(min_lon, min_lat, max_lon, max_lat))
}

/// Computes integer `360°` longitude shifts `k` such that `[poly_min + 360*k, poly_max + 360*k]`
/// intersects `[grid_min, grid_max]`.
#[inline]
pub fn lon_wrap_shift_range(
    poly_min: f64,
    poly_max: f64,
    grid_min: f64,
    grid_max: f64,
    wrap_lon: bool,
) -> std::ops::RangeInclusive<i32> {
    if !wrap_lon {
        return 0..=0;
    }
    let k_start = ((grid_min - poly_max) / 360.0).ceil() as i32;
    let k_end = ((grid_max - poly_min) / 360.0).floor() as i32;
    k_start..=k_end
}

/// Infers ordered `(cell_min, cell_max)` bounds for a strictly monotonic 1D coordinate array
/// (ascending or descending), optionally clamping bounds to `clamp_range`.
pub fn infer_cell_edges(
    coords: &[f64],
    clamp_range: Option<(f64, f64)>,
) -> Result<Vec<(f64, f64)>, CoreError> {
    if coords.is_empty() {
        return Ok(Vec::new());
    }
    for &c in coords {
        if !c.is_finite() {
            return Err(CoreError::InvalidGrid(
                "coordinate array contains non-finite value".to_string(),
            ));
        }
    }
    let n = coords.len();
    let mut edges = Vec::with_capacity(n);
    if n == 1 {
        let mut lo = coords[0] - 0.5;
        let mut hi = coords[0] + 0.5;
        if let Some((c_lo, c_hi)) = clamp_range {
            lo = lo.max(c_lo);
            hi = hi.min(c_hi);
        }
        edges.push((lo, hi));
        return Ok(edges);
    }

    let ascending = coords[1] > coords[0];
    for i in 1..n {
        if ascending {
            if coords[i] <= coords[i - 1] {
                return Err(CoreError::InvalidGrid(
                    "coordinate array is not strictly monotonic ascending".to_string(),
                ));
            }
        } else if coords[i] >= coords[i - 1] {
            return Err(CoreError::InvalidGrid(
                "coordinate array is not strictly monotonic descending".to_string(),
            ));
        }
    }

    for i in 0..n {
        let mut b0 = if i == 0 {
            coords[0] - 0.5 * (coords[1] - coords[0])
        } else {
            0.5 * (coords[i - 1] + coords[i])
        };
        let mut b1 = if i + 1 == n {
            coords[n - 1] + 0.5 * (coords[n - 1] - coords[n - 2])
        } else {
            0.5 * (coords[i] + coords[i + 1])
        };
        if b0 > b1 {
            std::mem::swap(&mut b0, &mut b1);
        }
        if let Some((c_lo, c_hi)) = clamp_range {
            b0 = b0.clamp(c_lo, c_hi);
            b1 = b1.clamp(c_lo, c_hi);
        }
        edges.push((b0, b1));
    }
    Ok(edges)
}

/// Infers cell boundary intervals for 1D `lat` / `y` coordinates, clamping to `[-90.0, 90.0]`
/// only when all coordinates lie within geographic latitude bounds.
pub fn infer_lat_edges(lat: &[f64]) -> Result<Vec<(f64, f64)>, CoreError> {
    let clamp = if lat.iter().all(|&y| (-90.0..=90.0).contains(&y)) {
        Some((-90.0, 90.0))
    } else {
        None
    };
    infer_cell_edges(lat, clamp)
}

/// Infers `(n_lat + 1, n_lon + 1)` cell corner boundaries `(lon_b, lat_b)` from 2D curvilinear
/// `(n_lat, n_lon)` cell center coordinates, unwrapping longitudes across the antimeridian
/// and clamping latitudes to `[-90.0, 90.0]`.
pub fn infer_curvilinear_bounds(
    lon: &[f64],
    lat: &[f64],
    shape: (usize, usize),
) -> Result<(Vec<f64>, Vec<f64>), CoreError> {
    let (n_lat, n_lon) = shape;
    let n_cells = n_lat
        .checked_mul(n_lon)
        .ok_or_else(|| CoreError::InvalidGrid("curvilinear shape overflow".to_string()))?;
    if lon.len() != n_cells || lat.len() != n_cells {
        return Err(CoreError::InvalidGrid(format!(
            "curvilinear lon/lat lengths ({}, {}) do not match shape ({}, {})",
            lon.len(),
            lat.len(),
            n_lat,
            n_lon
        )));
    }
    if n_lat == 0 || n_lon == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let b_rows = n_lat + 1;
    let b_cols = n_lon + 1;
    let b_len = b_rows
        .checked_mul(b_cols)
        .ok_or_else(|| CoreError::InvalidGrid("curvilinear bounds shape overflow".to_string()))?;
    let mut lon_b = vec![f64::NAN; b_len];
    let mut lat_b = vec![f64::NAN; b_len];

    let cell = |r: usize, c: usize| -> (f64, f64) {
        let idx = r * n_lon + c;
        (lon[idx], lat[idx])
    };

    let is_geo_lat = lat
        .iter()
        .all(|&y| !y.is_finite() || (-90.0..=90.0).contains(&y));

    #[inline]
    fn from_unit_vec(v: [f64; 3], ref_lon: Option<f64>) -> Option<(f64, f64)> {
        let norm2 = dot3(v, v);
        if !norm2.is_finite() || norm2 < DEGENERATE_CROSS_NORM2_EPS {
            return None;
        }
        let inv = 1.0 / norm2.sqrt();
        let vx = v[0] * inv;
        let vy = v[1] * inv;
        let vz = (v[2] * inv).clamp(-1.0, 1.0);
        let lat_out = vz.asin() / DEG2RAD;
        let lon_out = if vx * vx + vy * vy < DEGENERATE_CROSS_NORM2_EPS {
            ref_lon.unwrap_or(0.0)
        } else {
            let raw = vy.atan2(vx) / DEG2RAD;
            match ref_lon {
                Some(r) => r + wrap_delta_lon_180(raw - r),
                None => raw,
            }
        };
        Some((lon_out, lat_out))
    }

    let avg_finite = |pts: &[(f64, f64)]| -> (f64, f64) {
        let mut x0 = 0.0;
        let mut dx_sum = 0.0;
        let mut y_sum = 0.0;
        let mut max_dlon = 0.0_f64;
        let mut max_abs_lat = 0.0_f64;
        let mut cnt = 0usize;
        for &(x, y) in pts {
            if x.is_finite() && y.is_finite() {
                if cnt == 0 {
                    x0 = x;
                } else {
                    let dl = wrap_delta_lon_180(x - x0);
                    dx_sum += dl;
                    max_dlon = max_dlon.max(dl.abs());
                }
                max_abs_lat = max_abs_lat.max(y.abs());
                y_sum += y;
                cnt += 1;
            }
        }
        if cnt == 0 {
            return (f64::NAN, f64::NAN);
        }
        if cnt > 1 && is_geo_lat && (max_dlon > 90.0 || max_abs_lat > 80.0) {
            let mut sx = 0.0;
            let mut sy = 0.0;
            let mut sz = 0.0;
            for &(x, y) in pts {
                if x.is_finite() && y.is_finite() {
                    let u = lon_lat_to_unit(x, y);
                    sx += u[0];
                    sy += u[1];
                    sz += u[2];
                }
            }
            if let Some(res) = from_unit_vec([sx, sy, sz], Some(x0)) {
                return res;
            }
        }
        let k = cnt as f64;
        (x0 + dx_sum / k, y_sum / k)
    };

    let extrap = |near: (f64, f64), far: (f64, f64)| -> (f64, f64) {
        if !near.0.is_finite() || !near.1.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        if !far.0.is_finite() || !far.1.is_finite() {
            return near;
        }
        let dlon = wrap_delta_lon_180(far.0 - near.0);
        if is_geo_lat && (dlon.abs() > 90.0 || near.1.abs() > 80.0 || far.1.abs() > 80.0) {
            let u_near = lon_lat_to_unit(near.0, near.1);
            let u_far = lon_lat_to_unit(far.0, far.1);
            let u = [
                1.5 * u_near[0] - 0.5 * u_far[0],
                1.5 * u_near[1] - 0.5 * u_far[1],
                1.5 * u_near[2] - 0.5 * u_far[2],
            ];
            if let Some(res) = from_unit_vec(u, Some(near.0)) {
                return res;
            }
        }
        let dlat = far.1 - near.1;
        (near.0 - 0.5 * dlon, near.1 - 0.5 * dlat)
    };

    if n_lat == 1 && n_lon == 1 {
        let (x, y) = cell(0, 0);
        if x.is_finite() && y.is_finite() {
            lon_b = vec![x - 0.5, x + 0.5, x - 0.5, x + 0.5];
            lat_b = vec![
                (y - 0.5).clamp(-90.0, 90.0),
                (y - 0.5).clamp(-90.0, 90.0),
                (y + 0.5).clamp(-90.0, 90.0),
                (y + 0.5).clamp(-90.0, 90.0),
            ];
        }
        return Ok((lon_b, lat_b));
    }

    if n_lat == 1 {
        for bc in 0..b_cols {
            let (mx, my) = if bc == 0 {
                extrap(cell(0, 0), cell(0, 1))
            } else if bc == n_lon {
                extrap(cell(0, n_lon - 1), cell(0, n_lon - 2))
            } else {
                avg_finite(&[cell(0, bc - 1), cell(0, bc)])
            };
            if mx.is_finite() && my.is_finite() {
                lon_b[bc] = mx;
                lon_b[b_cols + bc] = mx;
                lat_b[bc] = (my - 0.5).clamp(-90.0, 90.0);
                lat_b[b_cols + bc] = (my + 0.5).clamp(-90.0, 90.0);
            }
        }
        return Ok((lon_b, lat_b));
    }

    if n_lon == 1 {
        for br in 0..b_rows {
            let (mx, my) = if br == 0 {
                extrap(cell(0, 0), cell(1, 0))
            } else if br == n_lat {
                extrap(cell(n_lat - 1, 0), cell(n_lat - 2, 0))
            } else {
                avg_finite(&[cell(br - 1, 0), cell(br, 0)])
            };
            if mx.is_finite() && my.is_finite() {
                let row_off = br * b_cols;
                lon_b[row_off] = mx - 0.5;
                lon_b[row_off + 1] = mx + 0.5;
                let cy = my.clamp(-90.0, 90.0);
                lat_b[row_off] = cy;
                lat_b[row_off + 1] = cy;
            }
        }
        return Ok((lon_b, lat_b));
    }

    // General 2D case: n_lat >= 2 && n_lon >= 2
    for r in 1..n_lat {
        for c in 1..n_lon {
            let (bx, by) = avg_finite(&[
                cell(r - 1, c - 1),
                cell(r - 1, c),
                cell(r, c - 1),
                cell(r, c),
            ]);
            let idx = r * b_cols + c;
            lon_b[idx] = bx;
            lat_b[idx] = by;
        }
    }

    for c in 1..n_lon {
        let m0 = avg_finite(&[cell(0, c - 1), cell(0, c)]);
        let m1 = avg_finite(&[cell(1, c - 1), cell(1, c)]);
        let (bx, by) = extrap(m0, m1);
        lon_b[c] = bx;
        lat_b[c] = by;

        let mt0 = avg_finite(&[cell(n_lat - 1, c - 1), cell(n_lat - 1, c)]);
        let mt1 = avg_finite(&[cell(n_lat - 2, c - 1), cell(n_lat - 2, c)]);
        let (tx, ty) = extrap(mt0, mt1);
        let top_idx = n_lat * b_cols + c;
        lon_b[top_idx] = tx;
        lat_b[top_idx] = ty;
    }

    for r in 1..n_lat {
        let m0 = avg_finite(&[cell(r - 1, 0), cell(r, 0)]);
        let m1 = avg_finite(&[cell(r - 1, 1), cell(r, 1)]);
        let (lx, ly) = extrap(m0, m1);
        let l_idx = r * b_cols;
        lon_b[l_idx] = lx;
        lat_b[l_idx] = ly;

        let mr0 = avg_finite(&[cell(r - 1, n_lon - 1), cell(r, n_lon - 1)]);
        let mr1 = avg_finite(&[cell(r - 1, n_lon - 2), cell(r, n_lon - 2)]);
        let (rx, ry) = extrap(mr0, mr1);
        let r_idx = r * b_cols + n_lon;
        lon_b[r_idx] = rx;
        lat_b[r_idx] = ry;
    }

    let corners = [
        (0, 0, 1, 1),
        (0, n_lon, 1, n_lon - 1),
        (n_lat, 0, n_lat - 1, 1),
        (n_lat, n_lon, n_lat - 1, n_lon - 1),
    ];
    for (br, bc, ar, ac) in corners {
        let p_row = (lon_b[br * b_cols + ac], lat_b[br * b_cols + ac]);
        let p_col = (lon_b[ar * b_cols + bc], lat_b[ar * b_cols + bc]);
        let p_diag = (lon_b[ar * b_cols + ac], lat_b[ar * b_cols + ac]);
        let dst = br * b_cols + bc;
        if p_row.0.is_finite()
            && p_row.1.is_finite()
            && p_col.0.is_finite()
            && p_col.1.is_finite()
            && p_diag.0.is_finite()
            && p_diag.1.is_finite()
        {
            let dl_row = wrap_delta_lon_180(p_row.0 - p_diag.0);
            let dl_col = wrap_delta_lon_180(p_col.0 - p_diag.0);
            if is_geo_lat
                && (dl_row.abs() > 90.0
                    || dl_col.abs() > 90.0
                    || p_row.1.abs() > 80.0
                    || p_col.1.abs() > 80.0
                    || p_diag.1.abs() > 80.0)
            {
                let u_row = lon_lat_to_unit(p_row.0, p_row.1);
                let u_col = lon_lat_to_unit(p_col.0, p_col.1);
                let u_diag = lon_lat_to_unit(p_diag.0, p_diag.1);
                if let Some((cx, cy)) = from_unit_vec(
                    [
                        u_row[0] + u_col[0] - u_diag[0],
                        u_row[1] + u_col[1] - u_diag[1],
                        u_row[2] + u_col[2] - u_diag[2],
                    ],
                    Some(p_diag.0),
                ) {
                    lon_b[dst] = cx;
                    lat_b[dst] = cy;
                    continue;
                }
            }
            lon_b[dst] = p_diag.0 + dl_row + dl_col;
            lat_b[dst] = p_row.1 + p_col.1 - p_diag.1;
        }
    }

    if is_geo_lat {
        for y in &mut lat_b {
            if y.is_finite() {
                *y = y.clamp(-90.0, 90.0);
            }
        }
    }

    Ok((lon_b, lat_b))
}

/// Validates a 1D coordinate array for finiteness and returns `(min, max, is_ascending, is_descending)`.
pub fn inspect_1d_coords(coords: &[f64]) -> Result<(f64, f64, bool, bool), CoreError> {
    if coords.is_empty() {
        return Ok((0.0, 0.0, true, true));
    }
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut asc = true;
    let mut desc = true;
    for i in 0..coords.len() {
        let v = coords[i];
        if !v.is_finite() {
            return Err(CoreError::InvalidGrid(
                "1D coordinate array contains NaN or Inf".to_string(),
            ));
        }
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
        if i > 0 {
            if v <= coords[i - 1] {
                asc = false;
            }
            if v >= coords[i - 1] {
                desc = false;
            }
        }
    }
    Ok((min_v, max_v, asc, desc))
}

#[inline]
fn out_of_china(lon: f64, lat: f64) -> bool {
    !(72.004..=137.8347).contains(&lon) || !(0.8293..=55.8271).contains(&lat)
}

#[inline]
fn transform_lat(x: f64, y: f64) -> f64 {
    let mut ret = -100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * x.abs().sqrt();
    ret += (20.0 * (6.0 * x * PI).sin() + 20.0 * (2.0 * x * PI).sin()) * (2.0 / 3.0);
    ret += (20.0 * (y * PI).sin() + 40.0 * (y / 3.0 * PI).sin()) * (2.0 / 3.0);
    ret += (160.0 * (y / 12.0 * PI).sin() + 320.0 * (y * PI / 30.0).sin()) * (2.0 / 3.0);
    ret
}

#[inline]
fn transform_lon(x: f64, y: f64) -> f64 {
    let mut ret = 300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y + 0.1 * x.abs().sqrt();
    ret += (20.0 * (6.0 * x * PI).sin() + 20.0 * (2.0 * x * PI).sin()) * (2.0 / 3.0);
    ret += (20.0 * (x * PI).sin() + 40.0 * (x / 3.0 * PI).sin()) * (2.0 / 3.0);
    ret += (150.0 * (x / 12.0 * PI).sin() + 300.0 * (x / 30.0 * PI).sin()) * (2.0 / 3.0);
    ret
}

#[inline]
fn gcj02_offset(wgs_lon: f64, wgs_lat: f64) -> (f64, f64) {
    let x = wgs_lon - 105.0;
    let y = wgs_lat - 35.0;
    let dlat = transform_lat(x, y);
    let dlon = transform_lon(x, y);
    let rad_lat = wgs_lat * (PI / 180.0);
    let sin_lat = rad_lat.sin();
    let magic = 1.0 - KRASOVSKY_EE * sin_lat * sin_lat;
    let sqrt_magic = magic.sqrt();
    let dlat_deg =
        (dlat * 180.0) / ((KRASOVSKY_A * (1.0 - KRASOVSKY_EE)) / (magic * sqrt_magic) * PI);
    let dlon_deg = (dlon * 180.0) / (KRASOVSKY_A / sqrt_magic * rad_lat.cos() * PI);
    (dlon_deg, dlat_deg)
}

/// Converts WGS-84 `(lon, lat)` degrees to GCJ-02 (Mars coordinates) in pure Rust.
#[inline]
pub fn wgs84_to_gcj02(lon: f64, lat: f64) -> (f64, f64) {
    if out_of_china(lon, lat) {
        return (lon, lat);
    }
    let (dlon, dlat) = gcj02_offset(lon, lat);
    (lon + dlon, lat + dlat)
}

/// Converts GCJ-02 `(lon, lat)` degrees back to WGS-84 using high-precision fixed-point iteration
/// (sub-millimeter accuracy).
#[inline]
pub fn gcj02_to_wgs84(lon: f64, lat: f64) -> (f64, f64) {
    if out_of_china(lon, lat) {
        return (lon, lat);
    }
    let mut wgs_lon = lon;
    let mut wgs_lat = lat;
    for _ in 0..6 {
        let (glon, glat) = wgs84_to_gcj02(wgs_lon, wgs_lat);
        let dlon = glon - lon;
        let dlat = glat - lat;
        wgs_lon -= dlon;
        wgs_lat -= dlat;
        if dlon.abs() < 1e-12 && dlat.abs() < 1e-12 {
            break;
        }
    }
    (wgs_lon, wgs_lat)
}

/// Converts coordinate slices from WGS-84 to GCJ-02 in place.
pub fn wgs84_to_gcj02_in_place(lons: &mut [f64], lats: &mut [f64]) -> Result<(), CoreError> {
    if lons.len() != lats.len() {
        return Err(CoreError::InvalidGeometry(
            "lon and lat slices have different lengths".to_string(),
        ));
    }
    for (x, y) in lons.iter_mut().zip(lats.iter_mut()) {
        (*x, *y) = wgs84_to_gcj02(*x, *y);
    }
    Ok(())
}

/// Converts coordinate slices from GCJ-02 to WGS-84 in place.
pub fn gcj02_to_wgs84_in_place(lons: &mut [f64], lats: &mut [f64]) -> Result<(), CoreError> {
    if lons.len() != lats.len() {
        return Err(CoreError::InvalidGeometry(
            "lon and lat slices have different lengths".to_string(),
        ));
    }
    for (x, y) in lons.iter_mut().zip(lats.iter_mut()) {
        (*x, *y) = gcj02_to_wgs84(*x, *y);
    }
    Ok(())
}

/// Repaired polygon part consisting of one simple exterior ring and any enclosed holes.
#[derive(Debug, Clone, PartialEq)]
pub struct RepairedPart {
    pub exterior: (Vec<f64>, Vec<f64>),
    pub holes: Vec<(Vec<f64>, Vec<f64>)>,
}

#[inline]
fn pts_close(a: (f64, f64), b: (f64, f64)) -> bool {
    (a.0 - b.0).abs() <= 1e-12 && (a.1 - b.1).abs() <= 1e-12
}

fn clean_ring_spikes_and_collinear(pts: &mut Vec<(f64, f64)>, is_projected: bool) -> bool {
    let mut changed = false;
    let max_passes = pts.len().saturating_mul(2).max(4);
    for _ in 0..max_passes {
        let n = pts.len();
        if n < 3 {
            pts.clear();
            return true;
        }
        let mut removed = false;
        for i in 0..n {
            let prev = (i + n - 1) % n;
            let next = (i + 1) % n;
            let a = pts[prev];
            let b = pts[i];
            let c = pts[next];

            if pts_close(b, a) {
                pts.remove(i);
                changed = true;
                removed = true;
                break;
            }
            if pts_close(c, a) {
                pts.remove(i);
                if n == 3 {
                    pts.clear();
                }
                changed = true;
                removed = true;
                break;
            }

            let ux = b.0 - a.0;
            let uy = b.1 - a.1;
            let vx = c.0 - b.0;
            let vy = c.1 - b.1;
            let u2 = ux * ux + uy * uy;
            let v2 = vx * vx + vy * vy;
            if u2 <= 1e-24 || v2 <= 1e-24 {
                pts.remove(i);
                changed = true;
                removed = true;
                break;
            }
            let cross = ux * vy - uy * vx;
            if cross * cross <= 1e-24 * (u2 * v2) {
                let dot = ux * vx + uy * vy;
                let can_drop_forward = n > 3 && (is_projected || (c.0 - a.0).abs() < 90.0);
                if dot < 0.0 || (dot > 0.0 && can_drop_forward) {
                    pts.remove(i);
                    changed = true;
                    removed = true;
                    break;
                }
            }
        }
        if !removed {
            break;
        }
    }
    changed
}

fn split_self_touching_vertices(
    pts: &[(f64, f64)],
    is_projected: bool,
) -> (Vec<Vec<(f64, f64)>>, bool) {
    use std::collections::HashMap;

    let mut buckets: HashMap<(i64, i64), Vec<usize>> = HashMap::with_capacity(pts.len());
    let mut stack: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
    let mut out_loops: Vec<Vec<(f64, f64)>> = Vec::new();
    let mut did_split = false;

    for &pt in pts {
        let bx = (pt.0 * 1e9).round() as i64;
        let by = (pt.1 * 1e9).round() as i64;
        let mut match_idx: Option<usize> = None;
        'probe: for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(indices) = buckets.get(&(bx + dx, by + dy)) {
                    for &k in indices.iter().rev() {
                        if k < stack.len() && pts_close(stack[k], pt) {
                            match_idx = Some(k);
                            break 'probe;
                        }
                    }
                }
            }
        }

        if let Some(k) = match_idx {
            did_split = true;
            let mut sub: Vec<(f64, f64)> = stack.drain(k + 1..).collect();
            sub.insert(0, stack[k]);
            clean_ring_spikes_and_collinear(&mut sub, is_projected);
            if sub.len() >= 3 {
                out_loops.push(sub);
            }
            for list in buckets.values_mut() {
                list.retain(|&idx| idx < stack.len());
            }
        } else {
            let idx = stack.len();
            stack.push(pt);
            buckets.entry((bx, by)).or_default().push(idx);
        }
    }

    clean_ring_spikes_and_collinear(&mut stack, is_projected);
    if stack.len() >= 3 {
        out_loops.push(stack);
    }
    (out_loops, did_split)
}

#[inline]
fn strict_segment_intersection(
    p0: (f64, f64),
    p1: (f64, f64),
    q0: (f64, f64),
    q1: (f64, f64),
) -> Option<(f64, f64)> {
    if pts_close(p0, q0) || pts_close(p0, q1) || pts_close(p1, q0) || pts_close(p1, q1) {
        return None;
    }
    if p0.0.max(p1.0) <= q0.0.min(q1.0)
        || q0.0.max(q1.0) <= p0.0.min(p1.0)
        || p0.1.max(p1.1) <= q0.1.min(q1.1)
        || q0.1.max(q1.1) <= p0.1.min(p1.1)
    {
        return None;
    }
    let rx = p1.0 - p0.0;
    let ry = p1.1 - p0.1;
    let sx = q1.0 - q0.0;
    let sy = q1.1 - q0.1;
    let rxs = rx * sy - ry * sx;
    let scale = ((rx * rx + ry * ry) * (sx * sx + sy * sy)).sqrt();
    if scale == 0.0 || rxs.abs() <= 1e-12 * scale {
        return None;
    }
    let qmpx = q0.0 - p0.0;
    let qmpy = q0.1 - p0.1;
    let t = (qmpx * sy - qmpy * sx) / rxs;
    let u = (qmpx * ry - qmpy * rx) / rxs;
    if t > 1e-9 && t < 1.0 - 1e-9 && u > 1e-9 && u < 1.0 - 1e-9 {
        Some((p0.0 + t * rx, p0.1 + t * ry))
    } else {
        None
    }
}

fn find_bowtie_crossing(pts: &[(f64, f64)]) -> Option<(usize, usize, (f64, f64))> {
    let n = pts.len();
    if n < 4 {
        return None;
    }
    let max_offset = if n <= 64 { n - 1 } else { 16.min(n - 1) };
    for i in 0..n {
        let p0 = pts[i];
        let p1 = pts[(i + 1) % n];
        for offset in 2..=max_offset {
            let j = (i + offset) % n;
            if j == (i + n - 1) % n {
                continue;
            }
            if i < j || n > 64 {
                let q0 = pts[j];
                let q1 = pts[(j + 1) % n];
                if let Some(ip) = strict_segment_intersection(p0, p1, q0, q1) {
                    let (a, b) = if i < j { (i, j) } else { (j, i) };
                    return Some((a, b, ip));
                }
            }
        }
    }
    None
}

fn split_x_crossings(initial: Vec<(f64, f64)>, is_projected: bool) -> (Vec<Vec<(f64, f64)>>, bool) {
    let mut queue = vec![initial];
    let mut out = Vec::new();
    let mut splits = 0usize;
    let max_splits = 32usize;

    while let Some(mut ring) = queue.pop() {
        clean_ring_spikes_and_collinear(&mut ring, is_projected);
        if ring.len() < 3 {
            continue;
        }
        if splits < max_splits {
            if let Some((i, j, ip)) = find_bowtie_crossing(&ring) {
                splits += 1;
                let n = ring.len();
                let mut l1 = Vec::with_capacity(j - i + 1);
                l1.push(ip);
                l1.extend_from_slice(&ring[(i + 1)..=j]);

                let mut l2 = Vec::with_capacity(n - (j - i) + 1);
                l2.push(ip);
                if j + 1 < n {
                    l2.extend_from_slice(&ring[(j + 1)..]);
                }
                l2.extend_from_slice(&ring[..=i]);

                queue.push(l1);
                queue.push(l2);
                continue;
            }
        }
        out.push(ring);
    }
    (out, splits > 0)
}

#[inline]
fn ring_vecs_signed_area(xs: &[f64], ys: &[f64]) -> f64 {
    ring_signed_area(xs, ys)
}

fn point_in_simple_ring(px: f64, py: f64, xs: &[f64], ys: &[f64]) -> bool {
    let n = xs.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    for i in 0..n {
        let j = (i + 1) % n;
        let y0 = ys[i];
        let y1 = ys[j];
        if (y0 <= py && y1 > py) || (y1 <= py && y0 > py) {
            let x_cross = xs[i] + (py - y0) / (y1 - y0) * (xs[j] - xs[i]);
            if px < x_cross {
                inside = !inside;
            }
        }
    }
    inside
}

fn ring_interior_point(xs: &[f64], ys: &[f64]) -> Option<(f64, f64)> {
    let n = ys.len();
    if n < 3 {
        return None;
    }
    let mut sorted_y: Vec<f64> = ys.iter().copied().filter(|y| y.is_finite()).collect();
    sorted_y.sort_unstable_by(f64::total_cmp);
    sorted_y.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);

    let mut best_gap = 0.0_f64;
    let mut best_y = ys[0];
    for w in sorted_y.windows(2) {
        let gap = w[1] - w[0];
        if gap > best_gap {
            best_gap = gap;
            best_y = 0.5 * (w[0] + w[1]);
        }
    }
    if best_gap > 0.0 {
        let mut xs_cross = Vec::new();
        for i in 0..n {
            let j = (i + 1) % n;
            let y0 = ys[i];
            let y1 = ys[j];
            if (y0 <= best_y && y1 > best_y) || (y1 <= best_y && y0 > best_y) {
                xs_cross.push(xs[i] + (best_y - y0) / (y1 - y0) * (xs[j] - xs[i]));
            }
        }
        xs_cross.sort_unstable_by(f64::total_cmp);
        if xs_cross.len() >= 2 {
            return Some((0.5 * (xs_cross[0] + xs_cross[1]), best_y));
        }
    }
    Some((
        xs.iter().sum::<f64>() / (n as f64),
        ys.iter().sum::<f64>() / (n as f64),
    ))
}

/// Repairs common real-world polygon ring defects:
/// - Drops non-finite coordinates and consecutive duplicate vertices.
/// - Strips unclosed duplicate closing seam or trailing closing duplicate cleanly.
/// - Eliminates 180-degree fold-back spikes and safe collinear midpoints.
/// - Splits self-touching vertices ("figure-8" / ESRI keyholes) and X-crossing bowties into simple rings.
/// - Filters zero-area degenerate rings while preserving polar/antimeridian topology.
pub fn repair_polygon_ring(lons: &[f64], lats: &[f64]) -> Vec<(Vec<f64>, Vec<f64>)> {
    if lons.len() != lats.len() || lons.len() < 3 {
        return Vec::new();
    }

    let mut pts: Vec<(f64, f64)> = Vec::with_capacity(lons.len());
    for (&x, &y) in lons.iter().zip(lats.iter()) {
        if !x.is_finite() || !y.is_finite() {
            continue;
        }
        if let Some(&last) = pts.last() {
            if pts_close(last, (x, y)) {
                continue;
            }
        }
        pts.push((x, y));
    }
    let closed_dup = pts.len() >= 3 && pts_close(pts[0], pts[pts.len() - 1]);
    if closed_dup {
        pts.pop();
    }
    if pts.len() < 3 {
        return Vec::new();
    }

    let raw_xs: Vec<f64> = pts.iter().map(|p| p.0).collect();
    let raw_ys: Vec<f64> = pts.iter().map(|p| p.1).collect();
    let Some(raw_bbox) = compute_bbox(&raw_xs, &raw_ys) else {
        return Vec::new();
    };
    let is_projected = raw_bbox.min_lon < -360.001
        || raw_bbox.max_lon > 360.001
        || raw_bbox.min_lat < -90.001
        || raw_bbox.max_lat > 90.001;
    let pole_mode = if is_projected {
        PoleMode::None
    } else {
        infer_pole_mode(&raw_xs, &raw_ys)
    };

    if pole_mode != PoleMode::None {
        // Preserve polar coastline midpoints and ±180 seam jumps; only strip exact A->B->A retraces.
        for _ in 0..pts.len() {
            let n = pts.len();
            if n < 3 {
                return Vec::new();
            }
            let mut stripped = false;
            for i in 0..n {
                let prev = (i + n - 1) % n;
                let next = (i + 1) % n;
                if pts_close(pts[prev], pts[next]) {
                    pts.remove(i);
                    stripped = true;
                    break;
                }
            }
            if !stripped {
                break;
            }
        }
        if pts.len() < 3 {
            return Vec::new();
        }
        let xs: Vec<f64> = pts.iter().map(|p| p.0).collect();
        let ys: Vec<f64> = pts.iter().map(|p| p.1).collect();
        return vec![(xs, ys)];
    }

    let had_antimeridian = !is_projected && ring_crosses_antimeridian(&raw_xs);
    let work_xs = if had_antimeridian {
        unwrap_nonpolar_ring_lons(&raw_xs, &raw_ys)
    } else {
        raw_xs.clone()
    };
    let mut work_pts: Vec<(f64, f64)> = work_xs.into_iter().zip(raw_ys.iter().copied()).collect();

    let spike_changed = clean_ring_spikes_and_collinear(&mut work_pts, is_projected);
    if work_pts.len() < 3 {
        return Vec::new();
    }

    let (touched_loops, touch_split) = split_self_touching_vertices(&work_pts, is_projected);
    let mut all_simple: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    let mut any_cross_split = false;

    for lp in touched_loops {
        let (crossed, c_split) = split_x_crossings(lp, is_projected);
        if c_split {
            any_cross_split = true;
        }
        for mut final_lp in crossed {
            clean_ring_spikes_and_collinear(&mut final_lp, is_projected);
            if final_lp.len() < 3 {
                continue;
            }
            let xs: Vec<f64> = final_lp.iter().map(|p| p.0).collect();
            let ys: Vec<f64> = final_lp.iter().map(|p| p.1).collect();
            if ring_vecs_signed_area(&xs, &ys).abs() > 1e-18 {
                all_simple.push((xs, ys));
            }
        }
    }

    // Preserve exact original raw coordinates if an antimeridian ring required zero geometric edits.
    if had_antimeridian
        && !spike_changed
        && !touch_split
        && !any_cross_split
        && all_simple.len() == 1
        && all_simple[0].0.len() == raw_xs.len()
        && raw_xs.len() + usize::from(closed_dup) == lons.len()
    {
        return vec![(raw_xs, raw_ys)];
    }

    // Keep repaired geographic rings within [-360, 360] so unwrapped [0, 360] seam-crossing
    // polygons (e.g. [350, 370]) are never misclassified as projected coordinates.
    if had_antimeridian {
        for (xs, _) in &mut all_simple {
            clamp_geo_lons_to_360_range(xs);
        }
    }

    all_simple
}

#[inline]
fn is_nonpolar_geo_ring(xs: &[f64], ys: &[f64]) -> bool {
    compute_bbox(xs, ys).is_some_and(|b| {
        b.min_lon >= -360.001
            && b.max_lon <= 360.001
            && b.min_lat >= -90.001
            && b.max_lat <= 90.001
            && infer_pole_mode(xs, ys) == PoleMode::None
    })
}

#[inline]
fn unwrap_geo_ring_for_branch(xs: &[f64], ys: &[f64]) -> Vec<f64> {
    if ring_crosses_antimeridian(xs) {
        unwrap_nonpolar_ring_lons(xs, ys)
    } else {
        xs.to_vec()
    }
}

/// Repairs an exterior ring and its holes into one or more valid [`RepairedPart`] instances.
pub fn repair_polygon_part(
    ext_lons: &[f64],
    ext_lats: &[f64],
    holes: &[(&[f64], &[f64])],
) -> Vec<RepairedPart> {
    let mut ext_rings = repair_polygon_ring(ext_lons, ext_lats);
    if ext_rings.is_empty() {
        return Vec::new();
    }

    let mut repaired_holes: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    for (hlons, hlats) in holes {
        for hr in repair_polygon_ring(hlons, hlats) {
            repaired_holes.push(hr);
        }
    }

    if ext_rings.len() == 1 {
        if let Some(exterior) = ext_rings.pop() {
            // Keep non-polar hole rings aligned in unwrapped longitude space with their exterior,
            // while keeping stored raw geographic coordinates cleanly within [-360°, 360°].
            if !repaired_holes.is_empty() && is_nonpolar_geo_ring(&exterior.0, &exterior.1) {
                let ext_unwrapped = unwrap_geo_ring_for_branch(&exterior.0, &exterior.1);
                if let Some((ext_min_x, ext_max_x)) = lon_min_max(&ext_unwrapped) {
                    for (hxs, hys) in &mut repaired_holes {
                        let mut aligned = unwrap_geo_ring_for_branch(hxs, hys);
                        align_hole_lons_to_exterior_branch(&mut aligned, ext_min_x, ext_max_x);
                        clamp_geo_lons_to_360_range(&mut aligned);
                        *hxs = aligned;
                    }
                }
            }
            return vec![RepairedPart {
                exterior,
                holes: repaired_holes,
            }];
        }
        return Vec::new();
    }

    // Multiple simple loops emerged from figure-8, X-bowtie, or keyhole splits.
    ext_rings.sort_by(|a, b| {
        let aa = ring_vecs_signed_area(&a.0, &a.1).abs();
        let bb = ring_vecs_signed_area(&b.0, &b.1).abs();
        bb.total_cmp(&aa)
    });

    let mut parts: Vec<RepairedPart> = Vec::new();
    for (idx, (xs, ys)) in ext_rings.iter().enumerate() {
        let test_pt = ring_interior_point(xs, ys);
        let mut enclosing_exteriors: Vec<usize> = Vec::new();
        let mut depth = 0usize;
        if let Some((px, py)) = test_pt {
            for (pxs, pys) in &ext_rings[..idx] {
                if point_in_simple_ring(px, py, pxs, pys) {
                    depth += 1;
                    // Track matching enclosing exteriors in descending area order.
                    if let Some(p_idx) = parts.iter().position(|part| {
                        part.exterior.0.len() == pxs.len()
                            && part.exterior.0 == *pxs
                            && part.exterior.1 == *pys
                    }) {
                        enclosing_exteriors.push(p_idx);
                    }
                }
            }
        }
        if depth.is_multiple_of(2) {
            parts.push(RepairedPart {
                exterior: (xs.clone(), ys.clone()),
                holes: Vec::new(),
            });
        } else if let Some(&target_part) = enclosing_exteriors.last() {
            parts[target_part].holes.push((xs.clone(), ys.clone()));
        }
    }

    if parts.is_empty() {
        return Vec::new();
    }

    if !repaired_holes.is_empty() {
        struct PartBranchMeta {
            is_geo: bool,
            ext_xs: Vec<f64>,
            lon_bounds: Option<(f64, f64)>,
        }

        let part_ext_meta: Vec<PartBranchMeta> = parts
            .iter()
            .map(|part| {
                let is_geo = is_nonpolar_geo_ring(&part.exterior.0, &part.exterior.1);
                let ext_xs = if is_geo {
                    unwrap_geo_ring_for_branch(&part.exterior.0, &part.exterior.1)
                } else {
                    part.exterior.0.clone()
                };
                let lon_bounds = lon_min_max(&ext_xs);
                PartBranchMeta {
                    is_geo,
                    ext_xs,
                    lon_bounds,
                }
            })
            .collect();

        for (hxs, hys) in repaired_holes {
            let base_geo_hxs = unwrap_geo_ring_for_branch(&hxs, &hys);
            let mut target: Option<(usize, Vec<f64>, bool)> = None;
            for (p_idx, (part, meta)) in parts.iter().zip(part_ext_meta.iter()).enumerate() {
                let mut cand_hxs = if meta.is_geo {
                    base_geo_hxs.clone()
                } else {
                    hxs.clone()
                };
                if meta.is_geo {
                    if let Some((ext_min_x, ext_max_x)) = meta.lon_bounds {
                        align_hole_lons_to_exterior_branch(&mut cand_hxs, ext_min_x, ext_max_x);
                    }
                }
                if let Some((px, py)) = ring_interior_point(&cand_hxs, &hys) {
                    if point_in_simple_ring(px, py, &meta.ext_xs, &part.exterior.1) {
                        target = Some((p_idx, cand_hxs, meta.is_geo));
                    }
                }
            }
            if let Some((p_idx, mut final_hxs, is_geo)) = target {
                if is_geo {
                    clamp_geo_lons_to_360_range(&mut final_hxs);
                }
                parts[p_idx].holes.push((final_hxs, hys));
            }
        }
    }

    parts
}

/// Polygon part input tuple: `(exterior_lons, exterior_lats, hole_rings)`.
pub type PolygonPartInput<'a> = (&'a [f64], &'a [f64], Vec<(&'a [f64], &'a [f64])>);

/// Builder helper for constructing a [`RegionArena`] from multi-part polygon rings,
/// computing bounding boxes, antimeridian flags, pole modes, and area-weighted centroids.
#[derive(Debug, Default)]
pub struct RegionArenaBuilder {
    arena: RegionArena,
}

impl RegionArenaBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a logical region consisting of one or more polygon parts, auto-repairing messy
    /// real-world topology (duplicates, spikes, collinear midpoints, bowties, keyhole rings).
    /// Each part is `(exterior_lons, exterior_lats, holes)`.
    pub fn push_region<'a>(
        &mut self,
        number: i32,
        name: impl Into<String>,
        abbrev: impl Into<String>,
        iso_a3: Option<String>,
        parts: &[PolygonPartInput<'a>],
    ) -> Result<u32, CoreError> {
        if parts.is_empty() {
            return Err(CoreError::InvalidGeometry(
                "region must have at least one polygon part".to_string(),
            ));
        }
        let region_idx = self.arena.regions.len() as u32;
        let part_start = self.arena.parts.len() as u32;
        let mut region_bbox: Option<BBox> = None;
        let mut weighted_cx = 0.0;
        let mut weighted_cy = 0.0;
        let mut total_abs_area = 0.0;

        for (ext_lons, ext_lats, holes) in parts {
            if ext_lons.len() < 3 || ext_lons.len() != ext_lats.len() {
                return Err(CoreError::InvalidGeometry(
                    "exterior ring must have at least 3 valid vertices".to_string(),
                ));
            }
            for (h_lons, h_lats) in holes {
                if h_lons.len() != h_lats.len() {
                    return Err(CoreError::InvalidGeometry(
                        "hole ring coordinate lengths must match".to_string(),
                    ));
                }
            }

            let repaired_parts = repair_polygon_part(ext_lons, ext_lats, holes);
            for rpart in repaired_parts {
                let (ref r_ext_lons, ref r_ext_lats) = rpart.exterior;
                let ring_start = self.arena.rings.len() as u32;
                let ext_bbox = compute_bbox(r_ext_lons, r_ext_lats).ok_or_else(|| {
                    CoreError::InvalidGeometry("failed to compute exterior ring bbox".to_string())
                })?;
                let is_projected = ext_bbox.min_lon < -360.001
                    || ext_bbox.max_lon > 360.001
                    || ext_bbox.min_lat < -90.001
                    || ext_bbox.max_lat > 90.001;
                let pole_mode = if is_projected {
                    PoleMode::None
                } else {
                    infer_pole_mode(r_ext_lons, r_ext_lats)
                };
                let crosses_antimeridian = if is_projected {
                    false
                } else {
                    ring_crosses_antimeridian(r_ext_lons)
                };

                let v_start = self.arena.lons.len() as u32;
                self.arena.lons.extend_from_slice(r_ext_lons);
                self.arena.lats.extend_from_slice(r_ext_lats);
                self.arena.rings.push(RingMeta {
                    vertex_start: v_start,
                    vertex_len: r_ext_lons.len() as u32,
                    is_hole: false,
                    bbox: ext_bbox,
                });

                let ext_area = ring_signed_area(r_ext_lons, r_ext_lats).abs();
                let cx = r_ext_lons.iter().sum::<f64>() / (r_ext_lons.len() as f64);
                let cy = r_ext_lats.iter().sum::<f64>() / (r_ext_lats.len() as f64);
                let w = ext_area.max(1e-12);
                weighted_cx += cx * w;
                weighted_cy += cy * w;
                total_abs_area += w;

                for (h_lons, h_lats) in &rpart.holes {
                    let Some(h_bbox) = compute_bbox(h_lons, h_lats) else {
                        continue;
                    };
                    let hv_start = self.arena.lons.len() as u32;
                    self.arena.lons.extend_from_slice(h_lons);
                    self.arena.lats.extend_from_slice(h_lats);
                    self.arena.rings.push(RingMeta {
                        vertex_start: hv_start,
                        vertex_len: h_lons.len() as u32,
                        is_hole: true,
                        bbox: h_bbox,
                    });
                }

                let ring_count = (self.arena.rings.len() as u32) - ring_start;
                self.arena.parts.push(PolygonPart {
                    region_idx,
                    ring_start,
                    ring_count,
                    bbox: ext_bbox,
                    pole_mode,
                    crosses_antimeridian,
                });
                region_bbox = Some(match region_bbox {
                    Some(b) => b.union(&ext_bbox),
                    None => ext_bbox,
                });
            }
        }

        let part_count = (self.arena.parts.len() as u32) - part_start;
        let bbox = region_bbox.ok_or_else(|| {
            CoreError::InvalidGeometry(
                "region has no valid non-degenerate polygon parts".to_string(),
            )
        })?;
        let (centroid_lon, centroid_lat) = if total_abs_area > 0.0 {
            (weighted_cx / total_abs_area, weighted_cy / total_abs_area)
        } else {
            (
                0.5 * (bbox.min_lon + bbox.max_lon),
                0.5 * (bbox.min_lat + bbox.max_lat),
            )
        };

        self.arena.regions.push(RegionRecord {
            number,
            name: name.into(),
            abbrev: abbrev.into(),
            iso_a3,
            part_start,
            part_count,
            bbox,
            centroid_lon,
            centroid_lat,
        });
        Ok(region_idx)
    }

    /// Merges multiple existing regions in `source` by `region_indices` into a single new
    /// union region inside `self`.
    pub fn push_region_union(
        &mut self,
        source: &RegionArena,
        region_indices: &[usize],
        number: i32,
        name: impl Into<String>,
        abbrev: impl Into<String>,
        iso_a3: Option<String>,
    ) -> Result<u32, CoreError> {
        if region_indices.is_empty() {
            return Err(CoreError::InvalidGeometry(
                "union requires at least one source region".to_string(),
            ));
        }
        let new_region_idx = self.arena.regions.len() as u32;
        let part_start = self.arena.parts.len() as u32;
        let mut union_bbox: Option<BBox> = None;
        let mut cx_acc = 0.0;
        let mut cy_acc = 0.0;
        let mut w_acc = 0.0;

        for &src_idx in region_indices {
            let rec = source.regions.get(src_idx).ok_or_else(|| {
                CoreError::InvalidGeometry(format!("unknown source region index {src_idx}"))
            })?;
            let p_start = rec.part_start as usize;
            let p_end = p_start + rec.part_count as usize;
            for src_part in &source.parts[p_start..p_end] {
                let r_start = self.arena.rings.len() as u32;
                let sr_start = src_part.ring_start as usize;
                let sr_end = sr_start + src_part.ring_count as usize;
                for sr_idx in sr_start..sr_end {
                    let sr_meta = source.rings[sr_idx];
                    let (lons, lats) = source.ring_coords(sr_idx).ok_or_else(|| {
                        CoreError::InvalidGeometry("invalid ring span in source arena".to_string())
                    })?;
                    let v_start = self.arena.lons.len() as u32;
                    self.arena.lons.extend_from_slice(lons);
                    self.arena.lats.extend_from_slice(lats);
                    self.arena.rings.push(RingMeta {
                        vertex_start: v_start,
                        vertex_len: sr_meta.vertex_len,
                        is_hole: sr_meta.is_hole,
                        bbox: sr_meta.bbox,
                    });
                }
                self.arena.parts.push(PolygonPart {
                    region_idx: new_region_idx,
                    ring_start: r_start,
                    ring_count: src_part.ring_count,
                    bbox: src_part.bbox,
                    pole_mode: src_part.pole_mode,
                    crosses_antimeridian: src_part.crosses_antimeridian,
                });
                union_bbox = Some(match union_bbox {
                    Some(b) => b.union(&src_part.bbox),
                    None => src_part.bbox,
                });
                let area_w = src_part.bbox.area().max(1e-12);
                cx_acc += 0.5 * (src_part.bbox.min_lon + src_part.bbox.max_lon) * area_w;
                cy_acc += 0.5 * (src_part.bbox.min_lat + src_part.bbox.max_lat) * area_w;
                w_acc += area_w;
            }
        }

        let bbox = union_bbox.ok_or_else(|| {
            CoreError::InvalidGeometry("source regions contain no polygon parts".to_string())
        })?;
        let part_count = (self.arena.parts.len() as u32) - part_start;
        self.arena.regions.push(RegionRecord {
            number,
            name: name.into(),
            abbrev: abbrev.into(),
            iso_a3,
            part_start,
            part_count,
            bbox,
            centroid_lon: cx_acc / w_acc,
            centroid_lat: cy_acc / w_acc,
        });
        Ok(new_region_idx)
    }

    pub fn build(self) -> RegionArena {
        self.arena
    }
}
