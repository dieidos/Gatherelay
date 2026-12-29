/// The key a taught student learns on: one `i8` per feature.
pub type Key = Vec<i8>;

/// Quantize a context the way the sealing side does.
///
/// A feature outside `[-1, 1]` is **collapsed onto the boundary, silently**.
/// That two states differing only beyond the bound become one key is measured,
/// not assumed: see `tests/encoding_stays_quantizable.rs`.
pub fn quantize(features: &[f32], levels: u8) -> Key {
    features
        .iter()
        .map(|v| (v.clamp(-1.0, 1.0) * levels as f32) as i8)
        .collect()
}

pub(super) fn presence_excess_local(x: &[f32], y: &[f32], rate: f32) -> f32 {
    if x.is_empty() || y.is_empty() || rate <= 0.0 {
        return f32::NAN;
    }
    let max_dist = x
        .iter()
        .zip(y.iter())
        .map(|(a, b)| (a - b).max(0.0))
        .fold(0.0f32, f32::max);
    let mut k = ((max_dist / rate).ceil() as u32).max(1);
    if k > 1 && (k - 1) as f32 * rate >= max_dist {
        k -= 1;
    }
    k as f32 * rate
}

/// The smallest excess of the state over any one moment — membership by
/// Presence, suffix-aligned like [`best_likeness`] and for the same reason: a
/// moment describes the TAIL of a frame.
pub(super) fn presence_to_moments_local(key: &[f32], moments: &[Vec<f32>], rate: f32) -> f32 {
    moments
        .iter()
        .filter(|m| !m.is_empty() && key.len() >= m.len())
        .map(|m| presence_excess_local(&key[key.len() - m.len()..], m, rate))
        .filter(|d| d.is_finite())
        .fold(f32::INFINITY, f32::min)
}

/// Returns `(Σ gap_z/speed, Σ gap_x/speed, Σ (cz² + cx²))` — **the two
/// directions kept apart AND the folded square**, from a single pass in a
/// single order. The two public readings below are both views of this scan, so
/// they can never drift from one another; and `couple_norm_local` accumulates
/// its squares exactly as it always did, in the same order, so every locked
/// reading stays bit-identical.
fn couple_scan_local(x: &[f32], m: &[f32]) -> (f32, f32, f32) {
    let speed = x
        .iter()
        .chain(m.iter())
        .fold(0.0f32, |a, v| a.max(v.abs()))
        .max(f32::EPSILON);
    let mut squares = 0.0f32;
    let (mut sum_z, mut sum_x) = (0.0f32, 0.0f32);
    let mut threshold_x = 0.0f32;
    let mut threshold_z = 0.0f32;
    for (i, &vx) in x.iter().enumerate() {
        let vz = m.get(i).copied().unwrap_or(0.0);
        let gap_z = (vz - (vx + threshold_x)).max(0.0);
        let gap_x = (vx - (vz + threshold_z)).max(0.0);
        threshold_x += gap_z;
        threshold_z += gap_x;
        let (cz, cx) = (gap_z / speed, gap_x / speed);
        squares += cz * cz + cx * cx;
        sum_z += cz;
        sum_x += cx;
    }
    (sum_z, sum_x, squares)
}

pub(super) fn couple_norm_local(x: &[f32], m: &[f32]) -> f32 {
    if x.is_empty() || m.is_empty() {
        return f32::NAN;
    }
    couple_scan_local(x, m).2.sqrt()
}

/// ```text
/// gap_z > 0, gap_x ≈ 0   the master saw here what the pupil lacks — FRONTIER
/// gap_x > 0, gap_z ≈ 0   the pupil is BEYOND the master's world — nothing to teach
/// both high              foreign worlds
/// both ≈ 0               ACCORD — nothing to say
/// ```
///
/// *A folded Proximity measures the distance and loses the direction — and it
/// is the direction that says whether to speak at all.*
pub fn couple_parts_local(x: &[f32], m: &[f32]) -> Option<(f32, f32)> {
    if x.is_empty() || m.is_empty() {
        return None;
    }
    let (z, gx, _) = couple_scan_local(x, m);
    Some((z, gx))
}

pub fn elect_idea(domains: &[(Vec<Vec<f32>>, f32)], features: &[f32]) -> Option<(usize, f32)> {
    let mut index = 0usize;
    let mut best: Option<(usize, f32)> = None;
    for (moments, _) in domains {
        for m in moments {
            if !m.is_empty() && features.len() >= m.len() {
                let d = couple_norm_local(&features[features.len() - m.len()..], m);
                if d.is_finite() && best.is_none_or(|(_, b)| d < b) {
                    best = Some((index, d));
                }
            }
            index += 1;
        }
    }
    best
}

pub fn couple_direction_in(
    domains: &[(Vec<Vec<f32>>, f32)],
    features: &[f32],
) -> Vec<Option<(f32, f32)>> {
    domains
        .iter()
        .map(|(moments, _)| {
            moments
                .iter()
                .filter(|m| !m.is_empty() && features.len() >= m.len())
                .map(|m| {
                    let tail = &features[features.len() - m.len()..];
                    (couple_norm_local(tail, m), tail, m)
                })
                .filter(|(d, _, _)| d.is_finite())
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .and_then(|(_, tail, m)| couple_parts_local(tail, m))
        })
        .collect()
}

/// The smallest couple from the state to any one moment — suffix-aligned,
/// like [`best_likeness`] and for the same reason.
pub(super) fn couple_to_moments_local(key: &[f32], moments: &[Vec<f32>]) -> f32 {
    moments
        .iter()
        .filter(|m| !m.is_empty() && key.len() >= m.len())
        .map(|m| couple_norm_local(&key[key.len() - m.len()..], m))
        .filter(|d| d.is_finite())
        .fold(f32::INFINITY, f32::min)
}

pub fn standing_in(domains: &[(Vec<Vec<f32>>, f32)], features: &[f32]) -> Vec<bool> {
    domains
        .iter()
        .map(|(moments, spread)| couple_to_moments_local(features, moments) <= *spread)
        .collect()
}

pub(super) fn best_likeness(key: &[f32], moments: &[Vec<f32>]) -> f32 {
    moments
        .iter()
        .filter(|m| !m.is_empty() && key.len() >= m.len())
        .map(|m| (1.0 + cosine(&key[key.len() - m.len()..], m)) / 2.0)
        .fold(0.0f32, f32::max)
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na <= f32::EPSILON || nb <= f32::EPSILON {
        0.0
    } else {
        (dot / (na * nb)).clamp(-1.0, 1.0)
    }
}
