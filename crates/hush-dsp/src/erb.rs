use crate::{Complex, N_BINS, N_ERB, POWER_EPS};

/// 33 band edges in bins over 0 to 24 kHz, equally spaced on the ERB-rate scale, with at least
/// two bins per band. Must match `hush.dsp.erb_edges`.
pub fn erb_edges() -> [usize; N_ERB + 1] {
    let erb = |f: f64| 21.4 * (1.0 + 0.00437 * f).log10();
    let top = erb(24000.0);
    let mut edges = [0usize; N_ERB + 1];
    for (i, e) in edges.iter_mut().enumerate().take(N_ERB).skip(1) {
        let target = top * i as f64 / N_ERB as f64;
        let f = (10f64.powf(target / 21.4) - 1.0) / 0.00437;
        *e = (f / 50.0 + 0.5).floor() as usize;
    }
    edges[N_ERB] = N_BINS;
    for i in 1..=N_ERB {
        edges[i] = edges[i].max(edges[i - 1] + 2);
    }
    for i in (1..N_ERB).rev() {
        edges[i] = edges[i].min(edges[i + 1] - 2);
    }
    edges
}

/// Band energies in dB: ten times the log of the mean power of the bins in each band.
pub fn band_db(spec: &[Complex], edges: &[usize; N_ERB + 1], out: &mut [f32; N_ERB]) {
    for b in 0..N_ERB {
        let bins = &spec[edges[b]..edges[b + 1]];
        let power: f32 = bins.iter().map(|c| c.norm_sqr()).sum::<f32>() / bins.len() as f32;
        out[b] = 10.0 * (power + POWER_EPS).log10();
    }
}

/// Linear interpolation of per-band values onto bins, between band centres.
pub struct BandInterp {
    lo: [usize; N_BINS],
    weight: [f32; N_BINS],
}

impl BandInterp {
    pub fn new(edges: &[usize; N_ERB + 1]) -> Self {
        let centre: Vec<f64> = (0..N_ERB)
            .map(|b| (edges[b] + edges[b + 1] - 1) as f64 / 2.0)
            .collect();
        let mut lo = [0usize; N_BINS];
        let mut weight = [0.0f32; N_BINS];
        for k in 0..N_BINS {
            let kf = k as f64;
            if kf <= centre[0] {
                weight[k] = 0.0;
            } else if kf >= centre[N_ERB - 1] {
                lo[k] = N_ERB - 2;
                weight[k] = 1.0;
            } else {
                let hi = (1..N_ERB).find(|&b| centre[b] >= kf).unwrap();
                lo[k] = hi - 1;
                weight[k] = ((kf - centre[hi - 1]) / (centre[hi] - centre[hi - 1])) as f32;
            }
        }
        BandInterp { lo, weight }
    }

    pub fn apply(&self, bands: &[f32; N_ERB], out: &mut [f32; N_BINS]) {
        for k in 0..N_BINS {
            let l = self.lo[k];
            out[k] = bands[l] * (1.0 - self.weight[k]) + bands[l + 1] * self.weight[k];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edges_are_valid() {
        let e = erb_edges();
        assert_eq!(e[0], 0);
        assert_eq!(e[N_ERB], N_BINS);
        assert!(e.windows(2).all(|w| w[1] - w[0] >= 2));
    }

    #[test]
    fn interp_is_exact_for_constants() {
        let interp = BandInterp::new(&erb_edges());
        let mut out = [0.0; N_BINS];
        interp.apply(&[0.7; N_ERB], &mut out);
        assert!(out.iter().all(|v| (v - 0.7).abs() < 1e-6));
    }
}
