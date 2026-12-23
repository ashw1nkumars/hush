use crate::erb::{band_db, erb_edges};
use crate::{Complex, ERB_ALPHA, ERB_SCALE, MAG_EPS, NORM_ALPHA, N_BINS, N_DF, N_ERB};

/// Causal network inputs for one frame: ERB energies minus a running mean, and the low complex
/// bins divided by a running mean magnitude. The running means are plain averages for the first
/// 1/alpha frames, then exponential, so there is no initial value to tune.
pub struct Features {
    edges: [usize; N_ERB + 1],
    count: usize,
    mean: [f32; N_ERB],
    level: [f32; N_DF],
}

impl Default for Features {
    fn default() -> Self {
        Self::new()
    }
}

impl Features {
    pub fn new() -> Self {
        Features {
            edges: erb_edges(),
            count: 0,
            mean: [0.0; N_ERB],
            level: [0.0; N_DF],
        }
    }

    pub fn reset(&mut self) {
        self.count = 0;
        self.mean = [0.0; N_ERB];
        self.level = [0.0; N_DF];
    }

    pub fn step(&mut self, spec: &[Complex], erb: &mut [f32; N_ERB], df: &mut [Complex; N_DF]) {
        assert_eq!(spec.len(), N_BINS);
        let warm = 1.0 / (self.count + 1) as f32;
        let a_erb = ERB_ALPHA.max(warm);
        let a_norm = NORM_ALPHA.max(warm);
        band_db(spec, &self.edges, erb);
        for b in 0..N_ERB {
            self.mean[b] = (1.0 - a_erb) * self.mean[b] + a_erb * erb[b];
            erb[b] = (erb[b] - self.mean[b]) / ERB_SCALE;
        }
        for k in 0..N_DF {
            self.level[k] = (1.0 - a_norm) * self.level[k] + a_norm * spec[k].abs();
            df[k] = spec[k].scale(1.0 / (self.level[k] + MAG_EPS));
        }
        self.count += 1;
    }
}
