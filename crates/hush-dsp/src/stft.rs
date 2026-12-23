use crate::{Complex, Fft, HOP, N_BINS, WIN};

/// Streaming STFT with sqrt-Hann windows: one hop in gives one spectrum, one spectrum gives one
/// hop out. The output hop is the input delayed by one hop (10 ms).
pub struct Stft {
    fft: Fft,
    window: Vec<f32>,
    prev: Vec<f32>,
    tail: Vec<f32>,
    time: Vec<Complex>,
    freq: Vec<Complex>,
}

impl Default for Stft {
    fn default() -> Self {
        Self::new()
    }
}

impl Stft {
    pub fn new() -> Self {
        let window = (0..WIN)
            .map(|n| {
                let a = 2.0 * std::f64::consts::PI * n as f64 / WIN as f64;
                (0.5 - 0.5 * a.cos()).sqrt() as f32
            })
            .collect();
        Stft {
            fft: Fft::new(WIN),
            window,
            prev: vec![0.0; HOP],
            tail: vec![0.0; HOP],
            time: vec![Complex::ZERO; WIN],
            freq: vec![Complex::ZERO; WIN],
        }
    }

    pub fn reset(&mut self) {
        self.prev.fill(0.0);
        self.tail.fill(0.0);
    }

    pub fn analyze(&mut self, hop: &[f32], spec: &mut [Complex]) {
        assert_eq!(hop.len(), HOP);
        assert_eq!(spec.len(), N_BINS);
        for i in 0..HOP {
            self.time[i] = Complex::new(self.prev[i] * self.window[i], 0.0);
            self.time[HOP + i] = Complex::new(hop[i] * self.window[HOP + i], 0.0);
        }
        self.prev.copy_from_slice(hop);
        self.fft.forward(&self.time, &mut self.freq);
        spec.copy_from_slice(&self.freq[..N_BINS]);
    }

    pub fn synthesize(&mut self, spec: &[Complex], out: &mut [f32]) {
        assert_eq!(spec.len(), N_BINS);
        assert_eq!(out.len(), HOP);
        // Inverse FFT as conj(FFT(conj(X))) / N, with the hermitian half filled in.
        for k in 0..N_BINS {
            self.freq[k] = spec[k].conj();
        }
        for k in N_BINS..WIN {
            self.freq[k] = spec[WIN - k];
        }
        self.fft.forward(&self.freq, &mut self.time);
        let scale = 1.0 / WIN as f32;
        for i in 0..HOP {
            out[i] = self.tail[i] + self.time[i].re * scale * self.window[i];
            self.tail[i] = self.time[HOP + i].re * scale * self.window[HOP + i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reconstructs_input_delayed_by_one_hop() {
        let n_hops = 20;
        let x: Vec<f32> = (0..n_hops * HOP)
            .map(|i| 0.4 * (i as f32 * 0.037).sin() + 0.1 * ((i * 31 % 17) as f32 - 8.0) / 8.0)
            .collect();
        let mut stft = Stft::new();
        let mut spec = vec![Complex::ZERO; N_BINS];
        let mut y = Vec::new();
        let mut out = vec![0.0; HOP];
        for h in x.chunks(HOP).chain(std::iter::once(&[0.0f32; HOP][..])) {
            stft.analyze(h, &mut spec);
            stft.synthesize(&spec, &mut out);
            y.extend_from_slice(&out);
        }
        for (a, b) in x.iter().zip(&y[HOP..]) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }
}
