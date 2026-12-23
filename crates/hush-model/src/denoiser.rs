use hush_dsp::{erb_edges, BandInterp, Complex, Features, Stft, HOP, N_BINS, N_DF, N_ERB};

use crate::layers::{sigmoid, Gru, Linear};
use crate::weights::{Weights, WeightsError};
use crate::{DF_ORDER, IN_DIM};

/// Model size, read from the tensor shapes of a weight file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub hidden: usize,
    pub layers: usize,
    pub gain_hidden: usize,
    pub df_hidden: usize,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            hidden: 256,
            layers: 2,
            gain_hidden: 128,
            df_hidden: 256,
        }
    }
}

impl Config {
    pub fn from_weights(w: &Weights) -> Result<Self, WeightsError> {
        let dim = |name: &str| -> Result<usize, WeightsError> { Ok(w.get(name)?.shape[0]) };
        let mut layers = 0;
        while w.get(&format!("gru.weight_ih_l{layers}")).is_ok() {
            layers += 1;
        }
        if layers == 0 {
            return Err(WeightsError::Missing("gru.weight_ih_l0".into()));
        }
        Ok(Config {
            hidden: dim("enc.0.weight")?,
            layers,
            gain_hidden: dim("gain_head.0.weight")?,
            df_hidden: dim("df_head.0.weight")?,
        })
    }

    /// Deterministic pseudo-random weights of this size, for benchmarks and tests.
    pub fn synthetic_weights(&self, seed: u64) -> Weights {
        let mut rng = Lcg(seed.wrapping_mul(6364136223846793005).wrapping_add(1));
        let mut w = Weights::default();
        let (h, g, d) = (self.hidden, self.gain_hidden, self.df_hidden);
        rng.linear(&mut w, "enc.0", h, IN_DIM);
        rng.linear(&mut w, "enc.2", h, h);
        for l in 0..self.layers {
            rng.tensor(&mut w, &format!("gru.weight_ih_l{l}"), &[3 * h, h], h);
            rng.tensor(&mut w, &format!("gru.weight_hh_l{l}"), &[3 * h, h], h);
            rng.tensor(&mut w, &format!("gru.bias_ih_l{l}"), &[3 * h], h);
            rng.tensor(&mut w, &format!("gru.bias_hh_l{l}"), &[3 * h], h);
        }
        rng.linear(&mut w, "gain_head.0", g, h);
        rng.linear(&mut w, "gain_head.2", N_ERB, g);
        rng.linear(&mut w, "df_head.0", d, h);
        rng.linear(&mut w, "df_head.2", N_DF * DF_ORDER * 2, d);
        w
    }
}

struct Lcg(u64);

impl Lcg {
    fn tensor(&mut self, w: &mut Weights, name: &str, shape: &[usize], fan_in: usize) {
        let scale = 1.0 / (fan_in as f32).sqrt();
        let data = (0..shape.iter().product::<usize>())
            .map(|_| {
                self.0 = self
                    .0
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((self.0 >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
            })
            .collect();
        w.insert(name, shape, data);
    }

    fn linear(&mut self, w: &mut Weights, prefix: &str, out: usize, inp: usize) {
        self.tensor(w, &format!("{prefix}.weight"), &[out, inp], inp);
        self.tensor(w, &format!("{prefix}.bias"), &[out], inp);
    }
}

/// Streaming denoiser: 480 samples in, 480 samples out per call. The output is the input delayed
/// by one hop, so the algorithmic latency is the 10 ms hop plus the 10 ms of window overlap.
pub struct Denoiser {
    stft: Stft,
    feats: Features,
    interp: BandInterp,
    enc0: Linear,
    enc1: Linear,
    gru: Vec<Gru>,
    gain0: Linear,
    gain1: Linear,
    df0: Linear,
    df1: Linear,
    stage2: bool,

    spec: Vec<Complex>,
    out_spec: Vec<Complex>,
    erb: [f32; N_ERB],
    df: [Complex; N_DF],
    input: Vec<f32>,
    enc_a: Vec<f32>,
    enc_b: Vec<f32>,
    hidden: Vec<Vec<f32>>,
    scratch: Vec<f32>,
    gain_mid: Vec<f32>,
    gains: [f32; N_ERB],
    bin_gain: [f32; N_BINS],
    df_mid: Vec<f32>,
    taps: Vec<f32>,
    history: Vec<Complex>,
}

impl Denoiser {
    pub fn new(w: &Weights) -> Result<Self, WeightsError> {
        let c = Config::from_weights(w)?;
        let h = c.hidden;
        let gru = (0..c.layers)
            .map(|l| Gru::load(w, l, h, h))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Denoiser {
            stft: Stft::new(),
            feats: Features::new(),
            interp: BandInterp::new(&erb_edges()),
            enc0: Linear::load(w, "enc.0", h, IN_DIM)?,
            enc1: Linear::load(w, "enc.2", h, h)?,
            gru,
            gain0: Linear::load(w, "gain_head.0", c.gain_hidden, h)?,
            gain1: Linear::load(w, "gain_head.2", N_ERB, c.gain_hidden)?,
            df0: Linear::load(w, "df_head.0", c.df_hidden, h)?,
            df1: Linear::load(w, "df_head.2", N_DF * DF_ORDER * 2, c.df_hidden)?,
            stage2: true,
            spec: vec![Complex::ZERO; N_BINS],
            out_spec: vec![Complex::ZERO; N_BINS],
            erb: [0.0; N_ERB],
            df: [Complex::ZERO; N_DF],
            input: vec![0.0; IN_DIM],
            enc_a: vec![0.0; h],
            enc_b: vec![0.0; h],
            hidden: vec![vec![0.0; h]; c.layers],
            scratch: vec![0.0; 6 * h],
            gain_mid: vec![0.0; c.gain_hidden],
            gains: [0.0; N_ERB],
            bin_gain: [0.0; N_BINS],
            df_mid: vec![0.0; c.df_hidden],
            taps: vec![0.0; N_DF * DF_ORDER * 2],
            history: vec![Complex::ZERO; (DF_ORDER - 1) * N_DF],
        })
    }

    /// Noisy spectrum of the frame that `process_into` handled last.
    pub fn input_spectrum(&self) -> &[Complex] {
        &self.spec
    }

    /// Enhanced spectrum of the same frame, before overlap-add.
    pub fn output_spectrum(&self) -> &[Complex] {
        &self.out_spec
    }

    pub fn set_stage2(&mut self, on: bool) {
        self.stage2 = on;
    }

    pub fn reset(&mut self) {
        self.stft.reset();
        self.feats.reset();
        for h in &mut self.hidden {
            h.fill(0.0);
        }
        self.history.fill(Complex::ZERO);
    }

    pub fn process_frame(&mut self, hop: &[f32; HOP]) -> [f32; HOP] {
        let mut out = [0.0; HOP];
        self.process_into(hop, &mut out);
        out
    }

    pub fn process_into(&mut self, hop: &[f32], out: &mut [f32]) {
        self.stft.analyze(hop, &mut self.spec);
        self.feats.step(&self.spec, &mut self.erb, &mut self.df);

        self.input[..N_ERB].copy_from_slice(&self.erb);
        for (k, c) in self.df.iter().enumerate() {
            self.input[N_ERB + k] = c.re;
            self.input[N_ERB + N_DF + k] = c.im;
        }
        self.enc0.forward_relu(&self.input, &mut self.enc_a);
        self.enc1.forward_relu(&self.enc_a, &mut self.enc_b);

        for l in 0..self.gru.len() {
            let (done, rest) = self.hidden.split_at_mut(l);
            let x = if l == 0 { &self.enc_b } else { &done[l - 1] };
            self.gru[l].step(x, &mut rest[0], &mut self.scratch);
        }
        let top = &self.hidden[self.gru.len() - 1];

        self.gain0.forward_relu(top, &mut self.gain_mid);
        self.gain1.forward(&self.gain_mid, &mut self.gains);
        for g in &mut self.gains {
            *g = sigmoid(*g);
        }
        self.interp.apply(&self.gains, &mut self.bin_gain);
        for k in 0..N_BINS {
            self.out_spec[k] = self.spec[k].scale(self.bin_gain[k]);
        }

        if self.stage2 {
            self.df0.forward_relu(top, &mut self.df_mid);
            self.df1.forward(&self.df_mid, &mut self.taps);
            for b in 0..N_DF {
                let t = &self.taps[b * DF_ORDER * 2..(b + 1) * DF_ORDER * 2];
                let first = Complex::new(t[0] + self.bin_gain[b], t[1]);
                let mut acc = first * self.spec[b];
                for k in 1..DF_ORDER {
                    let tap = Complex::new(t[2 * k], t[2 * k + 1]);
                    acc += tap * self.history[(k - 1) * N_DF + b];
                }
                self.out_spec[b] = acc;
            }
        }
        // Newest first: history[0..N_DF] is frame t-1 after this shift.
        self.history.copy_within(0..(DF_ORDER - 2) * N_DF, N_DF);
        self.history[..N_DF].copy_from_slice(&self.spec[..N_DF]);

        self.stft.synthesize(&self.out_spec, out);
    }

    /// Whole-signal convenience wrapper (allocates): pads to whole hops, flushes the overlap and
    /// removes the one-hop delay, so the result has the length of the input.
    pub fn process_signal(&mut self, x: &[f32]) -> Vec<f32> {
        let n_hops = x.len().div_ceil(HOP);
        let mut out = vec![0.0; (n_hops + 1) * HOP];
        let mut hop = [0.0f32; HOP];
        for i in 0..=n_hops {
            let start = (i * HOP).min(x.len());
            let end = ((i + 1) * HOP).min(x.len());
            hop.fill(0.0);
            hop[..end - start].copy_from_slice(&x[start..end]);
            let mut chunk = [0.0f32; HOP];
            self.process_into(&hop, &mut chunk);
            out[i * HOP..(i + 1) * HOP].copy_from_slice(&chunk);
        }
        out.drain(..HOP);
        out.truncate(x.len());
        out
    }
}
