use crate::weights::{Weights, WeightsError};

/// Dot product with eight independent accumulators so the compiler can vectorize it.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut sum = acc.iter().sum::<f32>();
    for (x, y) in ra.iter().zip(rb) {
        sum += x * y;
    }
    sum
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub struct Linear {
    w: Vec<f32>,
    b: Vec<f32>,
    in_dim: usize,
}

impl Linear {
    pub fn load(
        w: &Weights,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Self, WeightsError> {
        Ok(Linear {
            w: w.expect(&format!("{prefix}.weight"), &[out_dim, in_dim])?
                .data
                .clone(),
            b: w.expect(&format!("{prefix}.bias"), &[out_dim])?
                .data
                .clone(),
            in_dim,
        })
    }

    pub fn forward(&self, x: &[f32], out: &mut [f32]) {
        for (o, (row, bias)) in out
            .iter_mut()
            .zip(self.w.chunks_exact(self.in_dim).zip(&self.b))
        {
            *o = dot(row, x) + bias;
        }
    }

    pub fn forward_relu(&self, x: &[f32], out: &mut [f32]) {
        self.forward(x, out);
        for o in out.iter_mut() {
            *o = o.max(0.0);
        }
    }
}

/// One GRU layer with PyTorch's gate order (reset, update, new) and its placement of the
/// hidden-side bias of the new gate inside the reset product.
pub struct Gru {
    wih: Vec<f32>,
    whh: Vec<f32>,
    bih: Vec<f32>,
    bhh: Vec<f32>,
    input: usize,
    hidden: usize,
}

impl Gru {
    pub fn load(
        w: &Weights,
        layer: usize,
        input: usize,
        hidden: usize,
    ) -> Result<Self, WeightsError> {
        let get = |n: &str, shape: &[usize]| -> Result<Vec<f32>, WeightsError> {
            Ok(w.expect(&format!("gru.{n}_l{layer}"), shape)?.data.clone())
        };
        Ok(Gru {
            wih: get("weight_ih", &[3 * hidden, input])?,
            whh: get("weight_hh", &[3 * hidden, hidden])?,
            bih: get("bias_ih", &[3 * hidden])?,
            bhh: get("bias_hh", &[3 * hidden])?,
            input,
            hidden,
        })
    }

    /// Updates h in place. `scratch` must hold 6 * hidden floats.
    pub fn step(&self, x: &[f32], h: &mut [f32], scratch: &mut [f32]) {
        let n = self.hidden;
        let (gi, gh) = scratch.split_at_mut(3 * n);
        for j in 0..3 * n {
            gi[j] = dot(&self.wih[j * self.input..(j + 1) * self.input], x) + self.bih[j];
            gh[j] = dot(&self.whh[j * n..(j + 1) * n], h) + self.bhh[j];
        }
        for j in 0..n {
            let r = sigmoid(gi[j] + gh[j]);
            let z = sigmoid(gi[n + j] + gh[n + j]);
            let cand = (gi[2 * n + j] + r * gh[2 * n + j]).tanh();
            h[j] = (1.0 - z) * cand + z * h[j];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_matches_naive_for_odd_lengths() {
        for n in [1usize, 7, 8, 9, 33, 224] {
            let a: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
            let b: Vec<f32> = (0..n).map(|i| (i as f32 * 0.11).cos()).collect();
            let want: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            assert!((dot(&a, &b) - want).abs() < 1e-4, "n={n}");
        }
    }

    #[test]
    fn gru_with_zero_weights_keeps_half_of_h() {
        let mut w = Weights::default();
        w.insert("gru.weight_ih_l0", &[6, 2], vec![0.0; 12]);
        w.insert("gru.weight_hh_l0", &[6, 2], vec![0.0; 12]);
        w.insert("gru.bias_ih_l0", &[6], vec![0.0; 6]);
        w.insert("gru.bias_hh_l0", &[6], vec![0.0; 6]);
        let gru = Gru::load(&w, 0, 2, 2).unwrap();
        let mut h = [1.0, -2.0];
        gru.step(&[0.5, 0.5], &mut h, &mut [0.0; 12]);
        assert!((h[0] - 0.5).abs() < 1e-6 && (h[1] + 1.0).abs() < 1e-6);
    }
}
