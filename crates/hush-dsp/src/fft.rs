use crate::Complex;

const MAX_RADIX: usize = 5;

/// Complex FFT for sizes whose prime factors are 2, 3 and 5 (960 = 2^6 * 3 * 5).
/// Recursive decimation in time over a precomputed twiddle table.
pub struct Fft {
    n: usize,
    factors: Vec<usize>,
    twiddle: Vec<Complex>,
}

impl Fft {
    pub fn new(n: usize) -> Self {
        assert!(n > 0, "fft size must be positive");
        let mut factors = Vec::new();
        let mut rest = n;
        while rest.is_multiple_of(4) {
            factors.push(4);
            rest /= 4;
        }
        for p in [2, 3, 5] {
            while rest.is_multiple_of(p) {
                factors.push(p);
                rest /= p;
            }
        }
        assert_eq!(rest, 1, "fft size {n} has a prime factor above {MAX_RADIX}");
        let twiddle = (0..n)
            .map(|j| {
                let a = -2.0 * std::f64::consts::PI * j as f64 / n as f64;
                Complex::new(a.cos() as f32, a.sin() as f32)
            })
            .collect();
        Fft {
            n,
            factors,
            twiddle,
        }
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    pub fn forward(&self, input: &[Complex], output: &mut [Complex]) {
        assert_eq!(input.len(), self.n);
        assert_eq!(output.len(), self.n);
        self.recurse(output, input, 1, &self.factors);
    }

    fn recurse(&self, out: &mut [Complex], inp: &[Complex], stride: usize, factors: &[usize]) {
        let p = factors[0];
        let m = out.len() / p;
        if m == 1 {
            for (q, o) in out.iter_mut().enumerate() {
                *o = inp[q * stride];
            }
        } else {
            for q in 0..p {
                self.recurse(
                    &mut out[q * m..(q + 1) * m],
                    &inp[q * stride..],
                    stride * p,
                    &factors[1..],
                );
            }
        }
        let n = self.n;
        let mut t = [Complex::ZERO; MAX_RADIX];
        for k in 0..m {
            for (q, tq) in t.iter_mut().enumerate().take(p) {
                *tq = out[q * m + k] * self.twiddle[(q * k * stride) % n];
            }
            for r in 0..p {
                let mut acc = t[0];
                for (q, tq) in t.iter().enumerate().take(p).skip(1) {
                    acc += *tq * self.twiddle[(q * r * m * stride) % n];
                }
                out[r * m + k] = acc;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive(x: &[Complex]) -> Vec<Complex> {
        let n = x.len();
        (0..n)
            .map(|k| {
                let mut acc = (0.0f64, 0.0f64);
                for (j, v) in x.iter().enumerate() {
                    let a = -2.0 * std::f64::consts::PI * ((j * k) % n) as f64 / n as f64;
                    acc.0 += v.re as f64 * a.cos() - v.im as f64 * a.sin();
                    acc.1 += v.re as f64 * a.sin() + v.im as f64 * a.cos();
                }
                Complex::new(acc.0 as f32, acc.1 as f32)
            })
            .collect()
    }

    #[test]
    fn matches_naive_dft_for_mixed_sizes() {
        for n in [2usize, 3, 4, 5, 6, 15, 30, 60, 120, 240, 480, 960] {
            let x: Vec<Complex> = (0..n)
                .map(|i| {
                    Complex::new(
                        ((i * 7 + 3) % 11) as f32 - 5.0,
                        ((i * 5) % 13) as f32 * 0.25,
                    )
                })
                .collect();
            let mut y = vec![Complex::ZERO; n];
            Fft::new(n).forward(&x, &mut y);
            let want = naive(&x);
            for (a, b) in y.iter().zip(&want) {
                assert!((a.re - b.re).abs() < 1e-2, "n={n}");
                assert!((a.im - b.im).abs() < 1e-2, "n={n}");
            }
        }
    }

    #[test]
    #[should_panic]
    fn rejects_large_prime_factor() {
        Fft::new(14);
    }
}
