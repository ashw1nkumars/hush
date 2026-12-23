//! Signal front end for hush: a mixed-radix FFT, the STFT used by the network, ERB bands and the
//! causal feature normalization. Everything is allocation-free after construction.

#![allow(clippy::needless_range_loop)]

mod complex;
mod erb;
mod features;
mod fft;
mod stft;

pub use complex::Complex;
pub use erb::{band_db, erb_edges, BandInterp};
pub use features::Features;
pub use fft::Fft;
pub use stft::Stft;

pub const SAMPLE_RATE: usize = 48_000;
pub const WIN: usize = 960;
pub const HOP: usize = 480;
pub const N_BINS: usize = WIN / 2 + 1;
pub const N_ERB: usize = 32;
pub const N_DF: usize = 96;

pub(crate) const ERB_ALPHA: f32 = 0.02;
pub(crate) const NORM_ALPHA: f32 = 0.02;
pub(crate) const ERB_SCALE: f32 = 20.0;
pub(crate) const POWER_EPS: f32 = 1e-10;
pub(crate) const MAG_EPS: f32 = 1e-8;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_geometry() {
        assert_eq!(WIN, 2 * HOP);
        assert_eq!(N_BINS, 481);
        assert_eq!(SAMPLE_RATE / 100, HOP);
    }
}
