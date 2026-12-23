//! Streaming inference for the hush denoiser: weight loading, layers and the frame loop.
//! `Denoiser::process_frame` does not allocate.

mod denoiser;
mod layers;
mod weights;

pub use denoiser::{Config, Denoiser};
pub use weights::{Tensor, Weights, WeightsError};

pub const DF_ORDER: usize = 5;
pub const IN_DIM: usize = hush_dsp::N_ERB + 2 * hush_dsp::N_DF;
