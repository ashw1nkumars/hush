//! C-ABI wrapper around the denoiser for WebAssembly. It avoids wasm-bindgen on purpose: an
//! AudioWorklet has no TextDecoder, which the generated glue needs, and the whole interface is a
//! handful of pointers into linear memory. The host writes a hop into `hush_input`, calls
//! `hush_process`, and reads `hush_output` and the spectrogram rows from `hush_display`.

use hush_dsp::{Complex, HOP, N_BINS};
use hush_model::{Denoiser, Weights};

pub const ROWS: usize = 128;
const POWER_EPS: f32 = 1e-10;

pub struct Engine {
    denoiser: Denoiser,
    input: [f32; HOP],
    output: [f32; HOP],
    edges: [u32; ROWS + 1],
    display: [f32; 2 * ROWS],
}

/// Row edges (in bins) of the spectrogram display: equally spaced on an ERB-like axis from 0 to
/// 24 kHz, at least one bin per row, so speech frequencies get most of the rows.
pub fn display_edges() -> [u32; ROWS + 1] {
    let erb = |f: f64| 21.4 * (1.0 + 0.00437 * f).log10();
    let top = erb(24000.0);
    let mut e = [0u32; ROWS + 1];
    for (r, v) in e.iter_mut().enumerate().take(ROWS).skip(1) {
        let f = (10f64.powf(top * r as f64 / ROWS as f64 / 21.4) - 1.0) / 0.00437;
        *v = (f / 50.0 + 0.5).floor() as u32;
    }
    e[ROWS] = N_BINS as u32;
    for r in 1..=ROWS {
        e[r] = e[r].max(e[r - 1] + 1);
    }
    for r in (1..ROWS).rev() {
        e[r] = e[r].min(e[r + 1] - 1);
    }
    e
}

/// Mean power per display row in dB.
pub fn display_rows(spec: &[Complex], edges: &[u32; ROWS + 1], out: &mut [f32]) {
    for r in 0..ROWS {
        let bins = &spec[edges[r] as usize..edges[r + 1] as usize];
        let power = bins.iter().map(|c| c.norm_sqr()).sum::<f32>() / bins.len() as f32;
        out[r] = 10.0 * (power + POWER_EPS).log10();
    }
}

/// Allocates `len` bytes in linear memory, for the host to copy the weight file into.
#[no_mangle]
pub extern "C" fn hush_alloc(len: usize) -> *mut u8 {
    let mut v = vec![0u8; len];
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

/// # Safety
/// `ptr` and `len` must come from a single earlier call to `hush_alloc`.
#[no_mangle]
pub unsafe extern "C" fn hush_free(ptr: *mut u8, len: usize) {
    drop(Vec::from_raw_parts(ptr, len, len));
}

/// Builds an engine from a weight file. Returns null if the file is invalid.
///
/// # Safety
/// `weights` must point to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn hush_create(weights: *const u8, len: usize) -> *mut Engine {
    let bytes = std::slice::from_raw_parts(weights, len);
    let Ok(w) = Weights::from_bytes(bytes) else {
        return std::ptr::null_mut();
    };
    let Ok(denoiser) = Denoiser::new(&w) else {
        return std::ptr::null_mut();
    };
    Box::into_raw(Box::new(Engine {
        denoiser,
        input: [0.0; HOP],
        output: [0.0; HOP],
        edges: display_edges(),
        display: [0.0; 2 * ROWS],
    }))
}

/// # Safety
/// `e` must come from `hush_create` and not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn hush_destroy(e: *mut Engine) {
    drop(Box::from_raw(e));
}

/// # Safety
/// `e` must be a live engine pointer.
#[no_mangle]
pub unsafe extern "C" fn hush_input(e: *mut Engine) -> *mut f32 {
    (*e).input.as_mut_ptr()
}

/// # Safety
/// `e` must be a live engine pointer.
#[no_mangle]
pub unsafe extern "C" fn hush_output(e: *const Engine) -> *const f32 {
    (*e).output.as_ptr()
}

/// Input rows then output rows, `ROWS` dB values each, for the last processed hop.
///
/// # Safety
/// `e` must be a live engine pointer.
#[no_mangle]
pub unsafe extern "C" fn hush_display(e: *const Engine) -> *const f32 {
    (*e).display.as_ptr()
}

/// `ROWS + 1` bin edges of the display rows.
///
/// # Safety
/// `e` must be a live engine pointer.
#[no_mangle]
pub unsafe extern "C" fn hush_display_edges(e: *const Engine) -> *const u32 {
    (*e).edges.as_ptr()
}

#[no_mangle]
pub extern "C" fn hush_rows() -> usize {
    ROWS
}

#[no_mangle]
pub extern "C" fn hush_hop() -> usize {
    HOP
}

/// Processes the hop in the input buffer.
///
/// # Safety
/// `e` must be a live engine pointer.
#[no_mangle]
pub unsafe extern "C" fn hush_process(e: *mut Engine) {
    let e = &mut *e;
    e.denoiser.process_into(&e.input, &mut e.output);
    let (inp, out) = e.display.split_at_mut(ROWS);
    display_rows(e.denoiser.input_spectrum(), &e.edges, inp);
    display_rows(e.denoiser.output_spectrum(), &e.edges, out);
}

/// # Safety
/// `e` must be a live engine pointer.
#[no_mangle]
pub unsafe extern "C" fn hush_set_stage2(e: *mut Engine, on: u32) {
    (*e).denoiser.set_stage2(on != 0);
}

/// # Safety
/// `e` must be a live engine pointer.
#[no_mangle]
pub unsafe extern "C" fn hush_reset(e: *mut Engine) {
    (*e).denoiser.reset();
}

#[cfg(test)]
mod tests {
    use super::*;
    use hush_model::Config;

    #[test]
    fn display_edges_cover_all_bins_with_at_least_one_bin_per_row() {
        let e = display_edges();
        assert_eq!(e[0], 0);
        assert_eq!(e[ROWS], N_BINS as u32);
        assert!(e.windows(2).all(|w| w[1] > w[0]));
    }

    #[test]
    fn engine_matches_the_denoiser_it_wraps() {
        let cfg = Config {
            hidden: 16,
            layers: 1,
            gain_hidden: 8,
            df_hidden: 8,
        };
        let w = cfg.synthetic_weights(3);
        let mut reference = Denoiser::new(&w).unwrap();
        let bytes = w.to_bytes();
        unsafe {
            let e = hush_create(bytes.as_ptr(), bytes.len());
            assert!(!e.is_null());
            let hop: Vec<f32> = (0..HOP).map(|i| (i as f32 * 0.05).sin() * 0.2).collect();
            std::slice::from_raw_parts_mut(hush_input(e), HOP).copy_from_slice(&hop);
            hush_process(e);
            let got = std::slice::from_raw_parts(hush_output(e), HOP).to_vec();
            let want = reference.process_frame(hop.as_slice().try_into().unwrap());
            assert_eq!(got, want.to_vec());
            let rows = std::slice::from_raw_parts(hush_display(e), 2 * ROWS);
            assert!(rows.iter().all(|v| v.is_finite()));
            hush_destroy(e);
            assert!(hush_create(b"nope".as_ptr(), 4).is_null());
        }
    }
}
