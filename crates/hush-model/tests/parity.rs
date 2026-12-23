use hush_model::{Denoiser, Weights};

fn fixture(name: &str) -> Vec<u8> {
    let path = format!(
        "{}/../../fixtures/parity/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read(path).unwrap()
}

fn expected(name: &str) -> Vec<f32> {
    let bytes = fixture(name);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn input() -> Vec<f32> {
    let path = format!(
        "{}/../../fixtures/parity/input.wav",
        env!("CARGO_MANIFEST_DIR")
    );
    let mut r = hound::WavReader::open(path).unwrap();
    assert_eq!(r.spec().sample_rate, 48_000);
    r.samples::<i16>()
        .map(|s| s.unwrap() as f32 / 32768.0)
        .collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn run(stage2: bool) -> Vec<f32> {
    let w = Weights::from_bytes(&fixture("weights.bin")).unwrap();
    let mut d = Denoiser::new(&w).unwrap();
    d.set_stage2(stage2);
    d.process_signal(&input())
}

#[test]
fn both_stages_match_python_streaming_output() {
    let diff = max_diff(&run(true), &expected("expected_full.f32"));
    assert!(diff < 1e-4, "max abs diff {diff}");
}

#[test]
fn stage1_only_matches_python_streaming_output() {
    let diff = max_diff(&run(false), &expected("expected_stage1.f32"));
    assert!(diff < 1e-4, "max abs diff {diff}");
}

#[test]
fn stage2_actually_changes_the_output() {
    let diff = max_diff(&run(true), &run(false));
    assert!(diff > 1e-3, "stages are indistinguishable: {diff}");
}

#[test]
fn reset_reproduces_the_first_run() {
    let w = Weights::from_bytes(&fixture("weights.bin")).unwrap();
    let mut d = Denoiser::new(&w).unwrap();
    let x = input();
    let a = d.process_signal(&x);
    d.reset();
    let b = d.process_signal(&x);
    assert_eq!(a, b);
}
