use hush_dsp::{band_db, erb_edges, BandInterp, Complex, Features, Stft, HOP, N_BINS, N_DF, N_ERB};
use serde_json::Value;

fn load() -> Value {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/dsp.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn floats(v: &Value, key: &str) -> Vec<f32> {
    v[key]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

fn close(a: &[f32], b: &[f32], atol: f32, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= atol + 1e-4 * y.abs(),
            "{what}[{i}]: {x} vs {y}"
        );
    }
}

#[test]
fn erb_edges_match_python() {
    let want: Vec<usize> = load()["erb_edges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as usize)
        .collect();
    assert_eq!(erb_edges().to_vec(), want);
}

#[test]
fn band_interpolation_matches_python() {
    let f = load();
    let input = floats(&f, "interp_in");
    let mut bands = [0.0f32; N_ERB];
    bands.copy_from_slice(&input);
    let mut out = [0.0f32; N_BINS];
    BandInterp::new(&erb_edges()).apply(&bands, &mut out);
    close(&out, &floats(&f, "interp_out"), 1e-5, "interp");
}

#[test]
fn stft_features_and_reconstruction_match_python() {
    let f = load();
    let x = floats(&f, "signal");
    let n_hops = x.len() / HOP;
    let spec_frames = f["spec_frames"].as_u64().unwrap() as usize;
    let (want_re, want_im) = (floats(&f, "spec_re"), floats(&f, "spec_im"));
    let want_db = floats(&f, "erb_db");
    let want_erb = floats(&f, "erb_feat");
    let (want_dfr, want_dfi) = (floats(&f, "df_feat_re"), floats(&f, "df_feat_im"));

    let edges = erb_edges();
    let mut stft = Stft::new();
    let mut feats = Features::new();
    let mut spec = vec![Complex::ZERO; N_BINS];
    let mut out = vec![0.0f32; HOP];
    let mut y = Vec::new();
    let mut hops: Vec<&[f32]> = x.chunks(HOP).collect();
    let flush = [0.0f32; HOP];
    hops.push(&flush);
    assert_eq!(hops.len(), n_hops + 1);

    for (t, hop) in hops.iter().enumerate() {
        stft.analyze(hop, &mut spec);
        if t < spec_frames {
            let re: Vec<f32> = spec.iter().map(|c| c.re).collect();
            let im: Vec<f32> = spec.iter().map(|c| c.im).collect();
            close(&re, &want_re[t * N_BINS..(t + 1) * N_BINS], 2e-4, "spec_re");
            close(&im, &want_im[t * N_BINS..(t + 1) * N_BINS], 2e-4, "spec_im");
        }
        let mut db = [0.0f32; N_ERB];
        band_db(&spec, &edges, &mut db);
        close(&db, &want_db[t * N_ERB..(t + 1) * N_ERB], 1e-2, "erb_db");

        let mut erb = [0.0f32; N_ERB];
        let mut df = [Complex::ZERO; N_DF];
        feats.step(&spec, &mut erb, &mut df);
        close(
            &erb,
            &want_erb[t * N_ERB..(t + 1) * N_ERB],
            1e-3,
            "erb_feat",
        );
        let dre: Vec<f32> = df.iter().map(|c| c.re).collect();
        let dim: Vec<f32> = df.iter().map(|c| c.im).collect();
        close(&dre, &want_dfr[t * N_DF..(t + 1) * N_DF], 1e-3, "df_re");
        close(&dim, &want_dfi[t * N_DF..(t + 1) * N_DF], 1e-3, "df_im");

        stft.synthesize(&spec, &mut out);
        y.extend_from_slice(&out);
    }
    close(&y[HOP..], &x, 1e-5, "reconstruction");
}
