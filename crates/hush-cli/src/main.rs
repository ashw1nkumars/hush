use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use hush_dsp::{HOP, SAMPLE_RATE};
use hush_model::{Config, Denoiser, Weights};

const DEFAULT_WEIGHTS: &str = "web/public/model/weights.bin";
const USAGE: &str = "usage:
  hush-rt clean <in.wav> <out.wav> [--weights <weights.bin>] [--bypass-stage2]
  hush-rt bench [--weights <weights.bin>] [--seconds <n>] [--bypass-stage2]

weights default to web/public/model/weights.bin; bench without --weights uses synthetic weights
of the default model size";

struct Args {
    positional: Vec<String>,
    weights: Option<PathBuf>,
    bypass_stage2: bool,
    seconds: f64,
}

fn parse(args: &[String]) -> Result<Args, String> {
    let mut out = Args {
        positional: Vec::new(),
        weights: None,
        bypass_stage2: false,
        seconds: 20.0,
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--weights" => {
                out.weights = Some(it.next().ok_or("--weights needs a path")?.into());
            }
            "--seconds" => {
                let v = it.next().ok_or("--seconds needs a number")?;
                out.seconds = v.parse().map_err(|_| format!("bad --seconds value {v}"))?;
            }
            "--bypass-stage2" => out.bypass_stage2 = true,
            flag if flag.starts_with("--") => return Err(format!("unknown flag {flag}")),
            _ => out.positional.push(a.clone()),
        }
    }
    Ok(out)
}

fn load_weights(path: &PathBuf) -> Result<Weights, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    Weights::from_bytes(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

fn read_wav(path: &str) -> Result<Vec<f32>, String> {
    let mut reader =
        hound::WavReader::open(path).map_err(|e| format!("cannot open {path}: {e}"))?;
    let spec = reader.spec();
    if spec.sample_rate as usize != SAMPLE_RATE {
        return Err(format!(
            "{path} is {} Hz; hush works on {SAMPLE_RATE} Hz audio, resample it first",
            spec.sample_rate
        ));
    }
    if spec.channels != 1 {
        return Err(format!(
            "{path} has {} channels; hush needs mono audio",
            spec.channels
        ));
    }
    let samples: Result<Vec<f32>, hound::Error> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect(),
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1u64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 * scale))
                .collect()
        }
    };
    samples.map_err(|e| format!("cannot decode {path}: {e}"))
}

fn write_wav(path: &str, samples: &[f32]) -> Result<(), String> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w =
        hound::WavWriter::create(path, spec).map_err(|e| format!("cannot create {path}: {e}"))?;
    for s in samples {
        let v = (s * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
        w.write_sample(v).map_err(|e| e.to_string())?;
    }
    w.finalize().map_err(|e| e.to_string())
}

fn clean(args: &Args) -> Result<(), String> {
    let [input, output] = args.positional.as_slice() else {
        return Err("clean needs <in.wav> <out.wav>".into());
    };
    let path = args
        .weights
        .clone()
        .unwrap_or_else(|| DEFAULT_WEIGHTS.into());
    let mut denoiser = Denoiser::new(&load_weights(&path)?).map_err(|e| e.to_string())?;
    denoiser.set_stage2(!args.bypass_stage2);
    let x = read_wav(input)?;
    let start = Instant::now();
    let y = denoiser.process_signal(&x);
    let took = start.elapsed().as_secs_f64();
    write_wav(output, &y)?;
    let audio = x.len() as f64 / SAMPLE_RATE as f64;
    println!(
        "cleaned {audio:.2} s of audio in {took:.3} s (real-time factor {:.4})",
        took / audio
    );
    Ok(())
}

fn bench(args: &Args) -> Result<(), String> {
    let weights = match &args.weights {
        Some(p) => load_weights(p)?,
        None => Config::default().synthetic_weights(1),
    };
    let mut denoiser = Denoiser::new(&weights).map_err(|e| e.to_string())?;
    denoiser.set_stage2(!args.bypass_stage2);
    let frames = (args.seconds * SAMPLE_RATE as f64 / HOP as f64) as usize;
    let mut hop = [0.0f32; HOP];
    let mut times = Vec::with_capacity(frames);
    let mut seed = 12345u32;
    for i in 0..frames + 200 {
        for v in hop.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.2;
        }
        let t = Instant::now();
        std::hint::black_box(denoiser.process_frame(&hop));
        if i >= 200 {
            times.push(t.elapsed().as_secs_f64());
        }
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    let pct = |p: f64| times[((times.len() - 1) as f64 * p) as usize];
    let frame_s = HOP as f64 / SAMPLE_RATE as f64;
    println!("frames timed:        {}", times.len());
    println!("mean per frame:      {:.1} us", mean * 1e6);
    println!(
        "median / p99 / max:  {:.1} / {:.1} / {:.1} us",
        pct(0.5) * 1e6,
        pct(0.99) * 1e6,
        times[times.len() - 1] * 1e6
    );
    println!(
        "real-time factor:    {:.4} (frame budget {:.0} us)",
        mean / frame_s,
        frame_s * 1e6
    );
    Ok(())
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let result = match argv.first().map(String::as_str) {
        Some(cmd @ ("clean" | "bench")) => parse(&argv[1..]).and_then(|a| match cmd {
            "clean" => clean(&a),
            _ => bench(&a),
        }),
        _ => Err(String::new()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            if !msg.is_empty() {
                eprintln!("error: {msg}\n");
            }
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}
