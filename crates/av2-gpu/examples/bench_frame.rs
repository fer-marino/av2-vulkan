//! Times the decoding of the first frame of a stream on the GPU, and checks the
//! result against the CPU decoder: `bench_frame <stream.obu> [runs]`.
//!
//! Prints medians in milliseconds; the first run, which allocates, is separate.
use av2_bitstream::{Event, ObuIter, StreamParser};
use av2_decoder::{reconstruct, Stage};
use av2_gpu::{Context, FramePass, FrameTimes};
use std::time::{Duration, Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("usage: bench_frame <stream.obu> [runs]")?;
    let runs = args.next().map_or(Ok(21), |s| s.parse::<usize>())?.max(1);
    let data = std::fs::read(path)?;
    let mut parser = StreamParser::default();
    let mut coded = None;
    let start = Instant::now();
    for obu in ObuIter::new(&data) {
        coded = parser.parse(&obu?)?.into_iter().find_map(|event| match event {
            Event::Decode(frame) => Some(frame),
            _ => None,
        });
        if coded.is_some() {
            break;
        }
    }
    let coded = coded.ok_or("no frame in the stream")?;
    let parse = start.elapsed();

    let mut stages = Vec::new();
    let mut start = Instant::now();
    let decoded = reconstruct(&coded, &[], &mut |stage, _| {
        stages.push((stage, start.elapsed()));
        start = Instant::now();
    })?;

    let context = Context::new()?;
    let mut pass = FramePass::new(&context)?;
    let mut results = Vec::new();
    for _ in 0..=runs {
        let start = Instant::now();
        let planes = pass.run(&coded, Stage::Restoration)?;
        results.push((start.elapsed(), pass.times()));
        for (i, (actual, expected)) in planes.iter().zip(&decoded.picture.planes).enumerate() {
            if let Some(y) = (0..actual.height).find(|&y| actual.row(y) != expected.row(y)) {
                return Err(format!("plane {i} differs from the CPU decoder in row {y}").into());
            }
        }
    }
    let first = results.remove(0).0;
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    let median = |f: &dyn Fn(&(Duration, FrameTimes)) -> Duration| {
        let mut values: Vec<_> = results.iter().map(f).collect();
        values.sort();
        ms(values[values.len() / 2])
    };

    println!(
        "{}, {}x{}, {} bit",
        context.device_name(),
        decoded.picture.width,
        decoded.picture.height,
        decoded.picture.bit_depth
    );
    println!("all {} results match the CPU decoder", runs + 1);
    let blocks = coded.parsed.tx_blocks.len();
    println!("{blocks} transform blocks in {} levels", results[0].1.levels);
    println!("CPU, one thread: parse {:.1}", ms(parse));
    for (stage, elapsed) in &stages {
        println!("  {stage:?} {:.1}", ms(*elapsed));
    }
    println!("GPU, whole call {:.3}, first call {:.1}", median(&|r| r.0), ms(first));
    println!("  prepare and upload {:.3}", median(&|r| r.1.prepare));
    println!("  submit and wait {:.3}", median(&|r| r.1.submit));
    println!("  readback {:.3}", median(&|r| r.1.readback));
    if results[0].1.gpu.is_some() {
        for (i, step) in FrameTimes::STEPS.iter().enumerate() {
            let time = median(&|r| r.1.gpu.map_or(Duration::ZERO, |gpu| gpu[i]));
            println!("  device: {step} {time:.3}");
        }
    }
    if context.validation_errors() > 0 {
        return Err("validation errors".into());
    }
    Ok(())
}
