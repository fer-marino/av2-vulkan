//! Times the in-loop filters on the first frame of a stream and checks the
//! result against the CPU decoder: `bench_filters <stream.obu> [runs]`.
//!
//! Prints medians in milliseconds; the first run, which allocates, is separate.
use av2_bitstream::ObuIter;
use av2_decoder::Decoder;
use av2_gpu::{Context, FilterPass, FilterStage, FilterTimes};
use std::time::{Duration, Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("usage: bench_filters <stream.obu> [runs]")?;
    let runs = args.next().map_or(Ok(21), |s| s.parse::<usize>())?.max(1);
    let data = std::fs::read(path)?;
    let mut decoder = Decoder::default();
    let mut coded = None;
    let start = Instant::now();
    for obu in ObuIter::new(&data) {
        coded = decoder.parse(&obu?)?;
        if coded.is_some() {
            break;
        }
    }
    let coded = coded.ok_or("no frame in the stream")?;
    let parse = start.elapsed();

    let mut stages = Vec::new();
    let mut start = Instant::now();
    let frame = coded.reconstruct(&mut |stage, planes| {
        let elapsed = start.elapsed();
        stages.push((stage, elapsed, planes.to_vec()));
        start = Instant::now();
    });

    let context = Context::new()?;
    let mut pass = FilterPass::new(&context)?;
    let mut results = Vec::new();
    for _ in 0..=runs {
        let mut planes = stages[0].2.clone();
        let start = Instant::now();
        let last = FilterStage::Restoration;
        pass.run(&coded.sequence, &coded.header, &coded.parsed, &mut planes, last)?;
        results.push((start.elapsed(), pass.times()));
        let same = |a: &av2_dsp::plane::Plane, b: &av2_dsp::plane::Plane| {
            (0..a.height).all(|y| a.row(y) == b.row(y))
        };
        if !planes.iter().zip(&frame.planes).all(|(a, b)| same(a, b)) {
            return Err("the result differs from the CPU decoder".into());
        }
    }
    let first = results.remove(0).0;
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    let median = |f: &dyn Fn(&(Duration, FilterTimes)) -> Duration| {
        let mut values: Vec<_> = results.iter().map(f).collect();
        values.sort();
        ms(values[values.len() / 2])
    };

    println!(
        "{}, {}x{}, {} bit",
        context.device_name(),
        frame.width,
        frame.height,
        frame.bit_depth
    );
    println!("all {} results match the CPU decoder", runs + 1);
    println!("CPU, one thread: parse {:.1}", ms(parse));
    for (stage, elapsed, _) in &stages {
        println!("  {stage:?} {:.1}", ms(*elapsed));
    }
    println!("GPU, whole call {:.3}, first call {:.1}", median(&|r| r.0), ms(first));
    println!("  prepare {:.3}", median(&|r| r.1.prepare));
    println!("  upload {:.3}", median(&|r| r.1.upload));
    println!("  submit and wait {:.3}", median(&|r| r.1.submit));
    println!("  readback {:.3}", median(&|r| r.1.readback));
    if results[0].1.gpu.is_some() {
        for (i, name) in ["deblocking", "cdef", "ccso", "restoration", "copy"].iter().enumerate() {
            let time = median(&|r| r.1.gpu.map_or(Duration::ZERO, |gpu| gpu[i]));
            println!("  device: {name} {time:.3}");
        }
    }
    assert_eq!(context.validation_errors(), 0);
    Ok(())
}
