//! Times the decoding of a stream on the GPU, and checks the result against the CPU
//! decoder: `bench_decode <stream.obu> [runs]`.
//!
//! Prints the times of each frame in milliseconds, as medians of all runs but the first,
//! which allocates.
use av2_bitstream::{CodedFrame, Event, ObuIter, StreamParser};
use av2_decoder::{reconstruct, FrameStore, Stage};
use av2_gpu::{Context, Error, FramePass, FrameTimes};
use std::time::{Duration, Instant};

/// The times of one frame in the order of the columns.
fn columns(total: Duration, times: &FrameTimes) -> Vec<Duration> {
    let mut columns = vec![total, times.motion, times.prepare, times.submit, times.save];
    columns.extend(times.gpu.iter().flatten());
    columns
}

fn describe(frame: &CodedFrame) -> String {
    let inter = frame.parsed.blocks.iter().filter(|b| b.is_inter).count();
    let kind = if frame.header.inter.is_some() { "inter" } else { "intra" };
    let blocks = frame.parsed.blocks.len();
    let transforms = frame.parsed.tx_blocks.len();
    format!("{kind}, {blocks} blocks ({inter} inter), {transforms} transform blocks")
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("usage: bench_decode <stream.obu> [runs]")?;
    let runs = args.next().map_or(Ok(11), |s| s.parse::<usize>())?.max(1);
    let data = std::fs::read(path)?;

    let mut parser = StreamParser::default();
    let mut parse_times = Vec::new();
    for obu in ObuIter::new(&data) {
        let obu = obu?;
        let start = Instant::now();
        let events = parser.parse(&obu)?;
        if events.iter().any(|event| matches!(event, Event::Decode(_))) {
            parse_times.push(start.elapsed());
        }
    }

    let context = Context::new()?;
    let mut pass = FramePass::new(&context)?;
    let mut results: Vec<Vec<Vec<Duration>>> = Vec::new();
    let mut frames = Vec::new();
    let mut size = String::new();
    for run in 0..=runs {
        let mut store = FrameStore::default();
        let mut index = 0;
        for obu in ObuIter::new(&data) {
            store.decode(Some(&obu?), |frame, refs| {
                let start = Instant::now();
                let decoded = pass.run(frame, refs, Stage::Restoration)?;
                let times = columns(start.elapsed(), &pass.times());
                if run == 0 {
                    let levels = pass.times().levels;
                    frames.push(format!("{}, {levels} levels", describe(frame)));
                    results.push(Vec::new());
                    let picture = &decoded.picture;
                    let depth = picture.bit_depth;
                    size = format!("{}x{}, {depth} bit", picture.width, picture.height);
                } else {
                    results[index].push(times);
                }
                index += 1;
                Ok::<_, Error>(decoded)
            })?;
        }
    }

    // Both decoders store their own reference frames, so that errors add up.
    let mut expected = Vec::new();
    let mut store = FrameStore::default();
    for obu in ObuIter::new(&data) {
        store.decode(Some(&obu?), |frame, refs| {
            let decoded = reconstruct(frame, refs, &mut |_, _| ())?;
            expected.push(decoded.picture.clone());
            Ok::<_, av2_bitstream::Error>(decoded)
        })?;
    }
    let mut wrong = Vec::new();
    let mut store = FrameStore::default();
    let mut index = 0;
    for obu in ObuIter::new(&data) {
        store.decode(Some(&obu?), |frame, refs| {
            let decoded = pass.run(frame, refs, Stage::Restoration)?;
            let planes = decoded.picture.read()?;
            for (i, (actual, expected)) in planes.iter().zip(&expected[index].planes).enumerate() {
                if let Some(y) = (0..actual.height).find(|&y| actual.row(y) != expected.row(y)) {
                    wrong.push(format!("frame {index}, plane {i}, row {y}"));
                }
            }
            index += 1;
            Ok::<_, Error>(decoded)
        })?;
    }

    println!("{}, {size}", context.device_name());
    print!("frame parse |  call motion  prep submit save |");
    println!(" {}", FrameTimes::STEPS.join(" "));
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    for (i, (runs, description)) in results.iter_mut().zip(&frames).enumerate() {
        println!("{i}: {description}");
        print!("  {:.1} |", ms(parse_times[i]));
        for column in 0..runs[0].len() {
            runs.sort_by_key(|times| times[column]);
            let separator = if column == 4 { " |" } else { "" };
            print!(" {:.2}{separator}", ms(runs[runs.len() / 2][column]));
        }
        println!();
    }
    if !wrong.is_empty() {
        return Err(format!("differences to the CPU decoder: {}", wrong.join("; ")).into());
    }
    println!("all {} frames match the CPU decoder", frames.len());
    if context.validation_errors() > 0 {
        return Err("validation errors".into());
    }
    Ok(())
}
