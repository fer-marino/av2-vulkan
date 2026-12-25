//! Times the decoding of a stream on the GPU, and checks the result against the CPU
//! decoder: `bench_decode <stream.obu> [runs]`.
//!
//! Prints the times of each frame in milliseconds, as medians of all runs but the first,
//! which allocates; the time for parsing is the best one. Then prints the speed of the
//! whole decoder, with its threads and several frames in flight, over many repetitions of
//! the stream: with the pictures left on the device, and copied to host memory.
use av2_bitstream::{CodedFrame, Event, ObuIter, StreamParser};
use av2_decoder::{reconstruct, FrameStore, Stage};
use av2_gpu::{BlockCache, Context, Decoder, Downloader, Error, FramePass, FrameTimes};
use std::{
    collections::VecDeque,
    sync::Arc,
    time::{Duration, Instant},
};

#[global_allocator]
static ALLOCATOR: BlockCache = BlockCache::new();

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

/// Pictures that are copied at the same time.
const COPIES_IN_FLIGHT: usize = 4;

/// Pictures per second of the whole decoder. Decodes the stream for two seconds, after
/// one second for the threads and the memory to settle. With `copy`, the pictures also go
/// to host memory.
fn throughput(context: &Arc<Context>, data: &[u8], copy: bool) -> Result<f64, Error> {
    let mut decoder = Decoder::new(context)?;
    let downloader = Downloader::new(context);
    let mut copies = VecDeque::new();
    let mut measure = |decoder: &mut Decoder, time: Duration| {
        let start = Instant::now();
        let mut count = 0;
        while start.elapsed() < time {
            for obu in ObuIter::new(data) {
                for picture in decoder.decode(&obu?)? {
                    count += 1;
                    if copy {
                        copies.push_back(downloader.start(&picture)?);
                    }
                }
                while copies.len() > COPIES_IN_FLIGHT {
                    copies.pop_front().map(|copy| copy.planes().map(drop)).transpose()?;
                }
            }
        }
        Ok::<_, Error>((count, start.elapsed()))
    };
    measure(&mut decoder, Duration::from_secs(1))?;
    let before = decoder.waits();
    let (count, time) = measure(&mut decoder, Duration::from_secs(2))?;
    let waits = decoder.waits();
    let frames = f64::from(waits.frames - before.frames);
    let each = |wait: Duration, before: Duration| (wait - before).as_secs_f64() * 1e3 / frames;
    println!(
        "each frame waits {:.1} ms for motion vectors, {:.1} for references, {:.1} for the device",
        each(waits.motion, before.motion),
        each(waits.references, before.references),
        each(waits.device, before.device)
    );
    decoder.finish()?;
    Ok(count as f64 / time.as_secs_f64())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("usage: bench_decode <stream.obu> [runs]")?;
    let runs = args.next().map_or(Ok(11), |s| s.parse::<usize>())?.max(1);
    let data = std::fs::read(path)?;

    // The best of a few runs: the first one also starts the threads.
    let mut parse_times: Vec<Duration> = Vec::new();
    for _ in 0..runs.clamp(2, 5) {
        let mut parser = StreamParser::default();
        let mut index = 0;
        for obu in ObuIter::new(&data) {
            let obu = obu?;
            let start = Instant::now();
            let events = parser.parse(&obu)?;
            let time = start.elapsed();
            if events.iter().any(|event| matches!(event, Event::Decode(_))) {
                parse_times.resize(parse_times.len().max(index + 1), time);
                parse_times[index] = time.min(parse_times[index]);
                index += 1;
            }
        }
    }

    let context = Context::new()?;
    let mut pass = FramePass::new(&context, 1)?;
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
    println!("whole decoder: {:.1} pictures per second", throughput(&context, &data, false)?);
    let copied = throughput(&context, &data, true)?;
    println!("with copies in host memory: {copied:.1} pictures per second");
    if !wrong.is_empty() {
        return Err(format!("differences to the CPU decoder: {}", wrong.join("; ")).into());
    }
    println!("all {} frames match the CPU decoder", frames.len());
    if context.validation_errors() > 0 {
        return Err("validation errors".into());
    }
    Ok(())
}
