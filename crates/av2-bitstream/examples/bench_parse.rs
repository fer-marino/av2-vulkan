//! Times the parsing of a stream: `bench_parse <stream.obu> [runs]`. Prints the best time
//! of each frame in milliseconds.
use av2_bitstream::{Event, ObuIter, StreamParser};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("usage: bench_parse <stream.obu> [runs]")?;
    let runs = args.next().map_or(Ok(20), |s| s.parse::<usize>())?.max(1);
    let data = std::fs::read(path)?;
    let mut best: Vec<f64> = Vec::new();
    // One parser for all runs, because it keeps the memory of old frames.
    let mut parser = StreamParser::default();
    for _ in 0..runs {
        let mut index = 0;
        for obu in ObuIter::new(&data) {
            let obu = obu?;
            let start = Instant::now();
            let events = parser.parse(&obu)?;
            let time = start.elapsed().as_secs_f64() * 1e3;
            if events.iter().any(|event| matches!(event, Event::Decode(_))) {
                best.resize(best.len().max(index + 1), f64::INFINITY);
                best[index] = best[index].min(time);
                index += 1;
            }
        }
    }
    let times: Vec<_> = best.iter().map(|time| format!("{time:.2}")).collect();
    let total: f64 = best.iter().sum();
    println!("{} ms, {:.0} frames per second", times.join(" "), best.len() as f64 * 1e3 / total);
    Ok(())
}
