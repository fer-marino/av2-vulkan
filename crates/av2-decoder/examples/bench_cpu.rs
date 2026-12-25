//! Times the work that the GPU decoder leaves to the CPU: `bench_cpu <stream.obu> [runs]`.
//! Prints the least time of each step in milliseconds for each frame.
use av2_bitstream::{save_motion, Error, Event, ObuIter, StreamParser};
use av2_decoder::{motion, plan::InterPlan, reconstruct, FrameStore};
use std::time::Instant;

fn least<T>(runs: usize, mut step: impl FnMut() -> T) -> f64 {
    let time = |_| {
        let start = Instant::now();
        std::hint::black_box(step());
        start.elapsed().as_secs_f64() * 1e3
    };
    (0..runs).map(time).fold(f64::INFINITY, f64::min)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("usage: bench_cpu <stream.obu> [runs]")?;
    let runs = args.next().map_or(Ok(10), |s| s.parse::<usize>())?.max(1);
    let data = std::fs::read(path)?;

    let mut parse = Vec::new();
    for _ in 0..runs.min(5) {
        let mut parser = StreamParser::default();
        let mut index = 0;
        for obu in ObuIter::new(&data) {
            let (obu, start) = (obu?, Instant::now());
            let events = parser.parse(&obu)?;
            let time = start.elapsed().as_secs_f64() * 1e3;
            if events.iter().any(|event| matches!(event, Event::Decode(_))) {
                parse.resize(parse.len().max(index + 1), time);
                parse[index] = time.min(parse[index]);
                index += 1;
            }
        }
    }
    println!("frame    size  parse motion   plan   save");
    let mut index = 0;
    let mut store = FrameStore::default();
    for obu in ObuIter::new(&data) {
        let obu = obu?;
        store.decode(Some(&obu), |frame, refs| {
            let derived = motion(frame, refs)?;
            println!(
                "{index:5} {:7} {:6.2} {:6.2} {:6.2} {:6.2}",
                obu.payload.len(),
                parse[index],
                least(runs, || motion(frame, refs)),
                least(runs, || InterPlan::new(frame, &derived)),
                least(runs, || save_motion(frame, &derived, |_, _| [[0; 2]; 2])),
            );
            index += 1;
            let decoded = reconstruct(frame, refs, &mut |_, _| ())?;
            Ok::<_, Error>(decoded)
        })?;
    }

    Ok(())
}
