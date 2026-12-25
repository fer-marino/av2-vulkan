//! Times the inverse transform on the GPU and in the scalar model:
//!
//!     cargo run --release -p av2-gpu --example bench_transform [8|10]
//!
//! Every batch covers one 3840x2176 plane with DCT blocks of one size. The
//! outputs of both implementations are compared.
use av2_dsp::{testing::*, transform::*};
use av2_gpu::{Context, TransformBatch, TransformPass};
use std::time::{Duration, Instant};

const WIDTH: usize = 3840;
const HEIGHT: usize = 2176;
/// The first run of each batch is not counted: it creates the pipeline.
const GPU_RUNS: usize = 15;
const CPU_RUNS: usize = 3;

/// Median in milliseconds.
fn median(times: impl IntoIterator<Item = Duration>) -> f64 {
    let mut times: Vec<_> = times.into_iter().collect();
    times.sort();
    times[times.len() / 2].as_secs_f64() * 1e3
}

fn main() {
    let bit_depth: u32 = std::env::args().nth(1).map_or(10, |a| a.parse().expect("8 or 10"));
    assert!(matches!(bit_depth, 8 | 10), "the bit depth must be 8 or 10");
    let context = Context::new().expect("this benchmark needs a Vulkan device");
    println!("{}, {bit_depth} bit, {WIDTH}x{HEIGHT} samples per batch", context.device_name());
    println!("Median times in ms. Device timestamps: gpu (dispatches), copy (result to host");
    println!("memory). Host times: allocate, upload, submit (until the queue is idle, so it");
    println!("includes gpu and copy), readback, call (all of TransformPass::run), first (the");
    println!("first call, which also allocates and creates the pipeline). cpu: scalar model,");
    println!("one thread.");
    println!(
        "size  fill     blocks    gpu   copy | alloc upload submit readback   call  first |   cpu"
    );

    for n in [8, 16, 32, 64] {
        let size = TxSize::all().find(|s| s.dims() == (n, n)).unwrap();
        let kind = TxKind::from_tx_type(0, size, false).unwrap();
        for fill in [Fill::Dense, Fill::Sparse] {
            let mut pass = TransformPass::new(&context).unwrap();
            let mut rng = Rng(7);
            let max = (1 << bit_depth) - 1;
            let plane: Vec<u16> =
                (0..WIDTH * HEIGHT).map(|_| (rng.next_u32() & max) as u16).collect();
            let mut batch = TransformBatch::new(WIDTH);
            let mut blocks = Vec::new();
            for y in (0..HEIGHT).step_by(n) {
                for x in (0..WIDTH).step_by(n) {
                    let coefs = coefficients(&mut rng, size, bit_depth, fill);
                    batch.push((x, y), size, kind, &coefs);
                    blocks.push((y * WIDTH + x, coefs));
                }
            }

            let mut expected = Vec::new();
            let mut cpu = Vec::new();
            for _ in 0..CPU_RUNS {
                expected.clone_from(&plane);
                let start = Instant::now();
                for (at, coefs) in &blocks {
                    inverse_add(size, kind, bit_depth, coefs, &mut expected[*at..], WIDTH);
                }
                cpu.push(start.elapsed());
            }

            let mut calls = Vec::new();
            let mut times = Vec::new();
            for _ in 0..=GPU_RUNS {
                let mut actual = plane.clone();
                let start = Instant::now();
                pass.run(&batch, bit_depth, &mut actual).unwrap();
                calls.push(start.elapsed());
                times.push(pass.times());
                assert!(actual == expected, "{n}x{n} {fill:?}: GPU and scalar model differ");
            }
            let first = median([calls.remove(0)]);
            times.remove(0);
            let device = |time: fn(&av2_gpu::RunTimes) -> Option<Duration>| {
                let times: Option<Vec<_>> = times.iter().map(time).collect();
                times.map_or("-".into(), |t| format!("{:.3}", median(t)))
            };
            println!(
                "{:<5} {:<6} {:>8} {:>6} {:>6} | {:>5.3} {:>6.3} {:>6.3} {:>8.3} {:>6.3} {:>6.1} | {:>5.1}",
                format!("{n}x{n}"),
                format!("{fill:?}"),
                blocks.len(),
                device(|t| t.gpu),
                device(|t| t.gpu_copy),
                median(times.iter().map(|t| t.allocate)),
                median(times.iter().map(|t| t.upload)),
                median(times.iter().map(|t| t.submit)),
                median(times.iter().map(|t| t.readback)),
                median(calls),
                first,
                median(cpu),
            );
        }
    }
    assert_eq!(context.validation_errors(), 0);
}
