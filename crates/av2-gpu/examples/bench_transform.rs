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
const GPU_RUNS: usize = 7;
const CPU_RUNS: usize = 3;

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// Median, then minimum and maximum.
fn summary(mut times: Vec<Duration>) -> (f64, String) {
    times.sort();
    let (min, max) = (ms(times[0]), ms(times[times.len() - 1]));
    (ms(times[times.len() / 2]), format!("{min:.3}-{max:.3}"))
}

fn main() {
    let bit_depth: u32 = std::env::args().nth(1).map_or(10, |a| a.parse().expect("8 or 10"));
    assert!(matches!(bit_depth, 8 | 10), "the bit depth must be 8 or 10");
    let context = Context::new().expect("this benchmark needs a Vulkan device");
    let mut pass = TransformPass::new(&context).unwrap();
    println!("{}, {bit_depth} bit, {WIDTH}x{HEIGHT} samples per batch", context.device_name());
    println!("Times in ms: median (min-max). gpu: timestamp queries around the dispatches.");
    println!("submit: host time from submission to idle queue. call: all of TransformPass::run,");
    println!("with buffer allocation, upload and readback. cpu: scalar model, one thread.");
    println!("size   fill    blocks  gpu                   submit    call      cpu");

    for n in [8, 16, 32, 64] {
        let size = TxSize::all().find(|s| s.dims() == (n, n)).unwrap();
        let kind = TxKind::from_tx_type(0, size, false).unwrap();
        for fill in [Fill::Dense, Fill::Sparse] {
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

            let (mut gpu, mut submit, mut call) = (Vec::new(), Vec::new(), Vec::new());
            for run in 0..=GPU_RUNS {
                let mut actual = plane.clone();
                let start = Instant::now();
                pass.run(&batch, bit_depth, &mut actual).unwrap();
                let elapsed = start.elapsed();
                assert!(actual == expected, "{n}x{n} {fill:?}: GPU and scalar model differ");
                if run > 0 {
                    call.push(elapsed);
                    submit.push(context.last_run().submit);
                    gpu.extend(context.last_run().gpu);
                }
            }
            let gpu = if gpu.is_empty() {
                "no timestamps".into()
            } else {
                let (median, range) = summary(gpu);
                format!("{median:.3} ({range})")
            };
            println!(
                "{:<6} {:<7} {:<7} {gpu:<21} {:<9.3} {:<9.1} {:.1}",
                format!("{n}x{n}"),
                format!("{fill:?}"),
                blocks.len(),
                summary(submit).0,
                summary(call).0,
                summary(cpu).0,
            );
        }
    }
    assert_eq!(context.validation_errors(), 0);
}
