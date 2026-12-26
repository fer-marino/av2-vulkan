//! Temporary: decodes a stream several times and leaves the pictures on the device:
//! `probe_decode <stream.obu> <repetitions>`.
use av2_bitstream::ObuIter;
use av2_gpu::{BlockCache, Context, Decoder};
use std::time::Instant;

#[global_allocator]
static MEMORY: BlockCache = BlockCache::new();

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let data = std::fs::read(&args[1]).unwrap();
    let count: usize = args[2].parse().unwrap();
    let context = Context::new().unwrap();
    let mut decoder = Decoder::new(&context).unwrap();
    let (mut start, mut pictures) = (Instant::now(), 0);
    for i in 0..count {
        if i == count / 4 {
            (start, pictures) = (Instant::now(), 0);
        }
        for obu in ObuIter::new(&data) {
            pictures += decoder.decode(&obu.unwrap()).unwrap().len();
        }
    }
    pictures += decoder.finish().unwrap().len();
    println!("{:.1} pictures/s", pictures as f64 / start.elapsed().as_secs_f64());
}
