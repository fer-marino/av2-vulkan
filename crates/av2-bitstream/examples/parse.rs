//! Parses a length delimited AV2 stream and prints statistics.
//! With `--features trace` it prints every symbol instead.
use av2_bitstream::*;

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("usage: parse <file.obu>")?;
    let data = std::fs::read(path)?;
    let mut parser = StreamParser::default();
    let mut events = Vec::new();
    for obu in ObuIter::new(&data) {
        events.extend(parser.parse(&obu?)?);
    }
    events.extend(parser.finish());
    for event in events {
        match event {
            Event::Decode(frame) => {
                let CodedFrame { id, header, parsed, .. } = &*frame;
                eprintln!(
                    "frame {id} {:?} {}x{} order {}: {} blocks, {} transform blocks, {} coefficients",
                    header.frame_type,
                    header.width,
                    header.height,
                    header.order_hint,
                    parsed.blocks.len(),
                    parsed.tx_blocks.len(),
                    parsed.coefs.iter().filter(|&&c| c != 0).count()
                );
            }
            Event::Show(id, _) => eprintln!("show {id}"),
        }
    }
    Ok(())
}
