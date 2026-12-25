//! Parses the intra frames of a length delimited AV2 stream and prints statistics.
//! With `--features trace` it prints every symbol instead.
use av2_bitstream::*;

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("usage: parse <file.obu>")?;
    let data = std::fs::read(path)?;
    let mut sequence = None;
    let mut frame: Option<(FrameHeader, ParsedFrame)> = None;
    for obu in ObuIter::new(&data) {
        let obu = obu?;
        if obu.header.obu_type == ObuType::SequenceHeader {
            sequence = Some(SequenceHeader::parse(&obu)?);
        } else if obu.header.obu_type.is_tile_group() {
            let seq = sequence.as_ref().ok_or("no sequence header")?;
            let group = TileGroup::parse(&obu, seq, frame.as_ref().map(|f| &f.0))?;
            if let Some(header) = group.header {
                let parsed = ParsedFrame::new(seq, &header);
                frame = Some((header, parsed));
            }
            let (header, parsed) = frame.as_mut().ok_or("no frame header")?;
            for (i, tile) in group.tiles.iter().enumerate() {
                parse_tile(seq, header, group.first_tile + i, tile, parsed)?;
            }
            eprintln!(
                "{}x{}: {} blocks, {} transform blocks, {} coefficients",
                header.width,
                header.height,
                parsed.blocks.len(),
                parsed.tx_blocks.len(),
                parsed.coefs.iter().filter(|&&c| c != 0).count()
            );
        }
    }
    Ok(())
}
