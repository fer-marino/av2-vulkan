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
                let total = (header.width * header.height) as f32 / 100.0;
                let mut v = std::collections::BTreeMap::<&str, f32>::new();
                for b in parsed.blocks.iter().filter(|b| b.has_luma) {
                    let (w, h) = (b.size.width(), b.size.height());
                    let area = (w * h) as f32 / total;
                    let mut add = |name| *v.entry(name).or_default() += area;
                    add(match w * h {
                        ..=64 => "s1:8",
                        ..=256 => "s2:16",
                        ..=1024 => "s3:32",
                        ..=4096 => "s4:64",
                        _ => "s5:big",
                    });
                    if !b.is_inter { add("intra"); continue; }
                    if b.skip { add("skip"); }
                    let i = &b.inter;
                    add(["f:reg","f:smooth","f:sharp","f:3","f:4"][(i.interp_filter as usize).min(4)]); add(["p0","p1","p2","p3","p4","p5","p6","p7"][i.mv_precision as usize & 7]);
                    if i.skip_mode { add("skipmode"); }
                    if i.ref_frame[0] > 6 { add("tip"); }
                    if i.ref_frame[1] >= 0 { add("comp"); }
                    if i.motion_mode > 0 { add("warp"); }
                    if i.use_optflow { add("optflow"); }
                    if i.use_refinemv { add("refinemv"); }
                    if i.interintra_mode.is_some() { add("interintra"); }
                    if i.mvd == [[0; 2]; 2] { add("nomvd"); }
                    if i.bawp.is_some() { add("bawp"); }
                }
                let mut tx = std::collections::BTreeMap::<&str, f32>::new();
                for t in parsed.tx_blocks.iter().filter(|t| t.coefs[0].is_some() && parsed.blocks[t.block as usize].is_inter) {
                    let (w, h) = t.size.dims();
                    if t.plane == 0 {
                        let b = &parsed.blocks[t.block as usize];
                        let area = (w * h) as f32 / total;
                        *tx.entry("coded").or_default() += area;
                        if (w, h) != (b.size.width().min(64), b.size.height().min(64)) { *tx.entry("split").or_default() += area; }
                        if t.tx_type != 0 { *tx.entry("other").or_default() += area; }
                        if t.sec_tx_type != 0 { *tx.entry("second").or_default() += area; }
                    }
                }
                let n = |p: &dyn Fn(u8) -> bool| parsed.tx_blocks.iter().filter(|t| p(t.plane)).flat_map(|t| t.coefs[0]).map(|r| parsed.coefs[r.start as usize..][..r.columns as usize * r.rows as usize].iter().filter(|&&c| c != 0).count()).sum::<usize>();
                let pad: usize = parsed.tx_blocks.iter().filter(|t| t.y as usize >= if t.plane == 0 { 544 } else { 272 }).flat_map(|t| t.coefs[0]).map(|r| parsed.coefs[r.start as usize..][..r.columns as usize * r.rows as usize].iter().filter(|&&c| c != 0).count()).sum();
                let padb = parsed.blocks.iter().filter(|b| b.mi_row as usize >= 136).count();
                print!("pad coefs {pad} blocks {padb} ");
                let (luma, chroma) = (n(&|p| p == 0), n(&|p| p > 0));
                let list = |v: &std::collections::BTreeMap<&str, f32>| v.iter().map(|(k, v)| format!("{k} {v:.0}")).collect::<Vec<_>>().join(", ");
                println!("{id} poc {} q {} blocks {} luma {luma} chroma {chroma} | {} | tx {}", header.order_hint, header.quant.base_q_idx, parsed.blocks.len(), list(&v), list(&tx));
            }
            Event::Show(id, _) => eprintln!("show {id}"),
        }
    }
    Ok(())
}
