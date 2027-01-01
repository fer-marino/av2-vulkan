use av2_bitstream::{ObuIter, ObuType};
fn main() {
    let data = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let mut decoder = av2_decoder::Decoder::default();
    for obu in ObuIter::new(&data) {
        let obu = obu.unwrap();
        let old = decoder.clone();
        let is_tip = obu.header.obu_type == ObuType::RegularTip;
        decoder.decode_with(&obu, &mut |f, s, p| if is_tip && s == av2_decoder::Stage::Restoration && f.header.inter.as_ref().is_some_and(|i| i.tip.mode == av2_bitstream::TipFrameMode::AsOutput) {
            let refs: Vec<_> = f.header.inter.as_ref().unwrap().ref_frame_idx.iter().map(|&s| old.reference(s.into()).cloned()).collect();
            av2_encoder::describe(&f.header, &refs, old.refs(), p);
        }).unwrap();
    }
}
