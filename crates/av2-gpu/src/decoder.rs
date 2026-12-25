use crate::{Context, FramePass, FrameTimes, Picture, Result};
use av2_bitstream::Obu;
use av2_decoder::{FrameStore, Stage};
use std::sync::Arc;

/// Decodes a stream to pictures in output order. The CPU parses the stream and the GPU
/// does the rest.
pub struct Decoder {
    store: FrameStore<Picture>,
    pass: FramePass,
}

impl Decoder {
    pub fn new(context: &Arc<Context>) -> Result<Self> {
        Ok(Self { store: FrameStore::default(), pass: FramePass::new(context)? })
    }

    /// Reads one OBU. Returns the pictures that can be shown now.
    pub fn decode(&mut self, obu: &Obu) -> Result<Vec<Arc<Picture>>> {
        self.feed(Some(obu))
    }

    /// The remaining pictures at the end of the stream.
    pub fn finish(&mut self) -> Result<Vec<Arc<Picture>>> {
        self.feed(None)
    }

    fn feed(&mut self, obu: Option<&Obu>) -> Result<Vec<Arc<Picture>>> {
        let Self { store, pass } = self;
        store.decode(obu, |frame, refs| pass.run(frame, refs, Stage::Restoration))
    }

    /// The times of the last frame.
    pub fn times(&self) -> FrameTimes {
        self.pass.times()
    }
}
