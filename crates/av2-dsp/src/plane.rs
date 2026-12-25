//! Sample storage of one color plane.

#[derive(Clone, Debug, Default)]
pub struct Plane {
    /// Size of the coded area; more samples are allocated to the right and below.
    pub width: usize,
    pub height: usize,
    pub stride: usize,
    pub data: Vec<u16>,
}

impl Plane {
    /// Blocks can start inside the frame and end up to this far outside.
    const PADDING: usize = 64;

    pub fn new(width: usize, height: usize) -> Self {
        let (stride, len) = Self::storage(width, height);
        Self { width, height, stride, data: vec![0; len] }
    }

    /// The stride and the number of samples that a plane of this size stores.
    pub fn storage(width: usize, height: usize) -> (usize, usize) {
        let stride = (width + Self::PADDING).next_multiple_of(64);
        (stride, stride * (height + Self::PADDING))
    }

    #[inline]
    pub fn at(&self, x: usize, y: usize) -> i32 {
        self.data[y * self.stride + x].into()
    }

    pub fn row(&self, y: usize) -> &[u16] {
        &self.data[y * self.stride..][..self.width]
    }

    /// The samples from (`x`, `y`) on, with the stride of the plane.
    pub fn block_mut(&mut self, x: usize, y: usize) -> &mut [u16] {
        &mut self.data[y * self.stride + x..]
    }
}
