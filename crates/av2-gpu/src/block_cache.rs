//! An allocator for applications that decode.
use std::{
    alloc::{GlobalAlloc, Layout, System},
    ptr,
    sync::{
        atomic::{AtomicUsize, Ordering::Relaxed},
        Mutex, MutexGuard,
    },
};

/// An allocator that keeps large blocks for later use instead of returning them to the
/// system.
///
/// The decoder needs many large blocks for each picture. System allocators often map and
/// clear new memory for these each time, which takes a good part of the time for large
/// pictures. An application can avoid this:
///
/// ```
/// #[global_allocator]
/// static ALLOCATOR: av2_gpu::BlockCache = av2_gpu::BlockCache::new();
/// ```
pub struct BlockCache {
    /// For each size class
    lists: [Mutex<List>; CLASSES],
    /// Size of all unused blocks.
    size: AtomicUsize,
}

/// The first unused block of a size class. Each of these starts with a pointer to the next
/// one.
struct List(*mut u8);

// The blocks belong to the list.
unsafe impl Send for List {}

const MIN_LOG2: u32 = 12;
/// Smaller blocks come from the system.
const MIN_SIZE: usize = 1 << MIN_LOG2;
/// Each power of two has four classes. The last one is for 224 MiB.
const CLASSES: usize = 64;
const ALIGNMENT: usize = 64;
/// More than that goes back to the system.
const MAX_CACHED: usize = 1 << 30;

/// The size class for a block, and the size of the blocks in it.
fn class(layout: Layout) -> Option<(usize, Layout)> {
    let size = layout.size();
    if size < MIN_SIZE || layout.align() > ALIGNMENT {
        return None;
    }
    let step = size.ilog2() - 2;
    let quarters = size.div_ceil(1 << step);
    let index = (step + 2 - MIN_LOG2) as usize * 4 + quarters - 4;
    let layout = Layout::from_size_align(quarters << step, ALIGNMENT).ok()?;
    (index < CLASSES).then_some((index, layout))
}

impl BlockCache {
    pub const fn new() -> Self {
        let lists = [const { Mutex::new(List(ptr::null_mut())) }; CLASSES];
        Self { lists, size: AtomicUsize::new(0) }
    }

    fn list(&self, class: usize) -> MutexGuard<'_, List> {
        self.lists[class].lock().unwrap_or_else(|e| e.into_inner())
    }

    fn take(&self, class: usize, size: usize) -> Option<*mut u8> {
        let mut list = self.list(class);
        let block = list.0;
        if block.is_null() {
            return None;
        }
        // The block is unused and starts with this pointer, see dealloc().
        list.0 = unsafe { block.cast::<*mut u8>().read() };
        self.size.fetch_sub(size, Relaxed);
        Some(block)
    }
}

impl Default for BlockCache {
    fn default() -> Self {
        Self::new()
    }
}

// Blocks of a class all have the same size and alignment. The class only depends on the
// layout, which is the same for alloc() and dealloc().
unsafe impl GlobalAlloc for BlockCache {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let Some((class, layout)) = class(layout) else { return unsafe { System.alloc(layout) } };
        self.take(class, layout.size()).unwrap_or_else(|| unsafe { System.alloc(layout) })
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let size = layout.size();
        let Some((class, layout)) = class(layout) else {
            return unsafe { System.alloc_zeroed(layout) };
        };
        match self.take(class, layout.size()) {
            Some(block) => {
                unsafe { block.write_bytes(0, size) };
                block
            }
            None => unsafe { System.alloc_zeroed(layout) },
        }
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        let Some((class, layout)) = class(layout) else {
            return unsafe { System.dealloc(block, layout) };
        };
        if self.size.fetch_add(layout.size(), Relaxed) + layout.size() > MAX_CACHED {
            self.size.fetch_sub(layout.size(), Relaxed);
            return unsafe { System.dealloc(block, layout) };
        }
        let mut list = self.list(class);
        unsafe { block.cast::<*mut u8>().write(list.0) };
        list.0 = block;
    }

    unsafe fn realloc(&self, block: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // The caller promises that this is valid.
        let new = unsafe { Layout::from_size_align_unchecked(size, layout.align()) };
        match (class(layout), class(new)) {
            (None, None) => return unsafe { System.realloc(block, layout, size) },
            (Some((old, _)), Some((new, _))) if old == new => return block,
            _ => {}
        }
        let target = unsafe { self.alloc(new) };
        if !target.is_null() {
            unsafe {
                ptr::copy_nonoverlapping(block, target, layout.size().min(size));
                self.dealloc(block, layout);
            }
        }
        target
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_fit() {
        let layout = |size| Layout::from_size_align(size, 8).unwrap();
        assert_eq!(class(layout(MIN_SIZE - 1)), None);
        let mut last = 0;
        for size in (MIN_SIZE..1 << 22).step_by(1237) {
            let (index, block) = class(layout(size)).unwrap();
            assert!(block.size() >= size && block.size() <= size + size / 4 + 1, "{size}");
            assert!(index == last || index == last + 1);
            // All sizes of a class have the same block.
            assert_eq!(class(layout(block.size())), Some((index, block)));
            last = index;
        }
    }

    #[test]
    fn blocks_are_used_again() {
        let cache = BlockCache::new();
        let layout = Layout::from_size_align(100_000, 16).unwrap();
        unsafe {
            let a = cache.alloc_zeroed(layout);
            a.write_bytes(7, layout.size());
            cache.dealloc(a, layout);
            let b = cache.alloc_zeroed(Layout::from_size_align(99_000, 16).unwrap());
            assert_eq!(a, b);
            let bytes = std::slice::from_raw_parts(b, 99_000);
            assert!(bytes.iter().all(|&v| v == 0));
            b.write_bytes(5, 99_000);
            let old = Layout::from_size_align(99_000, 16).unwrap();
            let c = cache.realloc(b, old, 300_000);
            assert!(std::slice::from_raw_parts(c, 99_000).iter().all(|&v| v == 5));
            System.dealloc(c, class(Layout::from_size_align(300_000, 16).unwrap()).unwrap().1);
            System.dealloc(cache.alloc(layout), class(layout).unwrap().1);
        }
    }
}
