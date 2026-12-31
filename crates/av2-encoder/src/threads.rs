//! Threads for the long work, apart from those of rayon that do the short steps between the work of
//! the device. A thread that waits for a pool gets its turn only after the tasks that the pool has
//! already begun, and the device would have nothing to do in the meantime.

use rayon::{Scope, ThreadPool};
use std::sync::LazyLock;

/// A pool with as many threads as that of rayon
pub struct Pool(LazyLock<Option<ThreadPool>>);

/// Pictures before they are coded. Only single loops run in it: a thread of a pool that waits can
/// begin any other task of it, and must finish that first.
pub static PREPARING: Pool = Pool::new();

/// The choices of the blocks
pub static ANALYSIS: Pool = Pool::new();

impl Pool {
    const fn new() -> Self {
        Self(LazyLock::new(|| {
            let count = rayon::current_num_threads();
            rayon::ThreadPoolBuilder::new().num_threads(count).build().ok()
        }))
    }

    /// Runs `work` in the pool, or on this thread if the system has no more threads.
    pub fn run<R: Send>(&self, work: impl FnOnce() -> R + Send) -> R {
        match &*self.0 {
            Some(pool) => pool.install(work),
            None => work(),
        }
    }

    /// Runs `work` on this thread, and the tasks that it spawns in the pool. Waits for these.
    pub fn scope<'s, R>(&self, work: impl FnOnce(&Scope<'s>) -> R) -> R {
        match &*self.0 {
            Some(pool) => pool.in_place_scope(work),
            None => rayon::in_place_scope(work),
        }
    }
}
