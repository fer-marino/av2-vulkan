//! Threads for the long work, apart from those of rayon that do the short steps between the work of
//! the device. A thread that waits for a pool gets its turn only after the tasks that the pool has
//! already begun, and the device would have nothing to do in the meantime.

use rayon::ThreadPool;
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard};

/// A pool with as many threads as that of rayon
pub struct Pool(LazyLock<Option<ThreadPool>>);

/// Pictures before they are coded. Only single loops run in it: a thread of a pool that waits can
/// begin any other task of it, and must finish that first.
pub static PREPARING: Pool = Pool::new();

/// The choices of the blocks
static ANALYSIS: Pool = Pool::new();
/// The same for frames that most others wait for
static URGENT_ANALYSIS: Pool = Pool::new();

/// How many threads choose blocks: for urgent frames, with those that will soon, and for others
static BUSY: Mutex<[usize; 2]> = Mutex::new([0; 2]);
static LESS_BUSY: Condvar = Condvar::new();

/// Whether most other frames wait for this one. The threads for others make room for its tasks.
#[derive(Clone, Copy, PartialEq)]
pub enum Urgency {
    Urgent,
    Usual,
}

/// A task that counts in [`BUSY`] as long as this exists
pub struct Turn(Urgency);

impl Urgency {
    /// Runs `work` in the pool for this.
    pub fn run<R: Send>(self, work: impl FnOnce() -> R + Send) -> R {
        match self {
            Self::Urgent => URGENT_ANALYSIS.run(work),
            Self::Usual => ANALYSIS.run(work),
        }
    }

    /// Announces a task. The result is for [`Turn::start`].
    pub fn announce(self) -> Option<Turn> {
        (self == Self::Urgent).then(|| {
            busy()[0] += 1;
            Turn(self)
        })
    }
}

impl Turn {
    /// Waits until there is a thread for a task that is not urgent. `announced` is from
    /// [`Urgency::announce`].
    pub fn start(announced: Option<Self>) -> Self {
        announced.unwrap_or_else(|| {
            let most = rayon::current_num_threads();
            let is_full = |[urgent, usual]: &mut [usize; 2]| *usual > 0 && *urgent + *usual >= most;
            let busy = LESS_BUSY.wait_while(busy(), is_full);
            busy.unwrap_or_else(|error| error.into_inner())[1] += 1;
            Self(Urgency::Usual)
        })
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        busy()[usize::from(self.0 == Urgency::Usual)] -= 1;
        LESS_BUSY.notify_one();
    }
}

fn busy() -> MutexGuard<'static, [usize; 2]> {
    BUSY.lock().unwrap_or_else(|error| error.into_inner())
}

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
}
