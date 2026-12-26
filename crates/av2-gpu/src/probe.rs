//! Temporary: records what each step waited for, for `AV2_PROBE`.
use crate::context::{Context, Point};
use ash::vk;
use std::{
    cell::RefCell,
    fmt::Write,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, LazyLock, Mutex,
    },
    time::Instant,
};

static PATH: LazyLock<Option<std::ffi::OsString>> = LazyLock::new(|| std::env::var_os("AV2_PROBE"));
static START: LazyLock<Instant> = LazyLock::new(Instant::now);
static LINES: Mutex<String> = Mutex::new(String::new());
static STOP: AtomicBool = AtomicBool::new(false);

pub fn is_on() -> bool {
    PATH.is_some()
}

pub fn ms(at: Instant) -> f64 {
    at.saturating_duration_since(*START).as_secs_f64() * 1e3
}

pub fn now() -> f64 {
    ms(Instant::now())
}

pub fn log(line: std::fmt::Arguments) {
    if is_on() {
        let _ = writeln!(LINES.lock().unwrap(), "{line}");
    }
}

pub fn points(points: &[Point]) -> String {
    let all: Vec<_> = points.iter().map(|p| format!("{}:{}", p.queue, p.number)).collect();
    if all.is_empty() {
        "-".into()
    } else {
        all.join(",")
    }
}

/// Records when the submissions of each queue are complete.
pub fn watch(context: &Arc<Context>) {
    if !is_on() {
        return;
    }
    let _ = now();
    for queue in 0..context.queue_count() {
        let context = context.clone();
        std::thread::spawn(move || {
            let mut number = 1;
            while !STOP.load(Ordering::Relaxed) {
                if let Ok(Some(done)) = context.wait_some(Point { queue, number }) {
                    let at = now();
                    for number in number..=done {
                        log(format_args!("C {queue} {number} {at:.3}"));
                    }
                    number = done + 1;
                }
            }
        });
    }
}

pub fn finish() {
    if let Some(path) = &*PATH {
        STOP.store(true, Ordering::Relaxed);
        std::thread::sleep(std::time::Duration::from_millis(100));
        std::fs::write(path, &*LINES.lock().unwrap()).unwrap();
    }
}

/// Queries for each submission.
const MARKS: u32 = 16;
const SUBMISSIONS: u32 = 64;

struct Current {
    device: ash::Device,
    commands: vk::CommandBuffer,
    pool: vk::QueryPool,
    first: u32,
    labels: Vec<&'static str>,
}

thread_local!(static CURRENT: RefCell<Option<Current>> = const { RefCell::new(None) });

/// Records when the device finished everything before this, in the submission that this thread
/// records.
pub fn mark(label: &'static str) {
    CURRENT.with_borrow_mut(|current| {
        let Some(current) = current else { return };
        let index = current.labels.len() as u32;
        if index < MARKS {
            let stage = vk::PipelineStageFlags2::ALL_COMMANDS;
            let (pool, query) = (current.pool, current.first + index);
            unsafe { current.device.cmd_write_timestamp2(current.commands, stage, pool, query) };
            current.labels.push(label);
        }
    });
}

/// The times on the device of the steps of submissions.
#[derive(Default)]
pub struct Marks {
    pool: vk::QueryPool,
    submissions: Vec<(usize, u64, Vec<&'static str>)>,
}

impl Marks {
    pub fn create(&mut self, device: &ash::Device) -> Result<(), vk::Result> {
        if is_on() {
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(MARKS * SUBMISSIONS);
            self.pool = unsafe { device.create_query_pool(&info, None)? };
        }
        Ok(())
    }

    pub fn begin(&self, device: &ash::Device, commands: vk::CommandBuffer) {
        let number = self.submissions.len() as u32;
        if self.pool != vk::QueryPool::null() && number < SUBMISSIONS {
            let (device, pool, first) = (device.clone(), self.pool, number * MARKS);
            unsafe { device.cmd_reset_query_pool(commands, pool, first, MARKS) };
            let current = Current { device, commands, pool, first, labels: Vec::new() };
            CURRENT.set(Some(current));
            mark("begin");
        }
    }

    pub fn end() -> Vec<&'static str> {
        mark("end");
        CURRENT.take().map(|current| current.labels).unwrap_or_default()
    }

    pub fn submitted(&mut self, queue: usize, number: u64, labels: Vec<&'static str>) {
        if !labels.is_empty() {
            self.submissions.push((queue, number, labels));
        }
    }

    /// Everything must be complete.
    pub fn collect(&mut self, device: &ash::Device, period: f32) {
        for (i, (queue, number, labels)) in self.submissions.drain(..).enumerate() {
            let mut ticks = vec![0u64; labels.len()];
            let (first, flags) = (i as u32 * MARKS, vk::QueryResultFlags::TYPE_64);
            let result =
                unsafe { device.get_query_pool_results(self.pool, first, &mut ticks[..], flags) };
            if result.is_ok() {
                let mut line = format!("G {queue} {number}");
                for (label, tick) in labels.iter().zip(ticks) {
                    let _ = write!(line, " {label}:{:.4}", tick as f64 * f64::from(period) / 1e6);
                }
                log(format_args!("{line}"));
            }
        }
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        unsafe { device.destroy_query_pool(self.pool, None) };
    }
}
