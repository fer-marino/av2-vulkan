//! Temporary: records what each step waited for, for `AV2_PROBE`.
use crate::context::{Context, Point};
use std::{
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
