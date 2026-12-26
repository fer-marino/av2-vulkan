//! Records when the steps of each frame ended, for `AV2_TRACE`.
use std::{
    sync::Mutex,
    time::{Duration, Instant},
};

const HEADER: &str = "Times in ms. Frames, by display order: start, symbols, prepared, slot, \
    submitted (waited for motion, references).\nSlices of refined motion vectors, by display \
    order and number: derived, submitted, complete on the device, stored\n";

pub(crate) struct Trace {
    path: std::ffi::OsString,
    start: Instant,
    lines: Mutex<String>,
}

impl Trace {
    pub fn new() -> Option<Self> {
        let path = std::env::var_os("AV2_TRACE")?;
        Some(Self { path, start: Instant::now(), lines: Mutex::new(HEADER.into()) })
    }

    fn add(&self, name: std::fmt::Arguments, steps: &[Instant], waits: std::fmt::Arguments) {
        let ms = |step: &Instant| format!("{:.2}", (*step - self.start).as_secs_f64() * 1e3);
        let steps: Vec<_> = steps.iter().map(ms).collect();
        let line = format!("{name}: {}{waits}\n", steps.join(" "));
        *self.lines.lock().unwrap_or_else(|e| e.into_inner()) += &line;
    }

    pub fn add_frame(&self, order: i32, steps: [Instant; 5], waits: [Duration; 2]) {
        let [motion, references] = waits.map(|wait| wait.as_secs_f64() * 1e3);
        self.add(format_args!("{order}"), &steps, format_args!(" ({motion:.2} {references:.2})"));
    }

    pub fn add_slice(&self, order: i32, slice: usize, steps: [Instant; 4]) {
        self.add(format_args!("  {order}/{slice}"), &steps, format_args!(""));
    }
}

impl Drop for Trace {
    fn drop(&mut self) {
        crate::probe::finish();
        let lines = self.lines.get_mut().unwrap_or_else(|e| e.into_inner());
        if let Err(error) = std::fs::write(&self.path, &*lines) {
            eprintln!("cannot write the trace: {error}");
        }
    }
}
