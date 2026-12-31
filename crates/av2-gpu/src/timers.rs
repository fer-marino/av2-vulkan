//! For measurements only
use std::{cell::Cell, sync::OnceLock, time::Instant};
thread_local! { pub static HINT: Cell<i32> = const { Cell::new(-1) }; }
static START: OnceLock<Instant> = OnceLock::new();
pub fn now() -> f64 { START.get_or_init(Instant::now).elapsed().as_secs_f64() * 1e3 }
pub fn span(name: &str, start: f64) { eprintln!("T {} {name} {start:.2} {:.2}", HINT.get(), now()); }
