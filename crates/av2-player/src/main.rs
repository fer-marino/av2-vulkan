//! av2play: plays a length-delimited AV2 stream (`.obu` or `.ivf`) in a window.
//!
//!     av2play <input.obu|input.ivf> [--fps N] [--cpu] [--loop] [--uncapped] [--gpu <name>]
//!
//! Decodes on the GPU (Vulkan compute) when a device is available, sharing the
//! device with the presenter for zero-copy display, else falls back to the CPU.
//! Frame rate priority: `--fps` > IVF header > `ContentInterpretation` timing > 25 fps.
//! Controls: Space pauses/resumes, `.`/Right steps one frame while paused,
//! Left jumps to previous keyframe, Home jumps to start, R restarts,
//! S saves current frame as PPM, F/F11 toggles fullscreen, Q or Esc exits.

mod present;

use av2_bitstream::{ChromaFormat, Obu, ObuType, TimingInfo, extract_obu_bytes, leb128};
use av2_decoder::{Decoder as CpuDecoder, Frame};
use present::Presenter;
use std::collections::VecDeque;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Fullscreen, Window, WindowId};

#[cfg(feature = "gpu")]
use av2_gpu::{Context, Decoder as GpuDecoder};

#[derive(Clone)]
enum ShownFrame {
    Cpu(Arc<Frame>),
    #[cfg(feature = "gpu")]
    Gpu(Arc<av2_gpu::Picture>),
}

impl ShownFrame {
    fn width(&self) -> u32 {
        match self {
            Self::Cpu(frame) => frame.width,
            #[cfg(feature = "gpu")]
            Self::Gpu(picture) => picture.width,
        }
    }

    fn height(&self) -> u32 {
        match self {
            Self::Cpu(frame) => frame.height,
            #[cfg(feature = "gpu")]
            Self::Gpu(picture) => picture.height,
        }
    }

    fn timing(&self) -> Option<TimingInfo> {
        match self {
            Self::Cpu(frame) => frame.timing,
            #[cfg(feature = "gpu")]
            Self::Gpu(picture) => picture.timing,
        }
    }

    fn save_ppm(&self, path: &Path) -> Result<(), String> {
        #[cfg(feature = "gpu")]
        let gpu_planes;
        let (width, height, bit_depth, format, color, planes) = match self {
            Self::Cpu(f) => {
                let p = std::array::from_fn::<_, 3, _>(|i| {
                    f.planes.get(i).map_or((&[][..], 0), |p| (p.data.as_slice(), p.stride))
                });
                (f.width, f.height, f.bit_depth, f.chroma_format, f.color, p)
            }
            #[cfg(feature = "gpu")]
            Self::Gpu(p) => {
                gpu_planes = p.read().map_err(|e| e.to_string())?;
                let pl = std::array::from_fn::<_, 3, _>(|i| {
                    gpu_planes.get(i).map_or((&[][..], 0), |p| (p.data.as_slice(), p.stride))
                });
                (p.width, p.height, p.bit_depth, p.chroma_format, p.color, pl)
            }
        };
        let (w, h) = (width as usize, height as usize);
        let maxv = ((1u32 << bit_depth) - 1) as f64;
        let s = maxv / 255.0;
        let (ss_x, ss_y) = format.subsampling();
        let mc = color.matrix_coefficients;
        let full = color.full_range;
        let mut rgb = Vec::with_capacity(w * h * 3);
        let norm_y = |v: u16| {
            let v = f64::from(v);
            if full {
                (v / maxv).clamp(0.0, 1.0)
            } else {
                ((v - 16.0 * s) / (219.0 * s)).clamp(0.0, 1.0)
            }
        };
        let norm_c = |v: u16| {
            let scale = if full { maxv } else { 224.0 * s };
            ((f64::from(v) - 128.0 * s) / scale).clamp(-0.5, 0.5)
        };
        let at = |plane: usize, x: usize, y: usize| planes[plane].0[y * planes[plane].1 + x];
        for y in 0..h {
            for x in 0..w {
                let (r, g, b) = if mc == 0 {
                    let gy = norm_y(at(0, x, y));
                    if format == ChromaFormat::Monochrome {
                        (gy, gy, gy)
                    } else {
                        let gb = norm_y(at(1, x, y));
                        let gr = norm_y(at(2, x, y));
                        (gr, gy, gb)
                    }
                } else {
                    let yy = norm_y(at(0, x, y));
                    let (cb, cr) = if format == ChromaFormat::Monochrome {
                        (0.0, 0.0)
                    } else {
                        let (cx, cy) = (x >> ss_x, y >> ss_y);
                        (norm_c(at(1, cx, cy)), norm_c(at(2, cx, cy)))
                    };
                    if mc == 5 || mc == 6 {
                        (yy + 1.402 * cr, yy - 0.344136 * cb - 0.714136 * cr, yy + 1.772 * cb)
                    } else if mc == 9 || mc == 10 {
                        (yy + 1.4746 * cr, yy - 0.164553 * cb - 0.571353 * cr, yy + 1.8814 * cb)
                    } else {
                        (yy + 1.5748 * cr, yy - 0.1873 * cb - 0.4681 * cr, yy + 1.8556 * cb)
                    }
                };
                rgb.push((r.clamp(0.0, 1.0) * 255.0).round() as u8);
                rgb.push((g.clamp(0.0, 1.0) * 255.0).round() as u8);
                rgb.push((b.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
        }
        let mut file = std::fs::File::create(path).map_err(|e| e.to_string())?;
        writeln!(file, "P6\n{w} {h}\n255").map_err(|e| e.to_string())?;
        file.write_all(&rgb).map_err(|e| e.to_string())?;
        Ok(())
    }
}

enum Dec {
    Cpu(Box<CpuDecoder>),
    #[cfg(feature = "gpu")]
    Gpu(Option<Box<GpuDecoder>>),
}

impl Dec {
    #[cfg(feature = "gpu")]
    fn open(
        use_gpu: bool,
        gpu_name: Option<String>,
    ) -> Result<(Self, Option<Arc<Context>>, &'static str), String> {
        if use_gpu {
            let instance_exts = Presenter::instance_extensions();
            let device_exts = Presenter::device_extensions();
            if let Ok(context) = Context::with_present(gpu_name, &instance_exts, device_exts)
                && let Ok(decoder) = GpuDecoder::new(&context)
            {
                return Ok((Self::Gpu(Some(Box::new(decoder))), Some(context), "GPU"));
            }
        }
        Ok((Self::Cpu(Box::default()), None, "CPU"))
    }

    #[cfg(not(feature = "gpu"))]
    fn open(_use_gpu: bool, _gpu_name: Option<String>) -> Result<(Self, &'static str), String> {
        Ok((Self::Cpu(Box::default()), "CPU"))
    }

    fn feed(&mut self, obu: &Obu, shown: &mut VecDeque<ShownFrame>) -> Result<(), String> {
        match self {
            Self::Cpu(decoder) => {
                shown.extend(
                    decoder
                        .decode(obu)
                        .map_err(|e| e.to_string())?
                        .into_iter()
                        .map(ShownFrame::Cpu),
                );
            }
            #[cfg(feature = "gpu")]
            Self::Gpu(slot) => {
                let decoder = slot.as_mut().ok_or("decoder was flushed")?;
                shown.extend(
                    decoder
                        .decode(obu)
                        .map_err(|e| e.to_string())?
                        .into_iter()
                        .map(ShownFrame::Gpu),
                );
            }
        }
        Ok(())
    }

    fn finish(&mut self, shown: &mut VecDeque<ShownFrame>) -> Result<(), String> {
        match self {
            Self::Cpu(decoder) => {
                shown.extend(
                    decoder.finish().map_err(|e| e.to_string())?.into_iter().map(ShownFrame::Cpu),
                );
            }
            #[cfg(feature = "gpu")]
            Self::Gpu(slot) => {
                if let Some(decoder) = slot.take() {
                    shown.extend(
                        decoder
                            .finish()
                            .map_err(|e| e.to_string())?
                            .into_iter()
                            .map(ShownFrame::Gpu),
                    );
                }
            }
        }
        Ok(())
    }
}

struct App {
    input_label: String,
    backend: &'static str,
    data: Vec<u8>,
    /// Byte ranges of the length-delimited OBUs: (after the size, end, type).
    obus: Vec<(usize, usize, ObuType)>,
    /// Indices into `obus` of keyframe OBUs.
    keyframes: Vec<usize>,
    current_kf: usize,
    index: usize,
    frame_number: u64,
    decoder: Dec,
    #[cfg(feature = "gpu")]
    gpu_context: Option<Arc<Context>>,
    shown: VecDeque<ShownFrame>,
    last_frame: Option<ShownFrame>,
    eos: bool,
    looping: bool,
    uncapped: bool,
    paused: bool,
    step_once: bool,
    fps_locked: bool,
    // Drop presenter (and its VkSurfaceKHR) before the window.
    presenter: Option<Presenter>,
    window: Option<Arc<Window>>,
    next_frame: Instant,
    frame_duration: Duration,
    sized: bool,
    frame_size: Option<(u32, u32)>,
    fps_window_start: Instant,
    fps_window_frames: u32,
    measured_fps: Option<f64>,
}

impl App {
    fn update_title(&self) {
        let Some(window) = &self.window else { return };
        let mut title = format!("av2play — {} [{}]", self.input_label, self.backend);
        if let Some((w, h)) = self.frame_size {
            title.push_str(&format!(" {w}x{h}"));
        }
        if let Some(fps) = self.measured_fps {
            title.push_str(&format!(" — {fps:.1} fps"));
        }
        if self.uncapped {
            title.push_str(" [UNCAPPED]");
        }
        if self.paused {
            title.push_str(" [PAUSED]");
        }
        window.set_title(&title);
    }

    fn reset_decoder(&mut self) -> Result<(), String> {
        #[cfg(feature = "gpu")]
        if let Some(context) = &self.gpu_context {
            let decoder = GpuDecoder::new(context).map_err(|e| e.to_string())?;
            self.decoder = Dec::Gpu(Some(Box::new(decoder)));
            return Ok(());
        }
        self.decoder = Dec::Cpu(Box::default());
        Ok(())
    }

    fn restart_stream(&mut self) -> Result<(), String> {
        self.seek_to_keyframe(0)
    }

    fn seek_to_keyframe(&mut self, kf_idx: usize) -> Result<(), String> {
        self.eos = false;
        self.shown.clear();
        self.last_frame = None;
        self.frame_number = 0;
        let now = Instant::now();
        self.next_frame = now;
        self.fps_window_start = now;
        self.fps_window_frames = 0;
        self.reset_decoder()?;

        if kf_idx == 0 || self.keyframes.is_empty() {
            self.index = 0;
            self.current_kf = 0;
            return Ok(());
        }
        let kf_idx = kf_idx.min(self.keyframes.len() - 1);
        let target = self.keyframes[kf_idx];
        // Replay preceding non-VCL header OBUs so sequence/color/grain/MFH state matches.
        for &(start, end, ty) in &self.obus[..target] {
            if matches!(
                ty,
                ObuType::SequenceHeader
                    | ObuType::ContentInterpretation
                    | ObuType::FilmGrain
                    | ObuType::MultiFrameHeader
            ) {
                let obu = Obu::parse(&self.data[start..end]).map_err(|e| e.to_string())?;
                self.decoder.feed(&obu, &mut self.shown)?;
            }
        }
        self.index = target;
        self.current_kf = kf_idx;
        Ok(())
    }

    fn redraw_last(&mut self) -> Result<(), String> {
        let (Some(frame), Some(presenter), Some(window)) =
            (&self.last_frame, &mut self.presenter, &self.window)
        else {
            return Ok(());
        };
        match frame {
            ShownFrame::Cpu(frame) => presenter.show(frame, window),
            #[cfg(feature = "gpu")]
            ShownFrame::Gpu(picture) => presenter.show_gpu(picture, window),
        }
    }

    /// Decodes until a picture is ready to show or the stream ends.
    fn pump(&mut self) -> Result<(), String> {
        while self.shown.is_empty() && !self.eos {
            if self.index >= self.obus.len() {
                self.eos = true;
                self.decoder.finish(&mut self.shown)?;
                break;
            }
            let pos = self.index;
            let (start, end, _) = self.obus[pos];
            self.index += 1;
            if let Ok(kf) = self.keyframes.binary_search(&pos) {
                self.current_kf = kf;
            }
            let obu = Obu::parse(&self.data[start..end]).map_err(|e| e.to_string())?;
            self.decoder.feed(&obu, &mut self.shown)?;
        }
        Ok(())
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        event_loop.set_control_flow(if self.uncapped {
            ControlFlow::Poll
        } else {
            ControlFlow::WaitUntil(self.next_frame)
        });
        let window = event_loop
            .create_window(Window::default_attributes().with_title("av2play"))
            .expect("create window");
        let window = Arc::new(window);
        // A local, so that what it holds is dropped before the window in every edition.
        #[cfg(feature = "gpu")]
        let presenter = if let Some(context) = &self.gpu_context {
            match Presenter::with_context(&window, context.clone(), self.uncapped) {
                Ok(presenter) => Ok(presenter),
                Err(e) => {
                    eprintln!("av2play: shared GPU present unavailable ({e}), falling back to CPU");
                    self.decoder = Dec::Cpu(Box::default());
                    self.gpu_context = None;
                    self.backend = "CPU";
                    Presenter::new(&window, self.uncapped)
                }
            }
        } else {
            Presenter::new(&window, self.uncapped)
        };
        #[cfg(not(feature = "gpu"))]
        let presenter = Presenter::new(&window, self.uncapped);
        match presenter {
            Ok(presenter) => {
                self.presenter = Some(presenter);
                self.window = Some(window);
                self.update_title();
            }
            Err(e) => {
                eprintln!("av2play: no presentable Vulkan device: {e}");
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(_) | WindowEvent::RedrawRequested => {
                if let Err(e) = self.redraw_last() {
                    eprintln!("av2play: redraw: {e}");
                    event_loop.exit();
                }
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                match &event.logical_key {
                    Key::Named(NamedKey::Space) => {
                        self.paused = !self.paused;
                        if self.paused {
                            self.step_once = false;
                            event_loop.set_control_flow(ControlFlow::Wait);
                        } else {
                            let now = Instant::now();
                            self.next_frame = now;
                            self.fps_window_start = now;
                            self.fps_window_frames = 0;
                            event_loop.set_control_flow(if self.uncapped {
                                ControlFlow::Poll
                            } else {
                                ControlFlow::WaitUntil(self.next_frame)
                            });
                        }
                        self.update_title();
                    }
                    Key::Named(NamedKey::ArrowRight) if self.paused => {
                        self.step_once = true;
                        event_loop.set_control_flow(ControlFlow::Poll);
                    }
                    Key::Character(s) if s == "." && self.paused => {
                        self.step_once = true;
                        event_loop.set_control_flow(ControlFlow::Poll);
                    }
                    Key::Named(NamedKey::ArrowLeft) => {
                        let target = self.current_kf.saturating_sub(1);
                        if let Err(e) = self.seek_to_keyframe(target) {
                            eprintln!("av2play: seek: {e}");
                            event_loop.exit();
                            return;
                        }
                        if self.paused {
                            self.step_once = true;
                        }
                        event_loop.set_control_flow(ControlFlow::Poll);
                        self.update_title();
                    }
                    Key::Named(NamedKey::Home) => {
                        if let Err(e) = self.restart_stream() {
                            eprintln!("av2play: restart: {e}");
                            event_loop.exit();
                            return;
                        }
                        if self.paused {
                            self.step_once = true;
                        }
                        event_loop.set_control_flow(ControlFlow::Poll);
                        self.update_title();
                    }
                    Key::Character(s) if s.eq_ignore_ascii_case("r") => {
                        if let Err(e) = self.restart_stream() {
                            eprintln!("av2play: restart: {e}");
                            event_loop.exit();
                            return;
                        }
                        if self.paused {
                            self.step_once = true;
                        }
                        event_loop.set_control_flow(ControlFlow::Poll);
                        self.update_title();
                    }
                    Key::Character(s) if s.eq_ignore_ascii_case("s") => {
                        if let Some(frame) = &self.last_frame {
                            let name = format!("av2play_frame_{:06}.ppm", self.frame_number);
                            match frame.save_ppm(Path::new(&name)) {
                                Ok(()) => eprintln!("av2play: saved {name}"),
                                Err(e) => eprintln!("av2play: failed to save {name}: {e}"),
                            }
                        }
                    }
                    Key::Named(NamedKey::F11) => {
                        if let Some(window) = &self.window {
                            let next = if window.fullscreen().is_some() {
                                None
                            } else {
                                Some(Fullscreen::Borderless(None))
                            };
                            window.set_fullscreen(next);
                        }
                    }
                    Key::Character(s) if s.eq_ignore_ascii_case("f") => {
                        if let Some(window) = &self.window {
                            let next = if window.fullscreen().is_some() {
                                None
                            } else {
                                Some(Fullscreen::Borderless(None))
                            };
                            window.set_fullscreen(next);
                        }
                    }
                    Key::Named(NamedKey::Escape) => event_loop.exit(),
                    Key::Character(s) if s.eq_ignore_ascii_case("q") => event_loop.exit(),
                    _ => {}
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let stepping = self.step_once;
        if self.paused && !stepping {
            event_loop.set_control_flow(ControlFlow::Wait);
            return;
        }
        let now = Instant::now();
        if !self.uncapped && !stepping && now < self.next_frame {
            event_loop.set_control_flow(ControlFlow::WaitUntil(self.next_frame));
            return;
        }
        self.step_once = false;
        if let Err(e) = self.pump() {
            eprintln!("av2play: decode: {e}");
            event_loop.exit();
            return;
        }
        if self.shown.is_empty()
            && self.looping
            && let Err(e) = self.restart_stream().and_then(|()| self.pump())
        {
            eprintln!("av2play: loop restart: {e}");
            event_loop.exit();
            return;
        }
        let Some(frame) = self.shown.pop_front() else {
            // The stream is over.
            event_loop.exit();
            return;
        };
        if !self.fps_locked {
            self.fps_locked = true;
            if let Some(fps) = frame.timing().and_then(|t| t.fps())
                && fps > 0.0
                && fps.is_finite()
            {
                self.frame_duration = Duration::from_secs_f64(1.0 / fps);
            }
        }
        let dims = (frame.width(), frame.height());
        if self.frame_size != Some(dims) {
            self.frame_size = Some(dims);
            self.update_title();
        }
        if !self.sized {
            self.sized = true;
            if let Some(window) = &self.window {
                let _ = window.request_inner_size(winit::dpi::PhysicalSize::new(dims.0, dims.1));
            }
        }
        if let (Some(presenter), Some(window)) = (&mut self.presenter, &self.window) {
            let result = match &frame {
                ShownFrame::Cpu(frame) => presenter.show(frame, window),
                #[cfg(feature = "gpu")]
                ShownFrame::Gpu(picture) => presenter.show_gpu(picture, window),
            };
            if let Err(e) = result {
                eprintln!("av2play: present: {e}");
                event_loop.exit();
                return;
            }
        }
        self.last_frame = Some(frame);
        self.frame_number += 1;
        self.fps_window_frames += 1;
        let elapsed = self.fps_window_start.elapsed();
        if elapsed >= Duration::from_secs(1) {
            self.measured_fps = Some(f64::from(self.fps_window_frames) / elapsed.as_secs_f64());
            self.fps_window_start = Instant::now();
            self.fps_window_frames = 0;
            self.update_title();
        }
        if self.paused {
            event_loop.set_control_flow(ControlFlow::Wait);
        } else if self.uncapped {
            event_loop.set_control_flow(ControlFlow::Poll);
        } else {
            self.next_frame = now + self.frame_duration;
            event_loop.set_control_flow(ControlFlow::WaitUntil(self.next_frame));
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut input = None;
    let mut fps_override: Option<f64> = None;
    let mut cpu = false;
    let mut looping = false;
    let mut uncapped = false;
    let mut gpu_name: Option<String> = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--fps" => fps_override = Some(args.next().ok_or("--fps needs a value")?.parse()?),
            "--cpu" => cpu = true,
            "--loop" => looping = true,
            "--uncapped" => uncapped = true,
            "--gpu" => gpu_name = Some(args.next().ok_or("--gpu needs a device name filter")?),
            _ if input.is_none() => input = Some(arg),
            _ => return Err(format!("unexpected argument: {arg}").into()),
        }
    }
    if let Some(fps) = fps_override
        && !(fps > 0.0 && fps.is_finite())
    {
        return Err(format!("invalid --fps value: {fps}").into());
    }
    let input = input.ok_or(
        "usage: av2play <input.obu|input.ivf> [--fps N] [--cpu] [--loop] [--uncapped] [--gpu <name>]\n\
                             sample clips: clips/tears1080.obu, clips/tears4k.obu",
    )?;
    let input_label =
        Path::new(&input).file_name().map_or_else(|| input.clone(), |n| n.to_string_lossy().into());
    let file_bytes = std::fs::read(&input).map_err(|e| format!("cannot read {input}: {e}"))?;
    let (ivf_header, obu_cow) = extract_obu_bytes(&file_bytes)?;
    let data = obu_cow.into_owned();
    let ivf_fps = ivf_header.and_then(|h| h.fps());
    let fps_locked = fps_override.is_some() || ivf_fps.is_some();
    let fps = fps_override.or(ivf_fps).unwrap_or(25.0);

    // Split the stream into OBU byte ranges and index keyframes for seeking.
    let mut obus = Vec::new();
    let mut keyframes = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        let (len, used) = leb128(&data[pos..])?;
        let Ok(len) = usize::try_from(len) else { break };
        let Some(start) = pos.checked_add(used) else { break };
        let Some(end) = start.checked_add(len) else { break };
        if end > data.len() {
            break;
        }
        let obu = Obu::parse(&data[start..end])?;
        let ty = obu.header.obu_type;
        if matches!(ty, ObuType::ClosedLoopKey | ObuType::OpenLoopKey) {
            keyframes.push(obus.len());
        }
        obus.push((start, end, ty));
        pos = end;
    }

    #[cfg(feature = "gpu")]
    let (decoder, gpu_context, backend) = Dec::open(!cpu, gpu_name)?;
    #[cfg(not(feature = "gpu"))]
    let (decoder, backend) = Dec::open(!cpu, gpu_name)?;
    if uncapped {
        eprintln!("av2play: decoding {input} on the {backend} (uncapped)");
    } else {
        eprintln!("av2play: decoding {input} on the {backend} at {fps} fps");
    }
    let now = Instant::now();
    let mut app = App {
        input_label,
        backend,
        data,
        obus,
        keyframes,
        current_kf: 0,
        index: 0,
        frame_number: 0,
        decoder,
        #[cfg(feature = "gpu")]
        gpu_context,
        shown: VecDeque::new(),
        last_frame: None,
        eos: false,
        looping,
        uncapped,
        paused: false,
        step_once: false,
        fps_locked,
        window: None,
        presenter: None,
        next_frame: now,
        frame_duration: Duration::from_secs_f64(1.0 / fps),
        sized: false,
        frame_size: None,
        fps_window_start: now,
        fps_window_frames: 0,
        measured_fps: None,
    };
    let event_loop = EventLoop::new()?;
    event_loop.run_app(&mut app)?;
    Ok(())
}
