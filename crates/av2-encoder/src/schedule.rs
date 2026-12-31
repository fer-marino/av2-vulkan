//! Orders the pictures, and codes each as soon as the frames that it needs are done.
//!
//! The stream has the last picture of a group, then the other pictures of the group before it, and
//! so on. A frame needs only a part of those before it in the stream: the last picture of a group
//! needs the last one of the group before, and other pictures need the list of steps before theirs.
//! All frames after that are treated as unknown, even if they are done. So the stream does not
//! depend on how long each frame takes.

use crate::{
    Coded, Encoded, Error, Passes, Past, Place, Result, SLOTS, Settings, Task, denoise, importance,
    recon,
};
use av2_bitstream::FrameHeader;
use av2_dsp::plane::Plane;
use std::collections::{BTreeMap, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;

/// How many frames are coded at the same time. More take more memory, but the device and the
/// processors are busy with these.
const MAX_RUNNING: usize = 5;

/// Key frames get a finer quantizer if other frames follow, because these copy from them.
const KEY_FRAME_BOOST: i32 = 18;

/// By how much twice the weight lowers the quantizer index. The best quantizer is inverse to the
/// square root of the weight, and 24 more double it.
const WEIGHT_BOOST: f32 = 13.0;

/// How many levels of a group are filtered, and with how many pictures before and after
const FILTERED_LEVELS: usize = 2;
const FILTER_RANGE: usize = 4;
/// A key frame has only pictures after it.
const KEY_FILTER_RANGE: usize = 8;

/// A picture of a group in the order of coding
#[derive(Clone)]
pub struct Step {
    /// Position in the group, from 1
    pub offset: usize,
    /// How many pictures of the group enclose it
    pub level: usize,
    /// Whether others refer to it
    pub is_reference: bool,
}

/// The order in which a group of pictures is coded: the last one, and then the middle of each part.
/// Those in an inner list do not refer to each other.
fn coding_order(count: usize) -> Vec<Vec<Step>> {
    fn between(parts: &[(usize, usize)], level: usize, order: &mut Vec<Vec<Step>>) {
        let parts: Vec<_> = parts.iter().filter(|(first, last)| last - first > 1).collect();
        if parts.is_empty() {
            return;
        }
        let middle = |&&(first, last): &&(usize, usize)| Step {
            offset: (first + last) / 2,
            level,
            is_reference: last - first > 2,
        };
        order.push(parts.iter().map(middle).collect());
        let halves = parts.iter().flat_map(|(first, last)| {
            let middle = (first + last) / 2;
            [(*first, middle), (middle, *last)]
        });
        let halves: Vec<_> = halves.collect();
        // No others refer to frames in parts of two. Those in long parts are too good references for
        // each other.
        let longest = halves.iter().map(|(first, last)| last - first).max();
        let at_once = match longest {
            Some(..=2) => 4,
            Some(..=4) => 2,
            _ => 1,
        };
        for parts in halves.chunks(at_once) {
            between(parts, level + 1, order);
        }
    }
    let mut order = vec![vec![Step { offset: count, level: 0, is_reference: true }]];
    between(&[(0, count)], 1, &mut order);
    order
}

/// By how much the quantizer index of a picture is lower
fn boost(weights: &[f32], picture: usize) -> Option<i32> {
    weights.get(picture).map(|weight| (weight * WEIGHT_BOOST).round() as i32)
}

type Planes = [Plane; 3];

/// Pictures that are prepared together. Values are `None` if this failed.
struct Group {
    /// The picture before the group, and those of the group
    pictures: Vec<Arc<Planes>>,
    /// Whether the picture before the group is a key frame that belongs to it
    is_key: bool,
    /// The order hint of the picture before the group
    first: i32,
    steps: Vec<Vec<Step>>,
    settings: Settings,
    /// How much other pictures depend on each. Empty if this is not known
    weights: OnceLock<Option<Vec<f32>>>,
    /// The pictures as they are coded, some of them without noise
    sources: Vec<OnceLock<Option<Arc<Planes>>>>,
}

impl Group {
    /// Whether pictures are filtered, which others need
    fn has_filter(&self) -> bool {
        self.settings.group > 1 && self.pictures.len() > 1
    }

    /// Finds the weights and removes noise, in the order in which frames need it.
    fn prepare(&self, past: &Past) -> Result<()> {
        if !self.has_filter() {
            return Ok(());
        }
        av2_gpu::timers::HINT.set(1000 + self.first);
        let t = av2_gpu::timers::now();
        let (sequence, device) = (&past.sequence, past.device.as_deref());
        let q_index = self.settings.q_index;
        let header = FrameHeader::simple_key_frame(sequence, q_index)?;
        let step = recon::Quantizers::new(&header, q_index, recon::LAMBDA).step();
        let bit_depth = sequence.bit_depth.into();
        let pictures: Vec<&Planes> = self.pictures.iter().map(|picture| &**picture).collect();
        let luma: Vec<&Plane> = pictures.iter().map(|planes| &planes[0]).collect();
        let weights = importance::weights(&luma, &self.steps.concat(), bit_depth, step, device)?;
        let _ = self.weights.set(Some(weights));
        av2_gpu::timers::span("weights", t);
        let filtered = self.steps.iter().flatten().filter(|step| step.level < FILTERED_LEVELS);
        let offsets = self.is_key.then_some(0).into_iter().chain(filtered.map(|step| step.offset));
        for offset in offsets {
            let range = if offset == 0 { KEY_FILTER_RANGE } else { FILTER_RANGE };
            let clean = denoise::filter(&pictures, offset, range, bit_depth, step, device)?;
            let _ = self.sources[offset].set(Some(Arc::new(clean)));
            av2_gpu::timers::span("clean", t);
        }
        Ok(())
    }

    /// Lets nobody wait for what is not known by now. Without errors, only the pictures that are
    /// not filtered are left.
    fn end(&self, is_ok: bool) {
        let _ = self.weights.set(is_ok.then(Vec::new));
        for (source, picture) in self.sources.iter().zip(&self.pictures) {
            let _ = source.set(is_ok.then(|| picture.clone()));
        }
    }

    fn order_hint(&self, step: &Step) -> i32 {
        self.first + step.offset as i32
    }

    /// Waits until the picture is prepared.
    fn code(&self, step: &Step, past: &Past, place: &Place) -> Result<Coded> {
        let error = || Error::Unsupported("a group that is not prepared");
        let source = self.sources[step.offset].wait().as_ref().ok_or_else(error)?;
        let weights = self.weights.wait().as_ref().ok_or_else(error)?;
        let is_copied = step.offset == 0 && !self.has_filter() && self.settings.key_interval != 1;
        let other = if is_copied { KEY_FRAME_BOOST } else { 0 };
        let boost = boost(weights, step.offset).unwrap_or(other);
        let task = Task {
            source,
            fast: self.settings.fast,
            q_index: (self.settings.q_index - boost).max(1),
            order_hint: self.order_hint(step),
            is_reference: step.is_reference,
        };
        past.code(&task, place)
    }
}

/// A frame of the stream that is not done
struct Job {
    group: Arc<Group>,
    step: Step,
    place: Place,
    /// How many frames of the stream have to be done before
    known: usize,
    is_started: bool,
    coded: Option<Box<Coded>>,
}

/// What a thread has done. The errors of the outer results are panics.
enum Message {
    Prepared(std::thread::Result<Result<()>>),
    Coded(usize, std::thread::Result<Result<Box<Coded>>>),
}

/// The slots of the decoder in the order of the stream, whether frames are done or not
struct Slots {
    /// The order hint of each, or -1
    hints: [i32; SLOTS],
    /// Which frame of the stream wrote it
    writers: [usize; SLOTS],
    /// The first picture that is not shown
    next_shown: i32,
}

/// The frames of the stream
pub struct Schedule {
    /// With all frames that are done
    past: Arc<Past>,
    /// How it was after so many frames, as far as others need this
    snapshots: BTreeMap<usize, Arc<Past>>,
    /// How many frames are done
    done: usize,
    /// The frames after those
    jobs: VecDeque<Job>,
    /// How many frames the stream has up to the last picture of the last group
    last: usize,
    /// The last group, if the stream has only its last picture
    open: Option<Arc<Group>>,
    /// The order hint of the last picture
    last_hint: i32,
    slots: Slots,
    running: usize,
    has_failed: bool,
    messages: (Sender<Message>, Receiver<Message>),
    threads: Vec<JoinHandle<()>>,
}

impl Schedule {
    pub fn new(past: Past) -> Self {
        Self {
            past: Arc::new(past),
            snapshots: BTreeMap::new(),
            done: 0,
            jobs: VecDeque::new(),
            last: 0,
            open: None,
            last_hint: 0,
            slots: Slots { hints: [-1; SLOTS], writers: [0; SLOTS], next_shown: 0 },
            running: 0,
            has_failed: false,
            messages: channel(),
            threads: Vec::new(),
        }
    }

    pub fn use_device(&mut self, passes: Passes) {
        Arc::make_mut(&mut self.past).device = Some(Arc::new(passes));
    }

    /// Adds a group of pictures after the one that comes before it, which is a key frame that
    /// belongs to the group or the last picture of the group before.
    pub fn add(&mut self, settings: &Settings, pictures: Vec<Arc<Planes>>, is_key: bool) {
        let count = pictures.len() - 1;
        let first = if is_key { 0 } else { self.last_hint };
        let group = Arc::new(Group {
            is_key,
            first,
            steps: if count == 0 { Vec::new() } else { coding_order(count) },
            settings: *settings,
            weights: OnceLock::new(),
            sources: pictures.iter().map(|_| OnceLock::new()).collect(),
            pictures,
        });
        self.last_hint = first + count as i32;
        let (work, past) = (group.clone(), self.past.clone());
        self.spawn(move |sender| {
            let result = catch_unwind(AssertUnwindSafe(|| work.prepare(&past)));
            let is_ok = matches!(result, Ok(Ok(())));
            // This error comes before those of the frames that wait. Nobody listens after one.
            let _ = sender.send(Message::Prepared(result));
            work.end(is_ok);
        });
        if is_key {
            self.end_group();
            self.push(&group, &Step { offset: 0, level: 0, is_reference: true }, self.end());
            self.last = self.end();
        }
        if let Some([last]) = group.steps.first().map(|steps| &steps[..]) {
            let before = self.last;
            self.push(&group, last, before);
            let last = self.end();
            self.end_group();
            self.last = last;
            self.open = Some(group);
        }
    }

    /// Adds the other pictures of the last group.
    pub fn end_group(&mut self) {
        let Some(group) = self.open.take() else { return };
        let mut known = self.last;
        for steps in &group.steps[1..] {
            steps.iter().for_each(|step| self.push(&group, step, known));
            known = self.end();
        }
    }

    /// How many frames the stream has
    fn end(&self) -> usize {
        self.done + self.jobs.len()
    }

    fn push(&mut self, group: &Arc<Group>, step: &Step, known: usize) {
        let (index, order_hint) = (self.end(), group.order_hint(step));
        let slots = &mut self.slots;
        if order_hint == 0 {
            *slots = Slots { hints: [-1; SLOTS], writers: [0; SLOTS], next_shown: 0 };
        }
        // A new reference replaces an empty slot, or that of the first picture.
        let count = self.past.sequence.num_ref_frames.into();
        let slot = (0..count).min_by_key(|&i: &usize| slots.hints[i]).unwrap_or(0);
        let is_unknown = |&i: &usize| slots.hints[i] >= 0 && slots.writers[i] >= known;
        let unknown_slots = (0..SLOTS).filter(is_unknown).map(|i| 1 << i).sum();
        let place = Place { next_shown: slots.next_shown, slot, unknown_slots };
        if step.is_reference {
            (slots.hints[slot], slots.writers[slot]) = (order_hint, index);
        }
        // References are shown as soon as all pictures before them are.
        if order_hint == slots.next_shown {
            slots.next_shown += 1;
            while slots.hints.contains(&slots.next_shown) {
                slots.next_shown += 1;
            }
        }
        let (group, step) = (group.clone(), step.clone());
        self.jobs.push_back(Job { group, step, place, known, is_started: false, coded: None });
    }

    /// Codes frames until at most `limit` of them are left. Returns those that are done.
    pub fn advance(&mut self, limit: usize) -> Result<Vec<Encoded>> {
        if self.has_failed {
            return Err(Error::Unsupported("pictures after an error"));
        }
        let encoded = self.try_advance(limit);
        self.has_failed = encoded.is_err();
        encoded
    }

    fn try_advance(&mut self, limit: usize) -> Result<Vec<Encoded>> {
        let mut encoded = Vec::new();
        loop {
            self.start_jobs();
            let message = if self.jobs.len() > limit {
                self.messages.1.recv().ok()
            } else {
                self.messages.1.try_recv().ok()
            };
            let Some(message) = message else { return Ok(encoded) };
            match message {
                Message::Prepared(result) => result.unwrap_or_else(|panic| resume_unwind(panic))?,
                Message::Coded(index, result) => {
                    self.running -= 1;
                    let coded = result.unwrap_or_else(|panic| resume_unwind(panic))?;
                    self.jobs[index - self.done].coded = Some(coded);
                }
            }
            self.finish_jobs(&mut encoded)?;
        }
    }

    /// Starts the frames that have everything they need. The last pictures of groups come first,
    /// because most others wait for them.
    fn start_jobs(&mut self) {
        while self.running < MAX_RUNNING {
            let is_ready = |(_, job): &(usize, &Job)| !job.is_started && job.known <= self.done;
            let ready = self.jobs.iter().enumerate().filter(is_ready);
            let Some((index, _)) = ready.min_by_key(|(i, job)| (job.step.level, *i)) else {
                return;
            };
            let job = &mut self.jobs[index];
            let past =
                if job.known == self.done { &self.past } else { &self.snapshots[&job.known] };
            let (group, step, place) = (job.group.clone(), job.step.clone(), job.place);
            let (index, past) = (self.done + index, past.clone());
            job.is_started = true;
            self.running += 1;
            self.spawn(move |sender| {
                let result = catch_unwind(AssertUnwindSafe(|| {
                    group.code(&step, &past, &place).map(Box::new)
                }));
                let _ = sender.send(Message::Coded(index, result));
            });
        }
    }

    /// Gives the frames that are coded to the decoder, in the order of the stream.
    fn finish_jobs(&mut self, encoded: &mut Vec<Encoded>) -> Result<()> {
        while let Some(coded) = self.jobs.front_mut().and_then(|job| job.coded.take()) {
            if self.is_needed(self.done) {
                self.snapshots.insert(self.done, self.past.clone());
            }
            let Some(Job { group, step, place, .. }) = self.jobs.pop_front() else { break };
            let past = Arc::make_mut(&mut self.past);
            let order_hint = group.order_hint(&step);
            let t = av2_gpu::timers::now();
            encoded.push(past.finish_frame(order_hint, step.is_reference, &place, *coded)?);
            av2_gpu::timers::HINT.set(order_hint);
            av2_gpu::timers::span("finish", t);
            self.done += 1;
        }
        let mut snapshots = std::mem::take(&mut self.snapshots);
        snapshots.retain(|&known, _| self.is_needed(known));
        self.snapshots = snapshots;
        Ok(())
    }

    /// Whether frames start from the state after so many frames
    fn is_needed(&self, known: usize) -> bool {
        known == self.last || self.jobs.iter().any(|job| !job.is_started && job.known == known)
    }

    /// These threads are not those of rayon: one of them could wait for the device in the middle of
    /// the work of another that has it.
    fn spawn(&mut self, work: impl FnOnce(Sender<Message>) + Send + 'static) {
        self.threads.retain(|thread| !thread.is_finished());
        let sender = self.messages.0.clone();
        self.threads.push(std::thread::spawn(move || work(sender)));
    }
}

impl Drop for Schedule {
    /// Waits for the threads, which could use the device.
    fn drop(&mut self) {
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}
