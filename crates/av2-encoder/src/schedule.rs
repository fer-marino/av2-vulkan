//! Orders the pictures, and codes each as soon as the frames that it needs are done.
//!
//! The stream has the last picture of a group, then the other pictures of the group before it, and
//! so on. A frame can only refer to a part of those before it in the stream: the last picture of a
//! group not to the other pictures of the group before, and those only to the steps before theirs
//! and not to later groups. All other frames are treated as unknown, even if they are done. So the
//! stream does not depend on how long each frame takes.

use crate::{
    Change, Encoded, Error, Original, Passes, Past, Place, Result, SLOTS, Settings, Task, denoise,
    importance, recon,
};
use av2_bitstream::FrameHeader;
use av2_gpu::{Context, DenoisePass, PlanPass, TrialPass};
use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;

/// How many frames are coded at the same time. More take more memory, but the device and the
/// processors are busy with these.
const MAX_RUNNING: usize = 5;

/// How many references pictures inside of a group have. They wait for all of these.
const INNER_REFERENCES: usize = 4;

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
        // No others refer to frames in parts of two. Longer parts are good references for each other,
        // but groups of 16 need these at the same time to keep a device busy.
        let longest = halves.iter().map(|(first, last)| last - first).max();
        let at_once = match longest {
            Some(..=2) => 4,
            _ => 2,
        };
        for parts in halves.chunks(at_once) {
            between(parts, level + 1, order);
        }
    }
    let mut order = vec![vec![Step { offset: count, level: 0, is_reference: true }]];
    between(&[(0, count)], 1, &mut order);
    order
}

/// By how many frames the order of the stream can be behind that of the pictures, for groups of a
/// size: a picture is at most this number of places later in the stream.
pub fn reorder_delay(group: usize) -> usize {
    let delay = |count: usize| {
        let order = coding_order(count);
        let inner = order[1..].iter().flatten().enumerate();
        // The picture before the group and the last ones of this group and of the next one are first.
        inner.map(|(i, step)| (i + 3).saturating_sub(step.offset)).max().unwrap_or(0)
    };
    (1..=group).map(delay).max().unwrap_or(0)
}

/// By how much the quantizer index of a picture is lower
fn boost(weights: &[f32], picture: usize) -> Option<i32> {
    weights.get(picture).map(|weight| (weight * crate::plan::knob("WB", WEIGHT_BOOST)).round() as i32)
}

/// Pictures that are prepared together. Values are `None` if this failed.
struct Group {
    /// The picture before the group, and those of the group
    pictures: Vec<Arc<Original>>,
    /// Whether the picture before the group is a key frame that belongs to it
    is_key: bool,
    /// The order hint of the picture before the group
    first: i32,
    steps: Vec<Vec<Step>>,
    settings: Settings,
    /// How much other pictures depend on each. Empty if this is not known
    weights: OnceLock<Option<Vec<f32>>>,
    /// The pictures as they are coded, some of them without noise
    sources: Vec<OnceLock<Option<Arc<Original>>>>,
    /// Set when nothing is left to prepare
    is_prepared: Arc<OnceLock<()>>,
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
        let (sequence, device) = (&past.sequence, past.device.as_deref());
        let q_index = self.settings.q_index;
        let header = FrameHeader::simple_key_frame(sequence, q_index)?;
        let step = recon::Quantizers::new(&header, q_index, recon::LAMBDA).step();
        let bit_depth = sequence.bit_depth.into();
        let pictures: Vec<&Original> = self.pictures.iter().map(|picture| &**picture).collect();
        let (steps, visible) = (self.steps.concat(), crate::visible(sequence, &pictures[0][0]));
        let weights = importance::weights(&pictures, &steps, bit_depth, step, visible, device)?;
        let _ = self.weights.set(Some(weights));
        let filtered = self.steps.iter().flatten().filter(|step| step.level < FILTERED_LEVELS);
        let offsets = self.is_key.then_some(0).into_iter().chain(filtered.map(|step| step.offset));
        for offset in offsets {
            let range = if offset == 0 { KEY_FILTER_RANGE } else { FILTER_RANGE };
            let clean = denoise::filter(&pictures, offset, range, bit_depth, step, device)?;
            let _ = self.sources[offset].set(Some(Arc::new(clean.into())));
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
        let _ = self.is_prepared.set(());
    }

    fn order_hint(&self, step: &Step) -> i32 {
        self.first + step.offset as i32
    }

    /// Codes a picture as soon as it is prepared. `past` then has it too.
    fn code(&self, step: &Step, past: &mut Past, place: &Place) -> Result<Finished> {
        let error = || Error::Unsupported("a group that is not prepared");
        let source = self.sources[step.offset].wait().as_ref().ok_or_else(error)?;
        let weights = self.weights.wait().as_ref().ok_or_else(error)?;
        let is_copied = step.offset == 0 && !self.has_filter() && self.settings.key_interval != 1;
        let other = if is_copied { KEY_FRAME_BOOST } else { 0 };
        let boost = boost(weights, step.offset).unwrap_or(other);
        let less = ["L0", "L1", "L2", "L3", "L4"].get(step.level).filter(|_| self.order_hint(step) > 0);
        let less = less.map_or(0.0, |name| crate::plan::knob(name, if step.level == 0 { 0.0 } else { 10.0 }));
        let boost = boost - less as i32;
        let task = Task {
            source,
            fast: self.settings.fast,
            q_index: (self.settings.q_index - boost).max(1),
            order_hint: self.order_hint(step),
            is_reference: step.is_reference,
            level: step.level,
        };
        let coded = past.code(&task, place)?;
        let encoded = past.finish_frame(task.order_hint, task.is_reference, place, coded)?;
        let change = past.slots[place.slot]
            .clone()
            .filter(|_| step.is_reference)
            .and_then(|slot| Some(Change { stored: past.decoder.slot(place.slot)?, slot }));
        eprintln!("F {} {} {} {}", task.order_hint, task.level, task.q_index, encoded.data.len());
        let after_key = encoded.is_key.then(|| past.clone());
        Ok(Finished { encoded, change, after_key })
    }
}

/// What is known after a frame is coded
struct Finished {
    encoded: Encoded,
    /// If it is a reference
    change: Option<Change>,
    /// The state of the decoder, after a key frame
    after_key: Option<Past>,
}

/// A frame of the stream that is not returned yet
struct Job {
    group: Arc<Group>,
    step: Step,
    place: Place,
    /// Which frame each slot has when this one starts, for the slots that it can refer to
    needs: [Option<usize>; SLOTS],
    /// The key frame before this one
    key: Option<usize>,
    is_started: bool,
    encoded: Option<Encoded>,
}

/// What a thread has done. The errors of the outer results are panics.
enum Message {
    Prepared(std::thread::Result<Result<()>>),
    Coded(usize, std::thread::Result<Result<Box<Finished>>>),
}

/// The slots of the decoder in the order of the stream, whether frames are done or not
struct Slots {
    /// The order hint of each, or -1
    hints: [i32; SLOTS],
    /// Which frame of the stream wrote it
    writers: [usize; SLOTS],
    /// Its level in its group
    levels: [usize; SLOTS],
    /// The last key frame
    key: Option<usize>,
    /// The first picture that is not shown
    next_shown: i32,
}

/// The frames of the stream
pub struct Schedule {
    /// The state at the start
    base: Arc<Past>,
    /// The state after each key frame that others still need. They get the slots that changed since
    /// then from `changes`.
    keys: HashMap<usize, Arc<Past>>,
    /// What the frames that are done left, as far as others need this
    changes: HashMap<usize, Change>,
    /// How many frames were returned
    returned: usize,
    /// The frames after those
    jobs: VecDeque<Job>,
    /// Whether the last group that was added is prepared
    preparing: Option<Arc<OnceLock<()>>>,
    /// The last group, if the stream has only its last picture
    open: Option<Arc<Group>>,
    /// The pictures of the last group that is complete, except its last one
    inner: Range<usize>,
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
            base: Arc::new(past),
            keys: HashMap::new(),
            changes: HashMap::new(),
            returned: 0,
            jobs: VecDeque::new(),
            preparing: None,
            open: None,
            inner: 0..0,
            last_hint: 0,
            slots: Slots {
                hints: [-1; SLOTS],
                writers: [0; SLOTS],
                levels: [0; SLOTS],
                key: None,
                next_shown: 0,
            },
            running: 0,
            has_failed: false,
            messages: channel(),
            threads: Vec::new(),
        }
    }

    pub fn use_device(&mut self, context: &Arc<Context>, passes: Passes) {
        Arc::make_mut(&mut self.base).device = Some(Arc::new(passes));
        // While the first pictures are prepared. If this fails, the first frame fails too.
        let depth = self.base.sequence.bit_depth.into();
        for load in [PlanPass::load, TrialPass::load, DenoisePass::load] {
            let context = context.clone();
            self.spawn(move |_| drop(load(&context, depth)));
        }
    }

    /// Adds a group of pictures after the one that comes before it, which is a key frame that
    /// belongs to the group or the last picture of the group before.
    pub fn add(&mut self, settings: &Settings, pictures: Vec<Arc<Original>>, is_key: bool) {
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
            is_prepared: Arc::default(),
        });
        self.last_hint = first + count as i32;
        let (work, past) = (group.clone(), self.base.clone());
        let before = self.preparing.replace(group.is_prepared.clone());
        self.spawn(move |sender| {
            // The first pictures would only wait longer if those after them had a part of the device.
            if let Some(before) = before {
                before.wait();
            }
            let result = catch_unwind(AssertUnwindSafe(|| work.prepare(&past)));
            let is_ok = matches!(result, Ok(Ok(())));
            // This error comes before those of the frames that wait. Nobody listens after one.
            let _ = sender.send(Message::Prepared(result));
            work.end(is_ok);
        });
        if is_key {
            self.end_group();
            self.push(&group, &Step { offset: 0, level: 0, is_reference: true }, 0..0);
            self.inner = 0..0;
        }
        if let Some([last]) = group.steps.first().map(|steps| &steps[..]) {
            let index = self.end();
            self.push(&group, last, self.inner.clone());
            self.end_open(index..index + 1);
            self.open = Some(group);
        }
    }

    /// Adds the other pictures of the last group.
    pub fn end_group(&mut self) {
        let end = self.end();
        self.end_open(end..end);
    }

    /// The same if the last picture of the next group is already in the stream: `next`.
    fn end_open(&mut self, next: Range<usize>) {
        let Some(group) = self.open.take() else { return };
        // The first list does not know the group before, which can be coded at the same time.
        let mut unknown = vec![self.inner.clone(), next];
        let start = self.end();
        for steps in &group.steps[1..] {
            let list = self.end();
            unknown.push(list..list + steps.len());
            steps.iter().for_each(|step| self.push_with(&group, step, &unknown));
            unknown.pop();
            unknown[0] = 0..0;
        }
        self.inner = start..self.end();
    }

    /// How many frames the stream has
    fn end(&self) -> usize {
        self.returned + self.jobs.len()
    }

    fn push(&mut self, group: &Arc<Group>, step: &Step, unknown: Range<usize>) {
        self.push_with(group, step, &[unknown]);
    }

    /// Adds a frame that must not refer to those in `unknown`.
    fn push_with(&mut self, group: &Arc<Group>, step: &Step, unknown: &[Range<usize>]) {
        let (index, order_hint) = (self.end(), group.order_hint(step));
        let slots = &mut self.slots;
        if order_hint == 0 {
            *slots = Slots {
                hints: [-1; SLOTS],
                writers: [0; SLOTS],
                levels: [0; SLOTS],
                key: None,
                next_shown: 0,
            };
        }
        // A new reference replaces an empty slot, or that of the first picture.
        let count = self.base.sequence.num_ref_frames.into();
        let slot = (0..count).min_by_key(|&i: &usize| slots.hints[i]).unwrap_or(0);
        let is_used = |i: usize| slots.hints[i] >= 0;
        let is_late = |i: usize| unknown.iter().any(|frames| frames.contains(&slots.writers[i]));
        let mut useful: Vec<usize> = (0..SLOTS).filter(|&i| is_used(i) && !is_late(i)).collect();
        if step.level > 0 {
            // Far ones are of little use, unless they have a good quality.
            useful.sort_by_key(|&i| {
                let distance = slots.hints[i].abs_diff(order_hint) as usize;
                (distance + 2 * slots.levels[i], i)
            });
            useful.truncate(INNER_REFERENCES);
        }
        let is_unknown = |i: usize| !useful.contains(&i);
        let needs =
            std::array::from_fn(|i| (is_used(i) && !is_unknown(i)).then_some(slots.writers[i]));
        let unknown_slots =
            (0..SLOTS).filter(|&i| is_used(i) && is_unknown(i)).map(|i| 1 << i).sum();
        let place = Place { next_shown: slots.next_shown, slot, unknown_slots };
        if step.is_reference {
            (slots.hints[slot], slots.writers[slot]) = (order_hint, index);
            slots.levels[slot] = step.level;
        }
        // References are shown as soon as all pictures before them are.
        if order_hint == slots.next_shown {
            slots.next_shown += 1;
            while slots.hints.contains(&slots.next_shown) {
                slots.next_shown += 1;
            }
        }
        let key = slots.key;
        if order_hint == 0 {
            slots.key = Some(index);
        }
        let (group, step) = (group.clone(), step.clone());
        self.jobs.push_back(Job {
            key,
            group,
            step,
            place,
            needs,
            is_started: false,
            encoded: None,
        });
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
                    let finished = *result.unwrap_or_else(|panic| resume_unwind(panic))?;
                    if let Some(past) = finished.after_key {
                        self.keys.insert(index, Arc::new(past));
                    }
                    self.changes.extend(finished.change.map(|change| (index, change)));
                    self.jobs[index - self.returned].encoded = Some(finished.encoded);
                }
            }
            // The stream has its order.
            while let Some(next) = self.jobs.front_mut().and_then(|job| job.encoded.take()) {
                encoded.push(next);
                self.jobs.pop_front();
                self.returned += 1;
            }
            let waiting = self.jobs.iter().filter(|job| !job.is_started);
            let mut needed: Vec<usize> = waiting.flat_map(|job| job.needs).flatten().collect();
            needed.extend(self.slots.writers);
            let waiting = self.jobs.iter().filter(|job| !job.is_started);
            let keys: Vec<_> = waiting.filter_map(|job| job.key).chain(self.slots.key).collect();
            self.keys.retain(|index, _| keys.contains(index));
            self.changes.retain(|index, _| needed.contains(index));
        }
    }

    /// Starts the frames that have everything they need. The last pictures of groups come first,
    /// because most others wait for them.
    fn start_jobs(&mut self) {
        while self.running < MAX_RUNNING {
            let is_done = |index: &usize| self.changes.contains_key(index);
            let is_ready = |(_, job): &(usize, &Job)| {
                !job.is_started
                    && job.key.is_none_or(|key| self.keys.contains_key(&key))
                    && job.needs.iter().flatten().all(is_done)
            };
            let ready = self.jobs.iter().enumerate().filter(is_ready);
            let Some((at, _)) = ready.min_by_key(|(i, job)| (job.step.level, *i)) else { return };
            let index = self.returned + at;
            let key = self.jobs[at].key.and_then(|key| self.keys.get(&key));
            let mut past = Past::clone(key.unwrap_or(&self.base));
            past.decoder.set_next_id(index as u64);
            for (slot, writer) in self.jobs[at].needs.iter().enumerate() {
                if let Some(change) = writer.and_then(|writer| self.changes.get(&writer)) {
                    past.decoder.set_slot(slot, &change.stored);
                    past.slots[slot] = Some(change.slot.clone());
                }
            }
            let job = &mut self.jobs[at];
            job.is_started = true;
            let (group, step, place) = (job.group.clone(), job.step.clone(), job.place);
            self.running += 1;
            self.spawn(move |sender| {
                let result =
                    catch_unwind(AssertUnwindSafe(|| group.code(&step, &mut past, &place)));
                let _ = sender.send(Message::Coded(index, result.map(|done| done.map(Box::new))));
            });
        }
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
