use crate::{program::Pipelines, Result};
use ash::{ext, vk};
use std::{
    collections::HashMap,
    ffi::c_void,
    ops::Range,
    sync::{
        atomic::{AtomicU32, Ordering},
        Arc, Mutex, MutexGuard,
    },
    time::{Duration, Instant},
};

#[derive(Debug)]
pub enum Error {
    /// The Vulkan loader is not installed.
    Loader(ash::LoadingError),
    NoDevice,
    /// The best device that matches is older than Vulkan 1.3.
    Version {
        device: String,
        version: u32,
    },
    /// No memory type has the required properties.
    NoMemoryType,
    /// The size of a request exceeds a limit of the device.
    Limit(&'static str),
    Vulkan(vk::Result),
    /// The stream is damaged or uses something that is not supported.
    Stream(av2_bitstream::Error),
    /// A thread could not start.
    Thread(std::io::Error),
    /// A thread of the decoder stopped after an internal error.
    Stopped,
}

impl From<av2_bitstream::Error> for Error {
    fn from(e: av2_bitstream::Error) -> Self {
        Self::Stream(e)
    }
}

impl From<vk::Result> for Error {
    fn from(e: vk::Result) -> Self {
        Self::Vulkan(e)
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Loader(e) => write!(f, "cannot load Vulkan: {e}"),
            Self::NoDevice => f.write_str("no suitable Vulkan device"),
            Self::Version { device, version } => {
                let (major, minor) =
                    (vk::api_version_major(*version), vk::api_version_minor(*version));
                write!(f, "Vulkan 1.3 is required, but {device} supports only {major}.{minor}")
            }
            Self::NoMemoryType => f.write_str("no suitable Vulkan memory type"),
            Self::Limit(what) => write!(f, "device limit exceeded: {what}"),
            Self::Vulkan(e) => write!(f, "Vulkan error: {e}"),
            Self::Stream(e) => write!(f, "{e}"),
            Self::Thread(e) => write!(f, "cannot start a thread: {e}"),
            Self::Stopped => f.write_str("the decoder stopped after an internal error"),
        }
    }
}

impl std::error::Error for Error {}

/// Timestamps that a submission can write, see [`Context::write_timestamp`].
const TIMESTAMPS: usize = 16;
const MAX_QUEUES: usize = 4;

/// A Vulkan device with its compute queues.
///
/// `AV2_QUEUES` sets how many queues are used, and `AV2_QUEUE_FAMILY` the index of their
/// family.
///
/// Set `AV2_VALIDATION=1` to enable the Khronos validation layer; its errors
/// are printed and counted in [`Context::validation_errors`].
pub struct Context {
    _entry: ash::Entry,
    instance: ash::Instance,
    debug: Option<(ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    validation_errors: Box<AtomicU32>,
    memory: vk::PhysicalDeviceMemoryProperties,
    pub(crate) limits: vk::PhysicalDeviceLimits,
    name: String,
    /// Whether a workgroup can wait for others that started earlier.
    pub(crate) runs_all_workgroups: bool,
    /// Kept between frames
    pub(crate) writers: crate::predict::WriterPool,
    pub(crate) device: ash::Device,
    queues: Vec<Queue>,
    queue_family: u32,
    pipelines: Mutex<Pipelines>,
    blocks: Mutex<Blocks>,
    timestamp_bits: u32,
}

unsafe extern "system" fn on_message(
    _severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    errors: *mut c_void,
) -> vk::Bool32 {
    let errors = unsafe { &*(errors as *const AtomicU32) };
    errors.fetch_add(1, Ordering::Relaxed);
    if let Some(message) = unsafe { (*data).message_as_c_str() } {
        eprintln!("{}", message.to_string_lossy());
    }
    vk::FALSE
}

impl Context {
    pub fn new() -> Result<Arc<Self>> {
        let entry = unsafe { ash::Entry::load() }.map_err(Error::Loader)?;
        let validation = std::env::var_os("AV2_VALIDATION").is_some_and(|v| v != "0");
        let app = vk::ApplicationInfo::default()
            .application_name(c"av2-vulkan")
            .api_version(vk::API_VERSION_1_3);
        let layers = [c"VK_LAYER_KHRONOS_validation".as_ptr()];
        let extensions = [ext::debug_utils::NAME.as_ptr()];
        let mut info = vk::InstanceCreateInfo::default().application_info(&app);
        if validation {
            info = info.enabled_layer_names(&layers).enabled_extension_names(&extensions);
        }
        let instance = unsafe { entry.create_instance(&info, None)? };

        let validation_errors = Box::new(AtomicU32::new(0));
        let (physical, family) = match select_device(&instance) {
            Ok(found) => found,
            Err(e) => {
                unsafe { instance.destroy_instance(None) };
                return Err(e);
            }
        };
        let properties = unsafe { instance.get_physical_device_properties(physical) };
        let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        // More queues than the device has share some, which is only useful for tests.
        let count = std::env::var("AV2_QUEUES").ok().and_then(|count| count.parse().ok());
        let available = families[family as usize].queue_count as usize;
        let count = count.unwrap_or(available.min(MAX_QUEUES)).max(1);
        let priorities = vec![1.0; available.min(count)];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities)];
        // Every Vulkan 1.3 device has these features, but they must be enabled.
        let mut features = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true);
        let mut addresses = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(true)
            .vulkan_memory_model(true)
            .timeline_semaphore(true);
        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .push_next(&mut features)
            .push_next(&mut addresses);
        let device = match unsafe { instance.create_device(physical, &device_info, None) } {
            Ok(device) => device,
            Err(e) => {
                unsafe { instance.destroy_instance(None) };
                return Err(e.into());
            }
        };
        let shared = |i| Arc::new(Mutex::new(unsafe { device.get_device_queue(family, i) }));
        let raw: Vec<_> = (0..priorities.len() as u32).map(shared).collect();
        let mut context = Self {
            memory: unsafe { instance.get_physical_device_memory_properties(physical) },
            limits: properties.limits,
            name: device_name(&properties),
            runs_all_workgroups: runs_all_workgroups(&properties),
            writers: Default::default(),
            _entry: entry,
            instance,
            debug: None,
            validation_errors,
            device,
            queues: Vec::new(),
            queue_family: family,
            pipelines: Mutex::default(),
            blocks: Mutex::default(),
            timestamp_bits: families[family as usize].timestamp_valid_bits,
        };
        // From here on, dropping the context cleans up.
        if validation {
            let debug = ext::debug_utils::Instance::new(&context._entry, &context.instance);
            let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
                .message_type(vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION)
                .pfn_user_callback(Some(on_message))
                .user_data(&*context.validation_errors as *const AtomicU32 as *mut c_void);
            let messenger = unsafe { debug.create_debug_utils_messenger(&info, None)? };
            context.debug = Some((debug, messenger));
        }
        for i in 0..count {
            let mut kind =
                vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
            let info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
            let timeline = unsafe { context.device.create_semaphore(&info, None)? };
            let raw = raw[i % raw.len()].clone();
            context.queues.push(Queue { raw, last: Mutex::new(0), timeline });
        }
        Ok(Arc::new(context))
    }

    pub fn device_name(&self) -> &str {
        &self.name
    }

    pub(crate) fn pipelines(&self) -> MutexGuard<'_, Pipelines> {
        self.pipelines.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn validation_errors(&self) -> u32 {
        self.validation_errors.load(Ordering::Relaxed)
    }

    /// Records the time at which all earlier commands have finished. Each index below
    /// `TIMESTAMPS` can be used once between resets of a [`Submission`].
    pub(crate) fn write_timestamp(&self, commands: Commands, index: u32) {
        if commands.queries != vk::QueryPool::null() {
            let (stage, queries) = (vk::PipelineStageFlags2::ALL_COMMANDS, commands.queries);
            unsafe { self.device.cmd_write_timestamp2(commands.raw, stage, queries, index) };
        }
    }

    /// Copies the first `size` bytes between buffers, after all earlier commands
    /// and before all later ones on the device.
    pub(crate) fn copy_buffer(
        &self,
        commands: Commands,
        from: vk::Buffer,
        to: vk::Buffer,
        size: u64,
    ) {
        self.copy_ranges(commands, from, to, std::iter::once(0..size));
    }

    /// Like [`Context::copy_buffer`] for some ranges of bytes, which stay where they are.
    pub(crate) fn copy_ranges(
        &self,
        commands: Commands,
        from: vk::Buffer,
        to: vk::Buffer,
        ranges: impl Iterator<Item = Range<u64>>,
    ) {
        let ranges = ranges.filter(|range| !range.is_empty()).map(|range| {
            let copy = vk::BufferCopy::default().src_offset(range.start).dst_offset(range.start);
            copy.size(range.end - range.start)
        });
        let regions: Vec<_> = ranges.collect();
        if regions.is_empty() {
            return;
        }
        barrier(&self.device, commands, ANY_ACCESS, ANY_ACCESS);
        unsafe { self.device.cmd_copy_buffer(commands.raw, from, to, &regions) };
        barrier(&self.device, commands, ANY_ACCESS, ANY_ACCESS);
    }

    /// Fills a buffer with zeros, after all earlier commands and before all later ones
    /// on the device.
    pub(crate) fn clear_buffer(&self, commands: Commands, buffer: vk::Buffer) {
        barrier(&self.device, commands, ANY_ACCESS, ANY_ACCESS);
        unsafe { self.device.cmd_fill_buffer(commands.raw, buffer, 0, vk::WHOLE_SIZE, 0) };
        barrier(&self.device, commands, ANY_ACCESS, ANY_ACCESS);
    }

    /// Records commands, submits them after `after`, and waits until they finish. Returns the
    /// host time from the submission until then, and the times between the timestamps
    /// 0 to `N` if the queue supports them. The commands must have written these.
    pub(crate) fn run<const N: usize>(
        self: &Arc<Self>,
        after: Option<Point>,
        record: impl FnOnce(Commands),
    ) -> Result<(Duration, Option<[Duration; N]>)> {
        let mut submission = Submission::new(self)?;
        let start = Instant::now();
        submission.submit(self.choose_queue(after), after, record)?;
        submission.wait()?;
        Ok((start.elapsed(), submission.timestamp_deltas()?))
    }

    /// The best queue for commands that need the result of `after`: the queue of one that is
    /// not complete, if nothing else would come before them there, or else the one with the
    /// least work.
    pub(crate) fn choose_queue(&self, after: impl IntoIterator<Item = Point>) -> usize {
        // An error shows up again when submitting.
        let waiting = |queue: &Queue| {
            let done = unsafe { self.device.get_semaphore_counter_value(queue.timeline) };
            queue.last().saturating_sub(done.unwrap_or(0))
        };
        let is_pending = |point: &Point| {
            let queue = &self.queues[point.queue];
            queue.last() == point.number && waiting(queue) > 0
        };
        let pending = after.into_iter().filter(is_pending).last();
        // The first one is for urgent work.
        let first = usize::from(self.queues.len() > 1);
        let least = || (first..self.queues.len()).min_by_key(|&i| waiting(&self.queues[i]));
        pending.map(|point| point.queue).or_else(least).unwrap_or(0)
    }

    /// The queue for short commands whose result the host waits for.
    pub(crate) const URGENT_QUEUE: usize = 0;

    pub(crate) fn queue_count(&self) -> usize {
        self.queues.len()
    }

    /// The last complete submission of the queue, if this one completes within 20 ms.
    pub(crate) fn wait_some(&self, point: Point) -> Result<Option<u64>> {
        let timeline = self.queues[point.queue].timeline;
        let (semaphores, values) = ([timeline], [point.number]);
        let info = vk::SemaphoreWaitInfo::default().semaphores(&semaphores).values(&values);
        if unsafe { self.device.wait_semaphores(&info, 20_000_000) }.is_err() {
            return Ok(None);
        }
        Ok(Some(unsafe { self.device.get_semaphore_counter_value(timeline)? }))
    }

    /// Waits until this submission and all before it on its queue are complete.
    pub(crate) fn wait(&self, point: Point) -> Result<()> {
        let (semaphores, values) = ([self.queues[point.queue].timeline], [point.number]);
        let info = vk::SemaphoreWaitInfo::default().semaphores(&semaphores).values(&values);
        unsafe { self.device.wait_semaphores(&info, u64::MAX)? };
        Ok(())
    }
}

impl Context {
    fn blocks(&self) -> MutexGuard<'_, Blocks> {
        self.blocks.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Allocates memory of the best type that has room, and maps it if the host uses it. The
    /// result also has the properties of that type.
    fn allocate(
        &self,
        size: u64,
        type_bits: u32,
        memory_use: MemoryUse,
    ) -> Result<(Memory, vk::MemoryPropertyFlags)> {
        let types = self.memory.memory_types_as_slice();
        let mut result = Err(Error::NoMemoryType);
        for &flags in memory_use.preferences() {
            let Some(index) = types
                .iter()
                .enumerate()
                .position(|(i, t)| type_bits & 1 << i != 0 && t.property_flags.contains(flags))
            else {
                continue;
            };
            let mut flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let info = vk::MemoryAllocateInfo::default()
                .push_next(&mut flags)
                .allocation_size(size)
                .memory_type_index(index as u32);
            let allocated = unsafe { self.device.allocate_memory(&info, None) };
            // Mappable device memory can be a small heap, so try the next type when it is full.
            let full = allocated == Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
            result = allocated.map(|raw| (raw, types[index].property_flags)).map_err(Error::from);
            if !full {
                break;
            }
        }
        let (raw, properties) = result?;
        let mut memory = Memory { raw, offset: 0, data: std::ptr::null_mut() };
        if memory_use != MemoryUse::Device {
            let (all, flags) = (vk::WHOLE_SIZE, vk::MemoryMapFlags::empty());
            match unsafe { self.device.map_memory(raw, 0, all, flags) } {
                Ok(data) => memory.data = data.cast(),
                Err(error) => {
                    unsafe { self.device.free_memory(raw, None) };
                    return Err(error.into());
                }
            }
        }
        Ok((memory, properties))
    }

    /// Memory for a small buffer, which is a part of a block.
    fn allocate_part(
        &self,
        size: u64,
        type_bits: u32,
        memory_use: MemoryUse,
    ) -> Result<(Memory, vk::MemoryPropertyFlags)> {
        let mut blocks = self.blocks();
        let Blocks { all, free, rest } = &mut *blocks;
        let key = (memory_use, type_bits);
        if let Some(part) = free.get_mut(&(key, size)).and_then(Vec::pop) {
            return Ok(part);
        }
        let room = |rest: &&mut BlockRest| rest.at.next_multiple_of(size) + size <= BLOCK_SIZE;
        let rest = match rest.get_mut(&key).filter(room) {
            Some(rest) => rest,
            None => {
                let (memory, properties) = self.allocate(BLOCK_SIZE, type_bits, memory_use)?;
                all.push(memory.raw);
                rest.insert(key, BlockRest { memory, properties, at: 0 });
                rest.get_mut(&key).expect("inserted above")
            }
        };
        let offset = rest.at.next_multiple_of(size);
        rest.at = offset + size;
        let mut memory = rest.memory;
        memory.offset = offset;
        if !memory.data.is_null() {
            memory.data = unsafe { memory.data.add(offset as usize) };
        }
        Ok((memory, rest.properties))
    }
}

/// Buffers up to this size are parts of a block, because the driver takes about a
/// millisecond for an allocation, and longer when several threads allocate.
const MAX_PART_SIZE: u64 = 1 << 22;
/// Sizes of parts are powers of two from this on.
const MIN_PART_SIZE: u64 = 1 << 12;
const BLOCK_SIZE: u64 = 1 << 25;

/// Memory of a [`Buffer`].
#[derive(Clone, Copy)]
struct Memory {
    raw: vk::DeviceMemory,
    offset: u64,
    /// The mapped memory from `offset` on, or null
    data: *mut u8,
}

// Only the buffer that has the memory uses it.
unsafe impl Send for Memory {}

/// The use of memory and the types that are possible.
type MemoryKey = (MemoryUse, u32);

/// Large allocations that small buffers share.
#[derive(Default)]
struct Blocks {
    all: Vec<vk::DeviceMemory>,
    /// Parts of blocks that no buffer uses, by their size
    free: HashMap<(MemoryKey, u64), Vec<(Memory, vk::MemoryPropertyFlags)>>,
    /// The blocks that were not used up to their end
    rest: HashMap<MemoryKey, BlockRest>,
}

struct BlockRest {
    memory: Memory,
    properties: vk::MemoryPropertyFlags,
    at: u64,
}

impl Drop for Context {
    fn drop(&mut self) {
        unsafe {
            for queue in &self.queues {
                self.device.destroy_semaphore(queue.timeline, None);
            }
            self.pipelines().destroy(&self.device);
            for &memory in &self.blocks().all {
                self.device.free_memory(memory, None);
            }
            self.device.destroy_device(None);
            if let Some((debug, messenger)) = &self.debug {
                debug.destroy_debug_utils_messenger(*messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

/// Commands that are being recorded.
#[derive(Clone, Copy)]
pub(crate) struct Commands {
    pub raw: vk::CommandBuffer,
    queries: vk::QueryPool,
}

/// A queue with the number of its last submission.
struct Queue {
    raw: Arc<Mutex<vk::Queue>>,
    last: Mutex<u64>,
    /// The number of the last submission that is complete.
    timeline: vk::Semaphore,
}

impl Queue {
    fn last(&self) -> u64 {
        *self.last.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The end of a submission.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Point {
    pub queue: usize,
    pub number: u64,
}

/// Command buffers whose memory is used again when they are complete.
pub(crate) struct Submission {
    marks: crate::probe::Marks,
    context: Arc<Context>,
    pool: vk::CommandPool,
    /// `TIMESTAMPS` queries; null if the queue does not support them.
    queries: vk::QueryPool,
    buffers: Vec<vk::CommandBuffer>,
    used: usize,
    /// The last one on each queue
    last: Vec<Point>,
}

impl Submission {
    pub fn new(context: &Arc<Context>) -> Result<Self> {
        let mut new = Self {
            context: context.clone(),
            pool: vk::CommandPool::null(),
            queries: vk::QueryPool::null(),
            buffers: Vec::new(),
            used: 0,
            last: Vec::new(),
            marks: Default::default(),
        };
        let device = &context.device;
        let info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(context.queue_family)
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);
        new.pool = unsafe { device.create_command_pool(&info, None)? };
        if context.timestamp_bits != 0 {
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(TIMESTAMPS as u32);
            new.queries = unsafe { device.create_query_pool(&info, None)? };
            new.marks.create(device)?;
        }
        Ok(new)
    }

    /// Waits until everything is complete and makes room for new commands.
    pub fn reset(&mut self) -> Result<()> {
        self.wait()?;
        self.marks.collect(&self.context.device, self.context.limits.timestamp_period);
        let flags = vk::CommandPoolResetFlags::empty();
        unsafe { self.context.device.reset_command_pool(self.pool, flags)? };
        self.used = 0;
        self.last.clear();
        Ok(())
    }

    /// Waits until everything that was submitted since the last reset is complete.
    pub fn wait(&self) -> Result<()> {
        self.last.iter().try_for_each(|&point| self.context.wait(point))
    }

    /// Records and submits commands. They start after all commands of earlier submissions
    /// to the same queue and of those in `after`, and see their writes.
    pub fn submit(
        &mut self,
        queue: usize,
        after: impl IntoIterator<Item = Point>,
        record: impl FnOnce(Commands),
    ) -> Result<Point> {
        let device = &self.context.device;
        if self.used == self.buffers.len() {
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.pool)
                .command_buffer_count(1);
            self.buffers.extend(unsafe { device.allocate_command_buffers(&info)? });
        }
        let commands = Commands { raw: self.buffers[self.used], queries: self.queries };
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe { device.begin_command_buffer(commands.raw, &begin)? };
        if self.used == 0 && self.queries != vk::QueryPool::null() {
            let count = TIMESTAMPS as u32;
            unsafe { device.cmd_reset_query_pool(commands.raw, self.queries, 0, count) };
        }
        barrier(device, commands, ANY_ACCESS, ANY_ACCESS);
        self.marks.begin(device, commands.raw);
        record(commands);
        let labels = crate::probe::Marks::end();
        unsafe { device.end_command_buffer(commands.raw)? };
        self.used += 1;

        // The last submission of each other queue.
        let mut numbers = vec![0; self.context.queues.len()];
        for point in after.into_iter().filter(|point| point.queue != queue) {
            numbers[point.queue] = point.number.max(numbers[point.queue]);
        }
        let waits = self.context.queues.iter().zip(numbers).filter(|&(_, number)| number > 0);
        let (waits, wait_values): (Vec<_>, Vec<_>) =
            waits.map(|(queue, number)| (queue.timeline, number)).unzip();
        let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; waits.len()];

        let target = &self.context.queues[queue];
        let mut last = target.last.lock().unwrap_or_else(|e| e.into_inner());
        let (signal, buffers) = ([target.timeline], [commands.raw]);
        let values = [*last + 1];
        let mut timeline = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait_values)
            .signal_semaphore_values(&values);
        let submits = [vk::SubmitInfo::default()
            .wait_semaphores(&waits)
            .wait_dst_stage_mask(&stages)
            .command_buffers(&buffers)
            .signal_semaphores(&signal)
            .push_next(&mut timeline)];
        {
            let raw = target.raw.lock().unwrap_or_else(|e| e.into_inner());
            unsafe { device.queue_submit(*raw, &submits, vk::Fence::null())? };
        }
        *last += 1;
        let point = Point { queue, number: *last };
        self.last.retain(|last| last.queue != queue);
        self.last.push(point);
        self.marks.submitted(queue, point.number, labels);
        Ok(point)
    }

    /// The times between the timestamps 0 to `N` since the last reset, which must have
    /// been written, if the queue supports timestamps.
    pub fn timestamp_deltas<const N: usize>(&self) -> Result<Option<[Duration; N]>> {
        if self.queries == vk::QueryPool::null() || N == 0 {
            return Ok(None);
        }
        let context = &self.context;
        let mut ticks = vec![0u64; N + 1];
        let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT;
        unsafe { context.device.get_query_pool_results(self.queries, 0, &mut ticks[..], flags)? };
        // Timestamps wrap at their number of valid bits.
        let mask = u64::MAX >> (64 - context.timestamp_bits);
        Ok(Some(std::array::from_fn(|i| {
            let elapsed = ticks[i + 1].wrapping_sub(ticks[i]) & mask;
            let nanos = elapsed as f64 * f64::from(context.limits.timestamp_period);
            Duration::from_nanos(nanos as u64)
        })))
    }
}

impl Drop for Submission {
    fn drop(&mut self) {
        // An error means that the device is lost, so nothing is running.
        let _ = self.wait();
        unsafe {
            self.marks.collect(&self.context.device, self.context.limits.timestamp_period);
            self.marks.destroy(&self.context.device);
            self.context.device.destroy_query_pool(self.queries, None);
            self.context.device.destroy_command_pool(self.pool, None);
        }
    }
}

fn device_name(p: &vk::PhysicalDeviceProperties) -> String {
    p.device_name_as_c_str().unwrap_or(c"?").to_string_lossy().into()
}

/// Vulkan does not promise that a workgroup makes progress while another one waits in a
/// loop, but these vendors' devices behave like that. `AV2_WAIT` set to 0 or 1 overrides
/// the choice.
fn runs_all_workgroups(properties: &vk::PhysicalDeviceProperties) -> bool {
    const AMD: u32 = 0x1002;
    const NVIDIA: u32 = 0x10de;
    const INTEL: u32 = 0x8086;
    match std::env::var("AV2_WAIT") {
        Ok(value) => value != "0",
        Err(_) => {
            [AMD, NVIDIA, INTEL].contains(&properties.vendor_id)
                || properties.device_type == vk::PhysicalDeviceType::CPU
        }
    }
}

/// Prefers discrete over integrated over other devices. `AV2_GPU` restricts the
/// choice to devices whose name contains its value.
fn select_device(instance: &ash::Instance) -> Result<(vk::PhysicalDevice, u32)> {
    let wanted = std::env::var("AV2_GPU").unwrap_or_default().to_lowercase();
    let mut too_old = None;
    let mut best: Option<(u32, vk::PhysicalDevice, u32)> = None;
    for physical in unsafe { instance.enumerate_physical_devices()? } {
        let properties = unsafe { instance.get_physical_device_properties(physical) };
        if !device_name(&properties).to_lowercase().contains(&wanted) {
            continue;
        }
        if properties.api_version < vk::API_VERSION_1_3 {
            let (device, version) = (device_name(&properties), properties.api_version);
            if !matches!(too_old, Some(Error::Version { version: v, .. }) if v >= version) {
                too_old = Some(Error::Version { device, version });
            }
            continue;
        }
        let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        // More queues let independent frames overlap. If there are as many, one without
        // graphics does not compete with the desktop.
        let has_compute = |f: &vk::QueueFamilyProperties| {
            f.queue_count > 0 && f.queue_flags.contains(vk::QueueFlags::COMPUTE)
        };
        let wanted = std::env::var("AV2_QUEUE_FAMILY").ok().and_then(|i| i.parse::<usize>().ok());
        let is_usable = |&i: &usize| has_compute(&families[i]) && wanted.is_none_or(|w| w == i);
        let family = (0..families.len()).filter(is_usable).max_by_key(|&i| {
            let family = &families[i];
            let graphics = family.queue_flags.contains(vk::QueueFlags::GRAPHICS);
            let count = (family.queue_count as usize).min(MAX_QUEUES);
            (family.timestamp_valid_bits > 0, count, !graphics, std::cmp::Reverse(i))
        });
        let Some(family) = family else { continue };
        let rank = match properties.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 3,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 1,
            _ => 0,
        };
        if best.is_none_or(|(r, ..)| rank > r) {
            best = Some((rank, physical, family as u32));
        }
    }
    best.map(|(_, physical, family)| (physical, family)).ok_or(too_old.unwrap_or(Error::NoDevice))
}

type Access = (vk::PipelineStageFlags2, vk::AccessFlags2);

/// Reads and writes of storage buffers by compute shaders.
pub(crate) const SHADER_ACCESS: Access = (
    vk::PipelineStageFlags2::COMPUTE_SHADER,
    vk::AccessFlags2::from_raw(
        vk::AccessFlags2::SHADER_STORAGE_READ.as_raw()
            | vk::AccessFlags2::SHADER_STORAGE_WRITE.as_raw(),
    ),
);
/// Like `SHADER_ACCESS`, and also copies.
pub(crate) const ANY_ACCESS: Access = (
    vk::PipelineStageFlags2::from_raw(
        vk::PipelineStageFlags2::COMPUTE_SHADER.as_raw()
            | vk::PipelineStageFlags2::ALL_TRANSFER.as_raw(),
    ),
    vk::AccessFlags2::from_raw(
        SHADER_ACCESS.1.as_raw()
            | vk::AccessFlags2::TRANSFER_READ.as_raw()
            | vk::AccessFlags2::TRANSFER_WRITE.as_raw(),
    ),
);
pub(crate) const HOST_READ: Access = (vk::PipelineStageFlags2::HOST, vk::AccessFlags2::HOST_READ);

/// Makes writes of earlier commands visible to later ones.
pub(crate) fn barrier(device: &ash::Device, commands: Commands, from: Access, to: Access) {
    let memory = [vk::MemoryBarrier2::default()
        .src_stage_mask(from.0)
        .src_access_mask(from.1)
        .dst_stage_mask(to.0)
        .dst_access_mask(to.1)];
    let info = vk::DependencyInfo::default().memory_barriers(&memory);
    unsafe { device.cmd_pipeline_barrier2(commands.raw, &info) };
}

/// What a [`Buffer`] is for, which decides its memory type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryUse {
    /// Written by the host and used by shaders. Device memory where that is
    /// mappable. The host must not read it: such memory is usually uncached.
    Upload,
    /// Used by the device only.
    Device,
    /// Written by the device and read by the host, in cached memory if the
    /// device has any.
    Readback,
}

impl MemoryUse {
    /// Acceptable memory properties, best first.
    fn preferences(self) -> &'static [vk::MemoryPropertyFlags] {
        use vk::MemoryPropertyFlags as P;
        const COHERENT: P = P::from_raw(P::HOST_VISIBLE.as_raw() | P::HOST_COHERENT.as_raw());
        const CACHED: P = P::from_raw(P::HOST_VISIBLE.as_raw() | P::HOST_CACHED.as_raw());
        const MAPPED: P = P::from_raw(COHERENT.as_raw() | P::DEVICE_LOCAL.as_raw());
        const BOTH: P = P::from_raw(COHERENT.as_raw() | CACHED.as_raw());
        match self {
            Self::Upload => &[MAPPED, COHERENT],
            Self::Device => &[P::DEVICE_LOCAL],
            Self::Readback => &[BOTH, CACHED, COHERENT],
        }
    }
}

/// A storage buffer with room for `capacity` values of `T`. It is mapped unless
/// it is for [`MemoryUse::Device`].
pub struct Buffer<T: Copy> {
    context: Arc<Context>,
    pub(crate) raw: vk::Buffer,
    /// Null if there was an error
    memory: vk::DeviceMemory,
    /// For [`Blocks::free`], if the memory is a part of a block
    part: Option<((MemoryKey, u64), (Memory, vk::MemoryPropertyFlags))>,
    memory_use: MemoryUse,
    coherent: bool,
    data: *mut T,
    capacity: usize,
}

// The mapped memory belongs to the buffer. Writing to it needs a mutable reference.
unsafe impl<T: Copy + Send> Send for Buffer<T> {}
unsafe impl<T: Copy + Sync> Sync for Buffer<T> {}

impl<T: Copy> Buffer<T> {
    pub fn new(context: &Arc<Context>, capacity: usize, memory_use: MemoryUse) -> Result<Self> {
        let size = (capacity as u64 * size_of::<T>() as u64).max(4);
        if size > u64::from(context.limits.max_storage_buffer_range) {
            return Err(Error::Limit("maxStorageBufferRange"));
        }
        let begin = crate::probe::now();
        let device = &context.device;
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let raw = unsafe { device.create_buffer(&info, None)? };
        // Dropping this on an error path frees what exists; null handles are ignored.
        let mut buffer = Self {
            context: context.clone(),
            raw,
            memory: vk::DeviceMemory::null(),
            part: None,
            memory_use,
            coherent: true,
            data: std::ptr::null_mut(),
            capacity,
        };
        let needs = unsafe { device.get_buffer_memory_requirements(raw) };
        let part_size = needs.size.max(needs.alignment).max(MIN_PART_SIZE).next_power_of_two();
        // Making writes visible to the host is only possible for whole allocations.
        let is_part = part_size <= MAX_PART_SIZE && memory_use != MemoryUse::Readback;
        let types = needs.memory_type_bits;
        let (memory, properties) = if is_part {
            let part = context.allocate_part(part_size, types, memory_use)?;
            buffer.part = Some((((memory_use, types), part_size), part));
            part
        } else {
            context.allocate(needs.size, types, memory_use)?
        };
        buffer.memory = memory.raw;
        buffer.data = memory.data.cast();
        buffer.coherent = properties.contains(vk::MemoryPropertyFlags::HOST_COHERENT);
        unsafe { device.bind_buffer_memory(raw, memory.raw, memory.offset)? };
        crate::probe::log(format_args!(
            "A {size} {memory_use:?} {begin:.3} {:.3}",
            crate::probe::now()
        ));
        Ok(buffer)
    }

    pub fn from_slice(context: &Arc<Context>, data: &[T]) -> Result<Self> {
        let mut buffer = Self::new(context, data.len(), MemoryUse::Upload)?;
        buffer.write(0, data);
        Ok(buffer)
    }

    /// Makes `slot` hold a buffer with room for `len` values and returns it. An
    /// existing buffer is kept if it is large enough and has the same use;
    /// otherwise its contents are lost.
    pub fn reserve<'a>(
        slot: &'a mut Option<Self>,
        context: &Arc<Context>,
        len: usize,
        memory_use: MemoryUse,
    ) -> Result<&'a mut Self> {
        if slot.as_ref().is_none_or(|b| b.capacity < len || b.memory_use != memory_use) {
            // Free the old memory first.
            *slot = None;
            // Leave room to grow, so that varying sizes settle on one allocation.
            let limit = context.limits.max_storage_buffer_range as usize / size_of::<T>();
            let capacity = len.next_power_of_two().min(limit).max(len);
            *slot = Some(Self::new(context, capacity, memory_use)?);
        }
        Ok(slot.as_mut().expect("filled above"))
    }

    /// The address for shaders that do not use a descriptor.
    pub(crate) fn address(&self) -> u64 {
        let info = vk::BufferDeviceAddressInfo::default().buffer(self.raw);
        unsafe { self.context.device.get_buffer_device_address(&info) }
    }

    /// Copies `data` to the buffer, starting at element `at`.
    pub fn write(&mut self, at: usize, data: &[T]) {
        assert!(!self.data.is_null() && self.coherent, "this is an upload buffer");
        assert!(at <= self.capacity && data.len() <= self.capacity - at);
        // The memory is mapped, and the owner waits for the device before it uses the buffer again.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.data.add(at), data.len()) };
    }

    /// The first `len` values, which the device or the host must have written and a barrier
    /// made available to the host. The device must not write to them in the meantime.
    pub(crate) fn slice(&self, len: usize) -> Result<&[T]> {
        assert!(!self.data.is_null() && len <= self.capacity);
        self.invalidate()?;
        Ok(unsafe { std::slice::from_raw_parts(self.data, len) })
    }

    /// Copies values from element `at` on to `out`. They must have been written by
    /// the device or the host, and made available to the host by a barrier.
    pub fn read(&self, at: usize, out: &mut [T]) -> Result<()> {
        assert!(!self.data.is_null());
        assert!(at <= self.capacity && out.len() <= self.capacity - at);
        self.invalidate()?;
        // The memory is mapped, and the owner waits for the device before it uses the buffer again.
        unsafe { std::ptr::copy_nonoverlapping(self.data.add(at), out.as_mut_ptr(), out.len()) };
        Ok(())
    }

    /// Makes writes of the device visible to the host.
    fn invalidate(&self) -> Result<()> {
        if !self.coherent {
            let range = [vk::MappedMemoryRange::default().memory(self.memory).size(vk::WHOLE_SIZE)];
            unsafe { self.context.device.invalidate_mapped_memory_ranges(&range)? };
        }
        Ok(())
    }
}

impl<T: Copy> Drop for Buffer<T> {
    fn drop(&mut self) {
        let begin = crate::probe::now();
        unsafe {
            self.context.device.destroy_buffer(self.raw, None);
            match self.part.take() {
                Some((key, part)) => self.context.blocks().free.entry(key).or_default().push(part),
                None => self.context.device.free_memory(self.memory, None),
            }
        }
        let size = self.capacity * size_of::<T>();
        crate::probe::log(format_args!("A {size} free {begin:.3} {:.3}", crate::probe::now()));
    }
}
