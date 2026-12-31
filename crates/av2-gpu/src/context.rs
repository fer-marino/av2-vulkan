use crate::{Result, program::Pipelines};
use ash::{ext, vk};
use std::{
    collections::HashMap,
    ffi::{CStr, c_char, c_void},
    ops::Range,
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicU32, Ordering},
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
const TIMESTAMPS: usize = 256;
// The 7900 XT's compute family has 8 queues; using all of them lets the urgent
// refined-MV submissions run beside more band-submission queues (small motion-wait cut
// at unchanged fps in interleaved thr benches).
const MAX_QUEUES: usize = 8;

/// A Vulkan device with its compute queues.
///
/// `AV2_QUEUES` sets how many queues are used, and `AV2_QUEUE_FAMILY` the index of their
/// family. `AV2_COPY_QUEUE` set to 0 turns the queue that only copies off, and set to 1
/// replaces a missing one, for tests.
///
/// Set `AV2_VALIDATION=1` to enable the Khronos validation layer; its errors
/// are printed and counted in [`Context::validation_errors`].
pub struct Context {
    _entry: ash::Entry,
    instance: ash::Instance,
    physical: vk::PhysicalDevice,
    debug: Option<(ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    validation_errors: Box<AtomicU32>,
    memory: vk::PhysicalDeviceMemoryProperties,
    pub(crate) limits: vk::PhysicalDeviceLimits,
    name: String,
    /// Whether a workgroup can wait for others that started earlier.
    pub(crate) runs_all_workgroups: bool,
    /// Kept between frames
    pub(crate) writers: crate::predict::WriterPool,
    pub(crate) team: crate::team::Team,
    pub(crate) device: ash::Device,
    /// Those for shaders, then perhaps one that only copies
    queues: Vec<Queue>,
    /// Number of queues for shaders
    shader_queues: usize,
    /// The families of the queues for shaders and copies
    families: [u32; 2],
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
        let filter = std::env::var("AV2_GPU").ok();
        Self::with_device_filter(filter)
    }

    /// Like [`Context::new`], but the device name filter is passed instead of read
    /// from `AV2_GPU`. `None` accepts every device.
    pub fn with_device_filter(filter: Option<String>) -> Result<Arc<Self>> {
        Self::create(filter, &[], &[], false)
    }

    /// Creates a context configured for both compute decoding and swapchain presentation.
    /// Instance extensions are filtered against those supported by the loader; every
    /// requested device extension must be supported by the selected device, and the
    /// primary queue family must support both `COMPUTE` and `GRAPHICS`.
    pub fn with_present(
        filter: Option<String>,
        instance_extensions: &[*const c_char],
        device_extensions: &[*const c_char],
    ) -> Result<Arc<Self>> {
        Self::create(filter, instance_extensions, device_extensions, true)
    }

    fn create(
        filter: Option<String>,
        instance_extensions: &[*const c_char],
        device_extensions: &[*const c_char],
        require_graphics: bool,
    ) -> Result<Arc<Self>> {
        let entry = unsafe { ash::Entry::load() }.map_err(Error::Loader)?;
        let validation = std::env::var_os("AV2_VALIDATION").is_some_and(|v| v != "0");
        let app = vk::ApplicationInfo::default()
            .application_name(c"av2-vulkan")
            .api_version(vk::API_VERSION_1_3);
        let layers = [c"VK_LAYER_KHRONOS_validation".as_ptr()];
        let supported_instance =
            complete(|| unsafe { entry.enumerate_instance_extension_properties(None) })?;
        let mut extensions: Vec<*const c_char> = instance_extensions
            .iter()
            .copied()
            .filter(|&name| {
                let wanted = unsafe { CStr::from_ptr(name) };
                supported_instance.iter().any(|e| e.extension_name_as_c_str().ok() == Some(wanted))
            })
            .collect();
        if validation && !extensions.contains(&ext::debug_utils::NAME.as_ptr()) {
            extensions.push(ext::debug_utils::NAME.as_ptr());
        }
        let mut info = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_extension_names(&extensions);
        if validation {
            info = info.enabled_layer_names(&layers);
        }
        let instance = unsafe { entry.create_instance(&info, None)? };

        let validation_errors = Box::new(AtomicU32::new(0));
        let (physical, family) = match select_device(
            &instance,
            filter.as_deref(),
            device_extensions,
            require_graphics,
        ) {
            Ok(found) => found,
            Err(e) => {
                unsafe { instance.destroy_instance(None) };
                return Err(e);
            }
        };
        let properties = unsafe { instance.get_physical_device_properties(physical) };
        let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        // More queues let independent frames overlap. If there are as many, one without
        // graphics does not compete with the desktop.
        let count = std::env::var("AV2_QUEUES").ok().and_then(|count| count.parse().ok());
        let available = families[family as usize].queue_count as usize;
        let count = count.unwrap_or(available.min(MAX_QUEUES)).max(1);
        let priorities = vec![1.0; available.min(count)];
        let copy_queue = std::env::var("AV2_COPY_QUEUE").ok();
        let copy_family = copy_family(&families).filter(|_| copy_queue.as_deref() != Some("0"));
        let has_copy_queue = copy_family.is_some() || copy_queue.as_deref() == Some("1");
        let queue_info = |family, priorities| {
            let info = vk::DeviceQueueCreateInfo::default().queue_family_index(family);
            info.queue_priorities(priorities)
        };
        let mut queues = vec![queue_info(family, &priorities)];
        queues.extend(copy_family.map(|family| queue_info(family, &[1.0])));
        // Verified in select_device().
        let mut features = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true);
        let mut addresses = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(true)
            .vulkan_memory_model(true)
            .timeline_semaphore(true);
        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(device_extensions)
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
        let mut used: Vec<_> = raw.iter().cycle().take(count).cloned().collect();
        if let Some(family) = copy_family {
            let queue = unsafe { device.get_device_queue(family, 0) };
            used.push(Arc::new(Mutex::new(queue)));
        } else if has_copy_queue {
            used.push(raw[0].clone());
        }
        let mut context = Self {
            memory: unsafe { instance.get_physical_device_memory_properties(physical) },
            limits: properties.limits,
            name: device_name(&properties),
            runs_all_workgroups: runs_all_workgroups(&properties),
            writers: Default::default(),
            team: Default::default(),
            _entry: entry,
            instance,
            physical,
            debug: None,
            validation_errors,
            device,
            queues: Vec::new(),
            shader_queues: count,
            families: [family, copy_family.unwrap_or(family)],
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
        for raw in used {
            let mut kind =
                vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
            let info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
            let timeline = unsafe { context.device.create_semaphore(&info, None)? };
            context.queues.push(Queue { raw, last: Mutex::new(0), timeline });
        }
        Ok(Arc::new(context))
    }

    pub fn device_name(&self) -> &str {
        &self.name
    }

    pub fn entry(&self) -> &ash::Entry {
        &self._entry
    }

    pub fn instance(&self) -> &ash::Instance {
        &self.instance
    }

    pub fn physical_device(&self) -> vk::PhysicalDevice {
        self.physical
    }

    pub fn device(&self) -> &ash::Device {
        &self.device
    }

    pub fn memory_properties(&self) -> vk::PhysicalDeviceMemoryProperties {
        self.memory
    }

    pub fn graphics_queue(&self) -> (u32, Arc<Mutex<vk::Queue>>) {
        (self.families[0], self.queues[0].raw.clone())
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
        self.copy_regions(commands, from, to, &ranges.collect::<Vec<_>>());
    }

    /// Like [`Context::copy_buffer`] for parts that can move.
    pub(crate) fn copy_regions(
        &self,
        commands: Commands,
        from: vk::Buffer,
        to: vk::Buffer,
        regions: &[vk::BufferCopy],
    ) {
        if regions.is_empty() {
            return;
        }
        barrier(&self.device, commands, commands.all_writes, COPY_ACCESS);
        unsafe { self.device.cmd_copy_buffer(commands.raw, from, to, regions) };
        barrier(&self.device, commands, TRANSFER_WRITE, commands.any_access);
    }

    /// Copies the first `size` bytes from a device buffer to a host-readable buffer,
    /// relying on [`Submission::submit`]'s leading barrier for prior writes.
    pub(crate) fn copy_buffer_to_host(
        &self,
        commands: Commands,
        from: vk::Buffer,
        to: vk::Buffer,
        size: u64,
    ) {
        if size == 0 {
            return;
        }
        let regions = [vk::BufferCopy::default().size(size)];
        unsafe { self.device.cmd_copy_buffer(commands.raw, from, to, &regions) };
        barrier(&self.device, commands, TRANSFER_WRITE, HOST_READ);
    }

    /// Fills a buffer with zeros, after all earlier shader accesses and before all later
    /// commands on the device.
    pub(crate) fn clear_buffer(&self, commands: Commands, buffer: vk::Buffer) {
        barrier(&self.device, commands, SHADER_ACCESS, TRANSFER_WRITE);
        unsafe { self.device.cmd_fill_buffer(commands.raw, buffer, 0, vk::WHOLE_SIZE, 0) };
        barrier(&self.device, commands, TRANSFER_WRITE, commands.any_access);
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
            let runs_shaders = point.queue < self.shader_queues;
            runs_shaders && queue.last() == point.number && waiting(queue) > 0
        };
        let pending = after.into_iter().filter(is_pending).last();
        // The first one is for urgent work.
        let first = usize::from(self.shader_queues > 1);
        let least = || (first..self.shader_queues).min_by_key(|&i| waiting(&self.queues[i]));
        pending.map(|point| point.queue).or_else(least).unwrap_or(0)
    }

    /// The queue for short commands whose result the host waits for.
    pub(crate) const URGENT_QUEUE: usize = 0;

    /// The queue that only copies, for a [`Submission::for_copies`]. Its commands run next to
    /// those of the other queues.
    pub(crate) fn copy_queue(&self) -> Option<usize> {
        (self.queues.len() > self.shader_queues).then_some(self.shader_queues)
    }

    pub(crate) fn queue_count(&self) -> usize {
        self.queues.len()
    }

    pub(crate) fn queue_timeline(&self, queue: usize) -> vk::Semaphore {
        self.queues[queue].timeline
    }

    pub(crate) fn timeline_value(&self, queue: usize) -> Result<u64> {
        let value =
            unsafe { self.device.get_semaphore_counter_value(self.queues[queue].timeline)? };
        Ok(value)
    }

    /// Waits until any of `semaphores` reaches its corresponding value in `values`.
    pub(crate) fn wait_any(&self, semaphores: &[vk::Semaphore], values: &[u64]) -> Result<()> {
        let info = vk::SemaphoreWaitInfo::default()
            .flags(vk::SemaphoreWaitFlags::ANY)
            .semaphores(semaphores)
            .values(values);
        unsafe { self.device.wait_semaphores(&info, u64::MAX)? };
        Ok(())
    }

    pub(crate) fn create_timeline_semaphore(&self, initial: u64) -> Result<vk::Semaphore> {
        let mut kind = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(initial);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
        Ok(unsafe { self.device.create_semaphore(&info, None)? })
    }

    pub(crate) fn signal_timeline(&self, semaphore: vk::Semaphore, value: u64) -> Result<()> {
        let info = vk::SemaphoreSignalInfo::default().semaphore(semaphore).value(value);
        unsafe { self.device.signal_semaphore(&info)? };
        Ok(())
    }

    pub(crate) fn destroy_semaphore(&self, semaphore: vk::Semaphore) {
        unsafe { self.device.destroy_semaphore(semaphore, None) };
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
                if let Some(old) = rest.remove(&key) {
                    let mut at = old.at;
                    while at < BLOCK_SIZE {
                        let align = if at == 0 { BLOCK_SIZE } else { 1u64 << at.trailing_zeros() };
                        let chunk = align.min(1u64 << (BLOCK_SIZE - at).ilog2()).min(MAX_PART_SIZE);
                        if chunk < MIN_PART_SIZE {
                            break;
                        }
                        let mut memory = old.memory;
                        memory.offset = at;
                        if !memory.data.is_null() {
                            memory.data = unsafe { memory.data.add(at as usize) };
                        }
                        free.entry((key, chunk)).or_default().push((memory, old.properties));
                        at += chunk;
                    }
                }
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
    /// All that commands on this kind of queue can do with a buffer
    pub any_access: Access,
    /// All writes that commands on this kind of queue can produce
    pub all_writes: Access,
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
    pub(crate) queue: usize,
    pub(crate) number: u64,
}

/// Command buffers whose memory is used again when they are complete.
pub(crate) struct Submission {
    context: Arc<Context>,
    pool: vk::CommandPool,
    any_access: Access,
    all_writes: Access,
    /// `TIMESTAMPS` queries; null if the queue does not support them.
    queries: vk::QueryPool,
    buffers: Vec<vk::CommandBuffer>,
    used: usize,
    /// The last one on each queue
    last: Vec<Point>,
}

impl Submission {
    pub fn new(context: &Arc<Context>) -> Result<Self> {
        Self::with_family(
            context,
            context.families[0],
            ANY_ACCESS,
            ALL_WRITES,
            context.timestamp_bits != 0,
        )
    }

    /// For [`Context::copy_queue`].
    pub fn for_copies(context: &Arc<Context>) -> Result<Self> {
        Self::with_family(context, context.families[1], COPY_ACCESS, TRANSFER_WRITE, false)
    }

    fn with_family(
        context: &Arc<Context>,
        family: u32,
        any_access: Access,
        all_writes: Access,
        has_timestamps: bool,
    ) -> Result<Self> {
        let mut new = Self {
            context: context.clone(),
            pool: vk::CommandPool::null(),
            any_access,
            all_writes,
            queries: vk::QueryPool::null(),
            buffers: Vec::new(),
            used: 0,
            last: Vec::new(),
        };
        let device = &context.device;
        let info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family)
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);
        new.pool = unsafe { device.create_command_pool(&info, None)? };
        if has_timestamps {
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(TIMESTAMPS as u32);
            new.queries = unsafe { device.create_query_pool(&info, None)? };
        }
        Ok(new)
    }

    /// Waits until everything is complete and makes room for new commands.
    pub fn reset(&mut self) -> Result<()> {
        self.last.iter().try_for_each(|&point| self.context.wait(point))?;
        let flags = vk::CommandPoolResetFlags::empty();
        unsafe { self.context.device.reset_command_pool(self.pool, flags)? };
        self.used = 0;
        self.last.clear();
        Ok(())
    }

    pub fn print_marks(&self, name: &str, names: &[String]) -> Result<()> {
        if self.queries == vk::QueryPool::null() || names.is_empty() { return Ok(()); }
        let mut ticks = vec![0u64; names.len()];
        let flags = vk::QueryResultFlags::TYPE_64;
        unsafe { self.context.device.get_query_pool_results(self.queries, 16, &mut ticks, flags)? };
        let ms = f64::from(self.context.limits.timestamp_period) / 1e6;
        let parts: Vec<String> = (1..names.len()).filter(|&i| names[i] != "begin").map(|i| format!("{}={:.3}", names[i], (ticks[i] - ticks[i - 1]) as f64 * ms)).collect();
        eprintln!("P {} {name} {}", crate::timers::HINT.get(), parts.join(" "));
        Ok(())
    }

    pub fn print_times(&self, name: &str, count: usize) -> Result<()> {
        if self.queries == vk::QueryPool::null() || count == 0 { return Ok(()); }
        let mut ticks = vec![0u64; count + 2];
        let flags = vk::QueryResultFlags::TYPE_64;
        unsafe { self.context.device.get_query_pool_results(self.queries, 0, &mut ticks, flags)? };
        let ms = f64::from(self.context.limits.timestamp_period) / 1e6;
        let points: Vec<u64> = [ticks[0]].into_iter().chain(ticks[2..].iter().copied()).chain([ticks[1]]).collect();
        let parts: Vec<String> = points.windows(2).map(|p| format!("{:.2}", (p[1] - p[0]) as f64 * ms)).collect();
        eprintln!("P {} {name} {}", crate::timers::HINT.get(), parts.join(" "));
        Ok(())
    }

    /// Waits until everything that was submitted since the last reset is complete.
    pub fn wait(&self) -> Result<()> {
        let t = crate::timers::now();
        self.last.iter().try_for_each(|&point| self.context.wait(point))?;
        crate::timers::span("wait", t);
        if self.queries != vk::QueryPool::null() && self.used > 0 {
            let mut ticks = vec![0u64; 2 * self.used.min(8)];
            let flags = vk::QueryResultFlags::TYPE_64;
            unsafe { self.context.device.get_query_pool_results(self.queries, 0, &mut ticks, flags)? };
            let ms = f64::from(self.context.limits.timestamp_period) / 1e6;
            for t in ticks.chunks(2) {
                eprintln!("G {} {:.3} {:.3}", crate::timers::HINT.get(), t[0] as f64 * ms, t[1] as f64 * ms);
            }
        }
        Ok(())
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
        let commands = Commands {
            raw: self.buffers[self.used],
            queries: self.queries,
            any_access: self.any_access,
            all_writes: self.all_writes,
        };
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe { device.begin_command_buffer(commands.raw, &begin)? };
        if self.used == 0 && self.queries != vk::QueryPool::null() {
            let count = TIMESTAMPS as u32;
            unsafe { device.cmd_reset_query_pool(commands.raw, self.queries, 0, count) };
        }
        barrier(device, commands, self.all_writes, self.any_access);
        let q = 2 * self.used as u32;
        if q < 16 { self.context.write_timestamp(commands, q); }
        record(commands);
        if q < 16 { self.context.write_timestamp(commands, q + 1); }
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

/// Calls `list` again while its result is incomplete. On Windows, even counting the extensions of
/// instances can fail that way while other threads open Vulkan, and ash does not repeat that.
fn complete<T>(mut list: impl FnMut() -> ash::prelude::VkResult<T>) -> ash::prelude::VkResult<T> {
    const ATTEMPTS: usize = 100;
    for _ in 1..ATTEMPTS {
        match list() {
            Err(vk::Result::INCOMPLETE) => std::thread::yield_now(),
            result => return result,
        }
    }
    list()
}

/// Prefers discrete over integrated over other devices. `filter` restricts the
/// choice to devices whose name contains its value; `None` accepts every device.
fn select_device(
    instance: &ash::Instance,
    filter: Option<&str>,
    required_extensions: &[*const c_char],
    require_graphics: bool,
) -> Result<(vk::PhysicalDevice, u32)> {
    let wanted = filter.unwrap_or_default().to_lowercase();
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
        if !required_extensions.is_empty() {
            let supported = unsafe { instance.enumerate_device_extension_properties(physical)? };
            let all_present = required_extensions.iter().all(|&name| {
                let wanted = unsafe { CStr::from_ptr(name) };
                supported.iter().any(|e| e.extension_name_as_c_str().ok() == Some(wanted))
            });
            if !all_present {
                continue;
            }
        }
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut features2 =
            vk::PhysicalDeviceFeatures2::default().push_next(&mut v13).push_next(&mut v12);
        unsafe { instance.get_physical_device_features2(physical, &mut features2) };
        if v13.synchronization2 != vk::TRUE
            || v12.timeline_semaphore != vk::TRUE
            || v12.buffer_device_address != vk::TRUE
            || v12.vulkan_memory_model != vk::TRUE
        {
            continue;
        }
        let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        // More queues let independent frames overlap. If there are as many, one without
        // graphics does not compete with the desktop unless graphics is required.
        let required_flags = if require_graphics {
            vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS
        } else {
            vk::QueueFlags::COMPUTE
        };
        let has_required = |f: &vk::QueueFamilyProperties| {
            f.queue_count > 0 && f.queue_flags.contains(required_flags)
        };
        let wanted = std::env::var("AV2_QUEUE_FAMILY").ok().and_then(|i| i.parse::<usize>().ok());
        let is_usable = |&i: &usize| has_required(&families[i]) && wanted.is_none_or(|w| w == i);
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

/// The family of a queue that can only copy, which works while the others run shaders.
fn copy_family(families: &[vk::QueueFamilyProperties]) -> Option<u32> {
    use vk::QueueFlags as Q;
    let is_usable = |family: &vk::QueueFamilyProperties| {
        let others = Q::GRAPHICS | Q::COMPUTE | Q::VIDEO_DECODE_KHR | Q::VIDEO_ENCODE_KHR;
        let flags = family.queue_flags;
        family.queue_count > 0 && flags.contains(Q::TRANSFER) && !flags.intersects(others)
    };
    families.iter().position(is_usable).map(|i| i as u32)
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
/// The part of [`ANY_ACCESS`] that a queue without shaders allows.
const COPY_ACCESS: Access = (
    vk::PipelineStageFlags2::ALL_TRANSFER,
    vk::AccessFlags2::from_raw(
        vk::AccessFlags2::TRANSFER_READ.as_raw() | vk::AccessFlags2::TRANSFER_WRITE.as_raw(),
    ),
);
/// Writes of storage buffers by compute shaders.
pub(crate) const SHADER_WRITE: Access =
    (vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE);
/// Writes of transfer commands (copy, fill).
pub(crate) const TRANSFER_WRITE: Access =
    (vk::PipelineStageFlags2::ALL_TRANSFER, vk::AccessFlags2::TRANSFER_WRITE);
/// The writes of all earlier commands on compute+transfer queues as the source of a barrier.
/// Transfer-only queues use [`TRANSFER_WRITE`] instead because `ALL_COMMANDS` on those queues
/// does not include shader stages (cross-queue writes are made available and visible by the
/// timeline semaphore signal/wait).
pub(crate) const ALL_WRITES: Access = (
    vk::PipelineStageFlags2::ALL_COMMANDS,
    vk::AccessFlags2::from_raw(
        vk::AccessFlags2::SHADER_STORAGE_WRITE.as_raw() | vk::AccessFlags2::TRANSFER_WRITE.as_raw(),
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

/// A buffer in device memory with another one that the host can use, for data that shaders read or
/// write often.
pub(crate) struct Staged<T: Copy> {
    host: Option<Buffer<T>>,
    device: Option<Buffer<T>>,
}

impl<T: Copy> Default for Staged<T> {
    fn default() -> Self {
        Self { host: None, device: None }
    }
}

impl<T: Copy> Staged<T> {
    /// Makes room for `len` values that the host writes (`MemoryUse::Upload`) or reads
    /// (`MemoryUse::Readback`).
    pub fn reserve(
        &mut self,
        context: &Arc<Context>,
        len: usize,
        host_use: MemoryUse,
    ) -> Result<StagedParts<'_, T>> {
        let host = Buffer::reserve(&mut self.host, context, len, host_use)?;
        let device = Buffer::reserve(&mut self.device, context, len, MemoryUse::Device)?;
        Ok(StagedParts { host, device: device.raw, len })
    }

    /// Makes a copy of `data` that commands can put into device memory.
    pub fn upload(&mut self, context: &Arc<Context>, data: &[T]) -> Result<StagedParts<'_, T>> {
        let parts = self.reserve(context, data.len(), MemoryUse::Upload)?;
        parts.host.write(0, data);
        Ok(parts)
    }
}

/// The first `len` values of [`Staged`]
pub(crate) struct StagedParts<'a, T: Copy> {
    pub host: &'a mut Buffer<T>,
    /// What shaders use
    pub device: vk::Buffer,
    len: usize,
}

impl<T: Copy> StagedParts<'_, T> {
    fn size(&self) -> u64 {
        (self.len * size_of::<T>()) as u64
    }

    pub fn to_device(&self, context: &Context, commands: Commands) {
        context.copy_buffer(commands, self.host.raw, self.device, self.size());
    }

    /// Like `to_host` for some of the values.
    pub fn range_to_host(&self, context: &Context, commands: Commands, range: Range<usize>) {
        let size = size_of::<T>();
        let bytes = (range.start * size) as u64..(range.end * size) as u64;
        context.copy_ranges(commands, self.device, self.host.raw, std::iter::once(bytes));
        barrier(&context.device, commands, TRANSFER_WRITE, HOST_READ);
    }

    pub fn to_host(&self, context: &Context, commands: Commands) {
        context.copy_buffer(commands, self.device, self.host.raw, self.size());
        barrier(&context.device, commands, TRANSFER_WRITE, HOST_READ);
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
    pub(crate) memory_use: MemoryUse,
    coherent: bool,
    data: *mut T,
    pub(crate) capacity: usize,
}

// The mapped memory belongs to the buffer. Writing to it needs a mutable reference.
unsafe impl<T: Copy + Send> Send for Buffer<T> {}
unsafe impl<T: Copy + Sync> Sync for Buffer<T> {}

impl<T: Copy> Buffer<T> {
    pub fn new(context: &Arc<Context>, capacity: usize, memory_use: MemoryUse) -> Result<Self> {
        if size_of::<T>() == 0 {
            return Err(Error::Limit("zero-sized buffer"));
        }
        if memory_use != MemoryUse::Device
            && align_of::<T>() > context.limits.min_memory_map_alignment
        {
            return Err(Error::Limit("minMemoryMapAlignment"));
        }
        let size = (capacity as u64)
            .checked_mul(size_of::<T>() as u64)
            .ok_or(Error::Limit("maxStorageBufferRange"))?
            .max(4);
        if size > u64::from(context.limits.max_storage_buffer_range) {
            return Err(Error::Limit("maxStorageBufferRange"));
        }
        let device = &context.device;
        let mut info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let families = context.families;
        if families[0] != families[1] && memory_use != MemoryUse::Upload {
            info = info.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&families);
        }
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
            if size_of::<T>() == 0 {
                return Err(Error::Limit("zero-sized buffer"));
            }
            // Free the old memory first.
            *slot = None;
            // Leave room to grow, so that varying sizes settle on one allocation.
            let limit = context.limits.max_storage_buffer_range as usize / size_of::<T>();
            let capacity = len.checked_next_power_of_two().unwrap_or(limit).min(limit).max(len);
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

    /// The first `len` values, to be written. Reading them is slow, and they can be anything.
    pub(crate) fn slice_mut(&mut self, len: usize) -> &mut [T] {
        assert!(!self.data.is_null() && self.coherent, "this is an upload buffer");
        assert!(len <= self.capacity);
        // As for `write`
        unsafe { std::slice::from_raw_parts_mut(self.data, len) }
    }

    /// The first `len` values, which the device or the host must have written and a barrier
    /// made available to the host. The device must not write to them in the meantime.
    pub(crate) fn slice(&self, len: usize) -> Result<&[T]> {
        self.slice_range(0..len)
    }

    /// A subrange of mapped values, after invalidating non-coherent memory if needed.
    /// The device must not write to this range in the meantime.
    pub(crate) fn slice_range(&self, range: Range<usize>) -> Result<&[T]> {
        assert!(!self.data.is_null() && range.start <= range.end && range.end <= self.capacity);
        self.invalidate()?;
        Ok(unsafe { std::slice::from_raw_parts(self.data.add(range.start), range.len()) })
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
        unsafe {
            self.context.device.destroy_buffer(self.raw, None);
            match self.part.take() {
                Some((key, part)) => self.context.blocks().free.entry(key).or_default().push(part),
                None => self.context.device.free_memory(self.memory, None),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incomplete_lists_are_read_again() {
        let mut results = vec![Ok(14), Err(vk::Result::INCOMPLETE), Err(vk::Result::INCOMPLETE)];
        assert_eq!(complete(|| results.pop().unwrap()), Ok(14));
        let lost = vk::Result::ERROR_INITIALIZATION_FAILED;
        let mut results = vec![Ok(14), Err(lost)];
        assert_eq!(complete(|| results.pop().unwrap()), Err(lost));
        assert_eq!(complete(|| Err::<(), _>(vk::Result::INCOMPLETE)), Err(vk::Result::INCOMPLETE));
    }
}
