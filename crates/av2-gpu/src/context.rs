use crate::Result;
use ash::{ext, vk};
use std::{
    ffi::c_void,
    sync::{
        atomic::{AtomicU32, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

#[derive(Debug)]
pub enum Error {
    /// The Vulkan loader is not installed.
    Loader(ash::LoadingError),
    NoDevice,
    /// No memory type has the required properties.
    NoMemoryType,
    /// The size of a request exceeds a limit of the device.
    Limit(&'static str),
    Vulkan(vk::Result),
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
            Self::NoMemoryType => f.write_str("no suitable Vulkan memory type"),
            Self::Limit(what) => write!(f, "device limit exceeded: {what}"),
            Self::Vulkan(e) => write!(f, "Vulkan error: {e}"),
        }
    }
}

impl std::error::Error for Error {}

/// How long a submission took.
#[derive(Clone, Copy, Debug, Default)]
pub struct RunTime {
    /// Between timestamps at the start and end of the commands, if the queue
    /// supports them. Excludes submission overhead.
    pub gpu: Option<Duration>,
    /// Host time from the submission until the queue is idle.
    pub submit: Duration,
}

/// A Vulkan device with one compute queue.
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
    pub(crate) device: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    /// Two timestamps; null if the queue does not support them.
    queries: vk::QueryPool,
    timestamp_bits: u32,
    last_run: Mutex<RunTime>,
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
            .api_version(vk::API_VERSION_1_1);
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
        let priorities = [1.0];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities)];
        let device_info = vk::DeviceCreateInfo::default().queue_create_infos(&queues);
        let device = match unsafe { instance.create_device(physical, &device_info, None) } {
            Ok(device) => device,
            Err(e) => {
                unsafe { instance.destroy_instance(None) };
                return Err(e.into());
            }
        };
        let queue = unsafe { device.get_device_queue(family, 0) };
        let mut context = Self {
            memory: unsafe { instance.get_physical_device_memory_properties(physical) },
            limits: properties.limits,
            name: device_name(&properties),
            _entry: entry,
            instance,
            debug: None,
            validation_errors,
            device,
            queue,
            pool: vk::CommandPool::null(),
            queries: vk::QueryPool::null(),
            timestamp_bits: families[family as usize].timestamp_valid_bits,
            last_run: Mutex::default(),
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
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family)
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);
        context.pool = unsafe { context.device.create_command_pool(&pool_info, None)? };
        if context.timestamp_bits != 0 {
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(2);
            context.queries = unsafe { context.device.create_query_pool(&info, None)? };
        }
        Ok(Arc::new(context))
    }

    pub fn device_name(&self) -> &str {
        &self.name
    }

    pub fn validation_errors(&self) -> u32 {
        self.validation_errors.load(Ordering::Relaxed)
    }

    /// The time of the last submission that succeeded.
    pub fn last_run(&self) -> RunTime {
        *self.last_run.lock().unwrap()
    }

    /// Records commands, submits them and waits until they finish.
    ///
    /// Not safe for concurrent use of one context; the decoder will replace this
    /// with a ring of in-flight frames.
    pub(crate) fn run(&self, record: impl FnOnce(vk::CommandBuffer)) -> Result<()> {
        let device = &self.device;
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.pool)
            .command_buffer_count(1);
        let commands = unsafe { device.allocate_command_buffers(&info)? };
        let timed = self.queries != vk::QueryPool::null();
        let submit = || -> std::result::Result<RunTime, vk::Result> {
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            unsafe {
                device.begin_command_buffer(commands[0], &begin)?;
                if timed {
                    let stage = vk::PipelineStageFlags::TOP_OF_PIPE;
                    device.cmd_reset_query_pool(commands[0], self.queries, 0, 2);
                    device.cmd_write_timestamp(commands[0], stage, self.queries, 0);
                }
                record(commands[0]);
                if timed {
                    let stage = vk::PipelineStageFlags::BOTTOM_OF_PIPE;
                    device.cmd_write_timestamp(commands[0], stage, self.queries, 1);
                }
                device.end_command_buffer(commands[0])?;
                let submits = [vk::SubmitInfo::default().command_buffers(&commands)];
                let start = Instant::now();
                device.queue_submit(self.queue, &submits, vk::Fence::null())?;
                device.queue_wait_idle(self.queue)?;
                let submit = start.elapsed();
                let mut gpu = None;
                if timed {
                    let mut ticks = [0u64; 2];
                    let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT;
                    device.get_query_pool_results(self.queries, 0, &mut ticks, flags)?;
                    // Timestamps wrap at their number of valid bits.
                    let mask = u64::MAX >> (64 - self.timestamp_bits);
                    let elapsed = ticks[1].wrapping_sub(ticks[0]) & mask;
                    let nanos = elapsed as f64 * f64::from(self.limits.timestamp_period);
                    gpu = Some(Duration::from_nanos(nanos as u64));
                }
                Ok(RunTime { gpu, submit })
            }
        };
        let result = submit();
        unsafe { device.free_command_buffers(self.pool, &commands) };
        *self.last_run.lock().unwrap() = result?;
        Ok(())
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_query_pool(self.queries, None);
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            if let Some((debug, messenger)) = &self.debug {
                debug.destroy_debug_utils_messenger(*messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

fn device_name(p: &vk::PhysicalDeviceProperties) -> String {
    p.device_name_as_c_str().unwrap_or(c"?").to_string_lossy().into()
}

/// Prefers discrete over integrated over other devices. `AV2_GPU` restricts the
/// choice to devices whose name contains its value.
fn select_device(instance: &ash::Instance) -> Result<(vk::PhysicalDevice, u32)> {
    let wanted = std::env::var("AV2_GPU").unwrap_or_default().to_lowercase();
    let mut best: Option<(u32, vk::PhysicalDevice, u32)> = None;
    for physical in unsafe { instance.enumerate_physical_devices()? } {
        let properties = unsafe { instance.get_physical_device_properties(physical) };
        if properties.api_version < vk::API_VERSION_1_1
            || !device_name(&properties).to_lowercase().contains(&wanted)
        {
            continue;
        }
        let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        let family = families.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE));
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
    best.map(|(_, physical, family)| (physical, family)).ok_or(Error::NoDevice)
}

/// A host-visible storage buffer of `T`, in device memory where that is mappable.
pub struct Buffer<T: Copy> {
    context: Arc<Context>,
    pub(crate) raw: vk::Buffer,
    memory: vk::DeviceMemory,
    data: *mut T,
    len: usize,
}

impl<T: Copy> Buffer<T> {
    pub fn from_slice(context: &Arc<Context>, data: &[T]) -> Result<Self> {
        let size = (std::mem::size_of_val(data) as u64).max(4);
        if size > u64::from(context.limits.max_storage_buffer_range) {
            return Err(Error::Limit("maxStorageBufferRange"));
        }
        let device = &context.device;
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let raw = unsafe { device.create_buffer(&info, None)? };
        // Dropping this on an error path frees what exists; null handles are ignored.
        let mut buffer = Self {
            context: context.clone(),
            raw,
            memory: vk::DeviceMemory::null(),
            data: std::ptr::null_mut(),
            len: data.len(),
        };
        let needs = unsafe { device.get_buffer_memory_requirements(raw) };
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let find = |flags| {
            context.memory.memory_types_as_slice().iter().enumerate().position(|(i, t)| {
                needs.memory_type_bits & 1 << i != 0 && t.property_flags.contains(flags)
            })
        };
        let index = find(host | vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .or_else(|| find(host))
            .ok_or(Error::NoMemoryType)?;
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(needs.size)
            .memory_type_index(index as u32);
        unsafe {
            buffer.memory = device.allocate_memory(&info, None)?;
            device.bind_buffer_memory(raw, buffer.memory, 0)?;
            buffer.data = device
                .map_memory(buffer.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())?
                .cast();
            std::ptr::copy_nonoverlapping(data.as_ptr(), buffer.data, data.len());
        }
        Ok(buffer)
    }

    pub fn to_vec(&self) -> Vec<T> {
        // The memory is mapped and coherent, holds `len` initialised values, and
        // no GPU work is pending because Context::run waits.
        unsafe { std::slice::from_raw_parts(self.data, self.len) }.to_vec()
    }
}

impl<T: Copy> Drop for Buffer<T> {
    fn drop(&mut self) {
        unsafe {
            self.context.device.destroy_buffer(self.raw, None);
            self.context.device.free_memory(self.memory, None);
        }
    }
}
