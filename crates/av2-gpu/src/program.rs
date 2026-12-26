use crate::{context::Commands, Context, Result};
use ash::vk;
use std::{collections::HashMap, ops::Range, sync::Arc};

/// Compute shaders that share storage buffers and push constants. Buffer `i` has
/// binding `i`. All shaders have the entry point `main`.
pub(crate) struct Program {
    context: Arc<Context>,
    bindings: usize,
    layout: Layout,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    pipelines: Vec<vk::Pipeline>,
}

/// SPIR-V that the build script compiled.
#[derive(Clone, Copy)]
pub(crate) struct Shader {
    pub name: &'static str,
    pub code: &'static [u8],
}

macro_rules! shader {
    ($name:literal) => {
        crate::program::Shader {
            name: $name,
            code: include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")),
        }
    };
}
pub(crate) use shader;

#[derive(Clone, Copy, Default)]
struct Layout {
    set: vk::DescriptorSetLayout,
    pipeline: vk::PipelineLayout,
}

/// Layouts and pipelines, which all programs of a context share.
#[derive(Default)]
pub(crate) struct Pipelines {
    /// By number of bindings and size of the push constants.
    layouts: HashMap<(usize, usize), Layout>,
    /// By layout, shader and specialization constants.
    pipelines: HashMap<(vk::PipelineLayout, &'static str, Vec<u32>), vk::Pipeline>,
}

impl Pipelines {
    fn layout(&mut self, device: &ash::Device, bindings: usize, push: usize) -> Result<Layout> {
        if let Some(&layout) = self.layouts.get(&(bindings, push)) {
            return Ok(layout);
        }
        let compute = vk::ShaderStageFlags::COMPUTE;
        let binding = |i| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(compute)
        };
        let layout_bindings: Vec<_> = (0..bindings as u32).map(binding).collect();
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&layout_bindings);
        let sets = [unsafe { device.create_descriptor_set_layout(&info, None)? }];
        let push_range = [vk::PushConstantRange::default().stage_flags(compute).size(push as u32)];
        let info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&sets)
            .push_constant_ranges(&push_range);
        let layout = unsafe { device.create_pipeline_layout(&info, None) };
        let pipeline = layout.inspect_err(|_| unsafe {
            device.destroy_descriptor_set_layout(sets[0], None);
        })?;
        let layout = Layout { set: sets[0], pipeline };
        self.layouts.insert((bindings, push), layout);
        Ok(layout)
    }

    /// `constants` are the values of the specialization constants from 0 on.
    fn pipeline(
        &mut self,
        device: &ash::Device,
        layout: vk::PipelineLayout,
        shader: Shader,
        constants: &[u32],
    ) -> Result<vk::Pipeline> {
        let key = (layout, shader.name, constants.to_vec());
        if let Some(&pipeline) = self.pipelines.get(&key) {
            return Ok(pipeline);
        }
        let code = ash::util::read_spv(&mut std::io::Cursor::new(shader.code))
            .expect("the build script produces valid SPIR-V");
        let info = vk::ShaderModuleCreateInfo::default().code(&code);
        let module = unsafe { device.create_shader_module(&info, None)? };
        let data: Vec<u8> = constants.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let entry = |i| vk::SpecializationMapEntry::default().constant_id(i).offset(i * 4).size(4);
        let entries: Vec<_> = (0..constants.len() as u32).map(entry).collect();
        let specialization = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main")
            .specialization_info(&specialization);
        let info = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout)
            .flags(vk::PipelineCreateFlags::DISPATCH_BASE)];
        let cache = vk::PipelineCache::null();
        let created = unsafe { device.create_compute_pipelines(cache, &info, None) };
        unsafe { device.destroy_shader_module(module, None) };
        let pipeline = created.map_err(|(_, e)| e)?[0];
        self.pipelines.insert(key, pipeline);
        Ok(pipeline)
    }

    /// Destroys everything. Nothing may be in use.
    pub fn destroy(&mut self, device: &ash::Device) {
        for (_, pipeline) in self.pipelines.drain() {
            unsafe { device.destroy_pipeline(pipeline, None) };
        }
        for (_, layout) in self.layouts.drain() {
            unsafe {
                device.destroy_pipeline_layout(layout.pipeline, None);
                device.destroy_descriptor_set_layout(layout.set, None);
            }
        }
    }
}

impl Program {
    pub fn new(
        context: &Arc<Context>,
        bindings: usize,
        push_size: usize,
        shaders: &[Shader],
    ) -> Result<Self> {
        let device = &context.device;
        let layout = context.pipelines().layout(device, bindings, push_size)?;
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(bindings as u32)];
        let info = vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes);
        let pool = unsafe { device.create_descriptor_pool(&info, None)? };
        // `program` destroys the pool if a later step fails.
        let mut program = Self {
            context: context.clone(),
            bindings,
            layout,
            pool,
            set: vk::DescriptorSet::null(),
            pipelines: Vec::new(),
        };
        let set_layouts = [layout.set];
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&set_layouts);
        program.set = unsafe { device.allocate_descriptor_sets(&info)?[0] };
        for &shader in shaders {
            program.add(shader, &[])?;
        }
        Ok(program)
    }

    /// Adds a shader with values for its specialization constants. Returns its index.
    pub fn add(&mut self, shader: Shader, constants: &[u32]) -> Result<usize> {
        let context = &self.context;
        let mut pipelines = context.pipelines();
        let layout = self.layout.pipeline;
        self.pipelines.push(pipelines.pipeline(&context.device, layout, shader, constants)?);
        Ok(self.pipelines.len() - 1)
    }

    /// Selects the buffers of later submissions. No submission may be running.
    pub fn set_buffers(&self, buffers: &[vk::Buffer]) {
        assert_eq!(buffers.len(), self.bindings);
        let infos: Vec<_> = buffers
            .iter()
            .map(|&b| [vk::DescriptorBufferInfo::default().buffer(b).range(vk::WHOLE_SIZE)])
            .collect();
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        unsafe { self.context.device.update_descriptor_sets(&writes, &[]) };
    }

    /// Selects a shader and the buffers for the dispatches that follow.
    pub fn bind(&self, commands: Commands, shader: usize) {
        let compute = vk::PipelineBindPoint::COMPUTE;
        let device = &self.context.device;
        unsafe {
            device.cmd_bind_pipeline(commands.raw, compute, self.pipelines[shader]);
            device.cmd_bind_descriptor_sets(
                commands.raw,
                compute,
                self.layout.pipeline,
                0,
                &[self.set],
                &[],
            );
        }
    }

    /// Writes push constants, starting at 32-bit word `at`.
    pub fn push(&self, commands: Commands, at: usize, values: &[i32]) {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let stage = vk::ShaderStageFlags::COMPUTE;
        let offset = at as u32 * 4;
        unsafe {
            self.context.device.cmd_push_constants(
                commands.raw,
                self.layout.pipeline,
                stage,
                offset,
                &bytes,
            );
        }
    }

    /// Runs one workgroup for each item of a range. The shader adds the first push
    /// constant to the index of the workgroup.
    pub fn dispatch_range(&self, commands: Commands, items: Range<usize>) {
        let max_groups = self.context.limits.max_compute_work_group_count[0] as usize;
        let mut first = items.start;
        while first < items.end {
            let groups = (items.end - first).min(max_groups);
            self.push(commands, 0, &[first as i32]);
            self.dispatch(commands, (groups, 1));
            first += groups;
        }
    }

    /// Runs the workgroups in some of the rows that [`Program::dispatch`] would run.
    pub fn dispatch_rows(&self, commands: Commands, columns: usize, rows: Range<usize>) {
        let (first, count) = (rows.start as u32, rows.len() as u32);
        if count > 0 {
            let device = &self.context.device;
            unsafe {
                device.cmd_dispatch_base(commands.raw, 0, first, 0, columns as u32, count, 1)
            };
        }
    }

    pub fn dispatch(&self, commands: Commands, groups: (usize, usize)) {
        unsafe {
            self.context.device.cmd_dispatch(commands.raw, groups.0 as u32, groups.1 as u32, 1);
        }
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        unsafe { self.context.device.destroy_descriptor_pool(self.pool, None) };
    }
}
