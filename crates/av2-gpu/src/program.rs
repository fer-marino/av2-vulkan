use crate::{Context, Result};
use ash::vk;
use std::{ops::Range, sync::Arc};

/// Compute shaders that share storage buffers and push constants. Buffer `i` has
/// binding `i`. All shaders have the entry point `main`.
pub(crate) struct Program {
    context: Arc<Context>,
    bindings: usize,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    pipelines: Vec<vk::Pipeline>,
}

/// The SPIR-V of a shader that the build script compiled.
macro_rules! shader {
    ($name:literal) => {
        &include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"))[..]
    };
}
pub(crate) use shader;

impl Program {
    pub fn new(
        context: &Arc<Context>,
        bindings: usize,
        push_size: usize,
        shaders: &[&[u8]],
    ) -> Result<Self> {
        let mut program = Self {
            context: context.clone(),
            bindings,
            set_layout: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pool: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
            pipelines: Vec::new(),
        };
        // `program` destroys whatever was created if a later step fails.
        let device = &context.device;
        let storage = vk::DescriptorType::STORAGE_BUFFER;
        let layout_bindings: Vec<_> = (0..bindings as u32)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(storage)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&layout_bindings);
        program.set_layout = unsafe { device.create_descriptor_set_layout(&info, None)? };
        let set_layouts = [program.set_layout];
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(push_size as u32)];
        let info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push);
        program.layout = unsafe { device.create_pipeline_layout(&info, None)? };
        let sizes =
            [vk::DescriptorPoolSize::default().ty(storage).descriptor_count(bindings as u32)];
        let info = vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes);
        program.pool = unsafe { device.create_descriptor_pool(&info, None)? };
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(program.pool)
            .set_layouts(&set_layouts);
        program.set = unsafe { device.allocate_descriptor_sets(&info)?[0] };

        for spirv in shaders {
            let code = ash::util::read_spv(&mut std::io::Cursor::new(spirv))
                .expect("the build script produces valid SPIR-V");
            let info = vk::ShaderModuleCreateInfo::default().code(&code);
            let module = unsafe { device.create_shader_module(&info, None)? };
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let info =
                [vk::ComputePipelineCreateInfo::default().stage(stage).layout(program.layout)];
            let cache = vk::PipelineCache::null();
            let created = unsafe { device.create_compute_pipelines(cache, &info, None) };
            unsafe { device.destroy_shader_module(module, None) };
            program.pipelines.push(created.map_err(|(_, e)| e)?[0]);
        }
        Ok(program)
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
    pub fn bind(&self, commands: vk::CommandBuffer, shader: usize) {
        let compute = vk::PipelineBindPoint::COMPUTE;
        let device = &self.context.device;
        unsafe {
            device.cmd_bind_pipeline(commands, compute, self.pipelines[shader]);
            device.cmd_bind_descriptor_sets(commands, compute, self.layout, 0, &[self.set], &[]);
        }
    }

    /// Writes push constants, starting at 32-bit word `at`.
    pub fn push(&self, commands: vk::CommandBuffer, at: usize, values: &[i32]) {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let stage = vk::ShaderStageFlags::COMPUTE;
        let offset = at as u32 * 4;
        unsafe {
            self.context.device.cmd_push_constants(commands, self.layout, stage, offset, &bytes);
        }
    }

    /// Runs one workgroup for each item of a range. The shader adds the first push
    /// constant to the index of the workgroup.
    pub fn dispatch_range(&self, commands: vk::CommandBuffer, items: Range<usize>) {
        let max_groups = self.context.limits.max_compute_work_group_count[0] as usize;
        let mut first = items.start;
        while first < items.end {
            let groups = (items.end - first).min(max_groups);
            self.push(commands, 0, &[first as i32]);
            self.dispatch(commands, (groups, 1));
            first += groups;
        }
    }

    pub fn dispatch(&self, commands: vk::CommandBuffer, groups: (usize, usize)) {
        unsafe {
            self.context.device.cmd_dispatch(commands, groups.0 as u32, groups.1 as u32, 1);
        }
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        let device = &self.context.device;
        unsafe {
            for &pipeline in &self.pipelines {
                device.destroy_pipeline(pipeline, None);
            }
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}
