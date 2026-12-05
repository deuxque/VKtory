//! The present downscale: the title's finished frame (3840x2160 R8G8B8A8_UNORM) shrunk into the
//! letterboxed window rectangle by a compute AREA filter (shaders/present_scale.comp) instead of
//! one bilinear `vkCmdBlitImage`, which reads 2x2 source pixels per output pixel and so skips
//! source pixels at any shrink above 2x (aliasing, shimmer at fences and foliage).
//!
//! The filter writes into an intermediate image of ours, sized to the letterbox rectangle (the
//! swapchain image need not support STORAGE); present.rs then copies it 1:1 into the swapchain
//! image (and the held copy) at the letterbox offset. This runs after the title's finished,
//! console-parity output: it changes how that picture is shrunk for the window, not what the title
//! renders.
//!
//! Transfer function (rule 6): the title's SDR output is display-encoded (sRGB-like) values in a
//! UNORM image, and the old blit passed those numbers straight to the UNORM swapchain. The filter
//! averages in linear light: UNORM sources are decoded with the sRGB curve first, `_SRGB` formats
//! are decoded by the sampler, and the result is encoded again. The piecewise sRGB curve is used
//! as the stand-in for the console's display gamma; the error against a pure 2.2 or 2.4 power is
//! a fraction of an 8-bit step after the averaging and does not change the shape of the result.
//! Float sources are taken as already linear and averaged as they are (the old blit passed them
//! through unchanged too; no float source has been presented so far). A 10-bit source (HDR10 would
//! be PQ, not sRGB) is not handled specially: it is treated like UNORM and counted in the log
//! line; none has been presented so far.
//!
//! Build input: shaders/present_scale.spv is gitignored like the other .spv files; make it with
//! `glslc --target-env=vulkan1.2 shaders/present_scale.comp -o shaders/present_scale.spv` (the loop in
//! brief-common.md compiles every shaders/*.comp the same way).
//!
//! The A/B switch `VKB_PRESENT_BLIT` (the old bilinear blit for every shrink) was removed in the merge
//! (rule 28): the user played the filtered picture on their own screen (test-1129b, 2026-11-29), its
//! removal condition. The blit stays for what the filter does not cover (same size, enlargement, a
//! source it cannot read, a filter that could not be made).
use crate::dev::Dev;
use ash::vk;

const SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/present_scale.spv"));

#[repr(C)]
#[derive(Clone, Copy)]
struct Push {
    src: [i32; 2],
    dst: [i32; 2],
    flags: u32,
    _pad: u32,
    ov: [i32; 2],
}

struct Inter {
    image: vk::Image,
    mem: vk::DeviceMemory,
    view: vk::ImageView,
    w: u32,
    h: u32,
}

pub struct Scale {
    dev: ash::Device,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipe: vk::Pipeline,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    inter: Option<Inter>,
    /// The view of the source frame in the descriptor set, replaced every present (the image
    /// handle may be a new image; the previous present is done before the next one records).
    src_view: vk::ImageView,
    /// Optional view of the overlay plane (binding 2) when compositing two PresentX planes.
    ov_view: vk::ImageView,
    queries: vk::QueryPool,
    period_ns: f64,
    /// Both timestamps of the last recorded frame are written (and not read yet).
    pending: bool,
    /// (samples, sum ms, max ms) of the recorded section since the last log line.
    stats: (u32, f64, f64),
}

/// The flags of the push constants for a source format: bit 0 decode the fetched values from sRGB,
/// bit 1 encode the average; None when the format cannot be sampled.
pub fn flags_for(d: &Dev, fmt: vk::Format) -> Option<u32> {
    let f = unsafe { d.instance.get_physical_device_format_properties(d.phys, fmt) }.optimal_tiling_features;
    if !f.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE) {
        return None;
    }
    use vk::Format as F;
    Some(match fmt {
        F::R16_SFLOAT | F::R16G16_SFLOAT | F::R16G16B16A16_SFLOAT | F::R32_SFLOAT | F::R32G32_SFLOAT | F::R32G32B32A32_SFLOAT | F::B10G11R11_UFLOAT_PACK32 => 0,
        F::R8G8B8A8_SRGB | F::B8G8R8A8_SRGB => 2,
        _ => 3,
    })
}

impl Scale {
    pub fn new(d: &Dev) -> Result<Scale, String> {
        let e = |what: &str, x: vk::Result| format!("present scale {what}: {x}");
        unsafe {
            let code: Vec<u32> = SPV.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let binds = [
                vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default().binding(2).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
            ];
            let mut s = Scale {
                dev: d.dev.clone(),
                set_layout: vk::DescriptorSetLayout::null(),
                layout: vk::PipelineLayout::null(),
                pipe: vk::Pipeline::null(),
                pool: vk::DescriptorPool::null(),
                set: vk::DescriptorSet::null(),
                inter: None,
                src_view: vk::ImageView::null(),
                ov_view: vk::ImageView::null(),
                queries: vk::QueryPool::null(),
                period_ns: f64::from(d.instance.get_physical_device_properties(d.phys).limits.timestamp_period),
                pending: false,
                stats: (0, 0.0, 0.0),
            };
            // From here on Drop frees what was made.
            s.set_layout = d.dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds), None).map_err(|x| e("set layout", x))?;
            let pr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(std::mem::size_of::<Push>() as u32)];
            let sl = [s.set_layout];
            s.layout = d.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sl).push_constant_ranges(&pr), None).map_err(|x| e("layout", x))?;
            let m = d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(|x| e("module", x))?;
            let ci = vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main")).layout(s.layout);
            let p = d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None);
            d.dev.destroy_shader_module(m, None);
            s.pipe = p.map_err(|(_, x)| e("pipeline", x))?[0];
            let sizes = [
                vk::DescriptorPoolSize::default().ty(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(2),
                vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(1),
            ];
            s.pool = d.dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).map_err(|x| e("pool", x))?;
            s.set = d.dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(s.pool).set_layouts(&sl)).map_err(|x| e("set", x))?[0];
            s.queries = d.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None).map_err(|x| e("queries", x))?;
            Ok(s)
        }
    }

    /// The intermediate image the filter writes (valid after `prepare`).
    pub fn image(&self) -> vk::Image {
        self.inter.as_ref().map_or(vk::Image::null(), |i| i.image)
    }

    /// Makes ready one frame: the intermediate for `bw` x `bh` (made again when the size changed;
    /// the previous present is done, see `Presenter::show`), views of `src` (and optional `overlay`) and descriptors.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prepare(&mut self, d: &Dev, cb: vk::CommandBuffer, src: vk::Image, fmt: vk::Format, overlay: Option<(vk::Image, vk::Format)>, bw: u32, bh: u32) -> Result<(), String> {
        unsafe {
            if self.inter.as_ref().is_some_and(|i| (i.w, i.h) != (bw, bh)) {
                self.free_inter();
            }
            if self.inter.is_none() {
                let ci = vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .extent(vk::Extent3D { width: bw, height: bh, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC);
                let image = d.dev.create_image(&ci, None).map_err(|e| format!("present scale image: {e}"))?;
                let mem = match d.alloc(d.dev.get_image_memory_requirements(image), vk::MemoryPropertyFlags::DEVICE_LOCAL, false) {
                    Ok(m) => m,
                    Err(e) => {
                        d.dev.destroy_image(image, None);
                        return Err(format!("present scale memory: {e}"));
                    }
                };
                let view = d.dev.bind_image_memory(image, mem, 0).map_err(|e| e.to_string()).and_then(|()| {
                    d.dev
                        .create_image_view(&view_info(image, vk::Format::R8G8B8A8_UNORM), None)
                        .map_err(|e| format!("present scale view: {e}"))
                });
                let view = match view {
                    Ok(v) => v,
                    Err(e) => {
                        d.dev.destroy_image(image, None);
                        d.dev.free_memory(mem, None);
                        return Err(e);
                    }
                };
                self.inter = Some(Inter { image, mem, view, w: bw, h: bh });
                let b = vk::ImageMemoryBarrier::default()
                    .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .image(image)
                    .subresource_range(super::color_range());
                d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[], &[], &[b]);
            }
            if self.src_view != vk::ImageView::null() {
                d.dev.destroy_image_view(self.src_view, None);
                self.src_view = vk::ImageView::null();
            }
            if self.ov_view != vk::ImageView::null() {
                d.dev.destroy_image_view(self.ov_view, None);
                self.ov_view = vk::ImageView::null();
            }
            self.src_view = d.dev.create_image_view(&view_info(src, fmt), None).map_err(|e| format!("present scale source view: {e}"))?;
            let ov_view = if let Some((ov_img, ov_fmt)) = overlay {
                let v = d.dev.create_image_view(&view_info(ov_img, ov_fmt), None).map_err(|e| format!("present scale overlay view: {e}"))?;
                self.ov_view = v;
                v
            } else {
                self.src_view
            };
            let s = [vk::DescriptorImageInfo::default().image_view(self.src_view).image_layout(vk::ImageLayout::GENERAL)];
            let o = [vk::DescriptorImageInfo::default().image_view(self.inter.as_ref().unwrap().view).image_layout(vk::ImageLayout::GENERAL)];
            let ov = [vk::DescriptorImageInfo::default().image_view(ov_view).image_layout(vk::ImageLayout::GENERAL)];
            let w = [
                vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&s),
                vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&o),
                vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(2).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&ov),
            ];
            d.dev.update_descriptor_sets(&w, &[]);
            Ok(())
        }
    }

    /// Records the dispatch (after the barrier that makes the source/overlay readable).
    pub unsafe fn record(&self, cb: vk::CommandBuffer, src: (u32, u32), dst: (u32, u32), flags: u32, ov: (u32, u32)) {
        let p = Push { src: [src.0 as i32, src.1 as i32], dst: [dst.0 as i32, dst.1 as i32], flags, _pad: 0, ov: [ov.0 as i32, ov.1 as i32] };
        unsafe {
            self.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipe);
            self.dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[self.set], &[]);
            self.dev.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, std::slice::from_raw_parts((&raw const p).cast::<u8>(), std::mem::size_of::<Push>()));
            self.dev.cmd_dispatch(cb, dst.0.div_ceil(8), dst.1.div_ceil(8), 1);
        }
    }

    /// The frame's GPU time section (barrier wait to the last copy) is two timestamps in `cb`.
    pub unsafe fn stamp_begin(&mut self, cb: vk::CommandBuffer) {
        unsafe {
            self.dev.cmd_reset_query_pool(cb, self.queries, 0, 2);
            self.dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::ALL_COMMANDS, self.queries, 0);
        }
    }

    pub unsafe fn stamp_end(&mut self, cb: vk::CommandBuffer) {
        unsafe { self.dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::ALL_COMMANDS, self.queries, 1) };
        self.pending = true;
    }

    /// Reads the last frame's timestamps (call once its fence is signalled) and logs the average and
    /// the worst every 256 frames.
    pub fn collect(&mut self, log: &mut dyn FnMut(&str), what: &str) {
        if !std::mem::take(&mut self.pending) {
            return;
        }
        let mut t = [0u64; 2];
        let r = unsafe { self.dev.get_query_pool_results(self.queries, 0, &mut t, vk::QueryResultFlags::TYPE_64) };
        if r.is_err() {
            return;
        }
        let ms = t[1].saturating_sub(t[0]) as f64 * self.period_ns / 1e6;
        self.stats.0 += 1;
        self.stats.1 += ms;
        self.stats.2 = self.stats.2.max(ms);
        if self.stats.0 >= 256 {
            log(&format!("vkback live: present {what} GPU time over {} frames: avg {:.3} ms, max {:.3} ms", self.stats.0, self.stats.1 / f64::from(self.stats.0), self.stats.2));
            self.stats = (0, 0.0, 0.0);
        }
    }

    fn free_inter(&mut self) {
        if let Some(i) = self.inter.take() {
            unsafe {
                self.dev.destroy_image_view(i.view, None);
                self.dev.destroy_image(i.image, None);
                self.dev.free_memory(i.mem, None);
            }
        }
    }
}

fn view_info(image: vk::Image, format: vk::Format) -> vk::ImageViewCreateInfo<'static> {
    vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(format).subresource_range(super::color_range())
}

impl Drop for Scale {
    /// The device is idle (Presenter's drop).
    fn drop(&mut self) {
        unsafe {
            self.free_inter();
            if self.src_view != vk::ImageView::null() {
                self.dev.destroy_image_view(self.src_view, None);
            }
            if self.ov_view != vk::ImageView::null() {
                self.dev.destroy_image_view(self.ov_view, None);
            }
            self.dev.destroy_query_pool(self.queries, None);
            self.dev.destroy_descriptor_pool(self.pool, None);
            self.dev.destroy_pipeline(self.pipe, None);
            self.dev.destroy_pipeline_layout(self.layout, None);
            self.dev.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}
