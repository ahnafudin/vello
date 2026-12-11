// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! The filter pass.

use crate::RenderError;
use crate::render::wgpu::passes::copy::encode_copy_pass;
use crate::render::wgpu::passes::{Programs, RendererContext};
use crate::render::wgpu::resources::GpuResources;
#[cfg(feature = "ahcut")]
use crate::{filter::FILTER_ATLAS_PADDING, util::pack_u16_pair};
use crate::{
    filter::{FilterContext, FilterInstanceData, FilterPassPlan},
    target::{FilterPassBindings, TextureParity},
};
#[cfg(feature = "ahcut")]
use alloc::vec::Vec;
use core::fmt::Debug;
use wgpu::{
    BindGroup, BindGroupLayout, ColorTargetState, ColorWrites, CommandEncoder, Device,
    PipelineCompilationOptions, RenderPassColorAttachment, RenderPassDescriptor, RenderPipeline,
    Sampler, TextureView, util::DeviceExt,
};

/// Bind group layouts, sampler and pipeline of the filter pass.
#[derive(Debug)]
pub(crate) struct FilterPipeline {
    /// Bind group layout for filter data texture.
    pub(crate) bind_group_layout: BindGroupLayout,
    /// Filter input layouts.
    pub(crate) input_bind_group_layouts: [BindGroupLayout; 2],
    /// Filter sampler.
    pub(crate) sampler: Sampler,
    /// Pipeline for applying filter effects.
    pub(crate) pipeline: RenderPipeline,
    /// The same pipeline writing [`HALF_FLOAT_FORMAT`], for the passes before a filter's last.
    #[cfg(feature = "ahcut")]
    pub(crate) half_float_pipeline: RenderPipeline,
}

/// Format of the textures a filter's passes hand their results through: 8-bit storage would round
/// every pass, and the rounding adds up over a decimated blur's passes.
#[cfg(feature = "ahcut")]
pub(crate) const HALF_FLOAT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

impl FilterPipeline {
    pub(crate) fn new(device: &Device, pipeline_cache: Option<&wgpu::PipelineCache>) -> Self {
        let filter_texture_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let filter_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Filter Bind Group Layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                }],
            });
        let filter_input_bind_group_layouts = [
            // Input texture and linear sampler.
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Filter Input Bind Group Layout"),
                entries: &[
                    filter_texture_entry,
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            }),
            // The original layer texture.
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Filter Original Texture Bind Group Layout"),
                entries: &[filter_texture_entry],
            }),
        ];

        let filter_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Filter Shader"),
            source: wgpu::ShaderSource::Wgsl(vello_gpu_shaders::wgsl::FILTER.into()),
        });
        let filter_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Filter Pipeline Layout"),
                bind_group_layouts: &[
                    Some(&filter_bind_group_layout),
                    Some(&filter_input_bind_group_layouts[0]),
                    Some(&filter_input_bind_group_layouts[1]),
                ],
                immediate_size: 0,
            });
        let create_filter_pipeline = |label, format| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&filter_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &filter_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: size_of::<FilterInstanceData>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![
                            0 => Uint32,
                            1 => Uint32,
                            2 => Uint32,
                            3 => Uint32,
                            4 => Uint32,
                            5 => Uint32,
                            6 => Uint32,
                            7 => Uint32,
                            8 => Uint32,
                        ],
                    })],
                    compilation_options: PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &filter_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(ColorTargetState {
                        format,
                        blend: None,
                        write_mask: ColorWrites::ALL,
                    })],
                    compilation_options: PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleStrip,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                cache: pipeline_cache,
                multiview_mask: None,
            })
        };
        let filter_pipeline =
            create_filter_pipeline("Filter Pipeline", wgpu::TextureFormat::Rgba8Unorm);
        let filter_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Filter Linear Sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        Self {
            bind_group_layout: filter_bind_group_layout,
            input_bind_group_layouts: filter_input_bind_group_layouts,
            sampler: filter_sampler,
            pipeline: filter_pipeline,
            #[cfg(feature = "ahcut")]
            half_float_pipeline: create_filter_pipeline(
                "Half-Float Filter Pipeline",
                HALF_FLOAT_FORMAT,
            ),
        }
    }
}

#[derive(Debug)]
pub(crate) struct FilterPairBindGroups {
    inputs: [BindGroup; 2],
    copy_source: BindGroup,
}

impl GpuResources {
    pub(crate) fn maybe_resize_filter_tex(
        &mut self,
        device: &Device,
        programs: &Programs,
        filter_context: &FilterContext,
    ) -> Result<(), RenderError> {
        let layout = &programs.filter.bind_group_layout;
        self.filter_data_texture.ensure_bytes(
            filter_context.as_bytes().len(),
            |format, width, height| {
                Ok::<_, RenderError>(Self::create_bound_data_texture(
                    device,
                    "Filter Data",
                    layout,
                    format,
                    width,
                    height,
                ))
            },
        )?;

        Ok(())
    }

    pub(crate) fn upload_filter_texture(
        &mut self,
        encoder: &mut CommandEncoder,
        filter_context: &FilterContext,
    ) {
        if filter_context.is_empty() {
            return;
        }
        self.filter_data_texture
            .upload(&mut self.staging_belt, encoder, filter_context.as_bytes());
    }
}

impl RendererContext<'_> {
    pub(crate) fn filter_pass_inner(
        &mut self,
        plan: &FilterPassPlan,
        bindings: FilterPassBindings,
    ) {
        if !self
            .resources
            .filter_pair_bind_groups
            .contains_key(&bindings)
        {
            let target = bindings.target();
            let temporary = bindings.temporary();
            let layer_ids = match target.texture_parity {
                TextureParity::Even => [target, temporary],
                TextureParity::Odd => [temporary, target],
            };
            let layer_views = self.resources.layer_views(layer_ids);
            let inputs = layer_views.map(|view| {
                create_filter_input_bind_group(
                    self.device,
                    &self.programs.filter.input_bind_group_layouts[0],
                    &self.programs.filter.sampler,
                    view,
                )
            });
            let copy_source = Programs::create_copy_bind_group(
                self.device,
                &self.programs.copy.bind_group_layout,
                self.resources.layer_view(target),
            );
            self.resources.filter_pair_bind_groups.insert(
                bindings,
                FilterPairBindGroups {
                    inputs,
                    copy_source,
                },
            );
        }
        let resources = &*self.resources;
        let filter_pair_bind_groups = &resources.filter_pair_bind_groups[&bindings];

        if let Some(copy_pass) = plan.copy_pass() {
            encode_copy_pass(
                self.device,
                self.encoder,
                &self.programs.copy.pipeline,
                copy_pass,
                &filter_pair_bind_groups.copy_source,
                resources.scratch_view(),
                "Filter Copy Pass",
            );
        }

        #[cfg(not(feature = "ahcut"))]
        for (step_index, instances) in plan.steps().enumerate() {
            let input = bindings.input(step_index);
            let output = bindings.output(step_index);
            encode_filter_pass(
                self.device,
                self.encoder,
                resources,
                &self.programs.filter.pipeline,
                instances,
                &filter_pair_bind_groups.inputs[input.texture_parity.get_parity()],
                &resources.filter_original_bind_group,
                resources.layer_view(output),
                wgpu::LoadOp::Load,
            );
        }

        // Only a filter's last pass writes its layer page. The passes before it ping-pong in the
        // half-float pair, one filter at a time, each at its own window (`PairWindow`), so the pair
        // grows to the largest filter, not to the page (`pair_texture_size`). A filter's first
        // write to each texture of the pair clears it, so the padding around its regions is
        // transparent there as it is in the layer pages.
        #[cfg(feature = "ahcut")]
        for run in filter_runs(plan.split_steps()) {
            let window = PairWindow::of(&run, |step| {
                bindings.output(step).texture_parity.get_parity()
            });
            self.resources
                .ensure_half_float_pair(self.device, &self.programs.filter, &window);
            let resources = &*self.resources;
            let filter_pair_bind_groups = &resources.filter_pair_bind_groups[&bindings];
            let pair = |parity: usize| {
                resources.half_float_pair[parity]
                    .as_ref()
                    .expect("the pair was sized above to this filter's window")
            };
            let mut cleared = [false; 2];
            for &(step, last, instance) in &run.passes {
                let input = bindings.input(step).texture_parity.get_parity();
                let output = bindings.output(step);
                let (source, instance) = if step == 0 {
                    (&filter_pair_bind_groups.inputs[input], instance)
                } else {
                    // The pair is shared by every filter and cleared at a filter's first write:
                    // what it holds before then is another filter's.
                    debug_assert!(
                        cleared[input],
                        "a pass reads a texture of the pair before its filter wrote it"
                    );
                    (&pair(input).input, window.read_from(input, instance))
                };
                if last {
                    encode_filter_pass(
                        self.device,
                        self.encoder,
                        resources,
                        &self.programs.filter.pipeline,
                        &[instance],
                        source,
                        &resources.filter_original_bind_group,
                        resources.layer_view(output),
                        wgpu::LoadOp::Load,
                    );
                } else {
                    let parity = output.texture_parity.get_parity();
                    let texture = pair(parity);
                    let load = if core::mem::replace(&mut cleared[parity], true) {
                        wgpu::LoadOp::Load
                    } else {
                        wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
                    };
                    encode_filter_pass(
                        self.device,
                        self.encoder,
                        resources,
                        &self.programs.filter.half_float_pipeline,
                        &[window.write_to(parity, texture.size, instance)],
                        source,
                        &resources.filter_original_bind_group,
                        &texture.view,
                        load,
                    );
                }
            }
        }
    }
}

/// One filter's passes in a batch, regrouped from the plan's steps, which interleave the batch's
/// filters.
#[cfg(feature = "ahcut")]
#[derive(Debug)]
struct FilterRun {
    /// Its passes in step order: the step, whether the pass is the filter's last, the instance as
    /// planned.
    passes: Vec<(usize, bool, FilterInstanceData)>,
}

/// Regroups `steps` (from [`FilterPassPlan::split_steps`]) by filter, keyed by its original
/// region's origin, which every pass of a filter carries: a filter is never split, and filters
/// sharing an origin run together, at the union of their windows, as they would in a page-sized
/// pair.
#[cfg(feature = "ahcut")]
fn filter_runs<'a>(
    steps: impl Iterator<Item = (&'a [FilterInstanceData], &'a [FilterInstanceData])>,
) -> Vec<FilterRun> {
    let mut runs: Vec<(u32, FilterRun)> = Vec::new();
    for (step, (between, last)) in steps.enumerate() {
        for (is_last, instances) in [(false, between), (true, last)] {
            for instance in instances {
                let key = instance.original_origin;
                let index = if let Some(index) = runs.iter().position(|(k, _)| *k == key) {
                    index
                } else {
                    runs.push((key, FilterRun { passes: Vec::new() }));
                    runs.len() - 1
                };
                runs[index].1.passes.push((step, is_last, *instance));
            }
        }
    }
    runs.into_iter().map(|(_, run)| run).collect()
}

/// Where one filter's passes before its last sit in the half-float pair. Each pass writes its
/// original or its temporary region, one per parity, and reads no further than the padding around
/// what was written there. The window at a parity runs from 6 px (the atlas padding) before the
/// first texel written there to 6 px past the last, on both axes, in that parity's own pixels, so
/// the filter's passes read and write the same texels as in a page-sized pair.
#[cfg(feature = "ahcut")]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct PairWindow {
    /// Per parity, the atlas point at the texture's origin.
    origins: [[u16; 2]; 2],
    /// Per parity, the texture size the window needs; zero where the filter writes nothing.
    sizes: [[u16; 2]; 2],
}

#[cfg(feature = "ahcut")]
impl PairWindow {
    /// The window of `run`, whose pass at a step writes the parity `parity(step)`.
    fn of(run: &FilterRun, parity: impl Fn(usize) -> usize) -> Self {
        let pad = FILTER_ATLAS_PADDING;
        let mut bounds: [Option<[u16; 4]>; 2] = [None, None];
        for &(step, last, instance) in &run.passes {
            if last {
                continue;
            }
            let [x, y] = unpack_u16_pair(instance.dest_origin);
            let [width, height] = unpack_u16_pair(instance.dest_size);
            let [region_width, region_height] = unpack_u16_pair(instance.original_size);
            // The vertex shader writes `min(original_size, dest_size + padding)` from the
            // destination origin.
            let end = |at: u16, size: u16, region: u16| {
                at.saturating_add(region.min(size.saturating_add(pad)))
                    .saturating_add(pad)
            };
            let written = [
                x.saturating_sub(pad),
                y.saturating_sub(pad),
                end(x, width, region_width),
                end(y, height, region_height),
            ];
            let bound = bounds[parity(step)].get_or_insert(written);
            *bound = [
                bound[0].min(written[0]),
                bound[1].min(written[1]),
                bound[2].max(written[2]),
                bound[3].max(written[3]),
            ];
        }
        let mut window = Self::default();
        for (parity, bound) in bounds.into_iter().enumerate() {
            if let Some([x0, y0, x1, y1]) = bound {
                window.origins[parity] = [x0, y0];
                window.sizes[parity] = [x1 - x0, y1 - y0];
            }
        }
        window
    }

    /// `instance`, reading its source from the pair texture at `parity`.
    fn read_from(&self, parity: usize, mut instance: FilterInstanceData) -> FilterInstanceData {
        instance.source_origin = self.relative(parity, instance.source_origin);
        instance
    }

    /// `instance`, writing the pair texture at `parity`, of `size`.
    fn write_to(
        &self,
        parity: usize,
        size: [u16; 2],
        mut instance: FilterInstanceData,
    ) -> FilterInstanceData {
        instance.dest_origin = self.relative(parity, instance.dest_origin);
        instance.dest_texture_size = pack_u16_pair(size[0], size[1]);
        instance
    }

    /// The packed atlas point `packed` as a texel of the pair texture at `parity`.
    fn relative(&self, parity: usize, packed: u32) -> u32 {
        let [x, y] = unpack_u16_pair(packed);
        let [x0, y0] = self.origins[parity];
        pack_u16_pair(x - x0, y - y0)
    }
}

/// The inverse of [`pack_u16_pair`].
#[cfg(feature = "ahcut")]
fn unpack_u16_pair(packed: u32) -> [u16; 2] {
    let [x0, x1, y0, y1] = packed.to_le_bytes();
    [u16::from_le_bytes([x0, x1]), u16::from_le_bytes([y0, y1])]
}

/// One texture of the half-float pair: what the passes before a filter's last write at one layer
/// parity.
#[cfg(feature = "ahcut")]
#[derive(Debug)]
pub(crate) struct HalfFloatTexture {
    /// Width and height.
    size: [u16; 2],
    /// The texture.
    view: TextureView,
    /// A filter input bind group reading it.
    input: BindGroup,
}

/// The most one texture of the half-float pair grows to by holding several filters' windows. It
/// bounds how far the pair grows past the filter it is drawing, not what a filter may allocate: a
/// window larger than this still gets a texture of its own size (`pair_texture_size`).
#[cfg(feature = "ahcut")]
const PAIR_TEXTURE_BYTES: u64 = 64 * 1024 * 1024;

/// Bytes per texel of [`HALF_FLOAT_FORMAT`].
#[cfg(feature = "ahcut")]
const HALF_FLOAT_TEXEL_BYTES: u64 = 8;

/// The size a texture of the pair that is `have` takes for a window that needs `need`, or `None` to
/// keep it.
///
/// It grows per axis, so it can come to hold one filter's width and another's height: a wide filter
/// and a tall one would make it nearly a page. Where growing would pass [`PAIR_TEXTURE_BYTES`], it
/// is made the size of `need` instead, so a texture never exceeds the larger of that cap and the
/// largest single window.
#[cfg(feature = "ahcut")]
fn pair_texture_size(have: [u16; 2], need: [u16; 2]) -> Option<[u16; 2]> {
    if need.contains(&0) || (have[0] >= need[0] && have[1] >= need[1]) {
        return None;
    }
    let grown = [have[0].max(need[0]), have[1].max(need[1])];
    let bytes = u64::from(grown[0]) * u64::from(grown[1]) * HALF_FLOAT_TEXEL_BYTES;
    Some(if bytes > PAIR_TEXTURE_BYTES {
        need
    } else {
        grown
    })
}

#[cfg(feature = "ahcut")]
impl GpuResources {
    /// Creates each texture of the half-float pair when a window first needs it, and sizes it for
    /// `window` by [`pair_texture_size`].
    fn ensure_half_float_pair(
        &mut self,
        device: &Device,
        filter: &FilterPipeline,
        window: &PairWindow,
    ) {
        for (slot, need) in self.half_float_pair.iter_mut().zip(window.sizes) {
            let have = slot.as_ref().map_or([0, 0], |texture| texture.size);
            let Some(size) = pair_texture_size(have, need) else {
                continue;
            };
            let view = device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("Half-Float Filter Texture"),
                    size: wgpu::Extent3d {
                        width: u32::from(size[0]),
                        height: u32::from(size[1]),
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: HALF_FLOAT_FORMAT,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default());
            let input = create_filter_input_bind_group(
                device,
                &filter.input_bind_group_layouts[0],
                &filter.sampler,
                &view,
            );
            *slot = Some(HalfFloatTexture { size, view, input });
        }
    }
}

pub(crate) fn encode_filter_pass(
    device: &Device,
    encoder: &mut CommandEncoder,
    resources: &GpuResources,
    filter_pipeline: &RenderPipeline,
    instances: &[FilterInstanceData],
    input_bind_group: &BindGroup,
    original_texture_bind_group: &BindGroup,
    output_view: &TextureView,
    load: wgpu::LoadOp<wgpu::Color>,
) {
    let instance_count = u32::try_from(instances.len()).unwrap();
    let instance_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Filter Instances Buffer"),
        contents: bytemuck::cast_slice(instances),
        usage: wgpu::BufferUsages::VERTEX,
    });

    let mut render_pass = encoder.begin_render_pass(&RenderPassDescriptor {
        label: Some("Apply Filter Pass"),
        color_attachments: &[Some(RenderPassColorAttachment {
            view: output_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        occlusion_query_set: None,
        timestamp_writes: None,
        multiview_mask: None,
    });
    render_pass.set_pipeline(filter_pipeline);
    render_pass.set_bind_group(0, &resources.filter_data_texture.texture().bind_group, &[]);
    render_pass.set_bind_group(1, input_bind_group, &[]);
    render_pass.set_bind_group(2, original_texture_bind_group, &[]);
    render_pass.set_vertex_buffer(0, instance_buffer.slice(..));
    render_pass.draw(0..4, 0..instance_count);
}

pub(crate) fn create_filter_input_bind_group(
    device: &Device,
    layout: &BindGroupLayout,
    sampler: &Sampler,
    texture_view: &TextureView,
) -> BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Filter Input Bind Group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(texture_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

pub(crate) fn create_filter_original_texture_bind_group(
    device: &Device,
    layout: &BindGroupLayout,
    layer_texture_view: &TextureView,
) -> BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Filter Original Texture Bind Group"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(layer_texture_view),
        }],
    })
}

#[cfg(all(test, feature = "ahcut"))]
mod tests {
    use super::*;
    use crate::filter::{GpuFilterData, GpuGaussianBlur};
    use crate::schedule::round::{FilterOp, FilterTextureRegions};
    use crate::target::{LayerTextureId, TextureRegion};
    use vello_common::filter::gaussian_blur::GaussianBlur;
    use vello_common::filter_effects::EdgeMode;
    use vello_common::geometry::{RectU16, SizeU16};

    const PAD: u16 = FILTER_ATLAS_PADDING;

    /// A pass writing `dest_size` at `dest` of a filter whose regions are `region_size`, reading at
    /// `source`.
    fn instance(
        dest: [u16; 2],
        dest_size: [u16; 2],
        region_size: [u16; 2],
        source: [u16; 2],
    ) -> FilterInstanceData {
        FilterInstanceData {
            source_origin: pack_u16_pair(source[0], source[1]),
            source_size: pack_u16_pair(dest_size[0], dest_size[1]),
            dest_origin: pack_u16_pair(dest[0], dest[1]),
            dest_size: pack_u16_pair(dest_size[0], dest_size[1]),
            dest_texture_size: pack_u16_pair(512, 512),
            filter_data_offset: 7,
            original_origin: pack_u16_pair(3, 200),
            original_size: pack_u16_pair(region_size[0], region_size[1]),
            filter_pass_kind: 5,
        }
    }

    /// A filter whose temporary region is at (100, 40), written at odd parity, and whose original
    /// region is at (3, 200), close enough to the atlas edge that its padding is cut there.
    fn run() -> FilterRun {
        let region = [20, 10];
        let (temporary, original) = ([100, 40], [3, 200]);
        FilterRun {
            passes: alloc::vec![
                (0, false, instance(temporary, [10, 5], region, original)),
                (1, false, instance(original, [20, 10], region, temporary)),
                (2, false, instance(temporary, [20, 10], region, original)),
                (3, true, instance(original, [20, 10], region, temporary)),
            ],
        }
    }

    fn parity(step: usize) -> usize {
        (step + 1) % 2
    }

    /// Where the window ends at `parity`: its origin plus its size.
    fn end(window: &PairWindow, parity: usize) -> [u16; 2] {
        let ([x, y], [w, h]) = (window.origins[parity], window.sizes[parity]);
        [x + w, y + h]
    }

    #[test]
    fn unpack_inverts_pack() {
        assert_eq!(
            unpack_u16_pair(pack_u16_pair(0x1234, 0xbeef)),
            [0x1234, 0xbeef],
            "x is the low half, y the high half"
        );
    }

    #[test]
    fn window_holds_each_region_and_its_padding_on_every_side() {
        let window = PairWindow::of(&run(), parity);
        // Odd parity: 6 px before the region, its widest write (the full 20x10), 6 px after it.
        assert_eq!(window.origins[1], [100 - PAD, 40 - PAD], "odd start");
        assert_eq!(end(&window, 1), [100 + 20 + PAD, 40 + 10 + PAD], "odd end");
        assert_eq!(window.sizes[1], [20 + 2 * PAD, 10 + 2 * PAD], "odd size");
        // Even parity: the padding before the region is cut at the atlas edge on x, not after it;
        // the last pass writes the page, not the pair.
        assert_eq!(window.origins[0], [0, 200 - PAD], "even start");
        assert_eq!(end(&window, 0), [3 + 20 + PAD, 200 + 10 + PAD], "even end");
    }

    #[test]
    fn a_decimated_write_reaches_its_cleared_border_not_the_region() {
        let region = [20, 10];
        let decimated = FilterRun {
            passes: alloc::vec![(0, false, instance([100, 40], [4, 2], region, [3, 200]))],
        };
        let window = PairWindow::of(&decimated, parity);
        // In the decimated parity's own pixels: the padding before it, the 4x2 write, the border
        // the vertex shader clears past it, the padding after.
        assert_eq!(window.origins[1], [100 - PAD, 40 - PAD], "start");
        assert_eq!(
            end(&window, 1),
            [100 + 4 + PAD + PAD, 40 + 2 + PAD + PAD],
            "end"
        );
        assert_eq!(
            window.sizes[1],
            [PAD + 4 + PAD + PAD, PAD + 2 + PAD + PAD],
            "a decimated write needs its cleared border, not the rest of its 20x10 region"
        );
        assert_eq!(window.sizes[0], [0, 0], "nothing writes even parity");
    }

    #[test]
    fn relocated_instances_address_the_window() {
        let window = PairWindow::of(&run(), parity);
        let planned = run().passes[2].2;
        let written = window.write_to(1, [64, 32], planned);
        assert_eq!(unpack_u16_pair(written.dest_origin), [PAD, PAD], "dest");
        assert_eq!(
            unpack_u16_pair(written.dest_texture_size),
            [64, 32],
            "dest texture"
        );
        assert_eq!(written.source_origin, planned.source_origin, "source");
        let read = window.read_from(0, planned);
        assert_eq!(unpack_u16_pair(read.source_origin), [3, PAD], "source");
        for moved in [written, read] {
            assert_eq!(
                (moved.source_size, moved.dest_size, moved.original_origin),
                (
                    planned.source_size,
                    planned.dest_size,
                    planned.original_origin
                ),
                "sizes and the original region stay as planned"
            );
            assert_eq!(
                (
                    moved.original_size,
                    moved.filter_data_offset,
                    moved.filter_pass_kind
                ),
                (
                    planned.original_size,
                    planned.filter_data_offset,
                    planned.filter_pass_kind
                ),
                "the filter and its pass stay as planned"
            );
        }
    }

    /// Two filters that share an original origin but not their data or temporary regions run as
    /// one, at the union of their windows, as they would share a page-sized pair; neither is split.
    #[test]
    fn filters_sharing_an_original_origin_run_together_at_the_union_of_their_windows() {
        let region = [20, 10];
        let other = |mut instance: FilterInstanceData| {
            instance.filter_data_offset = 9;
            instance
        };
        let first = [
            instance([100, 40], region, region, [3, 200]),
            other(instance([150, 60], region, region, [3, 200])),
        ];
        let second = [
            instance([3, 200], region, region, [100, 40]),
            other(instance([3, 200], region, region, [150, 60])),
        ];
        let none: [FilterInstanceData; 0] = [];
        let runs = filter_runs([(&first[..], &none[..]), (&none[..], &second[..])].into_iter());
        assert_eq!(runs.len(), 1, "one run for the shared origin");
        let offsets: Vec<_> = runs[0]
            .passes
            .iter()
            .map(|&(.., i)| i.filter_data_offset)
            .collect();
        assert_eq!(offsets, [7, 9, 7, 9], "both filters, in step order");
        let window = PairWindow::of(&runs[0], parity);
        assert_eq!(window.origins[1], [100 - PAD, 40 - PAD], "union start");
        assert_eq!(
            end(&window, 1),
            [150 + 20 + PAD, 60 + 10 + PAD],
            "union end"
        );
        assert_eq!(window.sizes[0], [0, 0], "the last passes write the page");
    }

    /// A wide filter and a tall one would grow a texture to both extents; past the cap it takes the
    /// size of the filter being drawn instead.
    #[test]
    fn a_wide_and_a_tall_window_grow_a_texture_only_within_the_cap() {
        let (wide, tall) = (
            [3000 + 2 * PAD, 40 + 2 * PAD],
            [40 + 2 * PAD, 3000 + 2 * PAD],
        );
        assert_eq!(
            pair_texture_size([0, 0], wide),
            Some(wide),
            "created at the first window"
        );
        assert_eq!(
            pair_texture_size(wide, tall),
            Some(tall),
            "3012 x 3012 x 8 bytes would pass 64 MiB: the tall window's own size"
        );
        assert_eq!(
            pair_texture_size(tall, wide),
            Some(wide),
            "and back to the wide one's"
        );
        let (wide, tall) = ([1000 + 2 * PAD, 40], [40, 1000 + 2 * PAD]);
        assert_eq!(
            pair_texture_size(wide, tall),
            Some([1000 + 2 * PAD, 1000 + 2 * PAD]),
            "within the cap it grows per axis"
        );
        assert_eq!(
            pair_texture_size([1012, 1012], [500, 500]),
            None,
            "kept when it holds the window"
        );
        assert_eq!(
            pair_texture_size([1012, 1012], [0, 0]),
            None,
            "kept when nothing is written"
        );
        for (have, need) in [
            ([0, 0], wide),
            (wide, tall),
            ([3012, 52], [52, 3012]),
            ([52, 52], [8000, 8000]),
        ] {
            let [w, h] = pair_texture_size(have, need).unwrap();
            let bytes = |[w, h]: [u16; 2]| u64::from(w) * u64::from(h) * HALF_FLOAT_TEXEL_BYTES;
            assert!(
                bytes([w, h]) <= PAIR_TEXTURE_BYTES.max(bytes(need)),
                "{have:?} for {need:?}: {w}x{h} passes both the cap and the window"
            );
            assert!(
                w >= need[0] && h >= need[1],
                "{have:?} for {need:?}: {w}x{h} does not hold the window"
            );
        }
    }

    fn blur(original: [u16; 4], temporary: [u16; 4], data_offset: u32) -> FilterOp {
        let region = |parity, [x0, y0, x1, y1]: [u16; 4]| TextureRegion {
            target: LayerTextureId::new(parity, 0),
            rect: RectU16::new(x0, y0, x1, y1),
        };
        FilterOp {
            textures: FilterTextureRegions::new(
                region(TextureParity::Odd, original),
                region(TextureParity::Even, temporary),
            ),
            filter_data_offset: data_offset,
            gpu_filter: GpuFilterData::from(GpuGaussianBlur::from(&GaussianBlur::new(
                8.0,
                5.0,
                EdgeMode::None,
            ))),
        }
    }

    /// Two filters of one batch, far apart in the page: each runs alone, in step order, ending in
    /// its last pass, reads the pair only where it wrote it, and its window holds every texel its
    /// passes write or read in the pair, no larger than one region and its padding, whatever
    /// separates the two filters.
    #[test]
    fn a_planned_batch_runs_each_filter_alone_in_its_own_window() {
        let mut plan = FilterPassPlan::default();
        let regions = [
            ([8, 8, 56, 48], [200, 8, 248, 48]),
            ([180, 190, 212, 210], [8, 190, 40, 210]),
        ];
        plan.init(
            regions
                .iter()
                .zip(0..)
                .map(|(&(original, temporary), offset)| blur(original, temporary, offset)),
            SizeU16::new(256),
        );
        let bindings = FilterPassBindings::new(
            LayerTextureId::new(TextureParity::Odd, 0),
            LayerTextureId::new(TextureParity::Even, 0),
        );
        let output = |step| bindings.output(step).texture_parity.get_parity();
        let input = |step| bindings.input(step).texture_parity.get_parity();
        let runs = filter_runs(plan.split_steps());
        assert_eq!(runs.len(), 2, "one run per filter");
        let planned: usize = plan.steps().map(<[_]>::len).sum();
        assert_eq!(
            runs.iter().map(|run| run.passes.len()).sum::<usize>(),
            planned,
            "every planned pass runs once"
        );
        for (run, (original, temporary)) in runs.iter().zip(regions) {
            let steps: Vec<_> = run.passes.iter().map(|&(step, ..)| step).collect();
            assert_eq!(steps, (0..steps.len()).collect::<Vec<_>>(), "step order");
            let lasts: Vec<_> = run.passes.iter().map(|&(_, last, _)| last).collect();
            assert_eq!(
                lasts.iter().filter(|&&last| last).count(),
                1,
                "one last pass"
            );
            assert_eq!(lasts.last(), Some(&true), "the last pass ends the run");

            let window = PairWindow::of(run, output);
            for (parity, [x0, y0, x1, y1]) in [(0, temporary), (1, original)] {
                let largest = [x1 - x0 + 2 * PAD, y1 - y0 + 2 * PAD];
                let size = window.sizes[parity];
                assert!(
                    size[0] <= largest[0] && size[1] <= largest[1],
                    "parity {parity}: {size:?} exceeds the region and its padding {largest:?}"
                );
            }
            let inside = |parity: usize, packed: u32, extent: [u16; 2]| {
                let [x, y] = unpack_u16_pair(packed);
                let size = window.sizes[parity];
                x + extent[0] <= size[0] && y + extent[1] <= size[1]
            };
            let mut wrote = [false; 2];
            for &(step, last, instance) in &run.passes {
                let instance = if step == 0 {
                    instance
                } else {
                    assert!(
                        wrote[input(step)],
                        "step {step} reads the pair before writing it"
                    );
                    let read = window.read_from(input(step), instance);
                    let [w, h] = unpack_u16_pair(read.source_size);
                    assert!(
                        inside(input(step), read.source_origin, [w + PAD, h + PAD]),
                        "step {step} reads outside its window"
                    );
                    read
                };
                if !last {
                    wrote[output(step)] = true;
                    let size = window.sizes[output(step)];
                    let written = window.write_to(output(step), size, instance);
                    let [w, h] = unpack_u16_pair(written.dest_size);
                    let [rw, rh] = unpack_u16_pair(written.original_size);
                    assert!(
                        inside(
                            output(step),
                            written.dest_origin,
                            [rw.min(w + PAD) + PAD, rh.min(h + PAD) + PAD]
                        ),
                        "step {step} writes outside its window"
                    );
                }
            }
        }
    }
}
