use bevy_camera::{MainPassResolutionOverride, Viewport};
use bevy_diagnostic::FrameCount;
use bevy_ecs::system::{Local, Res};
use bevy_math::{UVec2, Vec3Swizzles};
use bevy_platform::collections::HashMap;
use bevy_render::{
    camera::ExtractedCamera,
    diagnostic::RecordDiagnostics,
    extract_component::DynamicUniformIndex,
    render_resource::{
        ComputePass, ComputePassDescriptor, PipelineCache, RenderPassDescriptor, TextureId,
    },
    renderer::{RenderContext, ViewQuery},
    view::{ViewTarget, ViewUniformOffset},
};

use crate::{resources::GpuAtmosphere, ViewLightsUniformOffset};

use super::{
    resources::{
        AerialViewLutKey, AtmosphereBindGroups, AtmosphereLutKeys, AtmosphereLutPipelines,
        AtmosphereTextures, AtmosphereTransformsOffset, RenderSkyPipelineId, SkyViewLutKey,
    },
    GpuAtmosphereSettings,
};

/// Computed LUT keys are kept until their texture has not been seen for this many frames.
const COMPUTED_LUT_MAX_AGE: u32 = 8;
/// Entries are only looked at for removal once there are more than this many.
const COMPUTED_LUT_CLEANUP_THRESHOLD: usize = 16;

/// What each LUT texture was last computed with, and the frame it was last used.
///
/// This is keyed by texture rather than view, since the `TextureCache` can give a
/// view a texture that another view has written to in the meantime.
#[derive(Default)]
pub(crate) struct ComputedLuts {
    sky_view: ComputedKeys<SkyViewLutKey>,
    aerial_view: ComputedKeys<AerialViewLutKey>,
}

struct ComputedKeys<K>(HashMap<TextureId, (K, u32)>);

impl<K> Default for ComputedKeys<K> {
    fn default() -> Self {
        Self(HashMap::default())
    }
}

impl<K: PartialEq + Clone> ComputedKeys<K> {
    /// Returns whether `texture` has to be recomputed for `key`, and records `key` for it.
    fn needs_recompute(&mut self, texture: TextureId, key: &K, frame: u32) -> bool {
        match self.0.get_mut(&texture) {
            Some((computed, last_used)) => {
                *last_used = frame;
                if computed == key {
                    false
                } else {
                    computed.clone_from(key);
                    true
                }
            }
            None => {
                self.0.insert(texture, (key.clone(), frame));
                true
            }
        }
    }

    fn remove_stale(&mut self, frame: u32) {
        if self.0.len() > COMPUTED_LUT_CLEANUP_THRESHOLD {
            self.0
                .retain(|_, (_, last_used)| frame.wrapping_sub(*last_used) < COMPUTED_LUT_MAX_AGE);
        }
    }
}

pub fn atmosphere_luts(
    view: ViewQuery<(
        &GpuAtmosphereSettings,
        &AtmosphereBindGroups,
        &DynamicUniformIndex<GpuAtmosphere>,
        &DynamicUniformIndex<GpuAtmosphereSettings>,
        &AtmosphereTransformsOffset,
        &ViewUniformOffset,
        &ViewLightsUniformOffset,
        &AtmosphereTextures,
        &AtmosphereLutKeys,
    )>,
    pipelines: Res<AtmosphereLutPipelines>,
    pipeline_cache: Res<PipelineCache>,
    frame_count: Res<FrameCount>,
    mut computed: Local<ComputedLuts>,
    mut ctx: RenderContext,
) {
    let (
        settings,
        bind_groups,
        atmosphere_uniforms_offset,
        settings_uniforms_offset,
        atmosphere_transforms_offset,
        view_uniforms_offset,
        lights_uniforms_offset,
        textures,
        keys,
    ) = view.into_inner();

    let (
        Some(transmittance_lut_pipeline),
        Some(multiscattering_lut_pipeline),
        Some(sky_view_lut_pipeline),
        Some(aerial_view_lut_pipeline),
    ) = (
        pipeline_cache.get_compute_pipeline(pipelines.transmittance_lut),
        pipeline_cache.get_compute_pipeline(pipelines.multiscattering_lut),
        pipeline_cache.get_compute_pipeline(pipelines.sky_view_lut),
        pipeline_cache.get_compute_pipeline(pipelines.aerial_view_lut),
    )
    else {
        return;
    };

    // The keys are recorded here, after the pipelines are known to be ready,
    // and the dispatches below are what make them true.
    let frame = frame_count.0;
    let computed = &mut *computed;
    computed.sky_view.remove_stale(frame);
    computed.aerial_view.remove_stale(frame);
    let recompute_sky_view = computed.sky_view.needs_recompute(
        textures.sky_view_lut.texture.id(),
        &keys.sky_view,
        frame,
    );
    let recompute_aerial_view = computed.aerial_view.needs_recompute(
        textures.aerial_view_lut.texture.id(),
        &keys.aerial_view,
        frame,
    );

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();

    let command_encoder = ctx.command_encoder();

    let mut luts_pass = command_encoder.begin_compute_pass(&ComputePassDescriptor {
        label: Some("atmosphere_luts"),
        timestamp_writes: None,
    });
    let pass_span = diagnostics.pass_span(&mut luts_pass, "atmosphere_luts");

    fn dispatch_2d(compute_pass: &mut ComputePass, size: UVec2) {
        const WORKGROUP_SIZE: u32 = 16;
        let workgroups_x = size.x.div_ceil(WORKGROUP_SIZE);
        let workgroups_y = size.y.div_ceil(WORKGROUP_SIZE);
        compute_pass.dispatch_workgroups(workgroups_x, workgroups_y, 1);
    }

    // Transmittance LUT

    luts_pass.set_pipeline(transmittance_lut_pipeline);
    luts_pass.set_bind_group(
        0,
        &bind_groups.transmittance_lut,
        &[
            atmosphere_uniforms_offset.index(),
            settings_uniforms_offset.index(),
        ],
    );

    dispatch_2d(&mut luts_pass, settings.transmittance_lut_size);

    // Multiscattering LUT

    luts_pass.set_pipeline(multiscattering_lut_pipeline);
    luts_pass.set_bind_group(
        0,
        &bind_groups.multiscattering_lut,
        &[
            atmosphere_uniforms_offset.index(),
            settings_uniforms_offset.index(),
        ],
    );

    luts_pass.dispatch_workgroups(
        settings.multiscattering_lut_size.x,
        settings.multiscattering_lut_size.y,
        1,
    );

    // Sky View LUT

    if recompute_sky_view {
        luts_pass.set_pipeline(sky_view_lut_pipeline);
        luts_pass.set_bind_group(
            0,
            &bind_groups.sky_view_lut,
            &[
                atmosphere_uniforms_offset.index(),
                settings_uniforms_offset.index(),
                atmosphere_transforms_offset.index(),
                view_uniforms_offset.offset,
                lights_uniforms_offset.offset,
            ],
        );

        dispatch_2d(&mut luts_pass, settings.sky_view_lut_size);
    }

    // Aerial View LUT

    if recompute_aerial_view {
        luts_pass.set_pipeline(aerial_view_lut_pipeline);
        luts_pass.set_bind_group(
            0,
            &bind_groups.aerial_view_lut,
            &[
                atmosphere_uniforms_offset.index(),
                settings_uniforms_offset.index(),
                view_uniforms_offset.offset,
                lights_uniforms_offset.offset,
            ],
        );

        dispatch_2d(&mut luts_pass, settings.aerial_view_lut_size.xy());
    }
    pass_span.end(&mut luts_pass);
}

pub fn render_sky(
    view: ViewQuery<(
        &ExtractedCamera,
        &AtmosphereBindGroups,
        &ViewTarget,
        &DynamicUniformIndex<GpuAtmosphere>,
        &DynamicUniformIndex<GpuAtmosphereSettings>,
        &AtmosphereTransformsOffset,
        &ViewUniformOffset,
        &ViewLightsUniformOffset,
        &RenderSkyPipelineId,
        Option<&MainPassResolutionOverride>,
    )>,
    pipeline_cache: Res<PipelineCache>,
    mut ctx: RenderContext,
) {
    let (
        camera,
        atmosphere_bind_groups,
        view_target,
        atmosphere_uniforms_offset,
        settings_uniforms_offset,
        atmosphere_transforms_offset,
        view_uniforms_offset,
        lights_uniforms_offset,
        render_sky_pipeline_id,
        resolution_override,
    ) = view.into_inner();

    let Some(render_sky_pipeline) = pipeline_cache.get_render_pipeline(render_sky_pipeline_id.0)
    else {
        return;
    }; //TODO: warning

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();

    let command_encoder = ctx.command_encoder();

    let mut render_sky_pass = command_encoder.begin_render_pass(&RenderPassDescriptor {
        label: Some("render_sky"),
        color_attachments: &[Some(view_target.get_color_attachment())],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    let pass_span = diagnostics.pass_span(&mut render_sky_pass, "render_sky");

    if let Some(viewport) =
        Viewport::from_viewport_and_override(camera.viewport.as_ref(), resolution_override)
    {
        render_sky_pass.set_viewport(
            viewport.physical_position.x as f32,
            viewport.physical_position.y as f32,
            viewport.physical_size.x as f32,
            viewport.physical_size.y as f32,
            viewport.depth.start,
            viewport.depth.end,
        );
    }

    render_sky_pass.set_pipeline(render_sky_pipeline);
    render_sky_pass.set_bind_group(
        0,
        &atmosphere_bind_groups.render_sky,
        &[
            atmosphere_uniforms_offset.index(),
            settings_uniforms_offset.index(),
            atmosphere_transforms_offset.index(),
            view_uniforms_offset.offset,
            lights_uniforms_offset.offset,
        ],
    );
    render_sky_pass.draw(0..3, 0..1);
    pass_span.end(&mut render_sky_pass);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recompute_when_key_or_texture_contents_change() {
        let mut computed = ComputedKeys::<u32>::default();
        let texture = TextureId::new();

        assert!(computed.needs_recompute(texture, &1, 0));
        assert!(!computed.needs_recompute(texture, &1, 1));
        assert!(computed.needs_recompute(texture, &2, 2));

        // Another view wrote to the texture, so the first view's old key is stale.
        assert!(computed.needs_recompute(texture, &3, 3));
        assert!(computed.needs_recompute(texture, &2, 4));
        assert!(!computed.needs_recompute(texture, &2, 5));
    }
}
