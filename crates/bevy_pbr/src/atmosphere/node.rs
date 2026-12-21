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
        AtmosphereBindGroups, AtmosphereLutKey, AtmosphereLutKeys, AtmosphereLutPipelines,
        AtmosphereTextures, AtmosphereTransformsOffset, RenderSkyPipelineId,
    },
    GpuAtmosphereSettings,
};

/// What the sky-view and aerial-view LUT textures were last computed with, and the
/// frame they were last seen in.
///
/// Keyed by texture rather than by view: the textures come from the `TextureCache`,
/// so a view can be handed a texture that another view has written to since.
#[derive(Default)]
pub struct ComputedLuts {
    sky_view: HashMap<TextureId, (AtmosphereLutKey, u32)>,
    aerial_view: HashMap<TextureId, (AtmosphereLutKey, u32)>,
}

/// Returns `true` if the LUT in `texture` has to be recomputed with `key`,
/// and remembers `key` for it.
fn needs_recompute(
    computed: &mut HashMap<TextureId, (AtmosphereLutKey, u32)>,
    texture: TextureId,
    key: &AtmosphereLutKey,
    frame: u32,
) -> bool {
    match computed.get_mut(&texture) {
        Some((computed_key, last_seen)) => {
            *last_seen = frame;
            if computed_key == key {
                false
            } else {
                *computed_key = key.clone();
                true
            }
        }
        None => {
            computed.insert(texture, (key.clone(), frame));
            true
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

    // Forget textures that the `TextureCache` has dropped. It keeps unused textures
    // for 3 frames, so the entries are kept for a bit longer than that.
    let frame = frame_count.0;
    let computed = &mut *computed;
    for map in [&mut computed.sky_view, &mut computed.aerial_view] {
        if map.len() > 16 {
            map.retain(|_, (_, last_seen)| frame.wrapping_sub(*last_seen) < 8);
        }
    }

    // The keys are only stored here, after we know the LUTs will be dispatched.
    let recompute_sky_view = needs_recompute(
        &mut computed.sky_view,
        textures.sky_view_lut.texture.id(),
        &keys.sky_view,
        frame,
    );
    let recompute_aerial_view = needs_recompute(
        &mut computed.aerial_view,
        textures.aerial_view_lut.texture.id(),
        &keys.aerial_view,
        frame,
    ) || recompute_sky_view;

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
    use bevy_render::render_resource::TextureViewId;

    fn key(bits: u32) -> AtmosphereLutKey {
        // The ids are the same for every key, only `bits` differs.
        static IDS: std::sync::OnceLock<([TextureId; 2], [TextureViewId; 2])> =
            std::sync::OnceLock::new();
        let (textures, medium_views) = *IDS.get_or_init(|| {
            (
                [TextureId::new(), TextureId::new()],
                [TextureViewId::new(), TextureViewId::new()],
            )
        });
        AtmosphereLutKey {
            textures,
            medium_views,
            bits: vec![bits],
        }
    }

    #[test]
    fn skips_unchanged_and_tracks_shared_textures() {
        let mut computed = HashMap::new();
        let texture = TextureId::new();

        // First use, then unchanged, then changed.
        assert!(needs_recompute(&mut computed, texture, &key(1), 0));
        assert!(!needs_recompute(&mut computed, texture, &key(1), 1));
        assert!(needs_recompute(&mut computed, texture, &key(2), 2));

        // Another view writes to the same texture in between: the first view's
        // old key must not be taken for what is in the texture now.
        let (a, b) = (key(3), key(4));
        assert!(needs_recompute(&mut computed, texture, &a, 3));
        assert!(needs_recompute(&mut computed, texture, &b, 4));
        assert!(needs_recompute(&mut computed, texture, &a, 5));
        assert!(!needs_recompute(&mut computed, texture, &a, 6));
    }
}
