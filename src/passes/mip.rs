//! Build mipmaps on the GPU: halve the previous level with a \[1,3,3,1\]/8 tent. Reading and writing through an Rgba8Unorm view without sRGB decoding
//! gives the same result as the former CPU downscale on encoded values (same weights as image Triangle 2x reduction). No CPU copy or downscaled image is made.
pub(crate) const MIP_WGSL: &str = r#"
@group(0) @binding(0) var src: texture_2d<f32>;
struct O { @builtin(position) p: vec4<f32> };
@vertex fn vs(@builtin(vertex_index) k: u32) -> O {
  let q = vec2<f32>(f32((k << 1u) & 2u), f32(k & 2u));
  var o: O; o.p = vec4<f32>(q * 2.0 - 1.0, 0.0, 1.0); return o;
}
@fragment fn fs(i: O) -> @location(0) vec4<f32> {
  let d = vec2<i32>(i.p.xy);
  let n = vec2<i32>(textureDimensions(src));
  // Weights 1·3·3·1 via select: indexing a constant array with the loop variable crashes the NVIDIA Vulkan driver during pipeline creation
  var acc = vec4<f32>(0.0);
  var ws = 0.0;
  for (var a = 0; a < 4; a++) {
    let y = 2 * d.y - 1 + a;
    if (y < 0 || y >= n.y) { continue; }
    for (var b = 0; b < 4; b++) {
      let x = 2 * d.x - 1 + b;
      if (x < 0 || x >= n.x) { continue; }
      let k = select(3.0, 1.0, a == 0 || a == 3) * select(3.0, 1.0, b == 0 || b == 3);
      acc += textureLoad(src, vec2<i32>(x, y), 0) * k; ws += k;
    }
  }
  return acc / ws;
}
"#;

pub(crate) struct MipGen { pipe: wgpu::RenderPipeline, bgl: wgpu::BindGroupLayout }

impl MipGen {
    pub fn new(device: &wgpu::Device) -> Self {
        let mm = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("mip"), source: wgpu::ShaderSource::Wgsl(MIP_WGSL.into()) });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &[wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None }] });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: Some("mip"), layout: Some(&pl),
            vertex: wgpu::VertexState { module: &mm, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState { module: &mm, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })] }),
            primitive: Default::default(), depth_stencil: None, multisample: Default::default(), multiview_mask: None, cache: None });
        MipGen { pipe, bgl }
    }
    /// Record levels 1..levels of tex (Rgba8 family, Rgba8Unorm in view_formats, RENDER_ATTACHMENT) into enc
    pub fn record(&self, device: &wgpu::Device, enc: &mut wgpu::CommandEncoder, tex: &wgpu::Texture, levels: u32) {
        let lv = |l: u32| tex.create_view(&wgpu::TextureViewDescriptor { format: Some(wgpu::TextureFormat::Rgba8Unorm), base_mip_level: l, mip_level_count: Some(1), ..Default::default() });
        for l in 1..levels {
            let sv = lv(l - 1);
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.bgl, entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&sv) }] });
            let dv = lv(l);
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor { multiview_mask: None, label: Some("mip"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { depth_slice: None, view: &dv, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None });
            rp.set_pipeline(&self.pipe); rp.set_bind_group(0, &bg, &[]); rp.draw(0..3, 0..1);
        }
    }
}
