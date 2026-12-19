use glam::{Mat4, Vec3};
use trilit::cull::gpu::{DrawIndexedIndirectArgs, GpuCuller};
use trilit::ktx2::{encode_ktx2, parse_ktx2, CompressedFormat, CompressedImage};
use trilit::options::Options;
use trilit::particles::{Forces, Look, Spawn};
use trilit::render::{Renderer, View};
use trilit::scene::{Material, Part, Scene, Vertex};

#[test]
fn ktx2_roundtrip_and_validation() {
    let fmt = CompressedFormat::Bc7RgbaSrgb;
    let m0 = vec![0xAAu8; CompressedImage::level_bytes(fmt, 8, 8)];
    let m1 = vec![0x55u8; CompressedImage::level_bytes(fmt, 4, 4)];
    let img = CompressedImage::from_mips(8, 8, fmt, vec![m0.clone(), m1.clone()]).unwrap();
    let bytes = encode_ktx2(&img);
    let parsed = parse_ktx2(&bytes).unwrap();
    assert_eq!(parsed.w, 8);
    assert_eq!(parsed.h, 8);
    assert_eq!(parsed.format, fmt);
    assert_eq!(parsed.mips.len(), 2);
    assert_eq!(parsed.mips[0], m0);
    assert_eq!(parsed.mips[1], m1);

    // Reject bad magic and unsupported supercompression
    let mut bad_magic = bytes.clone();
    bad_magic[0] = 0;
    assert!(parse_ktx2(&bad_magic).is_err());

    let mut bad_sc = bytes;
    bad_sc[44..48].copy_from_slice(&1u32.to_le_bytes());
    assert!(parse_ktx2(&bad_sc).is_err());
}

fn cube_part(name: &str, pos: Vec3, col: [f32; 4]) -> Part {
    let p = [-1.0f32, 1.0];
    let mut v = Vec::new();
    let mut idx = Vec::new();
    for &z in &p {
        for &y in &p {
            for &x in &p {
                v.push(Vertex { pos: [x, y, z], nrm: Vec3::new(x, y, z).normalize().into(), uv: [0.0, 0.0], col: [1.0; 4], ext: [0.0; 4] });
            }
        }
    }
    let f = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
    for q in f {
        idx.extend([q[0], q[1], q[2], q[0], q[2], q[3]]);
    }
    Part::new(name, v, idx, Material { base: col, roughness: 0.4, metal: 0.3, ..Default::default() }, vec![Mat4::from_translation(pos)])
}

#[test]
fn front_to_back_and_half_res_mist_render() {
    let mut opt = Options::default();
    opt.tune.front_to_back = true;
    opt.tune.half_res_mist = true;
    let mut r = Renderer::new_headless((160, 120), &opt).unwrap();
    let (_bc, _astc, _mdi) = r.capabilities();

    let mut sc = Scene::default();
    sc.parts.push(cube_part("near", Vec3::new(0.0, 5.0, 0.0), [0.9, 0.2, 0.2, 1.0]));
    sc.parts.push(cube_part("far", Vec3::new(0.0, 10.0, 0.0), [0.2, 0.3, 0.9, 1.0]));
    r.set_scene(&sc);

    let mist = r.add_particles(
        256,
        Look { size: [1.5, 2.5], color: [[0.8, 0.85, 0.9, 0.4], [0.5, 0.55, 0.6, 0.0]], lit: 0.5, soft: 0.4, ..Default::default() },
        Forces { accel: [0.0, 0.0, 0.2], ..Default::default() },
    );
    r.set_particle_half_res(mist, true);
    r.emit_particles(mist, &[Spawn { pos: [0.0, 7.0, 0.0], vel: [0.0, 0.0, 0.1], life: 2.0, size: 1.0 }]);
    r.advance_particles(1.0 / 60.0);

    let view_proj = Mat4::perspective_infinite_reverse_rh(60.0f32.to_radians(), 160.0 / 120.0, 0.1)
        * Mat4::look_at_rh(Vec3::ZERO, Vec3::Y, Vec3::Z);
    let view = View { eye: Vec3::ZERO, view_proj, fwd: Vec3::Y, focus: Vec3::new(0.0, 7.0, 0.0), fov_y: 60.0f32.to_radians() };

    r.frame(Some(&view), None, None).unwrap();
    r.frame(Some(&view), None, None).unwrap();
}

#[test]
fn gpu_frustum_culler_compacts_visible_instances() {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).unwrap();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();

    // 64 instances: even indices in front (+Y at y=10), odd indices behind camera (-Y at y=-20)
    let mut data = Vec::<[f32; 20]>::with_capacity(64);
    for i in 0..64u32 {
        let y = if i % 2 == 0 { 10.0 } else { -20.0 };
        let m = Mat4::from_translation(Vec3::new((i as f32 - 32.0) * 0.1, y, 0.0)).to_cols_array();
        let mut row = [0.0f32; 20];
        row[..16].copy_from_slice(&m);
        row[16..20].copy_from_slice(&[1.0, 1.0, 1.0, 1.0]);
        data.push(row);
    }

    use wgpu::util::DeviceExt;
    let in_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("in-inst"),
        contents: bytemuck::cast_slice(&data),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("read-args"),
        size: std::mem::size_of::<DrawIndexedIndirectArgs>() as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let culler = GpuCuller::new(&device);
    let batch = culler.create_batch(&device, &in_buf, 64, 0.5, 36);
    let vp = Mat4::perspective_rh(60.0f32.to_radians(), 16.0 / 9.0, 0.5, 100.0)
        * Mat4::look_at_rh(Vec3::ZERO, Vec3::Y, Vec3::Z);

    let mut enc = device.create_command_encoder(&Default::default());
    culler.cull(&queue, &mut enc, &batch, vp);
    enc.copy_buffer_to_buffer(&batch.args_buf, 0, &read_buf, 0, std::mem::size_of::<DrawIndexedIndirectArgs>() as u64);
    queue.submit(Some(enc.finish()));

    let slice = read_buf.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let mapped = slice.get_mapped_range().unwrap();
    let args: &DrawIndexedIndirectArgs = bytemuck::from_bytes(&mapped);
    assert_eq!(args.index_count, 36);
    assert_eq!(args.instance_count, 32, "expected 32 visible instances in front of camera, got {}", args.instance_count);
}
