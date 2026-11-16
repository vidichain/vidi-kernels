//! Probe v3: replicates the miner's upload shape — mixed-size buffers, 4MB chunks one by one + Wait.

// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
use pollster::block_on;

fn main() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .expect("no adapter");
    let al = adapter.limits();
    let limits = wgpu::Limits {
        max_buffer_size: al.max_buffer_size,
        max_storage_buffer_binding_size: al.max_storage_buffer_binding_size,
        max_storage_buffers_per_shader_stage: al.max_storage_buffers_per_shader_stage,
        ..Default::default()
    };
    let (device, queue) = block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("probe"),
            required_features: wgpu::Features::SHADER_F64 | wgpu::Features::SHADER_INT64,
            required_limits: limits,
        },
        None,
    ))
    .expect("device");
    // Replicates the 8B pack shape: embed 622MB + 36 layers (q/o 1024×4096=4MB×4? simplified at near-true ratios)
    let mut sizes: Vec<(String, u64)> = vec![("embed".into(), 622 * 1024 * 1024)];
    for l in 0..36 {
        sizes.push((format!("l{l}.q"), 16 * 1024 * 1024));
        sizes.push((format!("l{l}.k"), 4 * 1024 * 1024));
        sizes.push((format!("l{l}.v"), 4 * 1024 * 1024));
        sizes.push((format!("l{l}.o"), 16 * 1024 * 1024));
        sizes.push((format!("l{l}.gate"), 50 * 1024 * 1024));
        sizes.push((format!("l{l}.up"), 50 * 1024 * 1024));
        sizes.push((format!("l{l}.down"), 50 * 1024 * 1024));
    }
    sizes.push(("lm_head".into(), 622 * 1024 * 1024));
    const CHUNK: usize = 4 * 1024 * 1024;
    let full = vec![0x5Au8; CHUNK];
    let mut total: u64 = 0;
    for (name, sz) in &sizes {
        let b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(name),
            size: *sz,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        for (i, off) in (0..*sz as usize).step_by(CHUNK).enumerate() {
            let len = CHUNK.min(*sz as usize - off);
            queue.write_buffer(&b, off as u64, &full[..len]);
            device.poll(wgpu::Maintain::Wait);
            let _ = i;
        }
        total += sz;
        println!("{name} {sz} ok (total {total})");
    }
    println!("MULTI-BUFFER UPLOAD ALL OK");
}
