//! P1 prerequisite probe: local wgpu adapter availability (4090, DX12/Vulkan)
//! Output: per-adapter backend/name/driver + compute workgroup limits + timestamp-query / shader_int64 features.
//! Pass criteria: at least one adapter can actually request_device. The result decides the wgpu version
//! and backend used for the P1 implementation.

// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
#[allow(unused_imports)]
fn main() {
    // 34zP16 (wgpu 30): headless InstanceDescriptor (Default removed at v28)
    // and the DX12 shader compiler pinned to Fxc - same shader codegen as
    // the 0.20 era; Auto would introduce a DXC/FXC fallback face (dispatch
    // ruling 2026-12-03: bit-exactness variable held fixed).
    let mut instance_desc = wgpu::InstanceDescriptor::new_without_display_handle();
    instance_desc.backend_options.dx12.shader_compiler = wgpu::Dx12Compiler::Fxc;
    let instance = wgpu::Instance::new(instance_desc); // 34zP16: wgpu 30 takes InstanceDescriptor by value
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all())); // 34zP16: async at wgpu 28+
    println!("adapters found: {}", adapters.len());
    if adapters.is_empty() {
        println!("PROBE FAIL: no wgpu adapters (check driver/DX12/Vulkan)");
        return;
    }
    for (i, adapter) in adapters.iter().enumerate() {
        let info = adapter.get_info();
        let lim = adapter.limits();
        let f = adapter.features();
        println!(
            "adapter[{i}] backend={:?} name=\"{}\" driver=\"{}\"",
            info.backend, info.name, info.driver
        );
        println!(
            "  workgroup_size_max=({}, {}, {})  invocations_per_wg={}  storage_buffers/shader={}",
            lim.max_compute_workgroup_size_x,
            lim.max_compute_workgroup_size_y,
            lim.max_compute_workgroup_size_z,
            lim.max_compute_invocations_per_workgroup,
            lim.max_storage_buffers_per_shader_stage
        );
        println!(
            "  features: TIMESTAMP_QUERY={} SHADER_INT64={} SHADER_F64={} PRECISION_TIMESTAMP={}",
            f.contains(wgpu::Features::TIMESTAMP_QUERY),
            f.contains(wgpu::Features::SHADER_INT64),
            f.contains(wgpu::Features::SHADER_F64),
            f.contains(wgpu::Features::TIMESTAMP_QUERY)
        );
    }
    // fail-closed: actually acquire a device once
    let adapter = adapters
        .first()
        .unwrap_or_else(|| {
            eprintln!("adapters empty at request_device (guarded above — invariant break)");
            std::process::exit(1);
        })
        .clone();
    match pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("p1-probe"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
        
            ..Default::default() // 34zP16: experimental_features/memory_hints/trace at wgpu 30 defaults
        }
    )) {
        Ok((_dev, _q)) => {
            println!(
                "device ok: max_compute_invocations_per_workgroup={}",
                _dev.limits().max_compute_invocations_per_workgroup
            );
            println!("PROBE DONE (PASS)");
        }
        Err(e) => {
            println!("PROBE FAIL: request_device error: {e}");
        }
    }
}
