//! P1 前置探测: 本机 wgpu adapter 可用性 (4090, DX12/Vulkan)
//! 输出: 每个 adapter 的后端/名称/驱动 + compute workgroup 限制 + 时间戳查询/ shader_int64 特性。
//! 通过线: 至少一个 adapter 能实际 request_device。结果决定 P1 实装用的 wgpu 版本与后端。

// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
#[allow(unused_imports)]
use wgpu;

fn main() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
    let adapters = instance.enumerate_adapters(wgpu::Backends::all());
    println!("adapters found: {}", adapters.len());
    if adapters.is_empty() {
        println!("PROBE FAIL: no wgpu adapters (检查驱动/DX12/Vulkan)");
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
    // fail-closed: 实际拿一次设备
    let adapter = adapters.first().unwrap().clone();
    match pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("p1-probe"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
        },
        None,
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
