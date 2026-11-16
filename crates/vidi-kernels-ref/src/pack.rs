//! 权重包: 构建期量化 (规范 §2, V24/oracle 逐字公式) + fail-closed 头解析 + 指纹
//! =========================================================================
//! 运行时零重算: s/gain/freqs/sqrt_hd 全部烘焙入包; pow 类无 IEEE 正确舍入保证的
//! 运算绝不进运行时。

// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
use crate::quant::{round_half_even_f32, round_half_even_f64};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ScaleKind {
    Row,
    Scalar,
}

pub struct TensorQ {
    pub rows: usize, // 输出行数 (weight (rows, cols))
    pub cols: usize, // 输入维度 K
    pub kind: ScaleKind,
    pub w8: Vec<i8>,   // rows×cols
    pub s: Vec<f64>,   // Row: rows 个; Scalar: 1 个
}

pub struct Pack {
    pub tensors: BTreeMap<String, TensorQ>,
    pub gains: BTreeMap<String, Vec<i64>>,
    pub freqs_q: Vec<i64>, // HD/2 个, Q30 定点 (构建期烘焙)
    pub sqrt_hd_bits: u64, // f64 位模式烘焙 (参考实现为 python pow, 逐位携带)
    pub lm_key: String,
    pub tied: bool,
}

pub struct RawTensor {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>, // f32/f64 原值精确展宽 (bf16→f32→f64 展宽无损)
}

impl Pack {
    /// 构建期量化, 公式与 V24/oracle 逐字相同 (规范 §2)。
    /// `src_f32`: 源权重为 f32 时为 true —— numpy NEP 50 弱标量语义下, 参考链的量化
    /// 算术跟随源 dtype: f32 源 → amax/除法/round 全部 f32 (V24 0.6B npz 链实证);
    /// f64 源 (14B safetensors 显式 astype(f64)) → 全 f64。**s 一律以 f64 展宽位模式入包**
    /// (引擎侧只用展宽值, h2 wq digest 同)。生产规范推荐 f64 源; f32 路径为 0.6B
    /// npz 历史链的逐字复现。
    pub fn build(
        raw: &[RawTensor],
        gains_raw: &[(String, Vec<f64>)],
        tied: bool,
        freqs_q: &[i64],
        sqrt_hd_bits: u64,
        src_f32: bool,
    ) -> Result<Pack, String> {
        // fail-closed 头解析 (修正案 §6): untied 必须命中 lm_head 键, 禁止静默回退
        let lm_key = if tied {
            "model.embed_tokens.weight".to_string()
        } else if raw.iter().any(|r| r.name == "model.lm_head.weight") {
            "model.lm_head.weight".to_string()
        } else if raw.iter().any(|r| r.name == "lm_head.weight") {
            "lm_head.weight".to_string()
        } else {
            return Err("fail-closed: untied 模型缺少 lm_head 权重键, 拒绝启动".to_string());
        };

        let mut tensors = BTreeMap::new();
        for r in raw {
            if r.rows * r.cols != r.data.len() {
                return Err(format!("{}: shape {}×{} vs data {}", r.name, r.rows, r.cols, r.data.len()));
            }
            // 行粒度分支: 全部 *proj / *mlp / lm_head; 其余 2-D (untied embed) = 逐张量
            let is_row = r.name.contains("proj") || r.name.contains("mlp") || r.name == lm_key;
            let (w8, s, kind) = if is_row {
                let mut w8 = vec![0i8; r.data.len()];
                let mut s = vec![0f64; r.rows];
                for row in 0..r.rows {
                    let off = row * r.cols;
                    let mut am = 0f64;
                    for v in &r.data[off..off + r.cols] {
                        let a = v.abs();
                        if a > am {
                            am = a;
                        }
                    }
                    if src_f32 {
                        // f32 源 (NEP 50): s = f32(am)/127f32; w8 = rne32(v32/s32)
                        let am32 = am as f32;
                        let sc32 = am32 / 127.0f32;
                        s[row] = sc32 as f64;
                        for (j, v) in r.data[off..off + r.cols].iter().enumerate() {
                            let q = round_half_even_f32((*v as f32) / sc32)
                                .clamp(-127.0, 127.0) as i64;
                            w8[off + j] = q as i8;
                        }
                    } else {
                        // f64 源 (14B 链): s = am/127.0 (f64); w8 = rne64(v/s)
                        let sc = am / 127.0;
                        s[row] = sc;
                        for (j, v) in r.data[off..off + r.cols].iter().enumerate() {
                            let q = round_half_even_f64(v / sc).clamp(-127.0, 127.0) as i64;
                            w8[off + j] = q as i8;
                        }
                    }
                }
                (w8, s, ScaleKind::Row)
            } else {
                // 逐张量分支注意公式不同: 先除 am 再乘 127 (舍入序与行粒度不同, 逐字保持)。
                // s 的语义差: am 在 numpy 侧经 float() 提升为 f64 → s = f64 除法 (两链一致)
                let mut am = 0f64;
                for v in &r.data {
                    let a = v.abs();
                    if a > am {
                        am = a;
                    }
                }
                let mut w8 = vec![0i8; r.data.len()];
                if src_f32 {
                    let am32 = am as f32;
                    for (j, v) in r.data.iter().enumerate() {
                        let q = round_half_even_f32((*v as f32) / am32 * 127.0f32)
                            .clamp(-127.0, 127.0) as i64;
                        w8[j] = q as i8;
                    }
                } else {
                    for (j, v) in r.data.iter().enumerate() {
                        let q = round_half_even_f64(v / am * 127.0).clamp(-127.0, 127.0) as i64;
                        w8[j] = q as i8;
                    }
                }
                (w8, vec![am / 127.0], ScaleKind::Scalar)
            };
            tensors.insert(r.name.clone(), TensorQ { rows: r.rows, cols: r.cols, kind, w8, s });
        }

        let mut gains = BTreeMap::new();
        for (name, data) in gains_raw {
            let g: Vec<i64> = data
                .iter()
                .map(|&v| round_half_even_f64(v * crate::GAIN as f64) as i64)
                .collect();
            gains.insert(name.clone(), g);
        }

        Ok(Pack {
            tensors,
            gains,
            freqs_q: freqs_q.to_vec(),
            sqrt_hd_bits,
            lm_key,
            tied,
        })
    }

    /// wq 指纹 (h2_runner.wq_digest 同配方): 排序后 name + "(r, c)" + w8 字节 + s LE + gain。
    pub fn wq_digest(&self) -> String {
        let mut h = Sha256::new();
        for (name, t) in &self.tensors {
            h.update(name.as_bytes());
            h.update(format!("({}, {})", t.rows, t.cols).as_bytes());
            for &v in &t.w8 {
                h.update(&[(v as u8)]);
            }
            for sv in &t.s {
                h.update(&sv.to_le_bytes());
            }
        }
        for (name, g) in &self.gains {
            h.update(name.as_bytes());
            h.update(format!("({},)", g.len()).as_bytes());
            for gv in g {
                h.update(&gv.to_le_bytes());
            }
        }
        format!("{:x}", h.finalize())[..16].to_string()
    }
}
