# 8B 持续 decode 吞吐 · 运行包装器 v1（2026-11-15，D12 §6 #5）
# 协议 = run_decode_14b.ps1 v3 同款（§2/§3 双口径 + 披露项照搬）；判读线按 8B 预注册：
#   结构预期 = 14B 实测 × 权重字节比(8.07/14.8≈0.545)：端到端 ≈6.0 tok/s、逐层 ≈8.4 tok/s；
#   带宽屋顶(4090 ~1000GB/s, 8.07GB/token) ≈124 tok/s。
#   判读(端到端 M=1 中位): ≥5 达预期(比例兑现) / 3-5 部分兑现 / <3 未兑现——只框叙事档位,
#   数字全部如实入档(红线 6)。
# 流程: 每轮 = ①校验遍 (D8_VALIDATE=1, 384 全量 prefill, tape36+logits 位精确门)
#            ②计时遍 (D8_M1=1 D8_TIMED=1, M=1 主口径, 只计时位校验交①)
#       M1 无逐位期望 (q16amax2 全张量步长耦合——KV1 定标耦合语义), 位精确门全在 384 遍。
# 纪律: ≥3 次独立运行取中位、首跑弃置(只弃计时); 校验遍 FAIL 任何一次都中止(fail-closed);
#       nvidia-smi 功率/时钟 1s 采样全程留档; 出货默认态(P1_PROFILE 不开)。
# 用法: 在本机 4090 空闲时执行  pwsh run_decode_8b.ps1
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$exe = Join-Path $root 'target\release\decode_8b.exe'
if (-not (Test-Path $exe)) { throw "decode_8b.exe 未构建: $exe" }
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$outDir = Join-Path $root "decode_8b_runs\$stamp"
New-Item -ItemType Directory -Force $outDir | Out-Null

function Invoke-Pass {
    param([string]$Tag, [bool]$Validate)
    $env:D8_VALIDATE = if ($Validate) { '1' } else { $null }
    $env:D8_M1       = if (-not $Validate) { '1' } else { $null }
    $env:D8_TIMED    = if (-not $Validate) { '1' } else { $null }
    Remove-Item Env:P1_PROFILE -ErrorAction SilentlyContinue
    Remove-Item Env:P1_TRACE  -ErrorAction SilentlyContinue
    Remove-Item Env:P1_GEMM2  -ErrorAction SilentlyContinue
    Remove-Item Env:P1_M0T4   -ErrorAction SilentlyContinue
    Write-Host "=== $Tag start $(Get-Date -Format o) ==="
    $t0 = Get-Date
    $out = & $exe 2>&1 | Tee-Object -FilePath (Join-Path $outDir "$Tag.log")
    $code = $LASTEXITCODE
    $wall = ((Get-Date) - $t0).TotalSeconds
    "exit=$code wall={0:F1}s" -f $wall | Out-File (Join-Path $outDir "$Tag.exit") -Encoding utf8 -Append
    if ($code -ne 0) { throw "$Tag FAILED (exit $code) — 位精确 FAIL 或设备错误, 全链中止" }
    $line = ($out | Select-String -Pattern 'D8-PASS-SECS').Line
    Write-Host "  -> $line"
    return $line
}

# GPU 环境指纹（charter §2 披露）
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv |
    Out-File (Join-Path $outDir 'gpu.csv') -Encoding utf8

# 功率/时钟采样后台（只杀自己启动的 pid）
$smi = Start-Process nvidia-smi `
    -ArgumentList '--query-gpu=timestamp,power.draw,clocks.sm,clocks.mem,memory.used,utilization.gpu --format=csv -l 1' `
    -RedirectStandardOutput (Join-Path $outDir 'power.csv') `
    -RedirectStandardError  (Join-Path $outDir 'power.err') `
    -NoNewWindow -PassThru

try {
    $results = @()
    for ($i = 1; $i -le 3; $i++) {
        $vtag = if ($i -eq 1) { 'run1-validate-warmup' } else { "run$i-validate" }
        $ttag = if ($i -eq 1) { 'run1-timed-warmup-discard' } else { "run$i-timed" }
        Invoke-Pass -Tag $vtag -Validate $true | Out-Null   # 位精确门 (校验遍, 含首跑预热)
        $line = Invoke-Pass -Tag $ttag -Validate $false      # M=1 计时遍
        if ($i -gt 1) { $results += $line }
    }
    $toks = $results | ForEach-Object { [double]($_ -replace '.*tok/s ([\d.]+).*', '$1') }
    $sorted = $toks | Sort-Object
    $median = $sorted[[math]::Floor($sorted.Count / 2)]
    $summary = "MEDIAN tok/s = $median   (runs: $($toks -join ', ')); 判读档位(8B 预注册): ≥5 达预期 / 3-5 部分兑现 / <3 未兑现 (结构预期 ≈6.0 = 14B 3.28×0.545)"
    $summary | Tee-Object -FilePath (Join-Path $outDir 'median.txt')
} finally {
    if ($smi -and -not $smi.HasExited) { Stop-Process -Id $smi.Id -Force -ErrorAction SilentlyContinue }
}
