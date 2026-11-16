# U4 挖矿形态 14B 本体 · 判别复跑包装器 v1（2026-11-16，charter §6 判别条款 + §2.1 纪律硬门化）
# 判别条款（charter §6）: 复跑看 nvlddmkm 153 + device-lost 是否必现 → 必现=kernel/驱动兼容先修；
#   不复现=间歇性。冒烟 11 单元（F + u0..u9）= 判别本体；全量 106 单元需显式 -Full（值守条款 §2.1-4）。
# harness 纪律: mine_14b.rs 自 2026-11-14 起零改动（判别有效性要求）；已知打印层遗留（G3 "40/40"
#   硬编码对 14B 恰为真值 / UNITMED ms 误标 s）不影响判决——权威数字始终以 jsonl unit_ms (ms) 为准。
# 判读线（charter §4 预注册）: 单元墙钟中位 <20 超预期 / 20-35 达预期 / 35-60 部分兑现 / >60 未兑现
#   （roofline ≈26.5s = 5×5.0s WIN384 帽下实测 + glue 1.5s；功率态=450W 默认，§2.2 口径注记）。
param([switch]$Full)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$exe = Join-Path $root 'target\release\mine_14b.exe'
if (-not (Test-Path $exe)) { throw "mine_14b.exe 未构建: $exe" }

# ---- G0 环境硬门 (charter §2 G0: 显存 ≤6000MiB 且无游戏级 compute app) ----
$mem = [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
if ($mem -gt 6000) { throw "G0 FAIL: GPU memory ${mem}MiB > 6000, 中止不跑" }
$comp = nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader |
    Where-Object { $_ -notmatch 'dwm|explorer|chrome|msedge|WindowsTerminal|ego\.exe|SearchHost|StartMenu|TextInput|ShellExperience|promecef|Cursor|WeChat|Discord|Telegram|HipsDaemon' }
if ($comp) { throw "G0 FAIL: 疑似游戏级 compute app 在跑:`n$comp" }
$nvBase = (Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='nvlddmkm'} -MaxEvents 5 -ErrorAction SilentlyContinue |
    Where-Object { $_.TimeCreated -gt (Get-Date '2026-11-16 00:00:00') }).Count
if ($nvBase -gt 0) { throw "G0 FAIL: 开跑前已有新增 nvlddmkm 事件 $nvBase 条, 中止" }
Write-Host "G0 PASS: mem=${mem}MiB, nvlddmkm 新增=0, 无游戏级 compute app"

$D = Join-Path $root "mine_14b_runs\$(Get-Date -Format 'yyyyMMdd-HHmmss')-judge"
New-Item -ItemType Directory -Force $D | Out-Null
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv |
    Out-File (Join-Path $D 'gpu.csv') -Encoding utf8
(Get-FileHash $exe -Algorithm SHA256).Hash.Substring(0,16).ToLower() |
    Out-File (Join-Path $D 'exe_sha16.txt') -Encoding utf8
$smi = Start-Process nvidia-smi `
    -ArgumentList '--query-gpu=timestamp,power.draw,clocks.sm,clocks.mem,memory.used,utilization.gpu --format=csv -l 1' `
    -RedirectStandardOutput (Join-Path $D 'power.csv') `
    -RedirectStandardError  (Join-Path $D 'power.err') `
    -NoNewWindow -PassThru

function Stop-Line {
    if ($smi -and -not $smi.HasExited) { Stop-Process -Id $smi.Id -Force -ErrorAction SilentlyContinue }
    throw $_
}

function Invoke-Phase {
    param([string]$Tag, [bool]$Subset)
    $env:M14_OUT    = Join-Path $D "$Tag.jsonl"
    $env:M14_SUBSET = if ($Subset) { '1' } else { $null }
    Remove-Item Env:P1_PROFILE -ErrorAction SilentlyContinue
    Remove-Item Env:P1_TRACE -ErrorAction SilentlyContinue
    Write-Host "=== $Tag start $(Get-Date -Format o) ==="
    $t0 = Get-Date
    & $exe 2>&1 | Tee-Object -FilePath (Join-Path $D "$Tag.log") | Select-String -Pattern 'M14-' | ForEach-Object { Write-Host "  $_" }
    $code = $LASTEXITCODE
    "exit=$code" | Out-File (Join-Path $D "$Tag.exit") -Encoding utf8
    if ($code -ne 0) { Stop-Line; throw "$Tag FAILED (exit $code) —— 判别线索: 见 $D\$Tag.log 尾部是否 Parent device is lost / nvlddmkm 153" }
    # ---- 三查 (charter §2.1-2) ----
    $mem2 = [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    $nv = (Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='nvlddmkm'} -MaxEvents 5 -ErrorAction SilentlyContinue |
        Where-Object { $_.TimeCreated -gt (Get-Date '2026-11-16 00:00:00') }).Count
    "three-check: mem=${mem2}MiB nvlddmkm_new=$nv" | Out-File (Join-Path $D "$Tag.check") -Encoding utf8
    Write-Host "  三查: mem=${mem2}MiB nvlddmkm 新增=$nv"
    if ($nv -gt 0) { Stop-Line; throw "即刻停线: 新增 nvlddmkm 事件 (charter §2.1-3)" }
    if ($mem2 -gt 6000) { Stop-Line; throw "显存不回落: ${mem2}MiB > 6000 (charter §2.1-2a)" }
}

try {
    Invoke-Phase -Tag 'smoke' -Subset $true      # F + u0..u9 = 11 单元 = 判别本体
    if ($Full) { Invoke-Phase -Tag 'full' -Subset $false }  # 106 单元（值守在场才开）
    Write-Host "MINE-14B-JUDGE-DONE -> $D"
} finally {
    if ($smi -and -not $smi.HasExited) { Stop-Process -Id $smi.Id -Force -ErrorAction SilentlyContinue }
}
