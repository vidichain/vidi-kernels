# U4 挖矿形态 8B 重标定 · master 运行包装器 v1（2026-11-15，charter §2.1 纪律硬门化）
# 流程: G0 环境硬门 → 冒烟 11 单元 → 三查 → 全量 106 单元 → 三查; 任何新增 nvlddmkm 即刻停线。
# 判读线 8B 预注册: 单元墙钟中位 <5.6 超预期 / 5.6-10 达预期 / 10-17 部分兑现 / >17 未兑现
#   (roofline ≈7.5s = 5×1.19s 实测 WIN384 + glue 1.5s; 档比沿用 14B charter §4)。
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$exe = Join-Path $root 'target\release\mine_8b.exe'
if (-not (Test-Path $exe)) { throw "mine_8b.exe 未构建: $exe" }

# ---- G0 环境硬门 (charter §2 G0: 显存 ≤6000MiB) ----
$mem = [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
if ($mem -gt 6000) { throw "G0 FAIL: GPU memory ${mem}MiB > 6000, 中止不跑" }
$nvBase = (Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='nvlddmkm'} -MaxEvents 5 -ErrorAction SilentlyContinue |
    Where-Object { $_.TimeCreated -gt (Get-Date '2026-11-15 12:29:19') }).Count
if ($nvBase -gt 0) { throw "G0 FAIL: 开跑前已有新增 nvlddmkm 事件 $nvBase 条, 中止" }
Write-Host "G0 PASS: mem=${mem}MiB, nvlddmkm 新增=0"

$D = Join-Path $root "mine_8b_runs\$(Get-Date -Format 'yyyyMMdd-HHmmss')"
New-Item -ItemType Directory -Force $D | Out-Null
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv |
    Out-File (Join-Path $D 'gpu.csv') -Encoding utf8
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
    $env:M8_OUT    = Join-Path $D "$Tag.jsonl"
    $env:M8_SUBSET = if ($Subset) { '1' } else { $null }
    Remove-Item Env:P1_PROFILE -ErrorAction SilentlyContinue
    Remove-Item Env:P1_TRACE -ErrorAction SilentlyContinue
    Write-Host "=== $Tag start $(Get-Date -Format o) ==="
    $t0 = Get-Date
    & $exe 2>&1 | Tee-Object -FilePath (Join-Path $D "$Tag.log") | Select-String -Pattern 'M8-' | ForEach-Object { Write-Host "  $_" }
    $code = $LASTEXITCODE
    "exit=$code" | Out-File (Join-Path $D "$Tag.exit") -Encoding utf8
    if ($code -ne 0) { Stop-Line; throw "$Tag FAILED (exit $code)" }
    # ---- 三查 (charter §2.1-2) ----
    $mem2 = [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    $nv = (Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='nvlddmkm'} -MaxEvents 5 -ErrorAction SilentlyContinue |
        Where-Object { $_.TimeCreated -gt (Get-Date '2026-11-15 12:29:19') }).Count
    "three-check: mem=${mem2}MiB nvlddmkm_new=$nv" | Out-File (Join-Path $D "$Tag.check") -Encoding utf8
    Write-Host "  三查: mem=${mem2}MiB nvlddmkm 新增=$nv"
    if ($nv -gt 0) { Stop-Line; throw "即刻停线: 新增 nvlddmkm 事件 (charter §2.1-3)" }
    if ($mem2 -gt 6000) { Stop-Line; throw "显存不回落: ${mem2}MiB > 6000 (charter §2.1-2a)" }
}

try {
    Invoke-Phase -Tag 'smoke' -Subset $true      # F + u0..u9 = 11 单元
    Invoke-Phase -Tag 'full'  -Subset $false     # 106 单元
    Write-Host "MINE-8B-MASTER-DONE -> $D"
} finally {
    if ($smi -and -not $smi.HasExited) { Stop-Process -Id $smi.Id -Force -ErrorAction SilentlyContinue }
}
