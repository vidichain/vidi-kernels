Add-Type -Name K7 -Namespace W7 -MemberDefinition '[DllImport("kernel32.dll")] public static extern bool FreeConsole(); [DllImport("kernel32.dll")] public static extern bool AttachConsole(uint p); [DllImport("kernel32.dll", SetLastError=true)] public static extern bool GenerateConsoleCtrlEvent(uint e, uint g);'
$p = (Get-Process mine_8b_net -ErrorAction SilentlyContinue | Select-Object -First 1).Id
if (-not $p) { Write-Output "no-miner"; exit }
Write-Output "pid=$p"
[void][W7.K7]::FreeConsole()
[void][W7.K7]::AttachConsole([uint32]$p)
[void][W7.K7]::GenerateConsoleCtrlEvent(1, 0)
Start-Sleep 5
if (Get-Process mine_8b_net -ErrorAction SilentlyContinue) { Write-Output "still-alive" } else { Write-Output "miner-exited" }
