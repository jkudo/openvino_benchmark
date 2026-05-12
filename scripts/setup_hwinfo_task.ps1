# setup_hwinfo_task.ps1 — one-time admin setup to register the
# "HWiNFO-Bench" scheduled task. After this runs once (with UAC prompt),
# subsequent invocations of run_bench_auto.ps1 will NOT trigger UAC.
#
# Usage (must be in elevated PowerShell, one-time only):
#   .\scripts\setup_hwinfo_task.ps1

$ErrorActionPreference = "Stop"

# Detect if we are admin
$current = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = New-Object Security.Principal.WindowsPrincipal($current)
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltinRole]::Administrator)) {
    Write-Host "[setup] NOT elevated. Re-launching as Admin..."
    $script_path = $MyInvocation.MyCommand.Path
    Start-Process powershell.exe -Verb RunAs -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$script_path`""
    exit
}

$script_dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$wrapper_path = Join-Path $script_dir "hwinfo_wrapper.ps1"

if (-not (Test-Path $wrapper_path)) {
    Write-Error "wrapper script not found: $wrapper_path"
    exit 1
}

$task_name = "HWiNFO-Bench"

# Remove existing if any
$existing = Get-ScheduledTask -TaskName $task_name -ErrorAction SilentlyContinue
if ($existing) {
    Write-Host "[setup] removing existing task '$task_name'"
    Unregister-ScheduledTask -TaskName $task_name -Confirm:$false
}

# Define action: powershell.exe runs the wrapper
$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$wrapper_path`""

# Run as current user with Highest privileges (= admin without UAC at trigger time)
$task_principal = New-ScheduledTaskPrincipal `
    -UserId "$env:USERDOMAIN\$env:USERNAME" `
    -LogonType Interactive `
    -RunLevel Highest

$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -ExecutionTimeLimit ([TimeSpan]::Zero)

Register-ScheduledTask `
    -TaskName $task_name `
    -Action $action `
    -Principal $task_principal `
    -Settings $settings `
    -Description "Launch HWiNFO64.exe with logging path from temp file (no-UAC bench helper)"

Write-Host "[setup] task '$task_name' registered."
Write-Host "[setup] now run .\scripts\run_bench_auto.ps1 from a NORMAL PowerShell (no UAC)."
