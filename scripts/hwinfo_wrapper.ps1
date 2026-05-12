# hwinfo_wrapper.ps1 — invoked by scheduled task "HWiNFO-Bench"
#
# Reads CSV target path from $env:TEMP\hwinfo_target.txt and launches
# HWiNFO64.exe with -l<csv_path>. Runs elevated via the scheduled task.

$target_file = Join-Path $env:TEMP "hwinfo_target.txt"
$hwinfo_exe = "C:\Program Files\HWiNFO64\HWiNFO64.exe"

if (-not (Test-Path $target_file)) {
    "[hwinfo_wrapper] no target file: $target_file" | Out-File "$env:TEMP\hwinfo_wrapper.log"
    exit 1
}

$csv_path = (Get-Content $target_file -Raw).Trim()
"[hwinfo_wrapper] launching $hwinfo_exe -l$csv_path" | Out-File "$env:TEMP\hwinfo_wrapper.log"

# Launch HWiNFO with the requested CSV path. -l<path> (no space).
& $hwinfo_exe "-l$csv_path"
