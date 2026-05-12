# run_bench_auto.ps1 — HWiNFO Pro automated benchmark runner
#
# For each model in benchmark_models.json:
#   1. Ensure free disk space (delete oldest models if needed)
#   2. Self-convert to INT4/INT8/FP16 (if self_convert=true)
#   3. Download official OV IR variants (if available)
#   4. Start HWiNFO Pro logging to Benchmark/<alias>/
#   5. Run benchmark (NPU/GPU/CPU) -> phases.json in Benchmark/<alias>/
#   6. Stop HWiNFO; the CSV is left in the same dir
#
# Each model gets its own subdir: Benchmark/<alias>/{phases.json, hwinfo*.csv}

param(
    [string]$BenchConfig = "benchmark_models.json",
    [int]$Duration = 60,
    [int]$Idle = 60,
    [string[]]$Quants = @("int4", "int8", "fp16"),
    [string[]]$Sources = @("self", "official"),
    [string[]]$Devices = @("NPU", "GPU", "CPU"),
    [int]$LowSpaceThreshold = 30,
    [int]$LowSpaceTarget = 50,
    [string]$HWiNFOExe = "C:\Program Files\HWiNFO64\HWiNFO64.exe",
    [string[]]$OnlyAlias = @()
)

$ErrorActionPreference = "Continue"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$project_root = Split-Path -Parent $PSScriptRoot
$bench_root = Join-Path $project_root "Benchmark"
New-Item -ItemType Directory -Path $bench_root -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $project_root "models\official") -Force | Out-Null

function Get-FreeGB {
    [math]::Round((Get-PSDrive C).Free / 1GB, 1)
}

function Confirm-FreeSpace {
    param([int]$Threshold, [int]$Target)
    $free = Get-FreeGB
    if ($free -lt $Threshold) {
        Write-Host "[cleanup] free=${free}GB < ${Threshold}GB, removing oldest model dirs..."
        Get-ChildItem (Join-Path $project_root "models") -Directory -Exclude "official" |
            Sort-Object LastWriteTime | ForEach-Object {
                if ((Get-FreeGB) -lt $Target) {
                    Write-Host "  removing $($_.Name)"
                    Remove-Item $_.FullName -Recurse -Force -ErrorAction SilentlyContinue
                }
            }
        Write-Host "[cleanup] free now: $(Get-FreeGB) GB"
    }
}

function Convert-IfMissing {
    param([string]$ModelId, [string]$Quant, [string]$Pipeline, [string]$OutDir)
    if (Test-Path $OutDir) {
        Write-Host "  [skip ] $(Split-Path $OutDir -Leaf) already exists"
        return $true
    }
    Write-Host "  [conv ] $ModelId --weight-format $Quant --pipeline $Pipeline"
    & ".\.venv\Scripts\python.exe" ".\scripts\convert_model.py" `
        --model-id $ModelId `
        --weight-format $Quant `
        --pipeline $Pipeline `
        --out $OutDir 2>&1 | Out-Null
    return (Test-Path $OutDir)
}

function Get-OfficialIR {
    param([string]$HFRepo, [string]$Quant, [string]$OutDir)
    if (Test-Path $OutDir) {
        Write-Host "  [skip ] official $(Split-Path $OutDir -Leaf) already exists"
        return $true
    }
    $short = $HFRepo.Split("/")[1]
    $ov_repo = "OpenVINO/${short}-${Quant}-ov"
    Write-Host "  [DL   ] $ov_repo"
    & ".\.venv\Scripts\python.exe" "-c" @"
import sys
from huggingface_hub import snapshot_download
try:
    snapshot_download(repo_id='${ov_repo}', local_dir=r'${OutDir}')
except Exception as e:
    print(f'[DL failed] {e}')
    sys.exit(1)
"@ 2>&1 | Out-Null
    return (Test-Path $OutDir)
}

# Iterate models
$models = Get-Content (Join-Path $project_root $BenchConfig) | ConvertFrom-Json
if ($OnlyAlias -and $OnlyAlias.Count -gt 0) {
    $models = $models | Where-Object { $OnlyAlias -contains $_.alias }
    if (-not $models) {
        Write-Host "[error] OnlyAlias '$($OnlyAlias -join ',')' not found in $BenchConfig"
        exit 1
    }
    Write-Host "[start] $(@($models).Count) model(s) (filter: $($OnlyAlias -join ',')), free=$(Get-FreeGB) GB"
} else {
    Write-Host "[start] $($models.Count) models, free=$(Get-FreeGB) GB, bench_root=$bench_root"
}

foreach ($m in $models) {
    Confirm-FreeSpace -Threshold $LowSpaceThreshold -Target $LowSpaceTarget
    $alias = $m.alias
    $hf = $m.hf_repo
    $short = $hf.Split("/")[1]
    $owner = $hf.Split("/")[0]
    $pipeline = $m.pipeline

    $model_bench_dir = Join-Path $bench_root $alias
    New-Item -ItemType Directory -Path $model_bench_dir -Force | Out-Null
    $phases_out = Join-Path $model_bench_dir "phases.json"

    Write-Host ""
    Write-Host "================================================================"
    Write-Host "[$alias] hf=$hf pipeline=$pipeline  out=$model_bench_dir"
    Write-Host "         (free=$(Get-FreeGB) GB)"
    Write-Host "================================================================"

    # Step 1: convert / download all IR variants for this model
    foreach ($q in $Quants) {
        if ($Sources -contains "self" -and $m.self_convert) {
            $out_dir = Join-Path $project_root "models\${short}-${q}-self-ov"
            Convert-IfMissing -ModelId $hf -Quant $q -Pipeline $pipeline -OutDir $out_dir | Out-Null
        }
        if ($Sources -contains "official") {
            $out_dir = Join-Path $project_root "models\official\${owner}--${short}-${q}-ov"
            Get-OfficialIR -HFRepo $hf -Quant $q -OutDir $out_dir | Out-Null
        }
    }

    # Step 2: start HWiNFO Pro logging to per-model CSV (via scheduled task to avoid UAC)
    $csv_path = (Resolve-Path $model_bench_dir).Path | Join-Path -ChildPath "hwinfo.csv"
    $task = Get-ScheduledTask -TaskName "HWiNFO-Bench" -ErrorAction SilentlyContinue
    if ($task) {
        # Pass CSV path to the wrapper via temp file
        Set-Content -Path (Join-Path $env:TEMP "hwinfo_target.txt") -Value $csv_path -NoNewline
        Write-Host "[$alias] starting HWiNFO via ScheduledTask -> $csv_path"
        Start-ScheduledTask -TaskName "HWiNFO-Bench"
        Start-Sleep -Seconds 5
    } elseif (Test-Path $HWiNFOExe) {
        # Fallback: direct launch (will trigger UAC)
        Write-Host "[$alias] HWiNFO-Bench task not registered; using direct launch (may UAC prompt)"
        Write-Host "  hint: run .\scripts\setup_hwinfo_task.ps1 once (as admin) to avoid UAC"
        Start-Process $HWiNFOExe -ArgumentList "-l$csv_path" -PassThru | Out-Null
        Start-Sleep -Seconds 5
    } else {
        Write-Host "[$alias] HWiNFO64.exe not found — power measurement skipped"
    }

    # Step 3: bench (single alias, all available IR × devices)
    Write-Host "[$alias] bench starting (existing phases overwritten)"
    if (Test-Path $phases_out) { Remove-Item $phases_out -Force }
    & ".\.venv\Scripts\python.exe" ".\scripts\bench_power.py" `
        --bench-config (Join-Path $project_root $BenchConfig) `
        --duration $Duration `
        --idle-between $Idle `
        --only-alias $alias `
        --quants @Quants `
        --sources @Sources `
        --devices @Devices `
        --phases-out $phases_out

    # Step 4: stop HWiNFO (kill all HWiNFO64 processes; CSV remains in model dir)
    Get-Process -Name HWiNFO64 -ErrorAction SilentlyContinue | Stop-Process -Force
    Start-Sleep -Seconds 2

    # Sanity: latest CSV in model dir
    $csv = Get-ChildItem "$model_bench_dir\*.CSV", "$model_bench_dir\*.csv" -ErrorAction SilentlyContinue |
           Sort-Object LastWriteTime | Select-Object -Last 1
    if ($csv) {
        Write-Host "[$alias] csv=$($csv.Name) phases=$(Split-Path $phases_out -Leaf)"
    } else {
        Write-Host "[$alias] no HWiNFO CSV produced (Pro mode unavailable?)"
    }

    # Update progress log after each model
    & ".\.venv\Scripts\python.exe" ".\scripts\gen_bench_log.py" 2>&1 | Out-Null
    Write-Host "[$alias] Benchmark_log.md updated"
}

# Final aggregate analysis + plot across all model dirs
Write-Host ""
Write-Host "[aggregate] collecting all Benchmark/<alias>/{phases.json, *.csv} ..."
$all_phases = Get-ChildItem "$bench_root\*\phases.json" -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName }
$all_csvs = Get-ChildItem "$bench_root\*\*.CSV", "$bench_root\*\*.csv" -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName }

if ($all_phases.Count -gt 0 -and $all_csvs.Count -gt 0) {
    & ".\.venv\Scripts\python.exe" ".\scripts\analyze_power.py" `
        --csv $all_csvs --phases $all_phases
    & ".\.venv\Scripts\python.exe" ".\scripts\plot_bench.py" `
        --csv $all_csvs --phases $all_phases
}

Write-Host "[done] bench_root=$bench_root  free=$(Get-FreeGB) GB"
