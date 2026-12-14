# Run the E2 baselines sequentially and record every run.
#
# Baselines:
#   - mlp                  (official tuned configuration)
#   - mlp-piecewiselinear  (official tuned configuration)
#
# Datasets: california, churn, house
# Seeds:    0, 1, 2
#
# Each run derives its config from the official `0-evaluation/0.toml`, changes
# only the seed, and writes outputs under `results/raw/runs/E2-baseline/`.
# Run configs, logs, reports and DONE markers are kept for traceability;
# `results/raw/E2/runs.csv` is the small, reviewable execution ledger.

param(
    [string]$Python = "python",
    [switch]$Help
)

if ($Help) {
    Write-Host @"
Usage: ./run_e2_baselines.ps1 [-Python <path>] [-Help]

Runs the E2 baseline matrix (mlp, mlp-piecewiselinear) across california / churn /
house with seeds 0-2. Each run's TOML, log, report.json and DONE marker are saved
under results/raw/runs/E2-baseline/; the compact ledger is results/raw/E2/runs.csv.

Parameters:
  -Python  Python interpreter to use (default: 'python' on PATH).
  -Help    Print this message and exit.
"@
    exit 0
}

$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Model = Join-Path $Root "src\bin\model.py"
$ResultsDir = Join-Path $Root "results\raw\E2"
$CsvPath = Join-Path $ResultsDir "runs.csv"

$Methods = @("mlp", "mlp-piecewiselinear")
$Datasets = @("california", "churn", "house")
$Seeds = @(0, 1, 2)

if (-not (Test-Path $Python)) {
    throw "Python executable not found: $Python"
}
if (-not (Test-Path $Model)) {
    throw "Model entry point not found: $Model"
}

New-Item -ItemType Directory -Force $ResultsDir | Out-Null
# PowerShell 5 `Set-Content -Encoding UTF8` writes a BOM; keep the ledger BOM-free.
# Only create the header once, so resuming a finished experiment cannot wipe the ledger.
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
if (-not (Test-Path $CsvPath)) {
    [System.IO.File]::WriteAllText(
        $CsvPath,
        "timestamp,commit,method,dataset,seed,exit_code,duration_sec,status,report`r`n",
        $Utf8NoBom
    )
}

$Commit = (git -C $Root rev-parse --short HEAD).Trim()
$env:OMP_NUM_THREADS = "14"
$env:MKL_NUM_THREADS = "14"

$Total = $Methods.Count * $Datasets.Count * $Seeds.Count
$Index = 0
$Failures = 0

foreach ($Method in $Methods) {
    foreach ($Dataset in $Datasets) {
        $OfficialConfig = Join-Path $Root "results\raw\upstream\$Method\$Dataset\0-evaluation\0.toml"
        if (-not (Test-Path $OfficialConfig)) {
            Write-Warning "Missing official config: $OfficialConfig"
            $Failures += 1
            continue
        }

        $RunDir = Join-Path $Root "results\raw\runs\E2-baseline\$Method\$Dataset"
        New-Item -ItemType Directory -Force $RunDir | Out-Null

        foreach ($Seed in $Seeds) {
            $Index += 1
            $ConfigPath = Join-Path $RunDir "$Seed.toml"
            $LogPath = Join-Path $RunDir "$Seed.log"
            $ReportPath = Join-Path $RunDir "$Seed\report.json"

            $ConfigText = Get-Content -Path $OfficialConfig -Raw
            $ConfigText = $ConfigText -replace "(?m)^seed\s*=\s*\d+", "seed = $Seed"
            # tomli rejects a UTF-8 BOM; PowerShell 5 Set-Content -Encoding UTF8 adds one.
            [System.IO.File]::WriteAllText(
                $ConfigPath,
                $ConfigText,
                (New-Object System.Text.UTF8Encoding($false))
            )

            Write-Host "[$Index/$Total] $Method / $Dataset / seed=$Seed"
            $Stopwatch = [System.Diagnostics.Stopwatch]::StartNew()
            # With "Stop", PowerShell treats the first stderr write (tqdm progress)
            # of a native command as a terminating error and kills the run.
            $SavedErrorAction = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            try {
                & $Python $Model $ConfigPath --force 2>&1 |
                    ForEach-Object {
                        if ($_ -is [System.Management.Automation.ErrorRecord]) {
                            $_.ToString()
                        }
                        else {
                            $_
                        }
                    } |
                    Out-File -FilePath $LogPath -Encoding utf8
                $ExitCode = $LASTEXITCODE
            }
            catch {
                $ExitCode = -1
                $_ | Out-String | Add-Content -Path $LogPath
            }
            finally {
                $ErrorActionPreference = $SavedErrorAction
            }
            $Stopwatch.Stop()

            $HasDone = Test-Path (Join-Path $RunDir "$Seed\DONE")
            $Status = if ($ExitCode -eq 0 -and $HasDone) { "ok" } else { "failed" }
            if ($Status -ne "ok") {
                $Failures += 1
            }

            [pscustomobject]@{
                timestamp    = (Get-Date -Format "yyyy-MM-dd HH:mm:ss")
                commit       = $Commit
                method       = $Method
                dataset      = $Dataset
                seed         = $Seed
                exit_code    = $ExitCode
                duration_sec = [math]::Round($Stopwatch.Elapsed.TotalSeconds, 1)
                status       = $Status
                report       = $ReportPath.Substring($Root.Length + 1).Replace("\", "/")
            } | Export-Csv -Path $CsvPath -Append -NoTypeInformation -Encoding UTF8
        }
    }
}

Write-Host "E2 finished: $($Total - $Failures)/$Total runs ok; ledger: $CsvPath"
if ($Failures -gt 0) {
    exit 1
}
