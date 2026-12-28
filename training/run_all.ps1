<#
.SYNOPSIS
    Windows PowerShell reproducible runner for Pakistani Road Damage Detection.
.EXAMPLE
    .\run_all.ps1 -Stage phase1
    .\run_all.ps1 -Stage phase2
    .\run_all.ps1 -Stage phase3
    .\run_all.ps1 -Stage phase4
    .\run_all.ps1 -Stage all
#>
param(
    [ValidateSet("phase1", "phase2", "phase3", "phase4", "all")]
    [string]$Stage = "all"
)

$ErrorActionPreference = "Stop"
$Py = ".\.venv\Scripts\python.exe"

function Run-Step($ScriptPath) {
    Write-Host "`n>>> Running $ScriptPath" -ForegroundColor Cyan
    & $Py $ScriptPath
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed with exit code ${LASTEXITCODE}: $ScriptPath"
    }
}

function Run-Phase1 {
    Run-Step "scripts/01_collect_kartaview.py"
    Run-Step "scripts/02_collect_wikimedia.py"
    Run-Step "scripts/03_collect_open_datasets.py"
    Run-Step "scripts/04_extract_video_frames.py"
    Run-Step "scripts/05_clean_and_dedup.py"
    Run-Step "scripts/06_anonymize_privacy.py"
    Run-Step "scripts/07_dataset_stats.py"
}

function Run-Phase2 {
    Run-Step "scripts/00_setup_check.py"
    Run-Step "scripts/08_split_and_annotate.py"
}

function Run-Phase3 {
    Run-Step "scripts/09_eval_e1_domain_gap.py"
    Run-Step "scripts/10_train_e2_finetune.py"
    Run-Step "scripts/11_train_e4_lightweight.py"
}

function Run-Phase4 {
    Run-Step "scripts/12_evaluate_and_analyze.py"
}

switch ($Stage) {
    "phase1" { Run-Phase1 }
    "phase2" { Run-Phase2 }
    "phase3" { Run-Phase3 }
    "phase4" { Run-Phase4 }
    "all" {
        Run-Phase1
        Run-Phase2
        if (Test-Path "data/manual_review/REVIEW_PENDING.txt") {
            Write-Host "`n[STOP] Human manual review of val & test labels is pending." -ForegroundColor Yellow
            Write-Host "Import verified labels with scripts/08b_import_verified_labels.py, then run:" -ForegroundColor Yellow
            Write-Host "  .\run_all.ps1 -Stage phase3" -ForegroundColor Yellow
            Write-Host "  .\run_all.ps1 -Stage phase4" -ForegroundColor Yellow
            exit 0
        }
        Run-Phase3
        Run-Phase4
    }
}
