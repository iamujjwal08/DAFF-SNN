# Runs the three experiments with identical folds/seed/model, then builds the comparison.
# Usage (PowerShell, venv active):  .\run_three_way.ps1 -Folds chb01,chb03,chb05
# Disk: each experiment writes its own float16 cache (about the size of the EDFs you include).
param([string[]]$Folds = @())
$ErrorActionPreference = "Stop"
foreach ($e in "contaminated", "tvd", "existing") {
    $cfg = @("--config", "config/cpu_config.yaml", "config/exp_$e.yaml")
    python main.py prepare @cfg
    if ($Folds.Count -gt 0) { python main.py train @cfg --folds @Folds --name $e }
    else                    { python main.py train @cfg --name $e }
}
python main.py compare
