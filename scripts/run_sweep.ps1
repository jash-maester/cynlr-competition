# Speed x size sweep (plans/12). Argument: config name under configs/ (e.g. sweep_coarse) and hours.
# Started by the CynLR-Sweep task.
param([string]$Name = "sweep_coarse", [double]$Hours = 1.77)
Set-Location C:\CynLR\repo
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"; $env:PYTHONUTF8 = "1"
$log = "C:\CynLR\sweep_console.log"
"run $Name start $(Get-Date -Format s)" | Out-File $log -Encoding utf8
uv run python scripts/online_run.py --hours $Hours --run $Name --config "configs/$Name.yaml" *>> $log
"run $Name end $(Get-Date -Format s) rc=$LASTEXITCODE" | Out-File $log -Append -Encoding utf8
