# Lead + exploration schedule: a 30-min steady run (steady_lead) then the decay tuning, four 15-min runs back to back
# (off, 10, 30, 90 s). Started by the CynLR-Tune task.
Set-Location C:\CynLR\repo
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"; $env:PYTHONUTF8 = "1"
$log = "C:\CynLR\tune_console.log"
"start $(Get-Date -Format s)" | Out-File $log -Encoding utf8
"run steady_lead start $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
uv run python scripts/online_run.py --hours 0.5 --run steady_lead --config configs/steady_lead.yaml *>> $log
"run steady_lead end $(Get-Date -Format s) rc=$LASTEXITCODE" | Out-File $log -Append -Encoding utf8
Start-Sleep -Seconds 15
foreach ($n in @("off", "10", "30", "90")) {
    "run tune_decay_$n start $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
    uv run python scripts/online_run.py --hours 0.25 --run "tune_decay_$n" --config "configs/tune_decay_$n.yaml" *>> $log
    "run tune_decay_$n end $(Get-Date -Format s) rc=$LASTEXITCODE" | Out-File $log -Append -Encoding utf8
    Start-Sleep -Seconds 15
}
"done $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
