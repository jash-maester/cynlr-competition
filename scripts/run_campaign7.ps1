# Night (29-30 Sep): blind sweep 7 (strict tight-regime entry + backlog guard), started when blind sweep 6
# (CynLR-Sweep) has finished. Started by the CynLR-Campaign7 task; log C:\CynLR\campaign.log.
Set-Location C:\CynLR\repo
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"; $env:PYTHONUTF8 = "1"
$log = "C:\CynLR\campaign.log"
"campaign7 waiting $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
while ((Get-ScheduledTask -TaskName "CynLR-Sweep").State -eq "Running") { Start-Sleep -Seconds 10 }
Start-Sleep -Seconds 15
"campaign7 start $(Get-Date -Format s); python left: $((Get-Process python -ErrorAction SilentlyContinue).Count)" | Out-File $log -Append -Encoding utf8
$n = "sweep_coarse_blind7"
"run $n start $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
uv run python scripts/online_run.py --hours 1.77 --run $n --config "configs/$n.yaml" *>> "C:\CynLR\campaign_console.log"
"run $n end $(Get-Date -Format s) rc=$LASTEXITCODE" | Out-File $log -Append -Encoding utf8
"campaign7 done $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
