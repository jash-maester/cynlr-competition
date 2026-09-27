# Slow-speed / small-target session: four 10-min runs (speed 301 size 30 / 10, speed 500 size 50 / 10). Each run sets
# speed and size with 'C' at connect and triggers the CynLR-ClickSpeed operator task so the pace follows. Started by
# the CynLR-Slow task.
Set-Location C:\CynLR\repo
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"; $env:PYTHONUTF8 = "1"
$log = "C:\CynLR\slow_console.log"
"start $(Get-Date -Format s)" | Out-File $log -Encoding utf8
foreach ($n in @("slow_301_s30", "slow_301_s10", "slow_500_s50", "slow_500_s10")) {
    "run $n start $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
    uv run python scripts/online_run.py --hours 0.1667 --run $n --config "configs/$n.yaml" *>> $log
    "run $n end $(Get-Date -Format s) rc=$LASTEXITCODE" | Out-File $log -Append -Encoding utf8
    Start-Sleep -Seconds 15
}
"done $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
