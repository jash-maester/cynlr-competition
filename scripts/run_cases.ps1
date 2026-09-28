# Case studies back to back (28 Sep evening): 150/10, 100/20, 500/30. Started by the CynLR-Cases task.
Set-Location C:\CynLR\repo
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"; $env:PYTHONUTF8 = "1"
$log = "C:\CynLR\cases.log"
"cases start $(Get-Date -Format s)" | Out-File $log -Encoding utf8
foreach ($n in @("cs_150_10", "cs_100_20", "cs_500_30")) {
    "run $n start $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
    uv run python scripts/online_run.py --hours 0.57 --run $n --config "configs/$n.yaml" *>> "C:\CynLR\cases_console.log"
    "run $n end $(Get-Date -Format s) rc=$LASTEXITCODE" | Out-File $log -Append -Encoding utf8
    Start-Sleep -Seconds 15
}
"cases done $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
