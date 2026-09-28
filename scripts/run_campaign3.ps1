# Speed-500 lead test (28 Sep): two-point lead vs quadratic lead vs quadratic with tau 70 ms, sizes 10-50, each from
# the full sweep's final agent. Started by CynLR-Campaign3 (after campaign 2); log C:\CynLR\campaign.log.
Set-Location C:\CynLR\repo
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"; $env:PYTHONUTF8 = "1"
$log = "C:\CynLR\campaign.log"
"campaign3 start $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
foreach ($n in @("row500b_twopoint", "row500b_poly2", "row500b_poly2_tau70")) {
    "run $n start $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
    uv run python scripts/online_run.py --hours 0.31 --run $n --config "configs/$n.yaml" *>> "C:\CynLR\campaign_console.log"
    "run $n end $(Get-Date -Format s) rc=$LASTEXITCODE" | Out-File $log -Append -Encoding utf8
    Start-Sleep -Seconds 15
}
"campaign3 done $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
