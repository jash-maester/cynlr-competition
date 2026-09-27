# Overnight campaign: runs back to back (name:hours). Started by the CynLR-Campaign task; log C:\CynLR\campaign.log.
Set-Location C:\CynLR\repo
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"; $env:PYTHONUTF8 = "1"
$log = "C:\CynLR\campaign.log"
"campaign start $(Get-Date -Format s)" | Out-File $log -Encoding utf8
foreach ($spec in @("row500_base:0.31", "row500_scaled:0.31", "sweep_full:5.56", "sweep_coarse_blind:1.77")) {
    $n, $h = $spec.Split(":")
    "run $n start $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
    uv run python scripts/online_run.py --hours $h --run $n --config "configs/$n.yaml" *>> "C:\CynLR\campaign_console.log"
    "run $n end $(Get-Date -Format s) rc=$LASTEXITCODE" | Out-File $log -Append -Encoding utf8
    Start-Sleep -Seconds 15
}
"campaign done $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
