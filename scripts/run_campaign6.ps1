# Evening campaign (29 Sep): speed-500 blind rerun with the lead picked by the fitted tolerance (latched tight regime)
# and the tolerance calibration; the same six cells as b500_* (calibrated, uncalibrated, informed control), then a full
# blind sweep (blind 6) to check speeds 300-400. Started by the CynLR-Campaign6 task; log C:\CynLR\campaign.log.
Set-Location C:\CynLR\repo
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"; $env:PYTHONUTF8 = "1"
$log = "C:\CynLR\campaign.log"
"campaign6 start $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
foreach ($spec in @("b500_v3:0.37", "b500_v3nocal:0.37", "b500_inf2:0.37", "sweep_coarse_blind6:1.77")) {
    $n, $h = $spec.Split(":")
    "run $n start $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
    uv run python scripts/online_run.py --hours $h --run $n --config "configs/$n.yaml" *>> "C:\CynLR\campaign_console.log"
    "run $n end $(Get-Date -Format s) rc=$LASTEXITCODE" | Out-File $log -Append -Encoding utf8
    Start-Sleep -Seconds 15
}
"campaign6 done $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
