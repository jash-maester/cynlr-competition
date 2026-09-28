# Morning campaign (28 Sep): blind coarse sweep with the fast offset layer (sweep_coarse_blind2), then the
# outlier-cell re-run (outliers_1). Started by the CynLR-Campaign task; log C:\CynLR\campaign.log.
Set-Location C:\CynLR\repo
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"; $env:PYTHONUTF8 = "1"
$log = "C:\CynLR\campaign.log"
"campaign2 start $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
foreach ($spec in @("sweep_coarse_blind2:1.77", "outliers_1:0.60")) {
    $n, $h = $spec.Split(":")
    "run $n start $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
    uv run python scripts/online_run.py --hours $h --run $n --config "configs/$n.yaml" *>> "C:\CynLR\campaign_console.log"
    "run $n end $(Get-Date -Format s) rc=$LASTEXITCODE" | Out-File $log -Append -Encoding utf8
    Start-Sleep -Seconds 15
}
"campaign2 done $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
