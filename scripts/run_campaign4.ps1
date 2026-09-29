# Night campaign (29 Sep): informed coarse sweep with the speed-scheduled lead (sweep_coarse_sched, flag fit logged),
# then the blind coarse sweep with the online flag fit applied (sweep_coarse_blind4). Started by the CynLR-Campaign
# task; log C:\CynLR\campaign.log.
Set-Location C:\CynLR\repo
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"; $env:PYTHONUTF8 = "1"
$log = "C:\CynLR\campaign.log"
"campaign4 start $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
foreach ($spec in @("sweep_coarse_sched:1.77", "sweep_coarse_blind4:1.77")) {
    $n, $h = $spec.Split(":")
    "run $n start $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
    uv run python scripts/online_run.py --hours $h --run $n --config "configs/$n.yaml" *>> "C:\CynLR\campaign_console.log"
    "run $n end $(Get-Date -Format s) rc=$LASTEXITCODE" | Out-File $log -Append -Encoding utf8
    Start-Sleep -Seconds 15
}
"campaign4 done $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
