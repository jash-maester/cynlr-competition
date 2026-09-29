# Day campaign (29 Sep, unattended): waits for campaign 4 (CynLR-Campaign, blind sweep 4) to finish, then
#   blind sweep 5 (flag fit v2: tolerance lower bound from all-hit windows; estimates feed the policy state + reward),
#   the speed-500 blind diagnosis (same 6 cells: blind + feed, blind without feed, informed),
#   speed-500 lead push case studies (500/30, 500/10),
#   repeats with another cell order (seed 13): informed per-speed lead, blind sweep 5.
# Started by the CynLR-Campaign5 task; log C:\CynLR\campaign.log.
Set-Location C:\CynLR\repo
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"; $env:PYTHONUTF8 = "1"
$log = "C:\CynLR\campaign.log"
"campaign5 waiting $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
while ((Get-ScheduledTask -TaskName "CynLR-Campaign").State -eq "Running") { Start-Sleep -Seconds 10 }
Start-Sleep -Seconds 15
"campaign5 start $(Get-Date -Format s); python left: $((Get-Process python -ErrorAction SilentlyContinue).Count)" | Out-File $log -Append -Encoding utf8
$runs = @("sweep_coarse_blind5:1.77", "b500_feed:0.37", "b500_nofeed:0.37", "b500_inf:0.37",
          "cs_500_30b:0.49", "cs_500_10b:0.49", "sweep_coarse_sched13:1.77", "sweep_coarse_blind5s13:1.77")
foreach ($spec in $runs) {
    $n, $h = $spec.Split(":")
    "run $n start $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
    uv run python scripts/online_run.py --hours $h --run $n --config "configs/$n.yaml" *>> "C:\CynLR\campaign_console.log"
    "run $n end $(Get-Date -Format s) rc=$LASTEXITCODE" | Out-File $log -Append -Encoding utf8
    Start-Sleep -Seconds 15
}
"campaign5 done $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
