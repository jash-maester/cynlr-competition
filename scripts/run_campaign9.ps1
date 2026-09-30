# Learned-lead A/B (1 Oct): waits for campaign 8 (CynLR-Campaign8, the 5-seed repeat) to finish, then installs the
# updated code (C:\CynLR\repo_update.tar, synced while campaign 8 was running so its runs kept their code) and runs:
#   case studies 500/30, 500/50, 500/10: current speed-500 lead vs the learned predictor (85 / 100 ms, re-queried or
#   fixed between snapshots), interleaved 60 s blocks, 5 rounds;
#   blind A/B on the b500 cells: blind-7 agent with the current speed-500 lead vs with the learned lead.
# Started by the CynLR-Campaign9 task; log C:\CynLR\campaign.log.
$log = "C:\CynLR\campaign.log"
"campaign9 waiting $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
while ((Get-ScheduledTask -TaskName "CynLR-Campaign8").State -eq "Running") { Start-Sleep -Seconds 15 }
Start-Sleep -Seconds 15
Set-Location C:\CynLR
tar -xf C:\CynLR\repo_update.tar -C C:\CynLR\repo
Set-Location C:\CynLR\repo
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"; $env:PYTHONUTF8 = "1"
"campaign9 start $(Get-Date -Format s); code updated; python left: $((Get-Process python -ErrorAction SilentlyContinue).Count)" | Out-File $log -Append -Encoding utf8
foreach ($spec in @("cs_500_30L:0.40", "cs_500_50L:0.40", "cs_500_10L:0.40", "b500L_ctrl:0.47", "b500L_learned:0.47")) {
    $n, $h = $spec.Split(":")
    "run $n start $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
    uv run python scripts/online_run.py --hours $h --run $n --config "configs/$n.yaml" *>> "C:\CynLR\campaign_console.log"
    "run $n end $(Get-Date -Format s) rc=$LASTEXITCODE" | Out-File $log -Append -Encoding utf8
    Start-Sleep -Seconds 15
}
"campaign9 done $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
