# Wait for arm A to end, stop the first benchmark task during its 20 s pause (before it starts arm B), then start
# the second batch (arm C, then arm B). Runs as the CynLR-Switch task in the interactive session.
$log = "C:\CynLR\adapt_console.log"
$w = "C:\CynLR\switch.log"
"watch $(Get-Date -Format s)" | Out-File $w -Encoding utf8
while (-not (Select-String -Path $log -Pattern "arm adapt_A_clean end" -Quiet)) { Start-Sleep -Seconds 1 }
Stop-ScheduledTask -TaskName "CynLR-Adapt"
Start-Sleep -Seconds 3
"stopped CynLR-Adapt $(Get-Date -Format s); python left: $((Get-Process python -ErrorAction SilentlyContinue).Count)" | Out-File $w -Append -Encoding utf8
Start-ScheduledTask -TaskName "CynLR-Adapt2"
"started CynLR-Adapt2 $(Get-Date -Format s)" | Out-File $w -Append -Encoding utf8
