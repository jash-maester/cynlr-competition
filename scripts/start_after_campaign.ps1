# Start CynLR-Campaign3 when CynLR-Campaign has finished.
$w = "C:\CynLR\campaign_switch.log"
"watch $(Get-Date -Format s)" | Out-File $w -Encoding utf8
while ((Get-ScheduledTask -TaskName "CynLR-Campaign").State -eq "Running") { Start-Sleep -Seconds 5 }
Start-Sleep -Seconds 10
"campaign done $(Get-Date -Format s); python left: $((Get-Process python -ErrorAction SilentlyContinue).Count)" | Out-File $w -Append -Encoding utf8
Start-ScheduledTask -TaskName "CynLR-Campaign3"
"started CynLR-Campaign3 $(Get-Date -Format s)" | Out-File $w -Append -Encoding utf8
