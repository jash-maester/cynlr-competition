# Start the coarse sweep when the slow-speed session (CynLR-Slow) has finished.
$w = "C:\CynLR\sweep_switch.log"
"watch $(Get-Date -Format s)" | Out-File $w -Encoding utf8
while ((Get-ScheduledTask -TaskName "CynLR-Slow").State -eq "Running") { Start-Sleep -Seconds 2 }
Start-Sleep -Seconds 10
"slow done $(Get-Date -Format s); python left: $((Get-Process python -ErrorAction SilentlyContinue).Count)" | Out-File $w -Append -Encoding utf8
Start-ScheduledTask -TaskName "CynLR-Sweep"
"started CynLR-Sweep $(Get-Date -Format s)" | Out-File $w -Append -Encoding utf8
