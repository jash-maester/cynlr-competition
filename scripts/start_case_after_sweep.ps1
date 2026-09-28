# Start the case study (CynLR-Case) when the running sweep (CynLR-Sweep) has finished.
$w = "C:\CynLR\case_switch.log"
"watch $(Get-Date -Format s)" | Out-File $w -Encoding utf8
while ((Get-ScheduledTask -TaskName "CynLR-Sweep").State -eq "Running") { Start-Sleep -Seconds 5 }
Start-Sleep -Seconds 10
"sweep done $(Get-Date -Format s); python left: $((Get-Process python -ErrorAction SilentlyContinue).Count)" | Out-File $w -Append -Encoding utf8
Start-ScheduledTask -TaskName "CynLR-Case"
"started CynLR-Case $(Get-Date -Format s)" | Out-File $w -Append -Encoding utf8
