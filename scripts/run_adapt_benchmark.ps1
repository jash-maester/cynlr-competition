# Adaptation benchmark (plans/11): arm A (clean start) then arm B (perturbations from minute 1), back to back on the
# same app launch. Started by the CynLR-Adapt scheduled task in the interactive session; each arm ~41 min.
Set-Location C:\CynLR\repo
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"; $env:PYTHONUTF8 = "1"
$log = "C:\CynLR\adapt_console.log"
"start $(Get-Date -Format s)" | Out-File $log -Encoding utf8
foreach ($arm in @(@("adapt_A_clean", "configs/adapt_A_clean.yaml"), @("adapt_B_early", "configs/adapt_B_early.yaml"))) {
    "arm $($arm[0]) start $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
    uv run python scripts/online_run.py --hours 0.7 --run $arm[0] --config $arm[1] *>> $log
    "arm $($arm[0]) end $(Get-Date -Format s) rc=$LASTEXITCODE" | Out-File $log -Append -Encoding utf8
    Start-Sleep -Seconds 20
}
"done $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
