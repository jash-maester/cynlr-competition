# Adaptation benchmark, second batch: arm C (fast online adaptation on, otherwise arm A) then arm B (perturbations
# from minute 1), back to back on the same app launch. Started by the CynLR-Adapt2 task; each arm ~41 min.
Set-Location C:\CynLR\repo
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"; $env:PYTHONUTF8 = "1"
$log = "C:\CynLR\adapt_console.log"
"batch2 start $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
foreach ($arm in @(@("adapt_C_fast", "configs/adapt_C_fast.yaml"), @("adapt_B_early", "configs/adapt_B_early.yaml"))) {
    "arm $($arm[0]) start $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
    uv run python scripts/online_run.py --hours 0.7 --run $arm[0] --config $arm[1] *>> $log
    "arm $($arm[0]) end $(Get-Date -Format s) rc=$LASTEXITCODE" | Out-File $log -Append -Encoding utf8
    Start-Sleep -Seconds 20
}
"batch2 done $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
