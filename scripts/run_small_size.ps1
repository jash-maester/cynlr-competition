# Small-target runs: size 30, 20, 10 (15 min each) at the user's fastest pace. The exploration decay T is passed as
# the first argument (tuned). Started by the CynLR-Small task.
param([double]$TDecay = 30.0)
Set-Location C:\CynLR\repo
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"; $env:PYTHONUTF8 = "1"
$log = "C:\CynLR\small_console.log"
"start $(Get-Date -Format s) t_decay $TDecay" | Out-File $log -Encoding utf8
foreach ($s in @("30", "20", "10")) {
    "run small_size_$s start $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
    uv run python scripts/online_run.py --hours 0.25 --run "small_size_$s" --config "configs/small_size_$s.yaml" --set "explore.t_decay_s=$TDecay" *>> $log
    "run small_size_$s end $(Get-Date -Format s) rc=$LASTEXITCODE" | Out-File $log -Append -Encoding utf8
    Start-Sleep -Seconds 15
}
"done $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
