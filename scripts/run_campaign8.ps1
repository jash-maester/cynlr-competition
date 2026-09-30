# Repeat campaign (30 Sep - 1 Oct): 5 seeds x {informed per-speed lead, blind agent (blind-7 settings)}, 25 coarse
# cells + anchors, 120 s eval windows. Alternates informed / blind so a partial campaign stays balanced; the same seed
# gives both agents the same cell order (paired). Started by the CynLR-Campaign8 task; log C:\CynLR\campaign.log.
Set-Location C:\CynLR\repo
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"; $env:PYTHONUTF8 = "1"
$log = "C:\CynLR\campaign.log"
"campaign8 start $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
foreach ($s in 21, 22, 23, 24, 25) {
    foreach ($kind in "inf", "blind") {
        $n = "rep_${kind}_s$s"
        "run $n start $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
        uv run python scripts/online_run.py --hours 2.27 --run $n --config "configs/$n.yaml" *>> "C:\CynLR\campaign_console.log"
        "run $n end $(Get-Date -Format s) rc=$LASTEXITCODE" | Out-File $log -Append -Encoding utf8
        Start-Sleep -Seconds 15
    }
}
"campaign8 done $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
