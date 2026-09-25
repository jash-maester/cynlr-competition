# NOTES — evaluation harness (EV-1 / EV-2)

**Usage**
```
uv run python scripts/evaluate.py --methods echo lead abg hedge oracle sac:runs/<id1>,runs/<id2> \
    --profiles ideal nominal vm harsh ood --cells 100,10 200,50 300,25 500,10 500,100 --paths 96 \
    --command-clock 5.5 --baseline lead --workers 4 --tag full      # -> reports/results/full.{json,md}
uv run python scripts/make_figures.py --results reports/results/full.json          # (a) N x size heatmaps
uv run python scripts/make_figures.py --trace env:lead sac:runs/<id> --cell 200,50 --path 1   # (b)(c)(d)
uv run python scripts/make_figures.py --runs runs/<id1> runs/<id2>                 # (e) training curves
```
`--ckpt best` picks `best.pt` instead of `latest.pt` (the registry's `eval_mean` is the latest agent); `--no-base`
drops the `base:` rows; `--command-clock packet` = one command per packet.  Eval seeds are `--seed` + cell index
(>= 100000).  Figures land in `reports/figures/`.

**Routes.**  A classical name runs through `chase.classical.eval_grid.run_cell` (B = 1 twin, client-side
in-flight guard: the deployable client, identical to `reports/classical.md`).  `env:<name>`, `oracle`, `sac:` and
`base:` run inside `ChaseEnv` (B = 1, one command per clock slot, no guard — the loop the policies were trained
in).  Classical controllers score worse in the env route (lead ~2.3 % vs ~1.6-1.9 % at (200,50) nominal), so a
SAC run is compared to **its own `base:` row** (a = 0 in the same env) for the "residual beats its base" claim
and to the grid rows for "beats the best deployable classical client".

**Common random numbers.**  `ChaseEnv.reset(s)` seeds the twin with `default_rng(s).integers(2**31)`;
`harness.twin_seed` hands the same value to `run_cell`, so path i is the same path for every method in a cell
(tick counts agree exactly; tested).  Timing realisations differ slightly (guard skips, client-compute draws), so
the pairing is on the paths.  `--baseline X` adds a paired bootstrap of `method - X` per cell.

**Columns** (`.md`): `mean % / p95 %` of per-path Error % (flagged UI ticks / ticks, the twin's counter);
`pass %` = share of paths < 1 % with a percentile-bootstrap 95 % CI; `junction ±5` / `transient ±20` = share of
flagged ticks within 5 / 20 ticks of a path boundary; `timing` / `forecast` / `dither/clip` = miss split (active
command inside at a neighbouring tick / inside at none / the controller's own estimate was inside but the sent
command not); `H` = forecast horizon (ms); `d̂` / `d` = estimated / true send→apply delay (ms); `skip` = sends
withheld by the guard (0 in the env route).  Headline: best grid-route classical vs each SAC group
(mean ± std across the seeds listed in one `sac:` token) vs its base vs oracle.  Paired table: Δ mean (points),
Δ pass (points) with 95 % CIs and the share of paths the method wins.  `.json` keeps every per-path error
(`results[i].errors`, path order = pairing order) plus `extra` (seed, twin seed, kind, run dir, diagnostics).

**Adding a method.**  Classical: register it in `chase.classical.registry` and it works by name.  Any other
policy: add a `kind` to `harness.KINDS`, build `(env, act_fn, base_controller)` for it in
`harness.build_env_method` (B = 1 `ChaseEnv`; `act_fn(obs) -> action` already scaled) and a token rule in
`parse_methods`; `run_env_cell` + `EnvRecorder` give it the same metrics, error budget and traces for free.

**Cost.**  B = 1 Python loops: ~0.5-1 k env steps/s (~30 s per 32 paths at N = 200, ~3x at N = 500);
`--workers` runs (method, profile, cell) jobs in a process pool with one torch thread each.
