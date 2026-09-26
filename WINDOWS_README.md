# Windows day one — running the client against the real app

Everything below runs on the Windows test machine itself (localhost; the final numbers should never cross a
network hop: plans/08). The client is pure Python + NumPy (+ SciPy for the filters); no build step.

## 0. Before you start (5 min)

1. Install the app from `Install.exe` **as administrator** (Load/Save need it).
2. If the app hangs at launch or shows a blank panel: open `Cy_RL_PS.ini` next to the exe and set
   `DebugServerWaitOnLaunch=False`, then start it again.
3. Note the TCP port on the front panel (default **6102**). Only one client at a time is served.
4. Firewall: nothing is needed for localhost. If the agent runs on the Mac over the LAN (only for a first
   smoke test), allow inbound TCP 6102 in *Windows Defender Firewall → Advanced → Inbound Rules → New Rule →
   Port*, and use `--host <windows-ip>`.
5. Power plan **High performance**; close browsers/updates; keep the app window in the foreground and its size
   fixed for the whole session (the pane size is read once at start-up: SPEC §1).

## 1. Python (10 min)

Either `uv` (preferred; same lock file as the Mac):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"   # then reopen the terminal
cd C:\path\to\CynLR
uv sync                      # Python 3.12 + numpy/scipy/pyarrow/pyyaml/torch from uv.lock
uv run pytest tests/net -q   # stub-server round trip: must be green before touching the app
```

or a plain venv (if `uv` is blocked):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -e .             # pyproject.toml lists the dependencies; torch is only needed for the RL scripts
pytest tests/net -q
```

Python-on-Windows gotchas that matter for this client (all already handled in the scripts; do not "fix"):
- **Timer resolution.** `time.sleep()` and the default timer tick are 15.6 ms unless something raised the
  resolution. The scripts never sleep-poll: the loop blocks in `select()` on the socket with a timeout equal to
  the time to the next command-clock tick, and `time.perf_counter_ns()` is used for all timestamps. LabVIEW
  raises the system timer to 1 ms while the app runs, so `select()` timeouts are ~1 ms accurate.
- **`select()` on Windows only accepts sockets** (not pipes/files) — true for this client, so it works as-is.
- **GC pauses.** `run_live.py` calls `gc.freeze()` after setup so the controller and the imported modules are
  never scanned again; the remaining collections are sub-millisecond.
- **No `os.sched_setaffinity` / `SCHED_FIFO` on Windows** — skipped. If you see `late ticks > 1 %` in the
  summary, set the process priority with `Start-Process python -ArgumentList ... -Priority High` or Task
  Manager → Details → right-click → Set priority → High.
- Use `python` from the venv (not the Store alias); if `uv run` is slow to start, that is just the first
  import of torch — start the app first, the client second.

## 2. Measure the app first: `scripts/sysid.py` (≈ 8 min)

With the app running in **Testing Mode** (random paths; the `Auto?` button caption should read "Testing Mode"):

```powershell
uv run python scripts/sysid.py all --host 127.0.0.1 --port 6102 --log runs\sysid
```

Runs, each logged to `runs\sysid\<experiment>\` (packets/commands parquet + `meta.json` + `summary.json`):

| experiment | what it does | what to read in `summary.json` | status |
|---|---|---|---|
| `passive` (5 min, no commands) | just listens | `tx_period` (expect 6–8 ms), `tx_snapshot_refresh` (30–40 ms), `inter_arrival_ms.p99`, `stall_like_gaps`, `green_extremes` (pane size), `flagged_fraction` | implemented |
| `step` (40 jumps) | holds the blue, jumps it 200 px, holds | `obs_mode` (`abs_diff` expected: SPEC §5), `cmd_effect_delay_ms` p50/p95 (expect ≈ 5–15 ms), `n_steps` vs matches | implemented |
| `idle` (5 gaps) | streams, then stays silent 200 ms | `rx_idle_jump` (does the blue go to (0,0)?), `silence_to_jump_ms` (≈ 30 ms expected) | implemented |
| `tolerance` | holds the centre 5 s | — | TODO: offset sweep per size → box half-width, `>` vs `>=` |
| `rate` | sends at 0.5× / 1× / 2× the packet rate | `step_delay_all_phases` | schedule + log real; backlog analysis TODO |
| `cspeed` | 'C' speed 100 → 500 mid-path | — | TODO: does N change (junction spacing)? |

Run one experiment at a time with `sysid.py passive|step|idle ...` if anything fails; `--backend stub` runs the
same script against the simulator (dry run; do this once on the Mac before the trip).

Sanity checks while it runs: the app's blue dot must follow the commands in `step` (jumping between two
points), the packet rate printed at the end of every experiment must be > 100 Hz with `reconnects 0`, and
`bad_headers`/`short_payloads` in the stub sense do not exist here — instead watch the app's message box for
"bad command" lines (a desync: stop, note the commands sent, see re/SPEC.md §4).

## 3. Fit the `windows` profile: `scripts/fit_profile.py` (1 min)

```powershell
uv run python scripts/fit_profile.py --log runs\sysid --dry-run      # look first
uv run python scripts/fit_profile.py --log runs\sysid                # writes the `windows:` block
```

It appends (or replaces) a `windows:` profile in `configs/sim_profiles.yaml`; every key carries a comment
saying whether it was **fitted** (`tx_period`, `tx_jitter_sigma`, `tx_snapshot_refresh`, `obs_abs_diff`,
`rx_idle_jump`, and the measured command→effect delay in the header) or **copied from `nominal` / TODO**
(`ui_tick`, `rx_apply_floor` vs `net_one_way` split, stalls, junction ticks, strictness, pane size). Nothing
else in the file is touched. Check the fitted values against SPEC §8's ranges; a `tx_period` outside 5.5–9 ms
or a refresh outside 30–40 ms means the RE assumptions are off — stop and report before running anything else.

Then re-run the classical grid on that profile (background, ~10 min on 8 cores) so the simulator prediction
for the real machine exists before the live numbers do:

```powershell
uv run python scripts/eval_classical.py --profiles windows --clocks 5.5 --names lead abg hedge echo --out reports\classical_windows.md
```

## 4. Run a controller live: `scripts/run_live.py` (2 min per run)

```powershell
uv run python scripts/run_live.py --policy controller --controller lead --command-clock 5.5 --speed 200 --size 50 --seconds 120 --log runs\windows_day1\lead
uv run python scripts/run_live.py --policy controller --controller abg  --command-clock 5.5 --speed 200 --size 50 --seconds 120 --log runs\windows_day1\abg
uv run python scripts/run_live.py --policy controller --controller hedge --command-clock 5.5 --speed 200 --size 50 --seconds 120 --log runs\windows_day1\hedge
uv run python scripts/run_live.py --policy controller --controller echo --command-clock 5.5 --speed 200 --size 50 --seconds 60  --log runs\windows_day1\echo
```

What the flags do: `--command-clock 5.5` sends on a client clock (the event loop wakes on packet or tick);
`--max-inflight 1` (default) withholds a send while more than one command is unacknowledged (the filters'
own delay estimator, else the packet-acknowledgement guard) with a 5 ms rate floor and a 20 ms idle cap
(SPEC §4: never let the app's 30 ms idle event fire); `--speed/--size` go out in a 'C' frame at start;
tuned knobs come from `configs/classical_tuned.yaml` for `--tuned-cell PROFILE[,SPEED,SIZE]` (default:
`--profile nominal`; once the `windows` profile exists and `tune_filters.py` has run on it, use
`--tuned-cell windows,200,50`); `--controller-kw k=v` overrides single knobs; `--obs-mode auto` starts with
`abs_diff` and re-initialises the controller if the backend detects `blue_pos`.

Reading the end-of-run summary (also in `runs\...\meta.json` → `stats`):
- `packets … Hz; reconnects 0; late ticks N` — packet rate 125–165 Hz expected; **any reconnect = a desync**
  (the app's CRLF reads got a 0D 0A inside a payload, or a partial frame): stop and keep the log.
  `late ticks` > 1 % of the ticks = the Python process is being pre-empted (priority, power plan).
- `send interval ms: p50 …` — should sit between the clock (5.5) and the RX floor (5–8 ms). If p50 ≫ 8 ms
  the guard is throttling: the app applies commands slower than assumed — that is a real finding
  (`rx_apply_floor`), note it for `fit_profile`.
- `Error % proxy: flagged packets X % overall; N paths: mean, p95, pass` — the packet flags sample the app's
  per-tick error signal, so this tracks the app's own Error % (which resets per path; read the app's display
  for the authoritative number and note both). Path boundaries come from the controller's junction events
  (`n_junctions`) or a green jump.
- `mean diagnostics: d_hat_ms … refresh_ms_hat … n_hat` — `d_hat_ms` is the estimated send→apply delay
  (compare with `step`'s `cmd_effect_delay_ms`), `refresh_ms_hat` the snapshot refresh (compare with
  `passive`), `n_hat` the inferred speed setting.
- Expected on the simulator (nominal, (200, 50), 5.5 ms clock, 32 paths): lead ≈ 1.9 %, abg ≈ 2.0 %,
  hedge ≈ 16 %, echo ≈ 39 % mean Error %. The pass criterion for the twin is **±0.3 pp** between the app and
  the simulator's `windows` profile (plans/08); larger gaps go to `reports/sim2real.md` with the logs.

Every run's `packets.parquet`/`commands.parquet` replays deterministically on the Mac
(`run_live.py --backend replay --replay runs\windows_day1\lead --policy controller --controller lead`), so bring
the whole `runs\` directory back.

## 4b. Run the SAC policy: `run_live.py --policy sac` (2 min per run)

On the Mac, before the trip, export the chosen run as a bundle (self-contained: TorchScript actor, frozen
normaliser, resolved features / base knobs / guard, manifest with the run id, git commit and eval numbers) and
copy `deploy\<name>\` with the repo (`runs\` is not needed):

```bash
uv run python scripts/export_policy.py runs/residual_lead_nominal_s200z50_seed1_2f8fd1 --out deploy/residual_lead_s200z50_seed1
```

The export replays the bundle against the evaluation env on a twin seed and refuses (exit 1) unless every command is
identical (`manifest.json` → `verify.n_mismatch` must be 0). On Windows:

```powershell
uv run python scripts/run_live.py --policy sac --bundle deploy\residual_lead_s200z50_seed1 --seconds 120 --log runs\windows_day1\sac
uv run python scripts/run_live.py --policy controller --controller lead --command-clock 5.5 --speed 200 --size 50 --seconds 120 --log runs\windows_day1\lead_ab
```

Everything else comes from the bundle: command clock (5.5 ms), speed / size (the training cell, 200 / 50 — a
different `--speed/--size` prints an out-of-distribution WARNING), the base (`lead`, knobs of the training profile,
frozen), the in-flight guard of the training env (`--max-inflight 1`, `--min-send-ms 5`, counted by the base's own
delay estimator exactly as in the simulator). Alternate SAC / lead runs (A, B, A, B) at the same cell so the
Error % comparison is paired in time. `torch` is needed (`uv sync` installs it; the first import takes a few s —
start the app first).

What to read in the summary (in addition to section 4):
- the load line: `actor torchscript` (else `eager` — the TorchScript file did not load; the self-check still
  guarantees the same outputs) and no self-check error;
- `policy latency µs: command p50 … p99 …` + `stages` (base / obs_features / norm / actor / other): the whole
  per-command computation. It must stay well below the 5.5 ms clock; p99 > 2 ms or `late ticks > 1 %` → process
  priority High (section 1). On the Mac under heavy load it measured p50 ≈ 1.0 ms, half of it the `lead` base itself;
- `mean diagnostics: … abs_a=…` — mean |residual| in units of 2T (≈ 0.15–0.2 in the simulator); ≈ 0 or ≈ 1 means
  the observation is off-distribution (wrong cell, wrong obs mode) — stop and keep the log;
- `Error % proxy` vs the lead run next to it; simulator expectation (nominal, 200/50): SAC 1.68 % vs base 2.24 %
  mean Error % on the same eval seed (`runs/registry.csv`).

**Bundles for the Windows day** (`deploy/README.md`: what each is for, latency, re-export commands). All five load
with `--bundle` and gave 0 differing commands against the eval env at export. Pick by the measured stalls (section 2,
`sysid.py passive`; decision tree in `deploy/README.md`), and alternate each with its classical base at the same cell:

```powershell
# extreme stalls (>= 40 ms @ >= 1 %): pure SAC, no base (command p50 0.5 ms)
uv run python scripts/run_live.py --policy sac --bundle deploy\pure_dr2_s0 --speed 200 --size 50 --seconds 120 --log runs\windows_day1\pure_s0
# relaxed / nominal stalls, N >= 200: residual SAC on jpf_sa (p50 1.7 ms, p99 3.8 ms on the loaded Mac)
uv run python scripts/run_live.py --policy sac --bundle deploy\residual_jpf_sa_s0 --speed 200 --size 50 --seconds 120 --log runs\windows_day1\res_jpf_sa_s0
# speed 100 / size 10: blend-gate SAC on jpf (p50 1.6 ms, p99 4.0 ms)
uv run python scripts/run_live.py --policy sac --bundle deploy\blend_jpf_s1 --speed 100 --size 10 --seconds 120 --log runs\windows_day1\blend_jpf_s1
# alternative for (100, 10) / (300, 25) under stalls: blend-gate SAC on jpf_sa (p50 1.8 ms, p99 4.5 ms)
uv run python scripts/run_live.py --policy sac --bundle deploy\blend_jpf_sa_s1 --speed 100 --size 10 --seconds 120 --log runs\windows_day1\blend_jpf_sa_s1
# A/B partner (classical): the same base without SAC
uv run python scripts/run_live.py --policy controller --controller jpf_sa --command-clock 5.5 --speed 200 --size 50 --seconds 120 --log runs\windows_day1\jpf_sa_ab
```

These four were trained on a cell mix {(200, 50), (100, 10), (300, 25)}: any of the three is in distribution (no
WARNING); another cell prints the out-of-distribution WARNING. `jpf` / `jpf_sa` bundles build a path table on start
(0.5–2.4 s) and cost ≈ 3× a `lead`-base command (the particle filter in the junction window): check `late ticks` and
`policy latency … p99`; p99 > 5 ms → process priority High, else prefer `pure_dr2_s0` / the classical base. The blend
bundles also log `blend_g` / `blend_in_window` in `mean diagnostics` (only g inside the window means anything).

Other forms: `--policy sac --run runs\<id> [--ckpt best]` (needs the run dir + training code; `--tuned-cell PROFILE`
then picks the base knobs of another profile), `--actor eager`, `--controller-kw k=v` (override one base knob — out of
distribution, for diagnosis only). Replays work as for the controllers (`--backend replay --replay runs\windows_day1\sac
--policy sac --bundle deploy\…`).

## 5. If something goes wrong

| symptom | cause / fix |
|---|---|
| `ConnectionRefusedError` | app not running, wrong port, or another client is connected (one at a time) |
| packets arrive but the blue never moves | the app is in Learning mode with no path, or the commands are out of the clamp box (SPEC §1): try `--policy hold --hold 700 500` |
| `reconnects > 0` | desync; the client dithers 0D0A coordinates already — look for partial sends (`partial_sends`) and the app's message box |
| packet rate < 100 Hz | the app's TX loop is slower than assumed or the UI thread stalls: `passive` shows it (`stall_like_gaps`) |
| `late ticks` high | Python pre-empted: process priority High, power plan, nothing else running |
| `bundle self-check failed` / `obs_dim mismatch` | the bundle and the code disagree (different torch or a changed feature/obs layout): re-export from the same commit; `--actor eager` only fixes a TorchScript load error |
| `obs_mode` stays `unknown` | bytes 8–15 match neither reading; run `step` and look at the raw `f8/f9` in the parquet |
