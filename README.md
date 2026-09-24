# Chase the Dot

Tracking-control challenge: steer a blue dot over TCP so it follows a green dot moving along random paths,
keeping Error % < 1 %. Built sim-first on macOS from a reverse-engineered spec of the Windows app, then
validated on real hardware.

- Plans and orchestration: [`plans/KICKOFF.md`](plans/KICKOFF.md), [`plans/README.md`](plans/README.md)
- Behavioural spec of the app (recovered): `re/SPEC.md`
- Package: `chase/` (sim, envs, classical, rl, eval) · configs in `configs/` · scripts in `scripts/`

```bash
uv sync
uv run python re/tools/extract.py      # regenerate re/extracted from the zip (gitignored)
uv run pytest -q
```
