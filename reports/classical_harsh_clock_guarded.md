# Classical tier — grid evaluation (2026-09-24)

Controllers: echo, spline, hedge · profiles: harsh · cells (speed, size): (100, 10), (200, 50), (300, 25), (500, 10), (500, 100) · 32 paths per cell · eval seed 100000 (+ cell index; common random numbers per cell) · send schedules: client command clock 5.5 ms · in-flight guard 1 · knobs: /Users/jash/Work/CynLR/configs/classical_tuned.yaml · 223 s on 8 workers.

Metric: the app's Error % per path (flagged UI ticks / ticks, from the twin's own counters); pass = Error % < 1 %, 95 % CI = percentile bootstrap over paths.  Error budget columns: `junction ±5` / `transient ±20` = share of flagged ticks within ±5 / ±20 ticks of a path boundary; misses split into `timing` (the active command was inside at the previous or next tick), `forecast` (inside at none of the three) and `dither/clip` (the controller's own estimate was inside, the dithered / clamped command was not); `H` = mean forecast horizon, `d̂` / `d` = estimated / true send→apply delay (ms), `skip` = sends withheld by the in-flight guard.

## Best controller per cell

| profile | speed | size | echo mean % | best (5.5 ms) |
|---|---|---|---|---|
| harsh | 100 | 10 | 67.43 | **hedge** 26.07 % (pass 0 %, p95 57.41) |
| harsh | 200 | 50 | 9.64 | **hedge** 27.47 % (pass 3 %, p95 84.27) |
| harsh | 300 | 25 | 17.74 | **hedge** 8.87 % (pass 0 %, p95 25.67) |
| harsh | 500 | 10 | 99.66 | **spline** 98.60 % (pass 0 %, p95 99.90) |
| harsh | 500 | 100 | 76.55 | **hedge** 36.95 % (pass 0 %, p95 65.85) |


## Full table

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | harsh | 100 | 10 | echo | 67.43 | 90.88 | 0 | [0, 0] | 3 % | 14 % | 6 % | 94 % | 0 % | nan | nan | 2.8 | 350 |
| 5.5 ms | harsh | 100 | 10 | spline | 31.32 | 53.52 | 0 | [0, 0] | 4 % | 23 % | 9 % | 90 % | 0 % | 64 | nan | 2.3 | 533 |
| 5.5 ms | harsh | 100 | 10 | **hedge** | 26.07 | 57.41 | 0 | [0, 0] | 5 % | 23 % | 12 % | 87 % | 1 % | 67 | nan | 2.2 | 578 |
| 5.5 ms | harsh | 200 | 50 | **echo** | 9.64 | 27.25 | 31 | [16, 47] | 2 % | 10 % | 46 % | 54 % | 0 % | nan | nan | 6.7 | 4677 |
| 5.5 ms | harsh | 200 | 50 | spline | 38.43 | 100.00 | 3 | [0, 9] | 3 % | 11 % | 1 % | 99 % | 0 % | 52 | nan | 199.5 | 4641 |
| 5.5 ms | harsh | 200 | 50 | hedge | 27.47 | 84.27 | 3 | [0, 9] | 2 % | 10 % | 2 % | 98 % | 0 % | 53 | nan | 102.4 | 4518 |
| 5.5 ms | harsh | 300 | 25 | echo | 17.74 | 50.85 | 19 | [6, 34] | 1 % | 7 % | 34 % | 66 % | 0 % | nan | nan | 3.0 | 2794 |
| 5.5 ms | harsh | 300 | 25 | spline | 10.29 | 38.91 | 3 | [0, 9] | 2 % | 14 % | 9 % | 91 % | 0 % | 54 | nan | 9.6 | 2747 |
| 5.5 ms | harsh | 300 | 25 | **hedge** | 8.87 | 25.67 | 0 | [0, 0] | 2 % | 13 % | 10 % | 90 % | 0 % | 53 | nan | 9.5 | 2776 |
| 5.5 ms | harsh | 500 | 10 | echo | 99.66 | 100.00 | 0 | [0, 0] | 1 % | 3 % | 0 % | 100 % | 0 % | nan | nan | 7.2 | 11671 |
| 5.5 ms | harsh | 500 | 10 | **spline** | 98.60 | 99.90 | 0 | [0, 0] | 1 % | 3 % | 1 % | 99 % | 0 % | 54 | nan | 7.8 | 11248 |
| 5.5 ms | harsh | 500 | 10 | hedge | 98.64 | 99.79 | 0 | [0, 0] | 1 % | 3 % | 2 % | 98 % | 0 % | 55 | nan | 7.4 | 11276 |
| 5.5 ms | harsh | 500 | 100 | echo | 76.55 | 94.27 | 0 | [0, 0] | 1 % | 3 % | 0 % | 100 % | 0 % | nan | nan | 9.4 | 12677 |
| 5.5 ms | harsh | 500 | 100 | spline | 37.31 | 63.60 | 0 | [0, 0] | 1 % | 5 % | 4 % | 96 % | 0 % | 54 | nan | 61.1 | 12747 |
| 5.5 ms | harsh | 500 | 100 | **hedge** | 36.95 | 65.85 | 0 | [0, 0] | 1 % | 4 % | 4 % | 96 % | 0 % | 54 | nan | 54.0 | 12730 |
