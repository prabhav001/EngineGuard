# Drift replay (PSI threshold 0.42)

- Reference: per-flight condition means of engines [2, 5, 10, 16] (269 flights)
- Window: last 30 flights per engine, scored from flight 15

| Engine | Role | Flight class | Flights scored | Share flagged | First flagged cycle | Median max PSI | Max PSI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | test | 3 | 45 | 0% | never | 0.25 | 0.38 |
| 14 | test | 1 | 62 | 100% | 15 | 3.03 | 3.03 |
| 15 | test | 2 | 53 | 100% | 15 | 1.59 | 1.83 |
| 18 | held-out dev (control) | 3 | 57 | 23% | 15 | 0.37 | 0.56 |
| 20 | held-out dev (control) | 3 | 52 | 12% | 58 | 0.19 | 0.67 |
