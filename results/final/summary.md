# Final results (test split, 44 mazes, 120-step budget)

| Controller | Success | 8x8 | 16x16 | 32x32 |
| --- | --- | --- | --- | --- |
| Random | 13.6% | 41.7% | 6.2% | 0.0% |
| Greedy | 31.8% | 66.7% | 18.8% | 18.8% |
| Choice argmax only | 2.3% | 8.3% | 0.0% | 0.0% |
| Planner (no DAgger) | 38.6% | 83.3% | 37.5% | 6.2% |
| Planner + DAgger (ours, 3 seeds) | 51.5% | 83.3% | 62.5% | 12.5% |
| Oracle (true walls) | 86.4% | 100.0% | 100.0% | 62.5% |

Note: oracle solves 38/44 mazes within 120 steps (the other 6 need longer paths),
so the ceiling is 86.4% rather than 100%.
