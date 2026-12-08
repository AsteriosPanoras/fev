# AutoETS interval guard (demo, not a PR)

Prepared with assistance from Claude Code. The numbers come from runs on the author's machine (see `per_task_SQL.csv`).

- `models/statsforecast/model.py`: optional `interval_guard_k` (default `None` = unchanged behavior). If, at any step of the horizon, a quantile of a series is not finite or its widest interval exceeds `k` x the range of the context, the quantile columns of that series are replaced by SeasonalNaive's. Point forecasts are not changed.
- `run_autoets_guard.py OUT.jsonl [task ...]`: re-runs the wrapper's AutoETS logic per task and scores unguarded and guarded (K=100, plus K=10 and K=1000 as exploratory).
- `per_task_SQL.csv`: SQL per task, published AutoETS, unguarded, guarded.

Checked on all 100 tasks with the wrapper's own `_predict_window` (fev at 8c94aeb, statsforecast 2.0.1). AutoETS was fitted once per window and the same forecasts were used for the original code, guard off and guard on:
- With `interval_guard_k=None` the output is identical to the original wrapper.
- With `interval_guard_k=100` the point forecasts do not change, the SQL matches `per_task_SQL.csv`, and no task gets worse.

Fixed after a comment in the issue: the first version took the maximum width per series, which skips NaN, so a series with only some non-finite steps was missed. The fix flags 95 more series in m5_1M and 3 more in restaurant. The SQL of all tasks stays the same.

Known limitation: if the context is shorter than one season, SeasonalNaive also gives NaN. The guard cannot fill these steps, and the wrapper fills them with 0, as it does without the guard.


More detail (not in the issue):
- K=100 was fixed before the run; K=10 and K=1000 are exploratory and were re-run after the fix only on m5_1M and restaurant (K=10 was slightly better on skill but made one task 2.8% worse).
- The guard fixes the extreme cases, it does not make AutoETS good everywhere (boomlet_1230 stays at 4.1 vs 2.0 for seasonal naive).
- redset_5T, redset_15T and boomlet_1209 have no published AutoETS row. Unguarded they give infinite predictions that the evaluator rejects; guarded they score SQL 4.3, 3.3, 3.1 (seasonal naive about 1.2 to 1.3). The original wrapper fails there in the same way.
- Skill score is my own computation against the published seasonal naive, not the official leaderboard number.
