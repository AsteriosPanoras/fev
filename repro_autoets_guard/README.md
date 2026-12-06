# AutoETS interval guard (demo, not a PR)

Prepared with assistance from Claude Code. The numbers come from runs on the author's machine (see `per_task_SQL.csv`).

- `models/statsforecast/model.py`: optional `interval_guard_k` (default `None` = unchanged behavior). For a series whose widest horizon interval is not finite or exceeds `k` x the range of its context, the quantile columns are replaced by SeasonalNaive's. Point forecasts are not changed.
- `run_autoets_guard.py OUT.jsonl [task ...]`: re-runs the wrapper's AutoETS logic per task and scores unguarded and guarded (K=100, plus K=10 and K=1000 as exploratory).
- `per_task_SQL.csv`: SQL per task, published AutoETS, unguarded, guarded.

Checked: the wrapper change matches the runner on rohlik_sales_1W, hierarchical_sales_1W, boomlet_772 and SZ_TAXI_1H, not on all 100 tasks. fev at 8c94aeb, statsforecast 2.0.1.


More detail (not in the issue):
- K=100 was fixed before the run; K=10 and K=1000 are exploratory (K=10 was slightly better on skill but made one task 2.8% worse).
- The guard fixes the extreme cases, it does not make AutoETS good everywhere (boomlet_1230 stays at 4.1 vs 2.0 for seasonal naive).
- redset_5T, redset_15T and boomlet_1209 have no published AutoETS row. Unguarded they give infinite predictions that the evaluator rejects; guarded they score SQL 4.3, 3.3, 3.1 (seasonal naive about 1.2 to 1.3). Whether the real wrapper fails there too was not checked.
- Skill score is my own computation against the published seasonal naive, not the official leaderboard number.
