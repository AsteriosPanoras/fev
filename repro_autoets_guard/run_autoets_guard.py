"""Run the fev-bench AutoETS wrapper logic once per task and score unguarded + guarded interval variants.
usage: run_autoets_guard.py OUT.jsonl [task_name ...]   (no names = all tasks, cheapest published first)
Replicates models/statsforecast/model.py (auto_ets, max_season_length=200, max_context_length=1000)."""
import json, os, sys, time, warnings
import numpy as np, pandas as pd
import fev
from statsforecast import StatsForecast
from statsforecast.models import AutoETS, SeasonalNaive

import pathlib
REPO = pathlib.Path(__file__).resolve().parents[1]  # root of the fev repository
KS = [100, 10, 1000]  # first = primary
DEFAULTS = {"YE": 1, "QE": 4, "ME": 12, "SME": 24, "W": 1, "D": 7, "B": 5, "bh": 9, "h": 24, "min": 1440, "s": 1, "ms": 1, "us": 1, "ns": 1}
MAJOR = {"H": "h", "BH": "bh", "cbh": "bh", "CBH": "bh", "T": "min", "S": "s", "L": "ms", "U": "us", "N": "ns", "C": "B", "M": "ME", "BM": "ME", "BME": "ME",
         "CBM": "ME", "CBME": "ME", "MS": "ME", "BMS": "ME", "CBMS": "ME", "SM": "SME", "SMS": "SME", "Q": "QE", "BQ": "QE", "BQE": "QE", "QS": "QE", "BQS": "QE",
         "A": "YE", "Y": "YE", "BA": "YE", "BY": "YE", "BYE": "YE", "AS": "YE", "YS": "YE", "BAS": "YE", "BYS": "YE"}

def get_seasonality(freq):  # same logic as autogluon.timeseries.utils.datetime.get_seasonality
    off = pd.tseries.frequencies.to_offset(freq)
    base = off.name.split("-")[0]; base = MAJOR.get(base, base)
    s, rem = divmod(DEFAULTS.get(base, 1), off.n)
    return s if not rem else 1

def suffix(q):
    return f"-lo-{int(100 - 200 * q)}" if q < 0.5 else f"-hi-{int(200 * q - 100)}"

def quantile_frame(df, model, qs):
    out = df[["unique_id", "ds"]].copy()
    out["predictions"] = df[model]
    for q in qs:
        out[str(q)] = df[model + suffix(q)]
    return out

def run_task(task, nj):
    task.load_full_dataset()
    season = max(task.seasonality, get_seasonality(task.freq))
    if season > 200 or season > 1000: season = 1
    qs = task.quantile_levels
    levels = sorted({round(abs(q - 0.5) * 200) for q in qs})
    mk = lambda m: StatsForecast(freq="D", models=[m], n_jobs=nj, verbose=False)
    # v2 (2026-12-06): the real wrapper passes fallback_model=SeasonalNaive; v1 omitted it (kept as run_autoets_guard.v1_nofallback.py)
    ets = StatsForecast(freq="D", models=[AutoETS(season_length=season)], fallback_model=SeasonalNaive(season_length=season), n_jobs=nj, verbose=False)
    sn = mk(SeasonalNaive(season_length=season))
    variants = {"unguarded": [], **{f"K{k}": [] for k in KS}}
    flagged = {k: 0 for k in KS}; nseries = 0
    for w in task.iter_windows():
        tr, _, _ = fev.convert_input_data(w, adapter="nixtla", as_univariate=True)
        if tr["y"].isna().any():
            tr["y"] = tr.groupby("unique_id", sort=False)["y"].ffill(); tr = tr.fillna(0.0)
        if (tr["ds"] > pd.Timestamp.max).any():
            tr["ds"] = tr.groupby("unique_id", sort=False).cumcount(); ets.freq = 1; sn.freq = 1
        tr = tr.groupby("unique_id", as_index=False).tail(1000).reset_index(drop=True)
        d = tr[["unique_id", "ds", "y"]]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fe = ets.forecast(h=w.horizon, df=d, level=levels)
        base = quantile_frame(fe, "AutoETS", qs)
        stats = tr.groupby("unique_id")["y"].agg(rng=lambda s: s.max() - s.min(), mean="mean")
        width = (fe["AutoETS-hi-80"] - fe["AutoETS-lo-80"]).groupby(fe["unique_id"]).max()
        wd = width.reindex(stats.index)
        # the grouped max skips NaN, so check every step: a series with any non-finite quantile counts as not finite
        finite = np.isfinite(fe[["AutoETS" + suffix(q) for q in qs]]).all(axis=1).groupby(fe["unique_id"]).all()
        wd = wd.where(finite.reindex(stats.index, fill_value=False))
        thr_base = np.maximum(stats["rng"].values, 1e-6 * np.maximum(1.0, np.abs(stats["mean"].values)))
        nseries += len(stats)
        need_sn = None
        for k in KS:
            bad = (~np.isfinite(wd.values)) | (wd.values > k * thr_base)
            flagged[k] += int(bad.sum())
        bad10 = (~np.isfinite(wd.values)) | (wd.values > min(KS) * thr_base)
        if bad10.any():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fs = sn.forecast(h=w.horizon, df=d, level=levels)
            snq = quantile_frame(fs, "SeasonalNaive", qs)
            assert (snq["unique_id"].values == base["unique_id"].values).all() and (snq["ds"].values == base["ds"].values).all()
        variants["unguarded"].append(base)
        for k in KS:
            bad = pd.Series((~np.isfinite(wd.values)) | (wd.values > k * thr_base), index=stats.index)
            g = base.copy()
            if bad.any():
                m = g["unique_id"].isin(bad.index[bad]).values
                for q in qs:
                    g.loc[m, str(q)] = snq.loc[m, str(q)].values
            variants[f"K{k}"].append(g)
    res = {}
    for name, frames in variants.items():
        preds = [fev.utils.convert_forecast_df_to_predictions(f.fillna(0.0), horizon=task.horizon, quantile_levels=qs, target_columns=task.target_columns if hasattr(task, "target_columns") else w.target_columns) for f in frames]
        try:
            s = task.evaluation_summary(preds, model_name=name)
            res[name] = {m: float(s[m]) for m in ("SQL", "MASE", "WQL")}
        except Exception as e:  # v2: a variant that the evaluator rejects (e.g. inf) is recorded, not fatal
            res[name] = {"error": repr(e)[:200]}
    return {"season": season, "windows": task.num_windows, "series_windows": nseries, "flagged": flagged, "scores": res}

if __name__ == "__main__":
    out = sys.argv[1]; want = sys.argv[2:]
    bench = fev.Benchmark.from_yaml(str(REPO / "benchmarks/fev_bench/tasks.yaml"))
    pub = {}
    import csv
    for r in csv.DictReader(open(str(REPO / "benchmarks/fev_bench/results/autoets.csv"))): pub[r["task_name"]] = float(r["inference_time_s"] or 0)
    tasks = sorted(bench.tasks, key=lambda t: pub.get(t.task_name, 1e9))
    if want: tasks = [t for t in tasks if t.task_name in want]
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["task"] for l in open(out) if l.strip()}
    nj = int(os.environ.get("NJOBS", "12"))
    print(f"{len(tasks)} tasks, {len(done)} already done, n_jobs={nj}", flush=True)
    for t in tasks:
        if t.task_name in done: continue
        t0 = time.time()
        try:
            r = run_task(t, nj); r.update(task=t.task_name, wall_s=round(time.time() - t0, 1))
        except Exception as e:
            r = {"task": t.task_name, "error": repr(e)[:400], "wall_s": round(time.time() - t0, 1)}
        with open(out, "a") as f: f.write(json.dumps(r) + "\n")
        print(t.task_name, "ERROR" if "error" in r else "ok", r["wall_s"], "s", flush=True)
