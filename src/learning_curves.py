"""Learning curves for Ridge and decision tree with FIXED (Step 5 selected) hyperparameters.

Nested training subsets (5k/20k/60k/110k): per seed, the largest subset is drawn from inner-train
and every smaller subset is a prefix of the same random permutation. Validation = the common
inner-validation evaluation subset used in Step 5.
Outputs: learning_curves.csv, figures/learning_curves.png
    python -m src.learning_curves
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from . import splits as S
from .experiments_h2 import selected_params
from .features import load_model_table
from .models import candidate_id, fit_predict, mae, params_key
from .tuning import inner_split
from .utils import (append_experiment_log, derived_seed, load_config, log, new_run_id, results_dir,
                    run_metadata, setup_logging, write_csv)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--setting", default="primary")
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    lc = cfg["learning_curves"]
    ex = load_model_table(cfg)
    sel = selected_params(cfg)[args.setting]
    e, sp, eval_idx = inner_split(cfg, ex, args.setting)
    ev = e.loc[eval_idx]
    run_id = new_run_id("LC")
    rows = []
    for seed in lc["seeds"]:
        subs = S.nested_subsets(sp.train_idx, lc["sizes"], derived_seed("lc", args.setting, seed))
        for n, idx in subs.items():
            tr = e.loc[idx]
            for m in lc["models"]:
                r = fit_predict(cfg, args.setting, m, sel[m], seed, tr, {"val": ev}, train_score=True)
                rows.append(dict(run_id=run_id, setting=args.setting, model=m, candidate=candidate_id(m, sel[m]),
                                 params=params_key(sel[m]), seed=seed, train_rows=n, eval_rows=len(ev),
                                 train_mae=mae(tr["y"], r["pred"]["__train__"]), val_mae=mae(ev["y"], r["pred"]["val"]),
                                 fit_time_s=r["fit_s"], predict_time_s=r["predict_s"]["val"]))
            log.info("seed %s n=%d done", seed, n)
    out = results_dir(cfg)
    write_csv(pd.DataFrame(rows), out / "learning_curves.csv")
    append_experiment_log(cfg, [{"run_id": run_id, "utc_time": run_metadata(cfg, "x")["utc_time"],
                                 "step": "Learning curves", "period": "inner-train subsets / inner-validation eval subset",
                                 "model": ", ".join(lc["models"]), "params": {m: sel[m] for m in lc["models"]},
                                 "seeds": lc["seeds"], "outputs": "learning_curves.csv",
                                 "note": f"nested sizes {lc['sizes']}, hyperparameters fixed"}])
    from .figures import learning_curve_figure
    learning_curve_figure(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
