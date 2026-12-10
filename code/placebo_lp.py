#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Test placebo para las proyecciones locales (serie principal, con controles).
Sortea K días al azar (sin días de evento) como si fueran lanzamientos, re-estima b_h y compara.
Entrega: p de permutación (bilateral) y tamaño empírico del test t con errores HAC (nominal 5%).
Uso: python code/placebo_lp.py [--draws 1000]"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import event_study as es, local_projections as lp

ap = argparse.ArgumentParser()
ap.add_argument("--draws", type=int, default=1000)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--end", default="2025-12-31")
a = ap.parse_args()
es.configure(a.end)
s = es.load_series(es.MAIN, es.ROOT / "data" / "fred", False)
y, idx = s.values * 100, s.index
ctrls = lp.load_controls(idx, es.load_fomc())
pos = es.event_positions(idx, es.load_events()["date"])
E = np.zeros(len(y)); E[pos] = 1
pool = np.setdiff1d(np.arange(len(y)), pos)
rng = np.random.default_rng(a.seed)
rows = []
for h in (0, 2, 5, 10):
    X, Y = lp.build(y, E, ctrls, h, 5, True)
    b0, se0 = lp.ols_nw(X, Y, h + 1)
    bs, rej = [], 0
    for _ in range(a.draws):
        Er = np.zeros(len(y)); Er[rng.choice(pool, len(pos), replace=False)] = 1
        X, Y = lp.build(y, Er, ctrls, h, 5, True)
        b, se = lp.ols_nw(X, Y, h + 1)
        bs.append(b[1]); rej += abs(b[1] / se[1]) > 1.96
    bs = np.array(bs)
    rows.append(dict(h=h, beta=b0[1], se_hac=se0[1],
                     p_perm=(1 + np.sum(np.abs(bs) >= abs(b0[1]))) / (a.draws + 1),
                     tamano_test_t=rej / a.draws, draws=a.draws))
df = pd.DataFrame(rows).round(4)
(es.ROOT / "results").mkdir(exist_ok=True)
df.to_csv(es.ROOT / "results" / "placebo_lp.csv", index=False)
print(df.to_string(index=False))
