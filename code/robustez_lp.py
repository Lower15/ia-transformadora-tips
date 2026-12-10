#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Robustez de las proyecciones locales (TIPS 10a): cambia eventos o controles y reporta b_h (EE HAC).
Escribe results/robustez_lp.csv y paper/tables/tab_robustez.tex."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import event_study as es
import local_projections as lp

es.configure("2025-12-31")
s = es.load_series(es.MAIN, es.ROOT / "data" / "fred", False)
y, idx = s.values * 100.0, s.index
ev = es.load_events()
ctrls = lp.load_controls(idx, es.load_fomc())

def run(dates, drop=(), name=""):
    pos = es.event_positions(idx, pd.Series(pd.to_datetime(list(dates))))
    E = np.zeros(len(y)); E[pos] = 1
    c = {k: v for k, v in ctrls.items() if k not in drop}
    df = lp.lp_path(y, E, c, 5, True).set_index("h")
    return {"Especificación": name, "N": len(set(pos)),
            **{f"h{h}": (df.loc[h, "beta"], df.loc[h, "se"]) for h in (0, 2, 5, 10)}}

d = list(ev["date"])
mask = lambda pat: [x for x, m in zip(ev["date"], ev["model"]) if not any(p in m for p in pat)]
# separar eventos cercanos: se queda con el primero de cada par a menos de 5 días hábiles
keep, last = [], None
for x in d:
    i = idx.searchsorted(x)
    if last is None or i - last > 5:
        keep.append(x); last = i
alt = [pd.Timestamp("2025-01-27") if x == pd.Timestamp("2025-01-20") else x for x in d]
rows = [
    run(d, name="Base (con controles)"),
    run(d, drop=("BALANCES",), name="Sin control de balances"),
    run(d, drop=("BALANCES", "CPI", "EMPLEO", "ARANCELES"), name="Solo FOMC como control"),
    run(mask(["ChatGPT"]), name="Sin ChatGPT"),
    run(mask(["o1", "DeepSeek R1"]), name="Sin o1 ni DeepSeek R1"),
    run(alt, name="DeepSeek R1 el 27/01/2025"),
    run(keep, name="Un lanzamiento por grupo cercano (5 días)"),
]
pd.DataFrame([{k: (f"{v[0]:.1f} ({v[1]:.1f})" if isinstance(v, tuple) else v) for k, v in r.items()} for r in rows]).to_csv(es.ROOT / "results" / "robustez_lp.csv", index=False)
fmt = lambda v: f"{v[0]:.1f} ({v[1]:.1f})".replace("-", "$-$")
out = ["\\begin{tabular}{lrcccc}", "\\toprule", "Especificación & $N$ & $h=0$ & $h=2$ & $h=5$ & $h=10$ \\\\", "\\midrule"]
for r in rows:
    out.append(f"{r['Especificación']} & {r['N']} & " + " & ".join(fmt(r[f'h{h}']) for h in (0, 2, 5, 10)) + " \\\\")
out += ["\\bottomrule", "\\end{tabular}"]
(es.ROOT / "paper" / "tables" / "tab_robustez.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
print(pd.read_csv(es.ROOT / "results" / "robustez_lp.csv").to_string())
