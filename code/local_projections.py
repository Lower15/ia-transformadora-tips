#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Proyecciones locales (Jordà, 2005) de las tasas reales de EE.UU. ante lanzamientos de modelos de IA.

Para cada horizonte h (en días hábiles, de -15 a +15) se estima, por MCO:

    y_{t+h} - y_{t-1} = a_h + b_h * E_t + controles_t(h) + u_{t+h}

    E_t = 1 si en el día t se lanzó un modelo de IA (el "shock").
    b_h = respuesta acumulada de la tasa (en pb) h días después del lanzamiento.

Controles (todos pensados para AISLAR el shock de otras fuentes de movimiento de la tasa):
  - cantidad de días de FOMC (decisión de la Fed) dentro de la ventana [t, t+h]
  - cantidad de días de cada tipo definido en data/controls.csv (CPI, empleo, balances, ...)
  - cantidad de OTROS lanzamientos de IA dentro de (t, t+h] (evita contaminar el grupo de control)
  - rezagos del cambio diario de la tasa (5 por defecto)

Inferencia: errores estándar Newey-West (HAC) y test de permutación (días placebo).

Uso:
    python code/event_study.py          # (opcional) genera tablas y figuras de ventanas cortas
    python code/local_projections.py    # proyecciones locales
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import event_study as es  # noqa: E402

ROOT = es.ROOT
HS = list(range(-15, 16))       # horizontes: -15 a +15 días hábiles (misma ventana que Andrews y Farboodi)
HS_TABLE = [0, 2, 5, 10]


# --------------------------------------------------------------------------
# Controles
# --------------------------------------------------------------------------
def load_controls(idx, fomc):
    """Diccionario tipo -> indicadora por día hábil. FOMC viene de data/fomc.csv;
    el resto (CPI, EMPLEO, BALANCES, ...) de data/controls.csv (opcional)."""
    ctrls = {"FOMC": es.fomc_flags(idx, fomc)}
    f = ROOT / "data" / "controls.csv"
    if f.exists():
        c = pd.read_csv(f, parse_dates=["date"])
        for t, g in c.groupby("type"):
            fl = np.zeros(len(idx), dtype=bool)
            for d in g["date"]:
                i = idx.searchsorted(d)
                if i < len(idx) and (idx[i] - d).days <= 3:
                    fl[i] = True
            ctrls[str(t)] = fl
    return ctrls


def count_window(flags, lo, hi):
    """Para cada t: cantidad de días marcados en [t+lo, t+hi]. NaN si se sale de la muestra."""
    n = len(flags)
    out = np.full(n, np.nan)
    if hi < lo:
        return out
    cs = np.concatenate([[0.0], np.cumsum(flags.astype(float))])
    t = np.arange(n)
    ok = (t + lo >= 0) & (t + hi < n)
    out[ok] = cs[t[ok] + hi + 1] - cs[t[ok] + lo]
    return out


# --------------------------------------------------------------------------
# Diseño y estimación
# --------------------------------------------------------------------------
def build(y, E, ctrls, h, lags, use_ctrl):
    n = len(y)
    t = np.arange(n)
    Y = np.full(n, np.nan)
    ok = (t + h >= 0) & (t + h < n) & (t - 1 >= 0)
    Y[ok] = y[t[ok] + h] - y[t[ok] - 1]
    cols = [np.ones(n), E.astype(float)]
    if use_ctrl:
        lo, hi = (0, h) if h >= 0 else (h + 1, -1)
        for fl in ctrls.values():
            cols.append(count_window(fl, lo, hi))
        if h >= 1:
            cols.append(count_window(E, 1, h))
        elif h <= -2:
            cols.append(count_window(E, h + 1, -1))
        if h >= 0:
            dy = np.full(n, np.nan)
            dy[1:] = y[1:] - y[:-1]
            for j in range(1, lags + 1):
                c = np.full(n, np.nan)
                c[j:] = dy[:-j]
                cols.append(c)
    X = np.column_stack(cols)
    m = ~np.isnan(Y) & ~np.isnan(X).any(axis=1)
    X, Y = X[m], Y[m]
    keep = [0, 1] + [j for j in range(2, X.shape[1]) if np.ptp(X[:, j]) > 0]
    return X[:, keep], Y


def ols_nw(X, y, L):
    n, k = X.shape
    XtXi = np.linalg.pinv(X.T @ X)
    b = XtXi @ X.T @ y
    e = y - X @ b
    Xe = X * e[:, None]
    S = Xe.T @ Xe
    for l in range(1, L + 1):
        w = 1 - l / (L + 1)
        G = Xe[l:].T @ Xe[:-l]
        S += w * (G + G.T)
    V = XtXi @ S @ XtXi * n / max(n - k, 1)
    return b, np.sqrt(np.maximum(np.diag(V), 0))


def beta_only(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0][1]


def lp_path(y, E, ctrls, lags, use_ctrl):
    rows = []
    for h in HS:
        if h == -1:
            rows.append((h, 0.0, 0.0, 0))
            continue
        X, Y = build(y, E, ctrls, h, lags, use_ctrl)
        L = h + 1 if h >= 0 else abs(h)
        b, se = ols_nw(X, Y, L)
        rows.append((h, b[1], se[1], len(Y)))
    return pd.DataFrame(rows, columns=["h", "beta", "se", "N"])


def lp_perm(y, pos_ev, pool, ctrls, lags, use_ctrl, B, rng, extra=None):
    """Distribución placebo de b_h: se sortean K días de la 'pool' como si fueran lanzamientos."""
    n = len(y)
    K = len(pos_ev)
    draws = np.full((B, len(HS)), np.nan)
    for b in range(B):
        E = np.zeros(n)
        E[rng.choice(pool, K, replace=False)] = 1
        c2 = dict(ctrls)
        if extra is not None:
            c2["OTRO_EV"] = extra
        for j, h in enumerate(HS):
            if h == -1:
                draws[b, j] = 0.0
                continue
            X, Y = build(y, E, c2, h, lags, use_ctrl)
            draws[b, j] = beta_only(X, Y)
    return draws


def stars_t(b, se):
    t = abs(b / se) if se > 0 else 0
    return "$^{**}$" if t > 1.96 else ("$^{*}$" if t > 1.645 else "")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "fred"))
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--perm", type=int, default=0,
                    help="sorteos placebo (0 = solo errores estándar HAC, que es la especificación principal)")
    ap.add_argument("--lags", type=int, default=5, help="rezagos del cambio diario de la tasa como control")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--end", default="2025-12-31", help="fin de la muestra (datos y eventos); '' = sin límite")
    args = ap.parse_args()
    es.configure(args.end or None)

    rng = np.random.default_rng(args.seed)
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir, tab_dir, res_dir = ROOT / "paper" / "figures", ROOT / "paper" / "tables", ROOT / "results"
    for d in (fig_dir, tab_dir, res_dir):
        d.mkdir(parents=True, exist_ok=True)

    ser = {sid: es.load_series(sid, data_dir, args.refresh) for sid in es.SERIES}
    ev = es.load_events()
    fomc = es.load_fomc()
    macros, summary, all_rows = [], [], []
    has_extra = (ROOT / "data" / "controls.csv").exists()
    if not has_extra:
        summary.append("AVISO: no hay data/controls.csv; los controles incluyen solo FOMC. "
                       "Agregá fechas de CPI, empleo y balances (ver README).")

    def macro(name, val):
        macros.append(f"\\newcommand{{\\{name}}}{{{val}}}")

    HN = {0: "Zero", 2: "Two", 5: "Five", 10: "Ten"}

    # ---------- Serie principal: todas las muestras y dos especificaciones ----------
    s = ser[es.MAIN]
    y = s.values * 100.0
    idx = s.index
    ctrls = load_controls(idx, fomc)
    pos_all_ev = es.event_positions(idx, ev["date"])
    paths = {}
    for key in ("ALL", "AF", "EXT"):
        lo, hi = es.SAMPLES[key][1], es.SAMPLES[key][2]
        pos_ev = es.event_positions(idx, es.sample_events(ev, key)["date"])
        E = np.zeros(len(y))
        E[pos_ev] = 1
        extra = None
        if key != "ALL":
            extra = np.zeros(len(y), dtype=bool)
            extra[np.setdiff1d(pos_all_ev, pos_ev)] = True
        mask = (idx >= pd.Timestamp(lo)) & (idx <= pd.Timestamp(hi))
        pool = np.setdiff1d(np.where(mask)[0], pos_all_ev)
        for spec in ("sin", "con"):
            use_ctrl = spec == "con"
            if key != "ALL" and not use_ctrl:
                continue
            c2 = dict(ctrls)
            if extra is not None:
                c2["OTRO_EV"] = extra
            df = lp_path(y, E, c2, args.lags, use_ctrl)
            if args.perm > 0:
                dr = lp_perm(y, pos_ev, pool, ctrls, args.lags, use_ctrl, args.perm, rng, extra)
                df["p_perm"] = [(1 + np.sum(np.abs(dr[:, j]) >= abs(b))) / (args.perm + 1)
                                for j, b in enumerate(df["beta"])]
                paths[(key, spec)] = (df, dr)
            else:
                df["p_perm"] = np.nan
                paths[(key, spec)] = (df, None)
            df.insert(0, "spec", spec)
            df.insert(0, "sample", key)
            df.insert(0, "series", es.MAIN)
            all_rows.append(df)

    # ---------- Otras series (con controles, muestra ALL, solo HAC) ----------
    for sid in es.SERIES:
        if sid == es.MAIN:
            continue
        s2 = ser[sid]
        y2 = s2.values * 100.0
        idx2 = s2.index
        c2 = load_controls(idx2, fomc)
        pe = es.event_positions(idx2, ev["date"])
        E2 = np.zeros(len(y2))
        E2[pe] = 1
        df = lp_path(y2, E2, c2, args.lags, True)
        df["p_perm"] = np.nan
        df.insert(0, "spec", "con")
        df.insert(0, "sample", "ALL")
        df.insert(0, "series", sid)
        all_rows.append(df)

    res = pd.concat(all_rows, ignore_index=True)
    res.to_csv(res_dir / "local_projections.csv", index=False)

    # ---------- Figura principal ----------
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, spec, ttl in zip(axes, ("sin", "con"), ("Sin controles", "Con controles (" + ("solo FOMC" if list(ctrls) == ["FOMC"] else ", ".join(ctrls)) + ")")):
        df, dr = paths[("ALL", spec)]
        h = df["h"].values
        if dr is not None:
            ax.fill_between(h, np.percentile(dr, 5, axis=0), np.percentile(dr, 95, axis=0),
                            color="grey", alpha=0.25, lw=0, label="Placebo (p5–p95)")
        ax.fill_between(h, df["beta"] - 1.645 * df["se"], df["beta"] + 1.645 * df["se"],
                        color="#d62828", alpha=0.18, lw=0, label="IC 90% (HAC)")
        ax.plot(h, df["beta"], color="#d62828", lw=1.8, marker="o", ms=3)
        ax.axhline(0, color="black", lw=0.5)
        ax.axvline(-0.5, color="black", lw=0.5, ls=":")
        ax.set_title(ttl, fontsize=9)
        ax.set_xlabel("Días hábiles desde el lanzamiento (h)")
    axes[0].set_ylabel("Cambio acumulado de la tasa TIPS 10 años (pb)")
    axes[0].legend(frameon=False, fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_lp.pdf")
    plt.close(fig)

    # ---------- Tabla principal: todas las series, con controles ----------
    L = [r"\begin{tabular}{l" + "r" * len(HS_TABLE) + "}", r"\toprule",
         "Serie & " + " & ".join(f"$h={h}$" for h in HS_TABLE) + r" \\", r"\midrule"]
    for sid in es.SERIES:
        sub = res[(res.series == sid) & (res["sample"] == "ALL") & (res.spec == "con")].set_index("h")
        cells, ses = [], []
        for h in HS_TABLE:
            b, se = sub.loc[h, "beta"], sub.loc[h, "se"]
            cells.append(f"{b:.1f}{stars_t(b, se)}")
            ses.append(f"({se:.1f})")
        L.append(f"{es.SERIES[sid]} & " + " & ".join(cells) + r" \\")
        L.append(" & " + " & ".join(ses) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    es.write(tab_dir / "tab_lp.tex", "\n".join(L))

    # ---------- Tabla por muestra (serie principal, con controles) ----------
    L = [r"\begin{tabular}{l" + "r" * len(HS_TABLE) + "}", r"\toprule",
         "Muestra & " + " & ".join(f"$h={h}$" for h in HS_TABLE) + r" \\", r"\midrule"]
    for key in ("AF", "EXT", "ALL"):
        sub = res[(res.series == es.MAIN) & (res["sample"] == key) & (res.spec == "con")].set_index("h")
        cells, ses, ps = [], [], []
        for h in HS_TABLE:
            b, se, p = sub.loc[h, "beta"], sub.loc[h, "se"], sub.loc[h, "p_perm"]
            cells.append(f"{b:.1f}{stars_t(b, se)}")
            ses.append(f"({se:.1f})")
            ps.append("--" if np.isnan(p) else f"[{p:.3f}]")
        L.append(f"{es.SAMPLES[key][0]} & " + " & ".join(cells) + r" \\")
        L.append(" & " + " & ".join(ses) + r" \\")
        if args.perm > 0:
            L.append(" & " + " & ".join(ps) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    es.write(tab_dir / "tab_lp_muestras.tex", "\n".join(L))

    # ---------- Macros y resumen ----------
    for h in HS_TABLE:
        for spec, pre in (("con", "lp"), ("sin", "lpNo")):
            sub = res[(res.series == es.MAIN) & (res["sample"] == "ALL") & (res.spec == spec) & (res.h == h)]
            if len(sub):
                r = sub.iloc[0]
                macro(f"{pre}H{HN[h]}Beta", f"{r.beta:.1f}")
                macro(f"{pre}H{HN[h]}Se", f"{r.se:.1f}")
                macro(f"{pre}H{HN[h]}P", "--" if np.isnan(r.p_perm) else f"{r.p_perm:.3f}")
        sub = res[(res.series == es.MAIN) & (res["sample"] == "ALL") & (res.spec == "con") & (res.h == h)].iloc[0]
        extra_p = "" if np.isnan(sub.p_perm) else f", p permutación = {sub.p_perm:.3f}"
        summary.append(f"[LP con controles, {es.MAIN}, todos, h={h}] b = {sub.beta:.1f} pb "
                       f"(EE HAC {sub.se:.1f}; IC90% [{sub.beta - 1.645 * sub.se:.1f}, {sub.beta + 1.645 * sub.se:.1f}]){extra_p}")
    pre = res[(res.series == es.MAIN) & (res["sample"] == "ALL") & (res.spec == "con") & (res.h.isin([-15, -10, -7, -5, -3, -2]))]
    summary.append("Anticipación (h<=-2, con controles; AF ven caídas desde ~t-7): " +
                   ", ".join(f"h={int(r.h)}: {r.beta:.1f} ({r.se:.1f})" for _, r in pre.iterrows()))
    es.write(tab_dir / "macros_lp.tex", "\n".join(macros))
    es.write(res_dir / "summary_lp.txt", "\n".join(summary))
    print("\n".join(summary))
    print("\nListo: paper/figures/fig_lp.pdf, paper/tables/tab_lp*.tex, results/local_projections.csv")


if __name__ == "__main__":
    main()
