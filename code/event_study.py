#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
¿Los mercados creen en la IA transformadora?
Estudio de eventos: tasas reales de largo plazo de EE.UU. (TIPS) alrededor de
lanzamientos de modelos de IA.

Uso:
    pip install pandas numpy matplotlib
    python code/event_study.py            # descarga de FRED y corre todo
    python code/event_study.py --draws 20000

Genera:
    paper/figures/*.pdf   figuras del paper
    paper/tables/*.tex    tablas del paper
    paper/tables/macros.tex   números clave como macros de LaTeX
    results/*.csv, results/summary.txt

Datos (FRED, Federal Reserve Bank of St. Louis):
    DFII5, DFII10, DFII30  rendimiento TIPS a 5, 10, 30 años (tasa real)
    DGS10                  rendimiento nominal a 10 años
    T10YIE                 breakeven de inflación a 10 años
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

SERIES = {
    "DFII5": "TIPS 5 años",
    "DFII10": "TIPS 10 años",
    "DFII30": "TIPS 30 años",
    "T10YIE": "Breakeven 10 años",
    "DGS10": "Nominal 10 años",
}
REAL = ["DFII5", "DFII10", "DFII30"]
MAIN = "DFII10"

# Rango de fechas del que se sortean los días placebo, por muestra
SAMPLES = {
    "AF": ("Réplica 2023–24", "2023-01-01", "2024-12-31"),
    "EXT": ("Extensión 2025–26", "2025-01-01", "2100-01-01"),
    "ALL": ("Todos los eventos", "2022-11-01", "2100-01-01"),
}

NUM = {1: "One", 2: "Two", 3: "Three"}

# Fecha final de la muestra (se fija con --end). Los datos y los eventos posteriores se descartan.
END = None


def configure(end):
    """Fija el fin de la muestra y ajusta la etiqueta de la muestra de extensión."""
    global END
    END = pd.Timestamp(end) if end else None
    yr = END.year if END is not None else 2026
    label = "Extensión 2025" if yr == 2025 else f"Extensión 2025–{yr}"
    SAMPLES["EXT"] = (label, SAMPLES["EXT"][1], SAMPLES["EXT"][2])


# --------------------------------------------------------------------------
# Datos
# --------------------------------------------------------------------------
def load_series(sid, data_dir, refresh):
    f = data_dir / f"{sid}.csv"
    if f.exists() and not refresh:
        df = pd.read_csv(f)
    else:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        df = pd.read_csv(url)
        df.to_csv(f, index=False)
    df = df.iloc[:, :2]
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    s = df.dropna().set_index("date")["value"].sort_index()
    s = s.loc["2022-01-01":]
    return s.loc[:END] if END is not None else s


def load_events():
    ev = pd.read_csv(ROOT / "data" / "events.csv", parse_dates=["date"])
    g = ev.groupby("date", as_index=False).agg(
        lab=("lab", " / ".join),
        model=("model", " / ".join),
        sample=("sample", "first"),
        status=("status", "first"),
    )
    g = g.sort_values("date").reset_index(drop=True)
    return g[g["date"] <= END].reset_index(drop=True) if END is not None else g


def load_fomc():
    return pd.read_csv(ROOT / "data" / "fomc.csv", parse_dates=["date"])["date"]


def sample_events(ev, key):
    if key == "ALL":
        return ev
    return ev[ev["sample"] == key]


# --------------------------------------------------------------------------
# Utilidades de posiciones
# --------------------------------------------------------------------------
def event_positions(idx, dates):
    """Posición del primer día hábil >= fecha del evento (máx. 4 días de rezago)."""
    pos = []
    for d in dates:
        i = idx.searchsorted(d)
        if i < len(idx) and (idx[i] - d).days <= 4:
            pos.append(i)
    return np.array(sorted(set(pos)), dtype=int)


def fomc_flags(idx, fomc):
    f = np.zeros(len(idx), dtype=bool)
    for d in fomc:
        i = idx.searchsorted(d)
        if i < len(idx) and idx[i] == d:
            f[i] = True
    return f


# --------------------------------------------------------------------------
# Ventanas cortas (1 a 3 días), excluyendo días de la Fed
# --------------------------------------------------------------------------
def short_changes(y, fomc_f, w):
    """Δ_w(i) = y[i+w-1] - y[i-1]  (en pb). NaN si la ventana incluye un día de FOMC."""
    n = len(y)
    d = np.full(n, np.nan)
    d[1 : n - w + 1] = y[w:n] - y[0 : n - w]
    cs = np.cumsum(fomc_f.astype(int))
    for i in range(1, n - w + 1):
        if cs[i + w - 1] - cs[i - 1] > 0:
            d[i] = np.nan
    return d


def perm_short(d, pos_ev, pool, B, rng):
    ev = d[pos_ev]
    ev = ev[~np.isnan(ev)]
    K = len(ev)
    if K == 0 or len(pool) < K:
        return dict(N=K, mean=np.nan, p_mean=np.nan, mabs=np.nan, p_abs=np.nan)
    dp = d[pool]
    m_obs, a_obs = ev.mean(), np.abs(ev).mean()
    ms = np.empty(B)
    as_ = np.empty(B)
    for b in range(B):
        x = dp[rng.choice(len(dp), K, replace=False)]
        ms[b] = x.mean()
        as_[b] = np.abs(x).mean()
    p_mean = (1 + np.sum(np.abs(ms) >= abs(m_obs))) / (B + 1)
    p_abs = (1 + np.sum(as_ >= a_obs)) / (B + 1)  # una cola: ¿más movimiento que lo normal?
    return dict(N=K, mean=m_obs, p_mean=p_mean, mabs=a_obs, p_abs=p_abs)


def pool_positions(idx, d, lo, hi, exclude):
    ok = ~np.isnan(d)
    inrange = (idx >= pd.Timestamp(lo)) & (idx <= pd.Timestamp(hi))
    ok &= inrange
    ok[exclude] = False
    return np.where(ok)[0]


# --------------------------------------------------------------------------
# Ventanas largas (réplica de Andrews y Farboodi): ±5 y ±15 días
# --------------------------------------------------------------------------
def long_paths(y, base=15, post=15):
    n = len(y)
    S = np.arange(-base + 1, post + 1)
    P = np.full((n, len(S)), np.nan)
    for i in range(base, n - post):
        P[i] = y[i + S] - y[i - base]
    return S, P


def sym_change(y, k):
    n = len(y)
    d = np.full(n, np.nan)
    d[k : n - k] = y[2 * k : n] - y[0 : n - 2 * k]
    return d


def perm_long(P, S, pos_ev, pool, B, rng):
    ev = P[pos_ev]
    ev = ev[~np.isnan(ev).any(axis=1)]
    K = len(ev)
    if K == 0 or len(pool) < K:
        return None
    pp = P[pool]
    obs = ev.mean(axis=0)
    draws = np.empty((B, len(S)))
    for b in range(B):
        draws[b] = pp[rng.choice(len(pp), K, replace=False)].mean(axis=0)
    return dict(K=K, obs=obs, draws=draws)


def pval_two_sided(obs, placebo):
    return (1 + np.sum(np.abs(placebo) >= abs(obs))) / (len(placebo) + 1)


# --------------------------------------------------------------------------
# Regresión de días de evento (MCO con errores robustos HC1)
# --------------------------------------------------------------------------
def ols_hc1(X, y):
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    n, k = X.shape
    Xe = X * e[:, None]
    V = XtX_inv @ (Xe.T @ Xe) @ XtX_inv * n / (n - k)
    return b, np.sqrt(np.diag(V))


def daily_regression(y, pos_ev, fomc_f, lags=3):
    n = len(y)
    dy = np.full(n, np.nan)
    dy[1:] = y[1:] - y[:-1]
    cols = []
    for j in range(lags):
        e = np.zeros(n)
        for p in pos_ev:
            if p + j < n:
                e[p + j] = 1.0
        cols.append(e)
    X = np.column_stack([np.ones(n)] + cols + [fomc_f.astype(float)])
    ok = ~np.isnan(dy)
    b, se = ols_hc1(X[ok], dy[ok])
    return b, se, int(ok.sum())


# --------------------------------------------------------------------------
# Formato
# --------------------------------------------------------------------------
def stars(p):
    return "$^{**}$" if p < 0.05 else ("$^{*}$" if p < 0.10 else "")


def fmt_p(p):
    return "--" if np.isnan(p) else f"{p:.3f}{stars(p)}"


def fmt_x(x, nd=1):
    return "--" if np.isnan(x) else f"{x:.{nd}f}"


def esc(s):
    return str(s).replace("&", r"\&").replace("_", r"\_").replace("%", r"\%")


def write(path, text):
    Path(path).write_text(text, encoding="utf-8")


# --------------------------------------------------------------------------
# Programa principal
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "fred"))
    ap.add_argument("--refresh", action="store_true", help="volver a bajar de FRED")
    ap.add_argument("--draws", type=int, default=10000, help="sorteos placebo (ventanas cortas)")
    ap.add_argument("--draws-long", type=int, default=5000, help="sorteos placebo (ventanas largas)")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--end", default="2025-12-31", help="fin de la muestra (datos y eventos); '' = sin límite")
    args = ap.parse_args()
    configure(args.end or None)

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = ROOT / "paper" / "figures"
    tab_dir = ROOT / "paper" / "tables"
    res_dir = ROOT / "results"
    for d in (fig_dir, tab_dir, res_dir):
        d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    ser = {sid: load_series(sid, data_dir, args.refresh) for sid in SERIES}
    ev = load_events()
    fomc = load_fomc()
    summary = []
    macros = []

    def macro(name, val):
        macros.append(f"\\newcommand{{\\{name}}}{{{val}}}")

    last = max(s.index.max() for s in ser.values())
    summary.append(f"Datos FRED hasta {last.date()}.  Eventos únicos: {len(ev)}.")
    macro("lastDate", last.strftime("%d/%m/%Y"))
    macro("nEvAll", len(ev))
    macro("nEvAF", int((ev['sample'] == 'AF').sum()))
    macro("nEvEXT", int((ev['sample'] == 'EXT').sum()))

    # ---------------- Ventanas cortas ----------------
    short_rows = []
    for sid in SERIES:
        s = ser[sid]
        y = s.values * 100.0  # puntos básicos
        idx = s.index
        ff = fomc_flags(idx, fomc)
        for key in ("ALL", "AF", "EXT"):
            lo, hi = SAMPLES[key][1], SAMPLES[key][2]
            pos_ev = event_positions(idx, sample_events(ev, key)["date"])
            for w in (1, 2, 3):
                d = short_changes(y, ff, w)
                pool = pool_positions(idx, d, lo, hi, pos_ev)
                r = perm_short(d, pos_ev, pool, args.draws, rng)
                r.update(series=sid, sample=key, w=w)
                short_rows.append(r)
    short = pd.DataFrame(short_rows)
    short.to_csv(res_dir / "short_window.csv", index=False)

    L = [r"\begin{tabular}{llrrrrr}", r"\toprule",
         r"Serie & Ventana & $N$ & $\Delta$ medio (pb) & $p$ & $|\Delta|$ medio (pb) & $p$ \\", r"\midrule"]
    for sid in SERIES:
        sub = short[(short.series == sid) & (short["sample"] == "ALL")]
        for _, r in sub.iterrows():
            L.append(f"{SERIES[sid] if r.w == 1 else ''} & {int(r.w)} d & {int(r.N)} & "
                     f"{fmt_x(r['mean'])} & {fmt_p(r.p_mean)} & {fmt_x(r.mabs)} & {fmt_p(r.p_abs)} \\\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    write(tab_dir / "tab_short.tex", "\n".join(L))

    L = [r"\begin{tabular}{llrrrrr}", r"\toprule",
         r"Muestra & Ventana & $N$ & $\Delta$ medio (pb) & $p$ & $|\Delta|$ medio (pb) & $p$ \\", r"\midrule"]
    for key in ("AF", "EXT", "ALL"):
        sub = short[(short.series == MAIN) & (short["sample"] == key)]
        for _, r in sub.iterrows():
            L.append(f"{SAMPLES[key][0] if r.w == 1 else ''} & {int(r.w)} d & {int(r.N)} & "
                     f"{fmt_x(r['mean'])} & {fmt_p(r.p_mean)} & {fmt_x(r.mabs)} & {fmt_p(r.p_abs)} \\\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    write(tab_dir / "tab_short_muestras.tex", "\n".join(L))

    for key in ("ALL", "AF", "EXT"):
        for w in (1, 2, 3):
            r = short[(short.series == MAIN) & (short["sample"] == key) & (short.w == w)].iloc[0]
            macro(f"short{key}W{NUM[w]}Mean", fmt_x(r["mean"]))
            macro(f"short{key}W{NUM[w]}P", f"{r.p_mean:.3f}")
            macro(f"short{key}W{NUM[w]}N", int(r.N))
    r = short[(short.series == MAIN) & (short["sample"] == "ALL") & (short.w == 3)].iloc[0]
    summary.append(f"[Ventana 3d, {MAIN}, todos] Δ medio = {r['mean']:.1f} pb (p={r.p_mean:.3f}), "
                   f"|Δ| medio = {r.mabs:.1f} pb (p={r.p_abs:.3f}), N={int(r.N)}")

    # ---------------- Ventanas largas ----------------
    long_rows = []
    paths = {}
    for sid in SERIES:
        s = ser[sid]
        y = s.values * 100.0
        idx = s.index
        pos_all = np.arange(len(y))
        S, P = long_paths(y, 15, 15)
        d5 = sym_change(y, 5)
        for key in ("AF", "EXT", "ALL"):
            lo, hi = SAMPLES[key][1], SAMPLES[key][2]
            pos_ev = event_positions(idx, sample_events(ev, key)["date"])
            mask = (idx >= pd.Timestamp(lo)) & (idx <= pd.Timestamp(hi))
            pool = pos_all[mask & ~np.isnan(P).any(axis=1)]
            res = perm_long(P, S, pos_ev, pool, args.draws_long, rng)
            if res is None:
                continue
            ev5 = d5[pos_ev]
            ev5 = ev5[~np.isnan(ev5)]
            pool5 = pos_all[mask & ~np.isnan(d5)]
            pl5 = np.array([d5[rng.choice(pool5, len(ev5), replace=False)].mean()
                            for _ in range(args.draws_long)])
            m5 = ev5.mean()
            m15 = res["obs"][-1]
            p15 = pval_two_sided(m15, res["draws"][:, -1])
            p5 = pval_two_sided(m5, pl5)
            long_rows.append(dict(series=sid, sample=key, N=res["K"], m5=m5, p5=p5, m15=m15, p15=p15))
            if sid == MAIN:
                paths[key] = (S, res)
    longdf = pd.DataFrame(long_rows)
    longdf.to_csv(res_dir / "long_window.csv", index=False)

    L = [r"\begin{tabular}{llrrrrr}", r"\toprule",
         r"Muestra & Serie & $N$ & $\pm5$ d (pb) & $p$ & $\pm15$ d (pb) & $p$ \\", r"\midrule"]
    for key in ("AF", "EXT", "ALL"):
        sub = longdf[longdf["sample"] == key]
        for j, (_, r) in enumerate(sub.iterrows()):
            L.append(f"{SAMPLES[key][0] if j == 0 else ''} & {SERIES[r.series]} & {int(r.N)} & "
                     f"{fmt_x(r.m5)} & {fmt_p(r.p5)} & {fmt_x(r.m15)} & {fmt_p(r.p15)} \\\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    write(tab_dir / "tab_long.tex", "\n".join(L))

    for key in ("AF", "EXT", "ALL"):
        sub = longdf[(longdf.series == MAIN) & (longdf["sample"] == key)]
        if len(sub):
            r = sub.iloc[0]
            macro(f"long{key}Mean", fmt_x(r.m15))
            macro(f"long{key}P", f"{r.p15:.3f}")
            macro(f"long{key}N", int(r.N))
            summary.append(f"[Ventana ±15d, {MAIN}, {key}] Δ medio = {r.m15:.1f} pb (p={r.p15:.3f}), N={int(r.N)}")

    # ---------------- Regresión diaria ----------------
    L = [r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"Serie & Día 0 & Día $+1$ & Día $+2$ & Día FOMC & Obs. \\", r"\midrule"]
    for sid in SERIES:
        s = ser[sid]
        y = s.values * 100.0
        idx = s.index
        ff = fomc_flags(idx, fomc)
        pos_ev = event_positions(idx, ev["date"])
        b, se, n = daily_regression(y, pos_ev, ff, lags=3)
        coefs = [b[1], b[2], b[3], b[4]]
        ses = [se[1], se[2], se[3], se[4]]

        def st(c, s_):
            t = abs(c / s_) if s_ > 0 else 0
            return "$^{**}$" if t > 1.96 else ("$^{*}$" if t > 1.645 else "")

        L.append(f"{SERIES[sid]} & " + " & ".join(f"{c:.1f}{st(c, e)}" for c, e in zip(coefs, ses)) + f" & {n} \\\\")
        L.append(" & " + " & ".join(f"({e:.1f})" for e in ses) + r" & \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write(tab_dir / "tab_reg.tex", "\n".join(L))

    # ---------------- Tabla de eventos (apéndice) ----------------
    L = [r"\begin{longtable}{llll}", r"\toprule", r"Fecha & Laboratorio & Modelo & Origen \\", r"\midrule", r"\endhead"]
    origen = {"AF": "Andrews y Farboodi", "EXT": "Extensión", "CHATGPT": "Lanzamiento ChatGPT"}
    for _, r in ev.iterrows():
        L.append(f"{r.date.strftime('%d/%m/%Y')} & {esc(r.lab)} & {esc(r.model)} & {origen[r['sample']]} \\\\")
    L += [r"\bottomrule", r"\end{longtable}"]
    write(tab_dir / "tab_events.tex", "\n".join(L))

    # ---------------- Figuras ----------------
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    # Fig 1: motivación
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for sid, c in zip(REAL, ["#9bb5d6", "#0b2a5b", "#d98a3d"]):
        s = ser[sid].loc["2022-06-01":]
        ax.plot(s.index, s.values, lw=1.4 if sid == MAIN else 1.0, color=c, label=SERIES[sid])
    for d in ev["date"]:
        ax.axvline(d, color="grey", lw=0.5, alpha=0.5)
    ax.set_ylabel("Rendimiento TIPS (%)")
    ax.legend(frameon=False, loc="upper left", ncol=3)
    ax.set_title("Tasas reales de largo plazo en EE.UU. y lanzamientos de modelos de IA (líneas verticales)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_motivacion.pdf")
    plt.close(fig)

    # Fig 2: event study ±15 con bandas placebo
    keys = [k for k in ("AF", "EXT", "ALL") if k in paths]
    fig, axes = plt.subplots(1, len(keys), figsize=(3.6 * len(keys), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, key in zip(axes, keys):
        S, res = paths[key]
        dr = res["draws"]
        for (a, b_), al in (((2.5, 97.5), 0.15), ((5, 95), 0.25)):
            ax.fill_between(S, np.percentile(dr, a, axis=0), np.percentile(dr, b_, axis=0),
                            color="#0b2a5b", alpha=al, lw=0)
        ax.plot(S, dr.mean(axis=0), color="grey", lw=0.8, ls="--")
        ax.plot(S, res["obs"], color="#d62828", lw=1.8)
        ax.axvline(0, color="black", lw=0.6)
        ax.axhline(0, color="black", lw=0.4)
        ax.set_title(f"{SAMPLES[key][0]} (N={res['K']})")
        ax.set_xlabel("Días hábiles respecto del lanzamiento")
    axes[0].set_ylabel("Cambio vs. $t-15$ (pb), TIPS 10 años")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_event_study.pdf")
    plt.close(fig)

    # Fig 3: cambio a 3 días por evento
    s = ser[MAIN]
    y = s.values * 100.0
    idx = s.index
    ff = fomc_flags(idx, fomc)
    d3 = short_changes(y, ff, 3)
    rows = []
    for _, r in ev.iterrows():
        p = event_positions(idx, [r["date"]])
        if len(p) and not np.isnan(d3[p[0]]):
            rows.append((r["date"], f"{r['model']} ({r['date'].strftime('%m/%y')})", d3[p[0]], r["sample"]))
    if rows:
        pool = pool_positions(idx, d3, "2022-11-01", "2100-01-01", event_positions(idx, ev["date"]))
        lo5, hi5 = np.percentile(d3[pool], [5, 95])
        fig, ax = plt.subplots(figsize=(6.5, 0.2 * len(rows) + 1.2))
        cols = ["#d62828" if v > 0 else "#0b2a5b" for _, _, v, _ in rows]
        ax.barh(range(len(rows)), [v for _, _, v, _ in rows], color=cols)
        ax.axvspan(lo5, hi5, color="grey", alpha=0.2, lw=0)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([n for _, n, _, _ in rows], fontsize=7)
        ax.invert_yaxis()
        ax.axvline(0, color="black", lw=0.6)
        ax.set_xlabel("Cambio de la tasa TIPS 10 años en 3 días (pb). Banda gris: p5–p95 de días normales")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig3_por_evento.pdf")
        plt.close(fig)
        pd.DataFrame(rows, columns=["date", "evento", "d3_pb", "sample"]).to_csv(res_dir / "por_evento.csv", index=False)
        summary.append(f"[Por evento, 3d, {MAIN}] eventos con Δ>0: {sum(v > 0 for _, _, v, _ in rows)} de {len(rows)}")
        macro("nUp", sum(v > 0 for _, _, v, _ in rows))
        macro("nValid", len(rows))

    write(tab_dir / "macros.tex", "\n".join(macros))
    write(res_dir / "summary.txt", "\n".join(summary))
    print("\n".join(summary))
    print("\nListo. Figuras en paper/figures, tablas en paper/tables, números en results/.")


if __name__ == "__main__":
    main()
