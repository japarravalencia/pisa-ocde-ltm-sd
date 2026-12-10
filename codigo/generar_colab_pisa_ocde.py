#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GENERADOR JSON-VÁLIDO DEL CUADERNO GOOGLE COLAB HPC v4 (LTM + BLINDAJE Q1)
Proyecto : 03_proyectos/2026_pisa_ocde_trayectorias_ds/ (IDEA-003 / E1-9553A6C9)
Salida   : 03_proyectos/2026_pisa_ocde_trayectorias_ds/PISA_OCDE_Trayectorias_Colab_HPC.ipynb

Incluye:
  - Calibración parsimoniosa (2 parámetros vs. 1 del nulo COVID) + BIC + Wilcoxon.
  - Validación fuera de muestra (Hold-out PISA 2025 calibrando solo 2012-2022).
  - Políticas ancladas empíricamente al percentil P90 real de system_features.csv.
  - Saltelli-Sobol Global + Monte Carlo LHS (Colombia y Finlandia).
  - Motor Loops That Matter (LTM v4) con umbral relativo a línea base propia (c0 - c2)
    para separar países en ascenso de sistemas en erosión/R1.
  - 4 figuras 300 DPI en inglés + paquete ZIP `resultados_colab_pisa_ocde_hpc_v4_ltm.zip`.

Uso:
  python3 03_proyectos/2026_pisa_ocde_trayectorias_ds/generar_colab_pisa_ocde.py --auto-test
  python3 03_proyectos/2026_pisa_ocde_trayectorias_ds/generar_colab_pisa_ocde.py
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List


CELDA_MD = r"""# Motor Computacional HPC en Google Colab — Deterioro Cognitivo, LTM y Políticas PISA (74 Sistemas, 2012–2035)

**Proyecto:** `03_proyectos/2026_pisa_ocde_trayectorias_ds/` (`IDEA-003` / `E1-9553A6C9`)
**Modelo:** Dinámica de Sistemas de 6 stocks (RK4 `dt = 0.25` años) con **conservación de materia poblacional WDI** (`SE.PRM.ENRL` -> `SE.SEC.ENRL` -> `SE.TER.ENRL`) y **co-flujo de capital cognitivo PISA** (`2012–2035`).

### Qué ejecuta este cuaderno (Estándar Q1 v4 + LTM):
1. **Carga de insumos reales:** Sube `insumos_colab_pisa_ocde.zip` (los 4 CSVs de `datos_empiricos/`).
2. **Calibración parsimoniosa (2 parámetros vs. 1):** Calibra solo `(g_base, delta_cog)` con `drag_att = 0.35` y `alpha_pol = 0.45` fijos globalmente, evaluando `BIC` y **Wilcoxon pareado**.
3. **Validación fuera de muestra (*Hold-out* PISA 2025):** Calibra estrictamente con `2012–2022` y predice **PISA 2025 a ciegas** contrastando Modelo Completo vs. Modelo Nulo Solo COVID.
4. **Políticas ancladas al percentil `P90` real** de `system_features.csv` (`P1`, `P2`, `P3`).
5. **Sensibilidad Global Saltelli–Sobol + Monte Carlo LHS** sobre Colombia y Finlandia.
6. **Loops That Matter (LTM v4 — Nivel 1 y Nivel 2):** Diagnóstico de dominancia de bucles con bucle reforzador metacognitivo $R_1$ activado ante erosión neta relativa ($C_2 < C_0$), verificando si `P3` apaga $R_1$.
7. **Descarga automática:** `resultados_colab_pisa_ocde_hpc_v4_ltm.zip` (8 tablas + 4 figuras 300 DPI en inglés)."""


CELDA_1 = r"""# Celda 1: Subir `insumos_colab_pisa_ocde.zip` y cargar datos PISA + WDI
import csv, io, json, math, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import qmc, wilcoxon

DATA_DIR = Path("datos_colab")
OUT_DIR = Path("resultados_colab_pisa_ocde_hpc_v4_ltm")
DATA_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

try:
    from google.colab import files  # type: ignore
    print("Sube `insumos_colab_pisa_ocde.zip` (generado desde tu Mac):")
    uploaded = files.upload()
    for fn in uploaded:
        if fn.endswith(".zip"):
            with zipfile.ZipFile(fn, "r") as zf:
                zf.extractall(DATA_DIR)
except ImportError:
    local_datos = Path("datos_empiricos")
    if local_datos.is_dir():
        DATA_DIR = local_datos

def buscar_archivo(nombre):
    hallados = list(DATA_DIR.rglob(nombre))
    if not hallados:
        raise FileNotFoundError(f"No se encontro {nombre} dentro de {DATA_DIR}")
    return hallados[0]

TRENDS_P = buscar_archivo("pisa_trends.csv")
GROUPS_P = buscar_archivo("trajectory_groups.csv")
FEATS_P = buscar_archivo("system_features.csv")
WDI_P = buscar_archivo("panel_conservacion_matricula_wdi.csv")
print("Archivos detectados:", TRENDS_P.name, GROUPS_P.name, FEATS_P.name, WDI_P.name)"""


CELDA_2 = r"""# Celda 2: Cruce PISA (2012-2025) + WDI Conservacion + Benchmarks P90 + Integrador RK4 (6 Stocks)
ALIAS_PISA_A_WDI = {
    "Korea": "Korea, Rep.", "Czech Republic": "Czechia", "Czechia": "Czechia",
    "Türkiye": "Turkiye", "Turkey": "Turkiye", "Hong Kong (China)": "Hong Kong SAR, China",
    "Macao (China)": "Macao SAR, China", "Viet Nam": "Viet Nam", "Moldova": "Moldova",
    "Slovak Republic": "Slovak Republic", "United States": "United States", "United Kingdom": "United Kingdom",
}

def _f(v):
    try:
        x = float(str(v).strip())
        return x if math.isfinite(x) else None
    except Exception:
        return None

def macro_arquetipo(grp):
    g = str(grp or "").strip()
    if g.startswith(("A_", "A2_", "B_", "C_", "D_", "D2_", "E_")):
        return "Declining"
    if g.startswith(("F_", "G_", "S_")):
        return "Stable / Rebound / Rising"
    return "Other"

def cargar_panel_paises():
    paises, acum, oecd_map = {}, {}, {}
    with TRENDS_P.open("r", encoding="utf-8-sig", errors="replace") as fh:
        for row in csv.DictReader(fh):
            if str(row.get("is_aggregate", "")).strip().lower() in ("true", "1", "yes"):
                continue
            cnt = (row.get("country") or "").strip()
            cyc, val = _f(row.get("cycle")), _f(row.get("mean"))
            dom = (row.get("domain") or "").strip().lower()
            if cnt and cyc is not None and val is not None and dom in ("mathematics", "reading", "science", "math"):
                yr = int(round(cyc))
                if 2012 <= yr <= 2025:
                    acum.setdefault((cnt, yr), []).append(val)
                    oecd_map[cnt] = (row.get("oecd_member") or "").strip()

    for (cnt, yr), vals in sorted(acum.items()):
        e = paises.setdefault(cnt, {"country": cnt, "oecd": oecd_map.get(cnt, ""), "group": "Unclassified", "pisa": {}, "features": {}, "wdi": {"prm": {}, "sec": {}, "ter": {}}})
        e["pisa"][yr] = round(float(np.mean(vals)), 2)

    with GROUPS_P.open("r", encoding="utf-8-sig", errors="replace") as fh:
        for row in csv.DictReader(fh):
            cnt = (row.get("country") or "").strip()
            if not cnt:
                continue
            e = paises.setdefault(cnt, {"country": cnt, "oecd": (row.get("oecd_member") or "").strip(), "group": "Unclassified", "pisa": {}, "features": {}, "wdi": {"prm": {}, "sec": {}, "ter": {}}})
            if (row.get("group") or "").strip():
                e["group"] = row["group"].strip()
            for yr in (2012, 2018, 2022, 2025):
                if yr not in e["pisa"]:
                    vs = [_f(row.get(f"{d}_mean_{yr}")) for d in ("reading", "mathematics", "science")]
                    vs = [v for v in vs if v is not None]
                    if vs:
                        e["pisa"][yr] = round(float(np.mean(vs)), 2)

    with FEATS_P.open("r", encoding="utf-8-sig", errors="replace") as fh:
        for row in csv.DictReader(fh):
            cnt = (row.get("country") or "").strip()
            if cnt not in paises:
                continue
            ph = (row.get("phone_policy_status_at_pisa2025_test") or "").strip().lower()
            ph_idx = 0.85 if any(k in ph for k in ("ban", "prohibit", "restrict", "strict", "national")) else (0.45 if any(k in ph for k in ("partial", "school", "guid", "local")) else 0.15)
            paises[cnt]["features"] = {
                "closure_wks": _f(row.get("closure_total_weeks_unesco")) or 20.0,
                "auton_pct": _f(row.get("pct_decisions_school_level_2017")) or 40.0,
                "exp_usd": _f(row.get("cum_expenditure_per_student_6_15_usd_ppp_2019_B3_2_2")) or 85000.0,
                "phone_idx": ph_idx,
            }

    wdi_map = {}
    with WDI_P.open("r", encoding="utf-8-sig", errors="replace") as fh:
        for row in csv.DictReader(fh):
            cn, yrf = (row.get("country_name") or "").strip(), _f(row.get("year"))
            if not cn or yrf is None:
                continue
            yr = int(round(yrf))
            if 2005 <= yr <= 2025:
                b = wdi_map.setdefault(cn.lower(), {"prm": {}, "sec": {}, "ter": {}})
                for col, k in (("SE_PRM_ENRL", "prm"), ("SE_SEC_ENRL", "sec"), ("SE_TER_ENRL", "ter")):
                    v = _f(row.get(col))
                    if v and v > 0:
                        b[k][yr] = v

    for cnt, e in paises.items():
        kw = ALIAS_PISA_A_WDI.get(cnt, cnt).lower()
        if kw in wdi_map:
            e["wdi"] = wdi_map[kw]
    return {k: v for k, v in paises.items() if len(v["pisa"]) >= 3}

PAISES = cargar_panel_paises()

# Benchmarks empiricos reales P90 sobre system_features.csv
_ph_vals = [e["features"]["phone_idx"] for e in PAISES.values() if e["features"]]
_au_vals = [e["features"]["auton_pct"] for e in PAISES.values() if e["features"]]
_ex_vals = [e["features"]["exp_usd"] for e in PAISES.values() if e["features"]]
P90_PHONE = float(np.percentile(_ph_vals, 90)) if _ph_vals else 0.85
P90_AUTON = float(np.percentile(_au_vals, 90)) if _au_vals else 75.0
P90_EXP = float(np.percentile(_ex_vals, 90)) if _ex_vals else 140000.0
print(f"Paises con >= 3 ciclos PISA: {len(PAISES)} | P90 Benchmarks -> Phone={P90_PHONE:.2f}, Auton={P90_AUTON:.1f}%, Exp=${P90_EXP:,.0f}")

def _wdi_ref(d, default):
    if not d:
        return default
    for yr in (2012, 2013, 2014, 2015, 2016, 2017, 2018, 2011, 2010):
        if yr in d:
            return float(d[yr])
    return float(d[min(d.keys())])

def _p_dig(t):
    base = 0.25 + 0.55 / (1.0 + math.exp(-0.45 * (t - 2016.5)))
    ia = 0.0 if t < 2022.0 else 0.28 * (1.0 - math.exp(-(t - 2022.0) / 2.2))
    return min(1.0, base + ia)

def simular_ds(p0_prm, p0_sec, p0_ter, c0, params, feats, politica=None, t0=2012.0, t1=2035.0, dt=0.25, modelo_nulo_covid=False, beta_meta=0.0, retornar_trayectoria=False):
    pol = politica or {}
    p_start = float(pol.get("start_year", 2026.0))
    p_phone = float(pol.get("phone_boost", 0.0))
    p_pedag = float(pol.get("pedag_boost", 0.0))
    p_auton = float(pol.get("auton_boost", 0.0))
    p_exp = float(pol.get("exp_boost", 0.0))

    cw = float(feats.get("closure_wks", 20.0))
    au = min(1.0, max(0.0, float(feats.get("auton_pct", 40.0)) / 100.0))
    ex = min(1.5, max(0.3, float(feats.get("exp_usd", 85000.0)) / 100000.0))
    ph0 = float(feats.get("phone_idx", 0.30))

    g_base = float(params["g_base"])
    delta_cog = 0.0 if modelo_nulo_covid else float(params["delta_cog"])
    drag_att = 0.0 if modelo_nulo_covid else float(params.get("drag_att", 0.35))
    alpha_pol = float(params.get("alpha_pol", 0.45))
    gamma_0 = float(params.get("gamma_0", 0.065))
    techo_c = float(params.get("techo_c", 700.0))

    r_sp = min(1.15, max(0.55, p0_sec / max(1.0, p0_prm)))
    r_ts = min(0.95, max(0.10, p0_ter / max(1.0, p0_sec)))
    y = np.array([max(1e3, p0_prm), max(1e3, p0_sec), max(5e2, p0_ter), max(1e3, p0_prm) * (c0 - 12.0), max(1e3, p0_sec) * c0, 0.22], dtype=float)

    def eval_aux(t, st):
        p1, p2, p3, k1, k2, d_c = st
        c1, c2 = k1 / max(p1, 1.0), k2 / max(p2, 1.0)
        act = 1.0 if t >= p_start else 0.0
        ph = min(1.0, ph0 + act * p_phone)
        a_eff = min(1.0, au + act * p_auton)
        ex_eff = min(1.6, ex + act * p_exp)
        pm = 1.0 + act * p_pedag

        mit = min(0.85, alpha_pol * (0.45 * ph + 0.35 * a_eff + 0.20 * min(1.0, ex_eff)))
        # Nivel 2 LTM (v4): retroalimentacion metacognitiva R1 activada por erosion neta relativa (c2 < c0)
        vuln_meta = max(0.0, (c0 - c2) / 60.0) if (beta_meta > 0.0 and not modelo_nulo_covid) else 0.0
        d_obj = min(1.0, max(0.05, _p_dig(t) * (1.0 - mit) * (1.0 + beta_meta * vuln_meta)))
        dd = (d_obj - d_c) / 2.0

        covid = (0.45 * min(1.0, max(0.0, cw / 75.0))) if (2020.2 <= t <= 2021.8) else 0.0
        raw_s1 = (techo_c - c1) / 260.0
        raw_s2 = (techo_c - c2) / 260.0
        s1 = max(0.0, min(1.0, raw_s1))
        s2 = max(0.0, min(1.0, raw_s2))
        s2_activo = 1.0 if (0.0 < raw_s2 < 1.0) else 0.0
        f_att = max(0.30, 1.0 - drag_att * d_c) * (1.0 - covid)
        return c1, c2, ex_eff, pm, mit, dd, s1, s2, s2_activo, f_att

    def deriv(t, st):
        p1, p2, p3, k1, k2, d_c = st
        c1, c2, ex_eff, pm, mit, dd, s1, s2, _, f_att = eval_aux(t, st)
        prom12 = (p1 / 6.0) * min(1.0, r_sp)
        des1 = (p1 / 6.0) * max(0.0, 1.0 - r_sp)
        ing1 = prom12 + des1
        tr23 = (p2 / 6.0) * min(0.95, r_ts)
        eg2 = (p2 / 6.0) * max(0.05, 1.0 - min(0.95, r_ts))
        eg3 = p3 / 4.0

        g1 = g_base * 0.92 * pm * f_att * s1
        g2 = g_base * (0.90 + 0.12 * min(1.2, ex_eff)) * pm * f_att * s2
        o1, o2 = gamma_0 + 0.65 * delta_cog * d_c, gamma_0 + delta_cog * d_c
        c_in = max(280.0, c0 - 35.0)
        dk1 = ing1 * c_in + p1 * g1 - k1 * o1 - (prom12 + des1) * c1
        dk2 = prom12 * c1 + p2 * g2 - k2 * o2 - (tr23 + eg2) * c2
        return np.array([ing1 - prom12 - des1, prom12 - tr23 - eg2, tr23 - eg3, dk1, dk2, dd], dtype=float)

    n_steps = int(round((t1 - t0) / dt))
    por_anio = {}
    tray = []
    for step in range(n_steps + 1):
        t = t0 + step * dt
        c2_now = float(y[4] / max(1.0, y[1]))
        if abs(t - round(t)) < 1e-6:
            por_anio[int(round(t))] = c2_now
        if retornar_trayectoria:
            _, c2_a, ex_eff, pm, mit, _, _, _, s2_act, f_att = eval_aux(t, y)
            tray.append({"t": round(t, 4), "c2": c2_a, "d_c": float(y[5]), "ex_eff": ex_eff, "pm": pm, "f_att": f_att, "s2_activo": s2_act, "mit": mit})
        if step < n_steps:
            k1 = deriv(t, y)
            k2 = deriv(t + 0.5 * dt, np.maximum(0.0, y + 0.5 * dt * k1))
            k3 = deriv(t + 0.5 * dt, np.maximum(0.0, y + 0.5 * dt * k2))
            k4 = deriv(t + dt, np.maximum(0.0, y + dt * k3))
            y = np.maximum(0.0, y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))
    return (por_anio, tray) if retornar_trayectoria else por_anio"""


CELDA_3 = r"""# Celda 3: Calibracion Parsimoniosa (2p vs 1p) + BIC + Hold-out PISA 2025 + Politicas P90
t0_run = time.time()
filas = []
for cnt, e in sorted(PAISES.items()):
    anios = sorted(e["pisa"].keys())
    obs = np.array([e["pisa"][y] for y in anios], dtype=float)
    c0 = float(obs[0])
    wdi = e["wdi"]
    p0_prm = _wdi_ref(wdi["prm"], 2_500_000.0)
    p0_sec = _wdi_ref(wdi["sec"], 2_200_000.0)
    p0_ter = _wdi_ref(wdi["ter"], 950_000.0)
    feats = e["features"] or {"closure_wks": 20.0, "auton_pct": 40.0, "exp_usd": 85000.0, "phone_idx": 0.30}

    # 1. Modelo Completo Parsimonioso (solo 2 parametros: g_base, delta_cog)
    def loss_full(x):
        sim = simular_ds(p0_prm, p0_sec, p0_ter, c0, {"g_base": x[0], "delta_cog": x[1]}, feats, t0=float(anios[0]), t1=2025.0)
        sv = np.array([sim[y] for y in anios])
        return float(np.sqrt(np.mean((sv - obs) ** 2)))

    res_f = minimize(loss_full, [55.0, 0.030], method="L-BFGS-B", bounds=[(20.0, 115.0), (0.0, 0.14)])
    pf = {"g_base": float(res_f.x[0]), "delta_cog": float(res_f.x[1])}

    # 2. Modelo Nulo H1 (1 parametro: solo choque COVID, sin deterioro cognitivo)
    def loss_null(x):
        sim = simular_ds(p0_prm, p0_sec, p0_ter, c0, {"g_base": x[0], "delta_cog": 0.0}, feats, t0=float(anios[0]), t1=2025.0, modelo_nulo_covid=True)
        sv = np.array([sim[y] for y in anios])
        return float(np.sqrt(np.mean((sv - obs) ** 2)))

    res_n = minimize(loss_null, [55.0], method="L-BFGS-B", bounds=[(20.0, 115.0)])
    rmse_f, rmse_n = float(res_f.fun), float(res_n.fun)
    n_obs = len(anios)
    bic_f = n_obs * math.log(max(1e-6, rmse_f ** 2)) + 2 * math.log(max(2, n_obs))
    bic_n = n_obs * math.log(max(1e-6, rmse_n ** 2)) + 1 * math.log(max(2, n_obs))

    # 3. Validacion Out-of-Sample Hold-out PISA 2025 (calibrar solo 2012-2022)
    oos_err_f, oos_err_n = np.nan, np.nan
    anios_tr = [y for y in anios if y <= 2022]
    if 2025 in e["pisa"] and len(anios_tr) >= 3:
        obs_tr = np.array([e["pisa"][y] for y in anios_tr], dtype=float)
        def lf_tr(x):
            sim = simular_ds(p0_prm, p0_sec, p0_ter, c0, {"g_base": x[0], "delta_cog": x[1]}, feats, t0=float(anios_tr[0]), t1=2022.0)
            return float(np.sqrt(np.mean((np.array([sim[y] for y in anios_tr]) - obs_tr) ** 2)))
        def ln_tr(x):
            sim = simular_ds(p0_prm, p0_sec, p0_ter, c0, {"g_base": x[0], "delta_cog": 0.0}, feats, t0=float(anios_tr[0]), t1=2022.0, modelo_nulo_covid=True)
            return float(np.sqrt(np.mean((np.array([sim[y] for y in anios_tr]) - obs_tr) ** 2)))
        rf_tr = minimize(lf_tr, [55.0, 0.030], method="L-BFGS-B", bounds=[(20.0, 115.0), (0.0, 0.14)])
        rn_tr = minimize(ln_tr, [55.0], method="L-BFGS-B", bounds=[(20.0, 115.0)])
        p25_f = simular_ds(p0_prm, p0_sec, p0_ter, c0, {"g_base": rf_tr.x[0], "delta_cog": rf_tr.x[1]}, feats, t0=float(anios_tr[0]), t1=2025.0)[2025]
        p25_n = simular_ds(p0_prm, p0_sec, p0_ter, c0, {"g_base": rn_tr.x[0], "delta_cog": 0.0}, feats, t0=float(anios_tr[0]), t1=2025.0, modelo_nulo_covid=True)[2025]
        obs25 = float(e["pisa"][2025])
        oos_err_f, oos_err_n = round(abs(p25_f - obs25), 2), round(abs(p25_n - obs25), 2)

    # 4. Politicas ancladas empiricamente al percentil P90 real
    gap_phone = max(0.0, P90_PHONE - float(feats["phone_idx"]))
    gap_auton = max(0.0, (P90_AUTON - float(feats["auton_pct"])) / 100.0)
    gap_exp = max(0.0, (P90_EXP - float(feats["exp_usd"])) / 100000.0)
    pedag_emp = min(0.14, max(0.04, 0.04 + 0.12 * gap_auton + 0.06 * min(1.0, gap_exp)))

    s_bau = simular_ds(p0_prm, p0_sec, p0_ter, c0, pf, feats, {}, t0=float(anios[0]), t1=2035.0)
    s_p1 = simular_ds(p0_prm, p0_sec, p0_ter, c0, pf, feats, {"phone_boost": gap_phone}, t0=float(anios[0]), t1=2035.0)
    s_p2 = simular_ds(p0_prm, p0_sec, p0_ter, c0, pf, feats, {"auton_boost": gap_auton, "exp_boost": gap_exp, "pedag_boost": pedag_emp}, t0=float(anios[0]), t1=2035.0)
    s_p3 = simular_ds(p0_prm, p0_sec, p0_ter, c0, pf, feats, {"phone_boost": gap_phone, "auton_boost": gap_auton, "exp_boost": gap_exp, "pedag_boost": pedag_emp}, t0=float(anios[0]), t1=2035.0)

    sv_f = np.array([s_bau[y] for y in anios])
    mape_f = float(np.mean(np.abs(sv_f - obs) / np.maximum(1.0, obs)) * 100.0)

    filas.append({
        "country": cnt, "group": e["group"], "macro_archetype": macro_arquetipo(e["group"]),
        "oecd": e["oecd"], "wdi": bool(wdi["sec"]), "n_cycles": n_obs,
        "rmse_full_2p": round(rmse_f, 2), "mape_full_pct": round(mape_f, 2),
        "rmse_covid_1p": round(rmse_n, 2), "bic_prefers_full": bool(bic_f < bic_n),
        "oos_2025_err_full": oos_err_f, "oos_2025_err_null": oos_err_n,
        "g_base": round(pf["g_base"], 2), "delta_cog": round(pf["delta_cog"], 4),
        "BAU_2035": round(s_bau[2035], 2), "P1_P90_2035": round(s_p1[2035], 2),
        "P2_P90_2035": round(s_p2[2035], 2), "P3_P90_2035": round(s_p3[2035], 2),
        "Delta_P1": round(s_p1[2035] - s_bau[2035], 2), "Delta_P2": round(s_p2[2035] - s_bau[2035], 2), "Delta_P3": round(s_p3[2035] - s_bau[2035], 2),
    })

df_all = pd.DataFrame(filas)
df_all.to_csv(OUT_DIR / "tabla1_calibracion_q1_todos_paises.csv", index=False)

df_grp = df_all.groupby("group", as_index=False).agg(
    n_countries=("country", "count"),
    median_mape_pct=("mape_full_pct", "median"),
    median_rmse_full=("rmse_full_2p", "median"),
    median_rmse_covid=("rmse_covid_1p", "median"),
    pct_bic_full=("bic_prefers_full", lambda s: round(100.0 * s.mean(), 1)),
    median_delta_P1=("Delta_P1", "median"),
    median_delta_P2=("Delta_P2", "median"),
    median_delta_P3=("Delta_P3", "median"),
).sort_values("n_countries", ascending=False)
df_grp.to_csv(OUT_DIR / "tabla2_resumen_arquetipos_q1.csv", index=False)

# Tests de Wilcoxon (in-sample y out-of-sample 2025)
w_in_p = float(wilcoxon(df_all["rmse_covid_1p"], df_all["rmse_full_2p"], alternative="greater").pvalue)
df_oos = df_all.dropna(subset=["oos_2025_err_full", "oos_2025_err_null"])
w_oos_all_p = float(wilcoxon(df_oos["oos_2025_err_null"], df_oos["oos_2025_err_full"], alternative="greater").pvalue) if len(df_oos) >= 5 else 1.0
df_oos_dec = df_oos[df_oos["macro_archetype"] == "Declining"]
w_oos_dec_p = float(wilcoxon(df_oos_dec["oos_2025_err_null"], df_oos_dec["oos_2025_err_full"], alternative="greater").pvalue) if len(df_oos_dec) >= 5 else 1.0

resumen_q1 = {
    "n_systems_total": int(len(df_all)),
    "median_mape_pct": round(float(df_all["mape_full_pct"].median()), 2),
    "median_rmse_full_2p": round(float(df_all["rmse_full_2p"].median()), 2),
    "median_rmse_covid_1p": round(float(df_all["rmse_covid_1p"].median()), 2),
    "pct_bic_prefers_full": round(float(100.0 * df_all["bic_prefers_full"].mean()), 1),
    "wilcoxon_insample_p": round(w_in_p, 6),
    "n_oos_2025": int(len(df_oos)),
    "median_oos_2025_err_full": round(float(df_oos["oos_2025_err_full"].median()), 2),
    "median_oos_2025_err_null": round(float(df_oos["oos_2025_err_null"].median()), 2),
    "pct_oos_2025_full_wins": round(float(100.0 * (df_oos["oos_2025_err_full"] < df_oos["oos_2025_err_null"]).mean()), 1),
    "wilcoxon_oos_2025_all_p": round(w_oos_all_p, 6),
    "wilcoxon_oos_2025_declining_p": float(f"{w_oos_dec_p:.4g}"),
    "top_outliers": df_all.nlargest(5, "rmse_full_2p")[["country", "group", "rmse_full_2p", "rmse_covid_1p"]].to_dict(orient="records"),
}
(OUT_DIR / "tabla3_validacion_oos_2025_y_wilcoxon.json").write_text(json.dumps(resumen_q1, indent=2) + "\n", encoding="utf-8")
print(f"Calibracion Q1 completada en {time.time()-t0_run:.1f} s | n={len(df_all)} | OOS 2025 Declining p={w_oos_dec_p:.3e}")
display(df_grp)"""


CELDA_4 = r"""# Celda 4: Sensibilidad Global Saltelli-Sobol + Monte Carlo LHS (Colombia y Finlandia)
t0_s = time.time()
RANGOS_SOBOL = [
    ("g_base", "Baseline Learning Gain", 0.80, 1.20),
    ("delta_cog", "Cognitive Erosion Coeff.", 0.50, 1.50),
    ("drag_att", "Attention Fragmentation Drag", 0.20, 0.50),
    ("alpha_pol", "Institutional Mitigation Eff.", 0.25, 0.70),
    ("phone_boost", "Phone Policy Intensity", 0.15, 0.75),
    ("pedag_boost", "Pedagogical Reform Gain", 0.04, 0.20),
    ("auton_boost", "School Autonomy Expansion", 0.05, 0.35),
    ("gamma_0", "Base Annual Forgetting", 0.04, 0.09),
]

def correr_sobol_pais(nombre_pais, N_base=512, seed=2026):
    row = df_all[df_all["country"] == nombre_pais].iloc[0]
    e = PAISES[nombre_pais]
    anios = sorted(e["pisa"].keys())
    c0 = float(e["pisa"][anios[0]])
    p0_prm, p0_sec, p0_ter = _wdi_ref(e["wdi"]["prm"], 2.5e6), _wdi_ref(e["wdi"]["sec"], 2.2e6), _wdi_ref(e["wdi"]["ter"], 9.5e5)
    feats = e["features"] or {"closure_wks": 20.0, "auton_pct": 40.0, "exp_usd": 85000.0, "phone_idx": 0.30}

    d = len(RANGOS_SOBOL)
    U = qmc.Sobol(d=2 * d, scramble=True, seed=seed).random(N_base)
    A, B = U[:, :d], U[:, d:]

    def eval_M(M):
        out = np.zeros(M.shape[0])
        for i in range(M.shape[0]):
            vals = {k: lo + (hi - lo) * M[i, j] for j, (k, _, lo, hi) in enumerate(RANGOS_SOBOL)}
            p_cur = {
                "g_base": row["g_base"] * vals["g_base"],
                "delta_cog": max(0.005, row["delta_cog"]) * vals["delta_cog"],
                "drag_att": vals["drag_att"],
                "alpha_pol": vals["alpha_pol"],
                "gamma_0": vals["gamma_0"],
            }
            pol_cur = {"phone_boost": vals["phone_boost"], "pedag_boost": vals["pedag_boost"], "auton_boost": vals["auton_boost"]}
            s_b = simular_ds(p0_prm, p0_sec, p0_ter, c0, p_cur, feats, {}, t0=float(anios[0]), t1=2035.0, dt=0.5)[2035]
            s_p = simular_ds(p0_prm, p0_sec, p0_ter, c0, p_cur, feats, pol_cur, t0=float(anios[0]), t1=2035.0, dt=0.5)[2035]
            out[i] = s_p - s_b
        return out

    yA, yB = eval_M(A), eval_M(B)
    y_all = np.concatenate([yA, yB])
    m_all, v_all = float(np.mean(y_all)), float(np.var(y_all)) + 1e-12
    rows_s = []
    for j, (k, lbl, _, _) in enumerate(RANGOS_SOBOL):
        AB = A.copy(); AB[:, j] = B[:, j]
        yAB = eval_M(AB)
        st = float(np.clip(0.5 * np.mean((yA - yAB) ** 2) / v_all, 0.0, 1.0))
        s1 = float(np.clip(np.mean((yB - m_all) * (yAB - yA)) / v_all, 0.0, st))
        rows_s.append({"Country": nombre_pais, "Parameter": lbl, "S1": round(s1, 3), "ST": round(st, 3)})
    mc_sum = {"Country": nombre_pais, "P5": round(float(np.percentile(y_all, 5)), 2), "P50": round(float(np.percentile(y_all, 50)), 2), "P95": round(float(np.percentile(y_all, 95)), 2), "Win_Pct": round(float(np.mean(y_all > 0.5) * 100.0), 2)}
    return pd.DataFrame(rows_s).sort_values("ST", ascending=False), mc_sum

df_sob_col, mc_col = correr_sobol_pais("Colombia", N_base=512, seed=2026)
df_sob_fin, mc_fin = correr_sobol_pais("Finland", N_base=512, seed=2027)
df_sob_all = pd.concat([df_sob_col, df_sob_fin], ignore_index=True)
df_sob_all.to_csv(OUT_DIR / "tabla4_sobol_colombia_finlandia_q1.csv", index=False)
pd.DataFrame([mc_col, mc_fin]).to_csv(OUT_DIR / "tabla5_mc_efectividad_p3_q1.csv", index=False)
print(f"Sobol + MC completados en {time.time()-t0_s:.1f} s")
display(pd.DataFrame([mc_col, mc_fin]))"""


CELDA_LTM = r"""# Celda 4B (LTM v4): Loops That Matter con Umbral Relativo (C0 - C2) sobre los 74 Sistemas
t0_ltm = time.time()
BETA_META_L2 = 0.35  # Acoplamiento metacognitivo global fijo (Nivel 2 LTM, 0 parametros extra por pais)

def calcular_ltm_trayectoria(tray, params, c0, beta_meta=0.0):
    # Calcula Loop Scores normalizados (Schoenberg et al., 2020) sobre K2 y D en cada paso t
    g_base = float(params["g_base"])
    delta_cog = float(params["delta_cog"])
    drag_att = float(params.get("drag_att", 0.35))
    gamma_0 = float(params.get("gamma_0", 0.065))
    techo_c = float(params.get("techo_c", 700.0))

    hist = []
    for st in tray:
        c2, d_c = st["c2"], st["d_c"]
        # 1. Bucle balanceador B_sat (ganancia de aprendizaje saturada por techo)
        ls_bsat = (g_base * (0.90 + 0.12 * min(1.2, st["ex_eff"])) * st["pm"] * st["f_att"] / 260.0) * st["s2_activo"]
        # 2. Bucle balanceador B_eros (olvido basal + erosion cognitiva digital)
        ls_beros = gamma_0 + delta_cog * d_c
        # 3. Bucle balanceador B_coh (recambio demografico WDI en secundaria, tau_2 = 6 anos)
        ls_bcoh = 1.0 / 6.0
        # 4. Bucle reforzador R1 (Nivel 2 v4): se activa solo ante erosion neta respecto a linea base propia (c2 < c0)
        if beta_meta > 0.0 and c2 < c0:
            dD_dC2 = (_p_dig(st["t"]) * (1.0 - st["mit"]) * beta_meta / 60.0) / 2.0
            s2 = max(0.0, min(1.0, (techo_c - c2) / 260.0))
            dC2_dD = g_base * (0.90 + 0.12 * min(1.2, st["ex_eff"])) * st["pm"] * s2 * drag_att + delta_cog * c2
            ls_r1 = math.sqrt(max(0.0, dD_dC2 * dC2_dD))
        else:
            ls_r1 = 0.0

        tot = ls_bsat + ls_beros + ls_bcoh + ls_r1 + 1e-12
        hist.append({
            "t": st["t"],
            "B_sat": -ls_bsat / tot,
            "B_eros": -ls_beros / tot,
            "B_coh": -ls_bcoh / tot,
            "R1_meta": +ls_r1 / tot,
            "abs_B_sat": ls_bsat / tot,
            "abs_B_eros": ls_beros / tot,
            "abs_B_coh": ls_bcoh / tot,
            "abs_R1_meta": ls_r1 / tot,
            "erosion_total": (ls_beros + ls_r1) / tot,
        })
    return pd.DataFrame(hist)

filas_ltm = []
ltm_series_destacados = {}
PAISES_FIG_LTM = ["Colombia", "Finland", "Singapore", "Poland"]

for cnt, e in sorted(PAISES.items()):
    anios = sorted(e["pisa"].keys())
    obs = np.array([e["pisa"][y] for y in anios], dtype=float)
    c0 = float(obs[0])
    wdi = e["wdi"]
    p0_prm, p0_sec, p0_ter = _wdi_ref(wdi["prm"], 2.5e6), _wdi_ref(wdi["sec"], 2.2e6), _wdi_ref(wdi["ter"], 9.5e5)
    feats = e["features"] or {"closure_wks": 20.0, "auton_pct": 40.0, "exp_usd": 85000.0, "phone_idx": 0.30}
    row_v2 = df_all[df_all["country"] == cnt].iloc[0]
    pf_l1 = {"g_base": float(row_v2["g_base"]), "delta_cog": float(row_v2["delta_cog"])}

    # Nivel 1 LTM sobre modelo ya calibrado
    _, tray_l1 = simular_ds(p0_prm, p0_sec, p0_ter, c0, pf_l1, feats, {}, t0=float(anios[0]), t1=2035.0, beta_meta=0.0, retornar_trayectoria=True)
    df_l1 = calcular_ltm_trayectoria(tray_l1, pf_l1, c0=c0, beta_meta=0.0)
    w_22_25 = df_l1[(df_l1["t"] >= 2022.0) & (df_l1["t"] <= 2025.0)]
    dom_l1_vals = {"M1: Ceiling": float(w_22_25["abs_B_sat"].mean()), "M2: Erosion": float(w_22_25["abs_B_eros"].mean()), "M3: Cohort": float(w_22_25["abs_B_coh"].mean())}
    modo_l1 = max(dom_l1_vals, key=dom_l1_vals.get)

    # Nivel 2 LTM (con bucle reforzador metacognitivo R1 relativo a c0)
    def loss_l2(x):
        sim = simular_ds(p0_prm, p0_sec, p0_ter, c0, {"g_base": x[0], "delta_cog": x[1]}, feats, t0=float(anios[0]), t1=2025.0, beta_meta=BETA_META_L2)
        return float(np.sqrt(np.mean((np.array([sim[y] for y in anios]) - obs) ** 2)))

    res_l2 = minimize(loss_l2, [pf_l1["g_base"], pf_l1["delta_cog"]], method="L-BFGS-B", bounds=[(20.0, 115.0), (0.0, 0.14)])
    pf_l2 = {"g_base": float(res_l2.x[0]), "delta_cog": float(res_l2.x[1])}

    # Hold-out 2025 para Nivel 2
    oos25_l2 = np.nan
    anios_tr = [y for y in anios if y <= 2022]
    if 2025 in e["pisa"] and len(anios_tr) >= 3:
        obs_tr = np.array([e["pisa"][y] for y in anios_tr], dtype=float)
        def loss_l2_tr(x):
            sim = simular_ds(p0_prm, p0_sec, p0_ter, c0, {"g_base": x[0], "delta_cog": x[1]}, feats, t0=float(anios_tr[0]), t1=2022.0, beta_meta=BETA_META_L2)
            return float(np.sqrt(np.mean((np.array([sim[y] for y in anios_tr]) - obs_tr) ** 2)))
        r_tr2 = minimize(loss_l2_tr, [55.0, 0.030], method="L-BFGS-B", bounds=[(20.0, 115.0), (0.0, 0.14)])
        p25_l2 = simular_ds(p0_prm, p0_sec, p0_ter, c0, {"g_base": r_tr2.x[0], "delta_cog": r_tr2.x[1]}, feats, t0=float(anios_tr[0]), t1=2025.0, beta_meta=BETA_META_L2)[2025]
        oos25_l2 = round(abs(p25_l2 - float(e["pisa"][2025])), 2)

    # Trayectorias LTM Nivel 2 bajo BAU vs P3 (P90)
    gap_phone = max(0.0, P90_PHONE - float(feats["phone_idx"]))
    gap_auton = max(0.0, (P90_AUTON - float(feats["auton_pct"])) / 100.0)
    gap_exp = max(0.0, (P90_EXP - float(feats["exp_usd"])) / 100000.0)
    pedag_emp = min(0.14, max(0.04, 0.04 + 0.12 * gap_auton + 0.06 * min(1.0, gap_exp)))
    pol_p3 = {"phone_boost": gap_phone, "auton_boost": gap_auton, "exp_boost": gap_exp, "pedag_boost": pedag_emp}

    _, tray_l2_bau = simular_ds(p0_prm, p0_sec, p0_ter, c0, pf_l2, feats, {}, t0=float(anios[0]), t1=2035.0, beta_meta=BETA_META_L2, retornar_trayectoria=True)
    _, tray_l2_p3 = simular_ds(p0_prm, p0_sec, p0_ter, c0, pf_l2, feats, pol_p3, t0=float(anios[0]), t1=2035.0, beta_meta=BETA_META_L2, retornar_trayectoria=True)
    df_l2_bau = calcular_ltm_trayectoria(tray_l2_bau, pf_l2, c0=c0, beta_meta=BETA_META_L2)
    df_l2_p3 = calcular_ltm_trayectoria(tray_l2_p3, pf_l2, c0=c0, beta_meta=BETA_META_L2)

    w2 = df_l2_bau[(df_l2_bau["t"] >= 2022.0) & (df_l2_bau["t"] <= 2025.0)]
    r1_share_25 = float(w2["abs_R1_meta"].mean())
    eros_tot_25 = float(w2["erosion_total"].mean())
    bsat_25 = float(w2["abs_B_sat"].mean())
    bcoh_25 = float(w2["abs_B_coh"].mean())

    # Clasificacion limpia de Modo Dinamico LTM v4
    if r1_share_25 >= 0.12:
        modo_l2 = "M2: Erosion / R1"
    elif bsat_25 >= bcoh_25:
        modo_l2 = "M1: Ceiling (B_sat)"
    else:
        modo_l2 = "M3: Cohort / Catch-Up"

    r1_bau_35 = float(df_l2_bau[df_l2_bau["t"] >= 2034.0]["abs_R1_meta"].mean())
    r1_p3_35 = float(df_l2_p3[df_l2_p3["t"] >= 2034.0]["abs_R1_meta"].mean())
    p3_apaga_r1 = bool((r1_bau_35 > 0.05) and (r1_p3_35 < 0.50 * r1_bau_35))

    if cnt in PAISES_FIG_LTM:
        ltm_series_destacados[cnt] = {"bau": df_l2_bau, "p3": df_l2_p3, "modo_l2": modo_l2}

    filas_ltm.append({
        "country": cnt, "group": e["group"], "macro_archetype": row_v2["macro_archetype"],
        "rmse_l1": float(row_v2["rmse_full_2p"]), "rmse_l2_R1": round(float(res_l2.fun), 2),
        "oos25_l1": row_v2["oos_2025_err_full"], "oos25_l2_R1": oos25_l2, "oos25_null": row_v2["oos_2025_err_null"],
        "L1_Bsat_22_25": round(dom_l1_vals["M1: Ceiling"], 3),
        "L1_Beros_22_25": round(dom_l1_vals["M2: Erosion"], 3),
        "L1_Bcoh_22_25": round(dom_l1_vals["M3: Cohort"], 3),
        "L1_Mode": modo_l1,
        "L2_R1_share_22_25": round(r1_share_25, 3),
        "L2_Erosion_Total_22_25": round(eros_tot_25, 3),
        "L2_Mode": modo_l2,
        "L2_R1_BAU_2035": round(r1_bau_35, 3), "L2_R1_P3_2035": round(r1_p3_35, 3),
        "P3_Dampens_R1": p3_apaga_r1,
    })

df_ltm = pd.DataFrame(filas_ltm)
df_ltm.to_csv(OUT_DIR / "tabla6_ltm_modos_74_paises.csv", index=False)

orden_modos = ["M1: Ceiling (B_sat)", "M2: Erosion / R1", "M3: Cohort / Catch-Up"]
mat_ltm = pd.crosstab(df_ltm["macro_archetype"], df_ltm["L2_Mode"]).reindex(columns=orden_modos, fill_value=0)
mat_ltm.to_csv(OUT_DIR / "tabla7_ltm_matriz_arquetipo_vs_modo.csv")

df_ltm_oos = df_ltm.dropna(subset=["oos25_l1", "oos25_l2_R1", "oos25_null"])
df_ltm_oos_dec = df_ltm_oos[df_ltm_oos["macro_archetype"] == "Declining"]
p_l2_vs_null_all = float(wilcoxon(df_ltm_oos["oos25_null"], df_ltm_oos["oos25_l2_R1"], alternative="greater").pvalue) if len(df_ltm_oos) >= 5 else 1.0
p_l2_vs_null_dec = float(wilcoxon(df_ltm_oos_dec["oos25_null"], df_ltm_oos_dec["oos25_l2_R1"], alternative="greater").pvalue) if len(df_ltm_oos_dec) >= 5 else 1.0

resumen_ltm = {
    "beta_meta_L2": BETA_META_L2,
    "n_systems": int(len(df_ltm)),
    "median_rmse_L1": round(float(df_ltm["rmse_l1"].median()), 2),
    "median_rmse_L2_R1": round(float(df_ltm["rmse_l2_R1"].median()), 2),
    "median_oos25_null": round(float(df_ltm_oos["oos25_null"].median()), 2),
    "median_oos25_L1": round(float(df_ltm_oos["oos25_l1"].median()), 2),
    "median_oos25_L2_R1": round(float(df_ltm_oos["oos25_l2_R1"].median()), 2),
    "wilcoxon_L2_vs_null_all_p": round(p_l2_vs_null_all, 6),
    "wilcoxon_L2_vs_null_declining_p": float(f"{p_l2_vs_null_dec:.4g}"),
    "n_systems_where_P3_dampens_R1": int(df_ltm["P3_Dampens_R1"].sum()),
    "counts_L2_modes": df_ltm["L2_Mode"].value_counts().to_dict(),
}
(OUT_DIR / "tabla8_ltm_oos2025_nivel1_vs_nivel2.json").write_text(json.dumps(resumen_ltm, indent=2) + "\n", encoding="utf-8")
print(f"LTM v4 completado en {time.time()-t0_ltm:.1f} s | OOS 2025: Null={resumen_ltm['median_oos25_null']} -> L1={resumen_ltm['median_oos25_L1']} -> L2(R1)={resumen_ltm['median_oos25_L2_R1']} (Declining p={resumen_ltm['wilcoxon_L2_vs_null_declining_p']})")
print("Paises donde P3 apaga R1 (>50% caida):", resumen_ltm["n_systems_where_P3_dampens_R1"])
display(mat_ltm)"""


CELDA_5 = r"""# Celda 5: 4 Figuras 300 DPI en Ingles (P90, H1, Hold-out 2025 y LTM v4) + Descarga ZIP
# Figura 1: Efectividad de Politicas P90 por Arquetipo
top_grps = df_grp[df_grp["n_countries"] >= 2].head(8)
x = np.arange(len(top_grps))
w = 0.26
fig, ax = plt.subplots(figsize=(11.2, 4.8))
ax.bar(x - w, top_grps["median_delta_P1"], width=w, color="#D68910", label="P1: Phone Policy to P90 Benchmark")
ax.bar(x, top_grps["median_delta_P2"], width=w, color="#2471A3", label="P2: Autonomy + Expenditure + Pedagogy to P90")
ax.bar(x + w, top_grps["median_delta_P3"], width=w, color="#0F766E", label="P3: Combined P90 Reform Package")
ax.set_xticks(x)
ax.set_xticklabels([f"{g}\n(n={n})" for g, n in zip(top_grps["group"], top_grps["n_countries"])], fontsize=8.0, rotation=15, ha="right")
ax.set_ylabel("Median 2035 Gain vs. BAU (PISA points)", fontsize=9.0)
ax.set_title("Empirically Anchored (P90) 2035 Policy Effectiveness Across PISA Archetypes", fontsize=10.2, fontweight="bold", color="#0C2340")
ax.grid(axis="y", alpha=0.25)
ax.legend(fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False)
plt.tight_layout()
fig.savefig(OUT_DIR / "fig1_policy_effectiveness_p90_by_archetype_300dpi.png", dpi=300, bbox_inches="tight")
plt.show()

# Figura 2: Prueba H1 Parsimoniosa por Macro-Arquetipo + Etiquetas Outliers
colores = {"Declining": "#C0392B", "Stable / Rebound / Rising": "#0F766E", "Other": "#7F8C8D"}
fig, ax = plt.subplots(figsize=(8.0, 5.4))
for ma, sub in df_all.groupby("macro_archetype"):
    ax.scatter(sub["rmse_covid_1p"], sub["rmse_full_2p"], s=44, alpha=0.78, color=colores.get(ma, "#1B4F72"), edgecolor="white", lw=0.4, label=f"{ma} (n={len(sub)})")
lim = max(df_all["rmse_covid_1p"].max(), df_all["rmse_full_2p"].max()) * 1.08
ax.plot([0, lim], [0, lim], "--", color="#2C3E50", lw=1.3, label="Equal Error (No H1 Benefit)")
for _, r_out in df_all.nlargest(3, "rmse_full_2p").iterrows():
    ax.annotate(r_out["country"], (r_out["rmse_covid_1p"], r_out["rmse_full_2p"]), xytext=(5, -3), textcoords="offset points", fontsize=7.8, color="#0C2340")
ax.set_xlabel("RMSE: COVID-Closure-Only Null Model (1 param, PISA points)", fontsize=9.0)
ax.set_ylabel("RMSE: Parsimonious Cognitive-Deterioration Model (2 params)", fontsize=9.0)
ax.set_title(f"Parsimonious H1 Test ({len(df_all)} Systems) | BIC prefers Full: {resumen_q1['pct_bic_prefers_full']}% | Wilcoxon p={resumen_q1['wilcoxon_insample_p']:.2e}", fontsize=9.4, fontweight="bold", color="#0C2340")
ax.grid(alpha=0.25)
ax.legend(fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
plt.tight_layout()
fig.savefig(OUT_DIR / "fig2_h1_parsimonious_by_archetype_300dpi.png", dpi=300, bbox_inches="tight")
plt.show()

# Figura 3: Validacion Out-of-Sample PISA 2025
fig, ax = plt.subplots(figsize=(8.0, 5.4))
for ma, sub in df_oos.groupby("macro_archetype"):
    ax.scatter(sub["oos_2025_err_null"], sub["oos_2025_err_full"], s=46, alpha=0.80, color=colores.get(ma, "#1B4F72"), edgecolor="white", lw=0.4, label=f"{ma} (n={len(sub)})")
lim_o = max(df_oos["oos_2025_err_null"].max(), df_oos["oos_2025_err_full"].max()) * 1.08
ax.plot([0, lim_o], [0, lim_o], "--", color="#2C3E50", lw=1.3, label="Equal Out-of-Sample Error")
ax.set_xlabel("Blind 2025 Abs. Error: COVID-Only Null (Calibrated 2012-2022)", fontsize=9.0)
ax.set_ylabel("Blind 2025 Abs. Error: Cognitive-Deterioration SD (Calibrated 2012-2022)", fontsize=9.0)
ax.set_title(f"Out-of-Sample PISA 2025 Hold-Out (n={len(df_oos)}) | Full Wins: {resumen_q1['pct_oos_2025_full_wins']}% | Declining p={resumen_q1['wilcoxon_oos_2025_declining_p']:.2e}", fontsize=9.2, fontweight="bold", color="#0C2340")
ax.grid(alpha=0.25)
ax.legend(fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
plt.tight_layout()
fig.savefig(OUT_DIR / "fig3_oos_2025_validation_300dpi.png", dpi=300, bbox_inches="tight")
plt.show()

# Figura 4: LTM v4 - Trayectorias de Dominancia de Bucles (4 Paises) + Matriz Arquetipo x Modo
fig = plt.figure(figsize=(13.6, 6.6))
gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 1.20], wspace=0.46, hspace=0.38)
pos_paises = [("Colombia", 0, 0), ("Finland", 0, 1), ("Singapore", 1, 0), ("Poland", 1, 1)]
handles_ltm, labels_ltm = None, None
for cnt, r_i, c_i in pos_paises:
    ax = fig.add_subplot(gs[r_i, c_i])
    if cnt in ltm_series_destacados:
        db = ltm_series_destacados[cnt]["bau"]
        dp = ltm_series_destacados[cnt]["p3"]
        ax.plot(db["t"], db["abs_B_sat"], "-", color="#2471A3", lw=1.8, label="B_sat (Ceiling)")
        ax.plot(db["t"], db["abs_B_eros"], "-", color="#D68910", lw=1.6, label="B_eros (Erosion)")
        ax.plot(db["t"], db["abs_B_coh"], ":", color="#7F8C8D", lw=1.4, label="B_coh (Cohort)")
        ax.plot(db["t"], db["abs_R1_meta"], "-", color="#C0392B", lw=2.2, label="R1 (Reinforcing BAU)")
        ax.plot(dp["t"], dp["abs_R1_meta"], "--", color="#0F766E", lw=2.0, label="R1 under P3 (P90)")
        ax.axvline(2026.0, color="#2C3E50", ls=":", lw=1.0)
        ax.set_title(f"{cnt} | {ltm_series_destacados[cnt]['modo_l2']}", fontsize=8.8, fontweight="bold", color="#0C2340")
        if handles_ltm is None:
            handles_ltm, labels_ltm = ax.get_legend_handles_labels()
    ax.set_ylim(-0.02, 0.78)
    ax.grid(alpha=0.22)
    if c_i == 0:
        ax.set_ylabel("Relative Loop Score |L|", fontsize=8.2)
    if r_i == 1:
        ax.set_xlabel("Year", fontsize=8.2)

# Panel derecho: Heatmap con etiquetas cortas limpias sin solapamiento
ax_hm = fig.add_subplot(gs[:, 2])
im = ax_hm.imshow(mat_ltm.values, cmap="YlGnBu", aspect="auto")
ax_hm.set_xticks(np.arange(len(mat_ltm.columns)))
ax_hm.set_yticks(np.arange(len(mat_ltm.index)))
ax_hm.set_xticklabels(["M1\nCeiling", "M2\nErosion / R1", "M3\nCohort / Catch-Up"], fontsize=8.4)
ax_hm.set_yticklabels(mat_ltm.index, fontsize=8.4)
for i_r in range(mat_ltm.shape[0]):
    for i_c in range(mat_ltm.shape[1]):
        val = int(mat_ltm.values[i_r, i_c])
        ax_hm.text(i_c, i_r, str(val), ha="center", va="center", fontsize=10.5, fontweight="bold", color="white" if val > mat_ltm.values.max() * 0.55 else "#0C2340")
ax_hm.set_title(f"LTM Mode vs. PISA Archetype\n(n={len(df_ltm)} Systems | P3 shuts off R1 in {resumen_ltm['n_systems_where_P3_dampens_R1']})", fontsize=9.0, fontweight="bold", color="#0C2340")
fig.suptitle("Loops That Matter (LTM v4) Regime Diagnosis Across 74 PISA Systems (2012-2035)", fontsize=11.0, fontweight="bold", color="#0C2340", y=1.01)
if handles_ltm:
    fig.legend(handles_ltm, labels_ltm, loc="lower center", bbox_to_anchor=(0.37, -0.06), ncol=5, fontsize=8.0, frameon=False)
plt.tight_layout()
fig.savefig(OUT_DIR / "fig4_ltm_loop_dominance_and_modes_300dpi.png", dpi=300, bbox_inches="tight")
plt.show()

# Empaquetar y descargar ZIP v4 LTM
zip_p = Path("resultados_colab_pisa_ocde_hpc_v4_ltm.zip")
with zipfile.ZipFile(zip_p, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(OUT_DIR.iterdir()):
        if f.is_file():
            zf.write(f, arcname=f.name)
print(f"Paquete v4 LTM listo: {zip_p.resolve()} ({zip_p.stat().st_size / 1024:.1f} KB)")
try:
    from google.colab import files  # type: ignore
    files.download(str(zip_p))
except ImportError:
    print("Guardado localmente en:", zip_p.resolve())"""


def _a_lineas_ipynb(texto: str) -> List[str]:
    """Convierte un bloque de texto en lista de líneas con saltos preservados para nbformat 4."""
    return [ln + "\n" for ln in texto.splitlines()]


def construir_notebook() -> Dict[str, Any]:
    """Ensambla el cuaderno Colab v4 LTM y valida la sintaxis Python de cada celda de código."""
    celdas_codigo = [CELDA_1, CELDA_2, CELDA_3, CELDA_4, CELDA_LTM, CELDA_5]
    for idx, src in enumerate(celdas_codigo, 1):
        compile(src, f"<celda_{idx}>", "exec")

    cells: List[Dict[str, Any]] = [
        {"cell_type": "markdown", "metadata": {}, "source": _a_lineas_ipynb(CELDA_MD)},
    ]
    for src in celdas_codigo:
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _a_lineas_ipynb(src),
        })

    return {
        "cells": cells,
        "metadata": {
            "colab": {"name": "PISA_OCDE_Trayectorias_Colab_HPC.ipynb", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def localizar_raiz_lab() -> Path:
    """Detecta la carpeta raíz `orquestador_ia`."""
    for base in [Path.cwd(), Path(__file__).resolve().parent, *Path(__file__).resolve().parents]:
        if (base / "03_proyectos").is_dir():
            return base
    return Path.cwd()


class TestGeneradorColabPisaOCDE(unittest.TestCase):
    """Verifica generación JSON válida y sintaxis Python limpia de las 6 celdas de código."""

    def test_generacion_y_sintaxis(self) -> None:
        nb = construir_notebook()
        self.assertEqual(len(nb["cells"]), 7)
        raw = json.dumps(nb, indent=2, ensure_ascii=False)
        parsed = json.loads(raw)
        self.assertEqual(parsed["nbformat"], 4)
        with tempfile.TemporaryDirectory() as tmp:
            out_p = Path(tmp) / "test.ipynb"
            out_p.write_text(raw + "\n", encoding="utf-8")
            self.assertTrue(out_p.is_file() and out_p.stat().st_size > 10_000)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generador del cuaderno Google Colab HPC v4 (LTM + Q1).")
    parser.add_argument("--auto-test", action="store_true", help="Ejecuta pruebas unitarias integradas.")
    args = parser.parse_args()

    if args.auto_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestGeneradorColabPisaOCDE)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        sys.exit(0 if res.wasSuccessful() else 1)

    raiz = localizar_raiz_lab()
    out_ipynb = raiz / "03_proyectos" / "2026_pisa_ocde_trayectorias_ds" / "PISA_OCDE_Trayectorias_Colab_HPC.ipynb"
    out_ipynb.parent.mkdir(parents=True, exist_ok=True)
    nb = construir_notebook()
    out_ipynb.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Cuaderno Colab v4 LTM JSON-valido generado en: {out_ipynb}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[Error] generar_colab_pisa_ocde.py: {exc}", file=sys.stderr)
        sys.exit(1)