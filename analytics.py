"""
analytics.py
============
CDO tranche analytics: pricing, IRR, ROE, risk metrics, and statistics.

Computes all output metrics matching the Excel assignment:
  - Scheduled vs realized PV for each tranche
  - Default indicators (fraction of simulations where tranche is impaired)
  - IRR of each tranche investment
  - ROE relative to risk-free benchmark
  - Cost of risk, risk charge, total risk units
  - Covariance matrix of tranche PVs across simulations
  - Monte Carlo convergence diagnostics

Author: Athayya S Farahiyah & Syed Ahzam Tariq
NYU — Structured Credit & Risk Analytics
"""

import numpy as np
import pandas as pd
from simulation import compute_irr, compute_roe, bond_market_value


def scheduled_pv(fv: float, coupon_q: float, rfr_q: float,
                 n_quarters: int) -> float:
    """
    PV of scheduled (promised) cash flows at risk-free rate.
    This is what investors expect if no defaults occur.
    """
    cfs  = np.full(n_quarters, fv * coupon_q)
    cfs[-1] += fv
    disc = np.array([(1 + rfr_q) ** -(q + 1) for q in range(n_quarters)])
    return float((cfs * disc).sum())


def default_indicator(pv_realized: np.ndarray,
                      pv_scheduled: float,
                      threshold: float = 0.999) -> float:
    """
    Fraction of simulations where realized PV < threshold × scheduled PV.
    Indicates probability of impairment for the tranche.
    """
    return float(np.mean(pv_realized < threshold * pv_scheduled))


def compute_all_metrics(waterfall: dict, tranche: dict,
                        params: dict, pool_cfs: np.ndarray,
                        label: str = "") -> dict:
    """
    Compute full analytics for one CDO structure (simple or optimal).

    Returns a comprehensive metrics dictionary with:
      - Scheduled vs realized PVs
      - Default indicators
      - IRR (annualised)
      - ROE
      - Risk decomposition
      - Covariance matrix
    """
    n_q  = params["n_quarters"]
    rfr  = params["rfr_q"]

    fv_a = tranche["class_a"]["fv"]
    fv_b = tranche["class_b"]["fv"]
    ca_a = tranche["class_a"]["coupon_annual"]
    ca_b = tranche["class_b"]["coupon_annual"]
    cq_a = tranche["class_a"]["coupon_q"]
    cq_b = tranche["class_b"]["coupon_q"]

    # ── Scheduled PVs ─────────────────────────────────────────
    sched_pv_a   = scheduled_pv(fv_a, cq_a, rfr, n_q)
    sched_pv_b   = scheduled_pv(fv_b, cq_b, rfr, n_q)
    sched_pv_res = (pool_cfs.mean(axis=0) * np.array(
                   [(1 + rfr) ** -(q + 1) for q in range(n_q)])).sum()
    sched_pv_res = waterfall["pv_pool"].mean() - sched_pv_a - sched_pv_b

    # ── Realized PVs (from Monte Carlo) ───────────────────────
    mean_pv_a   = waterfall["mean_pv_a"]
    mean_pv_b   = waterfall["mean_pv_b"]
    mean_pv_res = waterfall["mean_pv_res"]
    mean_pv_pool = waterfall["pv_pool"].mean()

    # ── Default indicators ─────────────────────────────────────
    di_a   = default_indicator(waterfall["pv_a"],   sched_pv_a)
    di_b   = default_indicator(waterfall["pv_b"],   sched_pv_b)

    # ── IRR ───────────────────────────────────────────────────
    irr_a   = compute_irr(sched_pv_a,   waterfall["cf_a"],   n_q)
    irr_b   = compute_irr(sched_pv_b,   waterfall["cf_b"],   n_q)
    irr_res = compute_irr(mean_pv_res,  waterfall["cf_res"],  n_q)

    # ── ROE ───────────────────────────────────────────────────
    roe_a   = compute_roe(mean_pv_a,   fv_a, ca_a, rfr, n_q)
    roe_b   = compute_roe(mean_pv_b,   fv_b, ca_b, rfr, n_q)

    # ── Bond market value ─────────────────────────────────────
    bond_mv = bond_market_value(params) * params["n_bonds"]

    # ── Risk decomposition ────────────────────────────────────
    pv_rfr_pool   = mean_pv_pool           # PV at rfr of realized pool CFs
    pv_risk_charge = sched_pv_a + sched_pv_b - mean_pv_a - mean_pv_b
    total_risk_units = waterfall["pv_res"].std() ** 2  # variance of residual

    # ── Covariance matrix of tranche PVs ─────────────────────
    tranche_pvs = np.column_stack([
        waterfall["pv_a"],
        waterfall["pv_b"],
        waterfall["pv_res"],
    ])
    cov_matrix = np.cov(tranche_pvs.T)

    # ── Monte Carlo convergence ───────────────────────────────
    # Running mean of pv_a and pv_res
    cumsum_a   = np.cumsum(waterfall["pv_a"])
    cumsum_res = np.cumsum(waterfall["pv_res"])
    n_arr      = np.arange(1, len(cumsum_a) + 1)
    running_a  = cumsum_a / n_arr
    running_res = cumsum_res / n_arr

    return {
        "label":         label,
        # Scheduled
        "sched_pv_a":    sched_pv_a,
        "sched_pv_b":    sched_pv_b,
        # Realized (mean across simulations)
        "mean_pv_a":     mean_pv_a,
        "mean_pv_b":     mean_pv_b,
        "mean_pv_res":   mean_pv_res,
        "mean_pv_pool":  mean_pv_pool,
        # Default indicators
        "di_a":          di_a,
        "di_b":          di_b,
        # IRR (annualised)
        "irr_a":         irr_a,
        "irr_b":         irr_b,
        "irr_res":       irr_res,
        # ROE
        "roe_a":         roe_a,
        "roe_b":         roe_b,
        # Risk decomposition
        "bond_mv":           bond_mv,
        "pv_risk_charge":    pv_risk_charge,
        "total_risk_units":  total_risk_units,
        # Distributions (full MC arrays)
        "pv_a_dist":   waterfall["pv_a"],
        "pv_b_dist":   waterfall["pv_b"],
        "pv_res_dist": waterfall["pv_res"],
        # Covariance
        "cov_matrix":  cov_matrix,
        # Convergence
        "running_a":   running_a,
        "running_res": running_res,
        # Tranche config
        "fv_a": fv_a, "fv_b": fv_b,
        "ca_a": ca_a, "ca_b": ca_b,
        "cq_a": cq_a, "cq_b": cq_b,
    }


def summary_table(metrics_simple: dict, metrics_optimal: dict,
                  params: dict) -> pd.DataFrame:
    """
    Build a comparison table of simple vs optimal CDO structure.
    """
    rows = []
    for m, label in [(metrics_simple, "Simple Structure"),
                     (metrics_optimal, "Optimal Structure")]:
        rows.append({
            "Structure":        label,
            "Class A FV ($mm)": m["fv_a"],
            "Class B FV ($mm)": m["fv_b"],
            "Sched PV A":       round(m["sched_pv_a"], 4),
            "Mean PV A":        round(m["mean_pv_a"],  4),
            "Mean PV B":        round(m["mean_pv_b"],  4),
            "Mean PV Res":      round(m["mean_pv_res"],4),
            "Mean PV Pool":     round(m["mean_pv_pool"],4),
            "Default Ind A":    round(m["di_a"],       4),
            "Default Ind B":    round(m["di_b"],       4),
            "IRR A (ann.)":     f"{m['irr_a']*100:.4f}%",
            "IRR B (ann.)":     f"{m['irr_b']*100:.4f}%",
            "IRR Res (ann.)":   f"{m['irr_res']*100:.4f}%",
            "ROE A":            f"{m['roe_a']*100:.4f}%",
            "ROE B":            f"{m['roe_b']*100:.4f}%",
        })
    return pd.DataFrame(rows)


def risk_decomposition_table(metrics: dict) -> pd.DataFrame:
    """Risk charge and cost of risk for a single CDO structure."""
    m = metrics
    data = {
        "Metric": [
            "Bond Market Value ($mm)",
            "PV of Realized Pool CFs at RFR ($mm)",
            "PV Risk Charge ($mm)",
            "Residual Variance (Total Risk Units)",
            "Cost of Risk",
        ],
        "Value": [
            round(m["bond_mv"],           4),
            round(m["mean_pv_pool"],      4),
            round(m["pv_risk_charge"],    4),
            round(m["total_risk_units"],  4),
            round(m["pv_risk_charge"] / max(m["total_risk_units"], 1e-9), 6),
        ]
    }
    return pd.DataFrame(data)