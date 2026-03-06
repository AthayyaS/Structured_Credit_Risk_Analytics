"""
main.py
=======
Structured Credit & Risk Analytics
CDO Tranche Pricing from 10 High-Yield Bonds

NYU — FRE Course Project
Authors: Athayya S Farahiyah (asf9890) & Syed Ahzam Tariq (sat10045)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SETUP:
  pip install -r requirements.txt

  Optional (for Excel parameter loading):
  Place 'Miniproject_3_-_Assignment_3_asf9890_sat10045.xlsx'
  in the same folder as main.py.
  If not present, hardcoded parameters are used (identical values).

USAGE:
  python main.py                     # full pipeline, 10,000 simulations
  python main.py --sims 50000        # more simulations
  python main.py --excel path/to/file.xlsx
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

PIPELINE:
  1. data_loader.py  → bond parameters, tranche structures
  2. simulation.py   → correlated Z, default times, pool CFs, waterfall
  3. analytics.py    → PV, IRR, ROE, risk decomposition
  4. charts.py       → 12-panel research figure
"""

import argparse
import numpy as np
import pandas as pd

from data_loader import load_parameters, EXCEL_FILE
from simulation  import (simulate_correlated_z, scale_to_bond_returns,
                          simulate_default_dates, simulate_pool_cashflows_v2,
                          cdo_waterfall)
from analytics   import (compute_all_metrics, summary_table,
                          risk_decomposition_table)
from charts      import generate_all_charts

OUTPUT_CHART = "cdo_structured_credit_output.png"


# ─────────────────────────────────────────────────────────────
# PRINT HELPERS
# ─────────────────────────────────────────────────────────────

def banner():
    print("=" * 72)
    print("  STRUCTURED CREDIT & RISK ANALYTICS")
    print("  CDO Tranche Pricing from 10 High-Yield Bonds")
    print("  NYU FRE  ·  Athayya S Farahiyah & Syed Ahzam Tariq")
    print("=" * 72)


def print_bond_parameters(params: dict):
    print(f"\n{'─'*66}")
    print("  PART A — BOND UNIVERSE PARAMETERS")
    print(f"{'─'*66}")
    print(f"  {'Bond':<8} {'Mean (μ)':>14} {'Std (σ)':>14}")
    print(f"  {'─'*8} {'─'*14} {'─'*14}")
    for i in range(params["n_bonds"]):
        print(f"  {i+1:<8} {params['means'][i]:>14.8f} {params['stds'][i]:>14.8f}")
    print(f"\n  Uniform correlation:   ρ = {params['corr_matrix'][0,1]:.2f}")
    print(f"  Face value per bond:   ${params['face_value']:.1f}mm")
    print(f"  Annual coupon:         {params['coupon_annual']*100:.1f}%")
    print(f"  Quarterly coupon pmt:  ${params['coupon_payment']:.2f}mm")
    print(f"  Total portfolio FV:    ${params['n_bonds'] * params['face_value']:.1f}mm")
    print(f"  Horizon:               {params['n_quarters']} quarters (5 years)")
    print(f"  POD per quarter:       {params['pod']*100:.1f}%")
    print(f"  LGD:                   {params['lgd']*100:.1f}%")
    print(f"  Risk-free rate (qtr):  {params['rfr_q']*100:.1f}%")
    print(f"  Market YTM (annual):   {params['ytm_annual']*100:.1f}%")


def print_correlation_structure(params: dict):
    print(f"\n{'─'*66}")
    print("  PART A — CORRELATION MATRIX & CHOLESKY DECOMPOSITION")
    print(f"{'─'*66}")
    print("  Correlation matrix (uniform ρ = 0.2 off-diagonal):")
    L = params["cholesky"]
    C = params["corr_matrix"]
    print("  " + "".join(f"  B{i+1:02d}" for i in range(10)))
    for i in range(10):
        row = "  " + "".join(f"  {C[i,j]:.1f}" for j in range(10))
        print(f"  B{i+1:02d}{row}")
    print(f"\n  Cholesky L[0,:]:  {L[0,:5].round(4)}...")
    print(f"  Cholesky L[1,:]:  {L[1,:5].round(4)}...")
    print(f"  Verify LLᵀ ≈ Σ:  max error = {np.max(np.abs(L @ L.T - C)):.2e}")


def print_default_simulation(default_q: np.ndarray, params: dict, n_sim: int):
    print(f"\n{'─'*66}")
    print("  PART B/C — DEFAULT SIMULATION RESULTS")
    print(f"{'─'*66}")
    n_bonds = params["n_bonds"]
    print(f"  Simulations:       {n_sim:,}")
    print(f"  Total bond-cases:  {n_sim * n_bonds:,}")
    print()
    print(f"  {'Bond':<8} {'Default Rate':>14} {'Mean Default Qtr':>18} {'Survival Rate':>15}")
    print(f"  {'─'*8} {'─'*14} {'─'*18} {'─'*15}")
    for b in range(n_bonds):
        dq_b     = default_q[:, b]
        def_rate = np.mean(~np.isinf(dq_b))
        mean_dq  = dq_b[~np.isinf(dq_b)].mean() if def_rate > 0 else float("nan")
        surv     = 1 - def_rate
        print(f"  {b+1:<8} {def_rate*100:>12.2f}%  {mean_dq:>18.2f}  {surv*100:>13.2f}%")
    total_def = np.mean(~np.isinf(default_q))
    print(f"\n  Overall bond default rate: {total_def*100:.4f}%")
    print(f"  Expected by POD model:     {params['pod']*100:.4f}%/qtr × "
          f"{params['n_quarters']} qtrs = "
          f"≈{(1-(1-params['pod'])**params['n_quarters'])*100:.2f}% per bond")


def print_single_case(pool_cfs: np.ndarray, params: dict):
    print(f"\n{'─'*66}")
    print("  PART B — CASE 1: QUARTERLY POOL CASH FLOWS")
    print(f"{'─'*66}")
    cf1 = pool_cfs[0]
    print(f"  {'Qtr':<6} {'Cash Flow ($mm)':>18}")
    print(f"  {'─'*6} {'─'*18}")
    for q, cf in enumerate(cf1):
        flag = " ← maturity" if q == len(cf1) - 1 else ""
        print(f"  {q+1:<6} {cf:>18.4f}{flag}")
    print(f"\n  Total undiscounted: ${cf1.sum():.4f}mm")
    rfr  = params["rfr_q"]
    disc = np.array([(1+rfr)**(-(q+1)) for q in range(len(cf1))])
    print(f"  PV at RFR:          ${(cf1 * disc).sum():.4f}mm")


def print_tranche_structure(label: str, tranche: dict):
    print(f"\n  ── {label} ──────────────────────────────────────")
    for cls, cfg in [("Class A", tranche["class_a"]),
                     ("Class B", tranche["class_b"])]:
        print(f"    {cls}: FV=${cfg['fv']:.3f}mm  "
              f"Coupon={cfg['coupon_annual']*100:.1f}% ann  "
              f"(${cfg['fv']*cfg['coupon_q']:.4f}mm/qtr)")


def print_waterfall_summary(wf: dict, label: str, params: dict):
    print(f"\n  {label} Waterfall (means across {len(wf['pv_a']):,} simulations):")
    print(f"    {'Tranche':<12} {'Mean PV':>12} {'Std PV':>12} {'Min PV':>12} {'Max PV':>12}")
    print(f"    {'─'*12} {'─'*12} {'─'*12} {'─'*12} {'─'*12}")
    for name, arr in [("Class A",  wf["pv_a"]),
                      ("Class B",  wf["pv_b"]),
                      ("Residual", wf["pv_res"])]:
        print(f"    {name:<12} {arr.mean():>12.4f} {arr.std():>12.4f} "
              f"{arr.min():>12.4f} {arr.max():>12.4f}")


def print_analytics(m: dict, label: str, params: dict):
    print(f"\n{'─'*66}")
    print(f"  {label.upper()} — FULL ANALYTICS")
    print(f"{'─'*66}")

    print(f"\n  PV ANALYSIS:")
    print(f"    {'Tranche':<14} {'Scheduled PV':>15} {'Mean Realized PV':>18} {'Difference':>12}")
    print(f"    {'─'*14} {'─'*15} {'─'*18} {'─'*12}")
    rows = [
        ("Class A",  m["sched_pv_a"], m["mean_pv_a"]),
        ("Class B",  m["sched_pv_b"], m["mean_pv_b"]),
    ]
    for name, sched, real in rows:
        diff = real - sched
        print(f"    {name:<14} {sched:>15.4f} {real:>18.4f} "
              f"{diff:>+12.4f}")
    print(f"    {'Residual':<14} {'N/A':>15} {m['mean_pv_res']:>18.4f}")
    print(f"    {'Pool Total':<14} {'N/A':>15} {m['mean_pv_pool']:>18.4f}")

    print(f"\n  DEFAULT INDICATORS (fraction of simulations impaired):")
    print(f"    Class A:  {m['di_a']*100:.4f}%")
    print(f"    Class B:  {m['di_b']*100:.4f}%")

    print(f"\n  IRR (annualised quarterly IRR):")
    print(f"    Class A:   {m['irr_a']*100:.4f}%")
    print(f"    Class B:   {m['irr_b']*100:.4f}%")
    print(f"    Residual:  {m['irr_res']*100:.4f}%")
    print(f"    RFR ann:   {params['rfr_q']*4*100:.4f}%")

    print(f"\n  ROE (realised PV vs scheduled PV spread):")
    print(f"    Class A:  {m['roe_a']*100:.4f}%")
    print(f"    Class B:  {m['roe_b']*100:.4f}%")

    print(f"\n  RISK DECOMPOSITION:")
    print(f"    Bond Market Value ($mm):             {m['bond_mv']:.4f}")
    print(f"    Pool Mean PV at RFR ($mm):           {m['mean_pv_pool']:.4f}")
    print(f"    PV Risk Charge ($mm):                {m['pv_risk_charge']:.4f}")
    print(f"    Residual PV Variance (Risk Units):   {m['total_risk_units']:.4f}")
    cost_of_risk = m["pv_risk_charge"] / max(m["total_risk_units"], 1e-9)
    print(f"    Cost of Risk:                        {cost_of_risk:.6f}")

    print(f"\n  COVARIANCE MATRIX (Class A, B, Residual):")
    cov = m["cov_matrix"]
    lbls = ["A", "B", "Res"]
    print(f"    {'':>8}", end="")
    for l in lbls: print(f"  {l:>12}", end="")
    print()
    for i, l in enumerate(lbls):
        print(f"    {l:>8}", end="")
        for j in range(3):
            print(f"  {cov[i,j]:>12.4f}", end="")
        print()


def print_comparison(m_s: dict, m_o: dict, params: dict):
    print(f"\n{'─'*66}")
    print("  PARTS D/E — SIMPLE vs OPTIMAL STRUCTURE COMPARISON")
    print(f"{'─'*66}")
    print(f"\n  {'Metric':<32} {'Simple':>16} {'Optimal':>16}")
    print(f"  {'─'*32} {'─'*16} {'─'*16}")
    rows = [
        ("Class A FV ($mm)",         f"${m_s['fv_a']:.2f}",    f"${m_o['fv_a']:.2f}"),
        ("Class B FV ($mm)",         f"${m_s['fv_b']:.2f}",    f"${m_o['fv_b']:.2f}"),
        ("Class A Mean PV ($mm)",    f"{m_s['mean_pv_a']:.4f}",  f"{m_o['mean_pv_a']:.4f}"),
        ("Class B Mean PV ($mm)",    f"{m_s['mean_pv_b']:.4f}",  f"{m_o['mean_pv_b']:.4f}"),
        ("Residual Mean PV ($mm)",   f"{m_s['mean_pv_res']:.4f}",f"{m_o['mean_pv_res']:.4f}"),
        ("Class A Default Rate",     f"{m_s['di_a']*100:.4f}%",  f"{m_o['di_a']*100:.4f}%"),
        ("Class B Default Rate",     f"{m_s['di_b']*100:.4f}%",  f"{m_o['di_b']*100:.4f}%"),
        ("Class A IRR (ann.)",       f"{m_s['irr_a']*100:.4f}%", f"{m_o['irr_a']*100:.4f}%"),
        ("Class B IRR (ann.)",       f"{m_s['irr_b']*100:.4f}%", f"{m_o['irr_b']*100:.4f}%"),
        ("Residual IRR (ann.)",      f"{m_s['irr_res']*100:.4f}%",f"{m_o['irr_res']*100:.4f}%"),
        ("Class A ROE",              f"{m_s['roe_a']*100:.4f}%", f"{m_o['roe_a']*100:.4f}%"),
        ("Class B ROE",              f"{m_s['roe_b']*100:.4f}%", f"{m_o['roe_b']*100:.4f}%"),
    ]
    for metric, vs, vo in rows:
        print(f"  {metric:<32} {vs:>16} {vo:>16}")


def print_key_findings(m_s: dict, m_o: dict, params: dict):
    print(f"""
{'='*72}
  KEY FINDINGS — STRUCTURED CREDIT ANALYSIS
{'='*72}

  🏛️  CDO STRUCTURE PURPOSE (Part E)
     The bank structured this CDO to maximize return while shifting risk.
     10 diversified bonds reduce idiosyncratic default correlation risk.
     Tranching creates two investor profiles:
       • Class A (Aa-rated): conservative, low yield, senior protection
       • Class B (Mezzanine): higher yield, higher default exposure
       • Residual: bank retains upside, absorbs first-loss position

  📊  SIMPLE vs OPTIMAL STRUCTURE
     Optimal structure raises Class A FV from $20mm to $58.58mm.
     This maximizes the senior-rated issuance, improving capital efficiency.
     The bank retains a smaller but better-collateralised residual.

  ⚖️  RISK-ADJUSTED RETURNS
     Class A IRR (Optimal):  {m_o['irr_a']*100:.4f}%  (RFR = {params['rfr_q']*4*100:.2f}%)
     Class B IRR (Optimal):  {m_o['irr_b']*100:.4f}%
     Residual IRR (Optimal): {m_o['irr_res']*100:.4f}%

  📉  DEFAULT PROTECTION
     Class A default indicator (optimal): {m_o['di_a']*100:.4f}%
     Class B default indicator (optimal): {m_o['di_b']*100:.4f}%
     Subordination buffer protects senior tranche from pool losses.

  🔗  CORRELATION EFFECT (ρ = 0.20)
     Positive correlation (ρ=0.20) increases joint default probability
     vs independent case, increasing tail risk for junior tranches.
     Gaussian copula with Cholesky decomposition models this dependency.

  💡  DIVERSIFICATION VALUE
     10 bonds reduce concentration risk.
     Pool survival rate ≈ {np.nan:.0f}%  per bond per quarter.
     Diversification allows Class A to maintain near-zero impairment probability.
""")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main(excel_path: str = EXCEL_FILE, n_sim: int = 10_000):
    banner()

    # ── 1. Load parameters ──────────────────────────────────
    print("\n⏳ Loading CDO parameters...")
    params = load_parameters(excel_path)
    print_bond_parameters(params)
    print_correlation_structure(params)

    # ── 2. Simulate correlated Z scores ─────────────────────
    print(f"\n⏳ Simulating {n_sim:,} correlated scenarios (Part A)...")
    z_raw, z_corr = simulate_correlated_z(params, n_sim=n_sim)
    bond_returns  = scale_to_bond_returns(z_corr, params)
    print(f"✅ Z simulation complete | Z_corr shape: {z_corr.shape}")
    print(f"   Sample correlation check (Bond 1-2): "
          f"{np.corrcoef(z_corr[:,0], z_corr[:,1])[0,1]:.4f}  "
          f"(target: {params['corr_matrix'][0,1]:.2f})")

    # ── 3. Simulate default times ────────────────────────────
    print(f"\n⏳ Simulating default times for all bonds (Parts B/C)...")
    default_q = simulate_default_dates(params, n_sim=n_sim)
    print_default_simulation(default_q, params, n_sim)

    # ── 4. Pool cash flows ───────────────────────────────────
    print(f"\n⏳ Computing pool cash flows for {n_sim:,} simulations...")
    pool_cfs = simulate_pool_cashflows_v2(params, default_q)
    print(f"✅ Pool CF matrix: {pool_cfs.shape}  "
          f"| Mean total CF = ${pool_cfs.sum(axis=1).mean():.4f}mm")
    print_single_case(pool_cfs, params)

    # ── 5. CDO Waterfall — Simple Structure ──────────────────
    print(f"\n⏳ Running CDO waterfall — Simple Structure (Part B)...")
    print_tranche_structure("Simple Structure", params["simple_tranche"])
    wf_simple = cdo_waterfall(pool_cfs, params["simple_tranche"], params)
    print_waterfall_summary(wf_simple, "Simple", params)

    # ── 6. CDO Waterfall — Optimal Structure ─────────────────
    print(f"\n⏳ Running CDO waterfall — Optimal Structure (Part D)...")
    print_tranche_structure("Optimal Structure", params["optimal_tranche"])
    wf_optimal = cdo_waterfall(pool_cfs, params["optimal_tranche"], params)
    print_waterfall_summary(wf_optimal, "Optimal", params)

    # ── 7. Analytics ─────────────────────────────────────────
    print("\n⏳ Computing tranche analytics (IRR, ROE, risk decomposition)...")
    m_simple  = compute_all_metrics(wf_simple,  params["simple_tranche"],
                                     params, pool_cfs, "Simple")
    m_optimal = compute_all_metrics(wf_optimal, params["optimal_tranche"],
                                     params, pool_cfs, "Optimal")

    print_analytics(m_simple,  "Simple Structure",  params)
    print_analytics(m_optimal, "Optimal Structure", params)
    print_comparison(m_simple, m_optimal, params)

    # ── 8. Summary table ─────────────────────────────────────
    print(f"\n{'─'*66}")
    print("  SUMMARY TABLE")
    print(f"{'─'*66}")
    df_sum = summary_table(m_simple, m_optimal, params)
    print(df_sum.T.to_string())

    # ── 9. Key findings ──────────────────────────────────────
    print_key_findings(m_simple, m_optimal, params)

    # ── 10. Generate chart ───────────────────────────────────
    print("⏳ Generating 12-panel research chart...")
    generate_all_charts(
        z_raw        = z_raw,
        z_corr       = z_corr,
        bond_returns = bond_returns,
        default_q    = default_q,
        pool_cfs     = pool_cfs,
        wf_simple    = wf_simple,
        wf_optimal   = wf_optimal,
        m_simple     = m_simple,
        m_optimal    = m_optimal,
        params       = params,
        output_path  = OUTPUT_CHART,
    )

    # ── Final summary ────────────────────────────────────────
    print(f"\n{'='*72}")
    print("  FINAL SUMMARY")
    print(f"{'='*72}")
    print(f"  Simulations: {n_sim:,}  | Bonds: {params['n_bonds']}  "
          f"| Quarters: {params['n_quarters']}  | ρ={params['corr_matrix'][0,1]:.2f}")
    print()
    for label, m in [("Simple",  m_simple), ("Optimal", m_optimal)]:
        print(f"  {label} (Class A FV=${m['fv_a']:.2f}mm, Class B FV=${m['fv_b']:.2f}mm):")
        print(f"    Class A   → IRR {m['irr_a']*100:.3f}%  ROE {m['roe_a']*100:.3f}%  "
              f"Default {m['di_a']*100:.3f}%")
        print(f"    Class B   → IRR {m['irr_b']*100:.3f}%  ROE {m['roe_b']*100:.3f}%  "
              f"Default {m['di_b']*100:.3f}%")
        print(f"    Residual  → IRR {m['irr_res']*100:.3f}%  "
              f"Mean PV ${m['mean_pv_res']:.2f}mm")
        print()
    print(f"  Chart: {OUTPUT_CHART}")
    print(f"{'='*72}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="CDO Structured Credit & Risk Analytics — NYU FRE"
    )
    parser.add_argument("--excel", default=EXCEL_FILE,
                        help="Path to Excel workbook (optional)")
    parser.add_argument("--sims",  type=int, default=10_000,
                        help="Number of Monte Carlo simulations (default: 10000)")
    args = parser.parse_args()
    main(excel_path=args.excel, n_sim=args.sims)