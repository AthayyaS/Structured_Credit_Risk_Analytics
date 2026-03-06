"""
charts.py
=========
12-panel research visualisation for the CDO structured credit project.

Panels:
  Row 1: Bond universe overview
    1. Correlated Z distribution (heatmap of 10-bond correlation structure)
    2. Bond return distribution (histogram, bonds 1-10 overlaid)
    3. Default probability — time to default distribution

  Row 2: Cash flow analysis
    4. Scheduled vs Realized pool CFs (mean over 10,000 cases)
    5. Waterfall — Simple structure (quarterly CF by tranche, case 1)
    6. Waterfall — Optimal structure (quarterly CF by tranche, case 1)

  Row 3: Tranche PV distributions
    7. Class A PV distribution — Simple vs Optimal
    8. Class B PV distribution — Simple vs Optimal
    9. Residual PV distribution — Simple vs Optimal

  Row 4: Risk & performance metrics
    10. IRR comparison (simple vs optimal, per tranche)
    11. Covariance matrix heatmap (optimal structure)
    12. Monte Carlo convergence — running mean of Class A and Residual PVs

Author: Athayya S Farahiyah & Syed Ahzam Tariq
NYU — Structured Credit & Risk Analytics
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mtick
import warnings
warnings.filterwarnings("ignore")

# ── Colour palette ────────────────────────────────────────────
C_A     = "#1F4E9C"   # Class A  — navy
C_B     = "#D4500A"   # Class B  — burnt orange
C_RES   = "#2E7D32"   # Residual — forest green
C_POOL  = "#6A0DAD"   # Pool     — purple
C_SCHED = "#888888"   # Scheduled — grey
C_GRID  = "#E5E7EB"
C_BACK  = "#F9FAFB"


def _ax(ax, title="", xl="", yl="", grid=True):
    ax.set_facecolor("white")
    if title: ax.set_title(title, fontsize=9.5, fontweight="bold", pad=5)
    if xl:    ax.set_xlabel(xl, fontsize=8)
    if yl:    ax.set_ylabel(yl, fontsize=8)
    ax.tick_params(labelsize=7.5)
    if grid:  ax.grid(True, color=C_GRID, lw=0.5, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)


def _pct(x, _=None): return f"{x:.1f}%"


def generate_all_charts(z_raw, z_corr, bond_returns,
                        default_q, pool_cfs,
                        wf_simple, wf_optimal,
                        m_simple, m_optimal,
                        params, output_path="cdo_output.png"):

    n_q = params["n_quarters"]
    quarters = np.arange(1, n_q + 1)

    fig = plt.figure(figsize=(26, 34))
    fig.patch.set_facecolor(C_BACK)

    fig.suptitle(
        "Structured Credit & Risk Analytics  ·  CDO Tranche Pricing  ·  10 High-Yield Bonds\n"
        "NYU FRE  ·  Athayya S Farahiyah & Syed Ahzam Tariq  ·  10,000 Monte Carlo Simulations",
        fontsize=13, fontweight="bold", y=0.998
    )

    gs = gridspec.GridSpec(4, 3, hspace=0.50, wspace=0.38,
                           left=0.06, right=0.97, top=0.97, bottom=0.02)

    axes = [[fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(4)]
    for row in axes:
        for ax in row:
            ax.set_facecolor("white")

    # ── Panel 1: Bond correlation heatmap ────────────────────
    ax = axes[0][0]
    corr = params["corr_matrix"]
    im   = ax.imshow(corr, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_xticks(range(10)); ax.set_xticklabels([f"B{i+1}" for i in range(10)], fontsize=7)
    ax.set_yticks(range(10)); ax.set_yticklabels([f"B{i+1}" for i in range(10)], fontsize=7)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, f"{corr[i,j]:.1f}", ha="center", va="center",
                    fontsize=6.5, color="white" if corr[i,j] > 0.6 else "black")
    _ax(ax, "Bond Correlation Matrix (ρ = 0.2 off-diagonal)", grid=False)

    # ── Panel 2: Bond return distributions ───────────────────
    ax = axes[0][1]
    cmap_bonds = plt.cm.tab10(np.linspace(0, 1, 10))
    for b in range(10):
        ax.hist(bond_returns[:, b], bins=60, density=True, alpha=0.35,
                color=cmap_bonds[b], label=f"B{b+1}")
    ax.axvline(0, color="black", lw=1, linestyle="--", label="Zero")
    _ax(ax, "Simulated Bond Return Distributions (10,000 cases)",
        xl="Return (standardised)", yl="Density")
    ax.legend(fontsize=6, ncol=5, loc="upper right", framealpha=0.7)

    # ── Panel 3: Default time distribution ───────────────────
    ax = axes[0][2]
    default_times = default_q[~np.isinf(default_q)]
    if len(default_times) > 0:
        ax.hist(default_times, bins=np.arange(0.5, n_q + 1.5, 1),
                color=C_B, alpha=0.8, edgecolor="white", density=True)
    survived_pct = np.mean(np.isinf(default_q)) * 100
    ax.text(0.97, 0.95, f"Survival rate: {survived_pct:.1f}%",
            transform=ax.transAxes, ha="right", va="top", fontsize=8,
            bbox=dict(boxstyle="round", fc="white", alpha=0.85))
    _ax(ax, "Default Quarter Distribution (All Bonds, All Simulations)",
        xl="Quarter of Default", yl="Density")
    ax.set_xticks(range(1, n_q + 1, 2))

    # ── Panel 4: Mean pool CFs scheduled vs realized ─────────
    ax = axes[1][0]
    total_fv        = params["n_bonds"] * params["face_value"]
    coupon_q_total  = params["n_bonds"] * params["coupon_payment"]
    scheduled_cfs   = np.full(n_q, coupon_q_total)
    scheduled_cfs[-1] += total_fv
    realized_mean   = pool_cfs.mean(axis=0)

    ax.bar(quarters - 0.2, scheduled_cfs,  width=0.35, color=C_SCHED,
           alpha=0.7, label="Scheduled")
    ax.bar(quarters + 0.2, realized_mean,  width=0.35, color=C_POOL,
           alpha=0.8, label="Realized (mean)")
    _ax(ax, "Pool: Scheduled vs Mean Realized Cash Flows",
        xl="Quarter", yl="Cash Flow ($mm)")
    ax.legend(fontsize=8)
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x,_: f"${x:.1f}mm"))

    # ── Panel 5: Waterfall — Simple Structure (case 1 mean) ───
    ax = axes[1][1]
    cf_a_mean   = wf_simple["cf_a"].mean(axis=0)
    cf_b_mean   = wf_simple["cf_b"].mean(axis=0)
    cf_res_mean = wf_simple["cf_res"].mean(axis=0)
    ax.bar(quarters, cf_a_mean,   color=C_A,   alpha=0.85, label="Class A")
    ax.bar(quarters, cf_b_mean,   color=C_B,   alpha=0.85, bottom=cf_a_mean,
           label="Class B")
    ax.bar(quarters, cf_res_mean, color=C_RES, alpha=0.85,
           bottom=cf_a_mean + cf_b_mean, label="Residual")
    _ax(ax, "Waterfall — Simple CDO Structure (Mean CFs)",
        xl="Quarter", yl="Cash Flow ($mm)")
    ax.legend(fontsize=8, loc="upper left")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x,_: f"${x:.2f}mm"))

    # ── Panel 6: Waterfall — Optimal Structure ────────────────
    ax = axes[1][2]
    cf_a_opt   = wf_optimal["cf_a"].mean(axis=0)
    cf_b_opt   = wf_optimal["cf_b"].mean(axis=0)
    cf_res_opt = wf_optimal["cf_res"].mean(axis=0)
    ax.bar(quarters, cf_a_opt,   color=C_A,   alpha=0.85, label="Class A")
    ax.bar(quarters, cf_b_opt,   color=C_B,   alpha=0.85, bottom=cf_a_opt,
           label="Class B")
    ax.bar(quarters, cf_res_opt, color=C_RES, alpha=0.85,
           bottom=cf_a_opt + cf_b_opt, label="Residual")
    _ax(ax, "Waterfall — Optimal CDO Structure (Mean CFs)",
        xl="Quarter", yl="Cash Flow ($mm)")
    ax.legend(fontsize=8, loc="upper left")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x,_: f"${x:.2f}mm"))

    # ── Panel 7: Class A PV distribution ─────────────────────
    ax = axes[2][0]
    ax.hist(m_simple["pv_a_dist"],  bins=60, density=True,
            color=C_A, alpha=0.6, label="Simple (FV=$20mm)")
    ax.hist(m_optimal["pv_a_dist"], bins=60, density=True,
            color=C_POOL, alpha=0.6, label="Optimal (FV=$58.58mm)")
    ax.axvline(m_simple["sched_pv_a"],  color=C_A,    lw=1.5, linestyle="--")
    ax.axvline(m_optimal["sched_pv_a"], color=C_POOL, lw=1.5, linestyle="--")
    _ax(ax, "Class A PV Distribution (10,000 Simulations)",
        xl="PV ($mm)", yl="Density")
    ax.legend(fontsize=8)

    # ── Panel 8: Class B PV distribution ─────────────────────
    ax = axes[2][1]
    ax.hist(m_simple["pv_b_dist"],  bins=60, density=True,
            color=C_B, alpha=0.6, label="Simple")
    ax.hist(m_optimal["pv_b_dist"], bins=60, density=True,
            color=C_POOL, alpha=0.6, label="Optimal")
    ax.axvline(m_simple["sched_pv_b"],  color=C_B,    lw=1.5, linestyle="--",
               label="Scheduled PV")
    _ax(ax, "Class B PV Distribution (10,000 Simulations)",
        xl="PV ($mm)", yl="Density")
    ax.legend(fontsize=8)

    # ── Panel 9: Residual PV distribution ────────────────────
    ax = axes[2][2]
    ax.hist(m_simple["pv_res_dist"],  bins=80, density=True,
            color=C_RES, alpha=0.6, label="Simple")
    ax.hist(m_optimal["pv_res_dist"], bins=80, density=True,
            color="#8E44AD", alpha=0.6, label="Optimal")
    ax.axvline(m_simple["mean_pv_res"],  color=C_RES,   lw=1.5, linestyle="--")
    ax.axvline(m_optimal["mean_pv_res"], color="#8E44AD", lw=1.5, linestyle="--")
    _ax(ax, "Residual PV Distribution (Bank Equity Tranche)",
        xl="PV ($mm)", yl="Density")
    ax.legend(fontsize=8)

    # ── Panel 10: IRR comparison bar chart ───────────────────
    ax = axes[3][0]
    tranches = ["Class A", "Class B", "Residual"]
    irrs_s   = [m_simple["irr_a"],  m_simple["irr_b"],  m_simple["irr_res"]]
    irrs_o   = [m_optimal["irr_a"], m_optimal["irr_b"], m_optimal["irr_res"]]
    x        = np.arange(3)
    bars_s   = ax.bar(x - 0.2, [v*100 for v in irrs_s], width=0.35,
                       color=[C_A, C_B, C_RES], alpha=0.7, label="Simple")
    bars_o   = ax.bar(x + 0.2, [v*100 for v in irrs_o], width=0.35,
                       color=[C_A, C_B, C_RES], alpha=1.0, label="Optimal",
                       edgecolor="black", lw=0.8)
    ax.axhline(params["rfr_q"] * 4 * 100, color="black", lw=1.2,
               linestyle=":", label=f"RFR (ann.) = {params['rfr_q']*4*100:.1f}%")
    ax.set_xticks(x); ax.set_xticklabels(tranches)
    for bar in list(bars_s) + list(bars_o):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.1, f"{h:.2f}%",
                ha="center", va="bottom", fontsize=7)
    _ax(ax, "Annualised IRR by Tranche: Simple vs Optimal", yl="IRR (%)")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(_pct))
    ax.legend(fontsize=8)

    # ── Panel 11: Covariance matrix heatmap (optimal) ────────
    ax = axes[3][1]
    cov   = m_optimal["cov_matrix"]
    labels_cov = ["Class A", "Class B", "Residual"]
    vmax  = max(abs(cov.max()), abs(cov.min()))
    im2   = ax.imshow(cov, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    plt.colorbar(im2, ax=ax, shrink=0.8)
    ax.set_xticks([0,1,2]); ax.set_xticklabels(labels_cov, fontsize=8)
    ax.set_yticks([0,1,2]); ax.set_yticklabels(labels_cov, fontsize=8)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cov[i,j]:.3f}", ha="center", va="center",
                    fontsize=8, color="white" if abs(cov[i,j]) > vmax*0.5 else "black")
    _ax(ax, "Covariance Matrix of Tranche PVs (Optimal Structure)", grid=False)

    # ── Panel 12: Monte Carlo convergence ────────────────────
    ax = axes[3][2]
    n_pts = len(m_optimal["running_a"])
    x_arr = np.arange(1, n_pts + 1)
    ax.plot(x_arr, m_optimal["running_a"],   color=C_A,   lw=1.4, label="Class A PV")
    ax.plot(x_arr, m_optimal["running_res"], color=C_RES, lw=1.4, label="Residual PV")
    ax.axhline(m_optimal["mean_pv_a"],   color=C_A,   lw=0.8, linestyle="--", alpha=0.7)
    ax.axhline(m_optimal["mean_pv_res"], color=C_RES, lw=0.8, linestyle="--", alpha=0.7)
    _ax(ax, "Monte Carlo Convergence (Running Mean of Tranche PVs)",
        xl="Number of Simulations", yl="Running Mean PV ($mm)")
    ax.legend(fontsize=8)
    ax.set_xlim(1, n_pts)

    fig.text(0.5, 0.005,
             "Gaussian Copula · Cholesky Decomposition · ρ=0.20 · POD=1%/qtr · LGD=60% · "
             "5-Year Horizon (20 qtrs) · FV=$10mm/bond · RFR=1%/qtr",
             ha="center", fontsize=8, color="#6B7280")

    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=C_BACK)
    print(f"\n✅ Chart saved: {output_path}")