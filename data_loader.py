"""
data_loader.py
==============
Reads CDO bond parameters from the Excel workbook.

Extracts from 'for_simulation_purpose' sheet:
  - 10 bond means  (μᵢ — standardised log-return means ≈ 0)
  - 10 bond stdevs (σᵢ — standardised ≈ 1)
  - Correlation matrix (uniform ρ = 0.2 off-diagonal)
  - Cholesky decomposition L such that LLᵀ = Σ

All bond-level parameters are hardcoded from the Excel as fallback,
and overridden if the Excel file is present.

CDO STRUCTURE (from Part_b and Part_d):
  - 10 high-yield bonds, each Face Value = $10mm, Coupon = 6% annual
  - Quarterly coupons = 1.5% × FV = $0.15mm per bond
  - 20-quarter (5-year) horizon
  - POD (probability of default) = 1% per quarter
  - LGD (loss given default)     = 60%
  - Default modelled via exponential first-passage:
      Default quarter = Exponential(λ) where λ = POD/(1-POD)
  - Correlated defaults via Gaussian copula with Cholesky decomposition
  - Risk-free rate = 1% per quarter

TRANCHE STRUCTURE (two scenarios):
  Part_b (Simple):   Class A FV=$20mm (2%), Class B FV=$10mm (4%), Residual
  Part_d (Optimal):  Class A FV=$58.58mm (2%), Class B FV=$10mm (4%), Residual

Author: Athayya S Farahiyah & Syed Ahzam Tariq
NYU — Structured Credit & Risk Analytics
"""

import numpy as np
import openpyxl
from pathlib import Path

EXCEL_FILE = "Miniproject_3_-_Assignment_3_asf9890_sat10045.xlsx"

# ── Hardcoded parameters (fallback if Excel not found) ──────────
# From 'for_simulation_purpose' sheet, rows 6-7
BOND_MEANS = np.array([
     0.01027784,  -0.01070669,  -0.00399111,  -0.01274926,
    -0.00693491,  -0.01228682,   0.00430508,   0.00412999,
    -0.00174204,   0.01004140,
])
BOND_STDS = np.array([
    0.99396280,  1.00271252,  1.00562351,  0.98999941,
    0.99106632,  1.00577212,  1.00104473,  1.00598471,
    0.99650929,  0.99718224,
])

# Uniform correlation ρ = 0.2 (10×10)
CORRELATION  = 0.20
N_BONDS      = 10
CORR_MATRIX  = (1 - CORRELATION) * np.eye(N_BONDS) + CORRELATION * np.ones((N_BONDS, N_BONDS))

# CDO bond-level parameters
FACE_VALUE        = 10.0      # $mm per bond
COUPON_ANNUAL     = 0.06      # 6% annual
COUPON_QUARTERLY  = 0.015     # 1.5% quarterly
COUPON_PAYMENT    = FACE_VALUE * COUPON_QUARTERLY   # $0.15mm per quarter
N_QUARTERS        = 20        # 5-year horizon
POD               = 0.01      # probability of default per quarter
LGD               = 0.60      # loss given default
RFR_QUARTERLY     = 0.01      # risk-free rate per quarter
YTM_ANNUAL        = 0.09      # market YTM for bond pricing

# Tranche structures
SIMPLE_TRANCHE = {
    "class_a": {"fv": 20.0,  "coupon_annual": 0.02, "coupon_q": 0.005},
    "class_b": {"fv": 10.0,  "coupon_annual": 0.04, "coupon_q": 0.010},
}
OPTIMAL_TRANCHE = {
    "class_a": {"fv": 58.577, "coupon_annual": 0.02, "coupon_q": 0.005},
    "class_b": {"fv": 10.0,   "coupon_annual": 0.04, "coupon_q": 0.010},
}


def load_parameters(excel_path: str = EXCEL_FILE) -> dict:
    """
    Load bond parameters. Uses Excel if available, else hardcoded fallback.
    Returns a unified parameter dict consumed by all other modules.
    """
    path = Path(excel_path)
    means, stds = BOND_MEANS.copy(), BOND_STDS.copy()

    if path.exists():
        try:
            wb  = openpyxl.load_workbook(str(path), data_only=True)
            ws  = wb["for_simulation_purpose"]
            # Row 6 = means (cols 3-12), Row 7 = stds (cols 3-12)
            row6 = list(ws.iter_rows(min_row=6, max_row=6, values_only=True))[0]
            row7 = list(ws.iter_rows(min_row=7, max_row=7, values_only=True))[0]
            means = np.array([v for v in row6[2:12] if v is not None], dtype=float)
            stds  = np.array([v for v in row7[2:12] if v is not None], dtype=float)
            print(f"✅ Loaded bond parameters from Excel: {path.name}")
        except Exception as e:
            print(f"⚠️  Excel read error ({e}), using hardcoded parameters.")
    else:
        print(f"ℹ️  Excel not found — using hardcoded parameters (identical values).")

    # Cholesky of correlation matrix
    chol = np.linalg.cholesky(CORR_MATRIX)

    return {
        "means":           means,
        "stds":            stds,
        "corr_matrix":     CORR_MATRIX,
        "cholesky":        chol,
        "n_bonds":         N_BONDS,
        "face_value":      FACE_VALUE,
        "coupon_annual":   COUPON_ANNUAL,
        "coupon_quarterly":COUPON_QUARTERLY,
        "coupon_payment":  COUPON_PAYMENT,
        "n_quarters":      N_QUARTERS,
        "pod":             POD,
        "lgd":             LGD,
        "rfr_q":           RFR_QUARTERLY,
        "ytm_annual":      YTM_ANNUAL,
        "simple_tranche":  SIMPLE_TRANCHE,
        "optimal_tranche": OPTIMAL_TRANCHE,
    }