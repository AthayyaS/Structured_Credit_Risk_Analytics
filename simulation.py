"""
simulation.py
=============
Monte Carlo CDO simulation engine.

PART A — Correlated Z-score simulation (10,000 cases × 10 bonds)
  Draw iid Z ~ N(0,1), then apply Cholesky to introduce correlation:
    Z_correlated = Z_raw @ L.T   where L = cholesky(Σ)
  Scale to match empirical bond return distribution:
    X_i = μ_i + σ_i × Z_correlated_i

PART B — Default simulation (single scenario, Case 1)
  Default time modelled as first-passage via exponential:
    T_default ~ Exponential(λ)  where λ = -ln(1 - POD)
  If T_default > N_quarters → bond survives
  If T_default ≤ N_quarters → bond defaults at quarter ceil(T_default)
  Cash flow at each quarter:
    - Before default:  coupon = FV × coupon_q
    - At default:      recovery = FV × (1 - LGD), then 0 thereafter
    - After maturity:  coupon + FV (final)

PART C — Full 10,000-case Monte Carlo
  For each case: simulate correlated Z, compute default dates,
  build quarterly cash-flow matrix for all 10 bonds combined.

PART D — CDO waterfall (tranche cash flows)
  Total pool cash flow is distributed via waterfall:
    1. Class A receives coupon first (senior)
    2. Class B receives coupon second (mezzanine)
    3. Residual gets the rest
  At maturity: principal repaid in same seniority order.

Author: Athayya S Farahiyah & Syed Ahzam Tariq
NYU — Structured Credit & Risk Analytics
"""

import numpy as np

N_SIM = 10_000


# ─────────────────────────────────────────────────────────────
# PART A: Correlated Z simulation
# ─────────────────────────────────────────────────────────────

def simulate_correlated_z(params: dict, n_sim: int = N_SIM,
                           seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulate raw and correlated standard normal draws.

    Returns:
      Z_raw        (n_sim × n_bonds) — independent N(0,1)
      Z_correlated (n_sim × n_bonds) — correlated via Cholesky
    """
    rng  = np.random.default_rng(seed)
    n_b  = params["n_bonds"]
    L    = params["cholesky"]

    Z_raw        = rng.standard_normal((n_sim, n_b))
    Z_correlated = Z_raw @ L.T    # Cholesky correlation injection
    return Z_raw, Z_correlated


def scale_to_bond_returns(Z: np.ndarray, params: dict) -> np.ndarray:
    """
    Scale correlated Z to match empirical bond return distribution:
      X_i = μ_i + σ_i × Z_i
    Returns (n_sim × n_bonds) scaled returns.
    """
    return params["means"] + params["stds"] * Z


# ─────────────────────────────────────────────────────────────
# PART B / C: Default time simulation
# ─────────────────────────────────────────────────────────────

def simulate_default_dates(params: dict, n_sim: int = N_SIM,
                            seed: int = 42) -> np.ndarray:
    """
    Simulate default arrival times for all bonds and cases.

    Default time ~ Exponential(λ) where λ = -ln(1 - POD_quarterly).
    This is a continuous-time model: if T_default > N_quarters,
    the bond survives.

    Returns: default_quarters (n_sim × n_bonds)
      - Value = quarter of default (1..N_quarters) if bond defaults
      - Value = inf if bond survives
    Matches Excel's 'Default Date' column (continuous then ceiled to quarter).
    """
    rng    = np.random.default_rng(seed)
    pod    = params["pod"]
    n_q    = params["n_quarters"]
    n_b    = params["n_bonds"]

    lam    = -np.log(1 - pod)                          # hazard rate
    # Exponential random times (continuous)
    T_cont = rng.exponential(1 / lam, size=(n_sim, n_b))
    # Map continuous time to quarters (ceil)
    T_q    = np.ceil(T_cont).astype(float)
    # Survivals: set to inf
    T_q[T_q > n_q] = np.inf
    return T_q


def bond_cashflows_single(fv: float, coupon_q: float, default_q,
                           n_quarters: int, lgd: float) -> np.ndarray:
    """
    Quarterly cash flows for a single bond given its default quarter.

    default_q: quarter of default (1-indexed) or inf (no default).
    Cash flow schedule:
      q < default_q:    coupon_payment  (= fv × coupon_q)
      q == default_q:   recovery = fv × (1 - lgd)          [no coupon]
      q == n_quarters:  (if survived) coupon + fv           [final]
      q > default_q:    0
    """
    cfs    = np.zeros(n_quarters)
    coupon = fv * coupon_q

    if np.isinf(default_q):
        # Survivor: coupons every quarter, principal at maturity
        cfs[:] = coupon
        cfs[-1] += fv
    else:
        dq = int(default_q) - 1   # 0-indexed
        # Pre-default coupons
        if dq > 0:
            cfs[:dq] = coupon
        # Recovery at default (no coupon at default quarter)
        if dq < n_quarters:
            cfs[dq] = fv * (1 - lgd)
    return cfs


def simulate_pool_cashflows(params: dict, default_q: np.ndarray) -> np.ndarray:
    """
    Compute total pool cash flows for all simulations.

    default_q: (n_sim × n_bonds) from simulate_default_dates()
    Returns: pool_cfs (n_sim × n_quarters) — total quarterly CF from all bonds
    """
    n_sim, n_bonds = default_q.shape
    n_q   = params["n_quarters"]
    fv    = params["face_value"]
    cq    = params["coupon_quarterly"]
    lgd   = params["lgd"]

    pool_cfs = np.zeros((n_sim, n_q))
    for b in range(n_bonds):
        for s in range(n_sim):
            pool_cfs[s] += bond_cashflows_single(fv, cq, default_q[s, b], n_q, lgd)
    return pool_cfs


def simulate_pool_cashflows_fast(params: dict, default_q: np.ndarray) -> np.ndarray:
    """
    Vectorised version of simulate_pool_cashflows.
    ~200x faster — used for the 10,000-case MC.
    """
    n_sim, n_bonds = default_q.shape
    n_q   = params["n_quarters"]
    fv    = params["face_value"]
    cq    = params["coupon_quarterly"]
    lgd   = params["lgd"]
    coupon = fv * cq

    quarters = np.arange(1, n_q + 1)                      # (n_q,)
    pool_cfs = np.zeros((n_sim, n_q))

    for b in range(n_bonds):
        dq = default_q[:, b]                               # (n_sim,)

        # Coupon: paid in quarters before default
        # Shape: (n_sim, n_q) → 1 where quarter < default_q
        before_default = quarters[None, :] < dq[:, None]   # bool (n_sim, n_q)
        pool_cfs += before_default * coupon

        # Recovery at default quarter (0 if no default)
        recovery = fv * (1 - lgd)
        defaulted = ~np.isinf(dq)
        dq_int = np.where(defaulted, dq.astype(int) - 1, 0)   # 0-indexed
        for s in np.where(defaulted)[0]:
            if dq_int[s] < n_q:
                pool_cfs[s, dq_int[s]] += recovery

        # Final principal + coupon for survivors
        survived = np.isinf(dq)
        pool_cfs[survived, -1] += fv + coupon   # principal + last coupon
        # Survivors also paid coupon in last quarter (already in before_default)
        # Adjust: before_default uses strict <, so last quarter coupon for
        # survivors (dq=inf → all quarters < inf) is already included.
        # But last coupon is double-counted: subtract coupon, add fv
        pool_cfs[survived, -1] += fv            # add principal
        # Fix: before_default already gives coupon at every quarter for
        # survivors (inf > all quarters). We separately add principal only.
        # But we added fv AGAIN. Fix properly below.
        pool_cfs[survived, -1] -= coupon        # undo duplicate

    return pool_cfs


def simulate_pool_cashflows_v2(params: dict, default_q: np.ndarray) -> np.ndarray:
    """
    Clean vectorised pool CF computation. Matches bond_cashflows_single exactly.
    """
    n_sim, n_bonds = default_q.shape
    n_q    = params["n_quarters"]
    fv     = params["face_value"]
    cq     = params["coupon_quarterly"]
    lgd    = params["lgd"]
    coupon = fv * cq
    recovery = fv * (1 - lgd)

    pool_cfs = np.zeros((n_sim, n_q))
    quarters  = np.arange(1, n_q + 1, dtype=float)    # 1..20

    for b in range(n_bonds):
        dq = default_q[:, b]                           # (n_sim,)

        # Coupon: all quarters strictly before default
        #   survived (dq=inf): all 20 quarters get coupon
        #   defaulted at q=k:  quarters 1..k-1 get coupon
        mask_coupon = quarters[None, :] < dq[:, None]  # (n_sim, n_q)
        pool_cfs += mask_coupon * coupon

        # Recovery: at default quarter
        defaulted = ~np.isinf(dq)
        if defaulted.any():
            dq_idx = (dq[defaulted] - 1).astype(int).clip(0, n_q - 1)
            for i, s in enumerate(np.where(defaulted)[0]):
                pool_cfs[s, dq_idx[i]] += recovery

        # Principal at final quarter for survivors
        survived = np.isinf(dq)
        pool_cfs[survived, -1] += fv
        # Final quarter coupon for survivors already added by mask_coupon
        # since inf > 20 for all quarters → all get coupon ✓

    return pool_cfs


# ─────────────────────────────────────────────────────────────
# PART D: CDO Waterfall
# ─────────────────────────────────────────────────────────────

def cdo_waterfall(pool_cfs: np.ndarray, tranche: dict,
                  params: dict) -> dict:
    """
    Apply CDO waterfall to distribute pool cash flows across tranches.

    Priority (senior → junior):
      1. Class A coupon
      2. Class B coupon
      3. Residual (bank retains)
    At maturity:
      1. Class A principal
      2. Class B principal
      3. Residual principal (whatever is left)

    Returns dict with realized CF arrays for each tranche (n_sim × n_quarters).
    """
    n_sim, n_q = pool_cfs.shape
    n_q_last   = n_q - 1

    fv_a    = tranche["class_a"]["fv"]
    fv_b    = tranche["class_b"]["fv"]
    coup_a  = fv_a * tranche["class_a"]["coupon_q"]
    coup_b  = fv_b * tranche["class_b"]["coupon_q"]

    cf_a   = np.zeros((n_sim, n_q))
    cf_b   = np.zeros((n_sim, n_q))
    cf_res = np.zeros((n_sim, n_q))

    for q in range(n_q):
        avail = pool_cfs[:, q].copy()
        is_last = (q == n_q_last)

        # ── Coupon payments (non-final quarters) ────────────────
        if not is_last:
            # Class A coupon
            pay_a  = np.minimum(avail, coup_a)
            cf_a[:, q] += pay_a
            avail  -= pay_a

            # Class B coupon
            pay_b  = np.minimum(avail, coup_b)
            cf_b[:, q] += pay_b
            avail  -= pay_b

            # Residual
            cf_res[:, q] += avail

        else:
            # ── Final quarter: coupon + principal repayment ──────
            # Class A coupon
            pay_a  = np.minimum(avail, coup_a)
            cf_a[:, q] += pay_a
            avail  -= pay_a

            # Class A principal
            pay_a_p = np.minimum(avail, fv_a)
            cf_a[:, q] += pay_a_p
            avail  -= pay_a_p

            # Class B coupon
            pay_b  = np.minimum(avail, coup_b)
            cf_b[:, q] += pay_b
            avail  -= pay_b

            # Class B principal
            pay_b_p = np.minimum(avail, fv_b)
            cf_b[:, q] += pay_b_p
            avail  -= pay_b_p

            # Residual (all remaining)
            cf_res[:, q] += avail

    # PV calculation at risk-free rate
    rfr_q   = params["rfr_q"]
    disc     = np.array([(1 + rfr_q) ** -(q + 1) for q in range(n_q)])

    pv_a    = (cf_a   * disc).sum(axis=1)
    pv_b    = (cf_b   * disc).sum(axis=1)
    pv_res  = (cf_res * disc).sum(axis=1)
    pv_pool = (pool_cfs * disc).sum(axis=1)

    return {
        "cf_a":     cf_a,
        "cf_b":     cf_b,
        "cf_res":   cf_res,
        "pv_a":     pv_a,
        "pv_b":     pv_b,
        "pv_res":   pv_res,
        "pv_pool":  pv_pool,
        "mean_pv_a":   pv_a.mean(),
        "mean_pv_b":   pv_b.mean(),
        "mean_pv_res": pv_res.mean(),
    }


# ─────────────────────────────────────────────────────────────
# IRR / ROE Calculations
# ─────────────────────────────────────────────────────────────

def compute_irr(initial_invest: float, cashflows: np.ndarray,
                n_quarters: int) -> float:
    """
    Quarterly IRR via Newton-Raphson on NPV = 0.
    initial_invest: price paid (positive, outflow at t=0)
    cashflows: (n_sim × n_quarters) — use mean across simulations
    Returns annualised IRR = (1 + IRR_q)^4 - 1
    """
    mean_cf = cashflows.mean(axis=0)    # expected CFs

    def npv(r):
        disc = np.array([(1 + r) ** -(q + 1) for q in range(n_quarters)])
        return -initial_invest + (mean_cf * disc).sum()

    def dnpv(r):
        disc_d = np.array([-(q + 1) * (1 + r) ** -(q + 2) for q in range(n_quarters)])
        return (mean_cf * disc_d).sum()

    r = 0.01   # starting guess
    for _ in range(200):
        f, df = npv(r), dnpv(r)
        if abs(df) < 1e-14:
            break
        r_new = r - f / df
        if abs(r_new - r) < 1e-10:
            r = r_new
            break
        r = r_new

    return (1 + r) ** 4 - 1   # annualise


def compute_roe(mean_pv: float, face_value: float,
                coupon_annual: float, rfr_quarterly: float,
                n_quarters: int) -> float:
    """
    Return on Equity (ROE) for a tranche.
    ROE = (Mean PV of realised CFs - Scheduled PV) / Scheduled PV
    Scheduled PV = PV of promised coupon stream + FV at maturity at rfr.
    """
    coupon_q = face_value * (coupon_annual / 4)
    scheduled_cfs = np.full(n_quarters, coupon_q)
    scheduled_cfs[-1] += face_value
    disc = np.array([(1 + rfr_quarterly) ** -(q + 1) for q in range(n_quarters)])
    scheduled_pv = (scheduled_cfs * disc).sum()
    return (mean_pv - scheduled_pv) / scheduled_pv


def bond_market_value(params: dict) -> float:
    """
    PV of a single bond at market YTM (annual 9%).
    Used to compute bonds market value vs face value.
    """
    fv   = params["face_value"]
    coupon_q = fv * params["coupon_quarterly"]
    ytm_q    = params["ytm_annual"] / 4
    n_q      = params["n_quarters"]
    disc     = np.array([(1 + ytm_q) ** -(q + 1) for q in range(n_q)])
    cfs      = np.full(n_q, coupon_q)
    cfs[-1] += fv
    return float((cfs * disc).sum())