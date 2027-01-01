# diagnostics.py
# Vectorized atmospheric dynamics & thermodynamics helpers for BaroClinic global backends.
import numpy as np
import cv2

EARTH_RADIUS = 6371229.0   # m
OMEGA_EARTH = 7.2921e-5    # rad/s
GRAVITY = 9.80665          # m/s^2
R_DRY = 287.05             # J/(kg K)
CP_DRY = 1004.0            # J/(kg K)
L_VAP = 2.5e6              # J/kg
KAPPA = R_DRY / CP_DRY     # ~0.2857


def smooth_2d(arr, sigma=1.1):
    """Light Gaussian smoothing with cyclic longitude wrap and replicated poles."""
    clean = np.nan_to_num(arr, nan=0.0).astype(np.float32)
    if sigma <= 0:
        return clean
    pad = max(3, min(clean.shape[1] - 1, int(round(sigma * 3.0))))
    padded = np.pad(clean, ((0, 0), (pad, pad)), mode="wrap")
    ksize = pad * 2 + 1
    blurred = cv2.GaussianBlur(padded, (ksize, ksize), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
    return blurred[:, pad:-pad]


def grid_metrics(lats_deg, lons_deg):
    """
    Returns (dx, dy, f_coriolis) for a regular lat/lon grid (H, W).
    Handles descending latitudes (90 -> -90) so d/dy always points North.
    """
    lat_rad = np.deg2rad(lats_deg.astype(np.float64))
    dlat_rad = np.gradient(lat_rad)
    dlon_rad = np.deg2rad(np.abs(np.median(np.diff(lons_deg.astype(np.float64)))))

    cos_lat = np.maximum(0.08, np.cos(lat_rad))[:, None]
    dx = EARTH_RADIUS * cos_lat * dlon_rad
    dy = EARTH_RADIUS * dlat_rad[:, None]
    f = (2.0 * OMEGA_EARTH * np.sin(lat_rad))[:, None]
    return dx.astype(np.float32), dy.astype(np.float32), f.astype(np.float32)


def d_dx(arr, dx):
    return ((np.roll(arr, -1, axis=-1) - np.roll(arr, 1, axis=-1)) / (2.0 * dx)).astype(np.float32)


def d_dy(arr, dy):
    return (np.gradient(arr, axis=0) / dy).astype(np.float32)


def compute_relative_vorticity(u_ms, v_ms, lats, lons, smooth_sigma=0.8):
    dx, dy, _ = grid_metrics(lats, lons)
    u_s = smooth_2d(u_ms, sigma=smooth_sigma) if smooth_sigma > 0 else np.nan_to_num(u_ms, nan=0.0).astype(np.float32)
    v_s = smooth_2d(v_ms, sigma=smooth_sigma) if smooth_sigma > 0 else np.nan_to_num(v_ms, nan=0.0).astype(np.float32)
    zeta = d_dx(v_s, dx) - d_dy(u_s, dy)
    pole_taper = np.clip((89.5 - np.abs(lats)) / 1.5, 0.0, 1.0)[:, None].astype(np.float32)
    return (zeta * pole_taper).astype(np.float32)


def compute_specific_humidity_from_rh(rh_pct, t_k, level_hpa):
    """Computes specific humidity q (kg/kg) from RH (%) and T (K) at pressure level_hpa."""
    t_s = np.clip(np.nan_to_num(t_k, nan=273.15), 160.0, 340.0).astype(np.float32)
    rh = np.clip(np.nan_to_num(rh_pct, nan=0.0), 0.0, 120.0).astype(np.float32) / 100.0
    p_pa = float(level_hpa) * 100.0
    es_w = 611.21 * np.exp(17.502 * (t_s - 273.16) / np.maximum(1.0, t_s - 32.19))
    es_i = 611.21 * np.exp(22.587 * (t_s - 273.16) / np.maximum(1.0, t_s + 0.7))
    alpha = np.clip((t_s - 250.16) / 23.0, 0.0, 1.0) ** 2
    es = alpha * es_w + (1.0 - alpha) * es_i
    e = np.minimum(rh * es, 0.9 * p_pa)
    q = (0.622 * e) / np.maximum(100.0, p_pa - 0.378 * e)
    return np.clip(q, 0.0, 0.06).astype(np.float32)


def compute_pwat_from_levels(q_dict, levels_hpa, ps_pa=None, q_sfc=None):
    """Surface-pressure-aware trapezoidal PWAT integral in mm (kg/m^2)."""
    lvls = sorted([int(l) for l in levels_hpa], reverse=True)
    ref = q_dict[lvls[0]]
    ps = np.clip(np.nan_to_num(ps_pa, nan=101325.0), 40000.0, 108000.0).astype(np.float32) if ps_pa is not None else np.full_like(ref, 101325.0)
    pwat = np.zeros_like(ref, dtype=np.float32)

    for i in range(len(lvls) - 1):
        p0 = float(lvls[i]) * 100.0
        p1 = float(lvls[i + 1]) * 100.0
        q0 = np.maximum(0.0, np.nan_to_num(q_dict[lvls[i]], nan=0.0))
        q1 = np.maximum(0.0, np.nan_to_num(q_dict[lvls[i + 1]], nan=0.0))
        # Clamp bottom of layer to surface pressure
        p_bot = np.minimum(p0, ps)
        dp = np.maximum(0.0, p_bot - p1)
        if np.any(dp > 0):
            frac = np.where(p0 > p1, (p0 - p_bot) / max(1.0, p0 - p1), 0.0)
            q_bot = q0 + np.clip(frac, 0.0, 1.0) * (q1 - q0)
            if q_sfc is not None:
                use_sfc = (ps < p0) & (ps > p1)
                q_bot = np.where(use_sfc, np.maximum(0.0, np.nan_to_num(q_sfc, nan=0.0)), q_bot)
            pwat += 0.5 * (q_bot + q1) * dp

    return np.maximum(0.0, pwat / GRAVITY).astype(np.float32)


def compute_temp_advection_and_frontogenesis(t_k, u_ms, v_ms, lats, lons, smooth_sigma=1.5):
    dx, dy, _ = grid_metrics(lats, lons)
    t_s = smooth_2d(t_k, sigma=smooth_sigma)
    u_s = smooth_2d(u_ms, sigma=smooth_sigma)
    v_s = smooth_2d(v_ms, sigma=smooth_sigma)

    dT_dx = d_dx(t_s, dx)
    dT_dy = d_dy(t_s, dy)
    adv_c_hr = -(u_s * dT_dx + v_s * dT_dy) * 3600.0

    du_dx = d_dx(u_s, dx)
    du_dy = d_dy(u_s, dy)
    dv_dx = d_dx(v_s, dx)
    dv_dy = d_dy(v_s, dy)

    grad_mag = np.hypot(dT_dx, dT_dy)
    grad_safe = np.maximum(1e-7, grad_mag)

    num = (
        -dT_dx * (du_dx * dT_dx + dv_dx * dT_dy)
        -dT_dy * (du_dy * dT_dx + dv_dy * dT_dy)
    )
    fronto_si = np.where(grad_mag > 1e-6, num / grad_safe, 0.0)
    fronto = fronto_si * 1e5 * 10800.0
    return adv_c_hr.astype(np.float32), fronto.astype(np.float32)


def compute_q_vector(t_k, z_m2s2, level_hpa, lats, lons, smooth_sigma=2.0):
    dx, dy, f = grid_metrics(lats, lons)
    eq_taper = np.clip((np.abs(lats) - 5.0) / 5.0, 0.0, 1.0)[:, None].astype(np.float32)
    f_safe = np.where(np.abs(f) < 1.2e-5, np.where(f >= 0, 1.2e-5, -1.2e-5), f)

    t_s = smooth_2d(t_k, sigma=smooth_sigma)
    phi_s = smooth_2d(z_m2s2, sigma=smooth_sigma)

    u_g = -(1.0 / f_safe) * d_dy(phi_s, dy) * eq_taper
    v_g = (1.0 / f_safe) * d_dx(phi_s, dx) * eq_taper

    dT_dx = d_dx(t_s, dx)
    dT_dy = d_dy(t_s, dy)
    dug_dx = d_dx(u_g, dx)
    dug_dy = d_dy(u_g, dy)
    dvg_dx = d_dx(v_g, dx)
    dvg_dy = d_dy(v_g, dy)

    p_pa = float(level_hpa) * 100.0
    coef = -(R_DRY / p_pa)
    q1 = coef * (dug_dx * dT_dx + dvg_dx * dT_dy)
    q2 = coef * (dug_dy * dT_dx + dvg_dy * dT_dy)

    q_mag = np.hypot(q1, q2) * 1e13 * eq_taper
    q_div = (d_dx(q1, dx) + d_dy(q2, dy)) * 1e16 * eq_taper
    return q_mag.astype(np.float32), q_div.astype(np.float32)


def compute_ivt_or_layer_transport(q_dict, u_dict, v_dict, levels_hpa):
    lvls = sorted([int(l) for l in levels_hpa if int(l) in q_dict and int(l) in u_dict and int(l) in v_dict], reverse=True)
    if len(lvls) < 2:
        return None
    qu_int = np.zeros_like(q_dict[lvls[0]], dtype=np.float32)
    qv_int = np.zeros_like(q_dict[lvls[0]], dtype=np.float32)
    for i in range(len(lvls) - 1):
        p0, p1 = lvls[i], lvls[i + 1]
        dp_pa = float(p0 - p1) * 100.0
        qu_int += 0.5 * (q_dict[p0] * u_dict[p0] + q_dict[p1] * u_dict[p1]) * dp_pa
        qv_int += 0.5 * (q_dict[p0] * v_dict[p0] + q_dict[p1] * v_dict[p1]) * dp_pa
    return (np.hypot(qu_int, qv_int) / GRAVITY).astype(np.float32)


def compute_kuchera_slr(t_levels_dict):
    t_max = np.maximum.reduce([np.nan_to_num(arr, nan=273.15) for arr in t_levels_dict.values()])
    slr = np.where(
        t_max > 271.16,
        np.maximum(5.0, 12.0 + 2.0 * (271.16 - t_max)),
        np.minimum(30.0, 12.0 + (271.16 - t_max))
    )
    return slr.astype(np.float32)


def compute_saturated_theta_e(t_k, p_hpa):
    t_s = np.clip(np.nan_to_num(t_k, nan=273.15), 160.0, 340.0)
    p_pa = float(p_hpa) * 100.0
    theta = t_s * ((1000.0 / float(p_hpa)) ** KAPPA)
    es = 611.2 * np.exp((17.67 * (t_s - 273.15)) / np.maximum(1.0, t_s - 29.65))
    ws = np.clip(0.622 * es / np.maximum(100.0, p_pa - es), 0.0, 0.08)
    return (theta * np.exp((L_VAP * ws) / (CP_DRY * t_s))).astype(np.float32)


def compute_layer_sepv(t_bot, u_bot, v_bot, p_bot, t_top, u_top, v_top, p_top, lats, lons, smooth_sigma=1.5):
    dx, dy, f = grid_metrics(lats, lons)
    dp_pa = float(p_top - p_bot) * 100.0

    te_bot = smooth_2d(compute_saturated_theta_e(t_bot, p_bot), sigma=smooth_sigma)
    te_top = smooth_2d(compute_saturated_theta_e(t_top, p_top), sigma=smooth_sigma)
    te_mid = 0.5 * (te_bot + te_top)

    u_mid = smooth_2d(0.5 * (u_bot + u_top), sigma=smooth_sigma)
    v_mid = smooth_2d(0.5 * (v_bot + v_top), sigma=smooth_sigma)

    du_dp = (smooth_2d(u_top, smooth_sigma) - smooth_2d(u_bot, smooth_sigma)) / dp_pa
    dv_dp = (smooth_2d(v_top, smooth_sigma) - smooth_2d(v_bot, smooth_sigma)) / dp_pa
    dte_dp = (te_top - te_bot) / dp_pa
    dte_dx = d_dx(te_mid, dx)
    dte_dy = d_dy(te_mid, dy)

    zeta = d_dx(v_mid, dx) - d_dy(u_mid, dy)
    abs_vort = f + zeta

    sepv = -GRAVITY * (du_dp * dte_dy - dv_dp * dte_dx + abs_vort * dte_dp) * 1e6
    return np.clip(sepv, -20.0, 20.0).astype(np.float32)


def compute_2pvu_theta(t_dict, u_dict, v_dict, levels_hpa, lats, lons, target_pvu=2.0):
    dx, dy, f = grid_metrics(lats, lons)
    lvls = sorted([int(l) for l in levels_hpa if int(l) in t_dict and int(l) in u_dict and int(l) in v_dict], reverse=True)
    n_lvl = len(lvls)
    H, W = lats.shape[0], lons.shape[0]
    if n_lvl < 2:
        return np.full((H, W), 320.0, dtype=np.float32)

    p_pa = np.array([l * 100.0 for l in lvls], dtype=np.float32)
    u_3d = np.zeros((n_lvl, H, W), dtype=np.float32)
    v_3d = np.zeros((n_lvl, H, W), dtype=np.float32)
    theta_3d = np.zeros((n_lvl, H, W), dtype=np.float32)
    abs_vort_3d = np.zeros((n_lvl, H, W), dtype=np.float32)
    dtheta_dx_3d = np.zeros((n_lvl, H, W), dtype=np.float32)
    dtheta_dy_3d = np.zeros((n_lvl, H, W), dtype=np.float32)

    for i, l in enumerate(lvls):
        t_s = smooth_2d(t_dict[l], sigma=1.0)
        u_s = smooth_2d(u_dict[l], sigma=1.0)
        v_s = smooth_2d(v_dict[l], sigma=1.0)
        u_3d[i] = u_s
        v_3d[i] = v_s
        theta_3d[i] = t_s * ((1000.0 / float(l)) ** KAPPA)
        abs_vort_3d[i] = f + (d_dx(v_s, dx) - d_dy(u_s, dy))
        dtheta_dx_3d[i] = d_dx(theta_3d[i], dx)
        dtheta_dy_3d[i] = d_dy(theta_3d[i], dy)

    dtheta_dp = np.gradient(theta_3d, p_pa, axis=0)
    du_dp = np.gradient(u_3d, p_pa, axis=0)
    dv_dp = np.gradient(v_3d, p_pa, axis=0)

    pv_3d = np.abs(
        -GRAVITY * (du_dp * dtheta_dy_3d - dv_dp * dtheta_dx_3d + abs_vort_3d * dtheta_dp) * 1e6
    )

    out_theta = np.full((H, W), np.nan, dtype=np.float32)
    for i in range(n_lvl - 2, -1, -1):
        pv_hi, pv_lo = pv_3d[i + 1], pv_3d[i]
        th_hi, th_lo = theta_3d[i + 1], theta_3d[i]
        cross = np.isnan(out_theta) & (pv_hi >= target_pvu) & (pv_lo < target_pvu)
        if np.any(cross):
            frac = (pv_hi[cross] - target_pvu) / np.maximum(1e-4, pv_hi[cross] - pv_lo[cross])
            out_theta[cross] = th_hi[cross] + np.clip(frac, 0.0, 1.0) * (th_lo[cross] - th_hi[cross])

    out_theta = np.where(np.isnan(out_theta) & (pv_3d[0] >= target_pvu), theta_3d[0], out_theta)
    out_theta = np.where(np.isnan(out_theta), theta_3d[-1], out_theta)
    return np.clip(out_theta, 170.0, 550.0).astype(np.float32)
