# processICON.py — DWD ICON Global (13 km) Live Hour-by-Hour Bucket Pipeline (DWD Open Data v1)
import os
import re
import sys
import json
import math
import time
import gzip
import shutil
import struct
import random
import datetime
import threading
import urllib.request
import urllib.parse
import concurrent.futures

import cv2
import numpy as np
import xarray as xr
import eccodes
import contourpy
from scipy.spatial import cKDTree
from huggingface_hub import HfApi, hf_hub_download

import diagnostics as diag

sys.stdout.reconfigure(line_buffering=True)

MODEL_NAME = "icon"
HF_BUCKET_ID = os.environ.get("HF_BUCKET_ID", "PhillyWeatherGuy/baroclinic-icon-data")
CLIM_HF_REPO = "PhillyWeatherGuy/baroclinic-climatology"
CLIM_CACHE_DIR = os.path.join("/tmp", "baroclinic_clim_cache")
GRID_CACHE_DIR = os.path.join("/tmp", "icon_grid_cache")
RAW_STAGE_DIR = os.path.join("/tmp", "icon_raw_stage")
CONFIG_FILE_PATH = os.path.join("config", "parametersICON.json")

# DWD Open Data v1 (Nov 30, 2026+ operational layout — uncompressed GRIB2)
DWD_ICON_V1_BASE = "https://opendata.dwd.de/weather/nwp/v1/m/icon"
ICON_GRID_MPIM_URL = "http://icon-downloads.mpimet.mpg.de/grids/public/edzw/icon_grid_0026_R03B07_G.nc"

# Native ~13 km regular lat/lon target grid (0.125 deg -> 2880 x 1441)
GRID_W = 2880
GRID_H = 1441
GRID_LATS = np.linspace(90.0, -90.0, GRID_H, dtype=np.float32)
GRID_LONS = np.linspace(-180.0, 180.0, GRID_W, endpoint=False, dtype=np.float32)

# ICON Global pressure levels in DWD v1 (lvt1/100/lv1/{hPa*100})
ICON_PL_LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]

CHUNK_SIZE = 10
DOWNLOAD_WORKERS = int(os.environ.get("DOWNLOAD_WORKERS", "10"))
GZIP_LEVEL = 6
CONTOUR_COORD_SCALE = 1000
CONTOUR_FORMAT = "CTV2"
INT16_MAX = 32767

POLL_INTERVAL_SEC = int(os.environ.get("ICON_POLL_INTERVAL_SEC", "20"))
INITIAL_WAIT_TIMEOUT_SEC = int(os.environ.get("ICON_INITIAL_WAIT_SEC", "2400"))
STALL_TIMEOUT_SEC = int(os.environ.get("ICON_STALL_TIMEOUT_SEC", "1200"))
GAP_SKIP_SEC = int(os.environ.get("ICON_GAP_SKIP_SEC", "600"))
RETENTION_DAYS = int(os.environ.get("ICON_RETENTION_DAYS", "3"))

_CLIM_LOCK = threading.Lock()
_ECCODES_LOCK = threading.Lock()
CLIMATOLOGY_CACHE = {}


def get_forecast_steps(run_hour):
    # 00z/12z: 3-hourly 0..180h (61 steps); 06z/18z: 3-hourly 0..120h (41 steps)
    max_h = 180 if str(run_hour).zfill(2) in ("00", "12") else 120
    return list(range(0, max_h + 1, 3))


def build_chunk_plan(steps):
    chunks = []
    for i in range(0, len(steps), CHUNK_SIZE):
        chunks.append(steps[i:i + CHUNK_SIZE])
    if len(chunks) >= 2 and len(chunks[-1]) <= 2:
        chunks[-2].extend(chunks[-1])
        chunks.pop()
    return chunks


def load_all_parameter_configs():
    with open(CONFIG_FILE_PATH, "r", encoding="utf-8") as f:
        return json.load(f).get("parameters", {})


def resolve_run_cycle(custom_run=None, custom_date=None):
    if custom_run and custom_date:
        return str(custom_run).zfill(2), str(custom_date)
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    hr = now_utc.hour
    # ICON Global starts posting ~T+2h40m (02:40, 08:40, 14:40, 20:40 UTC)
    if hr >= 20:
        return "18", now_utc.strftime("%Y%m%d")
    elif hr >= 14:
        return "12", now_utc.strftime("%Y%m%d")
    elif hr >= 8:
        return "06", now_utc.strftime("%Y%m%d")
    elif hr >= 2:
        return "00", now_utc.strftime("%Y%m%d")
    else:
        return "18", (now_utc - datetime.timedelta(days=1)).strftime("%Y%m%d")


def _dwd_run_token(target_date, chosen_run):
    return f"{target_date[:4]}-{target_date[4:6]}-{target_date[6:8]}T{str(chosen_run).zfill(2)}%3A00"


def _dwd_v1_url(var, target_date, chosen_run, step, level_hpa=None):
    rt = _dwd_run_token(target_date, chosen_run)
    st = f"PT{int(step):03d}H00M.grib2"
    if level_hpa is not None:
        return f"{DWD_ICON_V1_BASE}/p/{var}/lvt1/100/lv1/{int(level_hpa) * 100}/r/{rt}/s/{st}"
    return f"{DWD_ICON_V1_BASE}/p/{var}/r/{rt}/s/{st}"


def _read_grib_1d_from_url(url, tmp_path, timeout=45):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "BaroClinic-ICON/2.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_path, "wb") as out:
            shutil.copyfileobj(resp, out)
        with _ECCODES_LOCK:
            with open(tmp_path, "rb") as f:
                gid = eccodes.codes_grib_new_from_file(f)
                if gid is None:
                    return None
                try:
                    vals = eccodes.codes_get_array(gid, "values").astype(np.float32)
                    missing = eccodes.codes_get_double(gid, "missingValue")
                    vals[vals == missing] = np.nan
                finally:
                    eccodes.codes_release(gid)
        return vals
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


def get_icon_nn_indices(target_date, chosen_run):
    os.makedirs(GRID_CACHE_DIR, exist_ok=True)
    nn_path = os.path.join(GRID_CACHE_DIR, f"icon_0026_nn_{GRID_W}x{GRID_H}.npy")
    if os.path.exists(nn_path):
        print(f"📦 Loaded cached ICON Grid #26 lookup ({GRID_W}x{GRID_H})")
        return np.load(nn_path)

    clon, clat = None, None

    # Primary: DWD Open Data v1 CLAT/CLON (step 0, plain uncompressed GRIB2, ~6 MB each)
    print("🌍 Fetching ICON Grid #26 coordinates (CLAT/CLON) from DWD Open Data v1...")
    cand_runs = [(target_date, chosen_run)]
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    for back_h in (0, 6, 12, 18):
        dt = now_utc - datetime.timedelta(hours=back_h)
        c = (dt.strftime("%Y%m%d"), f"{(dt.hour // 6) * 6:02d}")
        if c not in cand_runs:
            cand_runs.append(c)

    for d_str, r_str in cand_runs:
        try:
            tmp_lat = os.path.join(GRID_CACHE_DIR, f"clat_{os.getpid()}.grib2")
            tmp_lon = os.path.join(GRID_CACHE_DIR, f"clon_{os.getpid()}.grib2")
            v_lat = _read_grib_1d_from_url(_dwd_v1_url("CLAT", d_str, r_str, 0), tmp_lat, timeout=60)
            v_lon = _read_grib_1d_from_url(_dwd_v1_url("CLON", d_str, r_str, 0), tmp_lon, timeout=60)
            if v_lat is not None and v_lon is not None and len(v_lat) == len(v_lon) and len(v_lat) > 100000:
                clat = v_lat.astype(np.float64)
                clon = v_lon.astype(np.float64)
                print(f"  ✅ Loaded CLAT/CLON ({len(clat):,} cells) from DWD v1 {d_str} {r_str}z")
                break
        except Exception as e:
            print(f"  ⚠️ DWD v1 {d_str} {r_str}z CLAT/CLON unavailable: {e}")

    # Fallback: MPI-M uncompressed NetCDF grid definition
    if clat is None or clon is None:
        nc_path = os.path.join(GRID_CACHE_DIR, "icon_grid_0026_R03B07_G.nc")
        if not os.path.exists(nc_path):
            print(f"🌍 Falling back to MPI-M uncompressed grid: {ICON_GRID_MPIM_URL}")
            req = urllib.request.Request(ICON_GRID_MPIM_URL, headers={"User-Agent": "BaroClinic-ICON/2.0"})
            with urllib.request.urlopen(req, timeout=300) as resp, open(nc_path, "wb") as out:
                shutil.copyfileobj(resp, out)
        with xr.open_dataset(nc_path) as ds:
            clon = ds["clon"].values.astype(np.float64)
            clat = ds["clat"].values.astype(np.float64)
        try:
            os.remove(nc_path)
        except Exception:
            pass

    if float(np.nanmax(np.abs(clat))) > 3.5:
        clat = np.deg2rad(clat)
        clon = np.deg2rad(clon)

    print(f"🧭 Building 3D-sphere KDTree for {len(clat):,} ICON cells -> {GRID_W}x{GRID_H}...")
    cos_c = np.cos(clat)
    src_xyz = np.column_stack((cos_c * np.cos(clon), cos_c * np.sin(clon), np.sin(clat)))
    tree = cKDTree(src_xyz)

    lat_rad = np.deg2rad(GRID_LATS.astype(np.float64))
    lon_rad = np.deg2rad(GRID_LONS.astype(np.float64))
    lon2d, lat2d = np.meshgrid(lon_rad, lat_rad)
    cos_t = np.cos(lat2d)
    tgt_xyz = np.column_stack(((cos_t * np.cos(lon2d)).ravel(), (cos_t * np.sin(lon2d)).ravel(), np.sin(lat2d).ravel()))
    _, idx = tree.query(tgt_xyz, workers=-1)
    nn_idx = idx.astype(np.int32).reshape(GRID_H, GRID_W)
    np.save(nn_path, nn_idx)
    print(f"  ✅ Saved cached ICON Grid #26 lookup ({nn_path})")
    return nn_idx


def list_available_icon_steps(target_date, chosen_run, need_pl=True):
    rt = _dwd_run_token(target_date, chosen_run)
    urls = [f"{DWD_ICON_V1_BASE}/p/T_2M/r/{rt}/s/"]
    if need_pl:
        urls.append(f"{DWD_ICON_V1_BASE}/p/T/lvt1/100/lv1/50000/r/{rt}/s/")

    step_sets = []
    for u in urls:
        try:
            req = urllib.request.Request(u, headers={"User-Agent": "BaroClinic-ICON/2.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                html = resp.read().decode("utf-8", errors="ignore")
            found = {int(m) for m in re.findall(r"PT(\d{3})H00M\.grib2", html)}
            if not found:
                return set()
            step_sets.append(found)
        except Exception:
            return set()
    return set.intersection(*step_sets) if step_sets else set()


# ---------------------------------------------------------------------------
# Atmospheric helpers (specific humidity from RH + kinematic continuity omega)
# ---------------------------------------------------------------------------
def _specific_humidity_from_rh(rh_pct, t_k, level_hpa):
    t_s = np.clip(np.nan_to_num(t_k, nan=273.15), 160.0, 340.0).astype(np.float32)
    rh = np.clip(np.nan_to_num(rh_pct, nan=0.0), 0.0, 100.0).astype(np.float32) / 100.0
    p_pa = float(level_hpa) * 100.0
    es_w = 611.21 * np.exp(17.502 * (t_s - 273.16) / np.maximum(1.0, t_s - 32.19))
    es_i = 611.21 * np.exp(22.587 * (t_s - 273.16) / np.maximum(1.0, t_s + 0.7))
    alpha = np.clip((t_s - 250.16) / 23.0, 0.0, 1.0) ** 2
    es = alpha * es_w + (1.0 - alpha) * es_i
    e = np.minimum(0.9 * p_pa, rh * es)
    q = (0.622 * e) / np.maximum(100.0, p_pa - 0.378 * e)
    return np.clip(q, 0.0, 0.06).astype(np.float32)


def _compute_kinematic_omega_pa_s(u_dict, v_dict, lats, lons):
    """
    O'Brien-adjusted hydrostatic mass-continuity vertical velocity omega (Pa/s)
    integrated from U/V across standard ICON pressure levels (50..1000 hPa).
    """
    lvls = sorted([int(l) for l in u_dict.keys() if int(l) in v_dict])  # ascending: 50 -> 1000 hPa
    if len(lvls) < 3:
        return {}
    dx, dy, _ = diag.grid_metrics(lats, lons)
    divs = []
    for l in lvls:
        u_s = diag.smooth_2d(u_dict[l], sigma=1.6)
        v_s = diag.smooth_2d(v_dict[l], sigma=1.6)
        div = diag.d_dx(u_s, dx) + diag.d_dy(v_s, dy)
        divs.append(div)

    p_pa = np.array([float(l) * 100.0 for l in lvls], dtype=np.float32)
    n = len(lvls)
    H, W = divs[0].shape
    om = np.zeros((n, H, W), dtype=np.float32)
    for i in range(1, n):
        dp = p_pa[i] - p_pa[i - 1]  # positive downward
        om[i] = om[i - 1] - 0.5 * (divs[i - 1] + divs[i]) * dp

    # O'Brien adjustment enforcing omega(p_top)=0 and omega(p_bot)=0
    p_top, p_bot = p_pa[0], p_pa[-1]
    span = max(1.0, p_bot - p_top)
    bot_err = om[-1].copy()
    for i in range(1, n):
        w_adj = (p_pa[i] - p_top) / span
        om[i] = om[i] - w_adj * bot_err

    return {lvls[i]: np.clip(om[i], -12.0, 12.0).astype(np.float32) for i in range(n)}


def _scale_pct(arr):
    a = np.nan_to_num(arr, nan=0.0).astype(np.float32)
    if float(np.nanpercentile(a, 99)) <= 1.5:
        a = a * 100.0
    return np.clip(a, 0.0, 100.0)


def compute_apparent_temperature_k(t_k, d_k, u_ms, v_ms):
    t_f = (t_k - 273.15) * 1.8 + 32.0
    d_c = d_k - 273.15
    t_c = t_k - 273.15
    e = 6.112 * np.exp((17.67 * d_c) / np.maximum(1e-4, d_c + 243.5))
    es = 6.112 * np.exp((17.67 * t_c) / np.maximum(1e-4, t_c + 243.5))
    rh = np.clip(100.0 * (e / np.maximum(1e-4, es)), 0.0, 100.0)
    wind_mph = np.hypot(u_ms, v_ms) * 2.236936
    app_f = t_f.copy()
    wc = (t_f <= 50.0) & (wind_mph >= 3.0)
    if np.any(wc):
        wp = np.power(np.maximum(0.1, wind_mph[wc]), 0.16)
        app_f[wc] = 35.74 + 0.6215 * t_f[wc] - 35.75 * wp + 0.4275 * t_f[wc] * wp
    hi = t_f >= 80.0
    if np.any(hi):
        tm, rm = t_f[hi], rh[hi]
        hval = (
            -42.379 + 2.04901523 * tm + 10.14333127 * rm - 0.22475541 * tm * rm
            - 0.00683783 * (tm ** 2) - 0.05481717 * (rm ** 2)
            + 0.00122874 * (tm ** 2) * rm + 0.00085282 * tm * (rm ** 2)
            - 0.00000199 * (tm ** 2) * (rm ** 2)
        )
        app_f[hi] = np.maximum(tm, hval)
    return ((app_f - 32.0) / 1.8 + 273.15).astype(np.float32)


def compute_relative_vorticity(u_ms, v_ms, lats, lons):
    dx, dy, _ = diag.grid_metrics(lats, lons)
    u_s = diag.smooth_2d(u_ms, sigma=0.7)
    v_s = diag.smooth_2d(v_ms, sigma=0.7)
    return (diag.d_dx(v_s, dx) - diag.d_dy(u_s, dy)).astype(np.float32)


def normalize_array(raw_arr, param_config):
    scaling = param_config.get("scaling", {})
    mode = scaling.get("mode", "linear")
    if mode == "piecewise" and "val_points" in scaling and "byte_points" in scaling:
        mult = scaling.get("unit_multiplier", 1.0)
        v = np.nan_to_num(raw_arr, nan=0.0) * mult
        return np.interp(v, scaling["val_points"], scaling["byte_points"]).astype(np.uint8)
    min_v = scaling.get("min_val", param_config.get("min_val", 0.0))
    max_v = scaling.get("max_val", param_config.get("max_val", 255.0))
    mult = scaling.get("unit_multiplier", 1.0)
    arr = np.array(raw_arr, dtype=np.float32, copy=True)
    if mult != 1.0:
        arr *= mult
    np.nan_to_num(arr, copy=False, nan=min_v)
    np.clip(arr, min_v, max_v, out=arr)
    arr -= min_v
    arr /= (max_v - min_v)
    arr *= 255.0
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# HF ERA5 Valid-Time Climatology
# ---------------------------------------------------------------------------
def _load_clim_month_npz(clim_key, month):
    ck = f"npz_{clim_key}_{month:02d}"
    with _CLIM_LOCK:
        if ck in CLIMATOLOGY_CACHE:
            return CLIMATOLOGY_CACHE[ck]
        os.makedirs(CLIM_CACHE_DIR, exist_ok=True)
        fname = f"era5_{clim_key}_clim_{month:02d}.npz"
        local_path = os.path.join(CLIM_CACHE_DIR, fname)
        if not os.path.exists(local_path):
            local_path = hf_hub_download(
                repo_id=CLIM_HF_REPO, filename=fname, repo_type="dataset", local_dir=CLIM_CACHE_DIR
            )
        with np.load(local_path) as zf:
            arr_data = zf["data"].astype(np.float32)
            if arr_data.ndim == 4 and arr_data.shape[0] <= 8 and arr_data.shape[1] >= 28:
                arr_data = np.transpose(arr_data, (1, 0, 2, 3))
            entry = {
                "data": arr_data,
                "doys": zf["doys"].astype(np.int32),
                "hours": zf["hours"].astype(np.int32),
            }
        CLIMATOLOGY_CACHE[ck] = entry
        return entry


def get_climatology_grid(clim_key, target_date, chosen_run, step, target_shape=(GRID_H, GRID_W)):
    init_dt = datetime.datetime(
        int(target_date[:4]), int(target_date[4:6]), int(target_date[6:8]),
        int(chosen_run), 0, tzinfo=datetime.timezone.utc
    )
    dt_utc = init_dt + datetime.timedelta(hours=int(step))
    leap_doy = datetime.date(2020, dt_utc.month, dt_utc.day).timetuple().tm_yday
    entry = _load_clim_month_npz(clim_key, dt_utc.month)
    data, doys, hours = entry["data"], entry["doys"], entry["hours"]
    dm = np.where(doys == leap_doy)[0]
    d_idx = int(dm[0]) if len(dm) > 0 else 0

    if data.ndim == 3:
        grid = data[d_idx]
    elif data.ndim == 4 and len(hours) <= 1:
        grid = data[d_idx, (dt_utc.hour // 6) % data.shape[1]]
    else:
        hr = dt_utc.hour
        h_idx = int(np.argmin(np.abs(hours - hr)))
        if hours[h_idx] == hr:
            grid = data[d_idx, h_idx]
        else:
            h0 = (hr // 6) * 6
            h1_dt = dt_utc + datetime.timedelta(hours=(h0 + 6 - hr))
            h0_idx = int(np.where(hours == h0)[0][0])
            g0 = data[d_idx, h0_idx]
            next_doy = datetime.date(2020, h1_dt.month, h1_dt.day).timetuple().tm_yday
            ne = _load_clim_month_npz(clim_key, h1_dt.month)
            ndm = np.where(ne["doys"] == next_doy)[0]
            nd_idx = int(ndm[0]) if len(ndm) > 0 else 0
            h1_idx = int(np.where(ne["hours"] == h1_dt.hour)[0][0])
            g1 = ne["data"][nd_idx, h1_idx]
            w = (hr - h0) / 6.0
            grid = (1.0 - w) * g0 + w * g1

    if grid.shape != target_shape:
        grid = cv2.resize(grid, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_LINEAR)
    return grid.astype(np.float32)


# ---------------------------------------------------------------------------
# Contours (CTV2)
# ---------------------------------------------------------------------------
def _pack_level(cont_gen, level):
    pts_list, off_list = cont_gen.lines(level)
    pts, off = pts_list[0], off_list[0]
    if pts is None or off is None or len(off) < 2:
        return None
    off = off.astype(np.intp)
    lens = np.diff(off)
    starts = off[:-1]
    x = np.minimum(pts[:, 0], 180.0)
    seam = (np.maximum.reduceat(x, starts) < -179.99) | (np.minimum.reduceat(x, starts) > 179.99)
    q = np.empty((len(pts), 2), dtype=np.int32)
    q[:, 0] = np.rint(x * CONTOUR_COORD_SCALE)
    q[:, 1] = np.rint(pts[:, 1] * CONTOUR_COORD_SCALE)
    keep_line = ~seam
    if not keep_line.all():
        q = q[np.repeat(keep_line, lens)]
        lens = lens[keep_line]
    if len(lens) == 0:
        return None
    n = len(q)
    is_start = np.zeros(n, dtype=bool)
    is_start[np.cumsum(lens) - lens] = True
    if n > 1:
        is_start[1:] |= (np.abs(np.diff(q, axis=0)) > INT16_MAX).any(axis=1)
    seg_starts = np.flatnonzero(is_start)
    seg_lens = np.diff(np.append(seg_starts, n))
    keep_seg = seg_lens >= 2
    if not keep_seg.all():
        q = q[np.repeat(keep_seg, seg_lens)]
        seg_lens = seg_lens[keep_seg]
        seg_starts = np.cumsum(seg_lens) - seg_lens
        if len(seg_lens) == 0:
            return None
        is_start = np.zeros(len(q), dtype=bool)
        is_start[seg_starts] = True
    deltas = np.diff(q, axis=0)
    inner = ~is_start[1:]
    return b"".join((
        struct.pack("<I", len(seg_lens)),
        seg_lens.astype("<u4").tobytes(),
        q[seg_starts, 0].astype("<i4").tobytes(),
        q[seg_starts, 1].astype("<i4").tobytes(),
        deltas[inner, 0].astype("<i2").tobytes(),
        deltas[inner, 1].astype("<i2").tobytes(),
    ))


def _level_style(level, contours_config):
    name, unit = str(level), None
    for c_def in contours_config:
        if c_def.get("dynamic") and c_def.get("unit") in {"dam", "mb", "hPa"}:
            unit = c_def.get("unit")
            name = str(int(level)) if float(level).is_integer() else str(level)
            break
    match = next((c for c in contours_config if c.get("dynamic") or c.get("target") == level), {})
    return {
        "name": name,
        "unit": unit or match.get("unit", ""),
        "color": match.get("color", "#000000"),
        "width": match.get("width", 1.6),
        "opacity": match.get("opacity", 0.9),
    }


def extract_contour_levels(raw_arr, contours_config=None, contour_settings=None):
    if not contours_config:
        return []
    try:
        cs = contour_settings or {}
        stride = max(1, int(cs.get("coarsen_stride", 2)))
        blur_kernel = tuple(cs.get("blur_kernel", (5, 5)))
        blur_sigma = float(cs.get("blur_sigma", 1.2))
        work = raw_arr.astype(np.float32)
        if stride > 1:
            work = cv2.resize(work, (max(1, work.shape[1] // stride), max(1, work.shape[0] // stride)), interpolation=cv2.INTER_AREA)
        fh, fw = work.shape
        sm = cv2.GaussianBlur(work, blur_kernel, blur_sigma)
        sm_cyc = np.hstack([np.flipud(sm), np.flipud(sm)[:, :1]])
        lons = np.linspace(-180.0, 180.0 + (360.0 / fw), fw + 1)
        lats = np.linspace(-90.0, 90.0, fh)
        cg = contourpy.contour_generator(x=lons, y=lats, z=sm_cyc, line_type=contourpy.LineType.ChunkCombinedOffset)

        explicit_levels = []
        for c_def in contours_config:
            if c_def.get("dynamic"):
                interval = float(c_def.get("interval", 6.0))
                vm = np.isfinite(work) & (work > 0)
                if not np.any(vm):
                    explicit_levels = []
                    break
                vals = work[vm]
                dmin, dmax = float(np.nanmin(vals)), float(np.nanmax(vals))
                if np.isfinite(dmin) and np.isfinite(dmax) and dmax > dmin:
                    if "start" in c_def:
                        ms = float(c_def["start"])
                        if dmax >= ms:
                            end = math.floor(dmax / interval) * interval + interval * 0.5
                            explicit_levels = [float(v) for v in np.arange(ms, end, interval) if v <= dmax]
                    else:
                        st = math.ceil(dmin / interval) * interval
                        en = math.floor(dmax / interval) * interval
                        explicit_levels = [float(v) for v in np.arange(st, en + interval * 0.5, interval)]
                break
            if "target" in c_def:
                explicit_levels.append(float(c_def["target"]))

        levels = []
        for tv in sorted(set(explicit_levels)):
            p = _pack_level(cg, tv)
            if p is not None:
                levels.append({"props": _level_style(tv, contours_config), "payload": p})
        return levels
    except Exception as e:
        print(f"  ⚠️ Contour error: {e}")
        return []


def pack_step(levels):
    return {"blob": b"".join(l["payload"] for l in levels), "props": [l["props"] for l in levels]}


def assemble_contour_file(steps_dict):
    parts = [CONTOUR_FORMAT.encode("ascii"), struct.pack("<I", len(steps_dict))]
    for step in sorted(steps_dict):
        e = steps_dict[step]
        parts.append(struct.pack("<III", int(step), len(e["props"]), len(e["blob"])))
        parts.append(e["blob"])
    return b"".join(parts)


# ---------------------------------------------------------------------------
# Field Dependency Collection & Per-Hour Deduplicated Downloads
# ---------------------------------------------------------------------------
_ICON_LAYER_LEVEL_DEFAULTS = {
    "ivt": [1000, 925, 850, 700, 600, 500, 400, 300],
    "mt_1000_700": [1000, 925, 850, 700],
    "mt_850_700": [850, 700],
    "mt_850_500": [850, 700, 600, 500],
    "mt_700_500": [700, 600, 500],
    "qdiv_700_500": [700, 600, 500],
    "qdiv_850_500": [850, 700, 600, 500],
    "qdiv_500_300": [500, 400, 300],
    "sepv_700_500": [700, 500],
    "sepv_850_700": [850, 700],
    "theta_2pvu": [500, 400, 300, 250, 200, 150, 100],
    "omega850_700": [850, 700],
    "omega700_500": [700, 500],
}


def _cfg_levels(cfg, pid):
    val = cfg.get("levelist")
    if val is None:
        val = cfg.get("levels")
    if val is None:
        val = cfg.get("level")
    if val is not None:
        return [int(x) for x in val] if isinstance(val, list) else [int(val)]
    if pid in _ICON_LAYER_LEVEL_DEFAULTS:
        return list(_ICON_LAYER_LEVEL_DEFAULTS[pid])
    return [int(n) for n in re.findall(r"\d+", pid)]


def _cfg_level(cfg, pid):
    lvls = _cfg_levels(cfg, pid)
    if not lvls:
        raise ValueError(f"Cannot determine pressure level for '{pid}'")
    return lvls[0]


def _cfg_clim_key(cfg, pid):
    return cfg.get("clim_key") or (pid[:-5] if pid.endswith("_anom") else pid)


def _cfg_derived(cfg, pid):
    d = cfg.get("derived")
    if d:
        return d
    if pid.startswith("kuchera"):
        return "kuchera_snow"
    if pid.startswith("sdepth"):
        return "snow_depth"
    if pid.startswith("fzra"):
        return "fzra"
    if pid == "ivt":
        return "ivt"
    if pid.startswith("mt_"):
        return "moisture_transport"
    if pid.startswith("qvec_"):
        return "q_vector"
    if pid.startswith("qdiv_"):
        return "q_div_layer"
    if pid.startswith("tadv_"):
        return "temp_adv_fronto"
    if pid.startswith("sepv_"):
        return "sepv_layer"
    if pid == "theta_2pvu":
        return "theta_2pvu"
    return None


def collect_needed_fields(param_configs, step):
    sfc = set()
    pl = set()  # (VAR, level_hpa)

    for pid, cfg in param_configs.items():
        derived = _cfg_derived(cfg, pid)
        if pid in ("2t", "2t_anom"):
            sfc.add("T_2M")
        elif pid == "2d":
            sfc.add("TD_2M")
        elif pid == "feels_like":
            sfc.update(("T_2M", "TD_2M", "U_10M", "V_10M"))
        elif pid == "cape":
            sfc.add("CAPE_ML")
        elif pid == "tcc":
            sfc.add("CLCT")
        elif pid == "lcc":
            sfc.add("CLCL")
        elif pid == "mcc":
            sfc.add("CLCM")
        elif pid == "hcc":
            sfc.add("CLCH")
        elif pid in ("pwat", "pwat_anom"):
            sfc.add("TQV")
        elif pid == "mslp_anom":
            sfc.add("PMSL")
        elif pid == "w10":
            sfc.update(("U_10M", "V_10M"))
        elif pid in ("gust10", "max_gust10"):
            if step > 0:
                sfc.add("VMAX_10M")
            else:
                sfc.update(("U_10M", "V_10M"))
        elif pid in ("tp", "tp_6h", "tp_24h", "tp_5d_anom", "tp_7d_anom"):
            if step > 0:
                sfc.add("TOT_PREC")
        elif pid == "prate":
            sfc.add("PMSL")
            sfc.add("T_2M")
            pl.add(("FI", 1000)); pl.add(("FI", 500))
            pl.add(("T", 850)); pl.add(("T", 700)); pl.add(("T", 500))
            if step > 0:
                sfc.update(("TOT_PREC", "SNOW_GSP", "SNOW_CON"))
        elif pid in ("asnow", "asnow_6h", "asnow_24h", "asnow_48h"):
            if step > 0:
                sfc.update(("SNOW_GSP", "SNOW_CON"))
        elif derived == "kuchera_snow":
            if step > 0:
                sfc.update(("SNOW_GSP", "SNOW_CON"))
            for l in (1000, 925, 850, 700, 600, 500):
                pl.add(("T", l))
        elif derived == "snow_depth":
            sfc.add("H_SNOW")
        elif derived == "fzra":
            if step > 0:
                sfc.update(("RAIN_GSP", "RAIN_CON", "T_2M"))
                for l in (850, 700, 500):
                    pl.add(("T", l))
        elif pid == "pva":
            pl.add(("U", 500)); pl.add(("V", 500)); pl.add(("FI", 500))
        elif pid in ("vo850", "vo700"):
            l = _cfg_level(cfg, pid)
            pl.add(("U", l)); pl.add(("V", l))
        elif pid == "z500" or (pid.startswith("z") and pid.endswith("_anom")):
            pl.add(("FI", _cfg_level(cfg, pid)))
        elif pid.startswith("t") and not pid.startswith(("tp", "tadv", "tcc", "theta")):
            l = _cfg_level(cfg, pid)
            pl.add(("T", l))
        elif pid.startswith("rh"):
            pl.add(("RELHUM", _cfg_level(cfg, pid)))
        elif pid.startswith("w") and pid != "w10":
            l = _cfg_level(cfg, pid)
            pl.add(("U", l)); pl.add(("V", l))
            if cfg.get("contour_source") or cfg.get("contours"):
                pl.add(("FI", l))
        elif pid == "lr700_500_anom":
            for l in (700, 500):
                pl.add(("T", l)); pl.add(("FI", l))
        elif pid.startswith("omega"):
            for l in ICON_PL_LEVELS:
                pl.add(("U", l)); pl.add(("V", l))
        elif derived in ("ivt", "moisture_transport"):
            for l in _cfg_levels(cfg, pid):
                pl.add(("RELHUM", int(l))); pl.add(("T", int(l)))
                pl.add(("U", int(l))); pl.add(("V", int(l)))
        elif derived in ("q_vector", "q_div_layer"):
            for l in _cfg_levels(cfg, pid):
                pl.add(("T", int(l))); pl.add(("FI", int(l)))
        elif derived in ("temp_adv_fronto", "sepv_layer", "theta_2pvu"):
            for l in _cfg_levels(cfg, pid):
                pl.add(("T", int(l))); pl.add(("U", int(l))); pl.add(("V", int(l)))

    return sorted(sfc), sorted(pl)


def download_hour_fields(target_date, chosen_run, step, sfc_vars, pl_specs, nn_idx):
    os.makedirs(RAW_STAGE_DIR, exist_ok=True)
    jobs = [("sfc", v, None, _dwd_v1_url(v, target_date, chosen_run, step)) for v in sfc_vars]
    jobs += [("pl", v, l, _dwd_v1_url(v, target_date, chosen_run, step, level_hpa=l)) for (v, l) in pl_specs]

    def _run(job):
        kind, var, lvl, url = job
        tok = var if kind == "sfc" else f"{var}_{lvl}"
        tmp = os.path.join(RAW_STAGE_DIR, f"ic_{os.getpid()}_{step:03d}_{tok}.grib2")
        for attempt in range(4):
            try:
                vals_1d = _read_grib_1d_from_url(url, tmp, timeout=45)
                if vals_1d is not None:
                    return kind, var, lvl, vals_1d[nn_idx].astype(np.float32)
            except Exception as e:
                if attempt == 3:
                    print(f"  ⚠️ DWD v1 download failed F{step:03d} {tok}: {e}")
                time.sleep(min(10.0, 1.5 * (attempt + 1)))
        return kind, var, lvl, None

    sfc_out = {}
    pl_out = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as ex:
        for kind, var, lvl, grid in ex.map(_run, jobs):
            if grid is not None:
                if kind == "sfc":
                    sfc_out[var] = grid
                else:
                    pl_out.setdefault(var, {})[lvl] = grid
    return sfc_out, pl_out


def is_sequential_param(pid, cfg):
    if pid in ("tp", "tp_6h", "tp_24h", "tp_5d_anom", "tp_7d_anom", "prate"):
        return True
    if pid in ("asnow", "asnow_6h", "asnow_24h", "asnow_48h"):
        return True
    if cfg.get("is_max_accum") or _cfg_derived(cfg, pid) in ("kuchera_snow", "snow_depth", "fzra"):
        return True
    return False


# ---------------------------------------------------------------------------
# Per-Step Computation
# ---------------------------------------------------------------------------
def compute_independent_params(param_configs, step, sfc, pl, target_date, chosen_run):
    frames = {}
    contours = {}
    q_cache = {}

    def get_q(lvl):
        if lvl not in q_cache and lvl in pl.get("RELHUM", {}) and lvl in pl.get("T", {}):
            q_cache[lvl] = _specific_humidity_from_rh(_scale_pct(pl["RELHUM"][lvl]), pl["T"][lvl], lvl)
        return q_cache.get(lvl)

    omega_cache = None
    if any(pid.startswith("omega") for pid in param_configs):
        omega_cache = _compute_kinematic_omega_pa_s(pl.get("U", {}), pl.get("V", {}), GRID_LATS, GRID_LONS)

    for pid, cfg in param_configs.items():
        if is_sequential_param(pid, cfg):
            continue
        derived = _cfg_derived(cfg, pid)
        arr = None
        c_levels = []

        try:
            if pid == "2t":
                arr = sfc.get("T_2M")
                if arr is not None and cfg.get("contours"):
                    c_levels = extract_contour_levels(arr, cfg["contours"], cfg.get("contours_settings"))
            elif pid == "2t_anom" and "T_2M" in sfc:
                arr = sfc["T_2M"] - get_climatology_grid("2t", target_date, chosen_run, step)
            elif pid == "2d":
                arr = sfc.get("TD_2M")
            elif pid == "feels_like" and all(k in sfc for k in ("T_2M", "TD_2M", "U_10M", "V_10M")):
                arr = compute_apparent_temperature_k(sfc["T_2M"], sfc["TD_2M"], sfc["U_10M"], sfc["V_10M"])
            elif pid == "cape" and "CAPE_ML" in sfc:
                arr = np.maximum(0.0, np.nan_to_num(sfc["CAPE_ML"], nan=0.0))
            elif pid == "tcc" and "CLCT" in sfc:
                arr = _scale_pct(sfc["CLCT"]) / float(cfg.get("scaling", {}).get("unit_multiplier", 1.0))
            elif pid == "lcc" and "CLCL" in sfc:
                arr = _scale_pct(sfc["CLCL"]) / float(cfg.get("scaling", {}).get("unit_multiplier", 1.0))
            elif pid == "mcc" and "CLCM" in sfc:
                arr = _scale_pct(sfc["CLCM"]) / float(cfg.get("scaling", {}).get("unit_multiplier", 1.0))
            elif pid == "hcc" and "CLCH" in sfc:
                arr = _scale_pct(sfc["CLCH"]) / float(cfg.get("scaling", {}).get("unit_multiplier", 1.0))
            elif pid == "pwat" and "TQV" in sfc:
                arr = np.maximum(0.0, sfc["TQV"])
            elif pid == "pwat_anom" and "TQV" in sfc:
                clim = get_climatology_grid("pwat", target_date, chosen_run, step)
                arr = (np.maximum(0.0, sfc["TQV"]) - clim) * 0.0393701
            elif pid == "mslp_anom" and "PMSL" in sfc:
                arr = (sfc["PMSL"] / 100.0) - get_climatology_grid("mslp", target_date, chosen_run, step)
            elif pid == "w10" and "U_10M" in sfc and "V_10M" in sfc:
                arr = np.hypot(sfc["U_10M"], sfc["V_10M"])
            elif pid == "gust10":
                if "VMAX_10M" in sfc:
                    arr = np.maximum(0.0, sfc["VMAX_10M"])
                elif "U_10M" in sfc and "V_10M" in sfc:
                    arr = np.hypot(sfc["U_10M"], sfc["V_10M"])
            elif pid == "pva" and 500 in pl.get("U", {}) and 500 in pl.get("V", {}):
                arr = compute_relative_vorticity(pl["U"][500], pl["V"][500], GRID_LATS, GRID_LONS)
                if 500 in pl.get("FI", {}) and cfg.get("contours"):
                    c_levels = extract_contour_levels(pl["FI"][500] / 98.0665, cfg["contours"], cfg.get("contours_settings"))
            elif pid in ("vo850", "vo700"):
                l = _cfg_level(cfg, pid)
                if l in pl.get("U", {}) and l in pl.get("V", {}):
                    arr = compute_relative_vorticity(pl["U"][l], pl["V"][l], GRID_LATS, GRID_LONS)
            elif pid == "z500" and 500 in pl.get("FI", {}):
                arr = pl["FI"][500] / 98.0665
            elif pid.startswith("z") and pid.endswith("_anom"):
                l = _cfg_level(cfg, pid)
                if l in pl.get("FI", {}):
                    arr = (pl["FI"][l] / 9.80665) - get_climatology_grid(_cfg_clim_key(cfg, pid), target_date, chosen_run, step)
            elif pid.startswith("t") and pid.endswith("_anom") and not pid.startswith("tp"):
                l = _cfg_level(cfg, pid)
                if l in pl.get("T", {}):
                    arr = pl["T"][l] - get_climatology_grid(_cfg_clim_key(cfg, pid), target_date, chosen_run, step)
            elif pid.startswith("t") and not pid.startswith(("tp", "tadv", "tcc", "theta")):
                l = _cfg_level(cfg, pid)
                arr = pl.get("T", {}).get(l)
            elif pid.startswith("rh"):
                l = _cfg_level(cfg, pid)
                if l in pl.get("RELHUM", {}):
                    arr = _scale_pct(pl["RELHUM"][l])
            elif pid.startswith("w") and pid.endswith("_anom"):
                l = _cfg_level(cfg, pid)
                if l in pl.get("U", {}) and l in pl.get("V", {}):
                    spd = np.hypot(pl["U"][l], pl["V"][l])
                    arr = (spd - get_climatology_grid(_cfg_clim_key(cfg, pid), target_date, chosen_run, step)) * 1.943844
            elif pid.startswith("w") and pid != "w10":
                l = _cfg_level(cfg, pid)
                if l in pl.get("U", {}) and l in pl.get("V", {}):
                    arr = np.hypot(pl["U"][l], pl["V"][l])
                    if (cfg.get("contour_source") or cfg.get("contours")) and l in pl.get("FI", {}) and cfg.get("contours"):
                        c_levels = extract_contour_levels(pl["FI"][l] / 98.0665, cfg["contours"], cfg.get("contours_settings"))
            elif pid == "lr700_500_anom":
                if all(l in pl.get("T", {}) and l in pl.get("FI", {}) for l in (700, 500)):
                    dz_km = np.maximum(0.5, (pl["FI"][500] - pl["FI"][700]) / 9806.65)
                    lr = -(pl["T"][500] - pl["T"][700]) / dz_km
                    arr = lr - get_climatology_grid("lr700_500", target_date, chosen_run, step)
            elif pid.startswith("omega") and omega_cache:
                lvls = _cfg_levels(cfg, pid)
                if len(lvls) == 1:
                    arr = omega_cache.get(lvls[0])
                elif len(lvls) > 1:
                    parts = [omega_cache[l] for l in lvls if l in omega_cache]
                    if len(parts) == len(lvls):
                        arr = np.mean(np.stack(parts, axis=0), axis=0)
            elif derived in ("ivt", "moisture_transport"):
                lvls = _cfg_levels(cfg, pid)
                q_d = {l: get_q(l) for l in lvls}
                if all(q_d[l] is not None and l in pl.get("U", {}) and l in pl.get("V", {}) for l in lvls):
                    arr = diag.compute_ivt_or_layer_transport(q_d, pl["U"], pl["V"], lvls, as_mean_gkg_ms=False)
            elif derived == "q_vector":
                l = _cfg_level(cfg, pid)
                if l in pl.get("T", {}) and l in pl.get("FI", {}):
                    arr, _ = diag.compute_q_vector(pl["T"][l], pl["FI"][l], l, GRID_LATS, GRID_LONS)
            elif derived == "q_div_layer":
                lvls = _cfg_levels(cfg, pid)
                if all(l in pl.get("T", {}) and l in pl.get("FI", {}) for l in lvls):
                    divs = [diag.compute_q_vector(pl["T"][l], pl["FI"][l], l, GRID_LATS, GRID_LONS)[1] for l in lvls]
                    arr = np.mean(np.stack(divs, axis=0), axis=0)
            elif derived == "temp_adv_fronto":
                l = _cfg_level(cfg, pid)
                if all(l in pl.get(k, {}) for k in ("T", "U", "V")):
                    arr, fronto = diag.compute_temp_advection_and_frontogenesis(
                        pl["T"][l], pl["U"][l], pl["V"][l], GRID_LATS, GRID_LONS
                    )
                    if cfg.get("contours"):
                        c_levels = extract_contour_levels(fronto, cfg["contours"], cfg.get("contours_settings"))
            elif derived == "sepv_layer":
                _lv = _cfg_levels(cfg, pid)
                pb, pt = max(_lv), min(_lv)
                if all(l in pl.get(k, {}) for k in ("T", "U", "V") for l in (pb, pt)):
                    arr = diag.compute_layer_sepv(
                        pl["T"][pb], pl["U"][pb], pl["V"][pb], pb,
                        pl["T"][pt], pl["U"][pt], pl["V"][pt], pt,
                        GRID_LATS, GRID_LONS,
                    )
            elif derived == "theta_2pvu":
                lvls = _cfg_levels(cfg, pid)
                if all(l in pl.get(k, {}) for k in ("T", "U", "V") for l in lvls):
                    arr = diag.compute_2pvu_theta(pl["T"], pl["U"], pl["V"], lvls, GRID_LATS, GRID_LONS)

            if arr is not None:
                frames[pid] = normalize_array(arr, cfg)
                if c_levels:
                    contours[pid] = pack_step(c_levels)
        except Exception as e:
            print(f"  ⚠️ [{pid}] F{step:03d} compute error: {e}")

    return frames, contours


def _save_seq_raw(step, sfc, pl, param_configs):
    os.makedirs(RAW_STAGE_DIR, exist_ok=True)
    saved = {}
    def put(name, arr):
        if arr is None:
            return
        p = os.path.join(RAW_STAGE_DIR, f"seq_{os.getpid()}_{step:03d}_{name}.npy")
        np.save(p, arr.astype(np.float32))
        saved[name] = p

    if "TOT_PREC" in sfc:
        put("tp_mm", np.maximum(0.0, np.nan_to_num(sfc["TOT_PREC"], nan=0.0)))
    if "SNOW_GSP" in sfc or "SNOW_CON" in sfc:
        sg = np.maximum(0.0, np.nan_to_num(sfc.get("SNOW_GSP", 0.0), nan=0.0))
        sc = np.maximum(0.0, np.nan_to_num(sfc.get("SNOW_CON", 0.0), nan=0.0))
        put("snow_mm", sg + sc)
    if "RAIN_GSP" in sfc or "RAIN_CON" in sfc:
        rg = np.maximum(0.0, np.nan_to_num(sfc.get("RAIN_GSP", 0.0), nan=0.0))
        rc = np.maximum(0.0, np.nan_to_num(sfc.get("RAIN_CON", 0.0), nan=0.0))
        put("rain_mm", rg + rc)
    if "H_SNOW" in sfc:
        put("hsnow_in", np.maximum(0.0, np.nan_to_num(sfc["H_SNOW"], nan=0.0)) * 39.3701)
    if "VMAX_10M" in sfc:
        put("gust_ms", np.maximum(0.0, np.nan_to_num(sfc["VMAX_10M"], nan=0.0)))
    elif "U_10M" in sfc and "V_10M" in sfc and step == 0:
        put("gust_ms", np.hypot(sfc["U_10M"], sfc["V_10M"]))
    if "T_2M" in sfc:
        put("t2m", sfc["T_2M"])
    if any(_cfg_derived(cfg, pid) == "kuchera_snow" for pid, cfg in param_configs.items()):
        td = {l: pl["T"][l] for l in (1000, 925, 850, 700, 600, 500) if l in pl.get("T", {})}
        if td:
            put("slr", diag.compute_kuchera_slr(td))
    if any(pid == "prate" or _cfg_derived(cfg, pid) == "fzra" for pid, cfg in param_configs.items()):
        t_al = [pl["T"][l] for l in (850, 700, 500) if l in pl.get("T", {})]
        if t_al:
            put("t_aloft_max", np.maximum.reduce(t_al))
    return saved


def _extract_prate_contours(sfc, pl, cfg):
    c_levels = []
    if "PMSL" in sfc:
        for cs in cfg.get("contour_sources", []):
            if cs.get("id") == "mslp":
                c_levels.extend(extract_contour_levels(sfc["PMSL"] / 100.0, cs["contours"], cs.get("contours_settings")))
    if 500 in pl.get("FI", {}) and 1000 in pl.get("FI", {}):
        thick_dam = (pl["FI"][500] - pl["FI"][1000]) / 98.0665
        for cs in cfg.get("contour_sources", []):
            if cs.get("id") == "thickness_1000_500":
                c_levels.extend(extract_contour_levels(thick_dam, cs["contours"], cs.get("contours_settings")))
    return pack_step(c_levels) if c_levels else None


def advance_sequential_frontier(
    seq_state, step, prev_step, raw_paths, param_configs,
    ready_frames, ready_ptype, target_date, chosen_run
):
    def load_raw(name):
        p = raw_paths.get(name)
        return np.load(p) if (p and os.path.exists(p)) else None

    dt_h = max(1, step - prev_step) if prev_step is not None else 3
    zero = np.zeros((GRID_H, GRID_W), dtype=np.float32)

    # 1. Total precip (cumulative mm from F000)
    tp_mm = load_raw("tp_mm")
    if step == 0:
        tp_mm = zero.copy()
    if tp_mm is not None:
        prev_tp = seq_state.get("prev_tp_mm")
        inc_tp = np.maximum(0.0, tp_mm - prev_tp) if prev_tp is not None else zero.copy()
        seq_state["prev_tp_mm"] = tp_mm
        seq_state.setdefault("tp_hist", {})[step] = tp_mm
        for pid in ("tp", "tp_6h", "tp_24h", "tp_5d_anom", "tp_7d_anom"):
            if pid not in param_configs:
                continue
            cfg = param_configs[pid]
            ih = cfg.get("interval_hours")
            if ih:
                hist = seq_state["tp_hist"]
                cands = [st for st in hist if st <= step - ih]
                if cands:
                    anchor = max(cands)
                    diff_mm = np.maximum(0.0, tp_mm - hist[anchor])
                    actual_span = max(1, step - anchor)
                else:
                    diff_mm = tp_mm
                    actual_span = max(1, step)
                if cfg.get("anom_kind") == "precip_window":
                    clim_mm = get_climatology_grid(_cfg_clim_key(cfg, pid), target_date, chosen_run, step)
                    if actual_span < ih:
                        clim_mm = clim_mm * (actual_span / float(ih))
                    ready_frames[pid][step] = normalize_array((diff_mm - clim_mm) * 0.0393701, cfg)
                else:
                    m = float(cfg.get("scaling", {}).get("unit_multiplier", 0.0393701))
                    ready_frames[pid][step] = normalize_array(diff_mm / 1000.0 if m > 1.0 else diff_mm, cfg)
            else:
                m = float(cfg.get("scaling", {}).get("unit_multiplier", 0.0393701))
                ready_frames[pid][step] = normalize_array(tp_mm / 1000.0 if m > 1.0 else tp_mm, cfg)
        # Keep up to 174h of tp_hist (covers 7d window)
        for old_s in [s for s in list(seq_state["tp_hist"]) if s < step - 174]:
            del seq_state["tp_hist"][old_s]

        # 2. Prate + ptype
        if "prate" in param_configs:
            rate_in_hr = (inc_tp / float(dt_h)) * 0.0393701
            pm = float(param_configs["prate"].get("scaling", {}).get("unit_multiplier", 1.0))
            ready_frames["prate"][step] = normalize_array(rate_in_hr / pm if pm > 0 else rate_in_hr, param_configs["prate"])
            snow_mm_cur = load_raw("snow_mm")
            prev_sn_p = seq_state.get("prev_sn_for_prate")
            inc_sn_p = np.maximum(0.0, snow_mm_cur - prev_sn_p) if (snow_mm_cur is not None and prev_sn_p is not None) else zero
            if snow_mm_cur is not None:
                seq_state["prev_sn_for_prate"] = snow_mm_cur
            elif step == 0:
                seq_state["prev_sn_for_prate"] = zero.copy()
            t2m = load_raw("t2m")
            t_al = load_raw("t_aloft_max")
            pt = np.zeros((GRID_H, GRID_W), dtype=np.uint8)
            wet = rate_in_hr > 0.002
            if t2m is not None:
                snow_m = wet & ((inc_sn_p > 0.5 * np.maximum(inc_tp, 1e-6)) | ((t2m <= 273.65) & ((t_al is None) | (t_al <= 273.15))))
                frzr_m = wet & (~snow_m) & (t2m <= 273.15) & (t_al is not None) & (t_al > 273.15)
                rain_m = wet & (~snow_m) & (~frzr_m)
                pt[rain_m] = 1
                pt[frzr_m] = 3
                pt[snow_m] = 5
            ready_ptype["prate"][step] = pt

    # 3. Snowfall (10:1 SWE mm) & Kuchera
    snow_mm = zero.copy() if step == 0 else load_raw("snow_mm")
    if snow_mm is not None:
        prev_sn = seq_state.get("prev_snow_mm")
        inc_sn = np.maximum(0.0, snow_mm - prev_sn) if prev_sn is not None else zero.copy()
        seq_state["prev_snow_mm"] = snow_mm
        seq_state.setdefault("snow_hist", {})[step] = snow_mm

        for pid in ("asnow", "asnow_6h", "asnow_24h", "asnow_48h"):
            if pid not in param_configs:
                continue
            cfg = param_configs[pid]
            ih = cfg.get("interval_hours")
            if ih:
                hist = seq_state["snow_hist"]
                cands = [st for st in hist if st <= step - ih]
                val = np.maximum(0.0, snow_mm - hist[max(cands)]) if cands else snow_mm
            else:
                val = snow_mm
            sm = float(cfg.get("scaling", {}).get("unit_multiplier", 0.393701))
            ready_frames[pid][step] = normalize_array(val / 1000.0 if sm > 10.0 else val, cfg)
        for old_s in [s for s in list(seq_state["snow_hist"]) if s < step - 54]:
            del seq_state["snow_hist"][old_s]

        if any(param_configs[p].get("derived") == "kuchera_snow" for p in param_configs):
            slr = load_raw("slr")
            if slr is None:
                slr = np.full((GRID_H, GRID_W), 10.0, dtype=np.float32)
            k_run = seq_state.get("kuchera_run")
            k_run = zero.copy() if k_run is None else (k_run + (inc_sn * 0.0393701) * slr)
            seq_state["kuchera_run"] = k_run
            seq_state.setdefault("kuchera_hist", {})[step] = k_run.copy()
            for pid, cfg in param_configs.items():
                if _cfg_derived(cfg, pid) != "kuchera_snow":
                    continue
                ih = cfg.get("interval_hours")
                if ih:
                    hist = seq_state["kuchera_hist"]
                    cands = [st for st in hist if st <= step - ih]
                    val = np.maximum(0.0, k_run - hist[max(cands)]) if cands else k_run
                else:
                    val = k_run
                ready_frames[pid][step] = normalize_array(val, cfg)
            for old_s in [s for s in list(seq_state["kuchera_hist"]) if s < step - 54]:
                del seq_state["kuchera_hist"][old_s]

    # 4. Snow depth change (H_SNOW inches)
    hsnow_in = load_raw("hsnow_in")
    if hsnow_in is not None and any(param_configs[p].get("derived") == "snow_depth" for p in param_configs):
        if "sd_base0" not in seq_state:
            seq_state["sd_base0"] = hsnow_in.copy()
        seq_state.setdefault("sd_hist", {})[step] = hsnow_in
        for pid, cfg in param_configs.items():
            if _cfg_derived(cfg, pid) != "snow_depth":
                continue
            ih = cfg.get("interval_hours")
            if ih:
                hist = seq_state["sd_hist"]
                cands = [st for st in hist if st <= step - ih]
                base = hist[max(cands)] if cands else seq_state["sd_base0"]
            else:
                base = seq_state["sd_base0"]
            ready_frames[pid][step] = normalize_array(np.maximum(0.0, hsnow_in - base), cfg)
        for old_s in [s for s in list(seq_state["sd_hist"]) if s < step - 54]:
            del seq_state["sd_hist"][old_s]

    # 5. Freezing rain (RAIN_GSP+RAIN_CON masked by T2M <= 273.15 K & warm nose > 273.15 K)
    rain_mm = zero.copy() if step == 0 else load_raw("rain_mm")
    if rain_mm is not None and any(param_configs[p].get("derived") == "fzra" for p in param_configs):
        prev_rn = seq_state.get("prev_rain_mm")
        inc_rn = np.maximum(0.0, rain_mm - prev_rn) if prev_rn is not None else zero.copy()
        seq_state["prev_rain_mm"] = rain_mm
        t2m = load_raw("t2m")
        t_al = load_raw("t_aloft_max")
        mask = ((t2m <= 273.15) & (t_al > 273.15)).astype(np.float32) if (t2m is not None and t_al is not None) else zero
        f_run = seq_state.get("fzra_run")
        f_run = zero.copy() if f_run is None else (f_run + (inc_rn * 0.0393701) * mask)
        seq_state["fzra_run"] = f_run
        seq_state.setdefault("fzra_hist", {})[step] = f_run.copy()
        for pid, cfg in param_configs.items():
            if _cfg_derived(cfg, pid) != "fzra":
                continue
            ih = cfg.get("interval_hours")
            if ih:
                hist = seq_state["fzra_hist"]
                cands = [st for st in hist if st <= step - ih]
                val = np.maximum(0.0, f_run - hist[max(cands)]) if cands else f_run
            else:
                val = f_run
            ready_frames[pid][step] = normalize_array(val, cfg)
        for old_s in [s for s in list(seq_state["fzra_hist"]) if s < step - 54]:
            del seq_state["fzra_hist"][old_s]

    # 6. Running max gust
    gust_ms = load_raw("gust_ms")
    if gust_ms is not None and "max_gust10" in param_configs:
        rmax = seq_state.get("gust_rmax")
        rmax = gust_ms.copy() if rmax is None else np.maximum(rmax, gust_ms)
        seq_state["gust_rmax"] = rmax
        ready_frames["max_gust10"][step] = normalize_array(rmax, param_configs["max_gust10"])

    for p in raw_paths.values():
        if os.path.exists(p):
            try:
                os.remove(p)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Hugging Face Storage Bucket Upload & 3-Day Pruner
# ---------------------------------------------------------------------------
def _get_hf_api():
    token = os.environ.get("HF_TOKEN")
    if not token:
        return None
    api = HfApi(token=token)
    try:
        api.create_bucket(bucket_id=HF_BUCKET_ID, private=False, exist_ok=True)
    except Exception:
        pass
    return api


def upload_staging_to_bucket(staging_dir, label):
    api = _get_hf_api()
    if api is None:
        print(f"⚠️ HF_TOKEN not set; skipping bucket upload ({label})")
        return

    all_files = sorted(f for f in os.listdir(staging_dir) if os.path.isfile(os.path.join(staging_dir, f)))
    binaries = [(os.path.join(staging_dir, f), f) for f in all_files if not f.endswith(".json") and os.path.getsize(os.path.join(staging_dir, f)) >= 100]
    jsons = [(os.path.join(staging_dir, f), f) for f in all_files if f.endswith(".json") and os.path.getsize(os.path.join(staging_dir, f)) >= 50]

    for phase_name, batch in (("binaries", binaries), ("manifests", jsons)):
        if not batch:
            continue
        for attempt in range(6):
            try:
                api.batch_bucket_files(bucket_id=HF_BUCKET_ID, add=batch)
                break
            except Exception as e:
                if attempt == 5:
                    raise
                wait_s = min(30.0, 2.0 * (2 ** attempt) + random.uniform(0.3, 1.5))
                print(f"  ⚠️ Bucket upload retry {attempt + 1}/6 ({label} {phase_name}): {e} — sleeping {wait_s:.1f}s")
                time.sleep(wait_s)
    print(f"  ✅ Bucket upload complete: {label} ({len(binaries)} bin, {len(jsons)} json)")


def prune_old_bucket_runs(days_to_keep=RETENTION_DAYS):
    api = _get_hf_api()
    if api is None:
        return
    cutoff_dt = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days_to_keep)
    cutoff_int = int(cutoff_dt.strftime("%Y%m%d"))
    print(f"\n🧹 Pruning bucket {HF_BUCKET_ID} runs older than {days_to_keep} days (< {cutoff_int})...")
    try:
        items = api.list_bucket_tree(bucket_id=HF_BUCKET_ID, recursive=True)
        to_delete = []
        for it in items:
            path = getattr(it, "path", None) or (it.get("path") if isinstance(it, dict) else str(it))
            m = re.search(r"_(\d{8})_", path)
            if m and int(m.group(1)) < cutoff_int:
                to_delete.append(path)
        if to_delete:
            for i in range(0, len(to_delete), 500):
                api.batch_bucket_files(bucket_id=HF_BUCKET_ID, delete=to_delete[i:i + 500])
            print(f"  🗑️ Deleted {len(to_delete)} expired files from bucket.")
        else:
            print("  ✨ No expired bucket files found.")
    except Exception as e:
        print(f"  ⚠️ Bucket prune warning: {e}")


# ---------------------------------------------------------------------------
# Chunk Seal & Publish
# ---------------------------------------------------------------------------
def seal_and_publish_chunk(
    chunk_idx, chunk_steps, param_configs, ready_frames, ready_ptype, ready_contours,
    published_chunks, target_date, chosen_run, batch_label
):
    staging_dir = os.path.join("/tmp", f"icon_stage_{os.getpid()}_c{chunk_idx}")
    if os.path.exists(staging_dir):
        shutil.rmtree(staging_dir, ignore_errors=True)
    os.makedirs(staging_dir, exist_ok=True)
    init_iso = f"{target_date[:4]}-{target_date[4:6]}-{target_date[6:8]}T{chosen_run}:00:00Z"

    try:
        gz_tasks = []
        for pid, cfg in param_configs.items():
            patterns = cfg["filename_patterns"]
            steps_ok = [s for s in chunk_steps if s in ready_frames[pid]]
            if not steps_ok:
                continue
            vol_arr = np.stack([ready_frames[pid].pop(s) for s in steps_ok], axis=0).astype(np.uint8)
            vol_name = patterns["volume"].format(model=MODEL_NAME, param=pid, date=target_date, run=chosen_run, chunk_idx=chunk_idx)
            gz_tasks.append((os.path.join(staging_dir, vol_name), vol_arr.tobytes()))

            cm = {"file": vol_name, "forecast_steps": steps_ok, "frame_count": len(steps_ok)}
            if pid in ready_ptype and all(s in ready_ptype[pid] for s in steps_ok):
                pt_arr = np.stack([ready_ptype[pid].pop(s) for s in steps_ok], axis=0).astype(np.uint8)
                pt_name = vol_name.replace("_volume_", "_ptype_volume_")
                gz_tasks.append((os.path.join(staging_dir, pt_name), pt_arr.tobytes()))
                cm["ptype_file"] = pt_name

            published_chunks.setdefault(pid, []).append(cm)
            total_frames = sum(c["frame_count"] for c in published_chunks[pid])

            manifest = {
                "model": MODEL_NAME,
                "parameter": pid,
                "name": cfg.get("name", pid),
                "unit": cfg.get("unit", ""),
                "scaling": cfg.get("scaling", {}),
                "run": f"{chosen_run}z",
                "date": target_date,
                "init_time": init_iso,
                "type": "volume_chunked",
                "total_frames": total_frames,
                "frame_width": GRID_W,
                "frame_height": GRID_H,
                "temp_min_k": cfg.get("min_val", cfg.get("scaling", {}).get("min_val", 0.0)),
                "temp_max_k": cfg.get("max_val", cfg.get("scaling", {}).get("max_val", 255.0)),
                "chunks": published_chunks[pid],
                "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat() + "Z",
            }
            run_m = patterns["run_manifest"].format(model=MODEL_NAME, param=pid, date=target_date, run=chosen_run.lower())
            lat_m = patterns["latest_manifest"].format(model=MODEL_NAME, param=pid)
            for mf in (run_m, lat_m):
                with open(os.path.join(staging_dir, mf), "w") as f:
                    json.dump(manifest, f, indent=2)

            if ready_contours.get(pid) and "run_contours" in patterns:
                c_bin = assemble_contour_file(ready_contours[pid])
                c_gz = gzip.compress(c_bin, compresslevel=GZIP_LEVEL)
                if len(c_gz) >= 100:
                    run_c = patterns["run_contours"].format(model=MODEL_NAME, param=pid, date=target_date, run=chosen_run.lower())
                    lat_c = patterns["latest_contours"].format(model=MODEL_NAME, param=pid)
                    bin_c = run_c.replace(".json", f"_c{chunk_idx}.bin.gz")
                    with open(os.path.join(staging_dir, bin_c), "wb") as f:
                        f.write(c_gz)
                    mc = {
                        "model": MODEL_NAME,
                        "parameter": pid,
                        "run": f"{chosen_run}z",
                        "date": target_date,
                        "binary": {"format": CONTOUR_FORMAT, "scale": CONTOUR_COORD_SCALE, "file": bin_c},
                        "steps": {
                            str(st): {
                                "type": "FeatureCollection",
                                "features": [
                                    {"type": "Feature", "geometry": {"type": "MultiLineString", "coordinates": []}, "properties": pr}
                                    for pr in ready_contours[pid][st]["props"]
                                ],
                            }
                            for st in sorted(ready_contours[pid])
                        },
                    }
                    for cf in (run_c, lat_c):
                        with open(os.path.join(staging_dir, cf), "w") as f:
                            json.dump(mc, f, separators=(",", ":"))

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            def _write_gz(item):
                p, raw = item
                with open(p, "wb") as f:
                    f.write(gzip.compress(raw, compresslevel=GZIP_LEVEL))
            list(pool.map(_write_gz, gz_tasks))

        upload_staging_to_bucket(staging_dir, f"ICON {target_date} {chosen_run}z [{batch_label}] chunk {chunk_idx} (F{chunk_steps[0]:03d}-F{chunk_steps[-1]:03d})")
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Main Live Hour-by-Hour Engine
# ---------------------------------------------------------------------------
def run_live_batch(param_keys, target_date, chosen_run, batch_label="batch", run_prune=False):
    all_cfgs = load_all_parameter_configs()
    param_configs = {k: all_cfgs[k] for k in param_keys if k in all_cfgs}
    if not param_configs:
        print("❌ No valid ICON parameters provided.")
        return

    forecast_steps = get_forecast_steps(chosen_run)
    chunk_plan = build_chunk_plan(forecast_steps)
    print(f"🚀 [{batch_label}] ICON Global v1 pipeline | {target_date} {chosen_run}z | {len(param_configs)} params | {len(forecast_steps)} steps -> {len(chunk_plan)} chunks")

    nn_idx = get_icon_nn_indices(target_date, chosen_run)
    need_pl = any(collect_needed_fields(param_configs, 3)[1] for _ in [0])

    ready_frames = {pid: {} for pid in param_configs}
    ready_ptype = {pid: {} for pid in param_configs if pid == "prate"}
    ready_contours = {}
    published_chunks = {}
    seq_state = {}
    seq_raw_staged = {}
    processed_steps = set()
    skipped_steps = set()
    gap_first_seen = {}
    next_seq_idx = 0
    next_chunk_idx = 0

    last_progress = time.monotonic()
    last_heartbeat = 0.0

    def try_advance_seq():
        nonlocal next_seq_idx
        while next_seq_idx < len(forecast_steps):
            st = forecast_steps[next_seq_idx]
            if st in skipped_steps:
                next_seq_idx += 1
                continue
            if st not in seq_raw_staged:
                break
            prev_st = forecast_steps[next_seq_idx - 1] if next_seq_idx > 0 else None
            advance_sequential_frontier(
                seq_state, st, prev_st, seq_raw_staged.pop(st), param_configs,
                ready_frames, ready_ptype, target_date, chosen_run
            )
            next_seq_idx += 1

    def try_seal_chunks(force_partial=False):
        nonlocal next_chunk_idx
        while next_chunk_idx < len(chunk_plan):
            c_steps = chunk_plan[next_chunk_idx]
            all_done = all(s in processed_steps or s in skipped_steps for s in c_steps)
            seq_ready = next_seq_idx >= len(forecast_steps) or forecast_steps[next_seq_idx] > c_steps[-1]
            if (all_done and seq_ready) or (force_partial and any(s in processed_steps for s in c_steps)):
                seal_and_publish_chunk(
                    next_chunk_idx, c_steps, param_configs, ready_frames, ready_ptype,
                    ready_contours, published_chunks, target_date, chosen_run, batch_label
                )
                next_chunk_idx += 1
            else:
                break

    while len(processed_steps | skipped_steps) < len(forecast_steps):
        avail = list_available_icon_steps(target_date, chosen_run, need_pl=need_pl)
        pending = [s for s in forecast_steps if s in avail and s not in processed_steps and s not in skipped_steps]

        if pending:
            for step in pending:
                t0 = time.perf_counter()
                sfc_vars, pl_specs = collect_needed_fields(param_configs, step)
                sfc, pl = download_hour_fields(target_date, chosen_run, step, sfc_vars, pl_specs, nn_idx)
                if not sfc and not pl:
                    print(f"  ⚠️ [{batch_label}] F{step:03d} empty download; will retry")
                    continue

                f_out, c_out = compute_independent_params(param_configs, step, sfc, pl, target_date, chosen_run)
                for pid, arr in f_out.items():
                    ready_frames[pid][step] = arr
                for pid, cpack in c_out.items():
                    ready_contours.setdefault(pid, {})[step] = cpack

                if "prate" in param_configs:
                    pc = _extract_prate_contours(sfc, pl, param_configs["prate"])
                    if pc:
                        ready_contours.setdefault("prate", {})[step] = pc

                seq_raw_staged[step] = _save_seq_raw(step, sfc, pl, param_configs)
                processed_steps.add(step)
                last_progress = time.monotonic()

                try_advance_seq()
                n_ok = sum(1 for pid in param_configs if step in ready_frames[pid])
                print(f"  ⚡ [{batch_label}] F{step:03d} done ({n_ok}/{len(param_configs)} params, {time.perf_counter() - t0:.1f}s) | total {len(processed_steps)}/{len(forecast_steps)}")
                try_seal_chunks()
        else:
            now = time.monotonic()
            # Skip genuine mid-run gap if later hours have already arrived for > GAP_SKIP_SEC
            if avail:
                max_avail = max(avail)
                for s in forecast_steps:
                    if s < max_avail and s not in processed_steps and s not in skipped_steps:
                        gap_first_seen.setdefault(s, now)
                        if now - gap_first_seen[s] >= GAP_SKIP_SEC:
                            print(f"  ⏭️ [{batch_label}] Skipping missing gap F{s:03d} after {GAP_SKIP_SEC}s")
                            skipped_steps.add(s)
                            try_advance_seq()
                            try_seal_chunks()

            limit = INITIAL_WAIT_TIMEOUT_SEC if not processed_steps else STALL_TIMEOUT_SEC
            idle = now - last_progress
            if now - last_heartbeat >= 60.0:
                print(f"  ⏳ [{batch_label}] Waiting on ICON v1 {target_date} {chosen_run}z ({len(processed_steps)}/{len(forecast_steps)} done, idle {idle:.0f}s/{limit}s)")
                last_heartbeat = now
            if idle >= limit:
                print(f"  ⏰ [{batch_label}] Wait limit reached ({idle:.0f}s); flushing partial chunks.")
                break
            time.sleep(POLL_INTERVAL_SEC)

    try_advance_seq()
    try_seal_chunks(force_partial=True)
    shutil.rmtree(RAW_STAGE_DIR, ignore_errors=True)
    if run_prune:
        prune_old_bucket_runs(days_to_keep=RETENTION_DAYS)
    print(f"\n🎉 [{batch_label}] ICON Global {target_date} {chosen_run}z finished ({len(processed_steps)}/{len(forecast_steps)} steps).")


def run_live_icon_cubes(target_date, chosen_run):
    from cube_packer import CubeCoordinator, CUBE_LEVELS, OMEGA_LEVELS

    forecast_steps = get_forecast_steps(chosen_run)
    chunk_plan = build_chunk_plan(forecast_steps)
    work_dir = os.path.join("/tmp", f"icon_cubes_{target_date}_{chosen_run}z")
    if os.path.exists(work_dir):
        shutil.rmtree(work_dir, ignore_errors=True)
    os.makedirs(work_dir, exist_ok=True)

    nn_idx = get_icon_nn_indices(target_date, chosen_run)
    sfc_vars = ["PS", "T_2M", "TD_2M", "U_10M", "V_10M"]
    pl_specs = []
    for l in ICON_PL_LEVELS:
        li = int(l)
        pl_specs.extend([("U", li), ("V", li)])
    for l in CUBE_LEVELS:
        li = int(l)
        pl_specs.extend([("T", li), ("RELHUM", li), ("FI", li)])
    pl_specs = sorted(set(pl_specs))

    cube_coord = CubeCoordinator("icon", target_date, chosen_run, (GRID_H, GRID_W), work_dir, lon_max=179.875)
    processed_steps, skipped_steps = set(), set()
    gap_first_seen = {}
    next_chunk_idx = 0
    last_progress = time.monotonic()

    def _seal_chunk(c_idx, c_steps):
        stage_dir = os.path.join(work_dir, f"stage_c{c_idx}")
        os.makedirs(stage_dir, exist_ok=True)
        try:
            n_tiles = cube_coord.seal_block_into_staging(c_idx, c_steps, stage_dir, gzip_threads=4)
            if n_tiles > 0:
                msg = f"ICON {target_date} {chosen_run}z [cubes] block {c_idx} (F{c_steps[0]:03d}-F{c_steps[-1]:03d}, {n_tiles} tiles)"
                print(f"  📦 {msg}", flush=True)
                upload_staging_to_bucket(stage_dir, msg)
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)

    try:
        while len(processed_steps | skipped_steps) < len(forecast_steps):
            avail = list_available_icon_steps(target_date, chosen_run, need_pl=True)
            pending = [s for s in forecast_steps if s in avail and s not in processed_steps and s not in skipped_steps]

            if pending:
                for step in pending:
                    sfc, pl = download_hour_fields(target_date, chosen_run, step, sfc_vars, pl_specs, nn_idx)
                    if not pl or 500 not in pl.get("T", {}):
                        continue

                    omega_d = _compute_kinematic_omega_pa_s(pl.get("U", {}), pl.get("V", {}), GRID_LATS, GRID_LONS)
                    fields = {}
                    for l in CUBE_LEVELS:
                        li = int(l)
                        fields[("pl", "t", li)] = pl.get("T", {}).get(li)
                        rh_raw = pl.get("RELHUM", {}).get(li)
                        fields[("pl", "r", li)] = _scale_pct(rh_raw) if rh_raw is not None else None
                        fields[("pl", "u", li)] = pl.get("U", {}).get(li)
                        fields[("pl", "v", li)] = pl.get("V", {}).get(li)
                        fi_raw = pl.get("FI", {}).get(li)
                        fields[("pl", "gh", li)] = (fi_raw / 9.80665) if fi_raw is not None else None
                    for l in OMEGA_LEVELS:
                        li = int(l)
                        fields[("pl", "w", li)] = omega_d.get(li)

                    fields[("sfc", "sp", None)] = sfc.get("PS")
                    fields[("sfc", "t2m", None)] = sfc.get("T_2M")
                    fields[("sfc", "2d", None)] = sfc.get("TD_2M")
                    fields[("sfc", "10u", None)] = sfc.get("U_10M")
                    fields[("sfc", "10v", None)] = sfc.get("V_10M")

                    cube_coord.stage_step(step, fields)
                    sfc.clear()
                    pl.clear()
                    fields.clear()
                    processed_steps.add(step)
                    last_progress = time.monotonic()
                    print(f"  🧊 [icon-cube] Staged F{step:03d} ({len(processed_steps)}/{len(forecast_steps)})", flush=True)

                    while next_chunk_idx < len(chunk_plan):
                        c_steps = chunk_plan[next_chunk_idx]
                        if all(st in (processed_steps | skipped_steps) for st in c_steps):
                            _seal_chunk(next_chunk_idx, c_steps)
                            next_chunk_idx += 1
                        else:
                            break
            else:
                now = time.monotonic()
                if avail:
                    max_avail = max(avail)
                    for s in forecast_steps:
                        if s < max_avail and s not in processed_steps and s not in skipped_steps:
                            gap_first_seen.setdefault(s, now)
                            if now - gap_first_seen[s] >= GAP_SKIP_SEC:
                                skipped_steps.add(s)
                                while next_chunk_idx < len(chunk_plan) and all(st in (processed_steps | skipped_steps) for st in chunk_plan[next_chunk_idx]):
                                    _seal_chunk(next_chunk_idx, chunk_plan[next_chunk_idx])
                                    next_chunk_idx += 1
                limit = INITIAL_WAIT_TIMEOUT_SEC if not processed_steps else STALL_TIMEOUT_SEC
                if now - last_progress >= limit:
                    while next_chunk_idx < len(chunk_plan):
                        if any(st in processed_steps for st in chunk_plan[next_chunk_idx]):
                            _seal_chunk(next_chunk_idx, chunk_plan[next_chunk_idx])
                        next_chunk_idx += 1
                    break
                time.sleep(POLL_INTERVAL_SEC)
    finally:
        shutil.rmtree(RAW_STAGE_DIR, ignore_errors=True)
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    custom_run = None
    custom_date = None
    run_prune = False
    batch_label = "batch"
    cubes_only = False
    params = []

    i = 0
    while i < len(args):
        if args[i] == "--run" and i + 1 < len(args):
            custom_run = args[i + 1]; i += 2
        elif args[i] == "--date" and i + 1 < len(args):
            custom_date = args[i + 1]; i += 2
        elif args[i] == "--label" and i + 1 < len(args):
            batch_label = args[i + 1]; i += 2
        elif args[i] == "--batch-label" and i + 1 < len(args):
            batch_label = args[i + 1]; i += 2
        elif args[i] == "--prune":
            run_prune = True; i += 1
        elif args[i] == "--no-prune":
            run_prune = False; i += 1
        elif args[i] == "--cubes-only":
            cubes_only = True; i += 1
        else:
            params.append(args[i]); i += 1

    if cubes_only:
        run_h, run_d = resolve_run_cycle(custom_run, custom_date)
        run_live_icon_cubes(run_d, run_h)
        sys.exit(0)
    if not params:
        params = list(load_all_parameter_configs().keys())
    run_h, run_d = resolve_run_cycle(custom_run, custom_date)
    run_live_batch(params, run_d, run_h, batch_label=batch_label, run_prune=run_prune)
