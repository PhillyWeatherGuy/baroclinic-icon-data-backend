# processICON.py
# Live hour-by-hour DWD ICON Global (~13km Grid #26 -> 0.125 deg) pipeline
# Uploads to Hugging Face Storage Bucket (zero Git commit limits, instant prune reclamation)
import os
import re
import sys
import bz2
import time
import gzip
import json
import math
import random
import shutil
import struct
import datetime
import threading
import urllib.request
import concurrent.futures

import cv2
import numpy as np
import xarray as xr
import eccodes
import contourpy
from scipy.spatial import cKDTree

import diagnostics as diag

os.environ.setdefault("TQDM_DISABLE", "1")
sys.stdout.reconfigure(line_buffering=True)

MODEL_NAME = "icon"
DEFAULT_HF_BUCKET = os.environ.get("HF_BUCKET_ID", "PhillyWeatherGuy/baroclinic-icon-data")
CONFIG_FILE_PATH = os.path.join("config", "parametersICON.json")

CLIM_HF_REPO = "PhillyWeatherGuy/baroclinic-climatology"
CLIM_CACHE_DIR = os.path.join("/tmp", "baroclinic_clim_cache")
GRID_CACHE_DIR = os.environ.get("ICON_GRID_CACHE_DIR", os.path.join("/tmp", "icon_grid_cache"))
RAW_STAGE_DIR = os.path.join("/tmp", "icon_live_stage")

DWD_BASE_URL = "https://opendata.dwd.de/weather/nwp/icon/grib"
ICON_GRID_FALLBACK_URL = "http://icon-downloads.mpimet.mpg.de/grids/public/edzw/icon_grid_0026_R03B07_G.nc"

# Native ~13 km resolution preserved on regular 0.125 deg global grid
GRID_W, GRID_H = 2880, 1441
LATS_1D = np.linspace(90.0, -90.0, GRID_H, dtype=np.float32)
LONS_1D = np.linspace(-180.0, 180.0, GRID_W, endpoint=False, dtype=np.float32)

CONTOUR_COORD_SCALE = 1000
CONTOUR_FORMAT = "CTV2"
INT16_MAX = 32767

DOWNLOAD_WORKERS = int(os.environ.get("DOWNLOAD_WORKERS", "10"))
GZIP_LEVEL = 6
GZIP_THREADS = 4
POLL_INTERVAL_SEC = int(os.environ.get("ICON_POLL_INTERVAL_SEC", "20"))
INITIAL_WAIT_TIMEOUT_SEC = int(os.environ.get("ICON_INITIAL_WAIT_SEC", "2400"))
STALL_TIMEOUT_SEC = int(os.environ.get("ICON_STALL_TIMEOUT_SEC", "1200"))
GAP_SKIP_SEC = int(os.environ.get("ICON_GAP_SKIP_SEC", "900"))
RETENTION_DAYS = int(os.environ.get("ICON_RETENTION_DAYS", "3"))

_CLIM_LOCK = threading.Lock()
_ECCODES_LOCK = threading.Lock()
CLIMATOLOGY_CACHE = {}

_HF_API = None
_BUCKET_READY = False


def get_forecast_steps(run_hour):
    # 00/12z: 3-hourly to 180h (61 steps); 06/18z: 3-hourly to 120h (41 steps)
    max_h = 180 if str(run_hour).zfill(2) in ("00", "12") else 120
    return list(range(0, max_h + 1, 3))


def build_chunk_plan(steps):
    """Fixed 10-step chunks, merging a 1-step tail into the previous chunk (e.g. 61 -> 5x10 + 11)."""
    chunks = [steps[i:i + 10] for i in range(0, len(steps), 10)]
    if len(chunks) >= 2 and len(chunks[-1]) <= 2:
        chunks[-2].extend(chunks[-1])
        chunks.pop()
    return chunks


def resolve_run_cycle(custom_run=None, custom_date=None):
    if custom_run and custom_date:
        return str(custom_run).zfill(2), str(custom_date)
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    hr = now_utc.hour
    # ICON Global publishes ~T+2h40m UTC (02:40, 08:40, 14:40, 20:40)
    if hr >= 20:
        return "18", now_utc.strftime("%Y%m%d")
    elif hr >= 14:
        return "12", now_utc.strftime("%Y%m%d")
    elif hr >= 8:
        return "06", now_utc.strftime("%Y%m%d")
    elif hr >= 2:
        return "00", now_utc.strftime("%Y%m%d")
    return "18", (now_utc - datetime.timedelta(days=1)).strftime("%Y%m%d")


def load_all_parameter_configs():
    with open(CONFIG_FILE_PATH, "r", encoding="utf-8") as f:
        return json.load(f).get("parameters", {})


# ---------------------------------------------------------------------------
# ICON Grid #26 (2,949,120 cells) -> 0.125 deg (2880 x 1441) cached KDTree
# ---------------------------------------------------------------------------
def get_icon_nn_indices():
    os.makedirs(GRID_CACHE_DIR, exist_ok=True)
    nn_path = os.path.join(GRID_CACHE_DIR, f"icon_0026_nn_{GRID_W}x{GRID_H}.npy")
    if os.path.exists(nn_path):
        print(f"📦 Loaded cached ICON Grid #26 NN lookup ({GRID_W}x{GRID_H})")
        return np.load(nn_path)

    clon, clat = None, None
    print("🌍 Fetching ICON Grid #26 coordinates (CLAT/CLON) from DWD Open Data...")
    for cyc in ("00", "06", "12", "18"):
        try:
            coords = {}
            for var in ("clat", "clon"):
                idx_url = f"{DWD_BASE_URL}/{cyc}/{var}/"
                req = urllib.request.Request(idx_url, headers={"User-Agent": "BaroClinic-ICON/1.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    html = resp.read().decode("utf-8", errors="ignore")
                m = re.search(rf'href="(icon_global_icosahedral_time-invariant_\d+_{var.upper()}\.grib2\.bz2)"', html)
                if not m:
                    raise RuntimeError(f"No {var.upper()} file in {idx_url}")
                req2 = urllib.request.Request(idx_url + m.group(1), headers={"User-Agent": "BaroClinic-ICON/1.0"})
                with urllib.request.urlopen(req2, timeout=120) as resp2:
                    raw_grib = bz2.decompress(resp2.read())
                tmp_g = os.path.join(GRID_CACHE_DIR, f"icon26_{var}_{os.getpid()}.grib2")
                with open(tmp_g, "wb") as f:
                    f.write(raw_grib)
                try:
                    with _ECCODES_LOCK:
                        with open(tmp_g, "rb") as f:
                            gid = eccodes.codes_grib_new_from_file(f)
                            try:
                                vals = eccodes.codes_get_array(gid, "values").astype(np.float64)
                            finally:
                                eccodes.codes_release(gid)
                    # DWD CLAT/CLON GRIB2 values are in degrees -> radians
                    coords[var] = np.deg2rad(vals) if np.nanmax(np.abs(vals)) > 6.5 else vals
                finally:
                    if os.path.exists(tmp_g):
                        os.remove(tmp_g)
            clat, clon = coords["clat"], coords["clon"]
            print(f"  ✅ Loaded CLAT/CLON ({len(clat):,} cells) from DWD {cyc}z")
            break
        except Exception as e:
            print(f"  ⚠️ DWD {cyc}z CLAT/CLON unavailable: {e}")

    if clat is None or clon is None:
        nc_path = os.path.join(GRID_CACHE_DIR, "icon_grid_0026_R03B07_G.nc")
        if not os.path.exists(nc_path):
            print(f"🌍 Falling back to MPI-M uncompressed grid: {ICON_GRID_FALLBACK_URL}")
            req = urllib.request.Request(ICON_GRID_FALLBACK_URL, headers={"User-Agent": "BaroClinic-ICON/1.0"})
            with urllib.request.urlopen(req, timeout=300) as resp, open(nc_path, "wb") as out:
                shutil.copyfileobj(resp, out)
        with xr.open_dataset(nc_path, engine="netcdf4") as ds:
            clon = ds["clon"].values.astype(np.float64)
            clat = ds["clat"].values.astype(np.float64)
        try:
            os.remove(nc_path)
        except Exception:
            pass

    print(f"🧭 Building 3D-sphere KDTree for {len(clat):,} ICON cells -> {GRID_W}x{GRID_H}...")
    src_xyz = np.column_stack([
        np.cos(clat) * np.cos(clon),
        np.cos(clat) * np.sin(clon),
        np.sin(clat),
    ])
    tree = cKDTree(src_xyz)
    lon_rad = np.deg2rad(LONS_1D.astype(np.float64))
    lat_rad = np.deg2rad(LATS_1D.astype(np.float64))
    lon2d, lat2d = np.meshgrid(lon_rad, lat_rad)
    tgt_xyz = np.column_stack([
        (np.cos(lat2d) * np.cos(lon2d)).ravel(),
        (np.cos(lat2d) * np.sin(lon2d)).ravel(),
        np.sin(lat2d).ravel(),
    ])
    _, nn_idx = tree.query(tgt_xyz, workers=-1)
    nn_idx = nn_idx.astype(np.int32).reshape(GRID_H, GRID_W)
    np.save(nn_path, nn_idx)
    print(f"  ✅ Saved cached ICON Grid #26 lookup ({nn_path})")
    return nn_idx


# ---------------------------------------------------------------------------
# DWD Open Data HTTP Helpers
# ---------------------------------------------------------------------------
def _fetch_html(url, timeout=25):
    req = urllib.request.Request(url, headers={"User-Agent": "BaroClinic-ICON/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def discover_dwd_vars(chosen_run):
    """Returns the set of lowercase variable folder names present under /icon/grib/{HH}/."""
    try:
        html = _fetch_html(f"{DWD_BASE_URL}/{chosen_run}/")
        return set(re.findall(r'href="([a-z0-9_]+)/"', html))
    except Exception as e:
        print(f"  ⚠️ Could not list DWD root dir for {chosen_run}z: {e}")
        return set()


def list_available_icon_steps(target_date, chosen_run, probe_vars=("t_2m", "pmsl")):
    run_stamp = f"{target_date}{chosen_run}"
    step_sets = []
    for var in probe_vars:
        url = f"{DWD_BASE_URL}/{chosen_run}/{var}/"
        try:
            html = _fetch_html(url)
        except Exception:
            continue
        pat = re.compile(rf'icon_global_icosahedral_single-level_{run_stamp}_(\d{{3}})_{var.upper()}\.grib2\.bz2')
        steps = set(int(m) for m in pat.findall(html))
        if steps:
            step_sets.append(steps)
    if not step_sets:
        return set()
    return set.intersection(*step_sets)


def download_icon_field(target_date, chosen_run, step, var_lower, nn_idx, level_hpa=None, tmp_path=None):
    run_stamp = f"{target_date}{chosen_run}"
    if level_hpa is None:
        fname = f"icon_global_icosahedral_single-level_{run_stamp}_{step:03d}_{var_lower.upper()}.grib2.bz2"
    else:
        fname = f"icon_global_icosahedral_pressure-level_{run_stamp}_{step:03d}_{int(level_hpa)}_{var_lower.upper()}.grib2.bz2"
    url = f"{DWD_BASE_URL}/{chosen_run}/{var_lower}/{fname}"
    tmp_path = tmp_path or os.path.join(RAW_STAGE_DIR, f"icon_{os.getpid()}_{step:03d}_{var_lower}_{level_hpa or 'sfc'}.grib2")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "BaroClinic-ICON/1.0"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            raw_bz2 = resp.read()
        raw_grib = bz2.decompress(raw_bz2)
        with open(tmp_path, "wb") as f:
            f.write(raw_grib)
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
        if vals.size != int(nn_idx.max()) + 1 and vals.size < int(nn_idx.max()) + 1:
            return None
        return vals[nn_idx].astype(np.float32)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Contours (CTV2) & Normalization & Climatology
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
    name = str(level)
    unit = None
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
    if not contours_config or raw_arr is None:
        return []
    try:
        contour_settings = contour_settings or {}
        coarsen_stride = max(1, int(contour_settings.get("coarsen_stride", 4)))
        blur_kernel = tuple(contour_settings.get("blur_kernel", (5, 5)))
        blur_sigma = float(contour_settings.get("blur_sigma", 1.2))
        working = np.nan_to_num(raw_arr, nan=0.0).astype(np.float32)
        if coarsen_stride > 1:
            working = cv2.resize(
                working,
                (max(1, working.shape[1] // coarsen_stride), max(1, working.shape[0] // coarsen_stride)),
                interpolation=cv2.INTER_AREA,
            )
        fh, fw = working.shape
        smoothed = cv2.GaussianBlur(working, blur_kernel, blur_sigma)
        smoothed_flipped = np.flipud(smoothed)
        smoothed_cyclic = np.hstack([smoothed_flipped, smoothed_flipped[:, :1]])
        lon_step = 360.0 / fw
        lons = np.linspace(-180.0, 180.0 + lon_step, fw + 1)
        lats = np.linspace(-90.0, 90.0, fh)
        cont_gen = contourpy.contour_generator(x=lons, y=lats, z=smoothed_cyclic, line_type=contourpy.LineType.ChunkCombinedOffset)

        explicit_levels = []
        for c_def in contours_config:
            if c_def.get("dynamic"):
                interval = float(c_def.get("interval", 6.0))
                valid_mask = np.isfinite(working) & (working > 0)
                if not np.any(valid_mask):
                    explicit_levels = []
                    break
                v = working[valid_mask]
                dmin, dmax = float(np.nanmin(v)), float(np.nanmax(v))
                if np.isfinite(dmin) and np.isfinite(dmax) and dmax > dmin:
                    if "start" in c_def:
                        min_s = float(c_def["start"])
                        if dmax >= min_s:
                            end = math.floor(dmax / interval) * interval + (interval * 0.5)
                            explicit_levels = [float(x) for x in np.arange(min_s, end, interval) if x <= dmax]
                    else:
                        start = math.ceil(dmin / interval) * interval
                        end = math.floor(dmax / interval) * interval
                        explicit_levels = [float(x) for x in np.arange(start, end + interval * 0.5, interval)]
                break
            if "target" in c_def:
                explicit_levels.append(float(c_def["target"]))

        levels = []
        for tv in sorted(set(explicit_levels)):
            payload = _pack_level(cont_gen, tv)
            if payload is not None:
                levels.append({"props": _level_style(tv, contours_config), "payload": payload})
        return levels
    except Exception as e:
        print(f"  ❌ Contour extraction error: {e}")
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


def normalize_array(raw_arr, param_config):
    scaling = param_config.get("scaling", {})
    mode = scaling.get("mode", "linear")
    if mode == "piecewise" and "val_points" in scaling and "byte_points" in scaling:
        mult = scaling.get("unit_multiplier", 1.0)
        v = np.nan_to_num(raw_arr, nan=0.0) * mult
        return np.interp(v, scaling["val_points"], scaling["byte_points"]).astype(np.uint8)
    min_v = scaling.get("min_val", 0.0)
    max_v = scaling.get("max_val", 255.0)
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
    hi_m = t_f >= 80.0
    if np.any(hi_m):
        tm, rm = t_f[hi_m], rh[hi_m]
        hi = (-42.379 + 2.04901523 * tm + 10.14333127 * rm - 0.22475541 * tm * rm
              - 0.00683783 * tm ** 2 - 0.05481717 * rm ** 2
              + 0.00122874 * (tm ** 2) * rm + 0.00085282 * tm * (rm ** 2)
              - 0.00000199 * (tm ** 2) * (rm ** 2))
        app_f[hi_m] = np.maximum(tm, hi)
    return (app_f - 32.0) / 1.8 + 273.15


def _load_clim_month_npz(clim_key, month):
    ck = f"npz_{clim_key}_{month:02d}"
    with _CLIM_LOCK:
        if ck in CLIMATOLOGY_CACHE:
            return CLIMATOLOGY_CACHE[ck]
        os.makedirs(CLIM_CACHE_DIR, exist_ok=True)
        fname = f"era5_{clim_key}_clim_{month:02d}.npz"
        local_path = os.path.join(CLIM_CACHE_DIR, fname)
        if not os.path.exists(local_path):
            from huggingface_hub import hf_hub_download
            local_path = hf_hub_download(repo_id=CLIM_HF_REPO, filename=fname, repo_type="dataset", local_dir=CLIM_CACHE_DIR)
        with np.load(local_path) as zf:
            arr_data = zf["data"].astype(np.float32)
            if arr_data.ndim == 4 and arr_data.shape[0] <= 8 and arr_data.shape[1] >= 28:
                arr_data = np.transpose(arr_data, (1, 0, 2, 3))
            entry = {"data": arr_data, "doys": zf["doys"].astype(np.int32), "hours": zf["hours"].astype(np.int32)}
        CLIMATOLOGY_CACHE[ck] = entry
        return entry


def get_climatology_grid(clim_key, target_date, chosen_run, step, target_shape=(GRID_H, GRID_W)):
    td = str(target_date)
    init_dt = datetime.datetime(int(td[:4]), int(td[4:6]), int(td[6:8]), int(chosen_run), 0, tzinfo=datetime.timezone.utc)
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
            g0 = data[d_idx, int(np.where(hours == h0)[0][0])]
            ndoy = datetime.date(2020, h1_dt.month, h1_dt.day).timetuple().tm_yday
            nentry = _load_clim_month_npz(clim_key, h1_dt.month)
            ndm = np.where(nentry["doys"] == ndoy)[0]
            g1 = nentry["data"][int(ndm[0]) if len(ndm) > 0 else 0, int(np.where(nentry["hours"] == h1_dt.hour)[0][0])]
            w = (hr - h0) / 6.0
            grid = (1.0 - w) * g0 + w * g1
    if grid.shape != target_shape:
        grid = cv2.resize(grid, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_LINEAR)
    return grid.astype(np.float32)


# ---------------------------------------------------------------------------
# Hugging Face Storage Bucket Upload + 3-Day Pruner
# ---------------------------------------------------------------------------
def _get_hf_api():
    global _HF_API, _BUCKET_READY
    if _HF_API is None:
        from huggingface_hub import HfApi
        token = os.environ.get("HF_TOKEN")
        if not token:
            return None
        _HF_API = HfApi(token=token)
    if not _BUCKET_READY:
        try:
            _HF_API.create_bucket(DEFAULT_HF_BUCKET, private=False, exist_ok=True)
        except Exception as e:
            print(f"  ℹ️ Bucket create/check notice ({DEFAULT_HF_BUCKET}): {e}")
        _BUCKET_READY = True
    return _HF_API


def upload_folder_to_bucket(folder_path, label="chunk"):
    api = _get_hf_api()
    if api is None:
        print("⚠️ HF_TOKEN not set; skipping bucket upload.")
        return
    all_files = sorted(
        f for f in os.listdir(folder_path)
        if os.path.isfile(os.path.join(folder_path, f)) and os.path.getsize(os.path.join(folder_path, f)) >= 100
    )
    if not all_files:
        return
    # Upload binaries before JSON manifests/contour pointers so pointers never race ahead
    binaries = [(os.path.join(folder_path, f), f) for f in all_files if not f.endswith(".json")]
    jsons = [(os.path.join(folder_path, f), f) for f in all_files if f.endswith(".json")]
    for phase_name, batch in (("binaries", binaries), ("manifests", jsons)):
        if not batch:
            continue
        for attempt in range(1, 7):
            try:
                api.batch_bucket_files(DEFAULT_HF_BUCKET, add=batch)
                break
            except Exception as e:
                if attempt == 6:
                    print(f"  ❌ Bucket upload failed ({label}/{phase_name}): {e}")
                    raise
                wait_s = min(30.0, 2.0 * (2 ** (attempt - 1)) + random.uniform(0.5, 2.0))
                print(f"  ⚠️ Bucket retry {attempt}/6 ({label}/{phase_name}): {e} (sleep {wait_s:.1f}s)")
                time.sleep(wait_s)
    print(f"  🪣 Bucket uploaded {len(all_files)} files ({label}) -> {DEFAULT_HF_BUCKET}", flush=True)


def prune_bucket_runs(days_to_keep=RETENTION_DAYS):
    api = _get_hf_api()
    if api is None:
        return
    cutoff = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days_to_keep)
    cutoff_int = int(cutoff.strftime("%Y%m%d"))
    print(f"\n🧹 Pruning ICON bucket files older than {cutoff.strftime('%Y-%m-%d')} (>{days_to_keep} days)...")
    try:
        to_delete = []
        for item in api.list_bucket_tree(DEFAULT_HF_BUCKET, recursive=True):
            path = getattr(item, "path", None)
            if not path or getattr(item, "type", "file") != "file":
                continue
            m = re.search(r"_(\d{8})_", path)
            if m and int(m.group(1)) < cutoff_int:
                to_delete.append(path)
        if to_delete:
            print(f"  🗑️ Deleting {len(to_delete)} expired files from bucket (instant reclaim)...")
            for i in range(0, len(to_delete), 500):
                api.batch_bucket_files(DEFAULT_HF_BUCKET, delete=to_delete[i:i + 500])
            print("  ✅ Bucket pruning complete!")
        else:
            print("  ✨ No expired bucket files.")
    except Exception as e:
        print(f"  ⚠️ Bucket prune warning: {e}")


# ---------------------------------------------------------------------------
# Per-Hour Deduplicated Field Collection & Processing
# ---------------------------------------------------------------------------
def _scale_pct(arr):
    a = np.nan_to_num(arr, nan=0.0).astype(np.float32)
    if float(np.nanpercentile(a, 99)) <= 1.5:
        a *= 100.0
    return np.clip(a, 0.0, 100.0)


def collect_needed_fields(param_cfgs, step, avail_dwd_vars):
    """Returns set of (var_lower, level_hpa_or_None) needed for all params in this batch at `step`."""
    specs = set()
    def add_sfc(v):
        if not avail_dwd_vars or v in avail_dwd_vars:
            specs.add((v, None))
    def add_pl(v, lvl):
        if not avail_dwd_vars or v in avail_dwd_vars:
            specs.add((v, int(lvl)))

    for pid, cfg in param_cfgs.items():
        derived = cfg.get("derived")
        if pid in ("2t", "2t_anom"):
            add_sfc("t_2m")
        elif pid == "2d":
            add_sfc("td_2m")
        elif pid == "feels_like":
            add_sfc("t_2m"); add_sfc("td_2m"); add_sfc("u_10m"); add_sfc("v_10m")
        elif pid == "cape":
            add_sfc("cape_ml")
        elif pid in ("pwat", "pwat_anom"):
            if not avail_dwd_vars or "tqv" in avail_dwd_vars:
                add_sfc("tqv")
            else:
                add_sfc("ps")
                for l in (1000, 925, 850, 700, 600, 500, 400, 300):
                    add_pl("relhum", l); add_pl("t", l)
        elif pid == "prate":
            add_sfc("pmsl"); add_pl("fi", 1000); add_pl("fi", 500)
            if step > 0:
                add_sfc("tot_prec"); add_sfc("ww"); add_sfc("t_2m")
                add_pl("t", 850); add_pl("t", 700)
        elif pid in ("tcc", "lcc", "mcc", "hcc"):
            cmap = {"tcc": "clct", "lcc": "clcl", "mcc": "clcm", "hcc": "clch"}
            add_sfc(cmap[pid])
        elif pid in ("tp", "tp_6h", "tp_24h", "tp_5d_anom", "tp_7d_anom"):
            if step > 0:
                add_sfc("tot_prec")
        elif pid in ("asnow", "asnow_6h", "asnow_24h", "asnow_48h"):
            if step > 0:
                add_sfc("snow_gsp"); add_sfc("snow_con")
        elif derived == "kuchera_snow":
            if step > 0:
                add_sfc("snow_gsp"); add_sfc("snow_con")
                for l in (1000, 925, 850, 700, 600, 500):
                    add_pl("t", l)
        elif derived == "snow_depth":
            add_sfc("h_snow")
        elif derived == "fzra":
            if step > 0:
                add_sfc("rain_gsp"); add_sfc("rain_con"); add_sfc("t_2m"); add_sfc("ww")
                add_pl("t", 850); add_pl("t", 700); add_pl("t", 500)
        elif pid == "w10":
            add_sfc("u_10m"); add_sfc("v_10m")
        elif pid in ("gust10", "max_gust10"):
            if step > 0:
                add_sfc("vmax_10m")
            add_sfc("u_10m"); add_sfc("v_10m")
        elif pid == "mslp_anom":
            add_sfc("pmsl")
        elif re.match(r"^t(\d+)(?:_anom)?$", pid):
            add_pl("t", cfg["level"])
        elif re.match(r"^rh(\d+)$", pid):
            add_pl("relhum", cfg["level"])
        elif re.match(r"^w(\d+)$", pid):
            lvl = cfg["level"]
            add_pl("u", lvl); add_pl("v", lvl)
            if cfg.get("contours"):
                add_pl("fi", lvl)
        elif re.match(r"^w(\d+)_anom$", pid):
            lvl = cfg["level"]
            add_pl("u", lvl); add_pl("v", lvl)
        elif pid == "z500" or re.match(r"^z(\d+)_anom$", pid):
            add_pl("fi", cfg["level"])
        elif pid == "pva":
            add_pl("u", 500); add_pl("v", 500); add_pl("fi", 500)
        elif pid in ("vo850", "vo700"):
            lvl = cfg["level"]
            add_pl("u", lvl); add_pl("v", lvl)
        elif pid.startswith("omega"):
            for l in cfg.get("levelist", []):
                add_pl("omega", l)
        elif pid == "lr700_500_anom":
            add_pl("t", 700); add_pl("t", 500); add_pl("fi", 700); add_pl("fi", 500)
        elif derived == "ivt":
            for l in cfg.get("levelist", []):
                add_pl("relhum", l); add_pl("t", l); add_pl("u", l); add_pl("v", l)
        elif derived in ("q_vector", "q_div_layer"):
            for l in cfg.get("levelist", []):
                add_pl("t", l); add_pl("fi", l)
        elif derived in ("temp_adv_fronto", "sepv_layer", "theta_2pvu"):
            for l in cfg.get("levelist", []):
                add_pl("t", l); add_pl("u", l); add_pl("v", l)
    return sorted(specs, key=lambda x: (x[0], -1 if x[1] is None else x[1]))


def download_hour_fields(target_date, chosen_run, step, specs, nn_idx):
    cache = {}
    os.makedirs(RAW_STAGE_DIR, exist_ok=True)

    def _job(spec):
        var_l, lvl = spec
        tmp = os.path.join(RAW_STAGE_DIR, f"ic_{os.getpid()}_{step:03d}_{var_l}_{lvl or 'sfc'}.grib2")
        for attempt in range(4):
            try:
                arr = download_icon_field(target_date, chosen_run, step, var_l, nn_idx, level_hpa=lvl, tmp_path=tmp)
                if arr is not None:
                    return spec, arr
                return spec, None  # 404
            except Exception:
                time.sleep(min(10.0, 1.5 * (2 ** attempt)))
        return spec, None

    with concurrent.futures.ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as ex:
        for spec, arr in ex.map(_job, specs):
            if arr is not None:
                cache[spec] = arr
    return cache


def _derive_icon_ptype(fcache):
    """Map WMO ww code (with thermal fallback) to ECMWF-style ptype: 1=Rain, 3=Frzr, 5=Snow, 7=Sleet."""
    t2m = fcache.get(("t_2m", None))
    ww = fcache.get(("ww", None))
    ref = ww if ww is not None else t2m
    if ref is None:
        return None
    out = np.ones(ref.shape, dtype=np.uint8)
    if ww is not None:
        w = np.rint(np.nan_to_num(ww, nan=0.0)).astype(np.int32)
        is_frzr = np.isin(w, [56, 57, 66, 67])
        is_sleet = np.isin(w, [68, 69, 79, 83, 84, 87, 88])
        is_snow = np.isin(w, [70, 71, 72, 73, 74, 75, 76, 77, 78, 85, 86])
        out = np.where(is_snow, 5, out)
        out = np.where(is_sleet, 7, out)
        out = np.where(is_frzr, 3, out)
        if t2m is not None:
            # Fill ambiguous/non-ww wet pixels with thermal profile
            no_code = ~(is_frzr | is_sleet | is_snow)
            t850 = fcache.get(("t", 850))
            if t850 is not None:
                cold_sfc = t2m <= 273.15
                warm_aloft = t850 > 273.15
                out = np.where(no_code & cold_sfc & ~warm_aloft, 5, out)
                out = np.where(no_code & cold_sfc & warm_aloft, 3, out)
            else:
                out = np.where(no_code & (t2m <= 273.15), 5, out)
    elif t2m is not None:
        t850 = fcache.get(("t", 850))
        cold_sfc = t2m <= 273.15
        if t850 is not None:
            out = np.where(cold_sfc & (t850 <= 273.15), 5, np.where(cold_sfc & (t850 > 273.15), 3, 1)).astype(np.uint8)
        else:
            out = np.where(cold_sfc, 5, 1).astype(np.uint8)
    return out


# ---------------------------------------------------------------------------
# Live Hour-by-Hour Runner (10-Step Chunks -> Bucket)
# ---------------------------------------------------------------------------
SEQUENTIAL_IDS = {
    "prate", "tp", "tp_6h", "tp_24h", "tp_5d_anom", "tp_7d_anom",
    "asnow", "asnow_6h", "asnow_24h", "asnow_48h",
    "kuchera", "kuchera_6h", "kuchera_24h", "kuchera_48h",
    "sdepth", "sdepth_6h", "sdepth_24h", "sdepth_48h",
    "fzra", "fzra_6h", "fzra_24h", "fzra_48h",
    "max_gust10",
}


def run_live_batch(param_keys, target_date, chosen_run, batch_label="batch", run_prune=False):
    all_cfgs = load_all_parameter_configs()
    param_cfgs = {k: all_cfgs[k] for k in param_keys if k in all_cfgs}
    forecast_steps = get_forecast_steps(chosen_run)
    chunk_plan = build_chunk_plan(forecast_steps)
    init_time_iso = f"{target_date[:4]}-{target_date[4:6]}-{target_date[6:]}T{chosen_run}:00:00Z"

    print(f"🚀 [{batch_label}] ICON Global live pipeline | {target_date} {chosen_run}z | {len(param_cfgs)} params | {len(forecast_steps)} steps -> {len(chunk_plan)} chunks", flush=True)

    nn_idx = get_icon_nn_indices()
    avail_dwd_vars = discover_dwd_vars(chosen_run)
    if avail_dwd_vars:
        print(f"  📂 DWD {chosen_run}z root has {len(avail_dwd_vars)} variable folders (omega={'omega' in avail_dwd_vars}, tqv={'tqv' in avail_dwd_vars})", flush=True)

    os.makedirs(RAW_STAGE_DIR, exist_ok=True)
    ready_frames = {pid: {} for pid in param_cfgs}
    ready_ptype = {}
    ready_contours = {pid: {} for pid in param_cfgs}
    seq_cache = {}
    seq_state = {
        "prev_tp": None, "prev_snow": None, "prev_rain": None,
        "base_sdepth": None, "cum_kuchera": None, "cum_fzra": None,
        "max_gust": None, "tp_hist": {}, "snow_hist": {}, "kuch_hist": {}, "sd_hist": {}, "fzra_hist": {},
    }
    processed_steps = set()
    skipped_steps = set()
    first_seen_later = {}
    sealed_chunks = set()
    manifest_chunks = {pid: [] for pid in param_cfgs}
    frontier_idx = 0

    def _compute_independent(step, fcache):
        q_cache = {}
        def get_q(lvl):
            if lvl not in q_cache:
                rh = fcache.get(("relhum", lvl))
                tk = fcache.get(("t", lvl))
                if rh is not None and tk is not None:
                    q_cache[lvl] = diag.compute_specific_humidity_from_rh(_scale_pct(rh), tk, lvl)
            return q_cache.get(lvl)

        for pid, cfg in param_cfgs.items():
            if pid in SEQUENTIAL_IDS:
                continue
            derived = cfg.get("derived")
            arr_val = None
            c_levels = []

            if pid == "2t":
                arr_val = fcache.get(("t_2m", None))
                if arr_val is not None:
                    c_levels = extract_contour_levels(arr_val, cfg["contours"], {"coarsen_stride": 4})
            elif pid == "2t_anom":
                t2 = fcache.get(("t_2m", None))
                if t2 is not None:
                    arr_val = t2 - get_climatology_grid("2t", target_date, chosen_run, step)
            elif pid == "2d":
                arr_val = fcache.get(("td_2m", None))
            elif pid == "feels_like":
                t2, d2, u10, v10 = fcache.get(("t_2m", None)), fcache.get(("td_2m", None)), fcache.get(("u_10m", None)), fcache.get(("v_10m", None))
                if all(x is not None for x in (t2, d2, u10, v10)):
                    arr_val = compute_apparent_temperature_k(t2, d2, u10, v10)
            elif pid == "cape":
                arr_val = fcache.get(("cape_ml", None))
            elif pid in ("pwat", "pwat_anom"):
                pw_mm = fcache.get(("tqv", None))
                if pw_mm is None:
                    qd = {l: get_q(l) for l in (1000, 925, 850, 700, 600, 500, 400, 300)}
                    qd = {k: v for k, v in qd.items() if v is not None}
                    if len(qd) >= 3:
                        pw_mm = diag.compute_pwat_from_levels(qd, list(qd.keys()), ps_pa=fcache.get(("ps", None)))
                if pw_mm is not None:
                    if pid == "pwat":
                        arr_val = pw_mm
                    else:
                        clim = get_climatology_grid("pwat", target_date, chosen_run, step)
                        arr_val = (pw_mm - clim) * 0.0393701
            elif pid in ("tcc", "lcc", "mcc", "hcc"):
                cmap = {"tcc": "clct", "lcc": "clcl", "mcc": "clcm", "hcc": "clch"}
                raw_c = fcache.get((cmap[pid], None))
                if raw_c is not None:
                    arr_val = _scale_pct(raw_c)
            elif pid == "w10":
                u10, v10 = fcache.get(("u_10m", None)), fcache.get(("v_10m", None))
                if u10 is not None and v10 is not None:
                    arr_val = np.hypot(u10, v10)
            elif pid == "gust10":
                arr_val = fcache.get(("vmax_10m", None))
                if arr_val is None:
                    u10, v10 = fcache.get(("u_10m", None)), fcache.get(("v_10m", None))
                    if u10 is not None and v10 is not None:
                        arr_val = np.hypot(u10, v10)
            elif pid == "mslp_anom":
                pmsl = fcache.get(("pmsl", None))
                if pmsl is not None:
                    arr_val = (pmsl / 100.0) - get_climatology_grid("mslp", target_date, chosen_run, step)
            elif re.match(r"^t(\d+)$", pid):
                arr_val = fcache.get(("t", cfg["level"]))
            elif re.match(r"^t(\d+)_anom$", pid):
                tk = fcache.get(("t", cfg["level"]))
                if tk is not None:
                    arr_val = tk - get_climatology_grid(cfg["clim_key"], target_date, chosen_run, step)
            elif re.match(r"^rh(\d+)$", pid):
                rh = fcache.get(("relhum", cfg["level"]))
                if rh is not None:
                    arr_val = _scale_pct(rh)
            elif re.match(r"^w(\d+)$", pid):
                lvl = cfg["level"]
                u, v = fcache.get(("u", lvl)), fcache.get(("v", lvl))
                if u is not None and v is not None:
                    arr_val = np.hypot(u, v)
                    fi = fcache.get(("fi", lvl))
                    if fi is not None and cfg.get("contours"):
                        c_levels = extract_contour_levels(fi / 98.0665, cfg["contours"], {"coarsen_stride": 4, "blur_kernel": (3, 3), "blur_sigma": 0.9})
            elif re.match(r"^w(\d+)_anom$", pid):
                lvl = cfg["level"]
                u, v = fcache.get(("u", lvl)), fcache.get(("v", lvl))
                if u is not None and v is not None:
                    spd = np.hypot(u, v)
                    arr_val = (spd - get_climatology_grid(cfg["clim_key"], target_date, chosen_run, step)) * 1.943844
            elif pid == "z500":
                fi = fcache.get(("fi", 500))
                if fi is not None:
                    arr_val = fi / 98.0665
            elif re.match(r"^z(\d+)_anom$", pid):
                fi = fcache.get(("fi", cfg["level"]))
                if fi is not None:
                    arr_val = (fi / 9.80665) - get_climatology_grid(cfg["clim_key"], target_date, chosen_run, step)
            elif pid == "pva":
                u, v = fcache.get(("u", 500)), fcache.get(("v", 500))
                if u is not None and v is not None:
                    arr_val = diag.compute_relative_vorticity(u, v, LATS_1D, LONS_1D, smooth_sigma=0.9)
                    fi = fcache.get(("fi", 500))
                    if fi is not None:
                        c_levels = extract_contour_levels(fi / 98.0665, cfg["contours"], {"coarsen_stride": 4, "blur_kernel": (3, 3), "blur_sigma": 0.9})
            elif pid in ("vo850", "vo700"):
                lvl = cfg["level"]
                u, v = fcache.get(("u", lvl)), fcache.get(("v", lvl))
                if u is not None and v is not None:
                    arr_val = diag.compute_relative_vorticity(u, v, LATS_1D, LONS_1D, smooth_sigma=0.9)
            elif pid.startswith("omega"):
                lvls = cfg.get("levelist", [])
                vals = [fcache.get(("omega", l)) for l in lvls]
                if vals and all(x is not None for x in vals):
                    arr_val = vals[0] if len(vals) == 1 else np.mean(np.stack(vals, axis=0), axis=0)
            elif pid == "lr700_500_anom":
                t7, t5, fi7, fi5 = fcache.get(("t", 700)), fcache.get(("t", 500)), fcache.get(("fi", 700)), fcache.get(("fi", 500))
                if all(x is not None for x in (t7, t5, fi7, fi5)):
                    dz_km = np.maximum(0.5, ((fi5 - fi7) / 9.80665) / 1000.0)
                    lr = -(t5 - t7) / dz_km
                    arr_val = lr - get_climatology_grid("lr700_500", target_date, chosen_run, step)
            elif derived == "ivt":
                lvls = cfg.get("levelist", [])
                qd = {l: get_q(l) for l in lvls}
                ud = {l: fcache.get(("u", l)) for l in lvls}
                vd = {l: fcache.get(("v", l)) for l in lvls}
                if all(qd[l] is not None and ud[l] is not None and vd[l] is not None for l in lvls):
                    arr_val = diag.compute_ivt_or_layer_transport(qd, ud, vd, lvls)
            elif derived == "q_vector":
                lvl = cfg["levelist"][0]
                tk, fi = fcache.get(("t", lvl)), fcache.get(("fi", lvl))
                if tk is not None and fi is not None:
                    arr_val, _ = diag.compute_q_vector(tk, fi, lvl, LATS_1D, LONS_1D)
            elif derived == "q_div_layer":
                lvls = cfg["levelist"]
                if all(fcache.get(("t", l)) is not None and fcache.get(("fi", l)) is not None for l in lvls):
                    divs = [diag.compute_q_vector(fcache[("t", l)], fcache[("fi", l)], l, LATS_1D, LONS_1D)[1] for l in lvls]
                    arr_val = np.mean(np.stack(divs, axis=0), axis=0)
            elif derived == "temp_adv_fronto":
                lvl = cfg["levelist"][0]
                tk, u, v = fcache.get(("t", lvl)), fcache.get(("u", lvl)), fcache.get(("v", lvl))
                if tk is not None and u is not None and v is not None:
                    arr_val, fronto = diag.compute_temp_advection_and_frontogenesis(tk, u, v, LATS_1D, LONS_1D)
                    c_levels = extract_contour_levels(fronto, cfg["contours"], {"coarsen_stride": 2, "blur_kernel": (5, 5), "blur_sigma": 1.0})
            elif derived == "sepv_layer":
                pb, pt = max(cfg["levelist"]), min(cfg["levelist"])
                if all(fcache.get((v, l)) is not None for v in ("t", "u", "v") for l in (pb, pt)):
                    arr_val = diag.compute_layer_sepv(
                        fcache[("t", pb)], fcache[("u", pb)], fcache[("v", pb)], pb,
                        fcache[("t", pt)], fcache[("u", pt)], fcache[("v", pt)], pt, LATS_1D, LONS_1D,
                    )
            elif derived == "theta_2pvu":
                lvls = [l for l in cfg["levelist"] if all(fcache.get((v, l)) is not None for v in ("t", "u", "v"))]
                if len(lvls) >= 3:
                    arr_val = diag.compute_2pvu_theta(
                        {l: fcache[("t", l)] for l in lvls},
                        {l: fcache[("u", l)] for l in lvls},
                        {l: fcache[("v", l)] for l in lvls},
                        lvls, LATS_1D, LONS_1D,
                    )

            if arr_val is not None:
                ready_frames[pid][step] = normalize_array(arr_val, cfg)
                if c_levels:
                    ready_contours[pid][step] = pack_step(c_levels)

    def _stash_sequential_inputs(step, fcache):
        pkt = {}
        if ("tot_prec", None) in fcache:
            pkt["tp"] = np.maximum(0.0, np.nan_to_num(fcache[("tot_prec", None)], nan=0.0))
        sg, sc = fcache.get(("snow_gsp", None)), fcache.get(("snow_con", None))
        if sg is not None or sc is not None:
            pkt["snow"] = np.maximum(0.0, np.nan_to_num(sg if sg is not None else 0.0, nan=0.0) + np.nan_to_num(sc if sc is not None else 0.0, nan=0.0)).astype(np.float32)
        rg, rc = fcache.get(("rain_gsp", None)), fcache.get(("rain_con", None))
        if rg is not None or rc is not None:
            pkt["rain"] = np.maximum(0.0, np.nan_to_num(rg if rg is not None else 0.0, nan=0.0) + np.nan_to_num(rc if rc is not None else 0.0, nan=0.0)).astype(np.float32)
        if ("h_snow", None) in fcache:
            pkt["sdepth_in"] = np.maximum(0.0, np.nan_to_num(fcache[("h_snow", None)], nan=0.0)) * 39.3701
        if any(k in param_cfgs for k in ("kuchera", "kuchera_6h", "kuchera_24h", "kuchera_48h")):
            td = {l: fcache[("t", l)] for l in (1000, 925, 850, 700, 600, 500) if ("t", l) in fcache}
            if td:
                pkt["slr"] = diag.compute_kuchera_slr(td)
        if any(k in param_cfgs for k in ("fzra", "fzra_6h", "fzra_24h", "fzra_48h")):
            pt = _derive_icon_ptype(fcache)
            if pt is not None:
                pkt["is_fzra"] = (pt == 3).astype(np.uint8)
        if "prate" in param_cfgs:
            pt = _derive_icon_ptype(fcache)
            if pt is not None:
                pkt["ptype"] = pt
            c_lvls = []
            if ("pmsl", None) in fcache:
                mslp_cfg = [c for c in param_cfgs["prate"]["contours"] if c.get("source") == "mslp"]
                c_lvls.extend(extract_contour_levels(fcache[("pmsl", None)] / 100.0, mslp_cfg, {"coarsen_stride": 4, "blur_kernel": (5, 5), "blur_sigma": 1.2}))
            if ("fi", 1000) in fcache and ("fi", 500) in fcache:
                th_cfg = [c for c in param_cfgs["prate"]["contours"] if c.get("source") == "thickness"]
                c_lvls.extend(extract_contour_levels((fcache[("fi", 500)] - fcache[("fi", 1000)]) / 98.0665, th_cfg, {"coarsen_stride": 4, "blur_kernel": (7, 7), "blur_sigma": 1.5}))
            if c_lvls:
                ready_contours["prate"][step] = pack_step(c_lvls)
        if "max_gust10" in param_cfgs:
            g = fcache.get(("vmax_10m", None))
            if g is None and ("u_10m", None) in fcache and ("v_10m", None) in fcache:
                g = np.hypot(fcache[("u_10m", None)], fcache[("v_10m", None)])
            if g is not None:
                pkt["gust"] = np.maximum(0.0, np.nan_to_num(g, nan=0.0)).astype(np.float32)
        if pkt:
            seq_cache[step] = pkt

    def _advance_frontier():
        nonlocal frontier_idx
        while frontier_idx < len(forecast_steps):
            st = forecast_steps[frontier_idx]
            if st in skipped_steps:
                frontier_idx += 1
                continue
            if st not in processed_steps:
                break
            pkt = seq_cache.pop(st, {})
            prev_st = forecast_steps[frontier_idx - 1] if frontier_idx > 0 else 0
            dt_h = max(1.0, float(st - prev_st))

            # Precip & prate
            cur_tp = pkt.get("tp")
            if st == 0 and cur_tp is None:
                cur_tp = np.zeros((GRID_H, GRID_W), dtype=np.float32)
            if cur_tp is not None:
                prev_tp = seq_state["prev_tp"]
                inc_tp = np.zeros_like(cur_tp) if (st == 0 or prev_tp is None) else np.maximum(0.0, cur_tp - prev_tp)
                seq_state["prev_tp"] = cur_tp
                seq_state["tp_hist"][st] = cur_tp
                if "prate" in param_cfgs and st > 0:
                    rate_in_hr = (inc_tp * 0.0393701) / dt_h
                    ready_frames["prate"][st] = normalize_array(rate_in_hr, param_cfgs["prate"])
                    if "ptype" in pkt:
                        ready_ptype[st] = pkt["ptype"]
                if "tp" in param_cfgs:
                    ready_frames["tp"][st] = normalize_array(cur_tp, param_cfgs["tp"])
                for pid in ("tp_6h", "tp_24h", "tp_5d_anom", "tp_7d_anom"):
                    if pid not in param_cfgs:
                        continue
                    iv = param_cfgs[pid]["interval_hours"]
                    cands = [s for s in seq_state["tp_hist"] if s <= st - iv]
                    anchor = max(cands) if cands else (0 if 0 in seq_state["tp_hist"] else None)
                    base = seq_state["tp_hist"][anchor] if anchor is not None else 0.0
                    diff_mm = np.maximum(0.0, cur_tp - base)
                    if param_cfgs[pid].get("is_anomaly"):
                        span_h = max(1, st - (anchor or 0))
                        clim_mm = get_climatology_grid(param_cfgs[pid]["clim_key"], target_date, chosen_run, st)
                        if span_h < iv:
                            clim_mm = clim_mm * (span_h / float(iv))
                        ready_frames[pid][st] = normalize_array((diff_mm - clim_mm) * 0.0393701, param_cfgs[pid])
                    else:
                        ready_frames[pid][st] = normalize_array(diff_mm, param_cfgs[pid])
                # Prune history older than 174h
                for old in [s for s in list(seq_state["tp_hist"]) if s < st - 174]:
                    del seq_state["tp_hist"][old]

            # Snow & Kuchera
            cur_sn = pkt.get("snow")
            if st == 0 and cur_sn is None and any(k.startswith(("asnow", "kuchera")) for k in param_cfgs):
                cur_sn = np.zeros((GRID_H, GRID_W), dtype=np.float32)
            if cur_sn is not None:
                prev_sn = seq_state["prev_snow"]
                inc_sn = np.zeros_like(cur_sn) if (st == 0 or prev_sn is None) else np.maximum(0.0, cur_sn - prev_sn)
                seq_state["prev_snow"] = cur_sn
                seq_state["snow_hist"][st] = cur_sn
                if "asnow" in param_cfgs:
                    ready_frames["asnow"][st] = normalize_array(cur_sn, param_cfgs["asnow"])
                for pid in ("asnow_6h", "asnow_24h", "asnow_48h"):
                    if pid in param_cfgs:
                        iv = param_cfgs[pid]["interval_hours"]
                        cands = [s for s in seq_state["snow_hist"] if s <= st - iv]
                        base = seq_state["snow_hist"][max(cands)] if cands else 0.0
                        ready_frames[pid][st] = normalize_array(np.maximum(0.0, cur_sn - base), param_cfgs[pid])
                if any(k.startswith("kuchera") for k in param_cfgs):
                    slr = pkt.get("slr", 10.0)
                    if seq_state["cum_kuchera"] is None:
                        seq_state["cum_kuchera"] = np.zeros((GRID_H, GRID_W), dtype=np.float32)
                    seq_state["cum_kuchera"] = seq_state["cum_kuchera"] + (inc_sn * 0.0393701) * slr
                    seq_state["kuch_hist"][st] = seq_state["cum_kuchera"].copy()
                    if "kuchera" in param_cfgs:
                        ready_frames["kuchera"][st] = normalize_array(seq_state["cum_kuchera"], param_cfgs["kuchera"])
                    for pid in ("kuchera_6h", "kuchera_24h", "kuchera_48h"):
                        if pid in param_cfgs:
                            iv = param_cfgs[pid]["interval_hours"]
                            cands = [s for s in seq_state["kuch_hist"] if s <= st - iv]
                            base = seq_state["kuch_hist"][max(cands)] if cands else 0.0
                            ready_frames[pid][st] = normalize_array(np.maximum(0.0, seq_state["cum_kuchera"] - base), param_cfgs[pid])
                for old in [s for s in list(seq_state["snow_hist"]) if s < st - 54]:
                    del seq_state["snow_hist"][old]
                for old in [s for s in list(seq_state["kuch_hist"]) if s < st - 54]:
                    del seq_state["kuch_hist"][old]

            # Snow Depth Change
            cur_sd = pkt.get("sdepth_in")
            if cur_sd is not None:
                if seq_state["base_sdepth"] is None:
                    seq_state["base_sdepth"] = cur_sd.copy()
                seq_state["sd_hist"][st] = cur_sd
                if "sdepth" in param_cfgs:
                    ready_frames["sdepth"][st] = normalize_array(np.maximum(0.0, cur_sd - seq_state["base_sdepth"]), param_cfgs["sdepth"])
                for pid in ("sdepth_6h", "sdepth_24h", "sdepth_48h"):
                    if pid in param_cfgs:
                        iv = param_cfgs[pid]["interval_hours"]
                        cands = [s for s in seq_state["sd_hist"] if s <= st - iv]
                        base = seq_state["sd_hist"][max(cands)] if cands else seq_state["base_sdepth"]
                        ready_frames[pid][st] = normalize_array(np.maximum(0.0, cur_sd - base), param_cfgs[pid])
                for old in [s for s in list(seq_state["sd_hist"]) if s < st - 54]:
                    del seq_state["sd_hist"][old]

            # Freezing Rain
            cur_rn = pkt.get("rain")
            if st == 0 and cur_rn is None and any(k.startswith("fzra") for k in param_cfgs):
                cur_rn = np.zeros((GRID_H, GRID_W), dtype=np.float32)
            if cur_rn is not None and any(k.startswith("fzra") for k in param_cfgs):
                prev_rn = seq_state["prev_rain"]
                inc_rn = np.zeros_like(cur_rn) if (st == 0 or prev_rn is None) else np.maximum(0.0, cur_rn - prev_rn)
                seq_state["prev_rain"] = cur_rn
                if seq_state["cum_fzra"] is None:
                    seq_state["cum_fzra"] = np.zeros((GRID_H, GRID_W), dtype=np.float32)
                mask = pkt.get("is_fzra", 0)
                seq_state["cum_fzra"] = seq_state["cum_fzra"] + (inc_rn * 0.0393701) * mask
                seq_state["fzra_hist"][st] = seq_state["cum_fzra"].copy()
                if "fzra" in param_cfgs:
                    ready_frames["fzra"][st] = normalize_array(seq_state["cum_fzra"], param_cfgs["fzra"])
                for pid in ("fzra_6h", "fzra_24h", "fzra_48h"):
                    if pid in param_cfgs:
                        iv = param_cfgs[pid]["interval_hours"]
                        cands = [s for s in seq_state["fzra_hist"] if s <= st - iv]
                        base = seq_state["fzra_hist"][max(cands)] if cands else 0.0
                        ready_frames[pid][st] = normalize_array(np.maximum(0.0, seq_state["cum_fzra"] - base), param_cfgs[pid])
                for old in [s for s in list(seq_state["fzra_hist"]) if s < st - 54]:
                    del seq_state["fzra_hist"][old]

            # Max Gust
            g = pkt.get("gust")
            if g is not None and "max_gust10" in param_cfgs:
                seq_state["max_gust"] = g.copy() if seq_state["max_gust"] is None else np.maximum(seq_state["max_gust"], g)
                ready_frames["max_gust10"][st] = normalize_array(seq_state["max_gust"], param_cfgs["max_gust10"])

            frontier_idx += 1

    def _seal_chunk(chunk_idx):
        chunk_steps = chunk_plan[chunk_idx]
        staging = os.path.join(RAW_STAGE_DIR, f"stage_{batch_label}_c{chunk_idx}")
        if os.path.exists(staging):
            shutil.rmtree(staging, ignore_errors=True)
        os.makedirs(staging, exist_ok=True)
        gz_jobs = []

        for pid, cfg in param_cfgs.items():
            patterns = cfg["filename_patterns"]
            steps_ok = [s for s in chunk_steps if s in ready_frames[pid]]
            if not steps_ok:
                continue
            frames = [ready_frames[pid].pop(s) for s in steps_ok]
            vol = np.stack(frames, axis=0).astype(np.uint8)
            vfname = patterns["volume"].format(model=MODEL_NAME, param=pid, date=target_date, run=chosen_run, chunk_idx=chunk_idx)
            gz_jobs.append((os.path.join(staging, vfname), vol.tobytes()))

            c_entry = {"file": vfname, "forecast_steps": steps_ok, "frame_count": len(steps_ok)}
            if pid == "prate":
                pts = [ready_ptype.pop(s, None) for s in steps_ok]
                if all(p is not None for p in pts):
                    pfname = vfname.replace("_volume_", "_ptype_volume_")
                    gz_jobs.append((os.path.join(staging, pfname), np.stack(pts, axis=0).astype(np.uint8).tobytes()))
                    c_entry["ptype_file"] = pfname
            manifest_chunks[pid].append(c_entry)

            # Cumulative versioned contours (_c{chunk_idx}.bin.gz)
            if ready_contours[pid]:
                cb = assemble_contour_file(ready_contours[pid])
                cg = gzip.compress(cb, compresslevel=GZIP_LEVEL)
                if len(cg) >= 100:
                    rc_name = patterns["run_contours"].format(model=MODEL_NAME, param=pid, date=target_date, run=chosen_run)
                    rb_name = rc_name.replace(".json", f"_c{chunk_idx}.bin.gz")
                    mc = {
                        "model": MODEL_NAME, "parameter": pid, "run": f"{chosen_run}z", "date": target_date,
                        "binary": {"format": CONTOUR_FORMAT, "scale": CONTOUR_COORD_SCALE, "file": rb_name},
                        "steps": {
                            str(st): {
                                "type": "FeatureCollection",
                                "features": [{"type": "Feature", "geometry": {"type": "MultiLineString", "coordinates": []}, "properties": pr} for pr in ready_contours[pid][st]["props"]]
                            }
                            for st in sorted(ready_contours[pid])
                        },
                    }
                    with open(os.path.join(staging, rb_name), "wb") as f:
                        f.write(cg)
                    for fname in (rc_name, patterns["latest_contours"].format(model=MODEL_NAME, param=pid)):
                        with open(os.path.join(staging, fname), "w") as f:
                            json.dump(mc, f, separators=(",", ":"))

            total_f = sum(c["frame_count"] for c in manifest_chunks[pid])
            manifest = {
                "model": MODEL_NAME, "parameter": pid, "name": cfg["name"], "unit": cfg["unit"],
                "scaling": cfg["scaling"], "run": f"{chosen_run}z", "date": target_date, "init_time": init_time_iso,
                "type": "volume_chunked", "total_frames": total_f, "frame_width": GRID_W, "frame_height": GRID_H,
                "temp_min_k": cfg["scaling"].get("min_val", 0.0), "temp_max_k": cfg["scaling"].get("max_val", 255.0),
                "chunks": manifest_chunks[pid],
                "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat() + "Z",
            }
            for fname in (
                patterns["run_manifest"].format(model=MODEL_NAME, param=pid, date=target_date, run=chosen_run),
                patterns["latest_manifest"].format(model=MODEL_NAME, param=pid),
            ):
                with open(os.path.join(staging, fname), "w") as f:
                    json.dump(manifest, f, indent=2)

        def _gz_write(item):
            path, raw = item
            with open(path, "wb") as f:
                f.write(gzip.compress(raw, compresslevel=GZIP_LEVEL))

        with concurrent.futures.ThreadPoolExecutor(max_workers=GZIP_THREADS) as pool:
            list(pool.map(_gz_write, gz_jobs))

        upload_folder_to_bucket(staging, label=f"{batch_label}_c{chunk_idx} (F{chunk_steps[0]:03d}-F{chunk_steps[-1]:03d})")
        shutil.rmtree(staging, ignore_errors=True)
        sealed_chunks.add(chunk_idx)

    # Main live loop
    last_progress = time.monotonic()
    last_heartbeat = 0.0

    while len(processed_steps | skipped_steps) < len(forecast_steps):
        avail_steps = list_available_icon_steps(target_date, chosen_run)
        todo = [s for s in forecast_steps if s in avail_steps and s not in processed_steps and s not in skipped_steps]
        now = time.monotonic()

        if todo:
            for st in todo:
                t_s = time.perf_counter()
                specs = collect_needed_fields(param_cfgs, st, avail_dwd_vars)
                fcache = download_hour_fields(target_date, chosen_run, st, specs, nn_idx)
                if not fcache:
                    continue
                _compute_independent(st, fcache)
                _stash_sequential_inputs(st, fcache)
                processed_steps.add(st)
                last_progress = time.monotonic()
                _advance_frontier()
                n_ok = sum(1 for p in param_cfgs if st in ready_frames[p])
                print(f"  ⚡ [{batch_label}] F{st:03d} done ({n_ok}/{len(param_cfgs)} params, {time.perf_counter()-t_s:.1f}s) | {len(processed_steps)}/{len(forecast_steps)}", flush=True)

                # Seal any completed chunk in order
                for ci, csteps in enumerate(chunk_plan):
                    if ci in sealed_chunks:
                        continue
                    if all((s in processed_steps or s in skipped_steps) for s in csteps):
                        max_c_idx = forecast_steps.index(csteps[-1])
                        if frontier_idx > max_c_idx:
                            _seal_chunk(ci)
                    else:
                        break
        else:
            # Skip any middle gap if later hours have been sitting for > GAP_SKIP_SEC
            if avail_steps:
                max_avail = max(avail_steps)
                for s in forecast_steps:
                    if s < max_avail and s not in processed_steps and s not in skipped_steps:
                        first_seen_later.setdefault(s, now)
                        if now - first_seen_later[s] >= GAP_SKIP_SEC:
                            print(f"  ⚠️ [{batch_label}] Skipping missing gap F{s:03d} after {GAP_SKIP_SEC}s", flush=True)
                            skipped_steps.add(s)
                            _advance_frontier()
            timeout_limit = INITIAL_WAIT_TIMEOUT_SEC if not processed_steps else STALL_TIMEOUT_SEC
            idle = now - last_progress
            if now - last_heartbeat >= 60.0:
                print(f"  ⏳ [{batch_label}] Waiting on ICON {target_date} {chosen_run}z ({len(processed_steps)}/{len(forecast_steps)}, idle {idle:.0f}s/{timeout_limit}s)", flush=True)
                last_heartbeat = now
            if idle >= timeout_limit:
                print(f"  ⏰ [{batch_label}] Wait limit reached ({len(processed_steps)}/{len(forecast_steps)}); flushing partial chunks.", flush=True)
                break
            time.sleep(POLL_INTERVAL_SEC)

    # Flush any remaining chunks with data
    _advance_frontier()
    for ci, csteps in enumerate(chunk_plan):
        if ci not in sealed_chunks and any(s in ready_frames[p] for p in param_cfgs for s in csteps):
            _seal_chunk(ci)

    if run_prune:
        prune_bucket_runs(RETENTION_DAYS)
    print(f"\n🎉 [{batch_label}] ICON Global pipeline complete ({len(processed_steps)}/{len(forecast_steps)} steps)!", flush=True)


if __name__ == "__main__":
    target_params = []
    custom_run = None
    custom_date = None
    run_prune = False
    batch_label = "batch"

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--run" and i + 1 < len(args):
            custom_run = args[i + 1]; i += 2
        elif args[i] == "--date" and i + 1 < len(args):
            custom_date = args[i + 1]; i += 2
        elif args[i] == "--label" and i + 1 < len(args):
            batch_label = args[i + 1]; i += 2
        elif args[i] == "--prune":
            run_prune = True; i += 1
        elif args[i] == "--no-prune":
            run_prune = False; i += 1
        else:
            target_params.append(args[i]); i += 1

    if not target_params:
        target_params = list(load_all_parameter_configs().keys())
    run_h, run_d = resolve_run_cycle(custom_run, custom_date)
    run_live_batch(target_params, run_d, run_h, batch_label=batch_label, run_prune=run_prune)
