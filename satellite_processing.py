"""
FLOODLENS — Shared Daily Satellite Mosaic & Granule Verification Module

Unifies data_fetcher.py (upazila) and union_fetcher.py (ADM4 unions) on one
deterministic OPERA DSWx-S1 daily mosaicking policy:
  Priority: open_water (1) = 5 > inundated_veg (3) = 4 > not_water (0) = 3
            > other_lt250 = 2 > masked_ge250 (250/251/>=252) = 1

Masking `prio` by `wtr.mask()` ensures swath-edge fill never overrides a real
pixel (including HAND or layover/shadow masks), and `qualityMosaic("prio")`
keeps `CONF_Confidence` bound to the exact same winning pixel as `WTR_Water_classification`.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import ee

OPERA_COLLECTION = "OPERA/DSWX/L3_V1/S1"
WTR_BAND = "WTR_Water_classification"
CONF_BAND = "CONF_Confidence"
MOSAIC_METHOD = (
    "qualityMosaic_prio_v1 "
    "(open_water=5 > inund_veg=4 > not_water=3 > other_lt250=2 > masked_ge250=1)"
)

_ORBIT_PROP_KEYS = (
    "orbit_pass",
    "ORBIT_PASS_DIRECTION",
    "PASS_DIRECTION",
    "ORBIT_DIRECTION",
    "relative_orbit_number",
    "relativeOrbitNumber",
    "orbitNumber_start",
)


def classify_pass_slot(hhmm: Optional[int]) -> str:
    if hhmm is None:
        return "Unknown"
    if 1150 <= hhmm <= 1159:
        return "~11:57 UTC (Variable)"
    if 1200 <= hhmm <= 1210:
        return "~12:05 UTC (Consistent)"
    if 2340 <= hhmm <= 2351:
        return "~23:48 UTC (Consistent)"
    if 2352 <= hhmm <= 2359:
        return "~23:56 UTC (Variable)"
    return f"Other ({hhmm:04d})"


def _parse_granule_record(feat: Dict[str, Any]) -> Dict[str, Any]:
    props = feat.get("properties") or {}
    gid = str(props.get("system:index") or feat.get("id") or "").split("/")[-1]

    ts_ms = props.get("system:time_start")
    acq_time_utc: Optional[str] = None
    hhmm: Optional[int] = None
    if ts_ms is not None:
        dt = datetime.fromtimestamp(float(ts_ms) / 1000.0, tz=timezone.utc)
        acq_time_utc = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        hhmm = int(dt.strftime("%H%M"))
    else:
        m_time = re.search(r"T(\d{2})(\d{2})(\d{2})Z", gid)
        if m_time:
            hhmm = int(m_time.group(1) + m_time.group(2))
            acq_time_utc = f"T{m_time.group(1)}:{m_time.group(2)}:{m_time.group(3)}Z"

    m_plat = re.search(r"_(S1[A-Z])(?:\b|_)", gid)
    platform = (
        m_plat.group(1)
        if m_plat
        else str(props.get("platform") or props.get("PLATFORM") or "Unknown")
    )

    pass_slot = classify_pass_slot(hhmm)
    orbit_bits = [
        f"{k}={props[k]}" for k in _ORBIT_PROP_KEYS if props.get(k) not in (None, "")
    ]
    orbit_pass = "; ".join(orbit_bits) if orbit_bits else pass_slot

    return {
        "granule_id": gid,
        "acquisition_time_utc": acq_time_utc or "Unknown",
        "hhmm": hhmm,
        "platform": platform,
        "pass_slot": pass_slot,
        "orbit_pass": orbit_pass,
    }


def _passes_compatible(records: List[Dict[str, Any]]) -> bool:
    if len(records) <= 1:
        return True
    slots = {r["pass_slot"] for r in records if r["pass_slot"] != "Unknown"}
    if len(slots) > 1:
        return False
    hhmms = sorted(r["hhmm"] for r in records if r["hhmm"] is not None)
    if len(hhmms) >= 2:
        mins = [(h // 100) * 60 + (h % 100) for h in hhmms]
        if (mins[-1] - mins[0]) > 25:
            return False
    return True


def _add_priority_bands(img: ee.Image) -> ee.Image:
    wtr = img.select(WTR_BAND)
    conf = img.select(CONF_BAND)
    prio = (
        ee.Image(1)
        .where(wtr.lt(250), 2)
        .where(wtr.eq(0), 3)
        .where(wtr.eq(3), 4)
        .where(wtr.eq(1), 5)
        .updateMask(wtr.mask())
        .rename("prio")
    )
    return wtr.addBands(conf).addBands(prio)


def build_daily_mosaic(
    obs_date: str,
    region: ee.Geometry,
    pass_filter: Optional[str] = None,
    collection: Optional[ee.ImageCollection] = None,
    collection_id: str = OPERA_COLLECTION,
    allow_empty: bool = False,
) -> Tuple[Optional[ee.Image], Dict[str, Any]]:
    """
    Build a deterministic same-day mosaic over `region` and return `(mosaic, metadata)`.
    Preserves `WTR_Water_classification` and `CONF_Confidence` from the same winning pixel.
    """
    dt_start = datetime.strptime(obs_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    dt_end = dt_start + timedelta(days=1)

    base_col = collection if collection is not None else ee.ImageCollection(collection_id)
    day_col = (
        base_col.filterBounds(region)
        .filterDate(dt_start.strftime("%Y-%m-%d"), dt_end.strftime("%Y-%m-%d"))
        .sort("system:time_start")
    )

    info = day_col.limit(50).getInfo() or {}
    features = info.get("features") or []
    records = [_parse_granule_record(f) for f in features]

    processing_ts = datetime.now(timezone.utc).isoformat(timespec="seconds")

    if pass_filter:
        needle = pass_filter.strip().lower()
        records = [
            r
            for r in records
            if needle in r["pass_slot"].lower()
            or needle in r["orbit_pass"].lower()
            or needle in r["granule_id"].lower()
            or (r["hhmm"] is not None and needle in f"{r['hhmm']:04d}")
        ]
        if records:
            keep_ids = [r["granule_id"] for r in records]
            day_col = day_col.filter(ee.Filter.inList("system:index", keep_ids))

    if not records:
        empty_meta = {
            "obs_date": obs_date,
            "acquisition_time_utc": None,
            "acquisition_times_utc": [],
            "platform": None,
            "platforms": [],
            "orbit_pass": None,
            "orbit_passes": [],
            "pass_compatible": True,
            "pass_filter": pass_filter,
            "granule_count": 0,
            "granule_ids": [],
            "first_granule_id": "",
            "mosaic_method": MOSAIC_METHOD,
            "processing_timestamp_utc": processing_ts,
        }
        if allow_empty:
            return None, empty_meta
        extra = f" (pass_filter={pass_filter!r})" if pass_filter else ""
        raise ValueError(
            f"No {collection_id} granules found over region on {obs_date} UTC{extra}."
        )

    compatible = _passes_compatible(records)
    granule_ids = [r["granule_id"] for r in records]
    acq_times = [r["acquisition_time_utc"] for r in records]
    platforms = sorted({r["platform"] for r in records})
    orbit_passes = sorted({r["orbit_pass"] for r in records})

    mosaic = day_col.map(_add_priority_bands).qualityMosaic("prio")

    meta: Dict[str, Any] = {
        "obs_date": obs_date,
        "acquisition_time_utc": acq_times[0],
        "acquisition_times_utc": acq_times,
        "platform": ", ".join(platforms),
        "platforms": platforms,
        "orbit_pass": " | ".join(orbit_passes),
        "orbit_passes": orbit_passes,
        "pass_compatible": compatible,
        "pass_filter": pass_filter,
        "granule_count": len(records),
        "granule_ids": granule_ids,
        "first_granule_id": granule_ids[0],
        "mosaic_method": MOSAIC_METHOD,
        "processing_timestamp_utc": processing_ts,
    }
    return mosaic, meta