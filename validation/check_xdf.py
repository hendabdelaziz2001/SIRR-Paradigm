"""Synchronization and data-integrity check of one or more SIRR recordings (XDF files).

For every recording it reports:
  * per continuous stream: nominal and effective sampling rate, deviation, gaps
    (inter-sample intervals > 2/fs) and the estimated proportion of missing samples,
    100 * (fs*T - (N - 1)) / (fs*T), with N samples and T the time between the first and last timestamps;
  * per stream: LSL clock-offset statistics (SD, residual SD after a linear fit, range, drift);
  * markers: phase counts of the 24 question trials and, for each redundant marker stream,
    the number of markers and the timestamp difference from the task marker stream.

Timestamps are used as recorded (clock synchronization on, no jitter correction).

Usage:
    python check_xdf.py session1.xdf [session2.xdf ...] -o integrity.json
"""
import argparse
import json
import os
from collections import Counter

import numpy as np
import pyxdf

TASK_MARKERS = "PsychoPy_Markers"                                   # task marker stream
COPIES = ["VoiceMarkers", "EyeTrackingMarkers", "GSR_Markers"]      # redundant copies kept by the sensor modules


def first(info, key, default=""):
    v = info.get(key, default)
    return v[0] if isinstance(v, list) and v else v


def stream_stats(s):
    info = s["info"]
    srate = float(first(info, "nominal_srate", 0) or 0)
    ts = np.asarray(s["time_stamps"], float)
    d = {"type": first(info, "type"), "hostname": first(info, "hostname"),
         "channels": int(first(info, "channel_count", 0) or 0), "nominal_srate": srate, "n_samples": int(len(ts))}
    if len(ts) > 1:
        dur = ts[-1] - ts[0]
        d["duration_s"] = round(dur, 2)
        if srate > 0:
            eff = (len(ts) - 1) / dur
            dt = np.diff(ts)
            d.update({"effective_srate": round(eff, 3),
                      "srate_dev_pct": round(100 * (eff - srate) / srate, 3),
                      "n_gaps": int((dt > 2.0 / srate).sum()),
                      "max_interval_s": round(float(dt.max()), 4),
                      "missing_pct_est": round(100 * max(0.0, srate * dur - (len(ts) - 1)) / (srate * dur), 3)})
    ct, cv = s.get("clock_times"), s.get("clock_values")
    if ct is not None and len(ct) > 2:
        ct, cv = np.asarray(ct, float), np.asarray(cv, float)
        ok = np.abs(cv - np.median(cv)) < 1.0          # drop invalid measurements (e.g. a 0 at stream start)
        ct, cv = ct[ok], cv[ok]
        p = np.polyfit(ct - ct[0], cv, 1)
        resid = cv - np.polyval(p, ct - ct[0])
        d["clock_offset"] = {"n": int(len(cv)), "n_excluded": int((~ok).sum()),
                             "sd_ms": round(1e3 * cv.std(ddof=1), 3),
                             "resid_sd_ms": round(1e3 * resid.std(ddof=1), 3),
                             "range_ms": round(1e3 * (cv.max() - cv.min()), 3),
                             "drift_ms_per_h": round(1e3 * p[0] * 3600, 3)}
    return d


def marker_stats(markers):
    task = markers.get(TASK_MARKERS)
    if task is None:
        return {"error": f"no stream named {TASK_MARKERS}"}
    codes = [c for _, c in task]
    t = {}
    for tt, c in task:
        t.setdefault(c, []).append(tt)
    trial = [int(c) for c in codes if c.isdigit() and 300 <= int(c) < 999]   # 999 = end of experiment
    out = {"n_task_markers": len(codes),
           "trial_phase_counts": {str(k): v for k, v in sorted(Counter(c % 10 for c in trial).items())},
           "redundant_streams": {}}
    for name in COPIES:
        v = markers.get(name)
        if v is None:
            out["redundant_streams"][name] = {"error": "stream not found"}
            continue
        r = {"n_markers": len(v), "same_count_as_task": len(v) == len(task)}
        if len(v) == len(task):
            # the copies receive the same markers in the same order (the GSR copy stores text labels)
            lag = (np.array([tt for tt, _ in v]) - np.array([tt for tt, _ in task])) * 1e3
            r.update({"lag_mean_ms": round(float(lag.mean()), 3), "lag_max_abs_ms": round(float(np.abs(lag).max()), 3)})
        out["redundant_streams"][name] = r
    return out


def check(path):
    streams, _ = pyxdf.load_xdf(path, synchronize_clocks=True, dejitter_timestamps=False, handle_clock_resets=True)
    rec = {"streams": {}, "markers": None}
    markers = {}
    for s in streams:
        name = first(s["info"], "name")
        rec["streams"][name] = stream_stats(s)
        if name == TASK_MARKERS or name in COPIES:
            markers[name] = [(float(tt), str(x[0]) if isinstance(x, (list, np.ndarray)) else str(x))
                             for tt, x in zip(s["time_stamps"], s["time_series"])]
    rec["markers"] = marker_stats(markers)
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("xdf", nargs="+")
    ap.add_argument("-o", "--out", default="integrity.json")
    a = ap.parse_args()
    res = {}
    for f in a.xdf:
        print("checking", f, flush=True)
        res[os.path.basename(f)] = check(f)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print("written", a.out)


if __name__ == "__main__":
    main()
