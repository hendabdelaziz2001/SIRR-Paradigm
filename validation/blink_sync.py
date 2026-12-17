"""Cross-computer alignment check with spontaneous blinks (EEG on PC1 versus webcam on PC2).

EEG blinks: peaks of the mean of Fp1 and Fp2, band-pass 0.5-15 Hz, exceeding the median by five robust SD
(1.4826 x median absolute deviation), at least 300 ms apart and 50-600 ms wide.
Webcam blinks: periods flagged as blinks in the eye-tracking stream (eye aspect ratio of both eyes < 0.15),
each timed at the minimum of the eye aspect ratio, provided that the face was detected throughout.
Blinks are matched one-to-one as mutual nearest neighbours within +/-500 ms; lags deviating from the median by
more than 3 robust SD are excluded. Criterion: lag SD < 33 ms (one webcam frame at 30 frames/s).
The analysis is repeated with pyxdf jitter correction for comparison.

Usage:
    python blink_sync.py session1.xdf [session2.xdf ...] -o blink_sync.json
"""
import argparse
import json
import os

import numpy as np
import pyxdf
from scipy.signal import butter, filtfilt, find_peaks

EYE_STREAM = "EyeTracking_Data"   # channels: gaze x, gaze y, iris proxy, EAR, blink, fixation, face, velocity
FP_CHANNELS = [0, 2]              # Fp1 and Fp2 in the eego channel order
MAXLAG = 0.5                      # s


def detect(eeg, eye):
    X = np.asarray(eeg["time_series"], float)
    te = np.asarray(eeg["time_stamps"], float)
    fs = float(eeg["info"]["nominal_srate"][0])
    sig = X[:, FP_CHANNELS].mean(axis=1)
    b, a = butter(2, [0.5, 15], btype="band", fs=fs)
    sig = filtfilt(b, a, sig - np.median(sig))
    if np.percentile(sig, 0.1) < -np.percentile(sig, 99.9):   # make blinks positive
        sig = -sig
    mad = np.median(np.abs(sig - np.median(sig))) * 1.4826
    pk, _ = find_peaks(sig, height=np.median(sig) + 5 * mad, distance=int(0.3 * fs),
                       width=(int(0.05 * fs), int(0.6 * fs)))
    E = np.asarray(eye["time_series"], float)
    tc = np.asarray(eye["time_stamps"], float)
    ear, blink, face = E[:, 3], E[:, 4], E[:, 6]
    on = np.where(np.diff((blink > 0.5).astype(int)) == 1)[0] + 1
    off = np.where(np.diff((blink > 0.5).astype(int)) == -1)[0] + 1
    t_cam = []
    for o in on:
        f = off[off > o]
        if not len(f):
            break
        seg = slice(max(o - 3, 0), min(f[0] + 3, len(ear)))
        if np.all(face[seg] > 0.5) and len(ear[seg]):
            t_cam.append(tc[seg][np.argmin(ear[seg])])
    return te[pk], np.asarray(t_cam)


def nearest(src, ref):
    j = np.clip(np.searchsorted(ref, src), 1, len(ref) - 1)
    return np.where(np.abs(ref[j] - src) < np.abs(ref[j - 1] - src), j, j - 1)


def match(t_eeg, t_cam):
    ce = nearest(t_cam, t_eeg)
    ec = nearest(t_eeg, t_cam)
    k = np.arange(len(t_cam))
    ok = (ec[ce] == k) & (np.abs(t_eeg[ce] - t_cam) <= MAXLAG)
    return ce[ok], k[ok]


def summary(t_eeg, t_cam):
    ie, ic = match(t_eeg, t_cam)
    lags = (t_eeg[ie] - t_cam[ic]) * 1e3
    tt = t_cam[ic]
    o = np.argsort(tt)
    lags, tt = lags[o], tt[o]
    med = np.median(lags)
    keep = np.abs(lags - med) <= 3 * 1.4826 * np.median(np.abs(lags - med))
    core = lags[keep]
    return {"n_eeg_blinks": int(len(t_eeg)), "n_cam_blinks": int(len(t_cam)),
            "n_matched": int(len(lags)), "n_retained": int(keep.sum()),
            "lag_median_ms": round(float(med), 1), "lag_sd_ms": round(float(core.std(ddof=1)), 1),
            "pct_outliers": round(100 * (1 - keep.mean()), 1),
            "lag_drift_ms_per_h": round(float(np.polyfit((tt[keep] - tt[0]) / 3600, core, 1)[0]), 1),
            "criterion_sd_lt_33ms": bool(core.std(ddof=1) < 33)}


def check(path):
    r = {}
    for dejitter in (False, True):
        st, _ = pyxdf.load_xdf(path, synchronize_clocks=True, dejitter_timestamps=dejitter,
                               select_streams=[{"type": "EEG"}, {"name": EYE_STREAM}])
        eeg = next(s for s in st if s["info"]["type"][0] == "EEG")
        eye = next(s for s in st if s["info"]["name"][0] == EYE_STREAM)
        r["dejittered" if dejitter else "as_recorded"] = summary(*detect(eeg, eye))
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("xdf", nargs="+")
    ap.add_argument("-o", "--out", default="blink_sync.json")
    a = ap.parse_args()
    res = {}
    for f in a.xdf:
        print("checking", f, flush=True)
        res[os.path.basename(f)] = check(f)
        print(json.dumps(res[os.path.basename(f)]["as_recorded"]), flush=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print("written", a.out)


if __name__ == "__main__":
    main()
