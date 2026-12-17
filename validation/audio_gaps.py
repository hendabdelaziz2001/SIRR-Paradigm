"""Audio stream: lost blocks in the transmitted (LSL) audio of SIRR recordings.

d(i) = arrival time of sample i - i/16000. A slow sound-card clock gives a straight line; a lost block gives a
permanent upward step equal to the audio lost. For every arrival gap > 100 ms the step in the lower envelope of
d (3 s before versus 3 s after) is reported, with the last task marker before the gap. Response timing in SIRR
is read from the locally saved WAV file, which does not depend on the transmitted stream.

Usage:
    python audio_gaps.py session1.xdf [session2.xdf ...] -o audio_gaps.json
"""
import argparse
import json
import os

import numpy as np
import pyxdf

AUDIO, MARKERS, FS = "VoiceAudio", "PsychoPy_Markers", 16000.0


def check(path):
    st, _ = pyxdf.load_xdf(path, synchronize_clocks=True, dejitter_timestamps=False,
                           select_streams=[{"name": AUDIO}, {"name": MARKERS}])
    S = {s["info"]["name"][0]: s for s in st}
    t = np.asarray(S[AUDIO]["time_stamps"], float)
    mk = S[MARKERS]
    codes = [str(v[0]) for v in mk["time_series"]]
    tm = np.asarray(mk["time_stamps"], float)
    d = t - t[0] - np.arange(len(t)) / FS
    dt = np.diff(t)
    gaps = []
    for g in np.where(dt > 0.1)[0]:
        w0 = d[max(0, g - int(3 * FS)):g + 1].min()
        w1 = d[g + 1:g + 1 + int(3 * FS)].min()
        j = np.searchsorted(tm, t[g]) - 1
        gaps.append({"t_min": round((t[g] - t[0]) / 60, 2), "gap_ms": round(dt[g] * 1e3),
                     "lost_ms": round((w1 - w0) * 1e3), "last_marker": codes[j] if j >= 0 else None})
    dur = t[-1] - t[0]
    lost = sum(x["lost_ms"] for x in gaps)
    return {"duration_s": round(dur, 1), "gaps": gaps, "total_lost_ms": lost,
            "lost_pct": round(100 * lost / 1e3 / dur, 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("xdf", nargs="+")
    ap.add_argument("-o", "--out", default="audio_gaps.json")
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
