"""
Bench run: effect of the concurrent acquisition modules on PsychoPy frame timing.

Runs the same trial-like display cycle twice on PC2, with the same window
settings as main_experiment.py:
  A) modules OFF  - PsychoPy only
  B) modules ON   - GSR (serial thread), voice (microphone thread) and the
                    webcam eye tracker (MediaPipe threads) running, configured
                    exactly as in a real session
Each cycle: fixation 1.0 s -> question text 5.0 s -> blank ITI 4.0 s, with a
marker pushed at every phase onset (as in the experiment).

Outputs (bench_results/):
  frame_intervals_A.csv, frame_intervals_B.csv  - every frame interval (ms)
  bench_summary.json                            - summary per condition
Criterion (predefined): difference in mean frame interval between A and B
smaller than one frame, and dropped frames < 1% in B.

The experiment code is imported but NOT modified. No participant is needed;
connect the Arduino (GSR), microphone and webcam on PC2. EEG is not needed.

Usage (from this folder, in the PsychoPy environment):
    python bench_frame_timing.py                 # 30 cycles per condition (~5 min each)
    python bench_frame_timing.py --cycles 10     # quick test
    python bench_frame_timing.py --no-gsr        # if the Arduino is not connected
Press Escape to abort.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

EXP_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiment")
sys.path.insert(0, EXP_DIR)

from psychopy import visual, core, event          # noqa: E402
import pylsl                                      # noqa: E402
from main_experiment import CFG, ar               # noqa: E402  (import only; main() is not run)
from gsr_module import start_gsr, stop_gsr, send_gsr_marker            # noqa: E402
from voice_module import start_voice, stop_voice, send_voice_marker    # noqa: E402
from psychopy_eeg_eye_tracker import EEG_EyeTracker                    # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "bench_results")
SAMPLE_Q = "ماذا حدث في الغرفة منذ البداية وبالترتيب؟"
FIX_DUR, Q_DUR, ITI_DUR = 1.0, 5.0, 4.0


def make_outlet():
    info = pylsl.StreamInfo("Bench_Markers", "Markers", 1, 0, "string", "PC2_Bench")
    return pylsl.StreamOutlet(info)


def run_condition(win, label, n_cycles, outlet, tracker, modules_on):
    fixation = visual.TextStim(win, text="+", height=0.08, color="white")
    question = visual.TextStim(win, text=ar(SAMPLE_Q), font="Arial", height=0.065,
                               color="white", pos=(0, -0.35), wrapWidth=1.5)
    push_ms = []

    def mark(code, name):
        t0 = time.perf_counter()
        outlet.push_sample([f"{code}_{name}"])
        if modules_on:
            send_gsr_marker(name)
            send_voice_marker(code, name)
            if tracker is not None:
                tracker.send_marker(code, name)
        push_ms.append((time.perf_counter() - t0) * 1e3)

    win.frameIntervals = []
    win.nDroppedFrames = 0
    win.recordFrameIntervals = True
    clock = core.Clock()
    for c in range(n_cycles):
        for code, name, stim, dur in ((1, "fixation", fixation, FIX_DUR),
                                      (2, "question", question, Q_DUR),
                                      (7, "iti", None, ITI_DUR)):
            win.callOnFlip(mark, 300 + 10 * (c + 1) + code, name)
            clock.reset()
            while clock.getTime() < dur:
                if stim is not None:
                    stim.draw()
                win.flip()
                if "escape" in event.getKeys(["escape"]):
                    win.recordFrameIntervals = False
                    return None
    win.recordFrameIntervals = False
    iv = np.asarray(win.frameIntervals) * 1e3
    np.savetxt(os.path.join(OUT, f"frame_intervals_{label}.csv"), iv, fmt="%.3f", header="frame_interval_ms")
    return iv, np.asarray(push_ms)


def summarise(iv, push, frame_ms):
    drop = iv > 1.5 * frame_ms
    return {"n_frames": int(iv.size),
            "mean_ms": round(float(iv.mean()), 3), "sd_ms": round(float(iv.std(ddof=1)), 3),
            "median_ms": round(float(np.median(iv)), 3), "max_ms": round(float(iv.max()), 2),
            "dropped_frames": int(drop.sum()), "dropped_pct": round(100 * float(drop.mean()), 3),
            "marker_push_mean_ms": round(float(push.mean()), 3),
            "marker_push_max_ms": round(float(push.max()), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=30)
    ap.add_argument("--no-gsr", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tmp = os.path.join(OUT, "module_files")
    os.makedirs(tmp, exist_ok=True)

    win = visual.Window(size=CFG["screen_res"], fullscr=CFG["fullscreen"], screen=CFG["screen_id"],
                        color=(-1, -1, -1), colorSpace="rgb", units="height", winType="pyglet",
                        allowGUI=False)
    rate = win.getActualFrameRate(nIdentical=60, nMaxFrames=300) or 60.0
    frame_ms = 1000.0 / rate
    win.refreshThreshold = 1.5 / rate
    outlet = make_outlet()
    print(f"[Bench] Measured refresh rate: {rate:.2f} Hz ({frame_ms:.2f} ms)")

    # ---- A: modules OFF
    print("[Bench] Condition A (modules OFF)...")
    resA = run_condition(win, "A", a.cycles, outlet, None, modules_on=False)
    if resA is None:
        win.close(); core.quit()

    # ---- start modules exactly as in main_experiment.py
    print("[Bench] Starting modules...")
    if not a.no_gsr:
        start_gsr(port=CFG["gsr_port"], baud=CFG["gsr_baud"], subject_id="BENCH", output_folder=tmp)
    start_voice(subject_id="BENCH", output_folder=tmp)
    tracker = EEG_EyeTracker(subject_id="BENCH", subject_name="BENCH", session="S000",
                             experiment_name="BenchRun", eyetracking_folder=tmp,
                             camera_id=CFG["camera_id"], show_preview=True, save_video=False,
                             record_raw_video=True, screen_width=CFG["screen_res"][0],
                             screen_height=CFG["screen_res"][1])
    tracker.initialize_camera()
    tracker.start_tracking()
    time.sleep(8)  # stabilisation (GSR rate measurement takes ~5 s)

    # ---- B: modules ON
    print("[Bench] Condition B (modules ON)...")
    resB = run_condition(win, "B", a.cycles, outlet, tracker, modules_on=True)

    tracker.close()
    stop_voice()
    if not a.no_gsr:
        stop_gsr()
    win.close()
    if resB is None:
        core.quit()

    sA, sB = summarise(*resA, frame_ms), summarise(*resB, frame_ms)
    diff = round(sB["mean_ms"] - sA["mean_ms"], 3)
    out = {"refresh_hz": round(rate, 3), "frame_ms": round(frame_ms, 3), "cycles": a.cycles,
           "gsr": not a.no_gsr, "A_modules_off": sA, "B_modules_on": sB,
           "mean_difference_ms": diff,
           "criterion_met": bool(abs(diff) < frame_ms and sB["dropped_pct"] < 1.0)}
    with open(os.path.join(OUT, "bench_summary.json"), "w") as f:
        json.dump(out, f, indent=1)

    print("\n================ BENCH RESULT ================")
    print(f"Refresh {rate:.2f} Hz | frame {frame_ms:.2f} ms | {a.cycles} cycles per condition")
    print(f"{'':16s}{'mean':>9s}{'SD':>8s}{'max':>9s}{'dropped':>10s}{'%':>8s}")
    for k, s in (("A modules OFF", sA), ("B modules ON", sB)):
        print(f"{k:16s}{s['mean_ms']:9.3f}{s['sd_ms']:8.3f}{s['max_ms']:9.2f}{s['dropped_frames']:10d}{s['dropped_pct']:8.3f}")
    print(f"Mean difference B-A: {diff} ms | criterion met: {out['criterion_met']}")
    print(f"Saved to {OUT}")
    core.quit()


if __name__ == "__main__":
    main()
