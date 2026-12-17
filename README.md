# SIRR: Synchronized Integrated Recording with Role-based Responding

Code for the SIRR paradigm and its acquisition pipeline.

SIRR is a within-subject deception paradigm. Each participant watches two AI-generated theft videos and answers
the same 12 on-screen questions aloud (in Egyptian Arabic) under two roles:
- **Cooperate**: answer honestly.
- **Protect**: protect the person who committed the theft, deciding freely which answers to falsify.

Each answer is later labelled by participant self-report as truthful, deceptive or memory failure.
EEG, ECG/heart rate, GSR, facial video with webcam-based eye tracking, and audio are recorded on two computers
synchronized with the [Lab Streaming Layer (LSL)](https://github.com/sccn/labstreaminglayer).

> **No participant data are included in this repository.** The HCM-SIRR dataset will be made publicly
> available once data collection is complete.

## Repository structure

```
experiment/                    task and acquisition code (as used for data collection)
  main_experiment.py           PsychoPy task, runs on PC2 (role instructions, videos, question trials, markers)
  psychopy_eeg_eye_tracker.py  webcam eye/face module (MediaPipe Face Mesh, 8-channel LSL stream)
  gsr_module.py                GSR Sensor V2.0 module via Arduino serial, LSL stream
  voice_module.py              lavalier microphone, 16 kHz LSL audio stream
  lab_recorder.py              remote control of LabRecorder (start/stop/refresh)
  polar_streamer_pc1.py        Polar H10 (ECG, HR, R-R, RMSSD, ACC) to LSL, runs on PC1
  video_a.mp4, video_b.mp4     the two stimulus videos (see below)
validation/                    checks used to validate the protocol (see "Validation" below)
  check_xdf.py                 synchronization and data integrity of each recording
  blink_sync.py                cross-computer alignment with spontaneous blinks
  audio_gaps.py                lost blocks in the transmitted audio stream
  bench_frame_timing.py        effect of the acquisition modules on PsychoPy frame timing
```

## Stimulus videos

`experiment/video_a.mp4` (76.3 s) and `experiment/video_b.mp4` (68.9 s) are the two theft videos shown in the
task (1280 x 720 pixels, 30 frames/s, audio in Egyptian Arabic). They are the exact files used for data collection.
Both are AI-generated: still images were made with ChatGPT image generation (OpenAI) and animated, with dialogue,
using Veo 3 (Google). They show no real individuals.

The videos are shared under the [Creative Commons Attribution 4.0 International licence (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/);
the MIT licence in `LICENSE` covers the code only. Please cite the SIRR paper when you use them.

## Hardware

| Computer | Device | Stream |
|---|---|---|
| PC1 | ANT Neuro eego EE-224 amplifier, 64-ch ANT Neuro waveguard cap (CPz reference), ANT Neuro eego software 1.9.2 | EEG, 1000 Hz (LSL) |
| PC1 | Polar H10 chest strap (Bluetooth LE) | ECG 130 Hz, HR, R-R, ACC 25 Hz |
| PC2 | GSR Sensor V2.0 module (Sichiray Technology) + Arduino (USB serial, 115200 baud) | GSR, ~98 Hz |
| PC2 | Logitech Brio 300 webcam | 8-channel eye/face stream, 30 Hz, plus raw video |
| PC2 | Boya BY-M1 lavalier microphone | audio, 16 kHz |

The two computers are on the same local Wi-Fi network. All streams are recorded into one XDF file by
LabRecorder on PC2. The code and the GSR stream metadata name the GSR module `Grove_GSR_V2.0`; the module used
is the Sichiray GSR Sensor V2.0, and raw 10-bit ADC values are stored.

## Running the experiment

1. Install the dependencies: `pip install -r requirements-experiment.txt`.
2. On PC1, start the ANT Neuro eego LSL stream and run `python experiment/polar_streamer_pc1.py`.
   Set `DEVICE_ADDRESS` to your Polar H10's address first.
3. On PC2, set the GSR serial port in `main_experiment.py` (default `COM3`). Place the two stimulus videos
   (`video_a.mp4`, `video_b.mp4`, included in `experiment/`) next to the script, start LabRecorder, and run
   `python experiment/main_experiment.py`.
4. Select the counterbalancing sequence (1-4) at start-up:
   - S1: Cooperate-A then Protect-B
   - S2: Cooperate-B then Protect-A
   - S3: Protect-A then Cooperate-B
   - S4: Protect-B then Cooperate-A

### Event markers

Each marker is pushed to four LSL marker streams: task, voice, eye tracking and GSR.

| Code | Event |
|---|---|
| 1 | experiment start |
| 2 / 3 | baseline start / end (the recovery baseline reuses these codes) |
| 4 / 5 | acquaintance start / end |
| 200-211 | role instructions, videos and question blocks |
| 300 + 10 x trial + phase | trial events |
| 999 | end of experiment |

In trial events, trial is 1-12 for Video A and 13-24 for Video B. Phase is one of:

| Phase | Event |
|---|---|
| 1 | fixation |
| 2 | question onset |
| 3 | response onset |
| 4 | response offset |
| 5 | truthful judgement |
| 6 | deceptive judgement |
| 7 | ITI onset |

## Validation

The scripts in `validation/` check a recording after a session. They read XDF files only and write JSON.
Install `pyxdf`, `numpy` and `scipy`, then run, for example:

```
python validation/check_xdf.py session.xdf -o integrity.json
python validation/blink_sync.py session.xdf -o blink_sync.json
python validation/audio_gaps.py session.xdf -o audio_gaps.json
```

- `check_xdf.py`: effective sampling rate, gaps and estimated missing samples per stream; LSL clock-offset
  statistics (SD, residual SD after a linear fit, range, drift); trial-marker counts and the timestamp
  agreement of the redundant marker streams with the task marker stream.
- `blink_sync.py`: matches spontaneous blinks in the frontal EEG (PC1) with webcam blinks (PC2) one-to-one and
  reports the median lag and the lag SD; the criterion is an SD below 33 ms (one webcam frame).
- `audio_gaps.py`: blocks lost from the transmitted audio stream (response timing is read from the local WAV).
- `bench_frame_timing.py`: bench run on PC2, without a participant, comparing PsychoPy frame intervals with
  the acquisition modules off and on. Run it in the PsychoPy environment with the sensors connected.

## Ethics

Data collection was approved by the Institutional Review Board of the Faculty of Engineering, Ain Shams
University (IRB-ASU-26-038). All participants gave written informed consent.

## License

MIT (see `LICENSE`). Developed at the Human Centered Mechatronics (HCM) Lab, Ain Shams University.
