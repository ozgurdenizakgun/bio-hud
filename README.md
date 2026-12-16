# BIO-HUD: Closed-Loop Biometric Autopilot

BIO-HUD reads your pulse from an ordinary webcam, estimates heart rate (BPM) and
heart rate variability (RMSSD), and compares them with
your own calm reading as a 0-100 pulse change score. It shows the result in a
transparent, click-through HUD with a short suggestion matched to the application you
are using. If you turn that on, it also lowers the system volume at `OVERLOAD`.

It also tracks eye fatigue and posture, keeps daily averages in a local SQLite
database, and turns changes against your own 7-day and 30-day baselines into low-risk
suggestions. Skin and hairline trends are experimental and off by default.

> **Not a medical device, and not a stress test.** The score shows how far your pulse
> and HRV are from your calm reading; movement, coffee and light change it too. Care suggestions are general wellness information. Do not
> use them for diagnosis or treatment decisions.

**Türkçe kullanım kılavuzu: [KULLANIM.md](KULLANIM.md).** On a Mac, double-click
`BIO-HUD.command` to install on first use and start.

## Install

Requires **Python 3.9-3.12**. On Apple Silicon use a native arm64 Python.

```bash
cd bio-hud
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

With [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12 .venv && uv pip install -r requirements.txt
```

`mediapipe` is pinned to 0.10.21 because later 1.x releases removed the Face Mesh
solution used here. That version also needs NumPy 1.x.

On a Mac with uv and the Xcode command line tools, `./make_app.sh` builds a
double-clickable `BIO-HUD.app` on your Desktop. It works on that Mac only.

## Run

```bash
python -m bio_hud.main --debug
```

| Option | Effect |
| --- | --- |
| `--debug` | Opens the diagnostics window: camera, ROI polygons, motion gate, BVP, PSD |
| `--dashboard` | Opens the diagnostics and prescriptions window at startup |
| `--tactical` | English RoboCop-style HUD and directives instead of plain Turkish |
| `--cam N` | Uses camera index `N` (default `0`) |

A pulse icon in the menu bar (system tray) opens the dashboard, starts a guided
two-minute breathing break, pauses the camera, mutes alerts for an hour, turns volume
lowering on or off, hides the HUD, relearns the calm pulse or posture and quits. The HUD
itself has no buttons, because it lets every click through. `Ctrl+C` in the terminal and closing the `--debug` window also quit; closing
the dashboard only hides it. The camera is released first, and a ducked volume is put back.

For a good signal, face an even light source, keep fairly still and keep hair off
your forehead. The first reading takes about 8 seconds: a rate must repeat for
3 seconds before it is shown. Then sit calmly while your baseline is learned. The readout `SIG` is the
share of signal power around the pulse (the plain HUD says "sinyal iyi" or "sinyal
zayıf"). Below 60 % no new reading is accepted, and
below 88 % HRV is withheld and shown as `--`.

## macOS permissions

Grant these to the application that **launches** Python (Terminal, iTerm, VS Code)
under *System Settings > Privacy & Security*, then restart that application:

| Permission | Needed for | Without it |
| --- | --- | --- |
| Camera | Pulse measurement | HUD shows `NO_TARGET` and "Camera offline" |
| Automation > System Events | Active application and window | Application name only |
| Accessibility | Window titles | Titles are empty; browser tab switches are not counted |

Lowering the volume needs no permission. Outputs without software volume, such as
many HDMI displays, cannot be ducked.

On Linux, window tracking uses `xdotool`, or `wmctrl` with `xprop`, under X11.
Windows uses `pygetwindow`. Audio ducking is macOS only.

## AI directives

Without `BIOHUD_API_KEY`, without your consent, or when a request fails, a local rule engine writes the
directives. AI-written lines start with `AI>` and local ones with `>`.

Any OpenAI-compatible `/chat/completions` endpoint works. Model names change, so
check your provider's current list.

```bash
# OpenAI
export BIOHUD_API_KEY="sk-..."
export BIOHUD_MODEL="gpt-4o-mini"
```

```bash
# Gemini
export BIOHUD_API_KEY="your-gemini-key"
export BIOHUD_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai"
export BIOHUD_MODEL="gemini-flash-latest"
```

```bash
# Ollama, fully local (any non-empty key)
export BIOHUD_API_KEY="ollama"
export BIOHUD_BASE_URL="http://localhost:11434/v1"
export BIOHUD_MODEL="llama3.2"
```

**Privacy:** video never leaves your machine. Nothing of it is stored unless you turn on the
daily photo. A key alone sends
nothing. Before the camera opens, BIO-HUD shows the provider address and asks about each
group below; all start unchecked, and a different address is asked about again. Change
the answer in the *Ayarlar* tab, which also previews the message.

| Group | Fields |
| --- | --- |
| Vitals, needed for live directives | Status, BPM, RMSSD, pulse change score |
| Body | Posture, eye fatigue, low blink and break flags |
| App | Application name, switch rate |
| Title | Window title; may hold file names or email subjects |
| Daily | Triggered care items with averages and changes of pulse, HRV, score, eyes, posture |

Skin and hair data is never sent.

## How the signal pipeline works

Each heartbeat changes the blood volume in facial skin, which changes its colour by
well under one percent. The pipeline recovers that change.

1. **ROI.** Face Mesh locates the forehead and both cheeks, avoiding the eyes,
   brows, nostrils and mouth. Past 20 degrees of yaw the far cheek is left out. Their usable pixels are averaged into one RGB sample.
2. **Motion gate.** Nose-tip travel is measured in inter-ocular distances. Frames
   above the threshold are dropped and interpolated. A gap over 1 second restarts
   the window.
3. **Resampling.** Frames are placed by their real timestamps on a 30 Hz grid.
4. **POS** (Wang et al., 2017, *Algorithmic Principles of Remote PPG*), in
   overlapping 1.6 s windows:

   ```text
   Cn(t) = C(t) / mean(C) - 1             remove skin tone and brightness
   S1    = Gn - Bn                        two axes orthogonal to the
   S2    = -2 Rn + Gn + Bn                skin-tone direction
   h     = S1 + std(S1) / std(S2) * S2    cancel what remains of specular motion
   ```

   The sign is then flipped, because skin darkens as blood volume rises.
5. **Band-pass.** Zero-phase 4th-order Butterworth, 0.75-3.0 Hz (45-180 BPM).
   The result is averaged with a second projection, green minus its best-fitting share of
   red. Fitting that share to each window removes brightness changes that the fixed
   skin-tone direction of POS leaves behind.
6. **Heart rate.** Beat intervals are checked against the dominant Welch PSD peak.
   When one is double the other and the spectrum cannot tell which is true, the reading is
   rejected. A new rate must then repeat for 3 seconds.
   A signal too weak for that is not discarded: a probability over all rates is carried
   from second to second, and a rate that keeps returning is shown once 90 % of the
   probability lies within 6 BPM of it. Such readings never carry HRV. The log records
   once a minute why readings were missing. A withdrawn reading stays visible for 15
   minutes with its age, but never feeds the score or an alert. The settings tab can record
   one minute of regional colour means (no images) to `~/.bio_hud/signal.csv`.
7. **HRV.** Beats are re-timed in a narrow band around the pulse rate with spline
   interpolation. Outlier intervals are removed, then
   `RMSSD = sqrt(mean(diff(IBI)^2))`.
8. **Pulse change score** (`stress` in the code and database). 55 % BPM elevation and
   45 % RMSSD suppression against your calm baseline: 15 s of accepted pulse, and
   separately 30 s of clean HRV. Until HRV has enough data, only the pulse counts and
   `OVERLOAD` cannot be reached. The baseline is saved; relearn it from the menu. Tiers are
   `OPTIMAL < 50`, `ELEVATED 50-74` and `OVERLOAD >= 75`, with 5 points of
   hysteresis on the way down.

**Accuracy limits.** BPM is the robust number. RMSSD from a 12-second, 30 FPS
window is a rough trend: camera noise adds timing jitter, which usually reads as
higher HRV. Fast pulses on cameras below 20 FPS are unreliable.

**Skin tone.** Darker skin reflects a weaker pulse signal. In simulation the app then
withholds readings instead of showing wrong ones, and slow pulses may never appear. It has
not been validated on people, against a reference device, or for stress.

## Appearance, eyes and posture

The skin and hair rows are measured only with *Cilt ve saç değişimini de ölç* enabled in
the settings tab.

These metrics reuse the Face Mesh landmarks of the pulse pipeline. Skin and hair are
measured on a crop with head tilt removed, scaled to a fixed inter-pupillary distance
and normalised to cheek brightness.

| Metric | Meaning |
| --- | --- |
| PERCLOS | Share of the last 60 s with eyes at least 80 % closed; warning at 15 % |
| Under-eye darkness | Cheek L* minus under-eye L*; higher is darker |
| Puffiness, texture, hair density | Relative scores; only their trend is meaningful |
| Redness | Mean a* of cheeks and forehead |
| Hairline ratio | Eye line to hairline, in inter-pupillary distances; higher is recession |
| Posture score | 100 is your calibrated posture; a limit is crossed at 60 |

- **Sit upright for the first 30 seconds.** Height and tilt are learned every session,
  the viewing distance once per camera; reset it from the menu after moving the screen.
  An alert needs more than 45 seconds of bad posture.
- **Eyes and posture pause** while the head is turned more than 25 degrees.
- **Low blinking** (under 5 per minute) is reported separately from fatigue.
- **Hair** is measured only within 8 degrees of your neutral head pose. A fringe, a
  hat or a hairline outside the frame yields no value. On a shaved head the
  background can be mistaken for hair.
- **Light changes** pause the skin and hair metrics for at least 2 seconds.
- **Make-up, white balance and a different camera** shift the colour metrics. Compare
  days with similar conditions.

## History and prescriptions

Once a minute, when the light is stable, a reading is saved to
`~/.bio_hud/biometrics.db`, readable only by your user account. It also holds
`settings.json`. The settings tab exports the history as CSV files, limits how long it is
kept (default: forever) and deletes it. The 7-day baseline appears after 3 earlier days with data, the
30-day baseline after 7. Until then, only fixed thresholds such as PERCLOS, posture
and stress can trigger a prescription.

| Table | Content |
| --- | --- |
| `session_snapshots` | One row per reading; `NULL` where a metric was not valid |
| `daily_summaries` | One row per day and metric: average, baselines, `delta_7d`, `delta_30d` |
| `prescription_logs` | Daily care items and their completed state |

Rules are deterministic and work offline. They never name products, ingredients, drugs or
tests: skin and hair changes only lead to "measure again, and ask a dermatologist if you see
it too". With consent, an LLM may reword eye, posture and rest items.

## Breaks

After 50 minutes in front of the camera the HUD suggests a break, and repeats it every
15 minutes. Three minutes away counts as a break.

## Optional features

All start off and are switched on in the settings tab.

**Screen light.** Grey brightness changes, such as a white tab opening, already cancel in
POS. Colourful moving pictures do not. ScreenCaptureKit scales the main display to 16x16
pixels before it reaches the app; its mean linear colour is the reference for a least-squares
filter with lags of -1 to 5 frames, fitted on every 12 s window. In simulation it beat a
step-by-step LMS filter. Needs the macOS Screen Recording permission and a restart.

**Typing rhythm.** A poll of the macOS key-press total gives key times without permission and
without key identities; only the delete key's state is read. It drives two things:

- *Flow:* 20 minutes in one application (not social or media), at least 150 keys in 10
  minutes and 5 minutes without a raised pulse. The HUD shrinks to a 3-pixel dot and everything
  but `OVERLOAD` and the fatigue warning is held, for 90 minutes at most.
- *Fatigue:* the share of delete presses is at least 30 % above your own calm median, and HRV
  is at least 15 % below baseline, for 2 minutes. Without HRV, a pulse 6 BPM above baseline
  counts instead, and the text says so. It has not been validated as a predictor.

**Voice.** The macOS speech synthesizer, offline, pitched down. It speaks on `OVERLOAD`, after
2 minutes of bad posture and on fatigue, at most every 10 minutes per topic, and never
during flow (except `OVERLOAD`), while muted or over an excluded application. With volume
lowering on, other sound drops to 40 % first.

**Focus sound.** Generated brown noise, during flow or from the menu.

**Daily photo.** A straight, steady look for 3 seconds is cropped with the pupils at fixed
places and saved to `~/.bio_hud/checkins`, readable only by you. Export, retention and deletion
include the photos. Different light between two days is pointed out.

## Interventions

On entering `OVERLOAD`, at most once per 60 seconds, the HUD pulses. With *Nabzım çok
yükselince sesi kıs* enabled (off by default), the volume also eases down to 20 %. It
returns after 30 seconds of `OPTIMAL`, 10 seconds without a usable pulse, 5 minutes at
the latest, or when you choose it in the menu. If you move the volume yourself in the
meantime, BIO-HUD leaves it where you put it. Nothing happens while muted or while an
excluded application, such as a video call, is in front.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests
```

They use synthetic pulses with different rates, frame rates, noise, light drift, movement
and skin tones, and no camera, network or real volume.

## Layout

| Module | Role | Thread |
| --- | --- | --- |
| `main.py` | CLI, wiring, shutdown | GUI |
| `config.py` | All tunable values | - |
| `vision/face_tracker.py` | ROI extraction, motion gate | `BiometricWorker` |
| `vision/lighting_guard.py` | Detects illumination changes | `BiometricWorker` |
| `vision/appearance_posture.py` | Eyes, skin, hair, posture | `BiometricWorker` |
| `vision/screen_light.py` | Monitor colour | system queue |
| `vision/checkin.py` | Daily photo capture | `BiometricWorker` |
| `dsp/pulse_tracker.py` | Adds up evidence for a weak pulse | `BiometricWorker` |
| `dsp/light_cancel.py` | Removes monitor light | `BiometricWorker` |
| `dsp/rppg_engine.py` | POS, BPM, RMSSD, stress | `BiometricWorker` |
| `context/window_watcher.py` | Active window, switch rate | `ContextWorker` |
| `context/break_monitor.py` | Break reminder | GUI |
| `context/typing_rhythm.py` | Key timing | daemon thread |
| `context/focus_monitor.py` | Flow and fatigue | GUI |
| `ai/tactical_commander.py` | LLM and offline directives | daemon thread |
| `ai/care_advisor.py` | Care rules, snapshot recording | daemon thread |
| `storage/longitudinal_db.py` | SQLite store | any, locked |
| `storage/settings.py` | Settings, consent, baselines | GUI |
| `storage/checkins.py` | Daily photos | GUI |
| `actuators/voice.py` | Spoken cues | daemon thread |
| `actuators/focus_sound.py` | Brown noise | GUI |
| `actuators/interventions.py` | Cooldown logic, volume ramps | GUI, daemon thread |
| `ui/` | HUD, dashboard, settings, guide, breathing, diagnostics | GUI |

## Booklet

[Eight-page illustrated booklet (Turkish, PDF)](BIO-HUD-Kitapcik.pdf)

## License

[MIT](LICENSE)
