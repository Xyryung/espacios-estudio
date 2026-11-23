# Recording guide

## 1. Phone settings (do this before every session)

A phone "improves" video in ways that break background subtraction. Disable or lock all of them.

| Phone feature | Why it breaks the system | What to do |
|---|---|---|
| Video stabilisation (EIS / OIS "super steady") | shifts and crops the frame a little every second: every edge looks like it moved | turn it OFF (most important) |
| Auto exposure / auto white balance | when someone enters, the whole frame changes brightness and looks like foreground | pro / manual video mode, or long-press to lock AE/AF |
| HDR, "AI scene", beauty filters | change the tone frame to frame | OFF |
| Autofocus | focus hunting blurs and sharpens the image | lock focus |
| 60 fps / slow motion | larger files, nothing gained | 30 fps, 1080p |
| Battery and heat | long recordings stop | keep the phone plugged in |

Lights: Panama's grid is 60 Hz, so fluorescent tubes flicker at 120 Hz. If you see banding,
set the shutter to 1/60 or 1/120 s in pro mode.

## 2. Mounting

- Straight down over the table, 1.5 to 2 m above the desk surface (overhead, not from the side: an
  oblique view lets a seated person cover the neighbouring seat).
- The frame must contain every seat **including the chairs pulled out**. If the main lens does not
  fit, use the ultrawide lens and keep the seats away from the frame edges (more distortion there).
- The mount must not move during a session. If it does, the node raises RECALIBRATE; recalibrate
  the ROIs on that session.
- Tape a mark on the floor under the stand so later sessions use the same position (then one ROI
  file serves all of them).

## 3. Stability check (5 minutes, saves a wasted session)

Record 3 to 5 minutes of the EMPTY table with the final settings, then:

```powershell
python tools/prepare_video.py raw/empty.mp4 data/sessions/empty.mp4
python tools/stability_check.py data/sessions/empty.mp4
```

All three checks must PASS (foreground near 0, brightness drift < 4 grey levels, shift < 2 px).
The FAIL message names the likely cause.

## 4. Script for an evaluation session (about 11 minutes)

Every state must last **at least 60 s**: the system decides over a 20 s window, and the 20 s after
every change are excluded from the steady-state metrics (they count as latency). Shorter segments
leave almost nothing to measure.

| Minute | Seat 1 (you) | Seat 2 (friend) | Seat 3 |
|---|---|---|---|
| 0:00–1:30 | empty (the background is learned now: nobody in view) | empty | empty |
| 1:30–3:30 | sit, read, type, move normally | sit at 2:00 | empty |
| 3:30–5:30 | get up, leave the backpack on the chair or desk | stay | empty |
| ~4:30 | | | walk past seat 3 without sitting |
| 5:30–7:30 | come back, sit **very still** (reading, no typing) | leave, take everything | empty |
| 7:30–8:30 | stay | empty | move seat 3's chair 30–50 cm and leave it there |
| 8:30–9:30 | leave, take everything | empty | empty (with the moved chair) |
| 9:30–11:00 | empty | put a book on the desk and leave | empty |

Write down the real clock time of every change (a phone stopwatch next to you, or say it out loud
if audio is kept in the raw file). These notes make labelling faster; the labels still come from
watching the video.

## 5. How many sessions and which ones

| Session | Purpose |
|---|---|
| `empty` (3–5 min) | stability check only |
| 2 sessions, different time of day | **calibration**: fit normalisation and aggregator parameters |
| 2 sessions, other times / lighting | **test**: the numbers for the report (never used for fitting) |

Name them `s01`, `s02`, ... and keep a small sheet: date, start time, lighting (window light? lamps
on?), phone height, who appears.

## 6. The short "one chair + backpack" video

Useful, for two things, before the full sessions:

1. **Alpha smoke test**: calibrate one ROI on it and check that the pipeline runs and the overlay
   makes sense.
2. **Background-absorption test** (issue A2): run it twice and compare:
   ```powershell
   python tools/run_node.py data/sessions/chair.mp4 --rois knowledge/rois/chair.json --background blind --show
   python tools/run_node.py data/sessions/chair.mp4 --rois knowledge/rois/chair.json --background selective --show
   ```
   With `blind`, the backpack should fade to LIBRE within seconds to a minute; with `selective` it
   should stay OBJETO. That is real evidence for the Alpha → Beta correction.

It is **not** enough for the evaluation: it has no PERSONA class and only one seat. For that, keep
the backpack there at least 2–3 minutes and also sit in the chair for 2 minutes in another clip.

## 7. Consent

Anyone in view must agree to being recorded for the course project. Do not upload raw videos
anywhere; the repository ignores them on purpose.
