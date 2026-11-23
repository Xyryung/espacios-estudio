# Issue log: Alpha → Beta (Hito 3, sections 5.2 and 5.3)

The rubric asks the Alpha prototype to *identify problems of architecture, integration or
reasoning* and the Beta to *incorporate the corrections*. Keep this log honest: say what was
found, how, with what evidence, and on what data. Issues A1–A5 were found while building the
code, by analysis and on **synthetic** video; confirm or refute each one on real recordings and
add the real-data issues below them.

## Issues found while building

### A1 (reasoning): the centroid can produce a state no rule concluded
- **Found by**: the continuity sweep of the control surface (test `test_control_surface_continuity`).
- **What**: output terms are ordered LIBRE < OBJETO < PERSONA. When LIBRE and PERSONA rules fire
  together (e.g. G = 0.325, V = 0.6, P = 0.5: LIBRE 0.275, PERSONA 0.205), the centroid falls at
  0.45, inside OBJETO, and Hito 2's rule ("term with highest membership at the centroid") labels
  the seat OBJETO although no rule concluded OBJETO.
- **Size**: 458 of 9,261 points of a 21x21x21 input grid (about 5%).
- **Correction**: `decision.label_mode: supported`: the label is chosen only among concluded
  terms. The centroid is still reported as the degree. Hito 2's behaviour remains available
  (`label_mode: centroid`) for comparison.
- **Also observed**: the surface is continuous but steep where G crosses BAJO → MEDIO (rules jump
  from LIBRE straight to PERSONA). Worth a sentence in the report.

### A2 (architecture): the adaptive background erases objects and still people
- **Found by**: first end-to-end run on synthetic video.
- **What**: MOG2 makes a colour background once its component weight exceeds 1 − backgroundRatio
  (0.1 by default), which takes about 0.105 / α frames: ~10 frames (5 s) at α = 0.01, ~53 frames
  (~26 s at 2 fps) even with MOG2's automatic rate 1/500. A backpack or a still person turns LIBRE.
- **Evidence (synthetic)**: frame-level agreement 48.1% with a blind background vs 95.3% with the
  correction, same video. Test `test_blind_background_absorbs_the_backpack`.
- **Correction**: one background model per seat; each frame is classified with the model frozen,
  then updated with rate × μ_LIBRE(last decision) × emptiness(now). Fuzzy-graded maintenance as in
  El Baf et al. (2008, E05), used to protect sleeping foreground (Bouwmans, 2012, E06).
- **Trade-off**: a permanent change while the seat is free (chair moved, left there) is not learned
  either; reset with key `r`. Confirm on real data that slow lighting changes do not leave seats
  stuck as OBJETO.
- **To reproduce on real video**: `--background blind` vs `--background selective` (docs/RECORDING.md §6).

### A3 (reasoning / knowledge): d4 on a linear scale cannot separate a still person from an object
- **What**: in synthetic video, motion energy is ~0.35 (noise) for an object, ~1.4 for a still person
  and ~5 for an active person. Linear normalisation by the active level squeezes the still person
  into QUIETA → OBJETO.
- **Correction**: `d4_scale: log` (log of the ratio to the noise floor); `fit_params.py` fits floor and
  scale on calibration data and reports which d4 variant (motion energy or Hito 2's intensity
  variance) separates PERSONA from OBJETO better (AUC).
- **Check on real data**: this is the C2 risk of Hito 2. Report the AUC printed by `fit_params.py`.

### A4 (integration): false camera-displacement alarms on periodic floors
- **What**: phase correlation reported a 60 px shift (exactly one tile period of the synthetic floor)
  when large objects entered the scene. Real floors with tiles have the same ambiguity.
- **Correction**: ORB features + RANSAC similarity transform, corner displacement, inconclusive checks
  ignored, 3 consecutive checks required. A real 14 px bump is flagged within 10 s
  (test `test_camera_bump_raises_recalibrate`).

### A5 (reasoning): passers-by can flicker as PERSONA
- **What**: a person walking past can raise G to MEDIO for a moment with high V; rule R16
  (G MEDIO, V ALTA, P BREVE → PERSONA) fires. Seen as a ~1 s PERSONA blip in synthetic timelines.
- **Status**: consistent with the error-asymmetry criterion (Hito 2 §3.3), so left as is. Measure it
  on real data (the walk-by scenario) before changing R16 to LIBRE.

## Real-data issues (fill in during Alpha)

| # | Type (architecture / integration / reasoning) | What happened | Evidence (session, time, numbers) | Correction | Before → after |
|---|---|---|---|---|---|
| R1 | | | | | |
| R2 | | | | | |

Tag the code: `git tag alpha` before the first corrections, `git tag beta` after them, so the
report can cite both versions.
