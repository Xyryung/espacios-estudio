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

## Real-data issues (sessions s01 and s02, iPhone originals, 19 Nov 2026)

Protocol for every number below: calibrate on one session, test on the other (two
different classrooms), both directions; steady state with a 20 s transition margin;
ground truth = Kenneth's interval labels. "Macro F1" = mean of the three class F1.

### R0 (integration): unusable WhatsApp recordings (first attempt, 17 Nov)
- Video stabilisation / phone movement made the image drift up to 62 px and scale up
  to 6.5%; WhatsApp recompressed to 1.37 Mbps. 22-26% of an EMPTY room read as foreground;
  the node was in RECALIBRATE 96% of the time; motion separated person from object with
  AUC 0.04-0.53 (inverted). Fix: re-record (fixed mount, stabilisation off, original file).
  New recordings: drift < 2 px, empty-scene foreground 0.19% (s01).

### R1 (architecture): a person present from the first frame is learned as background
- s01: someone sits at a back desk for the whole session. The background is learned in
  the first seconds assuming an empty scene, so that seat cannot be monitored. Not
  fixable without an empty-scene start: declared as an operating requirement; the seat
  was not marked.

### R2 (integration): daylight steps create 'ghosts' -> brightness compensation
- s02 brightens by 7-8 grey levels at ~2:30 (sun). All seats flicker to OBJETO/PERSONA;
  seats occupied during the step keep a stale background and read OBJETO for minutes
  after the person leaves (P3: 438-700 s).
- Correction: `vision/photometric.py`, global gain on the luma so the frame median stays at
  the reference value (`photometric.mode: gain`).
- Effect (Choquet, Hito 2 densities, cross-room): macro F1 0.610 -> 0.695 (test s02),
  0.715 -> 0.753 (test s01); AUC of G 0.866 -> 0.949 and 0.929 -> 0.986. Choquet went from
  tying / losing against crisp AND to beating it in both directions at this stage.

### R3 (knowledge): Hito 2's edge descriptor fails on real people -> edge change
- d2 = edges(now) - edges(background) is 0 for a person in plain dark clothes (they HIDE
  the chair's edges): AUC 0.26 for occupied vs free (inverted) on s01.
- Correction: d2 = fraction of edges that APPEARED or DISAPPEARED (1 px tolerance),
  `normalization.d2_mode: change`. Pure lighting changes do not move edges, so ghosts
  score ~0 and are relearned.
- Effect: d2 alone reaches AUC 0.996; medians LIBRE 0.005, OBJETO 0.029, PERSONA 0.073.
  Fitted Choquet macro F1 0.830 (s02) / 0.838 (s01). False OBJETO on empty seats fell from
  889 to 5 (s02) and from 392 to 1 (s01) decisions.

### R4 (reasoning): neighbours' motion leaks into a seat -> foreground-only motion
- A backpack next to a person who is still moving reads PERSONA because d4 measured motion
  over the whole box.
- Correction: `d4_mode: motion_fg`, motion measured only on pixels that are foreground in
  two consecutive frames.
- Effect: AUC PERSONA vs OBJETO 0.913 -> 0.925 (s01); recall PERSONA on s02 0.886 -> 0.984;
  macro F1 0.828 (s02) / 0.851 (s01).

### R5 (knowledge): calibrating the evidence scale on objects (tried, REJECTED)
- Idea: small backpacks only reach ~30% of an evidence scale set by people (P5, 385-435 s),
  so set the scale on OBJETO frames.
- Result: empty-seat noise also saturates; macro F1 fell to 0.689 (s02) / 0.802 (s01).
  Kept as an option (`fit_params.py --evidence-scale objects`), default unchanged.

### Still open
- A still person reads OBJETO (s01, 308-395 s: 168 decisions). Motion is the only cue
  that separates them, and it is genuinely low; candidate: longer memory of past motion.
- A small object can read LIBRE (s02 P5, 70 decisions).
- One transition in s02 took 86 s and one was never confirmed (criterion 30 s).
- Labelling: only one independent labelling exists; inter-rater agreement still to be measured.

### Summary (cross-room, final configuration, fitted Choquet)

| Test session | Macro F1 | F1 LIBRE | F1 OBJETO | F1 PERSONA | Recall PERSONA | AUC G | PERSONA->LIBRE |
|---|---|---|---|---|---|---|---|
| s02 (fit on s01) | 0.828 | 0.989 | 0.568 | 0.927 | 0.984 | 0.997 | 0 |
| s01 (fit on s02) | 0.851 | 0.992 | 0.701 | 0.862 | 0.796 | 0.995 | 0 |

Central experiment at this stage: fitted Choquet (lambda > 0), the weighted mean and crisp
AND are within +-0.02 macro F1 of each other (crisp AND 0.819 / 0.862). Choquet and the
weighted mean have 0-1 critical errors (PERSONA declared LIBRE) where crisp AND has 4 on
s02. The fitted densities put most weight on d2 (0.75 / 0.65), which is now the best
descriptor; with Hito 2's starting densities (more weight on d1) macro F1 is 0.684 / 0.774.

Tags: `baseline` (before corrections), `beta-presentation` (labels), next: `beta`.
