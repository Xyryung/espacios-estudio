# Architecture and traceability to Hito 2

## Knowledge base vs inference engine (Evaluación Q8)

The boundary is verifiable in the code: the engine contains no rule, no breakpoint, no density and
no seat coordinate.

| Knowledge base (data, `knowledge/`) | Inference engine (code, `src/espacios/`) |
|---|---|
| `rois/*.json`: seat vertices, reference frame (base de hechos) | `vision/geometry.py`: rectification, displacement check |
| `measures.yaml`: membership functions, densities, normalisation, window | `vision/background.py`, `vision/descriptors.py` |
| `rules_state.yaml`: 27 rules | `fuzzy/choquet.py`: λ-measure and Choquet integral |
| `rules_room.yaml`: 9 rules | `fuzzy/mamdani.py`: fuzzify, min, clip, max, centroid |
| Working memory: the sliding window per seat (`SeatWindow`) | `pipeline/decision.py`, `pipeline/node.py`, `pipeline/room.py` |

`config.load_knowledge()` validates everything at start-up: completeness (27 = 3x3x3, 9 = 3x3),
consistency (no equal antecedents with different conclusions), unknown terms, universe coverage,
densities in (0, 1).

## Data flow per frame (Hito 2 §6)

1. `FrameSource` delivers a frame and its timestamp (file, USB camera or stream; resampled to 2 fps
   by timestamp).
2. The whole frame is converted to YCrCb once and its luma scaled by the brightness compensator.
   For each seat: rectification to 96x96 → background model **classifies with the model
   frozen** → mask.
3. d1 (foreground ratio), d2 (edges that appeared or disappeared vs the background), d3 (solidity
   of the largest contour); the window adds d4 (motion of the occupant's own pixels) and d5
   (persistence).
4. Normalisation and ramps → evidences h1..h3 → aggregator → G.
5. Mamdani (G, V = d4, P = d5) → label, centroid, membership, fired rules.
6. Background **update** with a rate gated by the decision and by how empty the seat looks now.
7. The state vector goes to the server; the room system computes availability; the dashboard shows it.

## Deviations from Hito 2 (declare them in the Hito 3 report)

| # | Hito 2 | Prototype | Reason |
|---|---|---|---|
| D1 | low-cost node per room | the laptop runs the node | Raspberry Pi prices; same code would run on a Pi (median ~3 ms per frame on synthetic video) |
| D2 | camera bought for the project | phone recordings (+ webcam or phone stream for the live demo) | availability |
| D3 | final label = term with highest membership at the centroid | `label_mode: supported` (default): only terms some fired rule concluded | issue A1 |
| D4 | adaptive MOG2 | per-seat MOG2, classify frozen, update gated (two gates) | issue A2 |
| D5 | d4 = variance of mean intensity | both variants computed; default = motion energy on a log scale; `fit_params` reports which separates better | issue A3 |
| D6 | displacement by global difference vs reference | ORB features + RANSAC, 3 consecutive checks | issue A4 |
| D7 | room-system breakpoints not specified | own starting values in `measures.yaml` (room_variables) | gap in Hito 2 |
| D8 | two independent labellers | you + a friend, or you twice (intra-rater κ) | one-person team |
| D9 | MQTT as scaling path | HTTP + bounded local queue; SSE for "presentar" | as planned for the prototype |
| D10 | no photometric step | global brightness compensation before background subtraction | issue R2 (daylight) |
| D11 | d2 = edge density now minus background | d2 = edges that appeared or disappeared | issue R3 (AUC 0.26 -> 0.996) |
| D12 | d4 over the whole region | d4 only on the occupant's foreground pixels | issue R4 |
| D13 | parameters fixed by hand | normalisation and densities fitted on one room, tested on another (`knowledge/fitted/`) | Evaluación Q25 open items |
| D14 | overhead camera | oblique view from a high corner; seat boxes cover the volume a seated person occupies | real classrooms; occlusion by front rows declared |

## Degradation behaviour (Hito 2 §11.4)

| Failure | Behaviour | Where |
|---|---|---|
| Node silent (camera or network lost) | room becomes NO_DATA after `room.stale_after_s`; never "available" | `server/app.py` |
| Network down, node alive | publisher queues vectors and sends them in order when the server returns | `server/publisher.py` |
| Partial occlusion / ambiguous evidence | `low_confidence` flag; low-confidence LIBRE does not count as free | `pipeline/decision.py`, `pipeline/room.py` |
| Camera knocked | RECALIBRATE status, room level suspended | `vision/geometry.py`, `pipeline/node.py` |
| Furniture moved for good | seat reads OBJETO until `reset_background` (key `r`) | `vision/background.py` |
