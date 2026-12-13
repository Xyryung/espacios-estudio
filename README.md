# Sistema de Visión Artificial para Disponibilidad de Espacios de Estudio

Prototype for *Ingeniería de Sistemas Inteligentes*, Hito 3.
It implements the design of Hito 2: a fixed camera (oblique view from a high corner in the recordings), one region of interest per seat,
classical descriptors, a **Choquet integral** to aggregate them, a **Mamdani** system with 27
rules for the seat state (LIBRE / OBJETO / PERSONA) and a second Mamdani system with 9 rules
for room availability (NULA / BAJA / MEDIA / ALTA). Every decision carries its full trace.

```
video ──► per-seat ROI ──► background model ──► d1..d5 ──► Choquet (G) ──► Mamdani (27) ──► seat state
                                                                                              │
              dashboard ◄── availability API ◄── Mamdani (9) ◄── room aggregation ◄──── HTTP ─┘
```

| Layer (Hito 2 §3) | Code |
|---|---|
| 1. Descriptors d1–d5 | `src/espacios/vision/` (`descriptors.py`, `background.py`, `geometry.py`) |
| 2. Choquet integral, Sugeno λ-measure | `src/espacios/fuzzy/choquet.py`, `pipeline/aggregators.py` |
| 3. Mamdani seat-state system | `src/espacios/fuzzy/mamdani.py` + `knowledge/rules_state.yaml` |
| 4. Room availability | `src/espacios/pipeline/room.py` + `knowledge/rules_room.yaml` |
| Knowledge base (facts, rules, measures) | `knowledge/` (data, editable without touching code) |
| Inference node | `src/espacios/pipeline/node.py` |
| Services (API, history, SSE) | `src/espacios/server/app.py` |
| Explanation subsystem | `SeatDecision.trace()`, `MamdaniSystem.explain()`, dashboard "traza" |

More detail: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). Deviations from Hito 2 and the
problems found while building are logged in [`docs/ISSUES_ALPHA.md`](docs/ISSUES_ALPHA.md).

---

## 1. Setup (Windows 11, PowerShell)

```powershell
cd espacios-estudio
py -3.11 -m venv .venv            # any Python 3.10+ works
.venv\Scripts\Activate.ps1        # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -e ".[dev]"          # or: pip install -r requirements.txt
pip install matplotlib            # only for tools/plot_timeline.py
winget install Gyan.FFmpeg        # for tools/prepare_video.py; reopen the terminal afterwards
pytest                            # 54 tests, about a minute
```

The tests check the fuzzy core against the numbers you published (Evaluación Q9 and Q14,
λ = 0.717 for densities 0.42/0.30/0.12), the rule bases (complete, consistent, continuous),
the vision pipeline on synthetic video, the server and the whole tool chain.

## 2. Try everything now, without recordings

```powershell
python tools/make_synthetic.py --out data/sessions/syn01.mp4 --labels data/labels/syn01.csv --seed 1
python tools/make_synthetic.py --out data/sessions/syn02.mp4 --labels data/labels/syn02.csv --seed 2
python tools/run_node.py data/sessions/syn01.mp4 --rois knowledge/rois/sala_demo.json --log data/logs/syn01.jsonl --show
python tools/run_node.py data/sessions/syn02.mp4 --rois knowledge/rois/sala_demo.json --log data/logs/syn02.jsonl
python tools/fit_params.py --logs data/logs/syn01.jsonl --labels data/labels/syn01.csv --out data/results/fit_syn.yaml
python tools/evaluate.py --logs data/logs/syn02.jsonl --labels data/labels/syn02.csv --params data/results/fit_syn.yaml --out data/results/eval_syn
```

Synthetic scenes are deliberately clean: every aggregator scores near 1.0 on them. They prove
the code runs; they are **not** evidence for the report.

## 3. Workflow with real recordings

Read [`docs/RECORDING.md`](docs/RECORDING.md) before recording.

| Step | Command | Output |
|---|---|---|
| 1. Check the phone settings on 3–5 min of the empty table | `python tools/stability_check.py data/sessions/empty.mp4` | PASS / FAIL with the likely cause |
| 2. Convert each recording | `python tools/prepare_video.py raw/VID_x.mp4 data/sessions/s01.mp4` | 854x480 H.264, constant fps, no audio |
| 3. Mark the seats once per camera position | `python tools/calibrate_rois.py data/sessions/s01.mp4 --at 3 --out knowledge/rois/mesa.json` | ROI JSON + reference frame |
| 4. Run the node, keep the log | `python tools/run_node.py data/sessions/s01.mp4 --rois knowledge/rois/mesa.json --log data/logs/s01.jsonl --show` | per-seat JSONL |
| 5. Label (you and a friend, separately) | `python tools/label_tool.py data/sessions/s01.mp4 --rois knowledge/rois/mesa.json --session s01 --out data/labels/s01_a.csv` | interval CSV ([`docs/LABELING.md`](docs/LABELING.md)) |
| 6. Agreement between labellings | `python tools/agreement.py data/labels/s01_a.csv data/labels/s01_b.csv` | Cohen's κ + disagreements |
| 7. Fit on **calibration** sessions only | `python tools/fit_params.py --logs data/logs/s01.jsonl data/logs/s02.jsonl --labels ... --out data/results/fitted_params.yaml` | normalisation + aggregator parameters |
| 8. Evaluate on **test** sessions | `python tools/evaluate.py --logs data/logs/s03.jsonl --labels ... --params data/results/fitted_params.yaml --out data/results/eval` | `summary.md` with the tables for the report |
| 9. Figures | `python tools/plot_timeline.py --decisions data/results/eval/decisions_choquet_pos.csv --labels ... --session s03 --out fig.png` | truth vs prediction per seat |

The protocol and how to read the numbers: [`docs/EVALUATION.md`](docs/EVALUATION.md).

### Current calibrated configuration

`knowledge/fitted/fit_on_s01.yaml` and `fit_on_s02.yaml` hold the parameters fitted on each
recorded session. Use the one fitted on the OTHER room when you run or evaluate a session:

```powershell
python tools/run_node.py data/sessions/s02.mp4 --rois knowledge/rois/s02.json --session s02 --params knowledge/fitted/fit_on_s01.yaml --log data/logs/s02.jsonl --show
python tools/evaluate.py --logs data/logs/s02.jsonl --labels data/labels/s02_kenneth.csv --params knowledge/fitted/fit_on_s01.yaml --out data/results/eval_s02
```

Results so far and every correction made after the first recordings: `docs/ISSUES_ALPHA.md`.

## 4. Live mode (demo)

```powershell
# terminal 1: services
uvicorn espacios.server.app:app --port 8000
# terminal 2: node on a USB webcam (0) or a phone stream URL, with traces for the diagnostic view
python tools/run_node.py 0 --rois knowledge/rois/mesa.json --params knowledge/fitted/fit_on_s02.yaml --publish http://127.0.0.1:8000 --trace --show
# browser: http://127.0.0.1:8000
```

A replay can stand in for the camera: pass a video file and `--realtime`. Without a node,
`python tools/simulate_node.py` feeds fake rooms to the server. Keys in the node window:
`q` quit, `space` pause, `r` reset the background (scene must be empty), `e` print the explanation
of every seat.

## 5. Changing the knowledge

Everything the engine knows is in `knowledge/` and is validated at start-up:

- `measures.yaml`: membership-function breakpoints (Figure 3 of Hito 2), Choquet densities,
  normalisation constants, window size, background and decision parameters.
- `rules_state.yaml`, `rules_room.yaml`: the 27 and 9 rules. A missing combination, two
  contradicting rules or an undefined term stops the program with the list of problems.
- `rois/*.json`: the seats (base de hechos).

## 6. Campus test data (JSON contracts)

`data/campus/` holds the three JSON contracts of the integrated report (Capítulo 2.3): `conocimiento_dominio.json`
(rooms, linguistic variables, Choquet measure, 27 + 9 rules), `memoria_trabajo.json` (working-memory snapshot of real
log rows) and `dictamen_salida.json` (the request a node posts and the service reply). `tests/test_campus_contracts.py`
checks them against the code.

## 7. Privacy

Recordings, logs and results are git-ignored. Record only people who agreed to it, and delete
the raw videos once the labelled set is final (Hito 2 §10.6).
