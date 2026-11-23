# Evaluation protocol (Hito 3, section 5.4)

> "No basta con demostrar que el programa funciona": the report needs experimental evidence,
> metrics justified by the Hito 1 literature, and an honest account of strengths and limitations.

## 1. Data split

- **Calibration sessions** (at least 2): used by `tools/fit_params.py` to fit the normalisation
  constants and every aggregator's parameters.
- **Test sessions** (at least 2, other times of day / lighting): only used by `tools/evaluate.py`.
- Split **by session, never at random** (Hito 2 §12.2). `evaluate.py` prints a warning if a test
  session was also used for fitting.
- Justification: de Almeida et al. (2015, E03) lose 11.9 percentage points when the test scenario
  differs from training; a random split of frames from the same session would hide that.

## 2. Unit and protocol

- Unit: one seat at one decision instant (2 per second).
- **Steady state**: decisions within one window length (default 20 s) after a ground-truth change
  are excluded from the confusion matrix. A windowed system is late by design; counting that as
  misclassification would mix two different properties.
- **Transitions** are scored separately as latency: seconds from the true change until the
  prediction shows the new state for 3 consecutive decisions.
- Warm-up decisions (start of a session, background still being learned) are excluded and counted.

## 3. Metrics and their source in the Hito 1 RSL

| Metric | Why | Literature (RSL §11.4) |
|---|---|---|
| 3x3 confusion matrix (primary) | shows the direction of errors; the critical cell is PERSONA predicted as LIBRE | E04 (Nguyen et al., 2015) reports per-state precision/recall with a multi-state confusion matrix |
| Precision, recall, F1 per class | OBJETO will be the minority class; a global average would hide it | E04, E06 (Bouwmans, 2012: F-measure) |
| Recall of PERSONA | the error asymmetry of Hito 2 §3.3 makes it the metric that matters most | design decision, checked through E04's per-state reporting |
| Accuracy | context only (class imbalance) | E01 (Bong et al., 2008), E03 |
| ROC AUC of G, occupied vs free | evaluates layer 2 independently of any threshold | E02 (Huang & Wang, 2010), E03, E06 |
| Processing time per frame, fps, end-to-end latency | the literature treats occupancy as slow and reports cost | E01 (2 fps), E02 (~30 s per image), E04 (up to 21 s delay) |

Acceptance criteria declared in Evaluación Q23: end-to-end latency ≤ 30 s; the node sustains 2 fps
with margin (budget 500 ms per frame).

## 4. Central experiment (Hito 2 §11.2)

The same logged descriptors are re-aggregated by each operator and passed through the same 27 rules:

| Variant | Layer-2 operator | Source |
|---|---|---|
| `crisp_and` | thresholds on h1, h2, then AND (votes without degree) | COINS, Bong et al. (2008, E01) |
| `weighted_mean` | additive measure, λ = 0 | the regime of El Baf et al. (2008, E05), densities summing to 1 |
| `choquet_hito2` | Choquet, densities 0.42/0.30/0.12 (λ ≈ +0.717), not fitted | Hito 2 §3.2 |
| `choquet_pos` | Choquet, fitted, sum < 1 (λ > 0, superadditive) | Hito 2's regime |
| `choquet_neg` | Choquet, fitted, sum > 1 (λ < 0, subadditive) | added: see below |
| `online` | whatever the node used while running | for latency and sanity |

Why `choquet_neg` is included: with λ > 0 the Choquet integral is pulled toward the minimum of the
evidences (closer to AND, the operator the RSL criticises); with λ < 0 toward the maximum. Which
regime fits indoor seats is an empirical question, so both are fitted and compared. For the
densities 0.42/0.30/0.12, h = (1, 1, 0) gives G = 0.810 versus 0.85 for the additive measure: the
coalition is superadditive (0.810 > 0.42 + 0.30) but lower than the normalised weighted mean.

How parameters are fitted (`tools/fit_params.py`): every density vector on a 0.05 grid is scored
by the AUC of G (occupied vs free) on the calibration set; the candidates within 0.005 of the best
AUC are re-ranked by end-to-end macro F1 through the Mamdani rules. The crisp baseline is tuned on
the same data with the same effort, otherwise the comparison is not fair.

Reading the result:
- If a Choquet variant beats `crisp_and` on test sessions (macro F1, recall PERSONA, AUC), the
  hypothesis holds **for this prototype**.
- If it does not, report it as a documented negative result (Hito 2 §2.2: still a valid finding).
- Differences of one or two points on a few hundred decisions per class may be noise: report the
  numbers per session too, and say so if the ranking changes between sessions.

## 5. What goes into the Hito 3 report

1. Table from `summary.md` (central experiment) and the confusion matrix of the chosen variant.
2. One timeline figure per test session (`tools/plot_timeline.py`).
3. Latency and processing time (node on the laptop; the Pi is future work).
4. Labelling agreement (Cohen's κ, from `tools/agreement.py`).
5. Alpha → Beta corrections with before/after numbers (`docs/ISSUES_ALPHA.md`; e.g. `--background blind` vs `selective`).
6. Limitations: one table, few sessions, few people, phone camera, laptop node, offline
   re-aggregation uses descriptors from the online run, synthetic results are not evidence.
