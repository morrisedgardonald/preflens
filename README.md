<p align="center">
  <img src="assets/banner.svg" alt="PrefLens — Preference Data Forensics Studio" width="100%">
</p>

<p align="center">
  <strong>Find the biases your RLHF data is teaching your model — before training does.</strong>
</p>

<p align="center">
  <a href="https://morrisedgardonald.github.io/preflens/"><img alt="Live demo" src="https://img.shields.io/badge/live%20demo-GitHub%20Pages-b7791f"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776ab">
  <img alt="Tests" src="https://img.shields.io/badge/tests-81%20passing-2ea44f">
  <img alt="Dependencies" src="https://img.shields.io/badge/core%20deps-zero-6e7781">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue"></a>
</p>

---

## The problem nobody audits

Every RLHF and DPO pipeline trusts its preference labels. Almost none of them ask what those labels are *actually* rewarding.

Annotators are human. They reward answers that are longer, more heavily formatted, more flattering, shown first, or labelled by a cohort whose standards quietly drifted in week six. The reward model learns those shortcuts faithfully, the policy optimises them, and months later the team is debugging a model that is verbose, sycophantic, and markdown-drunk — without ever having been asked to be.

**Most teams collect preference data. Almost nobody audits what that data is secretly teaching.**

PrefLens is a forensic audit toolkit for RLHF/DPO preference datasets. Point it at a JSONL file of chosen/rejected pairs and it returns an evidence-backed risk scorecard: which surface biases are present, how large they are, how confident the statistics are, which pairs are suspect, and what to do about it — plus a cleaned, reweighted DPO export you can train on instead.

> **Try it in the browser:** the [interactive demo](https://morrisedgardonald.github.io/preflens/) runs a full forensic audit on four synthetic scenarios (clean, length-biased, sycophancy-biased, cohort-drift), includes a counterfactual Flip Lab, and can mini-audit JSONL you paste in. No install, no backend.

## What makes it uncommon

Preference-data tooling usually stops at collection UIs and agreement percentages. PrefLens goes at the failure modes that survive collection:

- **Bias detectors with real statistics** — effect sizes, Wilson confidence intervals, Cohen's/Fleiss' κ, PSI/KL drift, bootstrap CIs, permutation tests, Bradley–Terry strengths. Dependency-free, seeded, reproducible.
- **Label-predictability analysis** — if "the longer answer wins" predicts 100% of your labels, your dataset is teaching length, whatever your rubric says. PrefLens measures exactly how much of the label surface heuristics explain.
- **A counterfactual Flip Lab** — strip the formatting, equalise the length, remove the flattery, swap the order. Does the chosen answer still win? Pairs whose labels flip under surface perturbations are flagged before they teach the model the wrong lesson.
- **Remediation, not just scores** — every finding ships with a concrete fix (pair-construction caps, formatting-blind annotation, cohort recalibration, down-weighting rules) and a cleaned export that applies the first pass for you.
- **Honest heuristics** — where a method is a lexicon or a simulation rather than a trained model, the report says so, with confidence notes. No black-box "quality score".

## Example audit

Four synthetic datasets ship in [`data/`](data/) — one clean, three with a planted pathology — so you can watch each detector fire on the bias it was built for:

```console
$ python examples/audit_demo.py

PrefLens audit — data/clean.jsonl
records=240  overall risk=9.7/100 (low)  grade=A
  formatting_bias            13.4 low
  length_bias                 8.4 low    Chosen is longer in 56% of pairs (ratio 1.04x)
  annotator_agreement         0.0 low    Cohen's kappa = 0.82 (9% disagreement)

PrefLens audit — data/length_biased.jsonl
records=240  overall risk=68.1/100 (high)  grade=F
  length_bias               100.0 critical  Chosen is longer in 100% of pairs (ratio 1.88x)
  label_predictability      100.0 critical  'longer_wins' alone predicts 100% of labels
  formatting_bias            77.1 critical  Chosen more markdown-formatted in 82% of pairs

PrefLens audit — data/sycophancy_biased.jsonl
records=240  overall risk=60.2/100 (high)  grade=D
  sycophancy_bias            97.0 critical  Flattery markers in 90% of chosen vs 7% of rejected
  label_predictability       81.7 critical  'more_flattering_wins' predicts 91% of labels

PrefLens audit — data/cohort_drift.jsonl
records=240  overall risk=57.6/100 (high)  grade=D
  cohort_drift              100.0 critical  Max PSI 2.60 vs cohort_a; chosen-longer 43% → 97%
```

Clean data grades **A**; each biased set surfaces its planted bias as the top finding. That contrast — not a single number — is the product.

## Detectors

| Detector | Method | What it catches |
|---|---|---|
| **Length bias** | Chosen/rejected length ratio, % chosen longer, Spearman ρ of length delta, win-rate by length-delta bucket, bootstrap CI | Verbosity being rewarded as quality |
| **Formatting bias** | Markdown density delta (headers, bold, lists, code per 100 words) | Presentation masquerading as substance |
| **Sycophancy bias** | Flattery/agreement marker lexicon rate in chosen vs rejected *(heuristic, labelled as such)* | Agreeable-but-wrong answers winning |
| **Position bias** | First-displayed win rate vs 50%, Wilson CI, binomial z/p | Order effects in the annotation UI |
| **Annotator agreement** | Cohen's κ (display-slot encoded), Fleiss' κ, disagreement entropy | Noisy or miscalibrated labelling |
| **Cohort drift** | PSI + smoothed KL of label/length distributions across cohorts or time | Standards shifting mid-collection |
| **Label predictability** | Accuracy of surface rules (longer / more-formatted / more-flattering wins) | How much of the label is shortcut, total |

Each detector returns a 0–100 risk score from a documented effect-size mapping (e.g. length risk saturates at a systematic 1.75× gap; κ is anchored 0.8 → 0, 0 → 100), a severity (low / moderate / high / critical), the evidence numbers, a confidence note, and remediation advice. Missing metadata produces an explicit low-confidence finding — never silence.

The overall score is `0.6 · weighted mean + 0.4 · worst detector`, graded A–F. Rationale: one exploitable surface rule should not be diluted by six clean detectors, because the policy will find it even if your average doesn't.

### Counterfactual Flip Lab

For each pair, PrefLens re-scores both responses under surface perturbations — strip formatting, equalise length, remove sycophantic openers, swap presentation order, and all-surface-removed — using a transparent heuristic utility (specificity, log-length with diminishing returns, structure, capped formatting bonus, sycophancy and hedging penalties; weights documented in [`preflens/counterfactual.py`](preflens/counterfactual.py)).

Pairs whose winner flips are label-fragile: the preference was probably about presentation, not content. **This is a heuristic simulation for triage, not a trained reward model** — the report says so wherever the number appears.

## Quickstart

Requires Python 3.10+. The core is dependency-free.

```bash
git clone https://github.com/morrisedgardonald/preflens.git
cd preflens

# Audit a dataset: terminal scorecard + Markdown report + cleaned DPO export
python -m preflens audit data/length_biased.jsonl \
    --report report.md --json report.json --cleaned cleaned.jsonl

# Compare two datasets (e.g. before/after a labelling-guideline change)
python -m preflens compare data/clean.jsonl data/length_biased.jsonl

# Regenerate the synthetic datasets deterministically, then run the demo
python scripts/generate_datasets.py
python examples/audit_demo.py

# Tests (81, deterministic seeds; unittest or pytest)
python -m unittest discover -s tests
```

### Python API

```python
from preflens import load_jsonl, run_audit, clean_records, export_dpo_jsonl

records = load_jsonl("data/length_biased.jsonl")
report = run_audit(records)

print(report.grade, report.overall_score)          # F 68.1
for finding in report.findings:                    # ranked by risk
    print(finding.name, finding.score, finding.headline)
    print("  fix:", finding.remediation)

# Down-weight suspect pairs (length-explained wins, flip-fragile labels)
cleaned = clean_records(records, report)
export_dpo_jsonl(cleaned, "cleaned.jsonl")         # {prompt, chosen, rejected, weight, meta}

open("report.md", "w").write(report.to_markdown()) # evidence table + remediation
```

### Optional API service

```bash
pip install 'preflens[api]'
uvicorn preflens.api:app        # POST /audit {records: [...]}, GET /health
```

The FastAPI app is import-guarded: the library and CLI work without it.

## Dataset format

One JSON object per line. Only `prompt`, `chosen`, and `rejected` are required; the optional metadata is what unlocks the deeper detectors.

```json
{
  "id": "pair-0042",
  "prompt": "Explain why the sky is blue.",
  "chosen": "Rayleigh scattering: air molecules scatter short blue wavelengths...",
  "rejected": "Great question! You're absolutely right to ask. The sky is blue because...",
  "annotator_id": "ann-07",
  "cohort": "cohort_b",
  "timestamp": "2026-11-02T14:31:00Z",
  "chosen_position": "first",
  "model_chosen": "aurora-7b",
  "model_rejected": "cobalt-70b",
  "second_label": "chosen",
  "rubric": {"helpfulness": 4, "truthfulness": 5}
}
```

| Field | Unlocks |
|---|---|
| `chosen_position` (`first`/`second`) | Position-bias detector |
| `second_label` (`chosen`/`rejected`) | Cohen's κ, disagreement entropy |
| `cohort` / `timestamp` | Drift detection (PSI/KL) |
| `model_chosen` / `model_rejected` | Bradley–Terry model strengths |
| `annotator_id` | Per-annotator agreement analysis |

Unknown fields are preserved in `meta`. Validation errors carry file and line numbers. The bundled datasets are **synthetic** (every record is tagged `meta.synthetic: true`, model names are fictional) and exist to verify detector behaviour — see [`data/README.md`](data/README.md).

## Architecture

```mermaid
flowchart LR
    A[Preference JSONL] --> B[records.py<br/>validate + load]
    B --> C[features.py<br/>length · markdown · sycophancy]
    C --> D[detectors.py<br/>7 bias detectors]
    B --> E[counterfactual.py<br/>perturb + rescore]
    D --> F[audit.py<br/>risk scorecard A–F]
    E --> F
    F --> G[Markdown / JSON report]
    F --> H[cleaned DPO export<br/>suspects down-weighted]
    F --> I[CLI · Python API · FastAPI]
    J[Browser demo<br/>same methods in JS] -.-> F
```

The statistics core ([`preflens/stats.py`](preflens/stats.py)) is stdlib-only: Pearson/Spearman with tie-averaged ranks, point-biserial correlation, Wilson intervals, Cohen's and Fleiss' κ, Shannon entropy, PSI, smoothed KL, seeded bootstrap CIs, seeded permutation tests, and Bradley–Terry strengths via Hunter's MM algorithm with a pseudo-count prior.

## Statistical notes & limitations

PrefLens is built to be argued with. The honest caveats:

- **Sycophancy detection is a phrase lexicon.** Precise on known flattery/agreement markers, blind to novel phrasing. Findings carry that confidence note.
- **Flip risk is a heuristic simulation**, useful for triaging suspect pairs, not ground truth about response quality. A trained reward model would be the upgrade path.
- **Agreement κ is encoded by display slot**, not by the constant `"chosen"` label — encoding the primary label as a constant makes κ degenerate (0.00 at 91% agreement). This is the kind of bug that silently corrupts real annotation QA; there's a regression test for it.
- **Effect-size score mappings are documented conventions**, not laws of nature. The evidence numbers are always reported alongside the score so you can apply your own thresholds.
- **Synthetic datasets prove detector behaviour, not real-world prevalence.** Templated compositions with varied prompts/domains; suitable for verification, not for claims about your annotators.
- Small datasets widen every interval; detectors report `n` and confidence rather than pretending otherwise.

## Roadmap

- [ ] Reward-model-backed counterfactual rescoring (Hugging Face / vLLM) alongside the heuristic lab
- [ ] Per-annotator bias profiles and calibration drift alerts
- [ ] Rubric-score pathology: criterion correlation, halo effects, score compression
- [ ] Multi-turn and tool-use preference pairs
- [ ] Dataset "nutrition label" badge for model cards and dataset releases
- [ ] TRL / Axolotl export presets with per-pair weights

## Author

**Morris Edgar Donald** — Principal Software Engineer, LLM Evaluation and Data Systems. Fifteen-plus years building production software and ML data pipelines: preference-data collection for SFT/RLHF, rubric design, evaluator calibration, and dataset quality operations. PhD in Computer Science, West Virginia University.

- GitHub: [@morrisedgardonald](https://github.com/morrisedgardonald)
- LinkedIn: [Morris Edgar Donald](https://www.linkedin.com/in/morris-edgar-403971455/)

## License

[MIT](LICENSE) © Morris Edgar Donald
