# PrefLens demonstration data

**All datasets in this folder are synthetic.** They were produced by
`scripts/generate_datasets.py` (seeded, deterministic) from templated
sentence banks to exhibit known, controlled bias signatures so detector
behaviour can be verified end to end. They make no claim about any real
annotation vendor, model, dataset, or client. Every record carries
`meta.synthetic = true` and `label_source = "synthetic_generator"`;
model names (`aurora-7b`, `borealis-13b`, `cobalt-70b`, `delta-mini`)
are fictional.

| File | Records | Intended signature |
|---|---:|---|
| `clean.jsonl` | 240 | Chosen wins on substance; length, formatting, flattery and position balanced; high annotator agreement |
| `length_biased.jsonl` | 240 | Chosen systematically ~1.6–2.2× longer with padding, heavier formatting |
| `sycophancy_biased.jsonl` | 240 | Chosen opens with flattery/agreement, sometimes agreeable rather than correct |
| `cohort_drift.jsonl` | 240 | Cohort A clean; cohort B labels drift toward verbose/formatted/flattering over time |

Regenerate with `python3 scripts/generate_datasets.py`.
