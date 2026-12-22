# Reproducibility scope

## Scientific implementation

The scientific selector is `v22_joint_precision_evidence_budget_v1`, condition `v22_combined`, frozen on 2026-11-25. The release preserves the original 59-file registered identity and all required imported ancestor modules byte for byte. `python -m bifactmem verify` checks the copied files against `provenance/source_manifest.json`.

The public wrapper executes these original stages in sequence:

1. `vtc_adaptive_v2_2.algorithm.select_memory`
2. `vtc_adaptive_v2_2_budget_utilization.algorithm.select_memory`
3. `vtc_adaptive_v2_2_precision_evidence.protection.select`
4. `vtc_adaptive_v2_2_precision_evidence.algorithm.select_precision`
5. `vtc_adaptive_v2_2_joint_budget.algorithm.select_combined`

The wrapper does not tune candidate thresholds, scores, tie-breaking, source spans, precision fields, or fallback conditions. Optional core rewriting remains part of the original full procedure. The precision/evidence additions introduce no extra model calls.

## Inputs and separation

The construction input includes the old question, generated old answer, reasoning trace, and an attribute-path flag determined from the old task. Future questions and accepted aliases are loaded only by the separate readback command after memory records are sealed. A memory may be empty, one-sided, or unconfirmed; these states must remain in the denominator.

The release includes a synthetic fixture for exercising the API. It does not bundle the complete experimental cohorts, historical source generations, rewrite caches, responses, or heavyweight checkpoints. Full historical reproduction additionally requires the corresponding source populations and frozen model/runtime identities; the included summary CSVs are not a replacement for those inputs.

The archived `experiments/` modules retain their original names and defaults to preserve identity. Historical `run_batch.py` scripts may refer to experiment-specific input files or server layouts. Use the public `bifactmem` CLI for new inputs; consult the individual scientific modules when reconstructing archived studies.

## Reported populations

| Population | Sources | Future questions | Interpretation |
|---|---:|---:|---|
| 2Wiki development | 1,108 | 2,216 | Inspected during method construction |
| HotpotQA development | 1,090 | 2,180 | Inspected during method construction |
| Later 2Wiki | 4,882 | 9,764 | Historical source IDs and fact edges excluded; context reuse allowed |

These tasks derive one factual question per subject from comparison examples. They are not the official original benchmark tasks. Answer-string visibility and minimum trace length are eligibility filters, not semantic verification of every trace.

## Metrics and cost

Strict EM and token F1 follow the frozen normalization and accepted-alias rules. EM, F1, and mean added tokens average over actual future questions. Joint averages the event that both questions are correct over source instances. A year-level sensitivity score is secondary; it does not certify additional month/day values.

The original VTC construction budgets are 128, 192, and 256. Inference settings are recorded in `configs/checkpoint_identity.json`. Target-reader transfer reused the original sealed B128 memories and did not impose a new native B128 ceiling. Token counts across tokenizers should not be interpreted as directly comparable compute costs.

The summary data retain their audit/evidence fields. Some external comparisons derive from audited historical predictions; availability of a CSV does not establish a new GPU execution or upgrade the underlying raw-response evidence.

## What is checked locally

The CPU suite verifies composition of the frozen stages, preservation of core and precision records, source/evaluation isolation, sealing, actual-input audit behavior, and scoring aggregation. The release also checks website links, data integrity, responsive layout, and interactive table behavior. Synthetic counters and responses in software tests are explicitly not new experimental results. Full model inference requires the documented external checkpoint and GPU environment.
