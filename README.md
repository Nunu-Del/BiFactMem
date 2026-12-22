# BiFactMem

**Budget-Constrained Chain-of-Thought Compression for Future Factual Question Answering**

[Project website](https://nunu-del.github.io/BiFactMem/) · [Experimental figure gallery](https://nunu-del.github.io/BiFactMem/#experiment-figures)

BiFactMem constructs one reusable textual memory from a completed comparison question, its model-generated answer, and the source reasoning trace. The same sealed memory supports two subsequent factual questions, one per subject. Concrete future questions, their labels, and prediction scores are excluded from construction.

The method combines subject-bound core selection, source-supported value-precision anchors, and compatible evidence selection under a **complete-reader-input** budget. The scientific selector is frozen as `v22_joint_precision_evidence_budget_v1` (`v22_combined`, 2026-11-25).

![BiFactMem framework](docs/assets/framework.png)

## Release contents

- `bifactmem/`: a small public API and CLI composing the original stages.
- `experiments/`: byte-preserved scientific implementation and the required historical dependency chain; all 59 registered frozen files are included.
- `examples/`: a clearly labeled **synthetic software fixture**, with construction input and evaluation questions in separate files.
- `results/`: audited cohort-level CSV summaries.
- `provenance/`: frozen selector identity and source-file checksums.
- `docs/`: the static project website for GitHub Pages.

This release contains no manuscript or supplementary PDFs, checkpoint weights, complete raw-response archives, or full benchmark populations. Published aggregate results are historical measurements; running the synthetic fixture does not reproduce those measurements.

## Install and verify

Python 3.10+ is supported for the public software interface; Python 3.11 is recommended. Core selection and the CPU software checks use the standard library.

```bash
python -m pip install -e .
python -m bifactmem verify
python -m unittest discover -s tests -v
```

For actual VTC token counting, optional rewriting, and readback:

```bash
python -m pip install -r requirements.txt
```

Obtain the [VTC-R1-Glyph checkpoint](https://huggingface.co/yiboowang/VTC-R1-Glyph) separately, under its applicable terms. The runtime loads an existing local directory and does not silently fetch weights. Textual inference uses BF16 on one CUDA GPU. The reported runs used Python 3.11.11, PyTorch 2.6.0+cu124, Transformers 4.57.1, CUDA 12.4, and an NVIDIA A100-PCIE-40GB. Additional environment details and checkpoint digests are in `configs/checkpoint_identity.json`.

## Construct one sealed memory

The example source contains only the completed historical task. Its movie names and facts are synthetic; it is provided to exercise the software interface.

```bash
python -m bifactmem compress \
  --source examples/source.json \
  --model-path /path/to/VTC-R1-Glyph \
  --budget 128 \
  --output outputs/example_memory.json
```

The bounded rewrite callback is enabled by default and loads the model only if a rewrite is requested. `--no-rewrite` explicitly disables that optional stage and records this different execution mode. It must not be described as a new measurement of the full paper configuration.

Use `--verify-weights` to compare every processor/configuration file and all five model shards with the reported checkpoint. Reading the complete weights for verification can take time and I/O. Construction otherwise records the observed processor hashes without claiming full checkpoint equivalence.

Supported ceilings are **128, 192, and 256**. Set `use_attribute` in the source file from the old task's relation before construction; do not choose it using future labels or accuracy.

## Audit and answer the two future questions

Only after the memory file has been sealed:

```bash
python -m bifactmem readback \
  --memories outputs/example_memory.json \
  --questions examples/questions.json \
  --model-path /path/to/VTC-R1-Glyph \
  --output outputs/example_readback.json
```

Both actual prompts are checked before any readback generation. A budget violation stops the run; it does not trigger question-specific reselection, truncation, or sample removal. The command uses the original VTC prompt wrapper, generation function, and short-answer parser. It reports strict EM, token F1, source Joint, and mean added-input tokens. Inference results and raw responses stay in the ignored `outputs/` directory.

## Budget definition

Added tokens are the difference between the complete future-reader input with the past record and the actual no-memory input. The old question, old answer, memory, and wrapper all contribute. An empty memory uses the true no-memory prompt and costs zero added tokens.

Construction uses the fixed placeholder `What is the requested fact?` with an allowance of `B - 3`. After sealing, both actual question prompts must satisfy `0 <= added tokens <= B`; complete input is limited to 8,192 tokens. The three-token reserve is an operational margin, not a guarantee for arbitrary tokenizer boundaries.

The CPU tests use explicitly synthetic counters only for software checks. They are not tokenizer measurements or factual-readback experiments.

## Reported B128 results

| Population | Sources / questions | Method | EM (%) | Joint (%) | Mean added tokens |
|---|---:|---|---:|---:|---:|
| 2Wiki development | 1,108 / 2,216 | BiFactMem | 89.62 | 82.58 | 116.58 |
| 2Wiki development | 1,108 / 2,216 | LLMLingua-2 | 68.73 | 55.14 | 119.27 |
| New-ID/new-fact 2Wiki | 4,882 / 9,764 | BiFactMem | 89.91 | 83.00 | 116.37 |
| New-ID/new-fact 2Wiki | 4,882 / 9,764 | LLMLingua-2 | 71.94 | 59.24 | 119.56 |
| HotpotQA development | 1,090 / 2,180 | BiFactMem | 94.59 | 90.73 | 112.68 |
| HotpotQA development | 1,090 / 2,180 | LLMLingua-2 | 95.46 | 92.20 | 119.56 |

These are derived two-branch factual-readback tasks, not the original benchmarks' official QA scores. The development and HotpotQA populations were inspected during method construction. The later 2Wiki population excludes historical source IDs and normalized fact edges while allowing context reuse.

Cross-reader results reuse VTC-built B128 memories verbatim. Target-reader token counts are measured natively; **a new native B128 ceiling is not enforced**. Those results are available separately in `results/reader_transfer.csv`.

All three budgets and the complete published method comparisons are available in the CSV summaries. See [reproducibility notes](REPRODUCIBILITY.md) for the boundaries of this release.

## Experimental figures

The [interactive figure gallery](https://nunu-del.github.io/BiFactMem/#experiment-figures) contains five views, each with full-size SVG and PNG downloads. All figures summarize existing measurements; no additional model inference was run for these visualizations.

### Budget scaling on 2Wiki development

![Quality and complete-input cost of five methods across three token ceilings](docs/assets/experiments/budget-scaling.svg)

1,108 sources and 2,216 derived future questions, evaluated at B = 128, 192 and 256. The four panels report strict EM, F1, Joint and mean added-input tokens.

### Component ablation

![Strict EM, Joint and mean input cost for the full method and two component removals](docs/assets/experiments/ablation.svg)

The three configurations match the main ablation comparison: full BiFactMem, w/o source precision and w/o auxiliary evidence. Removal can affect subsequent selection and realized cost; the auxiliary-evidence effect depends on the budget. The plot uses nine rows from [the audited ablation CSV](results/ablation.csv).

### Frozen-memory reader transfer

![EM, Joint, paired gains and native input cost under the original and two transfer readers](docs/assets/experiments/reader-transfer.svg)

The original VTC B128 memories are reused verbatim on 1,108 sources. Target-reader costs use native tokenizers; a new native B128 ceiling is not imposed. Intervals are pointwise source-cluster 95% intervals.

<details>
<summary>More figures: empirical quality–cost fronts and HotpotQA</summary>

![Empirical EM and Joint versus mean input cost on 2Wiki development](docs/assets/experiments/quality-cost.svg)

Pareto membership describes measured operating points and is not a significance test or a claim of practical optimality.

![HotpotQA strict EM versus input cost and token savings relative to LLMLingua-2](docs/assets/experiments/hotpotqa.svg)

HotpotQA uses 1,090 sources and 2,180 derived questions. The left EM axis is broken, with different scales in its two segments. BiFactMem's lower input cost is accompanied by a modest EM reduction relative to LLMLingua-2.

</details>

The four existing exports are preserved byte for byte. [Figure provenance](provenance/experiment_figures.json) records their identities; [ablation plot provenance](provenance/ablation_plot.json) records all 27 plotted values. To regenerate the ablation figure:

```bash
python -m pip install -e ".[figures]"
python scripts/plot_ablation.py
```

## Website

The project page is plain HTML, CSS, and JavaScript, with figures and audited CSV-derived tables. Preview it from the repository root:

```bash
python -m http.server 8000 --directory docs
```

Open `http://localhost:8000/`. For GitHub Pages, publish `main` / `docs`. No manuscript PDFs are included.

## License and acknowledgements

The existing NTUITIVE non-commercial license is preserved in [LICENSE](LICENSE). This release does not relicense inherited code as MIT or Apache. Model checkpoints and dependencies have their own terms. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

BiFactMem builds on the VTC-R1 research environment and uses VTC-R1-Glyph for the original reader and optional rewrite. Comparisons include Selective Context, LLMLingua-2, original LLMLingua, and LongLLMLingua. Benchmark sources are 2WikiMultiHopQA and HotpotQA.

## Citation

Software citation metadata is in [CITATION.cff](CITATION.cff). The project page currently provides a title-based software citation; paper author metadata and PDF links are not published in this release.
