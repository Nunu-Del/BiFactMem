# Third-party sources and terms

The existing repository was based on [VTC-R1](https://github.com/w-yibo/VTC-R1). Its NTUITIVE license states **Non-Commercial Use Only** and is preserved verbatim in `LICENSE`. No additional rights to inherited VTC-R1 code or model assets are granted by this release, and no MIT/Apache relicensing is applied here.

The frozen BiFactMem implementation remains under its original paths in `experiments/posthoc_cot_compression/` so its registered file identities can be checked. The `bifactmem/` interface and static project page were added for this publication package on 2026-12-22; they are not modifications of the registered selector files.

The original inference checkpoint is [VTC-R1-Glyph](https://huggingface.co/yiboowang/VTC-R1-Glyph). Obtain model assets from their original distributors and observe their terms. Checkpoint weights are not redistributed in this repository.

The published comparisons name Selective Context and the LLMLingua family. External compressor weights and their third-party implementations are not bundled as new project assets. Their licenses remain with their respective distributors. Python, PyTorch, Transformers, Pillow, NumPy, and Accelerate retain their own licenses.

2WikiMultiHopQA and HotpotQA are the benchmark sources for the derived tasks. This release provides aggregate measurements and a hand-written synthetic software fixture, not a redistributed complete benchmark or raw-response archive. Existing project figures are used to explain the method and selected readback behavior; they do not constitute new evaluations.
