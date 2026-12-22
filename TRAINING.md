# Reproducing Sahih v2

Run from the repository root. Use Python 3.10, the pinned dependencies and a working internet connection for initial downloads. PowerShell setup with [uv](https://docs.astral.sh/uv/):

```powershell
uv venv --python 3.10
.\.venv\Scripts\Activate.ps1
$env:PYTHONUTF8 = "1"
# Optional on a compatible NVIDIA machine, before installing requirements
uv pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt
uv pip check
```

The reported runs used a 6 GiB RTX 3060 Laptop GPU and PyTorch 2.7.1+cu128. For CPU, skip the CUDA line. Smoke training is much faster than a full reproduction.

## Quick smoke test

```powershell
python -m sahih.train_v2 --smoke
python -m sahih.infer --folder artifacts/smoke-v2 "أبحث من كتاب جديد."
```

This downloads the raw data and Mini checkpoint and runs one epoch on 512 pairs. The smoke model checks the pipeline only. It has a smaller vocabulary and no tuned thresholds. It writes to its own directory.

## Full comparison

The historical commands below rebuild v1 for direct comparison. Skip that block if you already have the calibrated v1 adapter and config in `artifacts/`. Running training again overwrites that run's local checkpoints.

```powershell
python -m sahih.download
python -m sahih.prepare
python -m sahih.train
python -m sahih.evaluate
python -m sahih.infer --folder artifacts "أبحث من كتاب جديد."
```

Then run the v2 experiment. Each backbone downloads on demand. Running the first four commands is sufficient to use v2 for inference.

```powershell
python -m sahih.prepare_v2
python -m sahih.train_v2
python -m sahih.train_v2 --medium
python -m sahih.select_v2
python -m sahih.bench --baselines
python -m sahih.bench
python -m sahih.report_v2
python -m sahih.probes
python -m unittest -v
python -m sahih.package_v2
```

Keep the split seed and both training vocabulary settings synchronized when modifying the experiment. The Medium configuration's seed applies to training and sampling clean pairs. Both models read the splits generated with the seed in [v2.json](v2.json). The seeds control Python sampling, the batch order and PyTorch initialization. GPU kernels, hardware and library versions may change the results.

## What each stage does

1. **Data** — [alsubari/arabic-grammar-errors](https://huggingface.co/datasets/alsubari/arabic-grammar-errors) has 145,901 train and 16,212 validation pairs, an MIT tag and aligned source/reference fields. We retained it to compare directly with v1. The [download module](sahih/download.py) pins both models and the dataset by commit.
2. **Split** — We normalize whitespace, exclude identical pairs and disallow exact reuse of any source or reference string. We take the original 2,000 test rows from upstream validation, then 1,000 development and 80,000 training rows from upstream train. The first 24,000 training pairs are identical to v1. Another 2,000 validation rows are sampled after excluding all existing strings. This second holdout is conditional on training selection and comes from the same corpus. Related passages may remain.
3. **Labels** — We train only on equal whitespace-token counts. Each aligned pair of Arabic words becomes KEEP, an ending replacement after a common prefix of at least two characters with up to four characters removed or added, or a whole-word substitution. Edits occurring fewer than 12 times are ignored in the loss. The classifier predicts at the final WordPiece of each labeled word. Unaligned words, punctuation-attached forms and other unsupported targets do not contribute supervision. Word order errors can still lead to noisy alignments.
4. **Training** — We fine-tune the whole encoder and a 312-class head. Cross-entropy gives an edit four times the weight of KEEP. We use AdamW, 6% linear warmup, linear decay, gradient norm clipping at 1, dropout 0.1 and bfloat16 autocast on supported GPUs. Mini trains for six epochs on the 80,000 pairs. Medium trains for four epochs with 20,000 additional unchanged training references per epoch. Each run retains the best development loss and last checkpoint. Losses measure supported labels only.
5. **Selection** — We store float16 encoder differences against the pinned initial models and float32 classification heads. On development examples we compare the restored Mini and Medium models and two weighted averages of their logits. Mini gets 25% or 50% in the blends. The tokenizer vocabularies and learned tag order must agree. The balanced setting minimizes combined word errors across 1,000 noisy inputs and their 1,000 clean references, sweeping the edit margin from −1 to 10 in increments of 0.25 plus a fallback margin of 100. Careful uses the same model and minimizes noisy errors subject to changing at most ten clean development references and using at least the balanced margin. This target does not guarantee a 1% rate elsewhere.
6. **Inference** — A change is proposed only when the strongest non-KEEP logit beats KEEP by more than the margin and the transformation applies. All edits use the original sentence. Training truncates at 128 WordPieces. Inference uses overlapping windows with 32 tokens of overlap and favors the window with more context. Reconstruction preserves surrounding punctuation and whitespace.
7. **Evaluation** — Frozen Arabic BERT baselines rank the original 27 candidates at masked positions with the v1 pipeline. Each uses a development-tuned copy bias from 0 through 8. These are constrained masked-LM comparisons. A randomly initialized edit head would have no meaningful mapping to correction tags. Noisy results include every word, including unsupported errors. Clean changes count reference sentences modified in a separate pass. Paired percentile intervals resample 2,000 sentence indices with replacement for each of 2,000 replicates, using seed 42.

## Local artifacts

| Path | Contents |
|---|---|
| `data/v2/` | Disjoint train, dev, test and fresh JSON pairs |
| `artifacts/v2/` | Mini checkpoints, loss, baseline cache and comparison metrics |
| `artifacts/v2-medium/` | Medium checkpoints and loss |
| `artifacts/best/` | Local inference configuration and selected parameters |
| `artifacts/release-v2/` | Upload directory, inference code, licenses, model card and SHA-256 manifest |
| [reports/v2](reports/v2/) | Versioned aggregate results, sweep and figures |

Raw pairs, model checkpoints and environments are ignored by Git. Review the model card against your new scores before uploading a retrained release.
