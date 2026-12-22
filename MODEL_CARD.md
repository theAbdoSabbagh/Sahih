---
language:
- ar
license: mit
base_model:
- asafaya/bert-medium-arabic
- asafaya/bert-mini-arabic
datasets:
- alsubari/arabic-grammar-errors
tags:
- grammatical-error-correction
- pytorch
- arabic
---

# Sahih v2 • صحيح

Sahih suggests Modern Standard Arabic word corrections. Use it for human-reviewed proofreading and research. It can introduce mistakes, especially in already correct text.

## Run a downloaded release

The Hub bundle contains the loader and local demo. From the downloaded directory use Python 3.10 and uv.

```sh
uv venv --python 3.10
uv pip install -r requirements.txt
uv run --no-project python -m sahih.infer "يعتمد النجاح من العمل الجاد."
uv run --no-project python -m sahih.infer --mode careful "هذه كتاب مفيد."
uv run --no-project python -m sahih.demo
```

The first example produced `يعتمد النجاح على العمل الجاد.` in balanced mode. Open the demo at http://127.0.0.1:8765/. Keep the release files together. The custom loader downloads two pinned base models and adds the stored changes locally. The files are not standalone Transformers or PEFT checkpoints.

## Architecture and training

A weighted average of edit scores combines [Arabic BERT Medium](https://huggingface.co/asafaya/bert-medium-arabic/tree/231aafad19edf94428ab270742008ca5bd334e8e) (75%) and [Mini](https://huggingface.co/asafaya/bert-mini-arabic/tree/aa66a0dafdb30f08882b4f0603a81c74af3d7ba1) (25%). The two taggers contain 42,027,320 and 11,563,320 parameters. Each predicts 120 replacement words, 191 suffix transformations or KEEP. The release stores float16 encoder differences and float32 classifier heads in safetensors.

[alsubari/arabic-grammar-errors](https://huggingface.co/datasets/alsubari/arabic-grammar-errors/tree/a864d405dff4513e2da3050c763225a098b87f81) provided 80,000 equal-length training pairs and 1,000 development pairs. Medium also trained on 20,000 unchanged references sampled from training. Exact whitespace-normalized strings never cross splits. The data split seed was 42. Minimal edit frequency was 12. Training uses aligned standalone Arabic words, truncation at 128 WordPieces, weighted cross-entropy (4× for edits) and AdamW. Both encoders were fully fine-tuned on an RTX 3060 Laptop GPU.

| Run | Seed | Batch | Encoder LR | Head LR | Selected epoch |
|---|---:|---:|---:|---:|---:|
| Mini | 42 | 128 | 0.00008 | 0.001 | 4 of 6 |
| Medium | 73 | 96 | 0.00005 | 0.001 | 2 of 4 |

Development loss selected checkpoints. Development errors on noisy and clean inputs selected the blend and balanced margin of 3.25. Careful uses a 5.0 margin to reduce edits. The 1% clean-change development target can be exceeded on new text.

## Measured results

Each test contains 2,000 erroneous pairs from upstream validation. WER is total whitespace-word edit distance divided by reference word count. Exact is the fraction matching the entire reference. Clean changes count modified references in a separate pass. Frozen baselines use masked-word prediction over the 27 v1 candidates. The reported v2 scores use the distributed compressed format.

| System | Original WER ↓ | Exact ↑ | Clean changes ↓ | Fresh WER ↓ | Exact ↑ | Clean changes ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Copy input | 5.42% | 0.00% | 0 | 5.30% | 0.00% | 0 |
| Frozen Mini | 4.53% | 16.40% | 24 | 4.48% | 15.35% | 36 |
| Frozen Medium | 4.27% | 21.70% | 25 | 4.22% | 20.25% | 24 |
| Sahih v1 | 4.41% | 18.55% | 14 | 4.38% | 17.00% | 16 |
| v2 careful | 2.95% | 46.00% | 12 | 2.93% | 44.95% | 25 |
| **v2 balanced** | **2.54%** | **54.45%** | 49 | **2.53%** | **52.90%** | 83 |

## Limitations

Both tests use one corpus with repetitive substitutions and sparse provenance. These results do not establish accuracy on natural writing or dialects. Some references can be imperfect. The model can substitute words and change endings but cannot insert, delete or reorder whole words. It misses some verb and number agreement errors. It may alter meaning. Review changes before use.

## Attribution

Sahih's original code and contributions use MIT. The dataset card declares MIT. The [Arabic-BERT project](https://github.com/alisafaya/Arabic-BERT/blob/master/LICENSE) publishes an MIT notice. The upstream Hub cards omit separate weight license metadata. The pretrained checkpoints are fetched separately. Cite the [dataset](https://doi.org/10.57967/hf/8000), [Arabic-BERT](https://github.com/alisafaya/Arabic-BERT) and the Sahih v2 release used.
