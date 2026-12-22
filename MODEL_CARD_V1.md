---
language:
- ar
license: mit
base_model: asafaya/bert-mini-arabic
datasets:
- alsubari/arabic-grammar-errors
tags:
- grammatical-error-correction
- adapter
- pytorch
---

# Sahih • صحيح

A small adapter for human-reviewed Modern Standard Arabic writing suggestions and grammar correction research. It replaces words within a fixed set of 27 forms, mainly prepositions and other function words.

## Usage

Install the Sahih source project's Python 3.10 requirements. Place `adapter.safetensors` and `config.json` together in `artifacts/` at the project root. Run `python -m sahih.infer --folder artifacts "أبحث من كتاب جديد."` to get `أبحث عن كتاب جديد.` First load fetches the frozen base separately. This custom PyTorch adapter requires Sahih's loader and cannot be used directly with AutoModel or PEFT.

## Method

[Arabic BERT Mini](https://huggingface.co/asafaya/bert-mini-arabic/tree/aa66a0dafdb30f08882b4f0603a81c74af3d7ba1) sees one masked word per window of up to 64 tokens. A rank-32 update to its masked language prediction transform and a 27 × 27 table of source-specific biases are learned jointly (17,113 parameters). Decoding adds 2 to the logit for keeping the original word. Predictions use the original surrounding words independently.

## Data and training

[alsubari/arabic-grammar-errors](https://huggingface.co/datasets/alsubari/arabic-grammar-errors/tree/a864d405dff4513e2da3050c763225a098b87f81) supplies paired text. We reserved 2,000 validation rows for testing and sampled 1,000 development and 24,000 training pairs from train, excluding identical pairs and repeated whitespace-normalized strings. Only equal-length training pairs and aligned in-vocabulary positions contribute labels. Training used 70,164 positions, seed 42, AdamW at 0.003, batches of 96 and 10 epochs on an RTX 3060 laptop GPU. Epoch 8 minimized development cross-entropy.

## Evaluation

All 50,931 reference words count toward corpus word error rate (WER). Each model's keep bias was chosen on development pairs and their clean references. Clean changes count references modified on a separate pass.

| System | WER ↓ | Exact match ↑ | Clean changes ↓ |
|---|---:|---:|---:|
| Copy | 5.42% | 0.00% | 0/2,000 |
| Frozen base, bias 6 | 4.53% | 16.40% | 24/2,000 |
| Sahih, bias 2 | 4.41% | 18.55% | 14/2,000 |

## Limitations

Every scored input differs from its reference. Real error rates, dialects and specialist domains may yield different results. Upstream provenance is sparse. Repetition suggests artificial noise. Near duplicates may remain. Sahih misses agreement errors, can introduce semantic errors and cannot insert or delete words. Diacritics and attached clitics can prevent matching. Review suggestions before use.

## Licensing

MIT covers Sahih's adapter and code. The dataset card declares MIT. The [Arabic-BERT project](https://github.com/alisafaya/Arabic-BERT/blob/master/LICENSE) uses MIT, but its Hub card does not declare a separate weight license. No upstream checkpoint or training text is included.
