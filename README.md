# Sahih v2 • صحيح

A local Arabic proofreading model that suggests word replacements and changes to word endings.

**42.3% fewer word errors than v1** on the original test set, with a similar **42.2% reduction** on a new holdout from the same corpus. On the original 2,000 examples, exact corrections rose from 371 to 1,089. Balanced mode makes more unnecessary edits. Choose careful mode when preserving the original text matters most.

[Model card](MODEL_CARD.md) · [Training guide](TRAINING.md) · [All example outputs](reports/v2/probes.md) · [v1 card](MODEL_CARD_V1.md)

## Examples

These are model outputs from hand-written probes. V2 balanced matched 9 of the 12 suggested references, compared with 4 for v1. These illustrations are separate from the benchmark.

| Input | v1 | v2 balanced |
|---|---|---|
| يعتمد النجاح من العمل الجاد. | يعتمد النجاح في العمل الجاد. | يعتمد النجاح على العمل الجاد. |
| هذه كتاب مفيد. | هذه كتاب مفيد. | هذا كتاب مفيد. |
| قرأت قصة قصير. | قرأت قصة قصير. | قرأت قصة قصيرة. |
| الطلاب يذهب إلى المدرسة. | الطلاب يذهب إلى المدرسة. | الطلاب يذهب إلى المدرسة. |

Both versions missed the plural verb **يذهبون** in the final example. Context matters too. Balanced mode fixed `هذا فتاة جميلة.` in isolation but missed it when followed by `أبحث من كتاب جديد.`.

## Results

Each column group covers 2,000 held-out error/correction pairs. The original test has 50,931 reference words and the fresh test has 51,156. Word error rate (WER) divides total word-level Levenshtein distance by the number of reference words. Exact match requires the complete reference. Clean changes count how many of the 2,000 references were modified when passed through the system separately.

| System | Original WER ↓ | Exact ↑ | Clean changes ↓ | Fresh WER ↓ | Exact ↑ | Clean changes ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Copy input | 5.42% | 0.00% | 0 | 5.30% | 0.00% | 0 |
| Frozen Mini | 4.53% | 16.40% | 24 | 4.48% | 15.35% | 36 |
| Frozen Medium | 4.27% | 21.70% | 25 | 4.22% | 20.25% | 24 |
| Sahih v1 | 4.41% | 18.55% | 14 | 4.38% | 17.00% | 16 |
| v2 careful | 2.95% | 46.00% | 12 | 2.93% | 44.95% | 25 |
| **v2 balanced** | **2.54%** | **54.45%** | 49 | **2.53%** | **52.90%** | 83 |

![Word error rate and sentence exact match across two holdouts](reports/v2/scores.png)

On the fresh holdout, balanced mode improved 1,226 sentences and worsened 20 by word distance. Careful mode improved 1,060 and worsened one. The other inputs had unchanged distance. Every noisy input differs from its reference by design, so copying scores zero exact matches.

The paired 95% bootstrap interval for the absolute reduction in balanced WER relative to v1 was **1.76–1.97 percentage points** on the original test and **1.74–1.96** on the fresh holdout. These intervals reflect sentence sampling within the corpus. They do not capture variation from retraining or switching domains.

[Raw counts](reports/v2/scores.json) · [Development sweep](reports/v2/selection.json) · [Mini loss](reports/v2/mini.csv) · [Medium loss](reports/v2/medium.csv)

## Run locally

The Git repository contains code and reports. Weights and data stay out of Git. Start from a downloaded v2 Hub release, or put its selected `.safetensors` files and `config.json` in `artifacts/best/` in the source checkout. To train from scratch, follow the [reproduction guide](TRAINING.md).

From the project or downloaded release directory in PowerShell:

```powershell
uv venv --python 3.10
.\.venv\Scripts\Activate.ps1
$env:PYTHONUTF8 = "1"
uv pip install -r requirements.txt
python -m sahih.infer "أبحث من كتاب جديد." "هذا فتاة جميلة."
python -m sahih.infer --mode careful "عاد المسافر إلى وطنه."
python -m sahih.demo
```

The first inference downloads pinned Arabic BERT files. Later calls reuse them locally. Open [the Arabic interface](http://127.0.0.1:8765/) or [the API docs](http://127.0.0.1:8765/docs). The server binds to loopback, accepts up to 2,000 characters and returns the corrected text and individual changes with Unicode code point offsets.

```python
import requests

response = requests.post(
    "http://127.0.0.1:8765/correct",
    json={"text": "أبحث من كتاب جديد.", "mode": "balanced"},
    timeout=120,
)
response.raise_for_status()
print(response.json())
```

## From masked words to sentence editing

v1 masked one word at a time and ranked 27 candidates. v2 reads the sentence with the original words visible. It learns when to keep a word, replace it or modify its ending. The same ending rule can apply to a word unseen in training.

```mermaid
flowchart TD
    A[Arabic text] --> B[Overlapping windows of 128 WordPieces]
    B --> C[Fine-tuned Arabic BERT]
    C --> D[312 edit scores per word]
    D --> E{Best edit beats KEEP by the chosen margin?}
    E -->|No| F[Keep original]
    E -->|Yes| G[Apply valid word or ending change]
    F --> H[Reassemble text with original spacing and punctuation]
    G --> H
```

We chose [Arabic BERT Mini](https://huggingface.co/asafaya/bert-mini-arabic) for a compact comparison and [Medium](https://huggingface.co/asafaya/bert-medium-arabic) for deeper contextual representations with the same vocabulary. Both fit the 6 GiB training GPU. We fine-tuned all layers with 120 whole-word replacements, 191 ending rules and one KEEP label.

[alsubari/arabic-grammar-errors](https://huggingface.co/datasets/alsubari/arabic-grammar-errors) supplies paired strings and an MIT tag. Keeping the same source permits a direct comparison with v1. Both runs used the same 80,000 pairs. Medium also saw 20,000 clean references paired with themselves. A separate 1,000-pair development split selected a blend of 75% Medium and 25% Mini. The release stores about 103 MiB of model differences and heads. Balanced mode uses a 3.25 logit margin over KEEP and careful mode uses 5.0. Because the training recipes differ, these comparisons cannot isolate the effect of model size.

![Training and development cross-entropy for each backbone](reports/v2/loss.png)

## Train and evaluate

After setup, these commands build v2. The baseline step expects the original trained v1 files. See [TRAINING.md](TRAINING.md) for the v1 commands, GPU installation, smoke run, settings and artifact paths.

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

## Limits and licensing

- The corpus contains repetitive, apparently artificial errors. Collection details are sparse. Exact source and reference strings are disjoint, but similar passages may recur. Both tests use the same data source.
- Word substitutions cannot insert, delete or reorder whole words. Agreement, punctuation-attached forms, diacritics, dialects and unusual vocabulary remain difficult. Review suggestions before adopting them.
- [MIT](LICENSE) covers Sahih's code and original contributions. The dataset card declares MIT. The [Arabic-BERT repository](https://github.com/alisafaya/Arabic-BERT/blob/master/LICENSE) includes an [MIT notice](THIRD_PARTY_LICENSE). The Hub model cards do not separately specify weight licensing. The package distributes learned differences and classification heads. The pinned pretrained checkpoints are fetched separately.

## Citation

Cite the [dataset](https://doi.org/10.57967/hf/8000), [Arabic-BERT](https://github.com/alisafaya/Arabic-BERT) and the Sahih revision used in your experiment.

```bibtex
@software{sahih2026,
  author = {{Sahih contributors}},
  title = {Sahih: Contextual Arabic grammatical error correction},
  version = {2},
  year = {2026}
}
```
