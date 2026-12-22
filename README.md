# Sahih • صحيح

Sahih suggests corrections for common Arabic function words using a 67 KiB adapter on Arabic BERT Mini.

On 2,000 held-out error/correction pairs, Sahih reduced word error rate from **5.42%** for unchanged input to **4.41%**. It reproduced the full reference in **371 cases**. Its strongest use is suggesting prepositions for review.

## Try it

From the repository root, use Python 3.10 and [uv](https://docs.astral.sh/uv/). These commands use PowerShell.

```powershell
uv venv --python 3.10
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
$env:PYTHONUTF8 = "1"
```

For the tested Windows CUDA setup, install the GPU build **before** installing requirements. The default Windows PyTorch wheel runs on CPU.

```powershell
uv pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
```

Git excludes weights. To use a published Sahih release, place its `config.json` and `adapter.safetensors` in `artifacts/`. Otherwise run the training recipe below first. The base downloads automatically on first use.

```powershell
python -m sahih.infer "أبحث من كتاب جديد." "عاد المسافر إلى وطنه."
python -m sahih.demo
```

Open [the Arabic demo](http://127.0.0.1:8765/) or [API docs](http://127.0.0.1:8765/docs). POST JSON such as `{"text":"أبحث من كتاب جديد."}` to `/correct`. The server accepts 1–500 characters and runs locally.

### Actual API outputs

These hand-written probes illustrate behavior outside the scored sample.

| Input | Sahih | Assessment |
|---|---|---|
| أبحث من كتاب جديد. | أبحث عن كتاب جديد. | Correct preposition |
| ذهبت كي المدرسة. | ذهبت إلى المدرسة. | Correct destination |
| عاد المسافر إلى وطنه. | عاد المسافر إلى وطنه. | Preserved |
| هذا فتاة جميلة. | هذا فتاة جميلة. | Missed feminine هذه |
| يعتمد النجاح من العمل الجاد. | يعتمد النجاح في العمل الجاد. | Wrong substitution, expected على |

## Reproduce the run

```powershell
python -m sahih.download
python -m sahih.prepare
python -m sahih.train
python -m sahih.evaluate
python -m sahih.plots
python -m unittest -v
python -m sahih.package
```

Training writes the last and best checkpoints, run config and loss CSV to `artifacts/`. Evaluation saves the selected copy margin there and records test scores. Plotting refreshes [reports](reports/). Packaging stages the best adapter under `artifacts/release/`. Review the model card after any new run.

For a quick check from a fresh installation, run the following two commands. They fetch the same upstream files and use separate smoke directories. This one-epoch model has no calibration.

```powershell
python -m sahih.train --smoke
python -m sahih.infer --folder artifacts/smoke "ذهبت في المدرسة."
```

## Data and base model

[alsubari/arabic-grammar-errors](https://huggingface.co/datasets/alsubari/arabic-grammar-errors) provides Arabic source and reference text in Parquet, 145,901 training and 16,212 validation rows, and an explicit MIT tag. These paired strings support direct whole-sentence scoring. Several QALB mirrors lacked clear license metadata, so we chose this dataset. Its card gives little detail on authorship or error generation. Repeated substitutions suggest synthetic corruption.

With seed 42, we shuffled upstream validation to reserve 2,000 test pairs, then sampled 1,000 development and 24,000 training pairs from upstream train. We collapsed whitespace and excluded identical pairs and any previously selected source or reference string. All 54,000 strings are distinct. Related passages can still overlap. Training requires equal whitespace-token counts. Test and development sentences remain eligible regardless of length differences.

[asafaya/bert-mini-arabic](https://huggingface.co/asafaya/bert-mini-arabic) offers Arabic pretraining and a masked-word head in four 256-wide transformer layers. Its 11.58M parameters fit the roughly 1.5 GiB of free GPU memory at launch. Masking lets us reuse that head and measure a frozen baseline. Both [upstream revisions](sahih/download.py) are pinned.

## How it works

```mermaid
flowchart TD
    A[Arabic text] --> B[Find standalone vocabulary words]
    B --> C[Mask each position independently]
    C --> D[Frozen Arabic BERT Mini]
    D --> E[MLM transform with rank-32 update]
    E --> F[27 candidate logits]
    B --> G[Learned source biases and copy margin]
    G --> F
    F --> H[Replace original spans and preserve surrounding text]
```

The trainable update adds two linear maps in sequence to the frozen prediction layer's output before activation. A source-specific table adjusts candidate scores. The two maps and table total **17,113 trainable parameters**. Multi-piece candidate output rows are averaged. See [config.json](config.json) for the exact vocabulary and settings.

We cached masked states with up to 64 tokens of context including special tokens. Supervision uses positions where a standalone source word matches a whitespace token and its aligned target also belongs to the vocabulary. This yields 70,164 training and 2,904 development positions. The method assumes positional alignment even when a pair contains several errors.

Training used an RTX 3060 laptop GPU, PyTorch 2.7.1+cu128, AdamW, learning rate 0.003, batches of 96 and 10 epochs. The best development cross-entropy was 0.2875 at epoch 8. Python sampling and PyTorch initialization and shuffling are seeded. Device and library differences can change results.

![Training and development loss by epoch](reports/loss.png)
