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
