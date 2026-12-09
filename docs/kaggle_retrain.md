# Kaggle retraining guide — V2 / V3, seeds 42 and 1337

Trains the four Phase 3 ablation checkpoints on Kaggle (GPU notebook):

- **V2** = `google/flan-t5-base` fine-tuned on `data/t5` (real weak-label data only)
- **V3** = same base model fine-tuned on `data/t5-mixed` (real + a small synthetic share)
- each at **seed 42** (the final model for that variant) and **seed 1337** (dev-side variation
  only — see `docs/bias.md` / Phase 3 notes)

Every cell below is meant to be pasted into a Kaggle notebook cell exactly as written, in order.
**Kaggle mechanic**: every `!`-prefixed line runs in its own throwaway shell, so a plain `!cd ...`
or a shell variable does not survive to the next line or cell. This guide instead uses `%cd` (an
IPython magic, which does persist across cells) to enter the repo once, and captures the git
commit as a real Python variable, interpolated into later `!python` lines as `{GIT_COMMIT}`.

No document text leaves this notebook — `prepare_t5_data`/`synthetic_data`/`t5_mix` only ever
write counts, hashes and the derived JSONL files themselves, consistent with CLAUDE.md.

## 1. Clone and enter the repo

```
!git clone https://github.com/Shruthik99/lablens.git /kaggle/working/lablens
%cd /kaggle/working/lablens
```

## 2. Install

An editable install of the clone itself, `--no-deps` so Kaggle's preinstalled `torch` is left
untouched. The `[train]` extra is deliberately **not** used here — it pins its own `torch>=2.2`
and would reinstall/upgrade Kaggle's GPU-matched torch build. Everything else lablens needs is
installed explicitly: the packages that affect data or tokenization determinism are pinned to
this project's local `.venv` versions, everything else is left unpinned.

```
!pip install --no-deps -e .
!pip install -q "pydantic>=2.0" accelerate
!pip install -q transformers==5.24.1 tokenizers==0.23.3 datasets==5.2.0 huggingface_hub==2.4.0 sentencepiece==0.2.3 PyYAML==6.0.3
```

## 3. Print installed versions

Before any md5 check, so a resolver-forced mismatch against the pins above is visible immediately
rather than surfacing later as a subtle data/tokenization difference.

```python
import accelerate, datasets, huggingface_hub, pydantic, sentencepiece, tokenizers, torch, transformers, yaml

for name, mod in [
    ("transformers", transformers),
    ("tokenizers", tokenizers),
    ("datasets", datasets),
    ("huggingface_hub", huggingface_hub),
    ("sentencepiece", sentencepiece),
    ("pyyaml", yaml),
    ("torch", torch),
    ("accelerate", accelerate),
    ("pydantic", pydantic),
]:
    print(f"{name:15s} {getattr(mod, '__version__', '?')}")

print()
print("Expect exactly: transformers 5.24.1, tokenizers 0.23.3, datasets 5.2.0,")
print("huggingface_hub 2.4.0, sentencepiece 0.2.3, pyyaml 6.0.3 -- STOP if any of these six differ.")
```

## 4. Capture the commit for `run_info.json`

`train_t5.py`'s own git-commit detection only works inside a real checkout with `.git` present
relative to its own file; pass it explicitly to be safe.

```python
GIT_COMMIT = !git rev-parse HEAD
GIT_COMMIT = GIT_COMMIT[0]
print(GIT_COMMIT)
```

## 5. Rebuild `data/t5`

Exact `prepare_t5` command from `dvc.lock`:

```
!python -m lablens.prepare_t5_data --out data/t5 --n 500 --seed 42 --val-frac 0.1 --max-input-tokens 768 --notes-revision c1cb55e3fb2a08bef749c0de59500ef97ca582b6 --sampling-strategy proportional
```

## 6. Verify `data/t5` against `dvc.lock` — stop if any differ

```python
import hashlib
from pathlib import Path

expected = {
    "data/t5/train.jsonl": "2a521c6df2931ea110bf09bdb88584bd",
    "data/t5/val.jsonl": "f4df572710d81cc17b4063fa64063f3a",
    "data/t5/sample_manifest.json": "40e408ccee7d1221bb551b4eca66bfe2",
}
for path, want in expected.items():
    got = hashlib.md5(Path(path).read_bytes()).hexdigest()
    print(("OK      " if got == want else "MISMATCH"), path, got)
assert all(
    hashlib.md5(Path(p).read_bytes()).hexdigest() == w for p, w in expected.items()
), "data/t5 md5 mismatch vs dvc.lock -- STOP, do not train"
```

## 7. Rebuild `data/synthetic`

Exact `synthetic_data` command from `dvc.lock`. `--params-path params.yaml` resolves against the
cloned repo's own file from step 1, so no manual upload is needed.

```
!python -m lablens.synthetic_data --out data/synthetic --seed 42 --n-train-documents 200 --n-test-documents 120 --n-abbreviation-documents 50 --list-min-medications 2 --list-max-medications 15 --invariance-base-documents 20 --params-path params.yaml --quality-report reports/synthetic_quality_report.json
```

## 8. Verify the two `data/synthetic` files `mix_t5` depends on — stop if any differ

```python
expected = {
    "data/synthetic/documents_train.jsonl": "4c97dfbd27819c954ce9f0cf83b274d8",
    "data/synthetic/documents_abbrev.jsonl": "f97a1c76536578358c4db399a26d101c",
}
for path, want in expected.items():
    got = hashlib.md5(Path(path).read_bytes()).hexdigest()
    print(("OK      " if got == want else "MISMATCH"), path, got)
assert all(
    hashlib.md5(Path(p).read_bytes()).hexdigest() == w for p, w in expected.items()
), "data/synthetic md5 mismatch vs dvc.lock -- STOP, do not train"
```

## 9. Rebuild `data/t5-mixed`

Exact `mix_t5` command from `dvc.lock`:

```
!python -m lablens.t5_mix --real-dir data/t5 --synthetic-dir data/synthetic --out data/t5-mixed --synthetic-to-real 0.25 --n-abbrev-train 30 --max-input-tokens 768 --report reports/t5_mix_report.json
```

## 10. Verify `data/t5-mixed` against `dvc.lock` — stop if any differ

```python
expected = {
    "data/t5-mixed/train.jsonl": "840397daa8d804aa62c29ecd1dd29ab3",
    "data/t5-mixed/val.jsonl": "f4df572710d81cc17b4063fa64063f3a",
}
for path, want in expected.items():
    got = hashlib.md5(Path(path).read_bytes()).hexdigest()
    print(("OK      " if got == want else "MISMATCH"), path, got)
assert all(
    hashlib.md5(Path(p).read_bytes()).hexdigest() == w for p, w in expected.items()
), "data/t5-mixed md5 mismatch vs dvc.lock -- STOP, do not train"
```

## 11–15. Train the four runs

Same hyperparameters as V1 (`models/flan-t5/run_info.json`): `google/flan-t5-base`, max-input 768,
max-target 256, epochs 3, batch 4, grad-accum 4, lr 3e-4, warmup 0.06, fp32, gradient checkpointing
on — all `train_t5.py` defaults except `--batch`/`--grad-accum`. Only `--data`/`--out`/`--seed`
vary.

**Force a single GPU.** On a T4 x2 notebook, `Seq2SeqTrainer` uses both GPUs by default, which
doubles the *effective* batch size (per-device batch x grad-accum x device count) and roughly
halves the step count versus the V1 run this is meant to match. Every command below is prefixed
with `CUDA_VISIBLE_DEVICES=0` to pin it to one GPU. Expected step counts at epochs=3/batch=4/
grad-accum=4 on a single GPU: **V2 (`data/t5`) 87 steps, V3 (`data/t5-mixed`) 108 steps** — if a
run logs roughly half of these, the GPU pin didn't take effect.

Clear any stale output directories first (e.g. left over from an interrupted run) so a training
cell can't silently resume into a mismatched run:

```
!rm -rf models/flan-t5-v2-s42 models/flan-t5-v2-s1337 models/flan-t5-v3-s42 models/flan-t5-v3-s1337
```

One training cell per run:

```
!CUDA_VISIBLE_DEVICES=0 python -m lablens.train_t5 --data data/t5 --out models/flan-t5-v2-s42 --batch 4 --grad-accum 4 --seed 42 --git-commit {GIT_COMMIT}
```

```
!CUDA_VISIBLE_DEVICES=0 python -m lablens.train_t5 --data data/t5 --out models/flan-t5-v2-s1337 --batch 4 --grad-accum 4 --seed 1337 --git-commit {GIT_COMMIT}
```

```
!CUDA_VISIBLE_DEVICES=0 python -m lablens.train_t5 --data data/t5-mixed --out models/flan-t5-v3-s42 --batch 4 --grad-accum 4 --seed 42 --git-commit {GIT_COMMIT}
```

```
!CUDA_VISIBLE_DEVICES=0 python -m lablens.train_t5 --data data/t5-mixed --out models/flan-t5-v3-s1337 --batch 4 --grad-accum 4 --seed 1337 --git-commit {GIT_COMMIT}
```

## 16–19. Zip each model folder separately

So the four downloads from Kaggle's output pane stay independent.

```
!zip -r flan-t5-v2-s42.zip models/flan-t5-v2-s42
```

```
!zip -r flan-t5-v2-s1337.zip models/flan-t5-v2-s1337
```

```
!zip -r flan-t5-v3-s42.zip models/flan-t5-v3-s42
```

```
!zip -r flan-t5-v3-s1337.zip models/flan-t5-v3-s1337
```

## After downloading locally

Unzip each into `models/flan-t5-v2-s42`, `models/flan-t5-v2-s1337`, `models/flan-t5-v3-s42`,
`models/flan-t5-v3-s1337` respectively, then see the `ade-dev-t5` / `ade-compare-dev-ablation`
Makefile targets for dev-split scoring and the four-way comparison.
