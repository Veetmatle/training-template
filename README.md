<div align="center">

# trainkit

**One PyTorch template for training OCR, embedding, classification and detection models.**

![Python](https://img.shields.io/badge/python-3.12%2B-3776AB)
![PyTorch](https://img.shields.io/badge/pytorch-2.16%2B-EE4C2C)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

You bring the data, trainkit brings the rest: ready-made models, a training loop with resume and
mixed precision, honest metrics and export. One YAML file describes one experiment.

```text
your data  →  check  →  train  →  evaluate  →  compare  →  export
```

![A table detector and an OCR model reading the same invoice in the browser demo](docs/demo.png)

## What you can train

| Task | From scratch | Fine-tune |
| --- | --- | --- |
| Text lines (OCR) | CRNN, SVTRv2-style | PP-OCRv5, PP-OCRv6 small |
| Full pages (OCR) | | LightOnOCR-2 with LoRA |
| Embeddings | | Sentence Transformers models |
| Classification | timm models | timm models |
| Detection | D-FINE, RT-DETRv2 | D-FINE, RT-DETRv2 |

Pretrained weights are downloaded from Hugging Face on first use.

## Quickstart

With [uv](https://docs.astral.sh/uv/) installed, train a small OCR model on generated data. It takes
about a minute on a laptop CPU.

```sh
uv sync --extra ocr --extra export
uv run python scripts/demo_data.py ocr_lines
uv run trainkit check configs/demo/ocr_lines.yaml
uv run trainkit train configs/demo/ocr_lines.yaml
```

To work with `classification`, `detection` or `embedding`, add that `--extra` to the same command:
`uv sync` removes what you leave out. `--all-extras` installs everything.

Training prints its run directory. Use it to score and export the model:

```sh
uv run trainkit evaluate runs/demo_ocr_lines/<id>
uv run trainkit export runs/demo_ocr_lines/<id>
```

`evaluate` also writes `report.html`, which shows the worst errors next to their images. It is the
quickest way to find wrong labels. Use `--split test` for the final score. An interrupted run continues
with `trainkit resume <run>`.

## See it work

Open your model in the browser and drop images on it. Add more targets to see them side by side, even
from different tasks:

```sh
uv sync --extra ocr --extra export --extra detection
uv run trainkit demo configs/ocr/pages_rapidocr.yaml configs/detection/tables.yaml
```

## From scans to a dataset

Let a ready-made model write the first draft, then only correct it.

```sh
mkdir -p data/scans/invoice
uvx --with pillow pypdfium2 render invoice.pdf --output data/scans/invoice --scale 3
uv run trainkit predict configs/ocr/pages_rapidocr.yaml data/scans
```

`predict` works with any config or trained run except embeddings, and writes `records.jsonl` into the
folder. The images the model is least sure of come first, except with LightOnOCR-2, which gives no
confidence. Images in one subfolder count as one document. The scripts cover the other cases:

| You have | Script |
| --- | --- |
| Page images, and want to train a line recogniser | `scripts/crop_lines.py` cuts and reads every line |
| Boxes exported as COCO from CVAT or Label Studio | `scripts/import_coco.py` |
| A CSV or TSV table with labels | `scripts/import_csv.py` |

Each one explains its arguments with `--help`.

## Compare with ready-made models

See whether your model beats what you can already download. Every target is scored on the same
records with the same metrics, next to its size and speed. Below the table, `compare` says which ones
are clearly worse than the best and which differences are too small for this much data (not for
embeddings). `runs/comparison.html` shows what each one gets wrong.

```sh
uv run trainkit compare runs/<name>/<id> configs/ocr/pages_rapidocr.yaml task.data.root=data/pages
```

| Task | Ready-made rivals in `configs/` |
| --- | --- |
| Full pages (OCR) | RapidOCR, PP-OCR pipeline, LightOnOCR-2 |
| Text lines (OCR) | PP-OCRv5 |
| Embeddings | multilingual-e5, EmbeddingGemma 2, MMLW (Polish) |
| Detection | Docling Heron (document layout, tables), D-FINE and RT-DETRv2 (everyday objects) |

A ready-made detector only finds the classes it was trained on.

## Find the best settings

Separate values with commas to train every combination, several times each with `--seeds`. The table
at the end ranks them by mean score and shows how much luck changes it.

```sh
uv run trainkit sweep configs/ocr/lines_crnn.yaml task.model.name=crnn,svtr optimizer.lr=5e-4,1e-3 \
  --seeds 3 loop.patience=5
```

`loop.patience=5` ends a training after five evaluations without improvement, here and in `train`.
Add `--resume` to continue an interrupted sweep.

## Smaller models

Optional, for `ocr_lines`, `classification` and `detection`: make fp16, int8 and int4 copies of a
run's export and score each one. Judge them by the table: int8 can stop a model from reading.

```sh
uv run python scripts/quantize.py runs/<name>/<id>
```

## Use your own data

1. Create `data/<name>/` with your images, a `records.jsonl` and a `dataset.json`.
2. Copy the closest file from `configs/` and set `task.data.root` to that folder.
3. Run `check`, then `train`. Any setting can be changed on the command line: `optimizer.lr=1e-4`.

`check --data-only` looks only at the data, so you can fix it on a laptop before renting a GPU
(for embeddings it still downloads the model).

<details>
<summary>File formats</summary>

`records.jsonl` has one object per line:

```text
ocr_lines       {"id": "1", "group": "doc-1", "image": "1.png", "text": "Łódź 45 zł"}
ocr_pages       {"id": "1", "group": "doc-1", "image": "1.png", "text": "line one\nline two"}
classification  {"id": "1", "group": "doc-1", "image": "1.png", "label": "invoice"}
detection       {"id": "1", "group": "doc-1", "image": "1.png", "boxes": [[5, 5, 90, 40]], "labels": ["stamp"]}
embedding       {"id": "1", "group": "doc-1", "query": "...", "positive": "...", "negatives": ["..."]}
```

Image paths are relative to the data folder and boxes are `x1, y1, x2, y2` in pixels. Records are split
80/10/10 by `group` (a document, a writer), so one group stays in one split. A record can set its own
`split` to `train`, `val` or `test`, and `check` reports groups or content shared between splits.
`train` refuses to start on such data, and `resume` refuses if the files changed since.

`dataset.json` says where the data comes from:

```json
{"name": "invoices", "licence": "CC-BY-4.0", "origin": "own scans"}
```

</details>

## Make it yours

| You want | You do |
| --- | --- |
| Another pretrained model | change `task.model.checkpoint` and its `@sha`, which pins the revision (without one: the latest) |
| To find tables, stamps or signatures | use `detection` and list them in `task.classes` |
| To start from the weights of an earlier run | add `init_from=runs/<name>/<id>`, with the same model and classes |
| A new architecture or a new task | follow [docs/extending.md](docs/extending.md), it has a complete example of both |
| To classify photos instead of documents | set `task.published_crop=true` to crop to the centre |

```text
configs/        one YAML per experiment
data/           your datasets, not tracked by git
runs/           checkpoints and metrics, not tracked by git
scripts/        demo data, line cropping, label import, quantisation
src/trainkit/   the engine, shared by every task
src/tasks/      one folder per task: config, data, model, metrics
```

## Good to know

- Runs on Linux with an NVIDIA GPU (driver 580 or newer), on Apple Silicon and on CPU. On Windows use
  WSL2. CUDA and multi-GPU training are implemented but not yet tested on real hardware.
- Several GPUs: `uv run torchrun --master-addr 127.0.0.1 --master-port 29500 --nproc-per-node 2
  --no-python trainkit train <config>`.
- RapidOCR and the PP-OCR pipeline only read. To improve the pipeline, train `ocr_lines` and set
  `task.model.recognizer` to that run.
- Keep a run directory whole when you move it: checkpoints share one file with the frozen weights.
- Not meant for reinforcement learning or models that do not fit on one GPU.
- The configured weights are Apache-2.0 or MIT. Before commercial use, check what they were trained on:
  ImageNet (the classifier) and MS MARCO (multilingual-e5, MMLW) have non-commercial terms of their
  own, and EmbeddingGemma adds a prohibited use policy.

## License

[MIT](LICENSE)
