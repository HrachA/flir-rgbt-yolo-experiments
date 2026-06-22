# FLIR RGB-T YOLO Experiments

A clean, config-driven experiment repository for journal-extension studies of RGB and thermal object detection on FLIR ADAS v2. It supports RGB-only YOLO, thermal-only YOLO, three-channel early fusion, prediction-level late fusion, and accuracy–latency comparison. Dataset files, generated images, runs, and weights are intentionally excluded from Git.

## 1. Setup

Python 3.10+ is recommended. From this repository root:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Ultralytics downloads a requested pretrained checkpoint (for example `yolov8n.pt`) on first use. If the machine is offline, place the checkpoint outside Git and pass its local path. Which names—YOLOv9t, YOLOv10n, YOLO11n, YOLO12n, and so on—work depends on the installed Ultralytics version.

## 2. Dataset and paths

FLIR ADAS v2 is **not downloaded automatically**. Keep it on local or mounted storage and provide the root at the command line:

```text
/path/to/FLIR_ADAS_v2
```

Automatic discovery looks for path components such as `rgb`, `visible`, `thermal`, `infrared`, and `ir`, plus common FLIR image dimensions as a fallback. Because FLIR releases and mirrors vary, edit `configs/paths.yaml` when this is ambiguous:

```yaml
rgb_dirs: ["images_rgb_train", "images_rgb_val"]
thermal_dirs: ["images_thermal_train", "images_thermal_val"]
annotation_files: ["annotations/thermal_train.json", "annotations/thermal_val.json"]
```

Values are relative to `--dataset-root`; machine-specific absolute paths do not belong in committed configs. Preparation currently accepts COCO detection JSON (`images`, `annotations`, `categories`). It maps category IDs to contiguous YOLO IDs, clips boxes to image bounds, rejects degenerate boxes, and writes problems to `invalid_annotations.csv`. When an annotation belongs to the paired sensor resolution, boxes are scaled to the destination image size. Review this assumption: simple scaling is only geometrically valid when the paired images are registered or share the same crop.

## 3. Inspect before converting

Always inspect a new copy or layout first:

```bash
python scripts/00_inspect_dataset.py \
  --dataset-root /path/to/FLIR_ADAS_v2 \
  --output outputs/dataset_inspection.csv
```

On Windows, replace `/path/to/...` with a quoted path such as `D:\datasets\FLIR_ADAS_v2`; the commands themselves work in PowerShell on one line. The report includes every image, inferred modality and split, dimensions, readability, pairing status, and detected annotation files. Pairing removes configurable sensor tokens from basenames. Missing or duplicate pairs remain visible rather than being silently discarded.

## 4. Prepare RGB and thermal YOLO datasets

Prepare both modalities:

```bash
python scripts/01_prepare_flir_yolo.py \
  --dataset-root /path/to/FLIR_ADAS_v2 \
  --output-root prepared \
  --mode both
```

This creates `prepared/flir_rgb` and `prepared/flir_thermal`, each with `images/{train,val,test}`, matching `labels/`, `data.yaml`, `class_mapping.json`, and an issue log. Images are symlinked by default. On systems where symlink creation is unavailable, the script automatically copies; use `--copy` to request copying explicitly. Splits are inferred from paths/annotation filenames. If no split is encoded, a deterministic 80/20 train/validation fallback is used; tune it with `--val-fraction`.

To prepare only one modality, use `--mode rgb` or `--mode thermal`. Inspect sample labels and counts before training, especially if RGB and thermal coordinates were sourced from one sensor's annotations.

## 5. Generate early-fusion data

The main workflow emits ordinary three-channel PNG files, requiring no YOLO architecture changes:

```bash
python scripts/02_create_early_fusion_images.py \
  --rgb-root prepared/flir_rgb \
  --thermal-root prepared/flir_thermal \
  --output-root prepared/flir_early_fusion_rgb_gray_thermal \
  --fusion-mode rgb_gray_thermal
```

Modes:

- `thermal_3ch`: normalized thermal repeated across three channels.
- `rgb_gray_thermal`: RGB grayscale, normalized thermal, and absolute difference.
- `rgb_r_thermal`: RGB red, RGB grayscale, and normalized thermal.
- `pseudo_rgbt`: thermal-visible luminance mixed while visible chroma is retained.

Thermal values use robust 1st–99th percentile normalization per image. Thermal images are resized to RGB dimensions before fusion. RGB labels are copied, which assumes adequate registration. A true four-channel input is deliberately not the default: stock Ultralytics pretrained models expect three channels and require architecture/data-loader changes for RGB-T tensors.

## 6. Train one model

RGB-only:

```bash
python scripts/03_train_yolo.py \
  --data-yaml prepared/flir_rgb/data.yaml \
  --model yolov8n.pt --imgsz 640 --epochs 100 --batch 16 --device 0 \
  --project runs/train --name flir_rgb_yolov8n_seed0 --seed 0
```

Thermal-only:

```bash
python scripts/03_train_yolo.py \
  --data-yaml prepared/flir_thermal/data.yaml \
  --model yolov8n.pt --imgsz 640 --epochs 100 --batch 16 --device 0 \
  --project runs/train --name flir_thermal_yolov8n_seed0 --seed 0
```

For early fusion, change `--data-yaml` to the generated fusion dataset. Each run retains Ultralytics logs/plots, `weights/best.pt`, `used_config.yaml`, and `final_metrics.json`. Use `--device cpu` when CUDA is unavailable.

## 7. Run the experiment matrix

Edit `configs/experiments.yaml`, then run:

```bash
python scripts/04_train_all_experiments.py --config configs/experiments.yaml
```

Use `seeds: [0, 1, 2]` under defaults or an individual experiment. `--only flir_rgb_yolov8n` limits a batch; `--dry-run` prints/checks expansion without training. Every child process is isolated: one unsupported model or failed run is recorded in `runs/train/batch_status.csv` and does not stop the remaining experiments.

## 8. Evaluate a trained detector

```bash
python scripts/05_evaluate_yolo.py \
  --weights runs/train/flir_rgb_yolov8n_seed0/weights/best.pt \
  --data-yaml prepared/flir_rgb/data.yaml --split val \
  --output outputs/eval_flir_rgb_yolov8n.csv
```

The aggregate CSV contains precision, recall, mAP@0.50, and mAP@0.50:0.95. A sibling per-class CSV is also written. Ultralytics plots, including its confusion matrix when supported by the installed version, go under `runs/eval/<output-stem>/`.

## 9. Export predictions and run late fusion

Export RGB and thermal predictions separately. Use a low export confidence so fusion/evaluation can rank detections properly:

```bash
python scripts/06_predict_export.py \
  --weights runs/train/flir_rgb_yolov8n_seed0/weights/best.pt \
  --images prepared/flir_rgb/images/val \
  --output outputs/predictions/flir_rgb_yolov8n

python scripts/06_predict_export.py \
  --weights runs/train/flir_thermal_yolov8n_seed0/weights/best.pt \
  --images prepared/flir_thermal/images/val \
  --output outputs/predictions/flir_thermal_yolov8n
```

Each export contains confidence-bearing YOLO text labels, `predictions.json` with absolute boxes and image dimensions, and rendered images. Fuse and evaluate:

```bash
python scripts/07_late_fusion_wbf.py \
  --rgb-preds outputs/predictions/flir_rgb_yolov8n/predictions.json \
  --thermal-preds outputs/predictions/flir_thermal_yolov8n/predictions.json \
  --labels prepared/flir_rgb/labels/val \
  --images prepared/flir_rgb/images/val \
  --output outputs/fusion/late_rgb_thermal_yolov8n \
  --method wbf
```

`wbf` uses `ensemble-boxes` and falls back to a built-in weighted IoU clusterer if that package is absent. Alternatives are `confidence_average` and class-wise `nms`. Tune sensor weights and overlap using `--rgb-weight`, `--thermal-weight`, and `--iou-threshold`. Outputs include fused JSON, aggregate/per-class metrics, and visual examples. The built-in metric implementation uses 101-point interpolated AP across IoU 0.50:0.95; report that implementation detail when comparing against Ultralytics/COCO evaluator numbers.

## 10. Benchmark latency

```bash
python scripts/08_benchmark_latency.py \
  --weights runs/train/flir_rgb_yolov8n_seed0/weights/best.pt \
  --images prepared/flir_rgb/images/val --imgsz 640 --device 0 \
  --warmup 30 --iterations 200 \
  --output outputs/latency/flir_rgb_yolov8n.csv
```

The benchmark uses batch size one and reports mean, median, standard deviation, minimum, maximum, FPS, checkpoint size, and peak CUDA allocated memory when available. `.pt` and Ultralytics-supported `.onnx` paths are accepted. Measurements include preprocessing, model inference, and Ultralytics postprocessing; use identical hardware, software, image size, warmup, and power settings in paper comparisons.

## 11. Collect paper-ready tables

```bash
python scripts/09_collect_results.py --search-roots outputs runs --output-dir outputs
```

Generated tables are:

- `outputs/summary_detection_metrics.csv`
- `outputs/summary_latency.csv`
- `outputs/summary_accuracy_efficiency.csv`
- `outputs/model_ranking.csv`

The combined table targets: `Model | Dataset | Modality | Fusion Type | Precision | Recall | mAP50 | mAP50-95 | Params | GFLOPs | Size MB | Latency ms | FPS`. The ranking score is intentionally simple: 80% mAP50-95 and 20% min-max normalized inverse latency. Treat it as a convenience, not a scientific conclusion. Model strings must match between evaluation and latency files for automatic joining; otherwise edit the summary or naming consistently.

Open `notebooks/quick_result_analysis.ipynb` after collection for a compact ranking/table view.

## 12. Recommended journal-extension experiments

- **Experiment A — RGB-only YOLO:** establish the visible-spectrum baseline with fixed model, resolution, augmentation, and seeds.
- **Experiment B — thermal-only YOLO:** quantify thermal robustness, ideally stratified by day/night when metadata supports it.
- **Experiment C — early RGB–thermal fusion:** compare the provided three-channel encodings under the same training budget.
- **Experiment D — late RGB–thermal prediction fusion:** tune fusion only on validation data and keep a held-out test set untouched.
- **Experiment E — accuracy–latency comparison:** benchmark all single/fused variants with a common protocol and include fusion/image-processing overhead when claiming deployable end-to-end speed.

Use multiple seeds and report mean ± standard deviation. Freeze data splits and class mapping before the model sweep. Archive the relevant YAML, package versions, git commit, GPU/CPU identity, and raw CSV artifacts for reproducibility.

## 13. Notes for the paper and limitations

The original multispectral dataset can remain the basis for single-spectrum RGB/NIR/MIR/FIR benchmarking. FLIR ADAS v2 is used here for paired RGB–thermal fusion because its paired sensor data and annotations are better suited to fusion evaluation.

Fusion results need careful interpretation. Cross-spectral alignment, parallax, field-of-view differences, timestamp synchronization, annotation transfer, resolution, thermal normalization, and sensor noise can all change measured gains. Filename pairing is a hypothesis, not proof of temporal/geometric correspondence; verify samples visually and use metadata if the particular dataset release provides a stronger mapping. Empty annotation files are valid negative images, while `invalid_annotations.csv` distinguishes images whose annotations could not be found.

## Repository layout

```text
configs/     path, dataset, training, and experiment YAML
data/        documentation only; datasets are ignored
scripts/     numbered command-line workflow
src/         reusable discovery, format, fusion, metric, and visualization code
notebooks/   quick result analysis
outputs/     generated tables/predictions (ignored except .gitkeep)
prepared/    generated YOLO datasets (ignored)
runs/        Ultralytics runs (ignored)
```

