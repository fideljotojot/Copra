# Copra Lens

A local Streamlit research app classifying a single photo as **very dry**, **semi-dry**, or **wet**. Labels are visually assessed; predictions are not moisture measurements. No trained model or dataset is bundled, and no accuracy is claimed before evaluation.

## Windows setup

Install **64-bit Python 3.11** from python.org (enable the Python launcher). From this folder in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The pinned environment targets Python 3.11, including TensorFlow 2.18. Training runs on CPU on Windows; ImageNet weights download on the first training run. After dependencies and weights are available, processing is local.

## Prepare the dataset

Put your 587 images per class in these folders (nested folders are supported):

```text
data/
  very_dry/
  semi_dry/
  wet/
```

Use JPG, PNG, or WEBP files under 20 MB. Keep original images unchanged after preparing splits. Document dataset source, who labeled it, capture conditions, and how visual classes were assigned in your research notes.

If multiple photos show the same sample or batch, create `groups.csv` with every image's relative path and a sample/batch identifier. Identifiers must be shared across related photos, including photos in different class folders:

```csv
path,group
very_dry/photo01.jpg,batch01
very_dry/photo02.jpg,batch01
semi_dry/photo03.jpg,batch02
wet/photo04.jpg,batch03
```

```powershell
.\.venv\Scripts\python.exe -m copra.prepare --groups groups.csv
```

Without known sample relationships, omit `--groups`; the manifest explicitly records grouping as unresolved. The command removes identical decoded images, rejects conflicting duplicate labels or unreadable images, and lists perceptually similar pairs for human review in `artifacts/split.json`. Similarity is a review aid and cannot establish sample independence. Review those pairs and source records, update groups, and prepare a **new** manifest before training if necessary. Existing manifests are never overwritten.

Splits approximate 70/15/15, preserve sample groups, include each class, and use seed 42. Large groups may prevent exact proportions. Actual counts are printed. Preserve the manifest with the experiment; modified images and cross-split duplicates/groups are rejected during loading.

## Train, evaluate, and launch

```powershell
.\.venv\Scripts\python.exe -m copra.train
.\.venv\Scripts\python.exe -m copra.evaluate
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the localhost address printed by Streamlit. Upload an image or allow browser camera access, preview it, and click **Analyze dryness**. If no model exists, the app explains the missing prerequisite; it never fabricates predictions. Photos and results are not persisted by application code.

Training uses MobileNetV2, shared EXIF normalization and RGB resizing, embedded pixel rescaling, training-only augmentation, early stopping, and validation-based selection between head training and fine-tuning. Defaults are 15 maximum epochs per phase; customize with `--head-epochs` and `--fine-epochs`. Test images do not participate in fitting or model selection. The data loader currently loads all three splits into RAM; allow several GB for the stated dataset.

Artifacts include `model.keras`, `metadata.json`, epoch histories, the frozen split manifest, held-out metrics, misclassified image paths and scores, and `confusion_matrix.png`. Evaluation reports accuracy, macro F1, per-class precision/recall/F1, and confusion matrix. Use the held-out test set once after model selection; repeated tuning against these results invalidates its independence. Save experiment artifacts together; training refuses to overwrite an existing final model. To run another experiment, use `--output artifacts-run2` and evaluate with `--artifacts artifacts-run2`; the app reads `artifacts/` by default.

The output scores are not calibrated certainty. Unrelated objects, mixed dryness categories, and new lighting or backgrounds are outside the validated use case. Unresolved grouping and similar-image candidates must be disclosed in research results. Independent measured moisture labels would be needed to study moisture estimation.

The transfer-learning implementation follows [TensorFlow's official guide](https://www.tensorflow.org/tutorials/images/transfer_learning), including keeping batch normalization in inference mode during fine-tuning.

## Checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m compileall -q app.py copra tests
```

Tests use synthetic images to verify image decoding/orientation, score mapping, duplicate auditing, frozen splits, and sample-group separation. They do not establish model accuracy. Manually check camera permissions and capture on your actual browser/device after installation.
