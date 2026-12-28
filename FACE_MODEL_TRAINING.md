# Training the face manipulation detector

The existing HOG/SVM artifact was trained on generated illustrations. It is not suitable for deciding whether an arbitrary real photograph is authentic. Do not add more generated illustrations and describe the result as real-photo accuracy.

## Obtain data

- DFDC provides 124,000 videos with eight manipulation algorithms. Access requires an AWS account and IAM credentials through Meta's dataset flow: <https://ai.meta.com/datasets/dfdc/>.
- FaceForensics++ provides original and manipulated videos. The official project requires an accepted access request: <https://github.com/ondyari/FaceForensics/blob/master/dataset/README.md>.

Keep the downloaded data and extracted crops outside Git. Follow each dataset's terms and use its official subject/source splits where available.

## Prepare face crops

Install training dependencies once:

```powershell
python -m pip install -r requirements-training.txt
```

For an extracted FaceForensics++ directory:

```powershell
python backend/prepare_face_dataset.py --source ffpp --root D:\datasets\FaceForensics++ --output D:\verifai-data\ffpp --frames-per-video 8
```

For extracted DFDC train parts:

```powershell
python backend/prepare_face_dataset.py --source dfdc --root D:\datasets\dfdc --output D:\verifai-data\dfdc --frames-per-video 4
```

The preparer samples frames, detects the largest face, writes 256×256 face crops, and records the label, dataset, and source-video group in `manifest.csv`. It skips frames where the face detector finds no face. The group ID keeps a source video and its manipulated derivatives in the same split.

## Train and evaluate

Merge both manifests with absolute image paths:

```powershell
python backend/merge_face_manifests.py --manifest D:\verifai-data\dfdc\manifest.csv --manifest D:\verifai-data\ffpp\manifest.csv --output D:\verifai-data\combined\manifest.csv
```

To train on DFDC and evaluate on the separate FaceForensics++ dataset, run:

```powershell
python backend/train_face_detector.py --manifest D:\verifai-data\combined\manifest.csv --test-dataset "FaceForensics++" --output-dir backend\weights
```

This trains MobileNetV3-Small with ImageNet initialization, fits temperature calibration and the fake threshold on grouped validation videos, and evaluates once on the held-out dataset. For the reverse-direction check, set `--test-dataset DFDC`. Report both results; a good score on only one source is not evidence of cross-dataset accuracy.

The output directory contains `verifai_face_detector.onnx`, `verifai_face_detector_metrics.json`, and a training checkpoint. The backend prefers the ONNX model when present and runs it through OpenCV DNN; the runtime does not need to load PyTorch. Do not claim the model is validated until the held-out cross-dataset metrics are reviewed. A high confidence score alone does not establish correctness.
