# Computer Vision Unit 4 — Programs 41–45

Five separate, runnable Python programs. The scripts download the public
datasets and pretrained model weights automatically when required.

## Programs and datasets

| File | Topic | Dataset |
|---|---|---|
| `41_siamese_network.py` | Siamese network with contrastive loss | MNIST (automatic download) |
| `42_prototypical_networks.py` | 5-way, 1-shot Prototypical Network | MNIST (automatic download) |
| `43_autoencoder_anomaly_detection.py` | Convolutional autoencoder anomaly detection | MNIST (automatic download); digit 0 is normal |
| `44_patchcore_anomaly_detection.py` | PatchCore-style patch-feature anomaly detection | CIFAR-10 (automatic download); airplane is normal |
| `45_vit_vs_cnn_inference.py` | ResNet18 CNN vs ViT-B/16 inference latency | No dataset needed; pretrained weights download automatically |

**Why CIFAR-10 for Program 44?** The official PatchCore benchmark commonly uses
MVTec AD, but current Anomalib 2.7.1 release notes say MVTec downloads are
temporarily disabled because upstream download URLs return 404. To keep this
package genuinely copy-paste-and-run, Program 44 implements the core PatchCore
workflow on CIFAR-10: normal patch feature memory bank, coreset subsampling,
nearest-neighbor patch distances, and image-level anomaly scoring. This is an
educational demonstration, not a replacement for MVTec AD industrial testing.

## 1. Create a virtual environment (Windows CMD)

Use Python 3.13 if it is installed on your computer. Check with `py -0p`.

From this `unit-4` folder:

```cmd
py -3.13 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If your computer does not have Python 3.13, use an installed Python version
that is supported by the current PyTorch release, for example replace
`py -3.13` with `py -3.12` if available.

## 2. Run the programs

```cmd
python 41_siamese_network.py
python 42_prototypical_networks.py
python 43_autoencoder_anomaly_detection.py
python 44_patchcore_anomaly_detection.py
python 45_vit_vs_cnn_inference.py
```

The first run needs internet access to download MNIST, CIFAR-10, and pretrained
ResNet/ViT weights. Later runs reuse the downloaded files.

## 3. Output folders

- `datasets/` — automatically downloaded MNIST and CIFAR-10 data.
- `models/` — trained model weights.
- `results/` — plots, metrics, and anomaly scores.

These folders are ignored by Git. Do not push datasets, model checkpoints,
or generated result files to GitHub. Push the Python scripts, README,
requirements file, and `.gitignore`.

## 4. Important interpretation notes

- Programs 41 and 42 are compact educational experiments, not state-of-the-art
  benchmark implementations.
- Program 43 defines MNIST digit `0` as normal and digits `1–9` as anomalies.
  It demonstrates reconstruction-error thresholding; it is not industrial
  defect inspection.
- Program 44 is an educational implementation of PatchCore's central idea:
  pretrained local patch features, a normal-only memory bank, representative
  coreset sampling, and nearest-neighbor anomaly scores. Its CIFAR-10 labels
  are used to make a simple normal-vs-anomaly demonstration.
- Program 45 compares model size and inference latency. It does not compare
  classification accuracy because it does not load a labelled test dataset.
- Runtime and measured latency depend on your hardware. If CUDA runs out of
  memory, run the script on CPU by changing its `DEVICE` line to
  `torch.device("cpu")`.

## 5. Git commands

From the repository root:

```cmd
git status
git add "intelligent documentation/unit-4"
git commit -m "Add computer vision unit 4 programs"
git push
```

If your folder path is different, change the quoted path to match it.
