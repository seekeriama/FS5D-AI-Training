**English** | [Tiếng Việt](README.vi.md)

# FS5D AI Training

Trains the defect image classifier used by the **AI suggestion** of the FS5D Data Viewer (Library tab): from the
6-channel `.bin` images of ISRA FS5D scanner defects, the model suggests the target type of each defect, and says
"Uncertain" when it is not sure enough.

The training data are defect libraries made with the Library tab of the FS5D Data Viewer (a folder with
`library.json` and one `.bin` file per defect). The result is a model folder that the viewer loads with
**📂 Model…**.

## Setup (once)

1. Install **Python 3.12** from python.org (tick *Add python.exe to PATH* and keep the *py launcher*).
2. Double-click `setup.bat`. It makes a virtual environment in `.venv` and installs the packages of
   `requirements.txt` (PyTorch for the CPU, ONNX, matplotlib).
3. Optional, to train on a graphics card under Windows (AMD, Intel or NVIDIA, through DirectML): run
   `setup.bat gpu` instead. Without it everything still works on the CPU, only slower.
4. `train.py` picks the device in this order: CUDA or ROCm (a PyTorch build for NVIDIA or AMD, installed by hand
   from pytorch.org, also on Linux), DirectML, Vulkan (the `torchvulkan` package), then the CPU. The first line of
   the output names the device in use.

### Setup on Linux (AMD with ROCm, NVIDIA with CUDA)

In a terminal in this folder:

```bash
chmod +x setup_linux.sh train.sh && ./setup_linux.sh
```

The script finds the graphics card (AMD → ROCm, NVIDIA → CUDA, none → CPU; force one with
`./setup_linux.sh rocm|cuda|cpu`), installs Python with `sudo` (apt or dnf), and makes `.venv` with the newest PyTorch
build for that card plus the packages of `requirements.txt`. It also:

- AMD: adds you to the `render` and `video` groups (log out and in once afterwards). Radeon RX 6000 cards other than
  the RX 6800 / 6900 series are run as gfx1030 (`HSA_OVERRIDE_GFX_VERSION=10.3.0`, set by `train.sh`).
- NVIDIA: installs the driver with `ubuntu-drivers` when none works (Ubuntu; reboot and run the script again), and
  picks a PyTorch build the driver supports.
- Ends with a check that prints the card PyTorch sees.

Then train with `./train.sh`, which takes the same options as `train.py` (e.g. `./train.sh --folds 4`). Do not copy
the Windows `.venv` to Linux.

## Train a model

1. Copy one or more library folders under `data\`, e.g. `data\Glass defect\library.json` + the `.bin` files.
2. Optional: check the data first:
   ```powershell
   .venv\Scripts\python.exe -I scan_library.py "data\Glass defect"
   ```
   It lists the images per target type, image sizes, periods, damaged files, and how the scanner had classified the
   library defects.
3. Double-click `train.bat` (or run it with options, see below).
4. The result is in `models\<date_time>\`:

   | File | What it is |
   |---|---|
   | `defect_model.onnx` | The model (about 2 MB) |
   | `model.json` | Types, confidence threshold of each type, input description, cross-validation figures |
   | `report.md` | Report: data, precision and coverage per type, confusion matrix |
   | `confusion.png`, `precision_coverage.png` | Charts of the report |
   | `disagreements.png` | Defects where the AI disagrees with the label, most confident first: some may be labelled wrongly |
   | `oof_predictions.csv` | Prediction of every image by a model that never saw its period |
   | `weights.pt` | PyTorch weights (only for `check_onnx.py`) |

5. Copy the whole `models\<date_time>\` folder to the PC that runs the viewer, and choose it in the Library tab with
   **📂 Model…**.

Options of `train.bat` / `train.py`:

| Option | Default | Meaning |
|---|---|---|
| `--data DIR` | `data` | Folder holding the library folders |
| `--epochs N` | 30 | Training passes over the data |
| `--target-precision P` | 0.98 | Precision the thresholds must reach (0.98 = 98% of the accepted suggestions are right) |
| `--min-count N` | 30 | Types with fewer images are left out (the model never suggests them) |
| `--batch-size N` | 128 | Images per training step. Lower it (e.g. 32) when the GPU runs out of memory (graphics cards with 2–4 GB) |
| `--folds N` | 0 | Cross-validation folds: the periods are grouped into N folds of about the same size (0 = one fold per period). `--folds 4 --epochs 20` trains about 3 times faster with nearly the same precision |
| `--cpu` | | Train on the CPU even when a GPU is available |

## How the model is checked

The scripts measure the model the way it will be used: on a production day it has never seen.

- **Cross-validation by period**: for each period in the libraries, a model trained on the other periods predicts that
  period. For the first model (one library, 6,712 images, 5 types): 95.6% of the types right without threshold;
  with the thresholds, 98.9% precision at 89.8% coverage.
- **Threshold per type**: from those predictions, each type gets the lowest confidence threshold at which at least
  `--target-precision` of its accepted suggestions are right (with at least 10 accepted). Below the threshold the
  suggestion is shown as Uncertain and the defect is left to the user. A type that cannot reach the target is never
  accepted (threshold above 1). Periods that hold a single type are not used to choose the thresholds.
- **Coverage** in the report = the share of defects that get a confident suggestion.
- The final model is then trained on all images.

## New data, renamed types

- **More data**: add or update the library folders under `data\` and run `train.bat` again. Every run makes a new
  `models\<date_time>\` folder; older models stay usable.
- **Rename or merge types**: copy `data\type_map.example.csv` to `data\type_map.csv` and edit it
  (`old_name,new_name`; `-` as new name drops that type). The libraries themselves are not changed.
- **Another precision target without training again**:
  ```powershell
  .venv\Scripts\python.exe -I rethreshold.py models\20261204_1328 --target-precision 0.99
  ```
  Rewrites the thresholds, `model.json` and the report of that model folder.
- **Check a model on the CPU** (speed per image, ONNX vs PyTorch):
  ```powershell
  .venv\Scripts\python.exe -I check_onnx.py models\20261204_1328
  ```

## Model details

- Input: the 6 channels, centre crop / pad to 112 × 112 pixels at native resolution (padding = background grey level
  of each channel), plus the image size (ln width, ln height).
- Network: 4 convolution blocks (32, 64, 96, 128 filters, batch norm), global average pooling, size features, fully
  connected 128 → number of types; softmax output.
- Training: AdamW, one-cycle learning rate, class weights (square root of the inverse frequency), label smoothing 0.05,
  random shifts of ±6 px and gain 0.9–1.1 (no flips).
- ONNX (opset 13): inputs `image` f32 [n, 6, 112, 112] (raw grey 0–255) and `size` f32 [n, 2], output `prob`
  f32 [n, types]. The normalisation is inside the model.

## License

Copyright (c) 2026 seekeriama.

FS5D AI Training is **dual-licensed**:

- **Open source: [GNU GPL v3.0](LICENSE)** (GPL-3.0-only). Anyone may use it free of charge, including in production
  at a company, and may change and share it. Anyone who distributes the scripts or a changed version must publish the
  full source code under the same GPL v3.0 and keep the copyright notice: it cannot be closed and sold as proprietary
  software.
- **Commercial license**: to use the code in a closed-source product, or for any terms other than the GPL, contact
  the author at kutnt@duck.com.

Contributions are accepted only if the contributor agrees that the author may also release them under the commercial
license, so that the dual licensing stays possible.
