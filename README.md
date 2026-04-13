# FPGA Music Genre CNN

FPGA-oriented convolutional neural network for music genre classification on GTZAN, targeted at the `PYNQ-Z2`. This repository includes the synthesizable RTL, the final exported fixed-point `.mem` weights used by the hardware flow, and the Verilator scripts needed to run the design end-to-end.

## Brief Summary

- Dataset: GTZAN, converted into `128 x 128` mel spectrograms
- Total preprocessed samples: `9981`
- Split: `65% train / 15% val / 20% test`
- Held-out test set size: `1997`
- Model: `Conv(1->16) -> Conv(16->32) -> Conv(32->64) -> GAP -> FC(64->10)`
- Target board: `PYNQ-Z2`
- Deployment target: fixed-point FPGA pipeline with exported `.mem` weights
- Included artifacts: RTL, exported hardware weights, Verilator runners, and training/export scripts

## Final Results

- Hardware-aware QAT validation accuracy: `72.01%`
- Hardware-aware QAT software test accuracy: `70.21%`
- Verilator accuracy on `1000` held-out test-split samples: `70.50%`

The final model was trained with hardware-aware quantisation-aware training aligned to the RTL fixed-point pipeline.

## Run The Project

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

For Verilator runs, also install:

- `verilator`
- `make`
- a C++ compiler

### 2. Prepare the dataset for held-out evaluation or training

To generate `pynq_cnn/data/X_128.npy` and `pynq_cnn/data/y_128.npy`, first
download and unzip the GTZAN dataset from Kaggle:

- https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification

Then arrange it so this folder exists:

```text
gtzan/Data/genres_original/
```

and run:

```bash
python pynq_cnn/01_preprocess.py
```

### 3. Evaluate the held-out test split

This step requires the generated `X_128.npy` and `y_128.npy` files from preprocessing.

Run evaluation on `1000` held-out test-split samples:

```bash
cd pynq_cnn/verilator
python3 eval_test_split.py --num-cases 1000 --build
```

Run the full held-out test split:

```bash
python3 eval_test_split.py --num-cases 1997
```

`eval_test_split.py` recreates the same disjoint test split used in training with:

- `test_size=0.20`
- `random_state=42`
- `stratify=y`

So none of the training samples are reused during Verilator evaluation.

### 4. Optional live demo

Run a mic or GTZAN-driven demo through the Verilated design:

```bash
cd pynq_cnn/verilator
python3 live_mic_demo.py --mode gtzan --num-gtzan 5 --build
```

## Rebuild The Pipeline

The repository already includes the final exported `.mem` files used for the reported Verilator runs. The steps below are only needed if you want to regenerate the dataset, retrain the model, or re-export the weights.

### 1. Prepare the dataset

Download and unzip GTZAN from Kaggle:

- https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification

Then arrange it under:

```text
gtzan/Data/genres_original/
```

Then run:

```bash
python pynq_cnn/01_preprocess.py
```

This generates:

- `pynq_cnn/data/X_128.npy`
- `pynq_cnn/data/y_128.npy`
- `pynq_cnn/data/genres.txt`

### 2. Run hardware-aware QAT

```bash
python pynq_cnn/02_train_quant.py
```

This runs the full two-stage training flow in one script:

- stage 1: float baseline training from scratch
- stage 2: RTL-aligned hardware-aware QAT fine-tuning

It saves:

- `pynq_cnn/models/genre_cnn_hw.pth`
- `pynq_cnn/models/genre_cnn_hw_qat.pth`

### 3. Export fixed-point weights

```bash
python pynq_cnn/03_export_weights.py
```

This writes the hardware memory files into `pynq_cnn/mem/`.

Note:

- The repository includes the final exported `.mem` files used for the reported Verilator runs.
- If you want to regenerate them from the QAT checkpoint, place `genre_cnn_hw_qat.pth` in `pynq_cnn/models/` before rerunning export.

## Repo Layout

```text
fpga-music-genre-cnn/
  README.md
  requirements.txt
  pynq_cnn/
    01_preprocess.py
    02_train_quant.py
    03_export_weights.py
    data/
    models/
    mem/
    rtl/
    verilator/
```

## Notes

- GTZAN audio and the large preprocessed `.npy` arrays are not included in the repository.
- The supported verification path in this publish bundle is the Verilator flow.
