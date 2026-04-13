"""
02_train_quant.py
-----------------
Two-stage training for GenreCNN_HW:

1. Train the float baseline from random initialisation
2. Fine-tune that model with an RTL-aligned hardware-aware QAT forward pass

This keeps the clean "start from scratch" behavior while still letting the
QAT stage act as the final hardware-focused fine-tuning pass.

Outputs:
    pynq_cnn/models/genre_cnn_hw.pth
    pynq_cnn/models/genre_cnn_hw_qat.pth
    pynq_cnn/models/training_curves.png
    pynq_cnn/models/training_curves_qat.png

Run from musicFPGAcnn root:
    python pynq_cnn/02_train_quant.py
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

os.makedirs("pynq_cnn/models", exist_ok=True)

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
BASE_EPOCHS   = 80
BASE_LR       = 1e-3
BASE_PATIENCE = 15

QAT_EPOCHS    = 20
LR_QAT        = 5e-5

BATCH_SIZE    = 128
WEIGHT_DECAY  = 1e-4
SEED          = 42

BASELINE_CKPT = "pynq_cnn/models/genre_cnn_hw.pth"
QAT_CKPT      = "pynq_cnn/models/genre_cnn_hw_qat.pth"

# SpecAugment settings shared across the float and QAT stages
FREQ_MASK_MAX = 16
TIME_MASK_MAX = 16
N_FREQ_MASKS  = 2
N_TIME_MASKS  = 2

# RTL fixed-point scheme
FRAC_BITS   = 7
INPUT_SCALE = 255.0
U8_MAX      = 255.0
S12_MIN     = -2048.0
S12_MAX     = 2047.0
U12_MAX     = 4095.0

RTL_BITS = {
    "conv1_w": 16,
    "conv1_b": 16,
    "conv2_w": 8,
    "conv2_b": 16,
    "conv3_w": 8,
    "conv3_b": 16,
    "fc_w": 8,
    "fc_b": 8,
}

torch.manual_seed(SEED)
np.random.seed(SEED)


# ---------------------------------------------------------------------------
# SpecAugment
# ---------------------------------------------------------------------------
def spec_augment(x):
    B, C, FREQ, TIME = x.shape
    x = x.clone()
    for _ in range(N_FREQ_MASKS):
        f = torch.randint(0, FREQ_MASK_MAX + 1, (1,), device=x.device).item()
        f0 = torch.randint(0, FREQ - f + 1, (1,), device=x.device).item()
        x[:, :, f0:f0 + f, :] = 0.0
    for _ in range(N_TIME_MASKS):
        t = torch.randint(0, TIME_MASK_MAX + 1, (1,), device=x.device).item()
        t0 = torch.randint(0, TIME - t + 1, (1,), device=x.device).item()
        x[:, :, :, t0:t0 + t] = 0.0
    return x


# ---------------------------------------------------------------------------
# Straight-through fake-quant helpers
# ---------------------------------------------------------------------------
def ste_round(x):
    return x + (torch.round(x) - x).detach()


def ste_floor(x):
    return x + (torch.floor(x) - x).detach()


def ste_clamp(x, lo, hi):
    clipped = torch.clamp(x, lo, hi)
    return x + (clipped - x).detach()


def signed_qrange(bits):
    return -(1 << (bits - 1)), (1 << (bits - 1)) - 1


def fake_quant_signed_int(x, bits, frac_bits=FRAC_BITS):
    qmin, qmax = signed_qrange(bits)
    return ste_clamp(ste_round(x * float(1 << frac_bits)), float(qmin), float(qmax))


def fake_quant_input_u8(x):
    return ste_clamp(ste_round(x * INPUT_SCALE), 0.0, U8_MAX)


def arshift_int(x, shift_bits):
    # Arithmetic right shift in the RTL behaves like floor(x / 2^shift).
    return ste_floor(x / float(1 << shift_bits))


def fold_bn_into_conv(conv, bn):
    if conv.bias is None:
        conv_bias = torch.zeros(conv.weight.size(0), device=conv.weight.device, dtype=conv.weight.dtype)
    else:
        conv_bias = conv.bias

    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    folded_w = conv.weight * scale.view(-1, 1, 1, 1)
    folded_b = (conv_bias - bn.running_mean) * scale + bn.bias
    return folded_w, folded_b


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class GenreCNN_HW_QAT(nn.Module):

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=0)
        self.bn1   = nn.BatchNorm2d(16)
        self.pool  = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=0)
        self.bn2   = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=0)
        self.bn3   = nn.BatchNorm2d(64)
        self.gap   = nn.AdaptiveAvgPool2d((1, 1))
        self.fc    = nn.Linear(64, 10)
        self.use_hw_aware = False

    def forward_float(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.gap(x).view(x.size(0), -1)
        return self.fc(x)

    def hw_conv_block(self, x, conv, bn, w_bits, b_bits, out_shift, clamp_to_u8):
        w_fold, b_fold = fold_bn_into_conv(conv, bn)
        w_int = fake_quant_signed_int(w_fold, w_bits)
        b_int = fake_quant_signed_int(b_fold, b_bits)

        acc = F.conv2d(x, w_int, bias=None, stride=1, padding=0)
        acc = acc + b_int.view(1, -1, 1, 1) * float(1 << FRAC_BITS)

        y = arshift_int(acc, FRAC_BITS + out_shift)
        y = ste_clamp(y, S12_MIN, S12_MAX)
        y = self.pool(F.relu(y))

        if clamp_to_u8:
            y = ste_clamp(y, 0.0, U8_MAX)
        return y

    def hw_gap(self, x):
        summed = x.sum(dim=(2, 3))
        avg_approx = arshift_int(summed * 42.0, 13)
        return ste_clamp(avg_approx, 0.0, U12_MAX)

    def hw_fc(self, x):
        w_int = fake_quant_signed_int(self.fc.weight, RTL_BITS["fc_w"])
        b_int = fake_quant_signed_int(self.fc.bias, RTL_BITS["fc_b"])
        acc = F.linear(x, w_int, bias=None)
        logits = arshift_int(acc + b_int.unsqueeze(0) * float(1 << FRAC_BITS), FRAC_BITS)
        return logits

    def forward_hw_aware(self, x):
        x = fake_quant_input_u8(x)
        x = self.hw_conv_block(x, self.conv1, self.bn1, RTL_BITS["conv1_w"], RTL_BITS["conv1_b"], out_shift=1, clamp_to_u8=True)
        x = self.hw_conv_block(x, self.conv2, self.bn2, RTL_BITS["conv2_w"], RTL_BITS["conv2_b"], out_shift=0, clamp_to_u8=True)
        x = self.hw_conv_block(x, self.conv3, self.bn3, RTL_BITS["conv3_w"], RTL_BITS["conv3_b"], out_shift=0, clamp_to_u8=False)
        x = self.hw_gap(x)
        x = self.hw_fc(x)
        return x

    def forward(self, x):
        if self.use_hw_aware:
            return self.forward_hw_aware(x)
        return self.forward_float(x)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
print("Loading data...")
X = np.load("pynq_cnn/data/X_128.npy")
y = np.load("pynq_cnn/data/y_128.npy")
print(f"  X: {X.shape}, y: {y.shape}")

X = X[:, np.newaxis, :, :]
X = (X - X.min()) / (X.max() - X.min())

X_tv, X_test, y_tv, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_tv, y_tv, test_size=0.1875, random_state=SEED, stratify=y_tv
)

print(f"  Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")


def make_loader(X_, y_, shuffle):
    ds = TensorDataset(torch.FloatTensor(X_), torch.LongTensor(y_))
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=0, pin_memory=True)


train_loader = make_loader(X_train, y_train, shuffle=True)
val_loader   = make_loader(X_val, y_val, shuffle=False)
test_loader  = make_loader(X_test, y_test, shuffle=False)


# ---------------------------------------------------------------------------
# Build model
# ---------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nTraining on: {device}")

model = GenreCNN_HW_QAT().to(device)
criterion = nn.CrossEntropyLoss()


# ---------------------------------------------------------------------------
# Evaluate helper
# ---------------------------------------------------------------------------
def evaluate(loader, use_hw_aware):
    model.use_hw_aware = use_hw_aware
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            out = model(xb)
            loss_sum += criterion(out, yb).item()
            correct += (out.argmax(1) == yb).sum().item()
            total += yb.size(0)
    return loss_sum / len(loader), 100.0 * correct / total


# ---------------------------------------------------------------------------
# Plot helper
# ---------------------------------------------------------------------------
def save_training_plot(history, best_epoch, title, path):
    epochs_ran = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs_ran, history["train_loss"], label="Train")
    ax1.plot(epochs_ran, history["val_loss"], label="Val")
    ax1.axvline(best_epoch, color="gray", linestyle="--", linewidth=0.8, label=f"Best (ep {best_epoch})")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss")
    ax1.legend()

    ax2.plot(epochs_ran, history["train_acc"], label="Train")
    ax2.plot(epochs_ran, history["val_acc"], label="Val")
    ax2.axvline(best_epoch, color="gray", linestyle="--", linewidth=0.8, label=f"Best (ep {best_epoch})")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Accuracy")
    ax2.legend()

    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.show()
    plt.close(fig)
    print(f"Saved {os.path.basename(path)}")


# ---------------------------------------------------------------------------
# Generic training stage helper
# ---------------------------------------------------------------------------
def train_stage(stage_name, epochs, lr, eta_min, checkpoint_path, use_hw_aware, patience=None, plot_path=None, plot_title=None):
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=eta_min)

    best_val_acc = 0.0
    best_epoch = 0
    no_improve = 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    print(f"\n{stage_name}")
    print(f"{'Ep':>3} | {'TrainLoss':>9} | {'TrainAcc':>8} | {'ValLoss':>8} | {'ValAcc':>7}")
    print("-" * 64)

    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.use_hw_aware = use_hw_aware
        model.train()
        loss_sum, correct, total = 0.0, 0, 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            xb = spec_augment(xb)

            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item()
            correct += (out.argmax(1) == yb).sum().item()
            total += yb.size(0)

        train_loss = loss_sum / len(train_loader)
        train_acc = 100.0 * correct / total
        val_loss, val_acc = evaluate(val_loader, use_hw_aware)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        flag = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), checkpoint_path)
            flag = " *"
        else:
            no_improve += 1

        print(f"{epoch:3d} | {train_loss:9.4f} | {train_acc:7.2f}% | {val_loss:8.4f} | {val_acc:6.2f}%{flag}")

        if patience is not None and no_improve >= patience:
            print(f"\nEarly stop - no val improvement for {patience} epochs.")
            break

    elapsed = time.time() - t0
    print(f"\n{stage_name} done in {elapsed/60:.1f} min  |  Best val acc: {best_val_acc:.2f}% (epoch {best_epoch})")

    if plot_path and plot_title:
        save_training_plot(history, best_epoch, plot_title, plot_path)

    return best_val_acc, best_epoch


# ---------------------------------------------------------------------------
# Stage 1: float baseline training
# ---------------------------------------------------------------------------
train_stage(
    stage_name="Stage 1 / 2 - Float baseline training",
    epochs=BASE_EPOCHS,
    lr=BASE_LR,
    eta_min=1e-5,
    checkpoint_path=BASELINE_CKPT,
    use_hw_aware=False,
    patience=BASE_PATIENCE,
    plot_path="pynq_cnn/models/training_curves.png",
    plot_title="GenreCNN_HW Baseline Training",
)

model.load_state_dict(torch.load(BASELINE_CKPT, map_location=device, weights_only=True))
print(f"\nLoaded best float baseline from {BASELINE_CKPT}")


# ---------------------------------------------------------------------------
# Stage 2: hardware-aware QAT fine-tuning
# ---------------------------------------------------------------------------
best_val_acc, best_epoch = train_stage(
    stage_name="Stage 2 / 2 - Hardware-aware QAT fine-tuning",
    epochs=QAT_EPOCHS,
    lr=LR_QAT,
    eta_min=1e-6,
    checkpoint_path=QAT_CKPT,
    use_hw_aware=True,
    patience=None,
    plot_path="pynq_cnn/models/training_curves_qat.png",
    plot_title="GenreCNN_HW - Hardware-Aware Quantisation Fine-Tuning",
)


# ---------------------------------------------------------------------------
# Final test evaluation
# ---------------------------------------------------------------------------
model.load_state_dict(torch.load(QAT_CKPT, map_location=device, weights_only=True))
_, test_acc = evaluate(test_loader, use_hw_aware=True)
print(f"Hardware-aware QAT model test accuracy: {test_acc:.2f}%")
