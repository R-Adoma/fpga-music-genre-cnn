"""
03_export_weights.py
--------------------
Export trained GenreCNN_HW weights to fixed-point .mem files for Verilog.

Quantisation scheme:
    fixed = round(float_weight * 2^FRAC_BITS)
    stored as two's-complement hex, one value per line.

FRAC_BITS = 7  (i.e. multiply by 128), giving Q1.7 format.
Bit-width is configured per tensor to avoid catastrophic clipping after BN fold:
    conv1 weights: 16-bit
    conv1 biases : 16-bit
    conv2 weights: 8-bit
    conv2 biases : 16-bit
    conv3 weights: 8-bit
    conv3 biases : 16-bit
    fc weights   : 8-bit
    fc biases    : 8-bit

File layout for conv layers (e.g. conv1, shape [8,1,3,3]):
    conv1_weights.mem  -  72 lines, order: out_ch, in_ch, row, col (row-major)
    conv1_biases.mem   -   8 lines, order: out_ch

File layout for FC (shape [10,32]):
    fc_weights.mem     - 320 lines, order: out_node, in_node (row-major)
    fc_biases.mem      -  10 lines, order: out_node

Run from musicFPGAcnn root after training:
    python pynq_cnn/03_export_weights.py

Output: pynq_cnn/mem/
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

os.makedirs("pynq_cnn/mem", exist_ok=True)

FRAC_BITS = 7
MODEL_CKPT_CANDIDATES = [
    "pynq_cnn/models/genre_cnn_hw_qat.pth",
    "pynq_cnn/models/genre_cnn_hw.pth",
]

TENSOR_BITS = {
    "conv1_w": 16,
    "conv1_b": 16,
    "conv2_w": 8,
    "conv2_b": 16,
    "conv3_w": 8,
    "conv3_b": 16,
    "fc_w": 8,
    "fc_b": 8,
}

# ---------------------------------------------------------------------------
# Re-define model (must match the training architecture)
# ---------------------------------------------------------------------------
class GenreCNN_HW(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1,  16, 3, padding=0)
        self.bn1   = nn.BatchNorm2d(16)
        self.pool  = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=0)
        self.bn2   = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=0)
        self.bn3   = nn.BatchNorm2d(64)
        self.gap   = nn.AdaptiveAvgPool2d((1, 1))
        self.fc    = nn.Linear(64, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.gap(x).view(x.size(0), -1)
        return self.fc(x)


# ---------------------------------------------------------------------------
# Load weights
# ---------------------------------------------------------------------------
def pick_checkpoint():
    for path in MODEL_CKPT_CANDIDATES:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "No model checkpoint found. Looked for: "
        + ", ".join(MODEL_CKPT_CANDIDATES)
    )


MODEL_CKPT = pick_checkpoint()

model = GenreCNN_HW()
model.load_state_dict(torch.load(MODEL_CKPT, weights_only=True, map_location="cpu"))
model.eval()
print(f"Loaded model: {MODEL_CKPT}")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def quantise_signed(tensor_flat, bits):
    """
    tensor_flat: 1-D numpy float array
    bits: signed storage width
    Returns (scaled, clamped, clip_pct).
    """
    scaled = np.round(tensor_flat * (2 ** FRAC_BITS)).astype(np.int64)
    max_val = (1 << (bits - 1)) - 1
    min_val = -(1 << (bits - 1))
    clamped = np.clip(scaled, min_val, max_val)
    clipped = np.logical_or(scaled > max_val, scaled < min_val)
    clip_pct = 100.0 * float(np.mean(clipped))
    return scaled, clamped, clip_pct


def signed_to_hex(clamped, bits):
    width = (bits + 3) // 4
    mod = 1 << bits
    unsigned = np.where(clamped < 0, clamped + mod, clamped).astype(np.uint64)
    return [f"{v:0{width}x}" for v in unsigned]


def export_mem(name, tensor_flat, bits):
    scaled, clamped, clip_pct = quantise_signed(np.asarray(tensor_flat).reshape(-1), bits)
    save_mem(name, signed_to_hex(clamped, bits))
    print(
        f"    {name:<22s} bits={bits:2d}  "
        f"scaled[min,max]=[{scaled.min():6d},{scaled.max():6d}]  "
        f"stored[min,max]=[{clamped.min():6d},{clamped.max():6d}]  "
        f"clipped={clip_pct:6.2f}%"
    )
    return clip_pct


def save_mem(name, hex_list):
    path = os.path.join("pynq_cnn/mem", name)
    with open(path, "w") as f:
        f.write("\n".join(hex_list) + "\n")
    print(f"  {name:<30s}  {len(hex_list):>5} values")


# ---------------------------------------------------------------------------
# BN folding helper
# Absorbs BatchNorm into the preceding conv layer so hardware sees plain conv.
#   w_folded[oc] = w[oc] * scale[oc]
#   b_folded[oc] = (conv_bias[oc] - mean[oc]) * scale[oc] + beta[oc]
# where scale[oc] = gamma[oc] / sqrt(var[oc] + eps)
# ---------------------------------------------------------------------------
def fold_bn(conv, bn):
    eps   = bn.eps
    mean  = bn.running_mean.detach().numpy()
    var   = bn.running_var.detach().numpy()
    gamma = bn.weight.detach().numpy()
    beta  = bn.bias.detach().numpy()
    scale = gamma / np.sqrt(var + eps)            # (out_channels,)

    w = conv.weight.detach().numpy().copy()       # (out, in, kH, kW)
    b = conv.bias.detach().numpy().copy()         # (out,)

    for oc in range(w.shape[0]):
        w[oc] = w[oc] * scale[oc]
        b[oc] = (b[oc] - mean[oc]) * scale[oc] + beta[oc]

    return w, b


# ---------------------------------------------------------------------------
# Export each layer  (BN folded into conv weights)
# ---------------------------------------------------------------------------
print("\nExporting weights (BN folded into conv):")
print(f"  Quantisation: Q1.{FRAC_BITS} (multiply by {2**FRAC_BITS})\n")

clip_stats = {}

# --- Conv1  [16, 1, 3, 3] after BN fold ---
w, b = fold_bn(model.conv1, model.bn1)
clip_stats["conv1_weights"] = export_mem("conv1_weights.mem", w.flatten(), TENSOR_BITS["conv1_w"])
clip_stats["conv1_biases"]  = export_mem("conv1_biases.mem",  b.flatten(), TENSOR_BITS["conv1_b"])
# Per-kernel files for conv1 only (16 out x 1 in = 16 files — manageable)
for oc in range(w.shape[0]):
    for ic in range(w.shape[1]):
        _, clamped_k, _ = quantise_signed(w[oc, ic].flatten(), TENSOR_BITS["conv1_w"])
        save_mem(f"conv1_w_{oc:02d}_{ic:02d}.mem", signed_to_hex(clamped_k, TENSOR_BITS["conv1_w"]))

# --- Conv2  [32, 16, 3, 3] after BN fold ---
w, b = fold_bn(model.conv2, model.bn2)
clip_stats["conv2_weights"] = export_mem("conv2_weights.mem", w.flatten(), TENSOR_BITS["conv2_w"])
clip_stats["conv2_biases"]  = export_mem("conv2_biases.mem",  b.flatten(), TENSOR_BITS["conv2_b"])
# Flat files only for conv2/3 — per-kernel would be 512 / 2048 files

# --- Conv3  [64, 32, 3, 3] after BN fold ---
w, b = fold_bn(model.conv3, model.bn3)
clip_stats["conv3_weights"] = export_mem("conv3_weights.mem", w.flatten(), TENSOR_BITS["conv3_w"])
clip_stats["conv3_biases"]  = export_mem("conv3_biases.mem",  b.flatten(), TENSOR_BITS["conv3_b"])

# --- FC  [10, 64] ---
w = model.fc.weight.detach().numpy()   # (10, 64)
b = model.fc.bias.detach().numpy()     # (10,)
clip_stats["fc_weights"] = export_mem("fc_weights.mem", w.flatten(), TENSOR_BITS["fc_w"])
clip_stats["fc_biases"]  = export_mem("fc_biases.mem",  b.flatten(), TENSOR_BITS["fc_b"])

print("\nClip summary:")
for k in ("conv1_weights", "conv1_biases", "conv2_weights", "conv2_biases",
          "conv3_weights", "conv3_biases", "fc_weights", "fc_biases"):
    print(f"  {k:14s}: {clip_stats[k]:6.2f}%")

# ---------------------------------------------------------------------------
# Sanity check: run quantised forward pass on a test batch
# ---------------------------------------------------------------------------
print("\nRunning quantised forward-pass sanity check...")
X   = np.load("pynq_cnn/data/X_128.npy")
y_  = np.load("pynq_cnn/data/y_128.npy")
X   = (X - X.min()) / (X.max() - X.min())
X   = X[:, np.newaxis, :, :]   # (N,1,128,128)

# Quantise all weights in-place to simulate 8-bit precision
def quantise_param(p, bits):
    max_val =  (1 << (bits - 1)) - 1
    min_val = -(1 << (bits - 1))
    q = torch.round(p * (2 ** FRAC_BITS))
    q = torch.clamp(q, min_val, max_val) / (2 ** FRAC_BITS)
    p.data.copy_(q)

quant_model = GenreCNN_HW()
quant_model.load_state_dict(torch.load(MODEL_CKPT, weights_only=True, map_location="cpu"))
with torch.no_grad():
    quantise_param(quant_model.conv1.weight, TENSOR_BITS["conv1_w"])
    quantise_param(quant_model.conv1.bias,   TENSOR_BITS["conv1_b"])
    quantise_param(quant_model.bn1.weight,   TENSOR_BITS["conv1_w"])
    quantise_param(quant_model.bn1.bias,     TENSOR_BITS["conv1_b"])

    quantise_param(quant_model.conv2.weight, TENSOR_BITS["conv2_w"])
    quantise_param(quant_model.conv2.bias,   TENSOR_BITS["conv2_b"])
    quantise_param(quant_model.bn2.weight,   TENSOR_BITS["conv2_w"])
    quantise_param(quant_model.bn2.bias,     TENSOR_BITS["conv2_b"])

    quantise_param(quant_model.conv3.weight, TENSOR_BITS["conv3_w"])
    quantise_param(quant_model.conv3.bias,   TENSOR_BITS["conv3_b"])
    quantise_param(quant_model.bn3.weight,   TENSOR_BITS["conv3_w"])
    quantise_param(quant_model.bn3.bias,     TENSOR_BITS["conv3_b"])

    quantise_param(quant_model.fc.weight,    TENSOR_BITS["fc_w"])
    quantise_param(quant_model.fc.bias,      TENSOR_BITS["fc_b"])
quant_model.eval()

# Run first 500 samples
n   = min(500, len(X))
xb  = torch.FloatTensor(X[:n])
yb  = torch.LongTensor(y_[:n])
with torch.no_grad():
    out  = quant_model(xb)
    pred = out.argmax(1)
acc = (pred == yb).float().mean().item() * 100
print(f"  Float32 quantised accuracy (first {n} samples): {acc:.1f}%")
print("\nAll .mem files written to pynq_cnn/mem/")
