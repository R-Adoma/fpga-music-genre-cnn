#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


SAMPLE_RATE = 22050
CLIP_SECONDS = 3.0
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
TIME_FRAMES = 128


def parse_hex_tokens(path: Path) -> list[int]:
    vals: list[int] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue
        for tok in line.split():
            t = tok[2:] if tok.lower().startswith("0x") else tok
            vals.append(int(t, 16))
    return vals


def to_signed(x: np.ndarray, bits: int) -> np.ndarray:
    mask = (1 << bits) - 1
    sign = 1 << (bits - 1)
    y = np.asarray(x, dtype=np.int64) & mask
    return ((y ^ sign) - sign).astype(np.int64)


def load_signed_mem(path: Path, bits: int) -> np.ndarray:
    raw = np.array(parse_hex_tokens(path), dtype=np.int64)
    return to_signed(raw, bits)


def load_genre_map(path: Path) -> dict[int, str]:
    out: dict[int, str] = {}
    if not path.exists():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            continue
        out[idx] = parts[1]
    return out


def pick_wav(root: Path, genre: str, seed: int) -> Path:
    d = root / genre
    if not d.exists():
        raise RuntimeError(f"Genre folder not found: {d}")
    wavs = sorted(d.glob("*.wav"))
    if not wavs:
        raise RuntimeError(f"No wav files in: {d}")
    return wavs[random.Random(seed).randrange(len(wavs))]


def wav_to_u8_frame(path: Path, sr: int, seconds: float, norm_mode: str, global_min: float, global_max: float) -> np.ndarray:
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    target = int(round(sr * seconds))
    if y.size < target:
        y = np.pad(y, (0, target - y.size), mode="constant")
    else:
        y = y[:target]

    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    mel_db = librosa.power_to_db(mel, ref=np.max).astype(np.float32)
    if mel_db.shape[1] >= TIME_FRAMES:
        mel_db = mel_db[:, :TIME_FRAMES]
    else:
        mel_db = np.pad(mel_db, ((0, 0), (0, TIME_FRAMES - mel_db.shape[1])), mode="constant")

    if norm_mode == "per":
        lo = float(np.min(mel_db))
        hi = float(np.max(mel_db))
    else:
        lo = global_min
        hi = global_max
    scale = max(hi - lo, 1e-8)
    norm = np.clip((mel_db - lo) / scale, 0.0, 1.0)
    return np.round(norm * 255.0).astype(np.uint8)


def conv3x3_valid_u8xw_q17(inp: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    # inp: [C,H,W] int64, w: [O,C,3,3] int64 (signed), b: [O] int64 (signed)
    patches = sliding_window_view(inp, (3, 3), axis=(1, 2))  # [C,Ho,Wo,3,3]
    mac = np.tensordot(
        w.astype(np.int64), patches.astype(np.int64), axes=([1, 2, 3], [0, 3, 4])
    )  # [O,Ho,Wo]
    biased = mac + (b.astype(np.int64)[:, None, None] << 7)
    shifted = biased >> 7
    out12_raw = shifted & 0xFFF
    return to_signed(out12_raw, 12)  # signed 12-bit packed behavior


def relu_pool2x2_stride2(x_s12: np.ndarray) -> np.ndarray:
    # x_s12: [C,H,W] signed 12-bit values in int64 container
    x = np.maximum(x_s12, 0)
    h2 = x.shape[1] // 2
    w2 = x.shape[2] // 2
    x = x[:, : h2 * 2, : w2 * 2]
    x = x.reshape(x.shape[0], h2, 2, w2, 2).max(axis=(2, 4))
    return x.astype(np.int64)


def trunc12_to_u8_sat(x_u12: np.ndarray) -> np.ndarray:
    # Matches conv2_buf/conv3_buf RTL after saturation fix:
    # clamp pooled activations into unsigned 8-bit range before next conv.
    return np.clip(x_u12.astype(np.int64), 0, 255).astype(np.int64)


def gap_u12(inp_u12: np.ndarray) -> np.ndarray:
    # inp_u12: [64,14,14] non-negative
    s = inp_u12.astype(np.int64).sum(axis=(1, 2))
    scaled = s * 42
    # RTL uses scaled[25:13] assigned to 12 bits -> drop top bit if present
    rhs13 = (scaled >> 13) & 0x1FFF
    out12 = rhs13 & 0x0FFF
    return out12.astype(np.int64)


def fc_s20(gap_vec_u12: np.ndarray, w_fc: np.ndarray, b_fc: np.ndarray) -> np.ndarray:
    acc = np.tensordot(w_fc.astype(np.int64), gap_vec_u12.astype(np.int64), axes=([1], [0]))  # [10]
    biased = acc + (b_fc.astype(np.int64) << 7)
    shifted = biased >> 7
    raw20 = shifted & 0xFFFFF
    return to_signed(raw20, 20)


@dataclass
class StageOut:
    name: str
    data: np.ndarray


def run_rtl_like_pipeline(frame_u8: np.ndarray, conv1_w: np.ndarray, conv1_b: np.ndarray, conv2_w: np.ndarray, conv2_b: np.ndarray,
                          conv3_w: np.ndarray, conv3_b: np.ndarray, fc_w: np.ndarray, fc_b: np.ndarray) -> list[StageOut]:
    x0 = frame_u8.astype(np.int64)[None, :, :]  # [1,128,128]
    c1 = conv3x3_valid_u8xw_q17(x0, conv1_w, conv1_b)      # [16,126,126], s12
    p1 = relu_pool2x2_stride2(c1)                          # [16,63,63], u12
    b2 = trunc12_to_u8_sat(p1)                             # [16,63,63], u8
    c2 = conv3x3_valid_u8xw_q17(b2, conv2_w, conv2_b)      # [32,61,61], s12
    p2 = relu_pool2x2_stride2(c2)                          # [32,30,30], u12
    b3 = trunc12_to_u8_sat(p2)                             # [32,30,30], u8
    c3 = conv3x3_valid_u8xw_q17(b3, conv3_w, conv3_b)      # [64,28,28], s12
    p3 = relu_pool2x2_stride2(c3)                          # [64,14,14], u12
    g  = gap_u12(p3)                                       # [64], u12
    f  = fc_s20(g, fc_w, fc_b)                             # [10], s20

    return [
        StageOut("input_u8", x0),
        StageOut("conv1_s12", c1),
        StageOut("pool1_u12", p1),
        StageOut("buf2_u8", b2),
        StageOut("conv2_s12", c2),
        StageOut("pool2_u12", p2),
        StageOut("buf3_u8", b3),
        StageOut("conv3_s12", c3),
        StageOut("pool3_u12", p3),
        StageOut("gap_u12", g),
        StageOut("fc_s20", f),
    ]


def summarize_diff(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    da = a.astype(np.int64).reshape(-1)
    db = b.astype(np.int64).reshape(-1)
    mad = float(np.mean(np.abs(da - db)))
    eq = float(np.mean(da == db))
    return mad, eq


def topk_logits(logits: np.ndarray, k: int = 3) -> list[tuple[int, int]]:
    idx = np.argsort(logits)[::-1][:k]
    return [(int(i), int(logits[i])) for i in idx]


def main() -> int:
    parser = argparse.ArgumentParser(description="Layer-by-layer checker for RTL-like fixed-point CNN pipeline.")
    parser.add_argument("--gtzan-root", default="gtzan/Data/genres_original")
    parser.add_argument("--genre-a", default="classical")
    parser.add_argument("--genre-b", default="jazz")
    parser.add_argument("--wav-a", default=None)
    parser.add_argument("--wav-b", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--norm", choices=("per", "global"), default="per", help="Spectrogram normalization mode")
    parser.add_argument("--genres-map", default="pynq_cnn/data/genres.txt")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[2]
    mem = repo / "pynq_cnn" / "mem"
    gtzan_root = Path(args.gtzan_root)
    if not gtzan_root.is_absolute():
        gtzan_root = (repo / args.gtzan_root).resolve()

    wav_a = Path(args.wav_a).resolve() if args.wav_a else pick_wav(gtzan_root, args.genre_a, args.seed + 1)
    wav_b = Path(args.wav_b).resolve() if args.wav_b else pick_wav(gtzan_root, args.genre_b, args.seed + 2)

    print(f"A: {wav_a}")
    print(f"B: {wav_b}")

    global_min = -80.0
    global_max = 0.0
    if args.norm == "global":
        x_path = repo / "pynq_cnn" / "data" / "X_128.npy"
        if x_path.exists():
            x = np.load(x_path)
            global_min = float(np.min(x))
            global_max = float(np.max(x))
    print(f"norm mode: {args.norm}  (global_min={global_min:.4f}, global_max={global_max:.4f})")

    frame_a = wav_to_u8_frame(wav_a, SAMPLE_RATE, CLIP_SECONDS, args.norm, global_min, global_max)
    frame_b = wav_to_u8_frame(wav_b, SAMPLE_RATE, CLIP_SECONDS, args.norm, global_min, global_max)

    conv1_w = load_signed_mem(mem / "conv1_weights.mem", 16).reshape(16, 1, 3, 3)
    conv1_b = load_signed_mem(mem / "conv1_biases.mem", 16)
    conv2_w = load_signed_mem(mem / "conv2_weights.mem", 8).reshape(32, 16, 3, 3)
    conv2_b = load_signed_mem(mem / "conv2_biases.mem", 16)
    conv3_w = load_signed_mem(mem / "conv3_weights.mem", 8).reshape(64, 32, 3, 3)
    conv3_b = load_signed_mem(mem / "conv3_biases.mem", 16)
    fc_w = load_signed_mem(mem / "fc_weights.mem", 8).reshape(10, 64)
    fc_b = load_signed_mem(mem / "fc_biases.mem", 8)

    st_a = run_rtl_like_pipeline(frame_a, conv1_w, conv1_b, conv2_w, conv2_b, conv3_w, conv3_b, fc_w, fc_b)
    st_b = run_rtl_like_pipeline(frame_b, conv1_w, conv1_b, conv2_w, conv2_b, conv3_w, conv3_b, fc_w, fc_b)
    bmap = {s.name: s.data for s in st_b}

    print("\nStage comparison (A vs B):")
    for sa in st_a:
        sb = bmap[sa.name]
        mad, eq = summarize_diff(sa.data, sb)
        print(
            f"  {sa.name:10s} shape={tuple(sa.data.shape)!s:16s} "
            f"A[min,max]=[{int(sa.data.min()):6d},{int(sa.data.max()):6d}] "
            f"B[min,max]=[{int(sb.min()):6d},{int(sb.max()):6d}] "
            f"MAD={mad:9.3f} EQ={eq*100:6.2f}%"
        )

    # overflow/clamp risk before 12->8 saturation
    over1_a = float(np.mean(st_a[2].data > 255) * 100.0)
    over1_b = float(np.mean(st_b[2].data > 255) * 100.0)
    over2_a = float(np.mean(st_a[5].data > 255) * 100.0)
    over2_b = float(np.mean(st_b[5].data > 255) * 100.0)
    print("\n12->8 saturation risk:")
    print(f"  pool1 >255: A={over1_a:.2f}%  B={over1_b:.2f}%")
    print(f"  pool2 >255: A={over2_a:.2f}%  B={over2_b:.2f}%")

    logits_a = st_a[-1].data
    logits_b = st_b[-1].data
    pred_a = int(np.argmax(logits_a))
    pred_b = int(np.argmax(logits_b))
    genres = load_genre_map((repo / args.genres_map) if not Path(args.genres_map).is_absolute() else Path(args.genres_map))
    print("\nFinal logits:")
    print(f"  A pred={pred_a} ({genres.get(pred_a, 'unknown')}) top3={topk_logits(logits_a)}")
    print(f"  B pred={pred_b} ({genres.get(pred_b, 'unknown')}) top3={topk_logits(logits_b)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
