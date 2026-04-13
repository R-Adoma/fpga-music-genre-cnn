"""
01_preprocess.py
----------------
Generate 128x128 mel spectrograms from GTZAN dataset.

Run from the musicFPGAcnn root directory (where gtzan/ lives):
    python pynq_cnn/01_preprocess.py

Outputs:
    pynq_cnn/data/X_128.npy   - float32 spectrograms, shape (N, 128, 128)
    pynq_cnn/data/y_128.npy   - int labels,            shape (N,)
    pynq_cnn/data/genres.txt  - genre index mapping
"""

import os
import numpy as np
import librosa
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
DATA_DIR        = "gtzan/Data/genres_original"
OUT_DIR         = "pynq_cnn/data"
SAMPLE_RATE     = 22050
DURATION        = 3                         # seconds per clip
SAMPLES_PER_CLIP = SAMPLE_RATE * DURATION   # 66150 samples
N_MELS          = 128
N_FFT           = 2048
HOP_LENGTH      = 512
TIME_FRAMES     = 128                       # crop/pad to exactly 128 frames

os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Build genre list from directory
# ---------------------------------------------------------------------------
genres = sorted(os.listdir(DATA_DIR))
genre_to_idx = {g: i for i, g in enumerate(genres)}

print("Genres found:", genre_to_idx)

# Save mapping for later reference
with open(os.path.join(OUT_DIR, "genres.txt"), "w") as f:
    for g, i in genre_to_idx.items():
        f.write(f"{i} {g}\n")

# ---------------------------------------------------------------------------
# Extract mel spectrograms
# ---------------------------------------------------------------------------
X = []
y = []

for genre in genres:
    genre_path = os.path.join(DATA_DIR, genre)
    files = [fn for fn in os.listdir(genre_path) if fn.endswith(".wav")]

    for filename in tqdm(files, desc=f"{genre:10s}"):
        file_path = os.path.join(genre_path, filename)
        try:
            signal, sr = librosa.load(file_path, sr=SAMPLE_RATE)
        except Exception as e:
            print(f"  Skipping {filename}: {e}")
            continue

        # Slice into 3-second clips
        for start in range(0, len(signal), SAMPLES_PER_CLIP):
            clip = signal[start : start + SAMPLES_PER_CLIP]
            if len(clip) < SAMPLES_PER_CLIP:
                continue  # drop short tail

            mel = librosa.feature.melspectrogram(
                y=clip, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
            )
            mel_db = librosa.power_to_db(mel, ref=np.max)  # shape: (128, ~130)

            # --- Crop or pad to exactly (128, 128) ---
            if mel_db.shape[1] >= TIME_FRAMES:
                mel_db = mel_db[:, :TIME_FRAMES]
            else:
                pad_w = TIME_FRAMES - mel_db.shape[1]
                mel_db = np.pad(mel_db, ((0, 0), (0, pad_w)), mode="constant")

            X.append(mel_db.astype(np.float32))
            y.append(genre_to_idx[genre])

X = np.array(X)   # (N, 128, 128)
y = np.array(y)   # (N,)

print(f"\nDone. Total clips: {len(X)}")
print(f"X shape: {X.shape},  dtype: {X.dtype}")
print(f"y shape: {y.shape}")

np.save(os.path.join(OUT_DIR, "X_128.npy"), X)
np.save(os.path.join(OUT_DIR, "y_128.npy"), y)
print(f"Saved to {OUT_DIR}/")
