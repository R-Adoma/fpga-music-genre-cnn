# Verilator Runner For `genre_cnn_top`

This folder provides a fast PC-side runner for the RTL top without Vivado synthesis.

## What it does

- Builds a Verilated executable for `genre_cnn_top`.
- Streams one `128x128` uint8 frame into `s_axis_*`.
- Waits for `done_out`.
- Prints:
  - `DONE <0|1>`
  - `GENRE <0..15>`
  - `WAIT_CYCLES <N>`

## Prerequisites

- Verilator in `PATH`
- A C++ compiler supported by Verilator
- `make` or `mingw32-make` (or use `wsl -e make ...` from Windows)

## Build

From this directory:

```bash
make
```

Executable output:

- `obj_dir/genre_cnn_top_sim` (or `.exe` on Windows)

## One-time setup

From this directory:

```bash
make setup
```

If you are on Ubuntu/WSL and still missing PortAudio/toolchain deps:

```bash
make setup-system
```

## Windows quick start

If your simulator toolchain is in WSL and audio is on Windows:

```powershell
cd pynq_cnn/verilator
wsl -e make setup
wsl -e make demo-gtzan GTZAN_N=1 GTZAN_GENRE=classical
```

If you have native Windows `make` in PATH, these also work from PowerShell:

```powershell
make setup
make demo-mic RUNNER=wsl
```

## Supported workflows

The publish bundle keeps two main Verilator-facing workflows:

- `eval_test_split.py` for held-out accuracy measurement
- `live_mic_demo.py` for mic / WAV / GTZAN-driven interactive runs

Note:

- The publish bundle does not include the older standalone source testbenches.
- The supported validation path is the Verilator flow via `eval_test_split.py`.

## Live mic demo

You can record from your computer microphone and run a full RTL inference:

```bash
python live_mic_demo.py --mode mic --seconds 3 --build
```

Notes:
- This uses the same mel settings as your preprocessing:
  - sample rate `22050`, `n_fft=2048`, `hop_length=512`, `n_mels=128`
  - crop/pad to `128x128`
  - per-frame min/max normalize to `[0,1]`, then quantize to uint8 `[0,255]`
- The script plays the selected/recorded clip on speakers before inference.
  Disable playback with `--no-play-audio`.
- If you run from Windows but keep the simulator toolchain in WSL,
  add `--runner wsl` to execute the simulator inside WSL while keeping
  Windows-side audio playback.
- Generated frame is saved to `../mem/live_demo_frame.mem` (or `..._N.mem` for multi-sample runs).
- It then runs the Verilated simulator and prints:
  - `DONE <0|1>`
  - `GENRE <idx>`
  - `WAIT_CYCLES <N>`
- If mic capture is unavailable, you can run from an audio file:
  ```bash
  python live_mic_demo.py --wav path/to/sample.wav --build
  ```
- To run 5 random GTZAN clips (your request), use:
  ```bash
  python live_mic_demo.py --mode gtzan --num-gtzan 5 --build
  ```
  This prints, for each clip: source file, true genre (folder name), predicted genre index/name, and wait cycles.
  You can force one genre for debugging:
  ```bash
  python live_mic_demo.py --mode gtzan --gtzan-genre classical --num-gtzan 5 --build
  ```
- To pick one exact sample by index (after genre filter):
  ```bash
  python live_mic_demo.py --mode gtzan --gtzan-genre classical --gtzan-index 0 --build
  ```
- Windows + WSL backend example:
  ```bash
  py -3 live_mic_demo.py --mode gtzan --gtzan-genre classical --gtzan-index 0 --runner wsl --build
  ```
- To choose a playback output device:
  ```bash
  python live_mic_demo.py --list-devices
  python live_mic_demo.py --mode gtzan --gtzan-genre classical --gtzan-index 0 --play-device 3 --build
  ```

Equivalent `make` commands:

```bash
make list-devices
make demo-mic SECONDS=3 RUNNER=native
make demo-mic SECONDS=3 RUNNER=wsl
make demo-gtzan GTZAN_N=5 RUNNER=wsl
make demo-gtzan GTZAN_N=5 GTZAN_GENRE=classical RUNNER=wsl
make demo-wav WAV=/path/to/clip.wav RUNNER=wsl
make layer-check GENRE_A=classical GENRE_B=jazz
```

## Layer-by-layer checker

To diagnose where classes collapse in fixed-point RTL-like math:

```bash
python layer_checker.py --genre-a classical --genre-b jazz
```

It reports per-stage range/difference stats plus saturation risk before:
- `conv2_buf` (pool1 12-bit -> 8-bit)
- `conv3_buf` (pool2 12-bit -> 8-bit)
