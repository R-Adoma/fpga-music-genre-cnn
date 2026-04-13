VERILATOR ?= verilator
CXXFLAGS ?= -O2 -std=c++17
VENV ?= .venv
REQ_FILE := requirements.txt
SECONDS ?= 3
GTZAN_N ?= 5
GTZAN_GENRE ?=
GENRE_A ?= classical
GENRE_B ?= jazz
MAX_CYCLES ?= 3000000
WAV ?=
RUNNER ?=

ifeq ($(OS),Windows_NT)
PYTHON ?= py -3
VENV_PY := $(VENV)/Scripts/python.exe
DEFAULT_RUNNER := wsl
else
PYTHON ?= python3
VENV_PY := $(VENV)/bin/python3
DEFAULT_RUNNER := native
endif

ifeq ($(strip $(RUNNER)),)
RUNNER := $(DEFAULT_RUNNER)
endif

TOP      := genre_cnn_top
OBJ_DIR  := obj_dir
SIM_EXE  := $(OBJ_DIR)/genre_cnn_top_sim

RTL_SRCS := \
	../rtl/argmax.v \
	../rtl/conv1_buf.v \
	../rtl/conv1_calc.v \
	../rtl/conv1_pool.v \
	../rtl/conv2_buf.v \
	../rtl/conv2_calc.v \
	../rtl/conv2_pool.v \
	../rtl/conv3_buf.v \
	../rtl/conv3_calc.v \
	../rtl/conv3_pool.v \
	../rtl/fc.v \
	../rtl/gap.v \
	../rtl/genre_cnn_top.v

.PHONY: all clean run help setup setup-system deps check-tools check-py list-devices demo-mic demo-gtzan demo-wav layer-check

all: $(SIM_EXE)

$(SIM_EXE): sim_main.cpp $(RTL_SRCS)
	$(VERILATOR) --cc --exe --build \
		--top-module $(TOP) \
		-Wall -Wno-fatal \
		-CFLAGS "$(CXXFLAGS)" \
		-Mdir $(OBJ_DIR) \
		-o genre_cnn_top_sim \
		$(RTL_SRCS) sim_main.cpp

help:
	@echo "Targets:"
	@echo "  make setup         - create venv + install Python deps"
	@echo "  make setup-system  - install Ubuntu/WSL system deps via apt (Linux/WSL)"
	@echo "  make all           - build Verilator simulator"
	@echo "  make demo-mic      - record mic and run inference"
	@echo "  make demo-gtzan    - run GTZAN samples (GTZAN_N=<n>, default 5)"
	@echo "                      filter with: GTZAN_GENRE=classical"
	@echo "  make demo-wav WAV=/path/file.wav - run one audio file"
	@echo "  make ... RUNNER=<native|wsl>      - live_mic_demo backend (default: $(RUNNER))"
	@echo "  make layer-check GENRE_A=classical GENRE_B=jazz"
	@echo "  make list-devices  - list mic devices"
	@echo "  make clean         - remove obj_dir and venv"

check-tools:
ifeq ($(RUNNER),wsl)
ifeq ($(OS),Windows_NT)
	@wsl -e bash -lc "command -v python3 >/dev/null && command -v make >/dev/null && command -v $(VERILATOR) >/dev/null" || \
	 (echo "ERROR: missing python3/make/verilator in WSL PATH"; exit 1)
else
	@command -v python3 >/dev/null || (echo "ERROR: python3 not found in PATH"; exit 1)
	@command -v make >/dev/null || (echo "ERROR: make not found in PATH"; exit 1)
	@command -v $(VERILATOR) >/dev/null || (echo "ERROR: $(VERILATOR) not found in PATH"; exit 1)
endif
else
	@$(PYTHON) -c "import shutil,sys; missing=[x for x in ('$(VERILATOR)',) if shutil.which(x) is None]; sys.exit(0 if not missing else 1)" || \
	 (echo "ERROR: $(VERILATOR) not found in PATH"; exit 1)
	@$(PYTHON) -c "import sys; print('python ok:', sys.version.split()[0])"
endif

setup-system:
ifeq ($(OS),Windows_NT)
	@echo "Run this in WSL:"
	@echo "  sudo apt update && sudo apt install -y build-essential make verilator libportaudio2 portaudio19-dev"
else
	sudo apt update
	sudo apt install -y build-essential make verilator libportaudio2 portaudio19-dev
endif

$(VENV_PY):
	$(PYTHON) -m venv $(VENV)

deps: $(VENV_PY)
	$(VENV_PY) -m ensurepip --upgrade
	$(VENV_PY) -m pip install -r $(REQ_FILE)

setup: deps

check-py: deps
	$(VENV_PY) -c "import numpy, librosa, sounddevice; print('python deps ok')"

list-devices: deps
	$(VENV_PY) live_mic_demo.py --list-devices

demo-mic: deps check-tools
	$(VENV_PY) live_mic_demo.py --mode mic --seconds $(SECONDS) --max-cycles $(MAX_CYCLES) --runner $(RUNNER) --build

demo-gtzan: deps check-tools
	$(VENV_PY) live_mic_demo.py --mode gtzan --num-gtzan $(GTZAN_N) $(if $(GTZAN_GENRE),--gtzan-genre $(GTZAN_GENRE),) --max-cycles $(MAX_CYCLES) --runner $(RUNNER) --build

demo-wav: deps check-tools
	@$(PYTHON) -c "import sys; sys.exit(0 if '$(strip $(WAV))' else 1)" || (echo "ERROR: set WAV=/path/to/file.wav"; exit 1)
	$(VENV_PY) live_mic_demo.py --wav "$(WAV)" --max-cycles $(MAX_CYCLES) --runner $(RUNNER) --build

layer-check: deps
	$(VENV_PY) layer_checker.py --genre-a $(GENRE_A) --genre-b $(GENRE_B)

run: $(SIM_EXE)
	@echo "Run with: ../verilator/$(SIM_EXE) --frame <path-to-frame.mem>"

clean:
	-$(PYTHON) -c "import shutil; shutil.rmtree('$(OBJ_DIR)', ignore_errors=True); shutil.rmtree('$(VENV)', ignore_errors=True)"
