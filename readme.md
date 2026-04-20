# AI Model Training & Development

This repository documents the setup and progress of AI model training on a macOS (Apple Silicon) environment.

## 1. Environment Initialization

To manage dependencies efficiently, we use **Miniforge** (conda-forge) which is optimized for Apple Silicon (arm64).

### Installation
```bash
# Download and install Miniforge for macOS arm64
bash ~/Downloads/Miniforge3-Darwin-arm64.sh

# Configure conda to prevent automatic activation of the 'base' environment on startup
conda config --set auto_activate_base false
```

---

## 2. Project Workspace & Dependency Setup

A dedicated environment is created for AI development using `mamba` (a faster alternative to conda).

### Core ML Stack
We install the core machine learning stack with PyTorch, TorchVision, and TorchAudio.
```bash
mamba activate ai_dev
mamba install pytorch torchvision torchaudio -c pytorch -y
```

### Data Science & Productivity Libraries
For data handling, visualization, and classical machine learning, we added the following stack:
```bash
mamba install pandas numpy matplotlib scikit-learn jupyter -y
```

---

## 3. Environment Verification

After installation, we verify that PyTorch is correctly installed and that the **MPS (Metal Performance Shaders)** backend is available for GPU acceleration.

### Verification Command
```bash
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'Is MPS (GPU) available? {torch.backends.mps.is_available()}')"
```

### Expected Output
```text
PyTorch version: 2.10.0
Is MPS (GPU) available? True
```

---

## 4. Progress Log

### Data Preprocessing
- **[2026-04-16]**: Started environment preparation for data processing.
- Created `preprocess_common.py` to house shared utility functions for data handling.


> [!NOTE]
> `MPS` (Metal Performance Shaders) allows PyTorch to utilize the powerful Integrated GPU on Apple Silicon Macs (M1/M2/M3 chips).
