# CEEF Model Project Repository

Welcome to the CEEF (Context-Enhanced Early Fusion) Model Project. This repository contains different iterations and components of the CEEF speech recognition architecture, which combines **Deepgram's** precise timing with **OpenAI Whisper's** acoustic power.

## 📂 Repository Structure

This folder contains three main versions of the code:

### 1. `2.Code` (✅ Recommended for Use)
**This is the most polished, documented, and user-friendly version.** Use this if you want to run the model easily.

*   **Status**: Working, Stable, Documented.
*   **Features**:
    *   **Simple Demo**: Run `run_ceef.bat` to see it work on a static sample.
    *   **Full Implementation**: The `Implementation/` folder allows dynamic testing on any audio file using the Deepgram API.
    *   **Best For**: Users who want to test the model immediately with minimal setup.
*   **How to Run**:
    *   Go to `2.Code` folder.
    *   Double-click `run_ceef.bat`.

---

### 2. `1.Code` (Research & Training)
This directory appears to be the full research implementation, including training scripts and model weights (`.pt` files).

*   **Status**: Research/Development Code.
*   **Features**:
    *   Contains training loops (`train.py`).
    *   Includes pre-trained model checkpoints (`ceef_model_epoch_1.pt` etc.).
    *   Automatic dataset loading for LibriSpeech.
*   **Best For**: Developers who want to understand the training process, model architecture details, or fine-tune the model.
*   **How to Run**:
    *   Navigate to `1.Code`.
    *   Install requirements: `pip install -r requirements.txt`.
    *   Run demo: `python run_ceef.py`.

---

### 3. `OG-Arun bhai product` (Legacy / Archive)
This contains the original or early versions of the code ("OG" = Original).

*   **Status**: Legacy / Unorganized.
*   **Content**:
    *   `Og/`: Likely the very first prototype.
    *   `ceeeeeeeeeef/`: An internal working folder.
*   **Best For**: Reference only. Using `2.Code` or `1.Code` is recommended over this.

---

## 🚀 Getting Started

If you are new here, start with **Version 2**:

1.  Open the folder **`2.Code`**.
2.  Read the `README.md` inside it.
3.  Double-click **`run_ceef.bat`** to verify your environment works.

## 🛠️ Prerequisites

*   **Python 3.8+**
*   **FFmpeg**: Required for Whisper audio processing.
*   **CUDA GPU** (Optional but recommended): For faster inference.

## 🔗 Links
- [Deepgram API](https://deepgram.com/)
- [OpenAI Whisper](https://github.com/openai/whisper)
