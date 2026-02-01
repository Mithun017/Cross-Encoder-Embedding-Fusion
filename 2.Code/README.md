# CEEF (Context-Enhanced Early Fusion)

This project implements a novel speech recognition architecture that fuses **Deepgram's** precise timing information with **OpenAI Whisper's** powerful acoustic features to improve transcription accuracy.

## 🚀 Quick Start (Easiest Way)

We have provided a one-click script to get you started immediately.

1.  **Double-click** `run_ceef.bat` in this folder.
2.  The script will automatically:
    -   Check for Python.
    -   Install necessary dependencies.
    -   Run the CEEF fusion demo.

---

## 💡 How it Works

The system combines two state-of-the-art models:

1.  **OpenAI Whisper (The "Brain")**:
    -   Acts as the core speech-to-text engine.
    -   Encodes audio into high-dimensional features.
    -   Decodes these features into text, token by token.

2.  **Deepgram (The "Guide")**:
    -   Provides highly accurate, word-level timestamps and confidence scores ("hints").
    -   These hints are injected into Whisper's encoder via a custom **Fusion Block**.

**The Result**: Whisper is "steered" towards the correct words at the correct times, reducing hallucinations and improving alignment.

## ⚡ GPU Support

This project is fully **GPU-accelerated**:
-   **Automatic Detection**: The code automatically detects if a CUDA-enabled GPU is available.
-   **Performance**: All heavy computations (Whisper encoding, CEEF fusion, Attention mechanisms) are offloaded to the GPU for maximum speed.
-   **Zero Config**: No manual device setting is required; it just works.

## 📂 Project Structure

### 1. Root Directory (Static Demo)
-   **`main_ceef.py`**: A simplified demo that runs the fusion on a single sample file (`audio.wav`) using pre-computed hints (`data/deepgram_hints.json`).
-   **`run_ceef.bat`**: Windows batch script for easy execution.
-   **Usage**: Good for understanding the core fusion logic without needing an API key.

### 2. `Implementation/` (Dynamic Testing)
-   **`Implementation/`**: A fully functional, self-contained environment for dynamic testing.
-   **Features**:
    -   Fetches **live hints** from Deepgram API.
    -   Batch processes multiple audio files from `Test_sample_audio/`.
    -   Requires a Deepgram API Key.
-   **Usage**:
    ```bash
    cd Implementation
    python test_folder.py
    ```

## 🛠️ Manual Installation

If you prefer to run it manually via command line:

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run the Demo**:
    ```bash
    python main_ceef.py
    ```

3.  **Dynamic Implementation Setup**:
    -   Create a `.env` file in the `Implementation` folder with your API key:
        ```env
        DEEPGRAM_API_KEY=your_key_here
        ```

## 🧪 Test Data
-   **`Test_sample_audio/`**: Contains a collection of WAV files used for testing the model's performance across different speech samples.
