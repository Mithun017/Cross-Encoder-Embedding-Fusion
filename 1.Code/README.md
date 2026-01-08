# CEEF: Context-Enhanced Early Fusion for Speech Recognition

## Overview
**CEEF** (Context-Enhanced Early Fusion) is a hybrid speech recognition system that enhances the **OpenAI Whisper** model by integrating transcription hints from **Deepgram**. 

It leverages the strengths of both systems:
*   **Whisper**: Robust language modeling and generalization.
*   **Deepgram**: Precise word-level timing and high-confidence detection.

## Key Features
*   **Early Fusion Block**: Injects Deepgram's word-level timing and confidence "hints" directly into Whisper's encoder using a **Gaussian Bias Attention** mechanism.
*   **Logit Steering**: Biases Whisper's decoder output probabilities towards words detected by Deepgram, improving accuracy on specific terms.
*   **Automatic Data Loading**: Includes a utility to automatically download and prepare the LibriSpeech test-clean dataset.

## Installation

1.  **Prerequisites**: Ensure you have Python installed (3.10+ recommended).
2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
    *Note: This project relies on `torch`, `openai-whisper`, and `deepgram-sdk`.*

## Configuration

All configuration settings are located in `config.py`.

*   **Deepgram API Key**: You must provide a valid Deepgram API key in `config.py`:
    ```python
    DEEPGRAM_API_KEY = "your_api_key_here"
    ```
*   **Hyperparameters**: You can tune `GAUSSIAN_SIGMA` (fusion strength) and `STEERING_LAMBDA` (decoding bias) in this file.

## Usage

To run the demonstration script:

```bash
python run_ceef.py
```

**What this script does:**
1.  Checks for the LibriSpeech dataset in `sample_data/`. Downloads it if missing.
2.  Selects 5 random samples.
3.  Transcribes the audio using **Deepgram** to generate "hints" (time & confidence).
4.  Runs the **CEEF Model**, which:
    *   Encodes the audio with Whisper.
    *   Fuses the Deepgram hints into the encoder.
    *   Decodes the text, steering the output based on the hints.
5.  Prints the **Reference** (ground truth) and **Hypothesis** (CEEF prediction) for comparison.

## File Structure

*   `run_ceef.py`: Main entry point for the demo.
*   `ceef_model.py`: Core model implementation (FusionBlock, LogitSteering, CEEFModel).
*   `deepgram_stream.py`: Interface for the Deepgram API to fetch hints.
*   `dataset_loader.py`: Utilities for downloading and parsing LibriSpeech.
*   `config.py`: Central configuration file.
*   `requirements.txt`: Python dependencies.

---
*This project is for educational and research purposes.*
