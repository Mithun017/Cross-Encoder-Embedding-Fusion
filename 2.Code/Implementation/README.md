# CEEF Model - Dynamic Implementation

This folder contains a complete, self-contained implementation of the CEEF model that dynamically generates hints using the Deepgram API for any audio file.

## 🚀 Quick Start (Easiest Way)

1.  **Setup API Key**:
    -   Create a file named `.env` in this folder.
    -   Add your Deepgram API key inside it:
        ```env
        DEEPGRAM_API_KEY=your_key_here
        ```

2.  **Run the Test**:
    -   Double-click **`run_test.bat`**.
    -   The script will install dependencies and process all audio files in the `Test_sample_audio` folder automatically.

---

## ⚡ Features
- **Dynamic Hint Generation**: Automatically fetches word-level timestamps and confidence scores from Deepgram for each audio file.
- **Batch Testing**: `test_folder.py` iterates through all `.wav` files in `Test_sample_audio` and runs the model on them.
- **Self-Contained**: Includes all necessary utilities and configuration.
- **GPU Accelerated**: Automatically uses CUDA if available for faster processing.

## 📂 Directory Structure
- `run_test.bat`: **Start here!** Single-click runner.
- `main_ceef.py`: Core CEEF model logic and decoding.
- `deepgram_hint.py`: Handles Deepgram API interaction.
- `test_folder.py`: Main script to run batch testing.
- `Test_sample_audio/`: Folder containing `.wav` files for testing. Drop your own wav files here to test them!
- `utils/`: Helper functions for embeddings and time bias.

## 🛠️ Manual Usage

If you prefer command line:

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Configure `.env`**: (Same as above)

3.  **Run Batch Test**:
    ```bash
    python test_folder.py
    ```

4.  **Run Single File Debug**:
    ```bash
    python deepgram_hint.py
    ```

## 💡 How it Works

This project combines the strengths of two powerful models:

1.  **OpenAI Whisper (The "Brain")**:
    -   **Where**: Used in `main_ceef.py`.
    -   **Function**: Acts as the core speech-to-text engine. It encodes the audio into features and decodes them into text.
    -   **Integration**: It receives "hints" from Deepgram to guide its decoding process, improving accuracy.

2.  **Deepgram (The "Guide")**:
    -   **Where**: Used in `deepgram_hint.py`.
    -   **Function**: Provides highly accurate, word-level timestamps and confidence scores.
    -   **Integration**: These timestamps are converted into embeddings and fused with Whisper's audio features.
