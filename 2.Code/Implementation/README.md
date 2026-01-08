# CEEF Model - Dynamic Testing Implementation

This folder contains a self-contained implementation of the CEEF model that dynamically generates hints using the Deepgram API for any audio file.

## Features
- **Dynamic Hint Generation**: Automatically fetches word-level timestamps and confidence scores from Deepgram for each audio file.
- **Batch Testing**: `test_folder.py` iterates through all `.wav` files in `Test_sample_audio` and runs the model on them.
- **Self-Contained**: Includes all necessary utilities and configuration.

## Setup

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Configure API Key**:
    - Ensure you have a `.env` file in this directory with your Deepgram API key:
      ```
      DEEPGRAM_API_KEY=your_deepgram_api_key_here
      ```
    - (A `.env` file should already be present if copied from the main project).

## Usage

### Run Batch Test
To test all audio samples in the `Test_sample_audio` folder:

```bash
python test_folder.py
```

This script will:
1.  Find all `.wav` files in `Test_sample_audio`.
2.  Send each file to Deepgram to get real-time hints.
3.  Run the CEEF fusion model using those hints.
4.  Print the decoded text result for each sample.

### Run Single File (Debug)
To run the Deepgram hint extraction on a single file (configured in the script):

```bash
python deepgram_hint.py
```

## Directory Structure
- `main_ceef.py`: Core CEEF model logic and decoding.
- `deepgram_hint.py`: Handles Deepgram API interaction.
- `test_folder.py`: Main script to run batch testing.
- `utils/`: Helper functions for embeddings and time bias.
- `Test_sample_audio/`: Folder containing `.wav` files for testing.

## How it Works

This project combines the strengths of two powerful models:

1.  **OpenAI Whisper (The "Brain")**:
    -   **Where**: Used in `main_ceef.py`.
    -   **Function**: Acts as the core speech-to-text engine. It encodes the audio into features and decodes them into text.
    -   **Integration**: It receives "hints" from Deepgram to guide its decoding process, improving accuracy.

2.  **Deepgram (The "Guide")**:
    -   **Where**: Used in `deepgram_hint.py`.
    -   **Function**: Provides highly accurate, word-level timestamps and confidence scores.
    -   **Integration**: These timestamps are converted into embeddings and fused with Whisper's audio features.

## GPU Support

This implementation is **GPU-ready**:

-   **Automatic Detection**: The code automatically checks for a CUDA-enabled GPU.
-   **Seamless Execution**: If a GPU is found, both the Whisper model and all tensor calculations (fusion, attention) are automatically moved to the GPU for faster processing.
-   **No Configuration Needed**: You do not need to change any code; it handles device placement (`cpu` vs `cuda`) dynamically.
