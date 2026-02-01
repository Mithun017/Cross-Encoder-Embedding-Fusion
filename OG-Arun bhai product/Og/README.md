# CEEF - Original Prototype ("Og")

This folder contains the initial prototype of the Context-Enhanced Early Fusion (CEEF) model.

## ⚙️ How it Works
This version focuses on the core fusion mechanism between Deepgram hints and Whisper embeddings.

-   **`ceef_model.py`**: Defines the neural network layers for fusion.
-   **`deepgram_stream.py`**: Handles connection to Deepgram API.
-   **`dataset_loader.py`**: Utilities for loading training data.

## 🏃 Usage
To run this legacy version:

1.  install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

2.  Run the main script:
    ```bash
    python run_ceef.py
    ```

**Note**: You may need to configure `config.py` with your API keys.
