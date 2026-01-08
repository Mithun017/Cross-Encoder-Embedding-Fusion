# config.py
import torch
import os

from dotenv import load_dotenv
load_dotenv()

# ================= DEVICE =================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ================= AUDIO =================
SAMPLE_RATE = 16000

# ================= WHISPER =================
WHISPER_MODEL = "base"
WHISPER_DIM = 512
MAX_DECODE_TOKENS = 200

# ================= DEEPGRAM (MANDATORY) =================
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")
if not DEEPGRAM_API_KEY:
    raise ValueError("DEEPGRAM_API_KEY not found in environment variables. Please set it in .env file.")
DEEPGRAM_MODEL = "nova-2"
DEEPGRAM_LANGUAGE = "en"

# ================= CEEF =================
GAUSSIAN_SIGMA = 0.2
STEERING_LAMBDA = 0.1
EPS = 1e-8

# ================= NEW FEATURES =================
USE_ADAPTIVE_GATING = True
USE_DYNAMIC_SIGMA = True
HINT_INPUT_DIM = 3  # center, duration, confidence

# ================= DATA =================
DATA_DIR = "sample_data"
NUM_SAMPLES = 50
