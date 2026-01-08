# config.py
import torch
import os

# ================= DEVICE =================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ================= AUDIO =================
SAMPLE_RATE = 16000

# ================= WHISPER =================
WHISPER_MODEL = "base"
WHISPER_DIM = 512
MAX_DECODE_TOKENS = 200

# ================= DEEPGRAM (MANDATORY) =================
DEEPGRAM_API_KEY = "a81c11bca4540a6e951afca833e7a73e95c2c6d2"
DEEPGRAM_MODEL = "nova-2"
DEEPGRAM_LANGUAGE = "en"

# ================= CEEF =================
GAUSSIAN_SIGMA = 0.6
STEERING_LAMBDA = 0.7
EPS = 1e-8

# ================= DATA =================
DATA_DIR = "sample_data"
NUM_SAMPLES = 5
