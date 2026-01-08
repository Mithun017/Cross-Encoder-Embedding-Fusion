# dataset_loader.py
"""
Correct LibriSpeech loader
- Parses *.trans.txt files properly
- Returns real (audio, transcript) pairs
"""

import os
import tarfile
import urllib.request
import glob
from config import *

LIBRI_URL = "https://www.openslr.org/resources/12/test-clean.tar.gz"

def prepare_dataset():
    os.makedirs(DATA_DIR, exist_ok=True)

    tar_path = os.path.join(DATA_DIR, "test-clean.tar.gz")
    extract_root = os.path.join(DATA_DIR, "LibriSpeech", "test-clean")

    # ---------------------------
    # Download
    # ---------------------------
    if not os.path.exists(tar_path):
        print("Downloading LibriSpeech test-clean...")
        urllib.request.urlretrieve(LIBRI_URL, tar_path)

    # ---------------------------
    # Extract
    # ---------------------------
    if not os.path.exists(extract_root):
        print("Extracting dataset...")
        with tarfile.open(tar_path) as tar:
            tar.extractall(DATA_DIR)

    # ---------------------------
    # Build transcript index
    # ---------------------------
    transcript_map = {}

    trans_files = glob.glob(
        os.path.join(extract_root, "**/*.trans.txt"),
        recursive=True
    )

    for tf in trans_files:
        with open(tf, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(" ", 1)
                if len(parts) == 2:
                    utt_id, text = parts
                    transcript_map[utt_id] = text.lower()

    # ---------------------------
    # Match audio with transcript
    # ---------------------------
    audio_files = glob.glob(
        os.path.join(extract_root, "**/*.flac"),
        recursive=True
    )

    samples = []
    for wav_path in audio_files:
        utt_id = os.path.basename(wav_path).replace(".flac", "")
        if utt_id in transcript_map:
            samples.append((wav_path, transcript_map[utt_id]))
        if len(samples) >= NUM_SAMPLES:
            break

    assert len(samples) > 0, "No valid audio-text pairs found"
    return samples
