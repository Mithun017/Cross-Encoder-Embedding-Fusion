# predict.py
import argparse
import torch
import soundfile as sf
import whisper
from deepgram_stream import DeepgramStreamer
from ceef_model import CEEFModel
from config import *

def predict(audio_path):
    print(f"Loading model on {DEVICE}...")
    model = CEEFModel()
    dg = DeepgramStreamer()
    
    print(f"Processing: {audio_path}")
    
    # Load audio
    try:
        wav_np, sr = sf.read(audio_path)
    except Exception as e:
        print(f"Error reading audio file: {e}")
        return

    # Convert to mono
    if wav_np.ndim > 1:
        wav_np = wav_np.mean(axis=1)

    # Resample
    wav = torch.from_numpy(wav_np).float()
    if sr != SAMPLE_RATE:
        print(f"Resampling from {sr}Hz to {SAMPLE_RATE}Hz...")
        wav = torch.from_numpy(
            whisper.audio.resample(wav.numpy(), sr, SAMPLE_RATE)
        )
    
    wav = wav.to(DEVICE)
    
    # Whisper Preprocessing
    wav_fixed = whisper.pad_or_trim(wav)
    mel = whisper.log_mel_spectrogram(wav_fixed)
    mel = mel.unsqueeze(0).to(DEVICE)

    # Deepgram Hints
    print("Fetching Deepgram hints...")
    try:
        hints = dg.transcribe(wav)
        print(f"Found {len(hints)} word hints.")
    except Exception as e:
        print(f"Deepgram error: {e}")
        return

    # CEEF Inference
    print("Running CEEF fusion...")
    h_emb, h_time = dg.build_embeddings(hints)
    enc = model.encode(mel, h_emb, h_time)
    hyp = model.decode(enc, hints)
    
    print("\n" + "="*40)
    print("PREDICTION:")
    print(hyp)
    print("="*40 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run CEEF inference on an audio file")
    parser.add_argument("audio_path", type=str, help="Path to the audio file (.wav, .flac, .mp3)")
    args = parser.parse_args()
    
    predict(args.audio_path)
