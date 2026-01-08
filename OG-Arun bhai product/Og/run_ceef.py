# run_ceef.py
import whisper
import torchaudio
from dataset_loader import prepare_dataset
from deepgram_stream import DeepgramStreamer
from ceef_model import CEEFModel
from config import *
import soundfile as sf
import torch


def main():
    samples = prepare_dataset()
    model = CEEFModel()
    dg = DeepgramStreamer()

    print("\n=== CEEF DEMO (REAL DATA + DEEPGRAM) ===\n")

    for i, (audio_path, ref) in enumerate(samples):
        print(f"\nSample {i+1}")
        # Load audio safely (NO torchaudio)
        wav_np, sr = sf.read(audio_path)   # wav_np: numpy array

        # Convert to mono if needed
        if wav_np.ndim > 1:
            wav_np = wav_np.mean(axis=1)

        # Convert to torch tensor
        wav = torch.from_numpy(wav_np).float()

        # Resample if needed
        if sr != SAMPLE_RATE:
            wav = torch.from_numpy(
                whisper.audio.resample(wav.numpy(), sr, SAMPLE_RATE)
            )

        wav = wav.to(DEVICE)

        


        # Whisper requires fixed-length audio
        wav_fixed = whisper.pad_or_trim(wav)

        mel = whisper.log_mel_spectrogram(wav_fixed)
        mel = mel.unsqueeze(0).to(DEVICE)   # (1, 80, 3000)


        hints = dg.transcribe(wav)

        h_emb, h_time = dg.build_embeddings(hints)

        enc = model.encode(mel, h_emb, h_time)
        hyp = model.decode(enc, hints)

        print("REF :", ref)
        print("HYP :", hyp)

if __name__ == "__main__":
    main()
