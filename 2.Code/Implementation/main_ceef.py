import json
import torch
import whisper
import soundfile as sf
import numpy as np
import os

from utils.hints_embedding import HintEmbeddingProjector

from utils.time_bias import gaussian_time_bias

# Get the directory where this script is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Default to a sample file that exists
AUDIO_PATH = os.path.join(BASE_DIR, "Test_sample_audio", "sample_4.wav")
HINT_PATH = os.path.join(BASE_DIR, "data", "deepgram_hints.json")
SAMPLE_RATE = 16000


def run_ceef_x(audio_path=AUDIO_PATH, hints=None):
    # Load Whisper
    model = whisper.load_model("base")
    encoder = model.encoder
    tokenizer = whisper.tokenizer.get_tokenizer(model.is_multilingual)

    # Load Deepgram hints if not provided
    if hints is None:
        with open(HINT_PATH, "r") as f:
            hints = json.load(f)

    # Encode audio
    # === CUSTOM AUDIO LOADING (No FFmpeg required) ===
    # 1. Load with soundfile
    wav_np, sr = sf.read(audio_path)
    
    # 2. Convert to torch tensor
    wav_tensor = torch.from_numpy(wav_np).float()
    
    # 3. Handle stereo (mix to mono)
    if wav_tensor.ndim > 1:
        wav_tensor = wav_tensor.mean(dim=1)
        
    # 4. Resample to 16000 Hz if needed
    if sr != SAMPLE_RATE:
        # Interpolate expects [Batch, Channels, Time]
        wav_tensor = wav_tensor.view(1, 1, -1)
        new_length = int(wav_tensor.shape[-1] * SAMPLE_RATE / sr)
        wav_tensor = torch.nn.functional.interpolate(
            wav_tensor, size=new_length, mode='linear', align_corners=False
        )
        wav_tensor = wav_tensor.view(-1)
        
    audio = whisper.pad_or_trim(wav_tensor)

    mel = whisper.log_mel_spectrogram(audio).unsqueeze(0).to(model.device)

    with torch.no_grad():
        encoder_out = encoder(mel)   # [1, 1500, 512] (Whisper-base)


    T = encoder_out.shape[1]
    frame_times = torch.linspace(0, 8.0, T, device=model.device)  # approx duration

    tokenizer = whisper.tokenizer.get_tokenizer(
        model.is_multilingual,
        task="transcribe",
        language="en"
    )

    projector = HintEmbeddingProjector(embed_dim=encoder_out.shape[-1]).to(model.device)

    hint_embeds = projector(hints, model, tokenizer)  # [K, 512]

    hint_times = torch.tensor(
        [(h["start"] + h["end"]) / 2 for h in hints],
        device=model.device
    )

    # Time bias
    B = gaussian_time_bias(frame_times, hint_times)

    # Cross-attention (simplified single-head)
    Q = encoder_out.squeeze(0)            # [T, D]
    K = hint_embeds                        # [K, D]
    V = hint_embeds

    attn_scores = (Q @ K.T) / (Q.shape[-1] ** 0.5)
    attn_scores += B

    attn_weights = torch.softmax(attn_scores, dim=-1)
    fused = attn_weights @ V               # [T, D]

    # Residual fusion (Eq.8)
    fused_encoder = encoder_out.squeeze(0) + fused
    
    # === DECODING ===
    print("\n=== CEEF-X FUSION SUCCESS ===")
    print("Fused encoder shape:", fused_encoder.shape)
    
    # Constants for decoding
    STEERING_LAMBDA = 0.6
    EPS = 1e-8
    MAX_DECODE_TOKENS = 448
    
    class LogitSteering:
        def __init__(self, tokenizer, vocab_size):
            self.tokenizer = tokenizer
            self.vocab_size = vocab_size

        def prior(self, hints):
            p = torch.zeros(self.vocab_size, device=model.device)

            for h in hints:
                try:
                    # h is a dict in this version
                    tokens = self.tokenizer.encode(" " + h["word"])
                except Exception:
                    continue

                for t in tokens:
                    if 0 <= t < self.vocab_size:
                        p[t] += h["confidence"]

            if p.sum() > 0:
                p = p / (p.sum() + EPS)

            return p

        def apply(self, logits, prior):
            return logits + STEERING_LAMBDA * torch.log(prior + EPS)

    # Initialize Steering
    steering = LogitSteering(tokenizer, model.dims.n_vocab)
    prior = steering.prior(hints)
    
    # Decoding Loop
    # Use the full SOT sequence (SOT, EN, TRANSCRIBE, NOTIMESTAMPS)
    # Note: Whisper tokenizer has sot_sequence but we need to check if it includes notimestamps
    # For simplicity, we use the standard English transcription sequence
    sot_sequence = tokenizer.sot_sequence_including_notimestamps
    tokens = torch.tensor([list(sot_sequence)], device=model.device)
    
    out = []
    
    print("Decoding...")
    for _ in range(MAX_DECODE_TOKENS):
        if tokens.shape[1] >= model.dims.n_text_ctx:
            break
            
        # Forward pass through decoder
        # decoder expects (tokens, audio_features)
        # We pass our fused_encoder as audio_features. 
        # fused_encoder is [T, D]. Decoder expects [1, T, D] usually? 
        # Let's check whisper source. model.decoder(tokens, audio_features)
        # tokens: [Batch, Len], audio_features: [Batch, T, D]
        
        logits = model.decoder(tokens, fused_encoder.unsqueeze(0))[:, -1]

        # ---- suppress <|nospeech|>
        # NOSPEECH is usually at a specific index. 
        # tokenizer.no_speech is the token ID
        logits[:, tokenizer.no_speech] = -float("inf")

        # ---- apply CEEF steering
        logits = steering.apply(logits, prior)

        nxt = torch.argmax(logits, dim=-1)

        if nxt.item() == tokenizer.eot:
            break

        tokens = torch.cat([tokens, nxt.unsqueeze(0)], dim=1)
        out.append(nxt.item())
        
    decoded_text = tokenizer.decode(out)
    print("\n=== FINAL DECODED TEXT ===")
    print(decoded_text)
    print("==========================\n")

    return decoded_text


if __name__ == "__main__":
    run_ceef_x()
