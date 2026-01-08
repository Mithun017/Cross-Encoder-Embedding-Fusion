import json
import torch
import whisper

from utils.hints_embedding import HintEmbeddingProjector

from utils.time_bias import gaussian_time_bias

AUDIO_PATH = "audio.wav"
HINT_PATH = "data/deepgram_hints.json"


def run_ceef_x(audio_path=AUDIO_PATH):
    # Load Whisper
    model = whisper.load_model("base")
    encoder = model.encoder
    tokenizer = whisper.tokenizer.get_tokenizer(model.is_multilingual)

    # Load Deepgram hints
    with open(HINT_PATH, "r") as f:
        hints = json.load(f)

    # Encode audio
    # Load & preprocess audio exactly like Whisper
    audio = whisper.load_audio(audio_path)
    audio = whisper.pad_or_trim(audio)

    mel = whisper.log_mel_spectrogram(audio).unsqueeze(0)

    with torch.no_grad():
        encoder_out = encoder(mel)   # [1, 1500, 512] (Whisper-base)


    T = encoder_out.shape[1]
    frame_times = torch.linspace(0, 8.0, T)  # approx duration


    tokenizer = whisper.tokenizer.get_tokenizer(
        model.is_multilingual,
        task="transcribe",
        language="en"
    )


    projector = HintEmbeddingProjector(embed_dim=encoder_out.shape[-1])

    hint_embeds = projector(hints, model, tokenizer)  # [K, 512]

    hint_times = torch.tensor(
        [(h["start"] + h["end"]) / 2 for h in hints]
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

    print("\n=== CEEF-X FUSION SUCCESS ===")
    print("Fused encoder shape:", fused_encoder.shape)

    return fused_encoder


if __name__ == "__main__":
    run_ceef_x()
