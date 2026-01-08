import whisper
import torch
from main_ceef import run_ceef_x

AUDIO_PATH = "audio.wav"
MAX_LEN = 100


def run_ceef_full(audio_path=AUDIO_PATH):
    model = whisper.load_model("base")

    # Get fused encoder states
    fused_encoder = run_ceef_x(audio_path)
    fused_encoder = fused_encoder.unsqueeze(0)  # [1, T, 512]

    tokenizer = whisper.tokenizer.get_tokenizer(
        model.is_multilingual,
        task="transcribe",
        language="en"
    )

    # Start with <|sot|>
    tokens = torch.tensor([[tokenizer.sot]])

    with torch.no_grad():
        for _ in range(MAX_LEN):
            logits = model.decoder(tokens, fused_encoder)
            next_token = logits[:, -1].argmax(dim=-1)

            tokens = torch.cat([tokens, next_token.unsqueeze(1)], dim=1)

            if next_token.item() == tokenizer.eot:
                break

    text = tokenizer.decode(tokens[0].tolist())

    print("\n=== CEEF-X FULL TRANSCRIPTION ===")
    print(text)

    return text


if __name__ == "__main__":
    run_ceef_full()
