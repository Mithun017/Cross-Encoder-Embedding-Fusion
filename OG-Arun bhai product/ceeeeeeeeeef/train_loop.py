import torch
import whisper
from losses import total_loss
from main_ceef import run_ceef_x
from lora.lora_utils import apply_lora_to_decoder

AUDIO_PATH = "audio.wav"
EPOCHS = 10
LR = 5e-5


def train_ceef():
    model = whisper.load_model("base")

    # 🔒 Freeze Whisper
    for p in model.parameters():
        p.requires_grad = False

    # 🔓 Enable LoRA
    apply_lora_to_decoder(model)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR
    )

    for epoch in range(EPOCHS):
        optimizer.zero_grad()

        fused_encoder = run_ceef_x(AUDIO_PATH)
        fused_encoder = fused_encoder.unsqueeze(0)

        tokenizer = whisper.tokenizer.get_tokenizer(
            model.is_multilingual,
            task="transcribe",
            language="en"
        )

        tokens = torch.tensor([[tokenizer.sot]])

        logits = model.decoder(tokens, fused_encoder)

        # Dummy targets (replace with real transcripts later)
        targets = tokens.clone()

        # Placeholder priors (from Deepgram)
        hint_priors = torch.softmax(logits.detach(), dim=-1)

        # Placeholder attention weights
        attn_weights = torch.softmax(logits, dim=-1)
        time_bias = attn_weights.detach()

        loss = total_loss(
            logits,
            targets,
            hint_priors,
            attn_weights,
            time_bias
        )

        loss.backward()
        optimizer.step()

        print(f"Epoch {epoch+1} | Loss: {loss.item():.4f}")


if __name__ == "__main__":
    train_ceef()
