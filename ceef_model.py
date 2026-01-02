# ceef_model.py
import torch
import torch.nn as nn
import whisper
import whisper.tokenizer as whisper_tokenizer
from config import *


# ---- Whisper tokenizer (official way)
TOKENIZER = whisper_tokenizer.get_tokenizer(
    multilingual=True,
    language="en",
    task="transcribe"
)
NOSPEECH_TOKEN = TOKENIZER.special_tokens["<|nospeech|>"]

class GaussianBias(nn.Module):
    def forward(self, t_enc, t_hint):
        diff = t_enc.unsqueeze(1) - t_hint.unsqueeze(0)
        return - (diff ** 2) / (2 * GAUSSIAN_SIGMA ** 2)


class FusionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            WHISPER_DIM, 8, batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.Linear(WHISPER_DIM, WHISPER_DIM * 4),
            nn.ReLU(),
            nn.Linear(WHISPER_DIM * 4, WHISPER_DIM),
        )
        self.bias = GaussianBias()

    def forward(self, E, H, tE, tH):
        B = self.bias(tE, tH)
        out, _ = self.attn(E, H, H, attn_mask=B)
        return self.ffn(E + out)


class LogitSteering:
    def __init__(self, tokenizer, vocab_size):
        self.tokenizer = tokenizer
        self.vocab_size = vocab_size

    def prior(self, hints):
        p = torch.zeros(self.vocab_size, device=DEVICE)

        for h in hints:
            try:
                tokens = self.tokenizer.encode(" " + h.word)
            except Exception:
                continue

            for t in tokens:
                if 0 <= t < self.vocab_size:
                    p[t] += h.confidence

        if p.sum() > 0:
            p = p / (p.sum() + EPS)

        return p

    def apply(self, logits, prior):
        return logits + STEERING_LAMBDA * torch.log(prior + EPS)


class CEEFModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.whisper = whisper.load_model(WHISPER_MODEL).to(DEVICE)

        vocab_size = self.whisper.decoder.token_embedding.weight.shape[0]
        self.steering = LogitSteering(TOKENIZER, vocab_size)

        self.fusion = FusionBlock()

    def encode(self, mel, hint_emb, hint_time):
        enc = self.whisper.encoder(mel)

        tE = torch.linspace(
            0,
            mel.shape[-1] / SAMPLE_RATE,
            enc.shape[1],
            device=DEVICE,
        )

        return self.fusion(enc, hint_emb.unsqueeze(0), tE, hint_time)

    def decode(self, enc, hints):
        tokens = torch.tensor([[TOKENIZER.sot]], device=DEVICE)
        prior = self.steering.prior(hints)

        out = []

        for _ in range(MAX_DECODE_TOKENS):
            logits = self.whisper.decoder(tokens, enc)[:, -1]

            # ---- suppress <|nospeech|>
            logits[:, NOSPEECH_TOKEN] = -float("inf")

            # ---- apply CEEF steering
            logits = self.steering.apply(logits, prior)

            nxt = torch.argmax(logits, dim=-1)

            if nxt.item() == TOKENIZER.eot:
                break

            tokens = torch.cat([tokens, nxt.unsqueeze(0)], dim=1)
            out.append(nxt.item())

        # ---- fallback if empty
        if len(out) == 0:
            result = self.whisper.decode(
                enc,
                whisper.DecodingOptions(
                    language="en",
                    without_timestamps=True,
                    suppress_tokens=[NOSPEECH_TOKEN],
                    fp16=(DEVICE == "cuda"),
                ),
            )
            return result.text

        return TOKENIZER.decode(out)

