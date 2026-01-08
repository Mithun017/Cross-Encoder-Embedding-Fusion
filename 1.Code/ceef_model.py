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
    def forward(self, t_enc, t_hint, confidence=None):
        # t_enc: (L_enc,)
        # t_hint: (L_hint,)
        # confidence: (L_hint,) or None
        
        diff = t_enc.unsqueeze(1) - t_hint.unsqueeze(0) # (L_enc, L_hint)
        
        sigma = GAUSSIAN_SIGMA
        if USE_DYNAMIC_SIGMA and confidence is not None:
            # Scale sigma inversely with confidence
            # High confidence (1.0) -> sigma = GAUSSIAN_SIGMA
            # Low confidence (0.5) -> sigma = GAUSSIAN_SIGMA * 2
            # We use a safe division
            scale = 1.0 / (confidence.unsqueeze(0) + 0.1) # (1, L_hint)
            sigma = sigma * scale
            
            # Calculate Gaussian with dynamic sigma per hint
            # (diff^2) / (2 * sigma^2)
            return - (diff ** 2) / (2 * sigma ** 2)
        else:
            return - (diff ** 2) / (2 * sigma ** 2)


class HintProjector(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(HINT_INPUT_DIM, WHISPER_DIM // 2),
            nn.ReLU(),
            nn.Linear(WHISPER_DIM // 2, WHISPER_DIM),
            nn.LayerNorm(WHISPER_DIM)
        )
        
    def forward(self, x):
        return self.mlp(x)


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
        
        self.projector = HintProjector()
        
        if USE_ADAPTIVE_GATING:
            self.gate = nn.Sequential(
                nn.Linear(WHISPER_DIM * 2, WHISPER_DIM),
                nn.Sigmoid()
            )
            # Initialize gate to output values near 0 (ignore fusion initially)
            nn.init.constant_(self.gate[0].bias, -5.0)
            nn.init.normal_(self.gate[0].weight, std=0.01)

        # Zero-Init the final projection of FFN to start with identity behavior (Residual connection)
        # The FFN is: Linear -> ReLU -> Linear
        # We zero out the last Linear layer
        nn.init.zeros_(self.ffn[2].weight)
        nn.init.zeros_(self.ffn[2].bias)

    def forward(self, E, H, tE, tH):
        # E: (1, L_enc, D)
        # H: (N_hints, D) - currently padded, but we want raw features if possible
        # Actually H comes from dg.build_embeddings which returns (N, D) padded
        # We extract the first 3 dims for the projector
        
        # Extract raw features: [center, duration, confidence]
        h_raw = H[:, :HINT_INPUT_DIM] # (N_hints, 3)
        
        # Project to embedding space
        H_proj = self.projector(h_raw).unsqueeze(0) # (1, N_hints, D)
        
        # Extract confidence for dynamic sigma (3rd dim is confidence)
        confidence = h_raw[:, 2] # (N_hints,)
        
        # Calculate bias
        B = self.bias(tE, tH, confidence) # (L_enc, N_hints)
        
        # Attention
        # query=E, key=H_proj, value=H_proj
        out, _ = self.attn(E, H_proj, H_proj, attn_mask=B)
        
        # Fusion
        if USE_ADAPTIVE_GATING:
            # Gating mechanism
            # Concatenate original E and attention output
            combined = torch.cat([E, out], dim=-1)
            g = self.gate(combined)
            fused = E + g * out
        else:
            fused = E + out
            
        return self.ffn(fused)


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

        return self.fusion(enc, hint_emb, tE, hint_time)

    def decode(self, enc, hints):
        # Use the full SOT sequence (SOT, EN, TRANSCRIBE, NOTIMESTAMPS)
        start_tokens = list(TOKENIZER.sot_sequence_including_notimestamps)
        tokens = torch.tensor([start_tokens], device=DEVICE)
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
