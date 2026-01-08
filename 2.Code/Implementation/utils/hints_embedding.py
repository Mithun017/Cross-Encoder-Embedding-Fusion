import torch
import torch.nn as nn


class HintEmbeddingProjector(nn.Module):
    """
    Implements Eq.(4):
    h_i = W [ Emb(w_i) || φ_time || c_i ]
    """

    def __init__(self, embed_dim=512):
        super().__init__()
        self.proj = nn.Linear(embed_dim + 3, embed_dim)

    def forward(self, hints, model, tokenizer):
        token_embedding = model.decoder.token_embedding.weight
        vectors = []

        for h in hints:
            # Token embedding
            tokens = tokenizer.encode(" " + h["word"])
            token_vec = token_embedding[tokens].mean(dim=0)

            # Time features
            mid = (h["start"] + h["end"]) / 2.0
            dur = h["end"] - h["start"]
            time_feat = torch.tensor([mid, dur], dtype=torch.float32, device=token_vec.device)

            # Confidence
            conf = torch.tensor([h["confidence"]], dtype=torch.float32, device=token_vec.device)

            raw = torch.cat([token_vec, time_feat, conf], dim=0)
            vectors.append(raw)

        stacked = torch.stack(vectors)        # [K, 515]
        projected = self.proj(stacked)        # [K, 512]

        return projected
