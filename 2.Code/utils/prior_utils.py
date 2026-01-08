import numpy as np

EPS = 1e-8

def build_token_prior(tokenizer, hints, vocab_size):
    """
    Implements Eq.(1) from the paper:
    p_hint(v) ∝ Σ c_i · S(v, w_i)
    """
    p_hint = np.full(vocab_size, EPS, dtype=np.float32)

    for h in hints:
        tokens = tokenizer.encode(" " + h["word"])
        for t in tokens:
            p_hint[t] += h["confidence"]

    p_hint /= p_hint.sum()
    return p_hint
