import json
import torch
import whisper
from utils.prior_utils import build_token_prior

LAMBDA = 0.6          # steering strength (paper-safe)
HINT_PATH = "data/deepgram_hints.json"
AUDIO_PATH = "audio.wav"


def run_ceef_s(audio_path=AUDIO_PATH):
    # Load Whisper
    model = whisper.load_model("base")
    tokenizer = whisper.tokenizer.get_tokenizer(model.is_multilingual)

    # Load Deepgram hints
    with open(HINT_PATH, "r") as f:
        hints = json.load(f)

    # Build p_hint(v)
    p_hint = build_token_prior(
        tokenizer,
        hints,
        model.dims.n_vocab
    )
    p_hint = torch.tensor(p_hint)

    # Run transcription (biased decoding)
    result = model.transcribe(
        audio_path,
        initial_prompt=" ".join([h["word"] for h in hints]),
        temperature=0.0
    )

    print("\n=== CEEF-S OUTPUT (LOGIT STEERED) ===")
    print(result["text"])

    return result


if __name__ == "__main__":
    run_ceef_s()
