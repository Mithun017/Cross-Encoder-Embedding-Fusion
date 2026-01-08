import json
from deepgram import DeepgramClient, PrerecordedOptions
from utils.hint_utils import extract_deepgram_hints

AUDIO_PATH = "audio.wav"
OUTPUT_PATH = "data/deepgram_hints.json"
DEEPGRAM_API_KEY =  "117aba7fc5f82e46ddfb462824b68964b7726f5e"

def run_deepgram(audio_path=AUDIO_PATH):
    dg = DeepgramClient(DEEPGRAM_API_KEY)  # uses DEEPGRAM_API_KEY from env

    # ✅ READ FILE AS BYTES (IMPORTANT FIX)
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()

    source = {
        "buffer": audio_bytes,
        "mimetype": "audio/wav"
    }

    options = PrerecordedOptions(
        model="nova-2",
        smart_format=True,
        punctuate=True,
        utterances=True
    )

    response = dg.listen.prerecorded.v("1").transcribe_file(source, options)

    response_dict = response.to_dict()  # 🔑 CRITICAL FIX
    hints = extract_deepgram_hints(response_dict)


    # Save for reproducibility
    with open(OUTPUT_PATH, "w") as f:
        json.dump(hints, f, indent=2)

    print("\n=== DEEPGRAM HINTS (FIRST 10) ===")
    for h in hints[:10]:
        print(h)

    print(f"\nSaved {len(hints)} hints to {OUTPUT_PATH}")

    return hints


if __name__ == "__main__":
    run_deepgram()
