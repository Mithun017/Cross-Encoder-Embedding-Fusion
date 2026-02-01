import json
import os
from dotenv import load_dotenv
from deepgram import DeepgramClient
from utils.hint_utils import extract_deepgram_hints

# Get the directory where this script is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load .env from the script directory
load_dotenv(os.path.join(BASE_DIR, ".env"))

AUDIO_PATH = os.path.join(BASE_DIR, "Test_sample_audio", "sample_4.wav")
OUTPUT_PATH = os.path.join(BASE_DIR, "data", "deepgram_hints.json")
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")

def run_deepgram(audio_path=AUDIO_PATH):
    if not DEEPGRAM_API_KEY:
        raise ValueError("DEEPGRAM_API_KEY not found in .env file")
        
    dg = DeepgramClient(api_key=DEEPGRAM_API_KEY)  # uses DEEPGRAM_API_KEY from env

    # ✅ READ FILE AS BYTES (IMPORTANT FIX)
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()

    # Pass bytes directly as keyword arg 'request'
    response = dg.listen.v1.media.transcribe_file(
        request=audio_bytes, 
        model="nova-2", 
        smart_format=True, 
        punctuate=True, 
        utterances=True
    )

    response_dict = response.model_dump()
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
