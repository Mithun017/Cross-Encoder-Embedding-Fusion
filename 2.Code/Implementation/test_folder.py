import os
import glob
from deepgram_hint import run_deepgram
from main_ceef import run_ceef_x

# Get the directory where this script is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
AUDIO_DIR = os.path.join(BASE_DIR, "Test_sample_audio")

def test_all_samples():
    # Find all wav files
    wav_files = glob.glob(os.path.join(AUDIO_DIR, "*.wav"))
    
    if not wav_files:
        print(f"No WAV files found in {AUDIO_DIR}")
        return

    print(f"Found {len(wav_files)} samples. Starting test...\n")

    for i, audio_path in enumerate(wav_files):
        print(f"--- Processing Sample {i+1}/{len(wav_files)}: {os.path.basename(audio_path)} ---")
        
        try:
            # 1. Get hints dynamically from Deepgram
            print("Fetching hints from Deepgram...")
            hints = run_deepgram(audio_path)
            
            # 2. Run CEEF fusion and decoding
            print("Running CEEF Model...")
            decoded_text = run_ceef_x(audio_path, hints)
            
            print(f"RESULT: {decoded_text}\n")
            
        except Exception as e:
            import traceback
            print(f"ERROR processing {audio_path}: {e}")
            print(traceback.format_exc())
            print("\n")

if __name__ == "__main__":
    test_all_samples()
