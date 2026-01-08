import whisper

def run_whisper(audio_path="audio.wav"):
    model = whisper.load_model("base")
    result = model.transcribe(audio_path, word_timestamps=True)

    print("\n=== BASELINE WHISPER OUTPUT ===")
    print(result["text"])

    return result

if __name__ == "__main__":
    run_whisper()
