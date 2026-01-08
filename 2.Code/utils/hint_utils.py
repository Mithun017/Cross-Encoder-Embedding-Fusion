def extract_deepgram_hints(response):
    hints = []

    results = response.get("results", {})
    utterances = results.get("utterances", [])

    for utt in utterances:
        for w in utt.get("words", []):
            hints.append({
                "word": w["word"].lower(),
                "start": float(w["start"]),
                "end": float(w["end"]),
                "confidence": float(w.get("confidence", 0.0))
            })

    return hints
