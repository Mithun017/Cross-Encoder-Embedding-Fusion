# deepgram_stream.py
"""
Deepgram integration using OFFICIAL v5 Python SDK
Stable, documented, paper-aligned
"""

import os
import io
import numpy as np
import torch
import soundfile as sf

from deepgram import DeepgramClient
from config import *

class DeepgramHint:
    def __init__(self, word: str, start: float, end: float, confidence: float):
        self.word = word.lower()
        self.start = float(start)
        self.end = float(end)
        self.confidence = float(confidence)

    def center(self):
        return (self.start + self.end) / 2.0

    def duration(self):
        return self.end - self.start


class DeepgramStreamer:
    def __init__(self):
        # Explicit API key (v5 requirement)
        self.client = DeepgramClient(api_key=DEEPGRAM_API_KEY)

    def transcribe(self, wav_tensor: torch.Tensor):
        """
        wav_tensor: torch.Tensor (1D, float32, 16kHz)
        Returns: list[DeepgramHint]
        """

        # ---- Write to in-memory WAV buffer
        buffer = io.BytesIO()
        sf.write(buffer, wav_tensor.cpu().numpy(), SAMPLE_RATE, format='WAV')
        buffer.seek(0)

        # ---- Official v5 API call
        response = self.client.listen.v1.media.transcribe_file(
            request=buffer.read(),
            model="nova-3",
            smart_format=True,
            punctuate=True,
            utterances=False,
        )

        # ---- Parse response
        hints = []

        # ---- Parse response (v5 SDK object)
            # ---- Parse response (Pydantic-safe)
        if hasattr(response, "model_dump"):      # Pydantic v2
            response_dict = response.model_dump()
        else:                                     # Pydantic v1
            response_dict = response.dict()

        results = response_dict.get("results", {})
        channels = results.get("channels", [])

        hints = []
        for ch in channels:
            for alt in ch.get("alternatives", []):
                for w in alt.get("words", []):
                    hints.append(
                        DeepgramHint(
                            word=w["word"],
                            start=w["start"],
                            end=w["end"],
                            confidence=w.get("confidence", 1.0),
                        )
                    )

        if not hints:
            # Fallback if no words found (e.g. silence)
            # Return empty list instead of crashing, or raise warning
            print("Warning: Deepgram returned no word-level data")
            return []

        return hints


    def build_embeddings(self, hints):
        embeds, times = [], []

        for h in hints:
            vec = np.array(
                [h.center(), h.duration(), h.confidence],
                dtype=np.float32,
            )

            padded = np.zeros(WHISPER_DIM, dtype=np.float32)
            padded[: len(vec)] = vec

            embeds.append(padded)
            times.append(h.center())
        
        if not embeds:
             # Handle empty hints case
            dummy_embed = np.zeros((1, WHISPER_DIM), dtype=np.float32)
            dummy_time = np.zeros((1,), dtype=np.float32)
            return (
                torch.from_numpy(dummy_embed).to(DEVICE),
                torch.from_numpy(dummy_time).to(DEVICE),
            )

        embeds = np.array(embeds, dtype=np.float32)
        times = np.array(times, dtype=np.float32)

        return (
            torch.from_numpy(embeds).to(DEVICE),
            torch.from_numpy(times).to(DEVICE),
        )
