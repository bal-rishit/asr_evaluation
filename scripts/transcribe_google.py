from google.cloud import speech
from pathlib import Path
import time
import json
import os
from dotenv import load_dotenv

load_dotenv()

AUDIO_DIR = Path("data/sampled_audio")
OUTPUT_DIR = Path("results/transcripts")

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    client = speech.SpeechClient()

    audio_files = list(AUDIO_DIR.glob("*.wav"))
    print(f"Found {len(audio_files)} audio files.")

    results = []

    for audio_path in audio_files:
        with open(audio_path, "rb") as f:
            audio_bytes = f.read()

        audio = speech.RecognitionAudio(content=audio_bytes)

        config = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=16000,
            language_code="hi-IN",
            alternative_language_codes=["en-IN"],
            enable_automatic_punctuation=True
        )

        start_time = time.time()
        response = client.recognize(config=config, audio=audio)
        latency = time.time() - start_time

        transcript = ""
        if response.results:
            transcript = response.results[0].alternatives[0].transcript

        results.append({
            "file": audio_path.name,
            "text": transcript.strip(),
            "latency_sec": round(latency, 3)
        })

        print(f"Transcribed {audio_path.name} | {latency:.2f}s")

    output_file = OUTPUT_DIR / "google.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nSaved Google results to {output_file}")

if __name__ == "__main__":
    main()
