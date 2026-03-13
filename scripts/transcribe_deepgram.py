from pathlib import Path
import time
import json
import os

from deepgram import DeepgramClient
from dotenv import load_dotenv

load_dotenv()

AUDIO_DIR = Path("data/sampled_audio")
OUTPUT_DIR = Path("results/transcripts")

def main():
    api_key = os.getenv("DEEPGRAM_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPGRAM_API_KEY not found in environment")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dg = DeepgramClient(api_key=api_key)

    audio_files = list(AUDIO_DIR.glob("*"))
    print(f"Found {len(audio_files)} audio files.")

    results = []

    for audio_path in audio_files:
        with open(audio_path, "rb") as audio:
            payload = {"buffer": audio.read()}

        start_time = time.time()
        response = dg.listen.v1.media.transcribe_file(
            request=payload["buffer"],
            model="nova-2",
            language="hi",
            smart_format=True
        )
        latency = time.time() - start_time

        transcript = (
            response.results.channels[0].alternatives[0].transcript
        )

        language = None
        try:
            language = response.results.channels[0].detected_language
        except AttributeError:
            pass


        results.append({
            "file": audio_path.name,
            "text": transcript.strip(),
            "language": language,
            "latency_sec": round(latency, 3),
            
        })

        print(f"Transcribed {audio_path.name} | {latency:.2f}s")

    output_file = OUTPUT_DIR / "deepgram.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nSaved Deepgram results to {output_file}")

if __name__ == "__main__":
    main()
