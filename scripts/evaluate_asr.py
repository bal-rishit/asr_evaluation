import json
from pathlib import Path
from jiwer import wer
import itertools
import statistics

TRANSCRIPT_DIR = Path("results/transcripts_normalized")

ASR_FILES = {
    "faster_whisper": "faster_whisper.json",
    "deepgram": "deepgram.json",
    "google": "google.json",
    "assemblyai": "assemblyai.json"
}

def load_asr_outputs():
    data = {}
    for asr, filename in ASR_FILES.items():
        with open(TRANSCRIPT_DIR / filename, encoding="utf-8") as f:
            data[asr] = {item["file"]: item for item in json.load(f)}
    return data

def compute_pairwise_wer(asr_data):
    pairs = list(itertools.combinations(asr_data.keys(), 2))
    results = {}

    for asr1, asr2 in pairs:
        wers = []

        for file in asr_data[asr1]:
            t1 = asr_data[asr1][file]["text"]
            t2 = asr_data[asr2][file]["text"]

            if t1 and t2:
                wers.append(wer(t1, t2))

        results[(asr1, asr2)] = {
            "mean_wer": round(statistics.mean(wers), 3),
            "samples": len(wers)
        }

    return results

def compute_empty_rate(asr_data):
    rates = {}

    for asr, files in asr_data.items():
        total = len(files)
        empty = sum(1 for f in files.values() if not f["text"])
        rates[asr] = {
            "empty_rate": round(empty / total, 3),
            "empty_samples": empty
        }

    return rates

def compute_latency(asr_data):
    latency_stats = {}

    for asr, files in asr_data.items():
        latencies = [f["latency_sec"] for f in files.values()]
        latency_stats[asr] = {
            "mean_latency": round(statistics.mean(latencies), 3),
            "p95_latency": round(statistics.quantiles(latencies, n=20)[18], 3)
        }

    return latency_stats

def main():
    asr_data = load_asr_outputs()

    pairwise = compute_pairwise_wer(asr_data)
    empty_rates = compute_empty_rate(asr_data)
    latency = compute_latency(asr_data)

    print("\n=== Pairwise Cross-ASR WER ===")
    for k, v in pairwise.items():
        print(f"{k}: {v}")

    print("\n=== Empty Transcription Rate ===")
    for k, v in empty_rates.items():
        print(f"{k}: {v}")

    print("\n=== Latency Stats ===")
    for k, v in latency.items():
        print(f"{k}: {v}")

if __name__ == "__main__":
    main()
