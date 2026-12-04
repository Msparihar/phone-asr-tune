"""Per-utterance latency, one clip at a time, as a live call would see it.

Compares the stock model, the tuned model with the adapter merged into the
weights, and the tuned model with the adapter kept separate. Merging should
make the tuned model cost the same as stock.

Usage: mlpy latency.py --adapter runs/lora [--clips 60]
"""

import argparse
import json
import time

import numpy as np
import torch

from common import DEVICE, ROOT, condition, load_model, load_split, transcribe


def sync():
    if DEVICE == "mps":
        torch.mps.synchronize()


def bench(processor, model, data):
    for w, _ in data[:3]:
        transcribe(processor, model, [w])
    times, audio = [], []
    for w, _ in data:
        sync()
        t = time.perf_counter()
        transcribe(processor, model, [w])
        sync()
        times.append((time.perf_counter() - t) * 1000)
        audio.append(len(w) / 16_000)
    ms = np.array(times)
    return {"median_ms": round(float(np.median(ms)), 1), "p90_ms": round(float(np.percentile(ms, 90)), 1),
            "rtf": round(float(ms.sum() / 1000 / sum(audio)), 3), "clips": len(ms)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--clips", type=int, default=60)
    args = ap.parse_args()

    data = [(condition(w, "phone"), m) for w, m in load_split("test")[: args.clips]]
    results = {"device": DEVICE}
    for name, adapter, merge in (("stock", None, True), ("tuned_merged", args.adapter, True), ("tuned_unmerged", args.adapter, False)):
        processor, model = load_model(adapter, merge=merge)
        results[name] = bench(processor, model, data)
        print(name, results[name], flush=True)
        del model
        if DEVICE == "mps":
            torch.mps.empty_cache()
    (ROOT / "reports" / "latency.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
