"""Split the Indian-accent Common Voice clips by speaker and save 16 kHz audio.

No speaker appears in both train and test, so test WER measures accents the
model has not heard before, not voices it has memorised.

Usage: mlpy prep.py [--test-clips 400] [--train-clips 3000]
"""

import argparse
import io
import json
import random
from pathlib import Path

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).parent
SRC = ROOT / "data" / "cv_india"
OUT = ROOT / "data" / "split"


def load_rows():
    rows = []
    for f in sorted(SRC.glob("*.parquet")):
        t = pq.read_table(f, columns=["client_id", "sentence", "up_votes", "down_votes", "accents", "audio"])
        rows += t.to_pylist()
    return rows


def decode(audio: dict) -> np.ndarray:
    data, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=True)
    data = data.mean(axis=1)
    if sr != 16_000:
        data = librosa.resample(data, orig_sr=sr, target_sr=16_000)
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-clips", type=int, default=400)
    ap.add_argument("--train-clips", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = [r for r in load_rows() if r["down_votes"] == 0 and r["up_votes"] >= 2 and r["sentence"].strip()]
    speakers: dict[str, list] = {}
    for r in rows:
        speakers.setdefault(r["client_id"], []).append(r)

    ids = sorted(speakers)
    random.Random(args.seed).shuffle(ids)
    # Fill test from whole speakers, capping each speaker at 20 clips so a few
    # prolific voices cannot dominate the score.
    test, train, test_spk = [], [], set()
    for sid in ids:
        clips = speakers[sid]
        if len(test) < args.test_clips:
            test += clips[:20]
            test_spk.add(sid)
        else:
            train += clips
    random.Random(args.seed).shuffle(train)
    train = train[: args.train_clips]
    test = test[: args.test_clips]
    assert not test_spk & {r["client_id"] for r in train}

    for name, part in (("train", train), ("test", test)):
        d = OUT / name
        d.mkdir(parents=True, exist_ok=True)
        meta = []
        for i, r in enumerate(part):
            wav = decode(r["audio"])
            if not 0.5 < len(wav) / 16_000 < 30:
                continue
            p = d / f"{i:05d}.npy"
            np.save(p, wav)
            meta.append({"file": p.name, "text": r["sentence"].strip(), "speaker": r["client_id"][:12], "accents": r["accents"], "seconds": round(len(wav) / 16_000, 2)})
        (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
        hours = sum(m["seconds"] for m in meta) / 3600
        print(f"{name}: {len(meta)} clips, {len({m['speaker'] for m in meta})} speakers, {hours:.2f} h")
    print(f"usable rows {len(rows)}, speakers {len(speakers)}")


if __name__ == "__main__":
    main()
