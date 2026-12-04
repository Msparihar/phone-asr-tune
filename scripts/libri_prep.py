import io, json, random, numpy as np, pyarrow.parquet as pq, soundfile as sf
from pathlib import Path
t = pq.read_table("data/libri/test-clean.parquet", columns=["text", "speaker_id", "audio"]).to_pylist()
random.Random(0).shuffle(t)
d = Path("data/split/libri"); d.mkdir(parents=True, exist_ok=True); meta = []
for i, r in enumerate(t[:300]):
    w, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32"); assert sr == 16000
    np.save(d / f"{i:05d}.npy", w); meta.append({"file": f"{i:05d}.npy", "text": r["text"], "speaker": str(r["speaker_id"]), "seconds": round(len(w)/16000, 2)})
(d / "meta.json").write_text(json.dumps(meta, indent=1)); print(len(meta), "libri clips", round(sum(m["seconds"] for m in meta)/3600, 2), "h")
