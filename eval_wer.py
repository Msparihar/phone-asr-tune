"""Word error rate of stock or tuned Whisper-small on held-out speakers.

Usage:
  mlpy eval_wer.py --cond phone                      # stock model, phone audio
  mlpy eval_wer.py --cond clean --adapter runs/lora  # tuned model, original audio
  mlpy eval_wer.py --cond clean --split libri        # general English check
"""

import argparse
import json
import time

import jiwer
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

from common import ROOT, condition, load_model, load_split, transcribe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter")
    ap.add_argument("--cond", choices=["phone", "clean"], default="phone")
    ap.add_argument("--split", default="test", help="test (held-out Indian speakers) or libri")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    processor, model = load_model(args.adapter)
    norm = EnglishTextNormalizer(processor.tokenizer.english_spelling_normalizer)
    data = load_split(args.split)[: args.limit]

    refs, hyps, rows = [], [], []
    t0 = time.time()
    for i in range(0, len(data), args.batch):
        chunk = data[i : i + args.batch]
        outs = transcribe(processor, model, [condition(w, args.cond) for w, _ in chunk])
        for (_, m), h in zip(chunk, outs):
            r, n = norm(m["text"]), norm(h)
            if not r:
                continue
            refs.append(r)
            hyps.append(n)
            rows.append({"file": m["file"], "speaker": m.get("speaker"), "ref": m["text"], "hyp": h.strip(), "wer": round(jiwer.wer(r, n), 3)})
    wall = time.time() - t0

    wer = jiwer.wer(refs, hyps)
    model_name = "tuned" if args.adapter else "stock"
    tag = f"{model_name}-{args.split}-{args.cond}"
    report = {"model": model_name, "adapter": args.adapter, "split": args.split, "cond": args.cond, "clips": len(refs), "wer": round(wer, 4), "seconds": round(wall, 1), "rows": rows}
    out = ROOT / "reports" / f"{tag}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(f"{tag}: WER {wer:.2%} on {len(refs)} clips in {wall:.0f}s -> {out.name}")


if __name__ == "__main__":
    main()
