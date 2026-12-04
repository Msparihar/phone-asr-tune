"""LoRA fine-tune Whisper-small on Indian-accented speech heard over a phone line.

Each training clip goes through the phone filter with probability --phone-p,
otherwise it stays as recorded, so the model keeps working on clean audio.
Runs in full fp32 on Apple MPS: 8-bit loading and fp16 training are CUDA-only.

Usage:
  mlpy train.py --steps 50 --out runs/smoke     # measure speed
  mlpy train.py --steps 400 --out runs/lora     # real run
"""

import argparse
import json
import math
import random
import time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from common import BASE, DEVICE, ROOT, load_split
from phone import telephone


def batches(data, size, rng):
    while True:
        order = list(range(len(data)))
        rng.shuffle(order)
        for i in range(0, len(order) - size + 1, size):
            yield [data[j] for j in order[i : i + size]]


def collate(processor, chunk, phone_p, rng):
    wavs = []
    for w, _ in chunk:
        w = w * rng.uniform(0.5, 1.2)
        wavs.append(telephone(w) if rng.random() < phone_p else w)
    feats = processor.feature_extractor(wavs, sampling_rate=16_000, return_tensors="pt").input_features
    lab = processor.tokenizer([m["text"] for _, m in chunk], padding=True, return_tensors="pt")
    labels = lab.input_ids.masked_fill(lab.attention_mask.eq(0), -100)
    # The model prepends the start token itself when it shifts labels right.
    if (labels[:, 0] == processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")).all():
        labels = labels[:, 1:]
    return feats, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=16, help="clips per optimiser step")
    ap.add_argument("--micro", type=int, default=4, help="clips per forward pass; 16 x 30 s does not fit in 24 GB")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--phone-p", type=float, default=0.8)
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--out", default="runs/lora")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    processor = WhisperProcessor.from_pretrained(BASE)
    processor.tokenizer.set_prefix_tokens(language="en", task="transcribe", predict_timestamps=False)

    model = WhisperForConditionalGeneration.from_pretrained(BASE, torch_dtype=torch.float32)
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                     target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"])
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.to(DEVICE).train()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))

    data = load_split("train")
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    log = []
    t0 = time.time()
    for step, chunk in zip(range(1, args.steps + 1), batches(data, args.batch, rng)):
        total = 0.0
        for k in range(0, len(chunk), args.micro):
            feats, labels = collate(processor, chunk[k : k + args.micro], args.phone_p, rng)
            part = model(input_features=feats.to(DEVICE), labels=labels.to(DEVICE)).loss * len(feats) / len(chunk)
            part.backward()
            total += part.item()
        loss = torch.tensor(total)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        log.append({"step": step, "loss": round(loss.item(), 4), "lr": sched.get_last_lr()[0], "elapsed": round(time.time() - t0, 1)})
        if step % 10 == 0 or step == 1:
            recent = np.mean([x["loss"] for x in log[-10:]])
            rate = (time.time() - t0) / step
            print(f"step {step}/{args.steps} loss {recent:.3f} {rate:.2f}s/step eta {rate * (args.steps - step) / 60:.1f} min", flush=True)
        if step % 100 == 0:
            model.save_pretrained(out)

    model.save_pretrained(out)
    (out / "train_log.json").write_text(json.dumps({"args": vars(args), "log": log}, indent=1))
    print(f"saved {out} after {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
