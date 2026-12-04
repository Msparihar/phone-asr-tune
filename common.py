import json
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from phone import telephone

ROOT = Path(__file__).parent
BASE = "openai/whisper-small"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load_split(name: str, root: Path = ROOT / "data" / "split"):
    d = root / name
    meta = json.loads((d / "meta.json").read_text())
    return [(np.load(d / m["file"]), m) for m in meta]


def condition(wav: np.ndarray, cond: str) -> np.ndarray:
    return telephone(wav) if cond == "phone" else wav


def load_model(adapter: str | None = None, merge: bool = True):
    processor = WhisperProcessor.from_pretrained(BASE)
    model = WhisperForConditionalGeneration.from_pretrained(BASE, torch_dtype=torch.float32)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        if merge:
            model = model.merge_and_unload()
    model.generation_config.forced_decoder_ids = None
    return processor, model.to(DEVICE).eval()


@torch.no_grad()
def transcribe(processor, model, wavs: list[np.ndarray]) -> list[str]:
    feats = processor.feature_extractor(wavs, sampling_rate=16_000, return_tensors="pt").input_features.to(DEVICE)
    ids = model.generate(feats, language="en", task="transcribe", num_beams=1, do_sample=False, max_new_tokens=128)
    return processor.batch_decode(ids, skip_special_tokens=True)
