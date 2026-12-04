# Phone ASR Tune

[![Python](https://img.shields.io/badge/Python-3.12-3776AB)](https://www.python.org/)
![ASR](https://img.shields.io/badge/ASR-Whisper--small-15867f)
![LoRA](https://img.shields.io/badge/LoRA-PEFT-7259bb)
[![License](https://img.shields.io/badge/License-MIT-2f855a)](LICENSE)

Fine-tune Whisper-small for Indian-accented English over narrowband phone audio. Measure word error rate (WER) on held-out speakers and benchmark single-utterance latency with and without merging the LoRA adapter.

![Phone ASR Tune Demo](assets/demo.gif)

[Watch full HD demo video (MP4)](assets/demo.mp4)

## Why phone audio matters

An 8 kHz phone channel drops speech detail outside its narrow frequency band. G.711 µ-law quantization further changes the signal. On the same 400 held-out clips, stock Whisper-small's WER rose from **11.21%** on clean audio to **15.20%** after phone simulation.

## Pipeline

1. **Prepare the data.** Filter Indian-accented Common Voice clips by vote count and split by speaker. Save mono 16 kHz audio and transcript metadata.
2. **Simulate the phone channel.** Resample to 8 kHz and apply a 300–3400 Hz band-pass filter. Round-trip through 8-bit µ-law quantization and resample to 16 kHz for Whisper.
3. **Fine-tune with LoRA.** Adapt the attention and feed-forward projections in `openai/whisper-small`. Apply gain jitter and simulate the phone channel on 80% of training examples in expectation.
4. **Evaluate and time inference.** Compute corpus WER after English text normalization. Time one phone-conditioned utterance at a time for stock, merged and unmerged models.

## Benchmarks

### Word error rate

Both reports use stock `openai/whisper-small` and the same 400 clips from 85 held-out speakers. Evaluation time is the wall time for the batched evaluation loop, including scoring.

| Input | Clips | WER | Evaluation time |
| --- | ---: | ---: | ---: |
| [Clean](reports/stock-test-clean.json) | 400 | 11.21% | 41.2 s |
| [Simulated phone](reports/stock-test-phone.json) | 400 | 15.20% | 43.9 s |

The phone condition adds **3.99 percentage points** of WER. The published WER comparison covers stock Whisper-small.

### Single-utterance latency

The [latency report](reports/latency-smoke.json) uses 60 simulated phone clips on Apple M5 Pro with PyTorch MPS. The two tuned configurations use the same 20-step LoRA smoke adapter.

| Model | Median | p90 | RTF |
| --- | ---: | ---: | ---: |
| Stock Whisper-small | 143.6 ms | 157.1 ms | 0.023× |
| LoRA merged | 144.0 ms | 154.4 ms | 0.022× |
| LoRA unmerged | 173.9 ms | 187.8 ms | 0.027× |

The timer covers feature extraction, generation and decoding after warm-up. It starts after phone simulation and model loading. Real-time factor (RTF) is total inference time divided by total audio duration.

## Quickstart

Run these commands from the repository root. The scripts use single-precision PyTorch on Apple MPS when available and fall back to CPU.

1. Create the Python environment and install the dependencies.

   ```bash
   python3.12 -m venv ~/.venvs/phone-asr-tune
   source ~/.venvs/phone-asr-tune/bin/activate
   python -m pip install torch transformers peft jiwer numpy scipy librosa soundfile pyarrow
   ```

2. Place the first two Indian-accented Common Voice shards in `data/cv_india/`. Use `train-00000-of-00034.parquet` and `train-00001-of-00034.parquet`. [Dataset files](https://huggingface.co/datasets/WillHeld/india_accent_cv/tree/main/data)

   ```bash
   python prep.py --test-clips 400 --train-clips 3000
   ```

3. Train the smoke adapter used in the latency report. The first model load downloads [Whisper-small](https://huggingface.co/openai/whisper-small).

   ```bash
   python train.py --steps 20 --out runs/smoke
   ```

4. Measure stock WER, then evaluate the adapter on the same split.

   ```bash
   python eval_wer.py --cond clean
   python eval_wer.py --cond phone
   python eval_wer.py --cond phone --adapter runs/smoke
   ```

5. Run the single-utterance benchmark. It writes `reports/latency.json`.

   ```bash
   python latency.py --adapter runs/smoke --clips 60
   ```

For an optional LibriSpeech clean-speech check, save the [clean test parquet](https://huggingface.co/datasets/openslr/librispeech_asr/tree/main/clean/test) as `data/libri/test-clean.parquet`. Run `python scripts/libri_prep.py` and then `python eval_wer.py --split libri --cond clean`.

## Project structure

| Path | Purpose |
| --- | --- |
| [`prep.py`](prep.py) | Filter and split Common Voice by speaker |
| [`phone.py`](phone.py) | Simulate a narrowband phone channel |
| [`train.py`](train.py) | Train a LoRA adapter with mixed clean and phone audio |
| [`common.py`](common.py) | Load audio and models, merge adapters and transcribe |
| [`eval_wer.py`](eval_wer.py) | Score transcripts and write per-clip WER reports |
| [`latency.py`](latency.py) | Benchmark median latency, p90 latency and real-time factor |
| [`scripts/libri_prep.py`](scripts/libri_prep.py) | Prepare the optional LibriSpeech clean test set |
| [`reports/`](reports/) | Read the measured WER and latency results |

## License

[MIT](LICENSE) © 2026 Manish Singh Parihar.
