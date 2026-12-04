"""Make 16 kHz audio sound like a phone call, then hand it back at 16 kHz.

A narrowband call keeps roughly 300-3400 Hz, runs at 8 kHz and is
companded with G.711 mu-law (8 bits per sample). Whisper only accepts
16 kHz input, so the result is resampled back up. The upsampled audio
still has nothing above 4 kHz, which is the point.
"""

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

SR = 16_000
PHONE_SR = 8_000
_SOS = butter(4, [300, 3400], btype="bandpass", fs=PHONE_SR, output="sos")


def _mulaw(x: np.ndarray, mu: int = 255) -> np.ndarray:
    """Encode to 8-bit mu-law and decode again, keeping the quantisation error."""
    x = np.clip(x, -1.0, 1.0)
    y = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    q = np.round((y + 1) / 2 * mu) / mu * 2 - 1
    return np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu


def telephone(audio16k: np.ndarray) -> np.ndarray:
    x = resample_poly(audio16k.astype(np.float64), 1, 2)
    x = sosfiltfilt(_SOS, x)
    peak = np.max(np.abs(x)) or 1.0
    x = _mulaw(x / peak * 0.9) * peak / 0.9
    return resample_poly(x, 2, 1).astype(np.float32)
