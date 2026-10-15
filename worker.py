# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 BOBI SAS, France
# Distribué sous licence GNU GPL v3 (ou ultérieure) ; voir le fichier LICENSE.
"""Synthesis worker — runs INSIDE the service's own venv (tts_models/venv), never in the orchestrator.

    worker.py <model.onnx> <voices.bin> <voice> <lang> <speed>  < text  > float32 LE, 48 kHz, mono

Kokoro renders at 24 kHz; the console runs at 48 kHz: upsampled by 2 here (zero-stuffing + a windowed
sinc low-pass), peak-normalised to 1.0 (the console applies the generator level). A separate process so
the orchestrator never loads onnxruntime, and its memory goes away with it.
"""
import sys

import numpy as np


def upsample2(x):
    taps = np.arange(-32, 33)
    h = np.sinc(taps / 2.0) * np.hanning(len(taps))       # cut-off at the old Nyquist
    y = np.zeros(len(x) * 2, np.float64)
    y[::2] = x
    return np.convolve(y, h, mode="same")


def main():
    model, voices, voice, lang, speed = sys.argv[1:6]
    text = sys.stdin.read().strip()
    if not text:
        sys.exit(2)
    from kokoro_onnx import Kokoro
    k = Kokoro(model, voices)
    samples, sr = k.create(text, voice=voice, speed=float(speed), lang=lang)
    x = np.asarray(samples, np.float64)
    if sr == 24000:
        x = upsample2(x)
    elif sr != 48000:
        n = int(round(len(x) * 48000 / sr))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 0:
        x = x / peak
    sys.stdout.buffer.write(x.astype("<f4").tobytes())


if __name__ == "__main__":
    main()
