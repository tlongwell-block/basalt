"""Reference probabilities of the speech detector, from the silero-vad package's own model.

    python tests/speech/vad_reference.py OUT_DIR CLIP.wav...

For each mono 16 kHz clip OUT_DIR/<clip name>/ gets pcm.i16, the samples of its whole windows of 512, and voice.f32, the
probability of each window in turn from a fresh stream."""
import pathlib
import sys

import numpy as np
import soundfile
import torch
from silero_vad import load_silero_vad

if len(sys.argv) < 3:
    sys.exit(__doc__)
model = load_silero_vad(onnx=True)
for clip in sys.argv[2:]:
    pcm, rate = soundfile.read(clip, dtype="int16")
    if rate != 16000 or pcm.ndim != 1:
        sys.exit(f"{clip}: not a mono 16 kHz clip")
    pcm = pcm[:len(pcm) // 512 * 512]
    model.reset_states()
    with torch.no_grad():
        voice = [model(torch.from_numpy(w / np.float32(32768)), 16000).item() for w in pcm.reshape(-1, 512)]
    out = pathlib.Path(sys.argv[1]) / pathlib.Path(clip).stem
    out.mkdir(parents=True, exist_ok=True)
    pcm.astype("<i2").tofile(out / "pcm.i16")
    np.array(voice, "<f4").tofile(out / "voice.f32")
