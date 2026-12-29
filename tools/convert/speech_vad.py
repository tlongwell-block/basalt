"""The speech detector of a speech pack: Silero VAD's 16 kHz network as the tensors src/speech/vad reads.

The source is `silero_vad_16k.safetensors` of the silero-vad package. A layer's weights are laid out by input, [inputs][outputs];
a convolution's inputs are the channels of its first time step, then those of the next."""
from __future__ import annotations

import pathlib

import numpy as np

import model_sections as S
from gguf_writer import GGUFWriter

SHAPES = {"stft_conv.weight": [258, 1, 256], "conv1.weight": [128, 129, 3], "conv2.weight": [64, 128, 3], "conv3.weight": [64, 64, 3],
          "conv4.weight": [128, 64, 3], "lstm_cell.weight_ih": [512, 128], "lstm_cell.weight_hh": [512, 128], "final_conv.weight": [1, 128, 1]}


def build(path: str) -> GGUFWriter:
    head, base = S.read_safetensors_header(pathlib.Path(path))

    def values(name: str) -> np.ndarray:
        t = head.get(name)
        shape = [SHAPES[name.replace(".bias", ".weight")][0]] if ".bias" in name else SHAPES[name]
        if t is None or t["dtype"] != "F32" or t["shape"] != shape:
            raise S.ConvertError(f"{path}: no {name} as the engine runs it")
        a, b = t["data_offsets"]
        return np.fromfile(path, dtype="<f4", count=(b - a) // 4, offset=base + a).reshape(t["shape"])

    out = GGUFWriter()
    out.add("general.architecture", "silero-vad")

    def layer(name: str, weights: np.ndarray, bias: np.ndarray) -> None:
        """`weights` [inputs][outputs]."""
        out.add_raw(name, list(weights.shape[::-1]), "F32", np.ascontiguousarray(weights, "<f4").tobytes())
        out.add_raw(name + ".bias", [len(bias)], "F32", bias.astype("<f4").tobytes())

    def conv(name: str, source: str, bias: np.ndarray) -> None:
        w = values(source + ".weight")                 # [outputs][channels][taps]
        layer(name, w.transpose(2, 1, 0).reshape(-1, w.shape[0]), bias)

    conv("transform", "stft_conv", np.zeros(258))
    for i in range(4):
        conv(f"conv.{i}", f"conv{i + 1}", values(f"conv{i + 1}.bias"))
    layer("cell", np.concatenate([values("lstm_cell.weight_ih"), values("lstm_cell.weight_hh")], axis=1).T,
          values("lstm_cell.bias_ih") + values("lstm_cell.bias_hh"))
    conv("out", "final_conv", values("final_conv.bias"))
    return out
