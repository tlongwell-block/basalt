"""The speech-to-text model of a speech pack: a Cohere Transcribe checkpoint as the tensors src/speech/ear reads.

    python tools/convert/speech_ear.py CHECKPOINT_DIR OUT.gguf      # the weights alone, for the parity programs

Matrices stay BF16 and hold what one product computes: the queries, keys and values of a layer are one matrix, a
feed-forward's gate and up projections another. Everything else is F32. Three things are worked into the weights, so the engine does not compute them:

- the batch norm after the encoder's depthwise convolution, a scale and a shift of its taps;
- the half with which the encoder adds its feed-forward layers;
- the encoder's heads, 96 wide, are padded with zeros to the 128 the attention kernels take. Each half is padded at its
  end, so a rotation still pairs dimension i with i + width / 2, and the key norm makes up for the longer mean."""
from __future__ import annotations

import json
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import model_sections as S  # noqa: E402
from checkpoint_file import Checkpoint  # noqa: E402
from tokenizer import BYTE_TO_UNICODE  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from quant_codecs import _bf16_to_f32  # noqa: E402

CONTROL, NORMAL, BYTE = 3, 1, 6     # GGUF's token types
LEFT_OUT = ("fp8_scales.safetensors",)   # for runtimes that make the weights FP8
HEAD, HEAD_PADDED = 96, 128
SUBSAMPLED_BANDS = 16


def _bits(ck: Checkpoint, *names: str) -> np.ndarray:
    """BF16 tensors' stored values, those of several names stacked along the first axis."""
    for name in names:
        ck.need(name, "BF16")
    rows = [ck.raw(name).view("<u2").reshape(ck.t[name][3]) for name in names]
    return rows[0] if len(rows) == 1 else np.concatenate(rows)


def _f32(ck: Checkpoint, *names: str) -> np.ndarray:
    return _bf16_to_f32(_bits(ck, *names))


def _halved(bits: np.ndarray) -> np.ndarray:
    """BF16 values times one half; a value too small for that becomes zero."""
    exponent = bits >> 7 & 0xff
    return np.where(exponent > 1, bits - 0x80, bits & 0x8000).astype("<u2")


def _pad_heads(x: np.ndarray) -> np.ndarray:
    """[heads * 96, ...] -> [heads * 128, ...], zeros at the end of each half of a head."""
    halves = x.reshape(-1, HEAD // 2, *x.shape[1:])
    out = np.zeros((len(halves), HEAD_PADDED // 2, *x.shape[1:]), x.dtype)
    out[:, :HEAD // 2] = halves
    return out.reshape(-1, *x.shape[1:])


def _rope(width: int, used: int) -> np.ndarray:
    """The rotation's frequencies for the first half of a head of `width`, of which `used` dimensions are real."""
    f = np.zeros(width // 2, "<f4")
    f[:used // 2] = 1.0 / 10000.0 ** (np.arange(0, used, 2) / used)
    return f


def _check(config: dict) -> None:
    want = {"encoder_config": {"hidden_size": 768, "num_attention_heads": 8, "conv_kernel_size": 9, "subsampling_factor": 8,
                               "subsampling_conv_channels": 256, "num_mel_bins": 128, "hidden_act": "silu", "qk_norm": True,
                               "attention_bias": False, "feed_forward_residual_scale": 0.5, "rms_norm_eps": 2.44140625e-10},
            "decoder_config": {"hidden_size": 1024, "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 128,
                               "hidden_act": "silu", "mlp_bias": False, "attention_bias": False, "eos_token_id": 3,
                               "rms_norm_eps": 2.44140625e-10}}
    for part, keys in want.items():
        for key, value in keys.items():
            if config[part].get(key) != value:
                raise S.ConvertError(f"config.json: {part}.{key} is {config[part].get(key)}, the engine runs {value}")
        if config[part]["rope_parameters"] != {"rope_type": "default", "rope_theta": 10000.0}:
            raise S.ConvertError(f"config.json: {part}.rope_parameters are not the plain ones with base 10000")


def checkpoint(directory: str) -> Checkpoint:
    return Checkpoint(directory, single=True, skip=LEFT_OUT)


def weights(ck: Checkpoint) -> GGUFWriter:
    config = ck.config
    _check(config)
    out = GGUFWriter()
    out.add("general.architecture", "cohere-transcribe")

    def matrix(name: str, bits: np.ndarray) -> None:
        bits = bits.reshape(len(bits), -1)
        out.add_raw(name, [bits.shape[1], bits.shape[0]], "BF16", bits.tobytes())

    def vector(name: str, x: np.ndarray) -> None:
        x = x.reshape(len(x), -1) if x.ndim > 1 else x[None]
        out.add_raw(name, [x.shape[1], x.shape[0]], "F32", x.astype("<f4", copy=False).tobytes())

    sub = "encoder.pre_encode."
    vector("sub.conv", _f32(ck, sub + "conv.0.weight"))
    vector("sub.conv.bias", _f32(ck, sub + "conv.0.bias"))
    for i in range(2):
        vector(f"sub.{i}.depth", _f32(ck, f"{sub}conv.{2 + 3 * i}.weight"))
        vector(f"sub.{i}.depth.bias", _f32(ck, f"{sub}conv.{2 + 3 * i}.bias"))
        matrix(f"sub.{i}.point", _bits(ck, f"{sub}conv.{3 + 3 * i}.weight"))
        vector(f"sub.{i}.point.bias", _f32(ck, f"{sub}conv.{3 + 3 * i}.bias"))
    # its inputs in the order the point product leaves them: a band's channels together
    flat = _bits(ck, sub + "out.weight")
    matrix("sub.flat", flat.reshape(len(flat), -1, SUBSAMPLED_BANDS).swapaxes(1, 2))
    vector("sub.flat.bias", _f32(ck, sub + "out.bias"))

    vector("enc.rope", _rope(HEAD_PADDED, HEAD))
    for i in range(config["encoder_config"]["num_hidden_layers"]):
        src, dst = f"encoder.layers.{i}.", f"enc.{i}."
        for n in (1, 2):
            ff = f"{src}feed_forward{n}."
            vector(f"{dst}ff{n}.norm", _f32(ck, f"{src}norm_feed_forward{n}.weight"))
            matrix(f"{dst}ff{n}.gu", _bits(ck, ff + "gate_proj.weight", ff + "up_proj.weight"))
            vector(f"{dst}ff{n}.gu.bias", _f32(ck, ff + "gate_proj.bias", ff + "up_proj.bias"))
            matrix(f"{dst}ff{n}.down", _halved(_bits(ck, ff + "down_proj.weight")))
            vector(f"{dst}ff{n}.down.bias", 0.5 * _f32(ck, ff + "down_proj.bias"))
        att = src + "self_attn."
        vector(dst + "att.norm", _f32(ck, src + "norm_self_att.weight"))
        matrix(dst + "att.qkv", _pad_heads(_bits(ck, *(f"{att}linear_{p}.weight" for p in "qkv"))))
        # the mean over a padded head is 96/128 of the true one, and the scores are divided by sqrt(128), not sqrt(96)
        vector(dst + "att.q_norm", _pad_heads(_f32(ck, att + "q_norm.weight")))
        vector(dst + "att.k_norm", _pad_heads(_f32(ck, att + "k_norm.weight")) * np.float32((HEAD / HEAD_PADDED) ** 0.5))
        matrix(dst + "att.o", _pad_heads(_bits(ck, att + "linear_out.weight").T).T)
        vector(dst + "att.o.bias", _f32(ck, att + "linear_out.bias"))
        conv = src + "conv."
        vector(dst + "conv.norm", _f32(ck, src + "norm_conv.weight"))
        matrix(dst + "conv.expand", _bits(ck, conv + "pointwise_conv1.weight"))
        vector(dst + "conv.expand.bias", _f32(ck, conv + "pointwise_conv1.bias"))
        norm = conv + "batch_norm."
        scale = _f32(ck, norm + "weight") / np.sqrt(_f32(ck, norm + "running_var") + np.float32(1e-5))
        vector(dst + "conv.reach", _f32(ck, conv + "depthwise_conv.weight") * scale[:, None, None])
        vector(dst + "conv.reach.bias",
               (_f32(ck, conv + "depthwise_conv.bias") - _f32(ck, norm + "running_mean")) * scale + _f32(ck, norm + "bias"))
        matrix(dst + "conv.project", _bits(ck, conv + "pointwise_conv2.weight"))
        vector(dst + "conv.project.bias", _f32(ck, conv + "pointwise_conv2.bias"))
    vector("enc.norm", _f32(ck, "encoder.final_norm.weight"))

    text = "transf_decoder._decoder."
    matrix("bridge", _bits(ck, text + "encoder_bridge.weight"))
    vector("dec.rope", _rope(128, 128))
    for i in range(config["decoder_config"]["num_hidden_layers"]):
        src, dst = f"{text}layers.{i}.", f"dec.{i}."
        att, cross = src + "self_attention.", src + "cross_attention."
        vector(dst + "self.norm", _f32(ck, src + "self_norm.weight"))
        matrix(dst + "self.qkv", _bits(ck, *(f"{att}{p}_proj.weight" for p in "qkv")))
        matrix(dst + "self.o", _bits(ck, att + "o_proj.weight"))
        vector(dst + "cross.norm", _f32(ck, src + "cross_norm.weight"))
        matrix(dst + "cross.q", _bits(ck, cross + "q_proj.weight"))
        matrix(dst + "cross.kv", _bits(ck, cross + "k_proj.weight", cross + "v_proj.weight"))
        matrix(dst + "cross.o", _bits(ck, cross + "o_proj.weight"))
        for name, a in (("self", att), ("cross", cross)):
            for p in "qk":
                vector(f"{dst}{name}.{p}_norm", _f32(ck, f"{a}{p}_norm.weight"))
        vector(dst + "ff.norm", _f32(ck, src + "ffn_norm.weight"))
        matrix(dst + "ff.gu", _bits(ck, src + "ffn.gate_proj.weight", src + "ffn.up_proj.weight"))
        matrix(dst + "ff.down", _bits(ck, src + "ffn.down_proj.weight"))
    vector("dec.norm", _f32(ck, text + "final_norm.weight"))
    matrix("embedding", _bits(ck, text + "embedding.token_embedding.weight"))
    return out


def tokenizer(directory: pathlib.Path) -> dict:
    """The vocabulary as GGUF metadata: a token's bytes in GPT-2's byte alphabet with U+2581 as a space, a byte-fallback
    token as its <0xNN>. It turns ids into text; the checkpoint's normalizer, which only matters the other way, is left out."""
    tj = json.loads((directory / "tokenizer.json").read_text(encoding="utf-8"))
    model = tj["model"]
    if model.get("type") != "BPE" or not model.get("byte_fallback"):
        raise S.ConvertError("tokenizer.json: not a BPE model with byte fallback")
    by_id = sorted(model["vocab"].items(), key=lambda kv: kv[1])
    if [i for _, i in by_id] != list(range(len(by_id))):
        raise S.ConvertError("tokenizer.json: the ids are not 0..n - 1")
    special = {int(a["id"]) for a in tj["added_tokens"]}
    spelled, kinds = {}, []
    for token, i in by_id:
        byte = re.fullmatch(r"<0x[0-9A-F]{2}>", token) is not None
        spelled[token] = token if byte or i in special else "".join(BYTE_TO_UNICODE[b] for b in token.replace("\u2581", " ").encode("utf-8"))
        kinds.append(CONTROL if i in special else BYTE if byte else NORMAL)
    pairs = (m if isinstance(m, list) else m.split(" ") for m in model["merges"])
    return {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "gemma4", "tokenizer.ggml.tokens": list(spelled.values()),
            "tokenizer.ggml.token_type": kinds, "tokenizer.ggml.merges": [f"{spelled[a]} {spelled[b]}" for a, b in pairs]}


def build(directory: str) -> tuple[GGUFWriter, dict]:
    """The model's GGUF and its tokenizer's GGUF metadata."""
    ck = checkpoint(directory)
    return weights(ck), tokenizer(ck.dir)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    weights(checkpoint(sys.argv[1])).write(sys.argv[2])
