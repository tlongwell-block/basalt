"""The text-to-speech model of a speech pack: a Breeze checkpoint as the tensors src/speech/mouth reads.

Matrices keep the checkpoint's BF16 or F32 values, except the layers of the two transformers that run at every frame,
which are rounded to Q8_0. What the engine would redo at every frame is done once here: a
layer's queries, keys and values are one matrix, its gate and up projections another; the codec's codebooks are
multiplied through their projections, its layer scales into the matrices before them; a convolution's weight is laid out
[outputs][taps][inputs], oldest tap first, so that it is a matrix over its last inputs side by side.
"""
from __future__ import annotations

import json
import math
import pathlib
import types

import numpy as np

import model_sections as S
from checkpoint_file import Checkpoint
from checkpoint_gemma4_metadata import tokenizer_kv
from gguf_writer import GGUFWriter
from quant_codecs import _bf16_to_f32, q8_0

CODES = 2048            # the codes of a codebook; the entries past them are never drawn
CODEBOOKS = 16
END = 2051              # the row of `lm_head` that ends a phrase
TEXT_THETA = {"sliding_attention": 1e4, "full_attention": 1e6}


def need(d: dict, key: str, where: str):
    if d.get(key) is None:
        raise S.ConvertError(f"{where} has no {key}")
    return d[key]


def inv_freq(head_dim: int, theta: float, scaling: dict | None = None) -> np.ndarray:
    """The rotary embedding's angle per position, with the `linear` or `llama3` scaling of a config."""
    inv = 1.0 / theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)
    kind = (scaling or {}).get("rope_type", "default")
    if kind == "linear":
        inv = inv / scaling["factor"]
    elif kind == "llama3":
        low, high, size = scaling["low_freq_factor"], scaling["high_freq_factor"], scaling["original_max_position_embeddings"]
        turns = size * inv / (2 * math.pi)     # how often an angle goes round within the original context
        keep = np.clip((turns - low) / (high - low), 0.0, 1.0)
        inv = inv * (keep + (1 - keep) / scaling["factor"])
    elif kind != "default":
        raise S.ConvertError(f"a rotary embedding of type {kind}")
    return inv.astype(np.float32)


class Mouth:
    def __init__(self, breeze: str):
        root = pathlib.Path(breeze)
        self.ck = Checkpoint(root)
        codec = root / "audio_tokenizer" / "model.safetensors"
        if not codec.is_file():
            raise S.ConvertError(f"{codec} not found")
        head, base = S.read_safetensors_header(codec)
        self.codec_file = codec
        self.codec_head = {k: (v["dtype"], v["shape"], base + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0])
                           for k, v in head.items() if k != "__metadata__"}
        self.w = GGUFWriter()

    # ---- reading
    def bits(self, name: str) -> np.ndarray:
        """A BF16 tensor's stored values."""
        self.ck.need(name, "BF16")
        return self.ck.raw(name).view("<u2").reshape(self.ck.t[name][3])

    def values(self, name: str) -> np.ndarray:
        if name not in self.ck.t:
            raise S.ConvertError(f"the checkpoint has no {name}")
        return self.ck.values(name)

    def codec(self, name: str) -> np.ndarray:
        name = "decoder." + name
        if name not in self.codec_head:
            raise S.ConvertError(f"{self.codec_file} has no {name}")
        dtype, shape, off, n = self.codec_head[name]
        if dtype != "F32":
            raise S.ConvertError(f"{self.codec_file}: {name} is {dtype}")
        return np.fromfile(self.codec_file, dtype="<f4", count=n // 4, offset=off).reshape(shape)

    # ---- writing: a matrix is [rows][cols]
    def bf16(self, name: str, bits: np.ndarray) -> None:
        bits = bits.reshape(-1, bits.shape[-1])
        self.w.add_raw(name, [bits.shape[1], bits.shape[0]], "BF16", np.ascontiguousarray(bits, "<u2").tobytes())

    def q8(self, name: str, bits: np.ndarray) -> None:
        if bits.shape[1] % 256:
            raise S.ConvertError(f"{name}: rows of {bits.shape[1]} values; the engine's int8 products take multiples of 256")
        self.w.add_raw(name, [bits.shape[1], bits.shape[0]], "Q8_0", q8_0(_bf16_to_f32(np.ascontiguousarray(bits))))

    def f32(self, name: str, values: np.ndarray) -> None:
        values = np.ascontiguousarray(values, "<f4")
        self.w.add_raw(name, list(values.shape[::-1]), "F32", values.tobytes())

    # ---- the transformers
    def layers(self, out: str, source: str, count: int, norms: dict[str, str], offset: float, matrix) -> None:
        for i in range(count):
            at, to = f"{source}.layers.{i}.", f"{out}.{i}."
            matrix(to + "qkv", np.concatenate([self.bits(f"{at}self_attn.{p}_proj.weight") for p in "qkv"]))
            matrix(to + "o", self.bits(at + "self_attn.o_proj.weight"))
            matrix(to + "gu", np.concatenate([self.bits(f"{at}mlp.{p}_proj.weight") for p in ("gate", "up")]))
            matrix(to + "down", self.bits(at + "mlp.down_proj.weight"))
            for name, tensor in norms.items():
                self.f32(to + name, self.values(f"{at}{tensor}.weight") + np.float32(offset))
        self.f32(out + ".norm", self.values(source + ".norm.weight") + np.float32(offset))

    def text(self) -> None:
        cfg = need(self.ck.config, "text_encoder_config", "config.json")
        count, dim = need(cfg, "num_hidden_layers", "text_encoder_config"), need(cfg, "head_dim", "text_encoder_config")
        kinds = need(cfg, "layer_types", "text_encoder_config")
        if len(kinds) != count or cfg.get("query_pre_attn_scalar", dim) != dim:
            raise S.ConvertError("text_encoder_config: layer_types or query_pre_attn_scalar do not fit the layers")
        ropes = cfg.get("rope_parameters") or {}
        rows = [inv_freq(dim, (ropes.get(k) or {}).get("rope_theta", TEXT_THETA[k]), ropes.get(k)) for k in kinds]
        self.f32("text.rope", np.stack(rows))
        self.bf16("text.table", self.bits("text_encoder.embed_tokens.weight"))
        self.layers("text", "text_encoder", count,
                    {"norm1": "pre_self_attn_layernorm", "post1": "post_self_attn_layernorm", "norm2": "pre_feedforward_layernorm",
                     "post2": "post_feedforward_layernorm", "q_norm": "self_attn.q_norm", "k_norm": "self_attn.k_norm"}, 1.0, self.bf16)
        self.bf16("text.out", self.bits("text_encoder_proj.weight"))

    def talk(self) -> None:
        cfg = need(self.ck.config, "backbone_config", "config.json")   # the fields of the same names beside it are unused
        count = need(cfg, "num_hidden_layers", "backbone_config")
        rope = inv_freq(need(cfg, "head_dim", "backbone_config"), need(cfg, "rope_theta", "backbone_config"), cfg.get("rope_scaling"))
        self.f32("talk.rope", np.tile(rope, (count, 1)))
        self.layers("talk", "backbone_model", count,
                    {"norm1": "input_layernorm", "norm2": "post_attention_layernorm", "q_norm": "self_attn.q_norm",
                     "k_norm": "self_attn.k_norm"}, 0.0, self.q8)
        self.bf16("talk.table", self.bits("depth_decoder.model.embed_tokens.weight"))   # shared with the backbone
        self.bf16("talk.head", self.bits("lm_head.weight")[[*range(CODES), END]])

    def depth(self) -> None:
        cfg = need(self.ck.config, "depth_decoder_config", "config.json")
        count = need(cfg, "num_hidden_layers", "depth_decoder_config")
        rope = inv_freq(need(cfg, "head_dim", "depth_decoder_config"), need(cfg, "rope_theta", "depth_decoder_config"),
                        cfg.get("rope_scaling"))
        self.f32("depth.rope", np.tile(rope, (count, 1)))
        self.layers("depth", "depth_decoder.model", count, {"norm1": "input_layernorm", "norm2": "post_attention_layernorm"}, 0.0, self.q8)
        self.bf16("depth.in", self.bits("depth_decoder.model.inputs_embeds_projector.weight"))
        self.bf16("depth.head", self.bits("depth_decoder.codebooks_head.weight").transpose(0, 2, 1)[:, :CODES])

    # ---- the codec
    def snake(self, out: str, source: str) -> None:
        self.f32(out + ".alpha", np.exp(self.codec(source + ".alpha")))
        self.f32(out + ".inv_beta", 1.0 / (np.exp(self.codec(source + ".beta")) + np.float32(1e-9)))

    def conv(self, out: str, source: str, weight: np.ndarray) -> None:
        """`weight` [outputs][taps][inputs]."""
        self.f32(out, weight.reshape(weight.shape[0], -1))
        self.f32(out + ".bias", self.codec(source + ".bias"))

    def plain(self, out: str, source: str) -> None:
        self.conv(out, source, self.codec(source + ".weight").transpose(0, 2, 1))

    def upsampler(self, out: str, source: str) -> None:
        """A transposed convolution whose kernel is `taps` strides long: a step's outputs, side by side, are a matrix over
        its last `taps` inputs. The stored bias is one step's, added once the outputs are rows."""
        w = self.codec(source + ".weight")                  # [inputs][outputs][taps * stride]
        inputs, outputs, kernel = w.shape
        taps = 1 if out.startswith("codec.refine.") else 2
        w = w.reshape(inputs, outputs, taps, kernel // taps)[:, :, ::-1]   # oldest input first: the kernel's last part
        self.conv(out, source, w.transpose(3, 1, 2, 0).reshape(-1, taps, inputs))

    def sound(self) -> None:
        books = []
        for g in range(CODEBOOKS):
            part, layer = ("rvq_first", 0) if g == 0 else ("rvq_rest", g - 1)
            at = f"quantizer.{part}.vq.layers.{layer}._codebook."
            book = self.codec(at + "embedding_sum") / np.maximum(self.codec(at + "cluster_usage"), 1e-5)[:, None]
            books.append(book @ self.codec(f"quantizer.{part}.output_proj.weight")[:, :, 0].T)
        if books[0].shape[0] != CODES:
            raise S.ConvertError(f"{self.codec_file}: codebooks of {books[0].shape[0]} codes")
        self.f32("codec.table", np.concatenate(books))
        self.plain("codec.first", "pre_conv.conv")
        for name in ("in", "out"):
            self.f32(f"codec.{name}", self.codec(f"pre_transformer.{name}put_proj.weight"))
            self.f32(f"codec.{name}.bias", self.codec(f"pre_transformer.{name}put_proj.bias"))

        count = 1 + max(int(k.split(".")[3]) for k in self.codec_head if k.startswith("decoder.pre_transformer.layers."))
        cfg = json.loads((self.codec_file.parent / "config.json").read_text(encoding="utf-8"))["decoder_config"]
        self.f32("codec.talk.rope", np.tile(inv_freq(need(cfg, "head_dim", "decoder_config"), cfg.get("rope_theta", 1e4)), (count, 1)))
        for i in range(count):
            at, to = f"pre_transformer.layers.{i}.", f"codec.talk.{i}."
            self.f32(to + "qkv", np.concatenate([self.codec(f"{at}self_attn.{p}_proj.weight") for p in "qkv"]))
            self.f32(to + "o", self.codec(at + "self_attn.o_proj.weight") * self.codec(at + "self_attn_layer_scale.scale")[:, None])
            self.f32(to + "gu", np.concatenate([self.codec(f"{at}mlp.{p}_proj.weight") for p in ("gate", "up")]))
            self.f32(to + "down", self.codec(at + "mlp.down_proj.weight") * self.codec(at + "mlp_layer_scale.scale")[:, None])
            self.f32(to + "norm1", self.codec(at + "input_layernorm.weight"))
            self.f32(to + "norm2", self.codec(at + "post_attention_layernorm.weight"))
        self.f32("codec.talk.norm", self.codec("pre_transformer.norm.weight"))

        for i in range(2):
            at, to = f"upsample.{i}.", f"codec.refine.{i}."
            self.upsampler(to + "up", at + "0.conv")
            self.f32(to + "depthwise", self.codec(at + "1.dwconv.conv.weight")[:, 0])
            self.f32(to + "depthwise.bias", self.codec(at + "1.dwconv.conv.bias"))
            self.f32(to + "norm", self.codec(at + "1.norm.weight"))
            self.f32(to + "norm.bias", self.codec(at + "1.norm.bias"))
            self.f32(to + "wide", self.codec(at + "1.pwconv1.weight"))
            self.f32(to + "wide.bias", self.codec(at + "1.pwconv1.bias"))
            gamma = self.codec(at + "1.gamma")
            self.f32(to + "narrow", self.codec(at + "1.pwconv2.weight") * gamma[:, None])
            self.f32(to + "narrow.bias", self.codec(at + "1.pwconv2.bias") * gamma)
        self.plain("codec.spread", "decoder.0.conv")
        for i in range(4):
            at, to = f"decoder.{i + 1}.block.", f"codec.block.{i}."
            self.snake(to + "act", at + "0")
            self.upsampler(to + "up", at + "1.conv")
            for u in range(3):
                unit, name = f"{at}{u + 2}.", f"{to}{u}."
                self.snake(name + "act1", unit + "act1")
                self.plain(name + "conv", unit + "conv1.conv")
                self.snake(name + "act2", unit + "act2")
                self.plain(name + "mix", unit + "conv2.conv")
        self.snake("codec.end", "decoder.5")
        self.plain("codec.last", "decoder.6.conv")

    # ---- the voice
    def voice(self, path: str) -> None:
        """A voice file: {"text", "codes": [frames][16], "rms", "prompt"}: what a reference says, its codes, its level, and
        the instruction phrases are spoken by ("" for none)."""
        v = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        codes = need(v, "codes", path)
        if not isinstance(codes, list) or not codes:
            raise S.ConvertError(f"{path}: expected voice frames")
        for frame in codes:
            if not isinstance(frame, list) or len(frame) != CODEBOOKS or any(
                    type(code) is not int or not 0 <= code < CODES for code in frame):
                raise S.ConvertError(f"{path}: expected {CODEBOOKS} integer codes per frame in [0, {CODES})")
        rms = float(need(v, "rms", path))
        if not 0 < rms < 1:
            raise S.ConvertError(f"{path}: a level of {rms}")
        style = v.get("prompt", "")
        self.w.add("speech.prompt", "<bos>[S0]" + (f"<ins_bos>{style}<ins_eos>" if style else ""))
        self.w.add("speech.voice.prompt", "<bos>[S0]")
        self.w.add("speech.voice.text", need(v, "text", path))
        self.w.add("speech.voice.rms", rms, "f32")
        self.f32("voice.codes", np.asarray(codes))

    def tokenizer(self) -> dict:
        rows = self.ck.t["text_encoder.embed_tokens.weight"][3][0]
        return tokenizer_kv(types.SimpleNamespace(dir=self.ck.dir, text={"vocab_size": rows}))


def build(breeze: str, voice: str) -> tuple[GGUFWriter, dict]:
    """The model's GGUF and its tokenizer's GGUF metadata."""
    m = Mouth(breeze)
    m.w.add("general.architecture", "breeze")
    m.text()
    m.talk()
    m.depth()
    m.sound()
    m.voice(voice)
    return m.w, m.tokenizer()
