"""The speech pack's converters on tiny checkpoints of random weights: what they fold into the weights must compute what
the checkpoint's own layers do."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_sections as S
import numpy as np
import speech_ear
import speech_mouth
import speech_pack
import speech_vad
import test_checkpoint_mistral5 as mistral
import verify_pack
from gguf_reader import GGUFFile
from model_file import HEADER_BYTES, ModelFile
from test_checkpoint_museglimmer import write_safetensors


def bf16(x: np.ndarray) -> np.ndarray:
    """The values BF16 keeps of `x`."""
    return (np.asarray(x, "<f4").view("<u4") & 0xffff0000).view("<f4")


class Weights:
    """Named random tensors, as a safetensors file stores them and as values."""

    def __init__(self, seed: int):
        self.rng, self.values, self.dtype = np.random.default_rng(seed), {}, {}

    def add(self, dtype: str, name: str, *shape: int, positive: bool = False) -> None:
        x = self.rng.standard_normal(shape).astype("<f4")
        x = np.abs(x) + np.float32(0.1) if positive else x
        self.values[name], self.dtype[name] = bf16(x) if dtype == "BF16" else x, dtype

    def __getitem__(self, name: str) -> np.ndarray:
        return self.values[name]

    def write(self, path: Path) -> None:
        raw = {k: (v.view("<u4") >> 16).astype("<u2") if self.dtype[k] == "BF16" else v for k, v in self.values.items()}
        write_safetensors(path, {k: (self.dtype[k], v.shape, v.tobytes()) for k, v in raw.items()})


class Tensors(dict):
    """A GGUF's tensors as values, [rows][cols]."""

    def __init__(self, gguf, directory: Path):
        path = directory / "read.gguf"
        gguf.write(path)
        file, raw = GGUFFile(path), path.read_bytes()
        self.metadata = file.metadata
        for t in file.tensors:
            at, n = file.data_start + t.offset, int(np.prod(t.shape))
            if t.type_name == "Q8_0":
                b = np.frombuffer(raw, np.dtype([("d", "<f2"), ("q", "i1", 32)]), n // 32, at)
                self[t.name] = (b["d"][:, None].astype("<f4") * b["q"]).reshape(t.shape[::-1])
                continue
            x = np.frombuffer(raw, "<u2" if t.type_name == "BF16" else "<f4", n, at)
            x = (x.astype("<u4") << 16).view("<f4") if t.type_name == "BF16" else x
            self[t.name] = x.reshape(t.shape[::-1])


def write_tokenizer(directory: Path, special: list[str]) -> int:
    """A BPE vocabulary of a few tokens and the bytes; returns its size."""
    tokens = [*special, *(f"<0x{b:02X}>" for b in range(256)), "\u2581", "a", "b", "\u2581a", "\u2581ab"]
    (directory / "tokenizer.json").write_text(json.dumps({
        "model": {"type": "BPE", "byte_fallback": True, "vocab": {t: i for i, t in enumerate(tokens)},
                  "merges": [["\u2581", "a"], ["\u2581a", "b"]]},
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
        "added_tokens": [{"id": i, "content": t, "special": True} for i, t in enumerate(special)]}), encoding="utf-8")
    (directory / "tokenizer_config.json").write_text("{}")
    return len(tokens)


# ---------------------------------------------------------------------------------------------------------------- fixtures

class Breeze:
    """A text-to-speech checkpoint with its codec and a voice."""

    TEXT, TALK, DEPTH, HEAD = 8, 256, 256, 4   # the widths of the three transformers, and of a head
    INNER = 256                               # what a layer's two matrices back to its width read
    CODES = speech_mouth.CODES
    STRIDES = (2, 2, 4, 3, 2, 2)              # the codec's upsamplers: two of one stride's width, four of two

    def __init__(self, directory: Path):
        self.dir, self.w, self.codec = directory, Weights(1), Weights(2)
        (directory / "audio_tokenizer").mkdir(parents=True)
        rows = write_tokenizer(directory, ["<bos>", "[S0]", "<ins_bos>", "<ins_eos>"])
        self.model(rows)
        self.sound()
        self.config = {
            "text_encoder_config": {"num_hidden_layers": 2, "head_dim": self.HEAD, "query_pre_attn_scalar": self.HEAD,
                                    "layer_types": ["sliding_attention", "full_attention"],
                                    "rope_parameters": {"full_attention": {"rope_type": "linear", "factor": 8.0, "rope_theta": 1e6}}},
            "backbone_config": {"num_hidden_layers": 1, "head_dim": self.HEAD, "rope_theta": 5e5},
            "depth_decoder_config": {"num_hidden_layers": 1, "head_dim": self.HEAD, "rope_theta": 1e4},
            "num_hidden_layers": 9, "head_dim": 2, "rope_theta": 1.0}
        self.voice = {"text": "a b", "codes": [[(16 * f + g) % self.CODES for g in range(16)] for f in range(98)], "rms": 0.05,
                      "prompt": "b"}

    def model(self, rows: int) -> None:
        def layers(at: str, count: int, width: int, norms: list[str]) -> None:
            for i in range(count):
                for name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj"):
                    self.w.add("BF16", f"{at}.layers.{i}.{name}.weight", 2 * self.HEAD, width)
                for name in ("self_attn.o_proj", "mlp.down_proj"):
                    self.w.add("BF16", f"{at}.layers.{i}.{name}.weight", width, self.INNER)
                for name in norms:
                    self.w.add("BF16", f"{at}.layers.{i}.{name}.weight", self.HEAD if name.endswith("q_norm") or name.endswith("k_norm") else width)
            self.w.add("BF16", at + ".norm.weight", width)

        both, heads = ["input_layernorm", "post_attention_layernorm"], ["self_attn.q_norm", "self_attn.k_norm"]
        layers("text_encoder", 2, self.TEXT, [f"{a}_{b}_layernorm" for a in ("pre", "post") for b in ("self_attn", "feedforward")] + heads)
        layers("backbone_model", 1, self.TALK, both + heads)
        layers("depth_decoder.model", 1, self.DEPTH, both)
        self.w.add("BF16", "text_encoder.embed_tokens.weight", rows, self.TEXT)
        self.w.add("BF16", "text_encoder_proj.weight", self.TALK, self.TEXT)
        self.w.add("BF16", "depth_decoder.model.embed_tokens.weight", 32, self.TALK)
        self.w.add("BF16", "lm_head.weight", speech_mouth.END + 1, self.TALK)
        self.w.add("BF16", "depth_decoder.model.inputs_embeds_projector.weight", self.DEPTH, self.TALK)
        self.w.add("BF16", "depth_decoder.codebooks_head.weight", 15, self.DEPTH, self.CODES + 3)

    def sound(self) -> None:
        def add(name: str, *shape: int, **kw) -> None:
            self.codec.add("F32", "decoder." + name, *shape, **kw)

        def conv(name: str, *shape: int, outputs: int | None = None) -> None:
            add(name + ".weight", *shape)
            add(name + ".bias", outputs or shape[0])

        def snake(name: str, width: int) -> None:
            add(name + ".alpha", width)
            add(name + ".beta", width)

        for g in range(16):
            part = "rvq_first.vq.layers.0" if g == 0 else f"rvq_rest.vq.layers.{g - 1}"
            add(f"quantizer.{part}._codebook.embedding_sum", self.CODES, 3)
            add(f"quantizer.{part}._codebook.cluster_usage", self.CODES, positive=True)
        for part in ("rvq_first", "rvq_rest"):
            add(f"quantizer.{part}.output_proj.weight", 5, 3, 1)
        conv("pre_conv.conv", 4, 5, 3)
        for name in ("input", "output"):
            conv(f"pre_transformer.{name}_proj", 4, 4)
        layer = "pre_transformer.layers.0."
        for name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            add(layer + name + ".weight", 4, 4)
        for name in ("input_layernorm.weight", "post_attention_layernorm.weight", "self_attn_layer_scale.scale", "mlp_layer_scale.scale"):
            add(layer + name, 4)
        add("pre_transformer.norm.weight", 4)
        for i, stride in enumerate(self.STRIDES[:2]):
            at = f"upsample.{i}."
            conv(at + "0.conv", 4, 5, stride, outputs=5)
            conv(at + "1.dwconv.conv", 5, 1, 7)
            conv(at + "1.norm", 5)
            conv(at + "1.pwconv1", 8, 5)
            conv(at + "1.pwconv2", 5, 8)
            add(at + "1.gamma", 5)
        conv("decoder.0.conv", 6, 5, 7)
        for i, stride in enumerate(self.STRIDES[2:]):
            at = f"decoder.{i + 1}.block."
            snake(at + "0", 6)
            conv(at + "1.conv", 6, 5, 2 * stride, outputs=5)
            for u in (2, 3, 4):
                snake(f"{at}{u}.act1", 5)
                conv(f"{at}{u}.conv1.conv", 5, 5, 7)
                snake(f"{at}{u}.act2", 5)
                conv(f"{at}{u}.conv2.conv", 5, 5, 1)
        snake("decoder.5", 5)
        conv("decoder.6.conv", 1, 5, 7)

    def write(self) -> tuple[str, str]:
        (self.dir / "config.json").write_text(json.dumps(self.config))
        (self.dir / "audio_tokenizer" / "config.json").write_text(json.dumps({"decoder_config": {"head_dim": 2}}))
        (self.dir / "voice.json").write_text(json.dumps(self.voice))
        self.w.write(self.dir / "model-00001-of-00001.safetensors")
        self.codec.write(self.dir / "audio_tokenizer" / "model.safetensors")
        return str(self.dir), str(self.dir / "voice.json")


class Transcribe:
    """A speech-to-text checkpoint: a layer of the encoder and one of the decoder, a head of each."""

    WIDTH = 8

    def __init__(self, directory: Path):
        self.dir, self.w = directory, Weights(3)
        directory.mkdir()
        write_tokenizer(directory, ["<|startoftranscript|>", "<|endoftext|>"])
        rope = {"rope_parameters": {"rope_type": "default", "rope_theta": 10000.0}, "num_hidden_layers": 1, "hidden_act": "silu",
                "attention_bias": False, "rms_norm_eps": 2.44140625e-10, "num_attention_heads": 8}
        self.config = {"encoder_config": {**rope, "hidden_size": 768, "conv_kernel_size": 9, "subsampling_factor": 8, "qk_norm": True,
                                          "subsampling_conv_channels": 256, "num_mel_bins": 128, "feed_forward_residual_scale": 0.5},
                       "decoder_config": {**rope, "hidden_size": 1024, "num_key_value_heads": 4, "head_dim": 128, "mlp_bias": False,
                                          "eos_token_id": 3}}
        self.encoder()
        self.decoder()

    def add(self, name: str, *shape: int, bias: bool = False, **kw) -> None:
        self.w.add("BF16", name + ".weight", *shape, **kw)
        if bias:
            self.w.add("BF16", name + ".bias", shape[0])

    def encoder(self) -> None:
        d, head = self.WIDTH, speech_ear.HEAD
        for i in (0, 2, 5):
            self.add(f"encoder.pre_encode.conv.{i}", 3, 1, 3, 3, bias=True)
        for i in (3, 6):
            self.add(f"encoder.pre_encode.conv.{i}", 3, 3, 1, 1, bias=True)
        self.add("encoder.pre_encode.out", d, 3 * speech_ear.SUBSAMPLED_BANDS, bias=True)
        at = "encoder.layers.0."
        for n in ("1", "2"):
            self.add(f"{at}norm_feed_forward{n}", d)
            for part, shape in (("gate", (12, d)), ("up", (12, d)), ("down", (d, 12))):
                self.add(f"{at}feed_forward{n}.{part}_proj", *shape, bias=True)
        for name in ("norm_self_att", "norm_conv"):
            self.add(at + name, d)
        for p in "qkv":
            self.add(f"{at}self_attn.linear_{p}", head, d)
        for p in "qk":
            self.add(f"{at}self_attn.{p}_norm", head)
        self.add(at + "self_attn.linear_out", d, head, bias=True)
        self.add(at + "conv.pointwise_conv1", 2 * d, d, 1, bias=True)
        self.add(at + "conv.depthwise_conv", d, 1, 9, bias=True)
        self.add(at + "conv.pointwise_conv2", d, d, 1, bias=True)
        self.add(at + "conv.batch_norm", d, bias=True)
        self.w.add("BF16", at + "conv.batch_norm.running_mean", d)
        self.w.add("BF16", at + "conv.batch_norm.running_var", d, positive=True)
        self.add("encoder.final_norm", d)

    def decoder(self) -> None:
        d, at = self.WIDTH, "transf_decoder._decoder."
        self.add(at + "encoder_bridge", d, d)
        for name in ("self_norm", "cross_norm", "ffn_norm"):
            self.add(f"{at}layers.0.{name}", d)
        for name in ("self_attention", "cross_attention"):
            for p in "qkvo":
                self.add(f"{at}layers.0.{name}.{p}_proj", d, d)
            for p in "qk":
                self.add(f"{at}layers.0.{name}.{p}_norm", d)
        for p in ("gate", "up", "down"):
            self.add(f"{at}layers.0.ffn.{p}_proj", d, d)
        self.add(at + "final_norm", d)
        self.add(at + "embedding.token_embedding", 8, d)

    def write(self) -> str:
        (self.dir / "config.json").write_text(json.dumps(self.config))
        self.w.write(self.dir / "model.safetensors")
        return str(self.dir)


def silero(path: Path) -> Weights:
    w = Weights(4)
    for name, shape in speech_vad.SHAPES.items():
        w.add("F32", name, *shape)
    for i, n in enumerate((128, 64, 64, 128), 1):
        w.add("F32", f"conv{i}.bias", n)
    for name, n in (("lstm_cell.bias_ih", 512), ("lstm_cell.bias_hh", 512), ("final_conv.bias", 1)):
        w.add("F32", name, n)
    w.write(path)
    return w


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.rng = np.random.default_rng(5)

    def close(self, got, want):
        np.testing.assert_allclose(got, want, rtol=2e-5, atol=2e-5)

    def rounded(self, got, want):
        """`got` is `want` with every 32 values of a row on their own grid of 127 steps to the largest."""
        got, want = got.reshape(-1, 32), want.reshape(-1, 32)
        step = np.abs(want).max(1, keepdims=True) / 127
        self.assertTrue((np.abs(got - want) <= 0.57 * step).all() and (got != want).any())


# ------------------------------------------------------------------------------------------------------------------- tests

class MouthTest(Case):
    def setUp(self):
        super().setUp()
        self.src = Breeze(self.dir / "breeze")

    def build(self) -> Tensors:
        return Tensors(speech_mouth.build(*self.src.write())[0], self.dir)

    def test_transformers(self):
        t, w = self.build(), self.src.w
        for out, at in (("text.1", "text_encoder.layers.1."), ("talk.0", "backbone_model.layers.0."), ("depth.0", "depth_decoder.model.layers.0.")):
            same = np.testing.assert_array_equal if out == "text.1" else self.rounded
            same(t[out + ".qkv"], np.concatenate([w[f"{at}self_attn.{p}_proj.weight"] for p in "qkv"]))
            same(t[out + ".o"], w[at + "self_attn.o_proj.weight"])
            same(t[out + ".gu"], np.concatenate([w[f"{at}mlp.{p}_proj.weight"] for p in ("gate", "up")]))
            same(t[out + ".down"], w[at + "mlp.down_proj.weight"])
        # the text encoder's norms are stored less one, the others' as they are
        self.close(t["text.0.norm1"], 1 + w["text_encoder.layers.0.pre_self_attn_layernorm.weight"])
        self.close(t["text.norm"], 1 + w["text_encoder.norm.weight"])
        self.close(t["talk.norm"], w["backbone_model.norm.weight"])

    def test_a_width_the_int8_products_do_not_take_is_refused(self):
        self.src.w.add("BF16", "backbone_model.layers.0.mlp.down_proj.weight", Breeze.TALK, 96)
        with self.assertRaisesRegex(S.ConvertError, "talk.0.down: rows of 96"):
            self.build()

    def test_heads(self):
        t, w = self.build(), self.src.w
        codes = Breeze.CODES
        self.assertEqual(t["talk.head"].shape, (codes + 1, Breeze.TALK))
        np.testing.assert_array_equal(t["talk.head"][-1], w["lm_head.weight"][speech_mouth.END])
        np.testing.assert_array_equal(t["talk.head"][:-1], w["lm_head.weight"][:codes])
        depth = t["depth.head"].reshape(15, codes, Breeze.DEPTH)
        np.testing.assert_array_equal(depth[3, 7], w["depth_decoder.codebooks_head.weight"][3, :, 7])

    def test_each_transformer_has_its_own_rotation(self):
        t = self.build()
        # the backbone's is its own config's; the fields of the same names at the top are not
        self.close(t["talk.rope"], [[1, 5e5 ** -0.5]])
        self.close(t["text.rope"], [[1, 1e4 ** -0.5], [1 / 8, 1e6 ** -0.5 / 8]])

    def test_llama3_rotation(self):
        scaling = {"rope_type": "llama3", "factor": 32.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                   "original_max_position_embeddings": 1024}
        plain, scaled = speech_mouth.inv_freq(64, 5e5), speech_mouth.inv_freq(64, 5e5, scaling)
        turns = 1024 * plain / (2 * np.pi)
        fast, slow = turns > 4, turns < 1
        self.close(scaled[fast], plain[fast])
        np.testing.assert_allclose(scaled[slow], plain[slow] / 32, rtol=1e-5)
        between = ~fast & ~slow
        self.assertTrue(between.any() and (scaled[between] < plain[between]).all() and (scaled[between] > plain[between] / 32).all())
        with self.assertRaises(S.ConvertError):
            speech_mouth.inv_freq(64, 5e5, {"rope_type": "yarn"})

    def test_codebooks(self):
        t, c = self.build(), self.src.codec
        table = t["codec.table"].reshape(16, Breeze.CODES, 5)
        for g, part, layer in ((0, "rvq_first", 0), (4, "rvq_rest", 3)):
            at = f"decoder.quantizer.{part}."
            book = c[f"{at}vq.layers.{layer}._codebook.embedding_sum"][9] / c[f"{at}vq.layers.{layer}._codebook.cluster_usage"][9]
            self.close(table[g, 9], c[at + "output_proj.weight"][:, :, 0] @ book)

    def test_convolution(self):
        t, w = self.build(), self.src.codec["decoder.decoder.0.conv.weight"]     # [outputs][inputs][taps]
        x = self.rng.standard_normal((7, w.shape[1]))                            # the last seven steps
        self.close(t["codec.spread"] @ x.reshape(-1), np.einsum("oit,ti->o", w, x))

    def test_upsamplers(self):
        t = self.build()
        for i, stride in enumerate(Breeze.STRIDES):
            at, out = (f"decoder.upsample.{i}.0.conv", f"codec.refine.{i}.up") if i < 2 else (f"decoder.decoder.{i - 1}.block.1.conv", f"codec.block.{i - 2}.up")
            w = self.src.codec[at + ".weight"]                                   # [inputs][outputs][taps * stride]
            taps, steps = w.shape[2] // stride, 5
            x = self.rng.standard_normal((steps, w.shape[0]))
            y = np.zeros((steps * stride + w.shape[2], w.shape[1]))
            for s in range(steps):
                y[s * stride:s * stride + w.shape[2]] += np.einsum("i,iok->ko", x[s], w)
            last = steps - 1
            with self.subTest(out):
                self.close(t[out] @ x[steps - taps:].reshape(-1), y[last * stride:(last + 1) * stride].reshape(-1))

    def test_layer_scales(self):
        t, c = self.build(), self.src.codec
        x, at = self.rng.standard_normal(4), "decoder.pre_transformer.layers.0."
        self.close(t["codec.talk.0.o"] @ x, (c[at + "self_attn.o_proj.weight"] @ x) * c[at + "self_attn_layer_scale.scale"])
        self.close(t["codec.talk.0.down"] @ x, (c[at + "mlp.down_proj.weight"] @ x) * c[at + "mlp_layer_scale.scale"])
        x, at = self.rng.standard_normal(8), "decoder.upsample.1.1."
        self.close(t["codec.refine.1.narrow"] @ x + t["codec.refine.1.narrow.bias"],
                   (c[at + "pwconv2.weight"] @ x + c[at + "pwconv2.bias"]) * c[at + "gamma"])

    def test_voice(self):
        t = self.build()
        np.testing.assert_array_equal(t["voice.codes"], self.src.voice["codes"])    # every frame of it
        self.assertEqual(t.metadata["speech.prompt"], "<bos>[S0]<ins_bos>b<ins_eos>")
        self.assertEqual(t.metadata["speech.voice.text"], "a b")
        self.assertAlmostEqual(t.metadata["speech.voice.rms"], 0.05)
        self.src.voice["prompt"] = ""
        self.assertEqual(self.build().metadata["speech.prompt"], "<bos>[S0]")

    def test_a_voice_that_does_not_fit_is_refused(self):
        good = self.src.voice
        for change in ({"codes": [[0] * 15]}, {"codes": [[Breeze.CODES] * 16]}, {"codes": [[-1] * 16]},
                       {"codes": [[0.5] * 16]}, {"codes": [[1] * 16, []]}, {"rms": 0}, {"text": None}):
            self.src.voice = {**good, **change}
            with self.subTest(change), self.assertRaises(S.ConvertError):
                self.build()


class EarTest(Case):
    LAYER = "encoder.layers.0."

    def setUp(self):
        super().setUp()
        self.src = Transcribe(self.dir / "transcribe")

    def build(self) -> Tensors:
        return Tensors(speech_ear.build(self.src.write())[0], self.dir)

    def test_the_fp8_scales_are_left_out(self):
        want = self.build()
        extra = Weights(6)
        extra.add("F32", "0.conv.pointwise_conv1", 1)
        extra.write(self.src.dir / "fp8_scales.safetensors")
        got = self.build()
        self.assertEqual(list(got), list(want))
        for name in want:
            np.testing.assert_array_equal(got[name], want[name])

    def test_another_file_beside_the_model_is_refused(self):
        extra = Weights(6)
        extra.add("F32", "encoder.more.weight", 1)
        extra.write(self.src.dir / "more.safetensors")
        with self.assertRaisesRegex(S.ConvertError, "more.safetensors"):
            self.build()

    def test_another_shape_is_refused(self):
        for part, key, value in (("encoder_config", "conv_kernel_size", 31), ("decoder_config", "head_dim", 64),
                                 ("encoder_config", "rope_parameters", {"rope_type": "default", "rope_theta": 1e6})):
            old = self.src.config[part][key]
            self.src.config[part][key] = value
            with self.subTest(key), self.assertRaisesRegex(S.ConvertError, key):
                self.build()
            self.src.config[part][key] = old

    def test_batch_norm(self):
        t, w, at = self.build(), self.src.w, self.LAYER + "conv."
        x = self.rng.standard_normal((Transcribe.WIDTH, 9))
        y = np.einsum("ct,ct->c", w[at + "depthwise_conv.weight"][:, 0], x) + w[at + "depthwise_conv.bias"]
        norm = at + "batch_norm."
        want = (y - w[norm + "running_mean"]) / np.sqrt(w[norm + "running_var"] + 1e-5) * w[norm + "weight"] + w[norm + "bias"]
        self.close(np.einsum("ct,ct->c", t["enc.0.conv.reach"], x) + t["enc.0.conv.reach.bias"][0], want)

    def test_half_feed_forward(self):
        t, w, at = self.build(), self.src.w, self.LAYER + "feed_forward2."
        x = self.rng.standard_normal(12)
        self.close(t["enc.0.ff2.down"] @ x + t["enc.0.ff2.down.bias"][0], 0.5 * (w[at + "down_proj.weight"] @ x + w[at + "down_proj.bias"]))
        self.assertEqual(speech_ear._halved(np.array([0x3f80, 0xc040, 0x8000, 0x0001, 0x80ff], "<u2")).tolist(), [0x3f00, 0xbfc0, 0x8000, 0, 0x8000])

    def test_padded_heads(self):
        """Rotated and normalised, a padded head's scores and output are the checkpoint's."""
        t, w, at = self.build(), self.src.w, self.LAYER + "self_attn."
        head, padded, d = speech_ear.HEAD, speech_ear.HEAD_PADDED, Transcribe.WIDTH

        def rotated(x: np.ndarray, freqs: np.ndarray) -> np.ndarray:
            half = len(x) // 2
            c, s = np.cos(3 * freqs), np.sin(3 * freqs)
            return np.concatenate([x[:half] * c - x[half:] * s, x[half:] * c + x[:half] * s])

        def score(q, k, q_norm, k_norm, freqs):
            q, k = (x / np.sqrt(np.mean(x * x)) * n for x, n in ((q, q_norm), (k, k_norm)))
            return q @ rotated(k, freqs) / np.sqrt(len(q))

        x, y = self.rng.standard_normal((2, d))
        q, k, v = t["enc.0.att.qkv"].reshape(3, padded, d)
        want = score(w[at + "linear_q.weight"] @ x, w[at + "linear_k.weight"] @ y, w[at + "q_norm.weight"], w[at + "k_norm.weight"],
                     10000.0 ** (-np.arange(0, head, 2) / head))
        got = score(q @ x, k @ y, t["enc.0.att.q_norm"][0], t["enc.0.att.k_norm"][0], t["enc.rope"][0])
        self.close(got, want)
        self.close(t["enc.0.att.o"] @ (v @ y), w[at + "linear_out.weight"] @ (w[at + "linear_v.weight"] @ y))

    def test_flattened_bands(self):
        t, w = self.build(), self.src.w["encoder.pre_encode.out.weight"]
        x = self.rng.standard_normal((3, speech_ear.SUBSAMPLED_BANDS))       # [channels][bands]
        self.close(t["sub.flat"] @ x.T.reshape(-1), w @ x.reshape(-1))

    def test_tokens(self):
        kv = speech_ear.build(self.src.write())[1]
        self.assertEqual(kv["tokenizer.ggml.tokens"][257:], ["<0xFF>", "\u0120", "a", "b", "\u0120a", "\u0120ab"])
        self.assertEqual(kv["tokenizer.ggml.token_type"], [3] * 2 + [6] * 256 + [1] * 5)
        self.assertEqual(kv["tokenizer.ggml.merges"], ["\u0120 a", "\u0120a b"])


class VadTest(Case):
    def test_layers(self):
        w = silero(self.dir / "vad.safetensors")
        t = Tensors(speech_vad.build(str(self.dir / "vad.safetensors")), self.dir)
        x = self.rng.standard_normal((3, 128))                                     # three steps of the second convolution's input
        self.close(x.reshape(-1) @ t["conv.1"], np.einsum("oct,tc->o", w["conv2.weight"], x))
        self.close(t["conv.1.bias"], w["conv2.bias"])
        x, h = self.rng.standard_normal((2, 128))
        self.close(np.concatenate([x, h]) @ t["cell"] + t["cell.bias"],
                   w["lstm_cell.weight_ih"] @ x + w["lstm_cell.bias_ih"] + w["lstm_cell.weight_hh"] @ h + w["lstm_cell.bias_hh"])

    def test_short_bias_cannot_broadcast_over_the_cell(self):
        path = self.dir / "vad.safetensors"
        w = silero(path)
        w.add("F32", "lstm_cell.bias_ih", 1)
        w.write(path)
        with self.assertRaisesRegex(S.ConvertError, "bias_ih"):
            speech_vad.build(str(path))

    def test_another_shape_is_refused(self):
        with mock.patch.dict(speech_vad.SHAPES, {"conv1.weight": [128, 65, 3]}):
            silero(self.dir / "vad.safetensors")                                   # the 8 kHz network's
        with self.assertRaisesRegex(S.ConvertError, "conv1.weight"):
            speech_vad.build(str(self.dir / "vad.safetensors"))


class PackTest(Case):
    def setUp(self):
        super().setUp()
        self.ear = Transcribe(self.dir / "transcribe")
        breeze, voice = Breeze(self.dir / "breeze").write()
        silero(self.dir / "vad.safetensors")
        self.pack = self.dir / "out" / "speech.basalt"
        self.pack.parent.mkdir()
        self.release = self.dir / "release"
        self.model = self.dir / "text.basalt"
        mistral.make_release(self.release, self.rng)
        result = mistral.convert(self.release, self.model)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.words = ["speech_pack.py", "--model", str(self.model), "--breeze", breeze, "--voice", voice,
                      "--transcribe", self.ear.write(),
                      "--vad", str(self.dir / "vad.safetensors"), "--out", str(self.pack)]

    def run_tool(self, *more: str) -> tuple[int, str]:
        err = io.StringIO()
        with mock.patch.object(sys, "argv", self.words + list(more)), contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            return speech_pack.main(), err.getvalue()

    def test_sections(self):
        self.assertEqual(self.run_tool(), (0, ""))
        pack = ModelFile(str(self.pack))
        tables = [f"tokenizer/{t}" for t in speech_pack.TABLES]
        text = ModelFile(str(self.model))
        self.assertCountEqual(pack.names(), text.names() + ["vad/gguf"] + [f"{m}/{s}" for m in ("mouth", "ear") for s in ["gguf", *tables]])
        for name in text.names():
            self.assertEqual(pack.read(name), text.read(name))
        args = [str(self.pack), "--checkpoint", str(self.release), "--workers", "2"]
        self.assertEqual(verify_pack._main(args), 0)
        with self.pack.open("r+b") as f:
            f.seek(pack.section("vad/gguf")[0])
            f.write(b"BAD!")
        self.assertEqual(verify_pack._main(args), 1)
        self.assertEqual(self.run_tool("--force"), (0, ""))
        with self.pack.open("r+b") as f:
            header = f.read(HEADER_BYTES)
            f.seek(0)
            f.write(header.replace(b"vad/gguf", b"bad/gguf"))
        self.assertEqual(verify_pack._main(args), 1)
        self.assertEqual(self.run_tool("--force"), (0, ""))
        pack = ModelFile(str(self.pack))
        self.assertTrue(all(pack.verify(name) for name in pack.names()))
        self.assertEqual(json.loads(pack.read("ear/tokenizer/vocab.json"))["\u0120ab"], 262)
        self.assertEqual(json.loads(pack.read("mouth/tokenizer/vocab.json"))["\u0120ab"], 264)
        self.assertEqual([p.name for p in self.pack.parent.iterdir()], [self.pack.name])

    def test_a_pack_that_exists_stays_without_force(self):
        self.pack.write_bytes(b"mine")
        code, err = self.run_tool()
        self.assertEqual((code, self.pack.read_bytes()), (1, b"mine"))
        self.assertIn("--force", err)
        self.assertEqual(self.run_tool("--force"), (0, ""))
        self.assertIn("vad/gguf", ModelFile(str(self.pack)).names())

    def test_damaged_source_is_not_rehashed_as_good(self):
        model = ModelFile(str(self.model))
        with self.model.open("r+b") as f:
            f.seek(model.section("experts")[0])
            f.write(b"BAD!")
        self.assertIn("checksum differs", self.run_tool()[1])
        self.assertFalse(self.pack.exists())

    def test_a_failure_leaves_no_file(self):
        self.ear.config["encoder_config"]["conv_kernel_size"] = 31
        self.ear.write()
        code, err = self.run_tool()
        self.assertEqual(code, 1)
        self.assertIn("conv_kernel_size", err)
        self.assertEqual(list(self.pack.parent.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
