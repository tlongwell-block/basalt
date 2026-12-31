# Flash-Next packs

## Flash-Next NVFP4 pack

The official file is NVIDIA's checkpoint ([nvidia/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4),
revision `fc694b54`) with dense projections as Q6_K. The converter reads the safetensors directly: experts move bit for bit, dense
tensors are quantized once from BF16.

```sh
hf download nvidia/Qwen3.8-Flash-Next-NVFP4 --revision fc694b54 --local-dir nvidia

# 6-bit dense (the official file)
python3 tools/convert/convert.py --sections-from Qwen3.8-FN-UD-Q4_K_XL.basalt --checkpoint nvidia \
    --out Qwen3.8-FN-NVIDIA-NVFP4.basalt --name "Qwen3.8-Flash-Next NVIDIA-NVFP4"

# 8-bit dense variant
python3 tools/convert/convert.py --sections-from Qwen3.8-FN-UD-Q4_K_XL.basalt --checkpoint nvidia --dense-q8-0 \
    --out Qwen3.8-FN-NVIDIA-NVFP4-Q8.basalt --name "Qwen3.8-Flash-Next NVIDIA-NVFP4"
```

`--mtp-dense FILE` (the `mtp/dense` bytes of an official NVFP4, UD-IQ1_M, UD-IQ2_XS or UD-IQ3_XXS pack) swaps in a tuned drafter layer; the converter
records it in `meta.mtp.dense`. The base's vocabulary must be NVIDIA's.

## Flash-Next QAD pack

An alternative to the NVFP4 pack, from NVIDIA's quantization-aware distillation export
([nvidia/Qwen3.8-Flash-Next-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4-QAD)): lower PPL, further from
BF16, no faster ([measured](../precision/qwen38-flash-next.md#qad-checkpoint)). The routed experts keep their NVFP4 codes and
scales; the MXFP8 projections and NVFP4 shared experts become Q6_K (Q8_0 where rows are not whole blocks), the indexer and
GDN a/b rows BF16, the FP8 n-gram shards Q8_0. The drafter and the vision tower come from a base pack.

```sh
hf download nvidia/Qwen3.8-Flash-Next-NVFP4-QAD --local-dir qad
python3 tools/convert/convert.py --sections-from Qwen3.8-FN-NVFP4.basalt --checkpoint qad \
    --out Qwen3.8-FN-NVFP4-QAD.basalt --name "Qwen3.8-Flash-Next NVFP4-QAD"
```

## Flash-Next FP4-Local pack

`--checkpoint` also reads Model Optimizer's FP4-Local layout, as in
[nvidia/Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local): the shards sit in `tensors/`,
the routed experts' scales are CSF stream pairs (`weight_scale.nvfp4_csf_fixed`, `weight_scale.nvfp4_csf_exceptions`), the
projections are MXFP8, the norm weights F32 and the n-gram table NVFP4.

- **Experts:** each CSF pair decodes to the UE4M3 scales bit for bit; codes and scales then move as in the NVFP4 pack.
- **Projections:** MXFP8 values (E4M3 codes, one E8M0 scale per 32) widen to f32 exactly, then become Q6_K (Q8_0 where rows
  are not whole blocks), or BF16 where the engine reads BF16, as in the QAD pack.
- **N-gram table:** E2M1 code × UE4M3 block scale × `weight_scale_2`, stored as Q8_0 (one rounding).
- **Drafter and vision:** copied from the base pack.

```sh
hf download nvidia/Qwen3.8-Flash-Next-FP4-Local --revision b9ce18a6 --local-dir fp4-local
python3 tools/convert/convert.py --sections-from Qwen3.8-FN-NVFP4.basalt --checkpoint fp4-local \
    --out Qwen3.8-FN-FP4-Local.basalt --name "Qwen3.8-Flash-Next FP4-Local"
```

## Flash-Next EXL3 pack

From an ExLlamaV3 checkpoint ([Qwen3.8-Flash-Next-exl3](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3) on Hugging Face).
The routed experts keep their trellis words and fp16 `suh` / `svh` vectors; every other tensor is rebuilt in double and
stored once ([precision](../precision/exl3.md)). The tokenizer, drafter and vision come from the base pack, which must be
of the same model; so does the n-gram table unless the checkpoint has `ngram_embedding.safetensors`.

```sh
python3 tools/convert/convert.py --sections-from Qwen3.8-FN-NVFP4-DQ8.basalt --exl3 DIR --out Qwen3.8-FN-EXL3.basalt
```

The tokenizer section, and with it the chat template, is the base pack's. A tuned template of the same model goes in with
`--chat-template FILE`: it is written as `tokenizer/chat_template.jinja`, repeated in `tokenizer.chat_template`, and its
digest recorded in the pack's metadata. The tokenizer and vocabulary are still the base's.

`experts.layout` v5 types are `160 + 2K` (K = 1 to 8, 1.5, 2.5, 3.5); a blob is the gate, up and down trellises, then
their six fp16 vectors.

With `ngram_embedding.safetensors` in `DIR`, `per_layer_token_embd.weight` has type `180 + K` (K = 1 to 8): rows of 160
values, `2 + 20K` bytes each (an fp16 scale and 160 steps of K bits), and `per_layer_token_embd.head_bias` (F16, 160 x 16)
holds the heads' biases. `--ngram-from-base` keeps the base pack's table instead; `meta.exl3.n_gram_table` says which.

## Agnes-3.1-Pro pack

[Agnes-AI/Agnes-3.1-Pro](https://huggingface.co/Agnes-AI/Agnes-3.1-Pro) (revision `dee00f89`) is a BF16 checkpoint of the
same architecture with 56 layers, longer context through YaRN and no drafter. No base pack is needed: the tokenizer,
the metadata and the vision tower come from the checkpoint. The routed experts are encoded to NVFP4, the dense projections
become Q6_K, and `--ple-q bf16` keeps the n-gram table's BF16 rows byte for byte.

```sh
hf download Agnes-AI/Agnes-3.1-Pro --revision dee00f89ec797912d6edc350e737b75887aa23d1 --local-dir agnes
python3 tools/convert/convert.py --checkpoint agnes --ple-q bf16 --expert-device cuda \
    --out Agnes-3.1-Pro-NVFP4.basalt --name "Agnes-3.1-Pro NVFP4"
```

The checkpoint's `rope_scaling` goes into the pack as `qwen4exp.rope.scaling.*`, which the engine reads at load.

`data/profiles/qwen4exp-56x512.prof` is Flash-Next's expert ranking over the 56 layers: each layer has the ranking of the
Flash-Next layer it came from (24 to 31 are 20 to 23 twice, 32 to 55 are 24 to 47).

Flash-Next's DFlash 2 drafter ([incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2))
drafts for it once the drafter reads the layers its own became. In its `config.json`, set `target_layer_ids` to
`[5, 15, 33, 43, 53]` (from `[5, 15, 25, 35, 45]`) and `num_target_layers` to 56, then add it to the pack:

```sh
python3 tools/convert/convert.py --drafter dflash2 --drafter-hc-mean --into Agnes-3.1-Pro-NVFP4.basalt --undo-dir undo
```

With the ids unchanged the pack still loads, but on `basalt-bench`'s structured prompts 31% of the drafts are accepted
instead of 97%, and decode is slower than with no drafter.

## Scaled FP8 embedding tables

The reader accepts `per_layer_token_embd.weight` stored as F8_E4M3 (type 44) with one byte per value.
Set `basalt.ple.scale` in `meta.gguf_kv` to the table's positive, finite FP32 scale. The host multiplies
each decoded value by that scale for both direct reads and in-memory lookups. The reader rejects
a missing or invalid scale. This setting is independent of the expert projections and their scales.
