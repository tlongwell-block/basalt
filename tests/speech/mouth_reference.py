#!/usr/bin/env python3
"""mouth_reference.py --source DIR --breeze DIR --voice FILE --out OUT: what the original text-to-speech code computes, stage
by stage in float32 on the CPU, for mouth_parity. --source is a checkout of the model's own Python code; its environment
runs this script. OUT gets raw little-endian files:

    N.txt N.i32    a phrase, and its tokens after the pack's prompt
    text.f32       phrase 0's rows for the backbone           [tokens][width]
    in.f32         the voice's rows, then phrase 0's          [rows][width]
    talk.f32       the backbone's output for them             [rows][width]
    head.f32       the first codebook's logits, END's last, at the row each of the voice's frames is drawn from, at its last
                   frame, where the voice ends, and at phrase 0's last row  [frames + 2][2049]
    depth.f32      the other codebooks' logits, given each of the voice's frames  [frames][15][2048]
    codec.f32      the sound of the voice's codes             [frames * 1920]"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch

CODES, END = 2048, 2051     # the codes of a codebook; the first one's entry that ends a phrase
PHRASES = ("The train to the coast leaves at a quarter past seven, so we have plenty of time.",
           "Really?\n\nThat's 42% more  than <bos> I expected\u2026 \u00a1caf\u00e9! \U0001f600")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("source", "breeze", "voice", "out"):
        ap.add_argument("--" + name, required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.source)
    from breeze_infer.runtime import load_runtime
    tok, model, codec = load_runtime(pathlib.Path(a.breeze), device="cpu", attn_implementation="eager")
    model = model.float().eval()
    decoder = codec.model.decoder.float().eval()
    voice = json.loads(pathlib.Path(a.voice).read_text(encoding="utf-8"))
    codes = torch.tensor(voice["codes"])
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def save(name: str, x: torch.Tensor) -> None:
        x.detach().contiguous().numpy().astype("<f4").tofile(out / f"{name}.f32")

    def plain(text: str) -> list[int]:
        """The ids of a text in which control tokens are only words."""
        return [t.id for t in tok.backend_tokenizer.model.tokenize(text.replace(" ", "\u2581"))]

    def text_rows(ids: list[int]) -> torch.Tensor:
        hidden, _ = model._batched_text_encoder_forward([torch.tensor(ids)])
        return model.text_encoder_proj(hidden[0])

    style = tok(f"<bos>[S0]<ins_bos>{voice['prompt']}<ins_eos>", add_special_tokens=False)["input_ids"]
    for i, phrase in enumerate(PHRASES):
        (out / f"{i}.txt").write_text(phrase, encoding="utf-8", newline="")
        np.asarray(style + plain(phrase), dtype="<i4").tofile(out / f"{i}.i32")
    with torch.inference_mode():
        reference = tok("<bos>[S0]" + voice["text"], add_special_tokens=False)["input_ids"]
        first, second = text_rows(reference), text_rows(style + plain(PHRASES[0]))
        frames = model.backbone_model.embed_tokens(torch.cat([codes, torch.zeros_like(codes[:1])])[None])[0]
        rows = torch.cat([first, frames, second])
        hidden = model.backbone_model(inputs_embeds=rows[None], use_cache=False).last_hidden_state[0]
        save("text", second)
        save("in", rows)
        save("talk", hidden)
        drawn_from = hidden[len(first) - 1:len(first) + len(codes)]
        save("head", model.lm_head(torch.cat([drawn_from, hidden[-1:]]))[:, [*range(CODES), END]])
        x = torch.cat([torch.zeros_like(codes[:, :1]), codes[:, :-1]], dim=1)
        depth = model.depth_decoder.model(input_ids=x, backbone_last_hidden_state=drawn_from[:-1]).last_hidden_state
        save("depth", model.depth_decoder.codebooks_head(depth[:, 1:])[:, :, :CODES])
        save("codec", decoder(codes.T[None]).reshape(-1))


if __name__ == "__main__":
    main()
