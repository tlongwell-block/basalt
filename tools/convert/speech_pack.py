#!/usr/bin/env python3
"""Add speech to a Mistral 5 Nano model.

Sections: `mouth/gguf`, the text-to-speech model with its voice, and `mouth/tokenizer/*` (speech_mouth.py); `ear/gguf`, the
speech-to-text model, and `ear/tokenizer/*` (speech_ear.py); `vad/gguf`, the speech detector (speech_vad.py)."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import model_sections as S  # noqa: E402
import speech_ear  # noqa: E402
import speech_mouth  # noqa: E402
import speech_vad  # noqa: E402
import tokenizer  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402

TABLES = ("vocab.json", "merges.txt", "token_type.json")
SECTIONS = {"vad/gguf", "mouth/gguf", "ear/gguf"} | {f"{m}/tokenizer/{t}" for m in ("mouth", "ear") for t in TABLES}


def copy_model(out: ModelWriter, path: str) -> None:
    model = ModelFile(path)
    if not {"meta", "gguf", "experts", "experts.layout"} <= model.sections.keys() or json.loads(model.read("meta")).get("arch") != "mistral5":
        raise S.ConvertError(f"{path}: expected a Mistral 5 Nano model")
    for name in model.names():
        if name in SECTIONS:
            continue
        out.add_file(name, *model.at(name))
        if out.entries[-1][3] != model.sections[name][2]:
            raise S.ConvertError(f"{path}: {name} checksum differs")


def add_model(out: ModelWriter, name: str, gguf, tokenizer_kv: dict) -> None:
    out.add_chunks(f"{name}/gguf", gguf.chunks())
    with tempfile.TemporaryDirectory() as d:
        tokenizer.extract_metadata(tokenizer_kv, d)
        for table in TABLES:
            out.add_file(f"{name}/tokenizer/{table}", str(pathlib.Path(d) / "tokenizer" / table))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Mistral 5 Nano .basalt file (existing speech is replaced)")
    ap.add_argument("--breeze", required=True, metavar="DIR", help="the text-to-speech checkpoint")
    ap.add_argument("--voice", required=True, metavar="FILE", help="its voice: text, codes, rms and prompt as JSON")
    ap.add_argument("--transcribe", required=True, metavar="DIR", help="the speech-to-text checkpoint")
    ap.add_argument("--vad", required=True, metavar="FILE", help="the speech detector: silero_vad_16k.safetensors")
    ap.add_argument("--out", required=True, metavar="PACK.basalt")
    ap.add_argument("--force", action="store_true", help="overwrite --out")
    a = ap.parse_args()
    target = pathlib.Path(a.out)
    if target.exists() and not a.force:
        print(f"speech_pack: {target} exists (use --force to overwrite)", file=sys.stderr)
        return 1
    try:
        partial, out = S.stage_pack(target)
        try:
            copy_model(out, a.model)
            add_model(out, "mouth", *speech_mouth.build(a.breeze, a.voice))
            add_model(out, "ear", *speech_ear.build(a.transcribe))
            out.add_chunks("vad/gguf", speech_vad.build(a.vad).chunks())
            out.close()
        except BaseException:
            out.f.close()
            partial.unlink(missing_ok=True)
            raise
    except (S.ConvertError, OSError, ValueError) as e:
        print(f"speech_pack: {e}", file=sys.stderr)
        return 1
    S.publish_pack(partial, target, a.force)
    print(f"{target}: {target.stat().st_size / 2**30:.2f} GiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
