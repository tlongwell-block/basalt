"""Stage-by-stage reference outputs of the speech-to-text model, from its transformers implementation.

    python tests/speech/ear_reference.py --model DIR --out OUT [--language en] [--dtype float32] CLIP.wav...

DIR holds the original checkpoint (config.json, model.safetensors, tokenizer.json, processor_config.json). A clip is a
mono 16 kHz WAV file of at most 35 s. For each clip OUT/<clip name>/ gets raw little-endian files, float32 unless named
otherwise:

    pcm.f32        the samples                          [samples]
    mel.f32        the normalised features              [frames][128]
    subsample.f32  the subsampler's rows                [rows][768]
    layer.N.f32    each encoder layer's output          [rows][768]
    encoder.f32    the encoder's output                 [rows][768]
    tokens.i32     the prompt, then the greedy tokens   [prompt + tokens]
    logits.f32     the logits after each of them        [prompt + tokens][16384]
    text.txt       the transcript
    language.txt   --language

Rows past the clip's end are left out: they are zero or masked in the reference."""
import argparse
import pathlib

import numpy as np
import soundfile
import torch
from transformers import AutoModelForSpeechSeq2Seq, CohereAsrFeatureExtractor, PreTrainedTokenizerFast


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--language", default="en", help="a language code, or unklang to detect it")
    ap.add_argument("--dtype", default="float32", choices=("float32", "bfloat16"))
    ap.add_argument("clips", nargs="+")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    dtype = getattr(torch, a.dtype)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(a.model, dtype=dtype).eval()
    features = CohereAsrFeatureExtractor.from_pretrained(a.model)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(a.model)
    prompt = [model.config.decoder_start_token_id] + tokenizer.convert_tokens_to_ids(
        ["<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|verbatim|>", f"<|{a.language}|>"])
    encoder = model.model.encoder
    for clip in a.clips:
        out = pathlib.Path(a.out) / pathlib.Path(clip).stem
        out.mkdir(parents=True, exist_ok=True)

        def save(name, x):
            x.detach().float().contiguous().numpy().astype("<f4").tofile(out / f"{name}.f32")

        pcm, rate = soundfile.read(clip, dtype="float32")
        if rate != 16000 or pcm.ndim != 1 or len(pcm) > 35 * rate:
            raise SystemExit(f"{clip}: not a mono 16 kHz clip of at most 35 s")
        save("pcm", torch.from_numpy(pcm))
        batch = features(pcm, sampling_rate=rate, return_tensors="pt")
        mel, mask = batch["input_features"], batch["attention_mask"]
        frames = int(mask.sum())
        rows = -(-frames // model.config.encoder_config.subsampling_factor)
        save("mel", mel[0, :frames])
        hooks = [encoder.subsampler.register_forward_hook(lambda m, i, o: save("subsample", o[0, :rows]))]
        for n, layer in enumerate(encoder.layers):
            hooks.append(layer.register_forward_hook(
                lambda m, i, o, n=n: save(f"layer.{n}", (o[0] if isinstance(o, tuple) else o)[0, :rows])))
        encoded = encoder(input_features=mel.to(dtype), attention_mask=mask)
        for h in hooks:
            h.remove()
        save("encoder", encoded.last_hidden_state[0, :rows])
        limit = min(1024, 25 + int(25 * len(pcm) / rate))
        ids = model.generate(input_features=mel.to(dtype), attention_mask=mask, decoder_input_ids=torch.tensor([prompt]),
                             max_new_tokens=limit, do_sample=False)[0].tolist()
        np.asarray(ids, dtype="<i4").tofile(out / "tokens.i32")
        save("logits", model(input_features=mel.to(dtype), attention_mask=mask, decoder_input_ids=torch.tensor([ids])).logits[0])
        text = tokenizer.decode(ids, skip_special_tokens=True).strip()
        (out / "text.txt").write_text(text, encoding="utf-8")
        (out / "language.txt").write_text(a.language, encoding="utf-8")
        print(f"{out.name}: {frames} frames, {rows} rows, {len(ids) - len(prompt)} tokens: {text}", flush=True)


if __name__ == "__main__":
    main()
