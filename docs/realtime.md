# Realtime voice

The [Mistral 5 Nano](models/mistral5.md) server can transcribe speech and
speak its replies alongside ordinary text requests. The WebSocket implements
the audio and function-call subset of the OpenAI Realtime protocol. Both
directions use mono signed 16-bit little-endian PCM at 24 kHz.

## Build a speech pack

Start with a [Mistral 5 Nano pack](models/mistral5.md#pack). The
[converter](../tools/convert/speech_pack.py) writes a new file containing the
original sections and nine speech sections. Allow disk space for the entire
output. Use the original speech checkpoints with their configuration and
tokenizer files.

- `--breeze` takes the Breeze checkpoint directory. Keep the codec under
  `audio_tokenizer/`, including its `config.json` and `model.safetensors`.
- `--voice` takes a UTF-8 JSON file for a reference utterance. Supply its
  transcript as `text`, its Breeze codec output as `codes` (one array of 16
  integers from 0 through 2047 per frame), and its level as `rms` (strictly
  between 0 and 1). An optional `prompt` string sets the speaking style.
  The converter expects precomputed codes and cannot read a WAV directly.
- `--transcribe` takes the Cohere Transcribe 2.0 Nano checkpoint directory
  with the original BF16 weights. The converter ignores `fp8_scales.safetensors`.
- `--vad` takes the 16 kHz detector weights. In the `silero-vad` 6.3 package
  the file is `silero_vad/data/silero_vad_16k.safetensors`.

From the repository root, substitute your paths and run the following.

```sh
uv run python tools/convert/speech_pack.py \
  --model models/Mistral-5-Nano-Preview-MXFP4.basalt \
  --breeze models/breeze --voice models/breeze/voice.json \
  --transcribe models/transcribe --vad models/silero_vad_16k.safetensors \
  --out models/voice.basalt
```

The converter checks each copied section against its original checksum.
It replaces any previous speech sections. Use `--force` to overwrite an
existing destination. To verify all section hashes and compare the text and
vision weights with the original Mistral release, run
`python3 tools/convert/verify_pack.py models/voice.basalt --checkpoint ./Mistral-5-Nano-Preview`.
The verifier checks speech section presence and integrity. It does not
rebuild the speech models from their source checkpoints.

## Serve and connect

Run `bin/basalt serve models/voice.basalt` or set `model` to this file in a
[single-model configuration](configuration/index.md). Serving automatically
loads the speech sections on the main GPU, leaving about 5 GiB less for
cached experts. Use the original model for text alone.

- One voice session owns the microphone and speaker at a time. The socket
  accepts spoken input only. Send typed messages to the regular chat API.
- Each reply uses a normal text slot. The connection releases it between
  replies. Allow five slots for four simultaneous text streams and a reply.
- A voice reply has priority over waiting text prompts until its text is
  written. It gives up priority if it must wait for resources. Running
  streams continue.
- The engine cannot sleep while speech is loaded. Leave `idle-sleep` off.
- Two-GPU operation with speech is untested.

Upgrade `GET /v1/realtime` over HTTP/1.1. Use the same authorization header
as chat. Browser origins must be allowed. A second connection gets 409.
Unavailable speech gets 404. Send JSON text messages up to 2 MiB, enough
for 30 seconds of audio in one event.
The server closes a connection that sends nothing for 60 seconds, and its
conversation ends. With manual input, send any event or a ping before then.

## A turn

The official Python SDK can use the same base URL and key as chat. This
example takes raw 24 kHz PCM on disk and writes the assistant's audio to a
second file. Set `OPENAI_API_KEY` and substitute your port and model name.


```python
import base64
from openai import OpenAI

with OpenAI(base_url="http://127.0.0.1:8080/v1") as client:
    with client.realtime.connect(model="voice") as ws:
        ws.session.update(session={"type": "realtime", "audio": {"input": {"turn_detection": None}}})
        with open("question.pcm", "rb") as mic:
            while block := mic.read(48000):
                ws.input_audio_buffer.append(audio=base64.b64encode(block).decode())
        ws.input_audio_buffer.commit()
        ws.response.create()
        with open("answer.pcm", "wb") as speaker:
            for event in ws:
                if event.type == "error":
                    raise RuntimeError(event.error.message)
                if event.type == "response.output_audio.delta":
                    speaker.write(base64.b64decode(event.delta))
                if event.type == "response.done":
                    break
```


1. Read `session.created`. A `session.update` can set `instructions`, flat
   function declarations in `tools` (type, name, description, parameters)
   and `audio.input.turn_detection`. Output is audio with a transcript. The
   voice comes from the pack. Both formats are `{"type":"audio/pcm","rate":24000}`.
2. Send `input_audio_buffer.append` with base64 PCM in `audio`. The server
   resamples continuously to 16 kHz for the detector and transcriber. With
   the default `{"type":"server_vad"}`, speech starts after two voiced
   32 ms frames and ends after eight quiet frames. The server commits and
   replies automatically, splitting continuous speech every 30 seconds.
   With null turn detection, commit at most 30 seconds at a time with
   `input_audio_buffer.commit`, then send `response.create` to request a reply.
   Use `input_audio_buffer.clear` to discard uncommitted audio.
3. Match `input_audio_buffer.committed` to
   `conversation.item.input_audio_transcription.completed` by `item_id`.
   Track `response.id` in `response.created`. Play each
   `response.output_audio.delta` in order and keep its `item_id` for
   truncation. Completed phrases have `response.output_audio_transcript.delta`
   events with cumulative `audio_end_ms`. Check `response.status` in
   `response.done`. Playback may still be in progress.
4. On `input_audio_buffer.speech_started` or manual interruption, stop local
   playback and discard queued samples. Send `response.cancel` for manual
   cancellation. Before committing new speech send
   `{"type":"conversation.item.truncate","item_id":"…","content_index":0,"audio_end_ms":420}`
   with the **played** duration of the interrupted item. Only whole phrases
   ending within that duration survive. An interrupted generation without
   a cursor contributes no speech. Completed replies count as fully heard
   unless truncated. The client must send its cursor promptly, before the
   next reply starts.
5. Collect `response.function_call_arguments.done` events with `call_id`,
   `name` and JSON-string `arguments`. The client decides which calls to
   execute. After completion send one `conversation.item.create` per call
   with `item` containing `type: function_call_output`, `call_id` and string
   `output`. Send `response.create` once after all results to resume.
   New speech abandons unresolved calls. Invalid events return `error`.

The punctuation `。！？` ends a phrase even without following spaces.
Long sentences split at a comma, then whitespace, then a Unicode character
boundary. Each phrase uses at most 192 UTF-8 bytes before token merging.
Use a pack whose speaker and style prefix fits the remaining 64 tokens.
Transcript deltas concatenate directly, including spaces between phrases.

## Checking coexistence

Use `tools/check_realtime.py --help` from the test environment against a
loopback endpoint. Each run collects one wave. Keep the server configuration,
power limit, expert placement and fixture fixed. Allow a slot for voice
alongside the text clients. Compare cold runs in ABBA order for each pair
of modes at each stream count. Compare stock and candidate without speech
first, then compare unloaded with idle and idle with talking. Record the
launch command and engine placement log alongside each JSON result.

Use a public or synthetic 24 kHz mono PCM16 WAV asking for a sustained spoken explanation.
The talking run starts concurrent text requests at first audio. Inspect the
audio timestamps and common text interval. Discard trials without sustained
overlap. Client chunk gaps measure delivery, not individual token times.
The audio gap estimate assumes immediate playback and no startup buffer.
Compare output hashes, server timings, first chunk latency, throughput
and gaps. Run the standard engine benchmarks separately.
