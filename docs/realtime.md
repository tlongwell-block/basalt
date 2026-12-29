# Realtime voice

The [Mistral 5 Nano](models/mistral5.md) server can transcribe speech and
speak its replies alongside ordinary text requests. The WebSocket implements
a subset of the realtime protocol.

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
Unavailable speech gets 404. Send JSON text messages up to 256 KiB.
The server closes a connection that sends nothing for 60 seconds, and its
conversation ends. With manual input, send any event or a ping before then.

## A turn

1. Wait for `session.created`. Send `session.update` with a `session` object
   to change `instructions`, `tools` (chat function declarations) or
   `turn_detection` (default `{"type":"server_vad"}`, or null for manual).
2. Send `input_audio_buffer.append` with `audio` containing base64 mono
   signed little-endian 16-bit PCM at 16 kHz. The server feeds the detector
   in 512-sample frames. Speech starts after two voiced frames and ends
   after eight quiet frames. It commits automatically at the end or after
   30 seconds. Manual input needs `input_audio_buffer.commit` and has the
   same duration limit. Use `input_audio_buffer.clear` to discard input.
3. A commit starts transcription and a reply automatically. Read
   `conversation.item.input_audio_transcription.completed` for the transcript.
   Empty speech produces no reply. Track the `item_id` in `response.created`.
   Play `response.output_audio.delta` events in order. Their `delta` is
   base64 mono PCM16LE at **24 kHz**. Each completed phrase has a
   `response.output_audio_transcript.delta` with its text and cumulative
   `audio_end_ms`. A `response.done` ends generation. Playback may still be
   in progress. Reconnect after a server restart or a full conversation.
4. On `input_audio_buffer.speech_started` or manual interruption, stop local
   playback and discard queued samples. Send `response.cancel` for manual
   cancellation. Before committing new speech send
   `{"type":"conversation.item.truncate","item_id":"…","audio_end_ms":420}`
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

Use a public or synthetic mono WAV asking for a sustained spoken explanation.
The talking run starts concurrent text requests at first audio. Inspect the
audio timestamps and common text interval. Discard trials without sustained
overlap. Client chunk gaps measure delivery, not individual token times.
The audio gap estimate assumes immediate playback and no startup buffer.
Compare output hashes, server timings, first chunk latency, throughput
and gaps. Run the standard engine benchmarks separately.
