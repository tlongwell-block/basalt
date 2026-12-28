# Realtime voice

Use the API listener of a running single-model server with speech enabled.
One WebSocket owns the microphone and speaker. A connection holds no text
slot between replies. Each reply competes for a slot through the chat router.
The endpoint is a subset of the realtime protocol.

Upgrade `GET /v1/realtime` over HTTP/1.1. Use the same authorization header
as chat. Browser origins must be allowed. A second connection gets 409.
Unavailable speech gets 404. Send JSON text messages up to 256 KiB.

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
