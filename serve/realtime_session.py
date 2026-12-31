"""Conversation state. The socket owns the microphone and can cancel either worker."""
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
import json
from queue import SimpleQueue
import re
import threading
import uuid

from serve.engine.process_control import WakeEvent
from serve.realtime_audio import Microphone


FRAME = 512 * 2
MAX_PCM = 30 * 16000 * 2
PCM = {"type": "audio/pcm", "rate": 24000}
END = re.compile(r"""[.!?]+["'”’)]*(?=\s)|[。！？]+[」』”’）]*""")


def phrase_end(text):
    # The mouth uses byte fallback before BPE merges. Reserve 64 of its
    # 256 rows for the pack's speaker and style prefix.
    raw = text.encode()
    prefix = raw[:192].decode("utf-8", errors="ignore")
    match = END.search(text)
    if match and match.end() <= len(prefix):
        return match.end()
    if len(raw) <= 192:
        return 0
    comma = max(prefix.rfind(","), prefix.rfind("，"))
    if comma >= 0:
        return comma + 1
    return max((i for i, ch in enumerate(prefix) if ch.isspace() and i > 0), default=len(prefix))


class Conversation:
    def __init__(self, speech, mic, generate, emit, first=nullcontext):
        self.speech, self.mic, self.first = speech, mic, first
        self.generate, self.emit = generate, emit
        self.settings = {"instructions": "Speak naturally and concisely.", "tools": [],
                         "turn_detection": {"type": "server_vad"}}
        self.session_id = uuid.uuid4().hex
        self.input_id = uuid.uuid4().hex
        self.microphone = Microphone()
        self.elapsed = 0
        self.manual = None
        self.heard = None
        self.history = []
        self.pending = {}
        self.lock = threading.RLock()
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.cancel = WakeEvent()      # of the turn under way: ends its reply, never its transcription
        self.closed = threading.Event()
        self.task = None
        self.responding = False
        self.item = self.message = None
        self.playback = []
        self.buffer = bytearray()
        self.tail = bytearray()
        self.started = False
        self.quiet = self.voiced = 0

    def send(self, kind, **fields):
        self.emit({"type": kind, "event_id": uuid.uuid4().hex, **fields})

    def session(self):
        return dict(id=self.session_id, object="realtime.session", type="realtime", output_modalities=["audio"],
                    instructions=self.settings["instructions"], tools=self.settings["tools"],
                    audio={"input": {"format": PCM, "turn_detection": self.settings["turn_detection"]},
                           "output": {"format": PCM}})

    def configure(self, update):
        if not isinstance(update, dict) or update.get("type", "realtime") != "realtime":
            raise ValueError
        if update.get("output_modalities", ["audio"]) != ["audio"] or update.get("tool_choice", "auto") != "auto":
            raise ValueError
        if update.keys() - {"type", "audio", "output_modalities", "tools", "tool_choice", "instructions"}:
            raise ValueError
        audio = update.get("audio", {})
        if not isinstance(audio, dict) or audio.keys() - {"input", "output"}:
            raise ValueError
        for side, spec in audio.items():
            allowed = {"format", "turn_detection"} if side == "input" else {"format"}
            if not isinstance(spec, dict) or spec.keys() - allowed or spec.get("format", PCM) != PCM:
                raise ValueError
        detection = audio.get("input", {}).get("turn_detection", self.settings["turn_detection"])
        instructions = update.get("instructions", self.settings["instructions"])
        tools = update.get("tools", self.settings["tools"])
        if not isinstance(instructions, str) or detection not in (None, {"type": "server_vad"}):
            raise ValueError
        if not isinstance(tools, list) or not all(isinstance(t, dict) and t.get("type") == "function"
                                                  and isinstance(t.get("name"), str) for t in tools):
            raise ValueError
        if detection != self.settings["turn_detection"]:
            self.reset()
        self.settings = dict(instructions=instructions, tools=tools, turn_detection=detection)
        self.send("session.updated", session=self.session())

    def finish(self, status, calls=()):
        self.responding = False
        output = []
        if self.audio_started:
            common = dict(response_id=self.response_id, item_id=self.item, output_index=0, content_index=0)
            self.send("response.output_audio.done", **common)
            self.send("response.output_audio_transcript.done", transcript=self.message["content"], **common)
            self.send("response.content_part.done", part=dict(type="audio", transcript=self.message["content"]), **common)
            item = self.audio_item("completed" if status == "completed" else "incomplete")
            self.send("response.output_item.done", response_id=self.response_id, output_index=0, item=item)
            output.append(item)
        for call in calls:
            key = call["id"]
            self.pending[key] = call
            item = dict(type="function_call", id=uuid.uuid4().hex, call_id=key, **call["function"])
            self.send("response.output_item.added", response_id=self.response_id, output_index=len(output),
                      item=dict(item, arguments="", status="in_progress"))
            self.send("response.function_call_arguments.done", response_id=self.response_id, output_index=len(output),
                      item_id=item["id"], call_id=key, **call["function"])
            item["status"] = "completed"
            self.send("response.output_item.done", response_id=self.response_id, output_index=len(output), item=item)
            output.append(item)
        self.send("response.done", response=dict(id=self.response_id, object="realtime.response", status=status, output=output))

    def audio_item(self, status):
        return dict(type="message", role="assistant", id=self.item, status=status,
                    content=[dict(type="output_audio", transcript=self.message["content"])])

    def close(self):
        self.closed.set()
        self.cancel.set()
        self.worker.shutdown(wait=True, cancel_futures=True)
        if not self.speech.run.ended:
            self.speech.send("HUSH", self.mic)
            self.speech.reset_voice()

    def interrupt(self):
        with self.lock:
            if self.cancel.is_set():
                return
            self.cancel.set()
            if self.responding:
                # A client can supply the precise playback cursor after barge-in.
                self.message["content"] = ""
                self.finish("cancelled")

    def handle(self, event):
        if not isinstance(event, dict):
            raise ValueError
        kind = event["type"]
        if kind == "input_audio_buffer.append":
            pcm = base64.b64decode(event["audio"], validate=True)
            if len(pcm) % 2:
                raise ValueError
            self.append(self.microphone.convert(pcm))
            return
        with self.lock:
            if kind == "session.update":
                self.configure(event["session"])
            elif kind == "input_audio_buffer.commit":
                self.commit()
            elif kind == "input_audio_buffer.clear":
                self.reset()
                self.send("input_audio_buffer.cleared")
            elif kind == "response.cancel":
                if event.get("response_id") and (not self.responding or event["response_id"] != self.response_id):
                    raise ValueError
                self.interrupt()
            elif kind == "conversation.item.truncate":
                ms = event["audio_end_ms"]
                if not self.item or event["item_id"] != self.item or type(ms) is not int or ms < 0:
                    raise ValueError
                if self.responding:
                    self.interrupt()
                while self.playback and self.playback[-1][0] > ms * 24:
                    self.playback.pop()
                self.update_transcript()
                self.send("conversation.item.truncated", item_id=self.item, content_index=0, audio_end_ms=ms)
            elif kind == "conversation.item.create":
                item = event["item"]
                if (item["type"] != "function_call_output" or item["call_id"] not in self.pending
                        or not isinstance(item["output"], str)):
                    raise ValueError
                self.history.append(dict(role="tool", tool_call_id=item["call_id"], content=item["output"]))
                del self.pending[item["call_id"]]
                self.send("conversation.item.created", item=item)
            elif kind == "response.create":
                if self.responding or not (self.manual or (not self.pending and self.history and self.history[-1]["role"] == "tool")):
                    raise ValueError
                self.start(None, require=self.manual)
                self.manual = None
            else:
                raise ValueError

    def reset(self):
        self.speech.send("HUSH", self.mic)
        self.microphone = Microphone()
        self.tail.clear()
        self.buffer.clear()
        self.started = False
        self.quiet = self.voiced = 0

    def append(self, pcm):
        if self.settings["turn_detection"] is None:
            if len(self.buffer) + len(pcm) > MAX_PCM:
                self.reset()
                raise ValueError
            self.buffer.extend(pcm)
            return
        self.tail.extend(pcm)
        while len(self.tail) >= FRAME:
            frame = bytes(self.tail[:FRAME])
            del self.tail[:FRAME]
            self.elapsed += 32
            active = self.speech.listen(self.mic, frame) >= 0.5
            self.buffer.extend(frame)
            self.voiced = self.voiced + 1 if active else 0
            self.quiet = 0 if active else self.quiet + 1
            if not self.started:
                del self.buffer[:-8 * FRAME]
                if self.voiced >= 2:
                    self.started = True
                    with self.lock:
                        self.send("input_audio_buffer.speech_started", item_id=self.input_id,
                                  audio_start_ms=self.elapsed - len(self.buffer) // 32)
                        self.interrupt()
            elif self.quiet >= 8 or len(self.buffer) >= MAX_PCM:
                self.send("input_audio_buffer.speech_stopped", item_id=self.input_id, audio_end_ms=self.elapsed)
                self.commit(automatic=True)

    def commit(self, automatic=False):
        if not self.buffer and not self.tail:
            raise ValueError
        if len(self.history) >= 256:
            self.reset()
            raise ValueError("conversation full")
        ended = self.started and self.quiet >= 8
        partial = automatic and not ended and len(self.buffer) >= MAX_PCM
        pcm = bytes(self.buffer)
        self.buffer.clear()
        if partial:
            # The cap can bisect an already classified detector frame.
            self.buffer.extend(pcm[MAX_PCM:])
            pcm = pcm[:MAX_PCM]
        elif ended:
            pcm = pcm[:-6 * FRAME]
        elif not automatic:
            pcm += self.tail
            self.tail.clear()
        self.started = False
        self.quiet = self.voiced = 0
        self.manual = None if automatic else self.input_id
        self.send("input_audio_buffer.committed", item_id=self.input_id)
        self.start(pcm, partial=partial, reply=automatic)
        self.input_id = uuid.uuid4().hex
        if not automatic:
            self.microphone = Microphone()

    def start(self, pcm, *, partial=False, reply=True, require=None):
        with self.lock:
            self.interrupt()
            self.cancel = WakeEvent()
            self.task = self.worker.submit(self.respond, pcm, self.cancel, partial, self.input_id if pcm else require, reply)

    def respond(self, pcm, cancel, partial, input_id, reply):
        try:
            with ThreadPoolExecutor(max_workers=1) as mouth:
                with self.first(cancel):
                    self.speech.reset_voice()
                    transcript = self.speech.hear(pcm, self.closed, partial=partial) if pcm else None
                    with self.lock:
                        if pcm is None and input_id and input_id != self.heard:
                            self.send("error", error={"type": "invalid_request_error", "message": "no speech to answer"})
                            return
                        if transcript is not None:
                            self.heard = input_id if transcript else None
                            self.send("conversation.item.input_audio_transcription.completed", transcript=transcript,
                                      content_index=0, item_id=input_id, usage=dict(type="duration", seconds=len(pcm) / 32000))
                        stream = self.begin_reply(transcript, cancel, reply)
                    if stream is None:
                        return
                    phrases = SimpleQueue()
                    speaking = mouth.submit(self.speak, phrases, cancel)
                    try:
                        with closing(stream):
                            calls = self.write_reply(stream, phrases, speaking, cancel)
                    finally:
                        phrases.put(None)
                speaking.result()
            with self.lock:
                if cancel.is_set():
                    return
                if calls:
                    self.message["tool_calls"] = calls
                self.finish("completed", calls)
        except InterruptedError:
            pass
        except Exception:
            with self.lock:
                if not cancel.is_set():
                    self.send("error", error={"type": "server_error", "message": "voice turn failed"})
                    if self.responding:
                        self.finish("failed")

    def begin_reply(self, transcript, cancel, reply):
        if transcript is not None:
            if not transcript:
                return
            for key in self.pending:
                self.history.append(dict(role="tool", tool_call_id=key, content="Cancelled"))
            self.pending.clear()
            self.history.append(dict(role="user", content=transcript))
        if not reply or cancel.is_set() or not self.history:
            return
        history = [dict(role="system", content=self.settings["instructions"])]
        history.extend(m.copy() for m in self.history if m["role"] != "assistant" or m["content"] or m.get("tool_calls"))
        self.message = dict(role="assistant", content="")
        self.history.append(self.message)
        self.item = uuid.uuid4().hex
        self.playback = []
        self.responding = True
        self.audio_started = False
        self.response_id = uuid.uuid4().hex
        self.send("response.created", response=dict(id=self.response_id, object="realtime.response", status="in_progress", output=[]))
        return self.generate(history, self.settings["tools"], cancel)

    @staticmethod
    def write_reply(stream, phrases, speaking, cancel):
        calls = []
        text = ""
        for event in stream:
            if cancel.is_set():
                raise InterruptedError
            if speaking.done():
                speaking.result()
            if event.kind == "tool_call":
                call = event.call
                function = dict(name=call.name, arguments=json.dumps(call.arguments))
                calls.append(dict(id=call.id, type="function", function=function))
                continue
            text += event.text
            while end := phrase_end(text):
                phrase, text = text[:end], text[end:]
                if phrase.strip():
                    phrases.put(phrase)
        if text.strip():
            phrases.put(text)
        return calls

    def speak(self, phrases, cancel):
        for phrase in iter(phrases.get, None):
            if cancel.is_set():
                return
            self.say(phrase, cancel)

    def say(self, phrase, cancel):
        samples = 0
        with closing(self.speech.say(phrase.strip(), cancel)) as audio:
            for chunk in audio:
                samples += len(base64.b64decode(chunk, validate=True)) // 2
                with self.lock:
                    if cancel.is_set():
                        return
                    if not self.audio_started:
                        self.audio_started = True
                        self.send("response.output_item.added", response_id=self.response_id, output_index=0,
                                  item=self.audio_item("in_progress"))
                        self.send("response.content_part.added", response_id=self.response_id, output_index=0,
                                  item_id=self.item, content_index=0, part=dict(type="audio", transcript=""))
                    self.send("response.output_audio.delta", item_id=self.item, delta=chunk,
                              response_id=self.response_id, content_index=0, output_index=0)
        with self.lock:
            if not cancel.is_set() and samples:
                end = samples + (self.playback[-1][0] if self.playback else 0)
                self.playback.append((end, phrase))
                self.update_transcript()
                self.send("response.output_audio_transcript.delta", item_id=self.item, delta=phrase,
                          response_id=self.response_id, content_index=0, output_index=0,
                          audio_end_ms=(end + 23) // 24)

    def update_transcript(self):
        self.message["content"] = "".join(text for _, text in self.playback).strip()
