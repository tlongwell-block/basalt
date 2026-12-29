"""Per-launch speech replies. The stdout reader must never wait for a listener."""
import base64
from contextlib import contextmanager
from itertools import count
import json
from queue import Empty, Full, Queue
import threading
import time

from serve.engine.errors import EngineDied, EngineError


class Speech:
    def __init__(self, run):
        self.run = run
        self.owner = threading.Lock()
        self.ids = count(1)
        self.pending = {}
        self.last_phrase = None
        self.lock = threading.Lock()

    def route(self, line):
        kind, _, tail = line.partition(" ")
        key, _, payload = tail.partition(" ")
        with self.lock:
            replies = self.pending.get(key)
            if replies is not None:
                try:
                    replies.put_nowait((kind, payload))
                except Full:
                    del self.pending[key]

    def send(self, kind, key, data=b"", *, partial=False):
        cmd = kind + " " + key
        if data:
            cmd += " " + base64.b64encode(data).decode("ascii")
        if partial:
            cmd += " partial=1"
        with self.run.wlock:
            if self.run.ended:
                raise EngineDied("speech engine ended")
            self.run.proc.stdin.write(cmd + "\n")
            self.run.proc.stdin.flush()

    @contextmanager
    def operation(self):
        replies = Queue(maxsize=128)
        with self.lock:
            key = str(next(self.ids))
            self.pending[key] = replies
        try:
            yield key
        finally:
            with self.lock:
                self.pending.pop(key, None)

    def receive(self, key, cancel=None):
        end = time.monotonic() + 30
        while time.monotonic() < end:
            if cancel is not None and cancel.is_set():
                raise InterruptedError
            with self.lock:
                replies = self.pending.get(key)
            if replies is None or self.run.ended:
                raise EngineDied("speech stream ended or overran its buffer")
            try:
                kind, data = replies.get(timeout=0.05)
            except Empty:
                continue
            if kind == "SPEECH_ERROR":
                raise EngineError(json.loads(data))
            return kind, data
        raise TimeoutError("speech operation timed out")

    def listen(self, key, frame):
        self.send("LISTEN", key, frame)
        kind, value = self.receive(key)
        if kind != "VOICE" or not 0 <= float(value) <= 1:
            raise EngineError("invalid voice probability")
        return float(value)

    def reset_voice(self):
        if self.last_phrase is not None:
            self.send("HUSH", self.last_phrase)
            self.last_phrase = None

    @contextmanager
    def request(self, kind, data, cancel, *, partial=False):
        with self.operation() as key:
            if cancel.is_set():
                raise InterruptedError
            self.send(kind, key, data, partial=partial)
            try:
                yield key
            except BaseException:  # includes closing an unfinished audio iterator
                if not self.run.ended:
                    self.send("HUSH", key)
                if key == self.last_phrase:
                    self.last_phrase = None
                raise

    def hear(self, pcm, cancel, *, partial):
        with self.request("HEAR", pcm, cancel, partial=partial) as key:
            kind, text = self.receive(key, cancel)
            if kind != "HEARD":
                raise EngineError("expected HEARD")
            return json.loads(text).strip()

    def say(self, text, cancel):
        with self.request("SAY", text.encode(), cancel) as key:
            for seq in count():
                kind, payload = self.receive(key, cancel)
                # Until the first reply the engine may still hold the previous phrase.
                self.last_phrase = key
                if kind == "SAID":
                    return
                index, _, audio = payload.partition(" ")
                if kind != "AUDIO" or index != str(seq):
                    raise EngineError("unexpected speech reply")
                yield audio
