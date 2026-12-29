"""Socket through normal chat admission, with speech replies on the engine pipe."""
import base64
from collections import deque
from contextlib import contextmanager, nullcontext
import json
import socket
import threading
from types import SimpleNamespace

from wsproto import WSConnection, ConnectionType, events

from serve.engine.process_run import EngineRun
from serve.handler import serve
from serve.tests.test_mistral5_calls import Base, ONE, TOOLS


class Pipe:
    def __init__(self):
        self.run = EngineRun(ended=False)
        self.run.info["speech"] = 1
        self.run.proc = SimpleNamespace(stdin=self)
        self.said = []
        self.heard = []
        self.hushed = threading.Event()
        self.hold = False
        self.fail = False

    def flush(self):
        pass

    def write(self, line):
        command, key, *args = line.split()
        if command == "HUSH":
            self.hushed.set()
            return
        data = base64.b64decode(args[0], validate=True)
        route = self.run.speech.route
        if command == "LISTEN":
            assert len(data) == 1024
            route(f"VOICE {key} {int(any(data))}")
        elif command == "HEAR":
            self.heard.append((len(data), args[1:]))
            route(f'HEARD {key} "How is the weather?"')
        elif command == "SAY":
            self.said.append(data.decode())
            if self.fail:
                route(f'SPEECH_ERROR {key} "failed"')
                return
            route(f"AUDIO {key} 0 " + base64.b64encode(bytes(4800)).decode())
            if not self.hold:
                route(f"SAID {key}")
        else:
            raise AssertionError(line)


class Socket:
    def __init__(self, port):
        self.ws = WSConnection(ConnectionType.CLIENT)
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=4)
        self.queue = deque()
        self.sock.sendall(self.ws.send(events.Request(host=f"127.0.0.1:{port}", target="/v1/realtime")))

    def receive(self):
        while not self.queue:
            data = self.sock.recv(65536)
            assert data
            self.ws.receive_data(data)
            self.queue.extend(self.ws.events())
        return self.queue.popleft()

    def send(self, kind, **kw):
        self.sock.sendall(self.ws.send(events.TextMessage(data=json.dumps(dict(type=kind, **kw)))))

    def until(self, kind):
        while True:
            data = ""
            while True:
                event = self.receive()
                data += event.data
                if event.message_finished:
                    break
            row = json.loads(data)
            assert row["type"] != "error", row
            if row["type"] == kind:
                return row

    def audio(self, pcm):
        self.send("input_audio_buffer.append", audio=base64.b64encode(pcm).decode())


class TestRealtime(Base):
    def connect(self, *scripts):
        svc = self.service(*scripts)
        self.pipe = Pipe()
        self.engine.speech = self.pipe.run.speech
        self.engine.goes_first = nullcontext
        self.httpd = serve(svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.port = self.httpd.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        client = Socket(self.port)
        self.addCleanup(client.sock.close)
        self.assertIsInstance(client.receive(), events.AcceptConnection)
        client.until("session.created")
        return client

    def test_history_and_text(self):
        c = self.connect("[THINK]secret[/THINK]One. Two.", "Next.", "Text.")
        other = Socket(self.port)
        self.addCleanup(other.sock.close)
        self.assertEqual(other.receive().status_code, 409)
        c.send("session.update", session={"turn_detection": None})
        c.audio(bytes(1024))
        c.send("input_audio_buffer.commit")
        item = c.until("response.done")["item_id"]
        self.assertEqual(self.pipe.said, ["One.", "Two."])
        self.assertTrue(self.prompt().endswith("[/INST][THINK][/THINK]"), self.prompt())
        c.send("conversation.item.truncate", item_id=item, audio_end_ms=150)
        c.until("conversation.item.truncated")
        c.audio(bytes(1024))
        c.send("input_audio_buffer.commit")
        c.until("response.done")
        self.assertIn("One.</s>", self.prompt())
        self.assertNotIn("Two.", self.prompt())
        self.post({"messages": [{"role":"user","content":"hello"}], "reasoning_effort":"none"})
        self.assertTrue(self.prompt().endswith("[/INST]"))

    def test_vad_barge_in(self):
        c = self.connect("Too slow.", "New answer.")
        self.pipe.hushed.clear()
        self.pipe.hold = True
        voiced = b"X" * 2048
        c.audio(voiced[:71*2])
        c.audio(voiced[71*2:] + bytes(8192))
        c.until("response.output_audio.delta")
        self.post({"messages":[{"role":"user","content":"hello"}]})
        c.audio(voiced)
        c.until("input_audio_buffer.speech_started")
        self.assertEqual(c.until("response.done")["status"], "cancelled")
        self.assertTrue(self.pipe.hushed.wait(2))
        self.pipe.hold = False
        c.audio(bytes(8192))
        c.until("response.done")
        self.assertNotIn("Too slow", self.prompt())

    def test_long_phrases(self):
        first = "word " * 17 + "pause,"
        reply = first + " continuing" * 18 + " " + "界" * 70 + "."
        c = self.connect(reply, "Done.")
        c.send("session.update", session={"turn_detection": None})
        c.audio(bytes(1024))
        c.send("input_audio_buffer.commit")
        c.until("response.done")
        self.assertEqual(self.pipe.said[0], first)
        self.assertTrue(all(0 < len(s.encode()) <= 192 for s in self.pipe.said))
        self.assertEqual(self.pipe.said[1], (" continuing" * 17).strip())
        c.audio(bytes(1024))
        c.send("input_audio_buffer.commit")
        c.until("response.done")
        self.assertIn(reply, self.prompt())

    def test_tools(self):
        c = self.connect(ONE, "Sunny.")
        c.send("session.update", session={"tools": TOOLS, "turn_detection": None})
        c.audio(bytes(1024))
        c.send("input_audio_buffer.commit")
        call = c.until("response.function_call_arguments.done")
        self.assertEqual(call["name"], "get_weather")
        self.assertFalse(self.pipe.said)
        c.until("response.done")
        c.send("conversation.item.create", item={"type":"function_call_output","call_id":call["call_id"],
                                                "output":"clear skies"})
        c.send("response.create")
        c.until("response.done")
        self.assertIn("[TOOL_RESULTS]clear skies[/TOOL_RESULTS]", self.prompt())
        self.assertEqual(self.pipe.said, ["Sunny."])

    def test_malformed_audio_and_cancel(self):
        c = self.connect("Testing.")
        c.send("input_audio_buffer.append", audio="!")
        self.assertEqual(json.loads(c.receive().data)["type"], "error")
        self.pipe.hushed.clear()
        self.pipe.hold = True
        c.send("session.update", session={"turn_detection": None})
        c.audio(bytes(1024))
        c.send("input_audio_buffer.commit")
        c.until("response.output_audio.delta")
        self.pipe.hushed.clear()
        c.send("response.cancel")
        self.assertEqual(c.until("response.done")["status"], "cancelled")
        self.assertTrue(self.pipe.hushed.wait(2))
        self.assertFalse(self.pipe.said[1:])

    def test_benchmark_overlaps_four_clients(self):
        from tools.check_realtime import measure
        svc = self.service("A sentence. " * 12)
        self.engine.batch = 5
        self.engine.delay = 0.002
        self.pipe = Pipe()
        self.engine.speech = self.pipe.run.speech
        self.engine.goes_first = nullcontext
        server = serve(svc, port=0)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        port = server.server_address[1]
        for count in (1, 4):
            for mode in ("unloaded", "idle", "talking"):
                self.pipe.run.info["speech"] = int(mode != "unloaded")
                result = measure(port, count, mode, bytes(1024))
                self.assertEqual(len(result["replies"]), count)
                self.assertGreater(result["common_decode_s"], 0)
                if mode == "talking":
                    self.assertGreater(result["concurrent_frames"], 0)
        self.assertEqual(self.engine.peak, 5)


def test_stdout_routing():
    import io
    run = EngineRun(ended=False)
    run.log = io.StringIO()
    with run.speech.operation() as key:
        lines = [f"VOICE {key} 0.8\n", f"AUDIO {key} 0 AA==\n", "T 1\n", "SAID 999\n", "DONE 1\n"]
        run.read_output(SimpleNamespace(stdout=lines), threading.Condition())
        assert list(run.speech.pending[key].queue) == [("VOICE", "0.8"), ("AUDIO", "0 AA==")]
        assert list(run.lines.queue) == ["T 1\n", "DONE 1\n", None]
        assert run.log.getvalue() == ""


def test_speech_and_text_share_the_child(tmp_path, monkeypatch):
    import subprocess
    import sys
    from serve.engine.process import ProcessEngine

    script = tmp_path / "engine.py"
    script.write_text('''
import sys
print("INFO speech=1", flush=True)
print("READY 4096 stop", flush=True)
for line in sys.stdin:
    command, *fields = line.split()
    if command == "SAY":
        key, text = fields
        assert text == "SGku"
        print(f"AUDIO {key} 0 AAA=", flush=True)
    elif command == "GEN":
        print("T 65")
        print(f"SAID {key}")
        print("DONE 1 3 1.0 1.0 length 0 0 0", flush=True)
    elif command == "QUIT":
        break
''')
    popen = subprocess.Popen
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: popen([sys.executable, str(script), *cmd[1:]], **kw))
    engine = ProcessEngine("basalt", [])
    try:
        assert engine.info["speech"] == 1
        frames = engine.speech.request("SAY", b"Hi.", threading.Event())
        assert next(frames) == "AAA="
        assert list(engine.generate([1, 2, 3], 4, {}, threading.Event())) == [65]
        assert list(frames) == []
    finally:
        engine.close()


def test_vad_keeps_next_turn_in_same_packet():
    from serve.realtime_session import Conversation
    pipe = Pipe()
    pcm = b"X" * 2048 + bytes(8192)
    with pipe.run.speech.operation() as key:
        voice = Conversation(pipe.run.speech, key, None, lambda _: None)
        clips = []
        voice.start = lambda pcm, **_: clips.append(pcm)
        try:
            voice.append(pcm * 2)
            assert clips == [pcm[:4096]] * 2
        finally:
            voice.close()


def test_late_cursor_does_not_cancel_next_transcription():
    from serve.realtime_session import Conversation
    pipe = Pipe()
    with pipe.run.speech.operation() as key:
        voice = Conversation(pipe.run.speech, key, None, lambda _: None)
        try:
            # Previous output still owns the cursor while the next HEAR is in flight.
            voice.item = "previous"
            voice.message = {"content": "A. B."}
            voice.playback = [(24, "A."), (48, "B.")]
            voice.handle(dict(type="conversation.item.truncate", item_id="previous", audio_end_ms=1))
            assert voice.message["content"] == "A."
            assert not voice.cancel.is_set()
        finally:
            voice.close()


def test_only_forced_audio_cut_is_partial():
    from serve.realtime_session import Conversation, FRAME, MAX_PCM
    pipe = Pipe()
    with pipe.run.speech.operation() as key:
        voice = Conversation(pipe.run.speech, key, lambda *_: (x for x in ()), lambda _: None)
        try:
            voice.append(b"x" * (MAX_PCM + FRAME // 2))
            voice.task.result(timeout=2)
            assert pipe.heard == [(MAX_PCM, ["partial=1"])]
            voice.append(b"y" * (2 * FRAME) + bytes(8 * FRAME))
            voice.task.result(timeout=2)
            assert pipe.heard[-1] == (FRAME // 2 + 4 * FRAME, [])
            voice.handle(dict(type="session.update", session={"turn_detection": None}))
            voice.append(bytes(MAX_PCM))
            voice.commit()
            voice.task.result(timeout=2)
            assert pipe.heard[-1] == (MAX_PCM, [])
        finally:
            voice.close()


def test_reply_goes_first_until_it_is_written():
    from serve.realtime_session import Conversation
    pipe = Pipe()
    pipe.hold = True        # the mouth is still speaking when the text ends
    seen, left = [], threading.Event()

    @contextmanager
    def first(cancel):
        seen.append((cancel is voice.cancel, len(pipe.heard)))
        try:
            yield
        finally:
            left.set()

    def generate(*_):
        yield SimpleNamespace(kind="content", text="One. ")
        assert not left.is_set()
    with pipe.run.speech.operation() as key:
        voice = Conversation(pipe.run.speech, key, generate, lambda _: None, first)
        try:
            voice.start(bytes(1024))
            assert left.wait(2)
            assert seen == [(True, 0)]
            assert not voice.task.done()
            left.clear()
            voice.generate = lambda *_: iter([None])     # a turn that fails gives its place up too
            voice.start(bytes(1024))
            assert left.wait(2)
        finally:
            voice.close()


def test_failed_phrase_stops_the_rest_of_the_reply():
    from serve.realtime_session import Conversation
    pipe, events = Pipe(), []

    def generate(*_):
        yield SimpleNamespace(kind="content", text="One. Two. Three.")

    pipe.fail = True
    with pipe.run.speech.operation() as key:
        voice = Conversation(pipe.run.speech, key, generate, events.append)
        try:
            voice.start(bytes(1024))
            voice.task.result(timeout=2)
            assert events[-1]["status"] == "failed"
            assert pipe.said == ["One."]
        finally:
            voice.close()
