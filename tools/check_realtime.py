"""Collect one matched wave from a running local server. See docs/realtime.md."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
from pathlib import Path
import math
import socket
import threading
from time import perf_counter
import wave

from wsproto import ConnectionType, WSConnection, events


class VoiceClient:
    def __init__(self, sock, port):
        self.sock = sock
        self.ws = WSConnection(ConnectionType.CLIENT)
        self.events = self.read_events()
        self.write(events.Request(host=f"127.0.0.1:{port}", target="/v1/realtime"))

    def read_events(self):
        while data := self.sock.recv(65536):
            self.ws.receive_data(data)
            yield from self.ws.events()
        raise RuntimeError("voice connection lost")

    def write(self, event):
        self.sock.sendall(self.ws.send(event))

    def send(self, kind, **fields):
        self.write(events.TextMessage(data=json.dumps(dict(type=kind, **fields))))

    def audio(self, pcm):
        self.send("input_audio_buffer.append", audio=base64.b64encode(pcm).decode())

    def message(self):
        parts = []
        for event in self.events:
            if not isinstance(event, events.TextMessage):
                raise RuntimeError(f"unexpected WebSocket event {event!r}")
            parts.append(event.data)
            if event.message_finished:
                return json.loads("".join(parts))


def voice(port, pcm, ready, stop):
    """Keep reading audio while the text clients run. Record actual overlap."""
    with socket.create_connection(("127.0.0.1", port), timeout=60) as sock:
        client = VoiceClient(sock, port)
        reply = next(client.events)
        if isinstance(reply, events.RejectConnection) and reply.status_code == 404 and pcm is None:
            return None
        if not isinstance(reply, events.AcceptConnection):
            raise RuntimeError(f"unexpected WebSocket response {reply!r}")
        if pcm is None:
            client.write(events.CloseConnection(code=1000))
            return []
        client.send("session.update", session={"audio": {"input": {"turn_detection": None}}})
        for i in range(0, len(pcm), 48000):
            client.audio(pcm[i:i + 48000])
        started = perf_counter()
        client.send("input_audio_buffer.commit")
        client.send("response.create")
        frames = []
        while True:
            row = client.message()
            if row["type"] == "error":
                raise RuntimeError(row)
            if row["type"] == "response.output_audio.delta":
                frames.append((perf_counter(), len(base64.b64decode(row["delta"])) / 48000))
                ready.set()
            if row["type"] == "response.done" or stop.is_set():
                client.write(events.CloseConnection(code=1000))
                return started, frames


def text(port, index, barrier):
    req = dict(messages=[{"role": "user", "content": f"Topic {index}: explain how a wind turbine works in detail."}],
               stream=True, max_tokens=256, temperature=0, seed=1)
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    times, chunks = [], []
    usage = timings = None
    try:
        client.connect()
        barrier.wait(timeout=30)
        start = perf_counter()
        client.request("POST", "/v1/chat/completions", json.dumps(req), {"Content-Type":"application/json"})
        response = client.getresponse()
        if response.status != 200:
            raise RuntimeError(response.read())
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            row = json.loads(line[6:])
            delta = row["choices"][0]["delta"]
            content = delta.get("content") or delta.get("reasoning_content")
            if content:
                times.append(perf_counter())
                chunks.append(content)
            if row.get("usage"):
                usage, timings = row["usage"], row.get("timings")
        end = perf_counter()
        if not times or not usage:
            raise RuntimeError("no streamed text")
        gaps = sorted(b-a for a, b in zip(times, times[1:]))
        return dict(start=start, end=end, chunks_s=times, first_ms=1000*(times[0]-start),
                    p95_chunk_gap_ms=1000*gaps[math.ceil(.95*len(gaps))-1] if gaps else None,
                    total_tok_s=usage["completion_tokens"]/(end-start), usage=usage, timings=timings,
                    sha256=hashlib.sha256("".join(chunks).encode()).hexdigest())
    finally:
        client.close()


def measure(port, streams, mode, pcm):
    ready, stop = threading.Event(), threading.Event()
    barrier = threading.Barrier(streams)
    with ThreadPoolExecutor(max_workers=streams+1) as pool:
        if mode == "talking":
            speech = pool.submit(voice, port, pcm, ready, stop)
            speech.add_done_callback(lambda _: ready.set())
            if not ready.wait(90) or speech.done():
                stop.set()
                raise RuntimeError("voice failed before overlap", speech.result())
        elif (voice(port, None, ready, stop) is None) != (mode == "unloaded"):
            raise RuntimeError("speech availability does not match mode")
        try:
            jobs = [pool.submit(text, port, i, barrier) for i in range(streams)]
            replies = [job.result() for job in jobs]
        finally:
            stop.set()
        start, end = min(r["start"] for r in replies), max(r["end"] for r in replies)
        left, right = max(r["chunks_s"][0] for r in replies), min(r["chunks_s"][-1] for r in replies)
        result = dict(replies=replies, common_decode_s=max(0, right-left),
                      aggregate_tok_s=sum(r["usage"]["completion_tokens"] for r in replies)/(end-start))
        if mode == "talking":
            began, frames = speech.result()
            lead = frames[0][0]
            worst = 0
            for at, duration in frames:
                worst = max(worst, at - lead)
                lead = max(at, lead)+duration
            result.update(audio=frames, first_audio_ms=1000*(frames[0][0]-began),
                          max_audio_gap_ms=1000 * worst, concurrent_frames=sum(left <= t <= right for t, _ in frames))
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--mode", choices=("unloaded", "idle", "talking"), required=True)
    parser.add_argument("--streams", type=int, choices=(1, 4), required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--power-w", type=float, required=True)
    parser.add_argument("--placement", required=True)
    parser.add_argument("--wav", type=Path)
    args = parser.parse_args()
    pcm = None
    if args.mode == "talking":
        if not args.wav:
            parser.error("talking needs --wav")
        with wave.open(str(args.wav)) as src:
            if (src.getnchannels(), src.getsampwidth(), src.getframerate()) != (1, 2, 24000):
                parser.error("expected mono PCM16 at 24 kHz")
            pcm = src.readframes(src.getnframes())
            if not 0 < len(pcm) <= 1440000:
                parser.error("expected up to thirty seconds of audio")
    result = measure(args.port, args.streams, args.mode, pcm)
    meta = vars(args)
    meta.pop("wav")
    print(json.dumps(dict(**meta, fixture=hashlib.sha256(pcm).hexdigest() if pcm else None, **result)))
    if not result["common_decode_s"] or result.get("concurrent_frames", 1) == 0:
        raise SystemExit("insufficient overlap, discard this wave")


if __name__ == "__main__":
    main()
