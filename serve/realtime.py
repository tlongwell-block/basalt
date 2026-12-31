"""One duplex voice connection on the API listener."""
import base64
from contextlib import closing
from functools import partial
import json
import threading
import uuid

from wsproto import ConnectionType, WSConnection, events
from wsproto.utilities import ProtocolError

from serve.api.grammar import REQUEST_KEY
from serve.realtime_session import Conversation

MAX_EVENT = 2 * 1024 * 1024      # the longest turn, 30 seconds of audio, fits as base64


def chat(router, svc, session, history, tools, cancel):
    """Use normal admission, chat rendering, grammar, slot affinity and parsed events."""
    tools = [dict(type="function", function={k: v for k, v in tool.items() if k != "type"}) for tool in tools]
    req = {"messages": history, "tools": tools, "reasoning_effort": "none"}
    messages, offered, kw = svc.dialect.openai_to_messages(req)
    prompt_tools, offered, _ = svc.chat_tools(None, offered, tools)
    req[REQUEST_KEY] = svc.grammar_for(offered, None, tools, None)
    turn = router.join(svc, generation=True, session=session)
    try:
        while not router.wait(turn, 0.05):
            if cancel.is_set():
                return
            svc.engine.release_priority(cancel)
            router.check_timeout(turn)
        if cancel.is_set():
            return
        svc.load()
        kw.update(enable_thinking=False, realtime=True)
        ids, _, limit = svc.prepare(messages, prompt_tools, kw, 512)
        with closing(svc.run(ids, False, offered, limit, req, cancel, session=session, stream_tools=False)) as stream:
            for kind, value in stream:
                if kind == "event" and value.kind in ("content", "tool_call"):
                    yield value
    finally:
        router.leave(turn)


def upgrade(handler, router):
    svc = router.service_for(None)
    engine = getattr(svc, "engine", None)
    speech = getattr(engine, "speech", None)
    if not speech or speech.run.ended or speech.run.info.get("speech") != 1 or svc in router.pools:
        return handler._json(404, {"error": {"message": "speech unavailable"}})
    ws = WSConnection(ConnectionType.SERVER)
    try:
        headers = [(k.encode("ascii"), v.encode("latin1")) for k, v in handler.headers.items()]
        key = base64.b64decode(handler.headers.get("Sec-WebSocket-Key", ""), validate=True)
        if len(key) != 16 or handler.request_version != "HTTP/1.1":
            raise ValueError
        ws.initiate_upgrade_connection(headers, handler.path)
        if not isinstance(next(ws.events()), events.Request):
            raise ValueError
    except (ProtocolError, ValueError, StopIteration):
        return handler._json(400, {"error": {"message": "expected WebSocket upgrade"}})
    if not speech.owner.acquire(False):
        return handler._json(409, {"error": {"message": "speech busy"}})
    try:
        handler.close_connection = True
        handler.rfile.raw.deadline = None
        generate = partial(chat, router, svc, uuid.uuid4().hex)
        exchange(handler, ws, speech, generate, engine.goes_first)
    except (OSError, ProtocolError, RuntimeError, ValueError):
        return
    finally:
        speech.owner.release()


def exchange(handler, ws, speech, generate, first):
    lock = threading.Lock()

    def send(event):
        with lock:
            handler.wfile.write(ws.send(event))

    def emit(data):
        send(events.TextMessage(data=json.dumps(data)))

    with speech.operation() as mic, closing(Conversation(speech, mic, generate, emit, first)) as voice:
        send(events.AcceptConnection())
        voice.send("session.created", session=voice.session())
        text = bytearray()
        while data := handler.rfile.read1(16384):
            with lock:
                ws.receive_data(data)
                batch = list(ws.events())
            for event in batch:
                if isinstance(event, events.CloseConnection):
                    send(event.response())
                    return
                if isinstance(event, events.Ping):
                    send(event.response())
                if isinstance(event, events.BytesMessage):
                    send(events.CloseConnection(code=1003))
                    return
                if isinstance(event, events.TextMessage):
                    text.extend(event.data.encode())
                    if len(text) > MAX_EVENT:
                        send(events.CloseConnection(code=1009))
                        return
                    if event.message_finished:
                        try:
                            voice.handle(json.loads(text.decode()))
                        except (ValueError, TypeError, KeyError, RecursionError):
                            voice.send("error", error={"type": "invalid_request_error", "message": "invalid realtime event"})
                        text.clear()
