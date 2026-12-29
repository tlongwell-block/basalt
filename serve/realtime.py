"""One duplex voice connection on the API listener."""
import base64
from contextlib import closing
import json
import threading
import uuid

from wsproto import ConnectionType, WSConnection, events
from wsproto.utilities import ProtocolError

from serve.api.grammar import REQUEST_KEY
from serve.realtime_session import Conversation


def chat(router, svc, session, history, tools, cancel):
    """Use normal admission, chat rendering, grammar, slot affinity and parsed events."""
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
    speech = getattr(getattr(svc, "engine", None), "speech", None)
    run = speech.run if speech else None
    if not run or run.ended or run.info.get("speech") != 1 or svc in router.pools:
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
    if not run.speech.owner.acquire(False):
        return handler._json(409, {"error": {"message": "speech busy"}})
    try:
        handler.close_connection = True
        handler.rfile.raw.deadline = None
        session = uuid.uuid4().hex

        def generate(history, tools, cancel):
            return chat(router, svc, session, history, tools, cancel)

        with run.speech.operation() as mic:
            exchange(handler, ws, run.speech, mic, generate, svc.engine.goes_first)
    except (OSError, ProtocolError, RuntimeError, ValueError):
        return
    finally:
        run.speech.owner.release()


def exchange(handler, ws, speech, mic, generate, first):
    lock = threading.Lock()

    def send(event):
        with lock:
            handler.wfile.write(ws.send(event))

    def emit(data):
        send(events.TextMessage(data=json.dumps(data)))

    voice = Conversation(speech, mic, generate, emit, first)
    try:
        send(events.AcceptConnection())
        emit({"type": "session.created", "session": voice.settings})
        parts, size = [], 0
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
                    size += len(event.data.encode())
                    if size > 256 * 1024:
                        send(events.CloseConnection(code=1009))
                        return
                    parts.append(event.data)
                    if event.message_finished:
                        text, parts, size = "".join(parts), [], 0
                        try:
                            voice.handle(json.loads(text))
                        except (ValueError, TypeError, KeyError, RecursionError):
                            emit({"type": "error", "error": {"message": "invalid realtime event"}})
    finally:
        voice.close()
