"""Run with uv run --group test --with 'openai[realtime]==3.76.1' pytest serve/tests/test_realtime_sdk.py."""
import base64

import pytest

from serve.tests import test_realtime as rt

openai = pytest.importorskip("openai")
websockets = pytest.importorskip("websockets")
schema = pytest.importorskip("pydantic").TypeAdapter(pytest.importorskip("openai.types.realtime").RealtimeServerEvent)


def until(connection, kind):
    while True:
        event = connection.recv()
        schema.validate_python(event.to_dict())
        assert event.type != "error", event
        if event.type == kind:
            return event


def test_sdk_audio_tools_and_text():
    server = rt.TestRealtime()
    try:
        server.start_server(rt.ONE, "好了。次は？はい！", "Text.")
        with openai.OpenAI(base_url=server.base + "/v1", api_key="local") as client:
            with client.realtime.connect(model="m5") as ws:
                session = until(ws, "session.created").session
                assert session.audio.input.format.rate == 24000
                with pytest.raises(websockets.InvalidStatus) as busy:
                    client.realtime.connect(model="m5").enter()
                assert busy.value.response.status_code == 409
                tools = [dict(type="function", **t["function"]) for t in rt.TOOLS]
                pcm = {"type": "audio/pcm", "rate": 24000}
                ws.session.update(session={"type": "realtime", "tools": tools, "output_modalities": ["audio"],
                                           "audio": {"input": {"format": pcm, "turn_detection": None},
                                                     "output": {"format": pcm}}})
                assert until(ws, "session.updated").session.audio.input.turn_detection is None
                for size in [1, 511, 24000 - 512]:
                    ws.input_audio_buffer.append(audio=base64.b64encode(bytes(size * 2)).decode())
                ws.input_audio_buffer.commit()
                ws.response.create()
                item = until(ws, "input_audio_buffer.committed").item_id
                heard = until(ws, "conversation.item.input_audio_transcription.completed")
                assert heard.item_id == item and heard.usage.seconds == 1
                assert server.pipe.heard == [(32000, [])]
                call = until(ws, "response.function_call_arguments.done")
                assert until(ws, "response.done").response.output[0].call_id == call.call_id
                ws.conversation.item.create(item={"type": "function_call_output", "call_id": call.call_id, "output": "sunny"})
                server.pipe.hold = True
                ws.response.create()
                audio = until(ws, "response.output_audio.delta")
                assert base64.b64decode(audio.delta)
                assert server.pipe.said == ["好了。"]
                server.post({"messages": [{"role": "user", "content": "hello"}]})
                ws.response.cancel(response_id=audio.response_id)
                assert until(ws, "response.done").response.status == "cancelled"
                ws.conversation.item.truncate(item_id=audio.item_id, content_index=0, audio_end_ms=0)
                until(ws, "conversation.item.truncated")
    finally:
        server.doCleanups()


def test_sdk_server_vad():
    server = rt.TestRealtime()
    try:
        server.start_server("好。次は？はい！")
        with openai.OpenAI(base_url=server.base + "/v1", api_key="local") as client:
            with client.realtime.connect(model="m5") as ws:
                until(ws, "session.created")
                pcm = b"X" * 3072 + bytes(1536 * 9)
                ws.input_audio_buffer.append(audio=base64.b64encode(pcm).decode())
                start = until(ws, "input_audio_buffer.speech_started")
                stop = until(ws, "input_audio_buffer.speech_stopped")
                assert start.audio_start_ms == 0 and stop.audio_end_ms == 352
                assert start.item_id == stop.item_id == until(ws, "input_audio_buffer.committed").item_id
                first = until(ws, "response.output_audio.delta")
                assert until(ws, "response.output_audio.done").response_id == first.response_id
                response = until(ws, "response.done").response
                assert response.status == "completed"
                assert response.output[0].content[0].transcript == "好。次は？はい！"
                assert server.pipe.said == ["好。", "次は？", "はい！"]
    finally:
        server.doCleanups()
