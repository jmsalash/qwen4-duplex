"""Turn engine against fake llama-servers (no GPU, no models): streaming, sentence splitting, tool calls,
interruption bookkeeping, history trimming.   python -m pytest tests/  (or: python tests/test_engine.py)"""
import asyncio
import io
import json
import os
import sys
import wave

import aiohttp
from aiohttp import web

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from qwen4_duplex import LLM, Mouth, pop_sentences, run_turn, trim_history  # noqa: E402
from qwen4_duplex.speech import clean_for_speech  # noqa: E402


def wav(seconds, sr=24000, amp=8000):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(b"".join((amp if (i // 20) % 2 else -amp).to_bytes(2, "little", signed=True)
                               for i in range(int(sr * seconds))))
    return out.getvalue()


def sse(delta):
    return f"data: {json.dumps({'choices': [{'delta': delta}]})}\n\n".encode()


async def fake_servers(script, tts_delay=0.0):
    """script: list of rounds; each round is a list of deltas the fake LLM streams"""
    calls = {"llm": [], "tts": []}

    async def chat(request):
        body = await request.json()
        calls["llm"].append(body)
        rnd = script[min(len(calls["llm"]) - 1, len(script) - 1)]
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        for d in rnd:
            await resp.write(sse(d)); await asyncio.sleep(0.01)
        await resp.write(b"data: [DONE]\n\n")
        return resp

    async def tts(request):
        body = await request.json()
        calls["tts"].append(body)
        await asyncio.sleep(tts_delay)
        return web.Response(body=wav(0.5), content_type="audio/wav")

    app = web.Application()
    app.add_routes([web.post("/v1/chat/completions", chat), web.post("/tts", tts)])
    runner = web.AppRunner(app); await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0); await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}", calls


def test_helpers():
    s, rest = pop_sentences("Sure, I can do that. And then", first=True)
    assert s == ["Sure, I can do that."] and rest == "And then"
    assert pop_sentences("Well, let me", first=True)[0] == []              # under 4 words: no early cut
    assert pop_sentences("Right now the weather, as far as I know", first=True)[0] == ["Right now the weather,"]
    assert pop_sentences("Ok. Fine", final=True) == (["Ok. Fine"], "")       # short sentences merge
    assert clean_for_speech("**Café** costs 3€, see [here](http://x.y)") == "Cafe costs 3 euros , see here"
    hist = []
    for i in range(30):
        hist += [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]
    trim_history(hist, max_turns=8)
    assert sum(m["role"] == "user" for m in hist) == 8 and hist[0]["content"] == "q22"
    small = [{"role": "user", "content": "x"}] * 5
    trim_history(small)
    assert len(small) == 5                      # below the limits: untouched, the cached prefix survives


async def _turn_with_tool():
    script = [
        [{"content": "Let me check. "}, {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "get_weather", "arguments": ""}}]},
         {"tool_calls": [{"index": 0, "function": {"arguments": "{\"city\": \"Paris\"}"}}]}],
        [{"content": "It will be eighteen degrees in Paris. "}, {"content": "Bring a light jacket."}],
    ]
    runner, url, calls = await fake_servers(script)
    events, tools_run, finished = [], [], {}

    async def send(ev): events.append(ev)
    async def run_tool(name, args): tools_run.append((name, json.loads(args))); return {"temp_c": 18}
    def on_finish(msgs, said, interrupted, first_audio): finished.update(msgs=msgs, said=said, interrupted=interrupted)

    try:
        async with aiohttp.ClientSession() as http:
            msgs = await run_turn(http, llm=LLM(url), mouth=Mouth(url, wav(1.0)), system="sys", history=[],
                                  content=[{"type": "text", "text": "weather?"}], send=send,
                                  tools=[{"type": "function", "function": {"name": "get_weather"}}], run_tool=run_tool,
                                  on_finish=on_finish)
    finally:
        await runner.cleanup()
    kinds = [e["t"] for e in events]
    assert tools_run == [("get_weather", {"city": "Paris"})]
    assert kinds[0] == "first_token" and kinds[-1] == "done" and "tool" in kinds and "tool_result" in kinds
    spoken = [e["text"] for e in events if e["t"] == "audio"]
    assert spoken == ["Let me check.", "It will be eighteen degrees in Paris.", "Bring a light jacket."], spoken
    assert [m["role"] for m in msgs] == ["user", "assistant", "tool", "assistant"]
    assert msgs[1]["tool_calls"][0]["function"]["name"] == "get_weather"
    assert finished["interrupted"] is False
    assert calls["tts"][0]["speaker_ref_b64"] and calls["llm"][0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert calls["llm"][0]["id_slot"] == 0


async def _interrupted_turn():
    script = [[{"content": "This is a long answer. "}, {"content": "It goes on and on. "}, {"content": "And on."}]]
    runner, url, calls = await fake_servers(script, tts_delay=0.3)
    finished = {}
    async def send(ev): pass
    def on_finish(msgs, said, interrupted, first_audio): finished.update(msgs=msgs, said=said, interrupted=interrupted)
    try:
        async with aiohttp.ClientSession() as http:
            task = asyncio.create_task(run_turn(http, llm=LLM(url), mouth=Mouth(url, None), system="s", history=[],
                                                content=[{"type": "text", "text": "hi"}], send=send, on_finish=on_finish))
            await asyncio.sleep(0.2)
            task.cancel()                           # the user talked over it: the server cancels the handler
            try:
                await task
            except asyncio.CancelledError:
                pass
    finally:
        await runner.cleanup()
    assert finished["interrupted"] is True
    last = finished["msgs"][-1]
    assert last["role"] == "assistant" and last["content"].endswith("[interrupted]")


def test_turn_with_tool():
    asyncio.run(_turn_with_tool())


def test_interrupted_turn():
    asyncio.run(_interrupted_turn())


if __name__ == "__main__":
    test_helpers(); test_turn_with_tool(); test_interrupted_turn(); print("all passed")
