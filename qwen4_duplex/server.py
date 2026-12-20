"""Demo server: talk to Qwen4 in the browser. Serves the page and /api/turn (see engine.py for the event stream).

    python -m qwen4_duplex.server --llm http://127.0.0.1:8090 --mouth http://127.0.0.1:8091 --voice voice.wav

Browsers only give the microphone to https pages or to http://localhost: for another device on your network,
pass --cert/--key (scripts/make_cert.sh makes a self-signed pair).
"""
import argparse
import asyncio
import datetime as dt
import json
import os
import ssl

import aiohttp
from aiohttp import web

from .engine import run_turn
from .llm import LLM, trim_history
from .speech import Mouth

STATIC = os.path.join(os.path.dirname(__file__), "static")

SYSTEM = ("You are a friendly voice assistant in a spoken conversation. The user talks to you through a microphone "
          "and hears your replies through a voice model. Answer naturally and briefly, like a person talking: one "
          "to three short sentences unless asked for more, no lists, no markdown, no emojis. Write numbers, dates "
          "and times the way you would say them. If the audio was unintelligible (noise, cut off), say you didn't "
          "catch it. The user may speak another language; always answer in English, because your voice only "
          "speaks English. Each user message starts with the local time as [HH:MM]. Today is {date}.")


def build_app(llm, mouth, system=SYSTEM, max_turns=8):
    sessions: dict[str, list] = {}
    locks: dict[str, asyncio.Lock] = {}

    async def turn(request):
        body = await request.json()
        sid = str(body.get("session") or "default")[:64]
        async with locks.setdefault(sid, asyncio.Lock()):     # an interrupted turn finishes its bookkeeping first
            hist = sessions.setdefault(sid, [])
            trim_history(hist, max_turns=max_turns)
            now = dt.datetime.now()
            content = [{"type": "text", "text": f"[{now:%H:%M}]"}]
            if body.get("audio"):
                content.append({"type": "input_audio", "input_audio": {"data": body["audio"], "format": "wav"}})
            if body.get("image"):
                content.append({"type": "image_url", "image_url": {"url": body["image"]}})
            if body.get("text"):
                content.append({"type": "text", "text": body["text"]})
            if len(content) == 1:
                raise web.HTTPBadRequest(text="empty turn")
            resp = web.StreamResponse(headers={"Content-Type": "application/x-ndjson", "Cache-Control": "no-cache"})
            await resp.prepare(request)

            async def send(ev):
                await resp.write((json.dumps(ev) + "\n").encode())

            def finish(new_msgs, said, interrupted, first_audio):
                hist.extend(new_msgs)
                print(f"[{sid}] {'interrupted ' if interrupted else ''}first audio {first_audio}s: {said[:80]!r}",
                      flush=True)

            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as http:
                await run_turn(http, llm=llm, mouth=mouth, system=system.format(date=f"{now:%A %d %B %Y}"),
                               history=hist, content=content, send=send, on_finish=finish)
            return resp

    async def reset(request):
        body = await request.json()
        sessions.pop(str(body.get("session") or "default")[:64], None)
        return web.json_response({"ok": True})

    async def index(request):
        return web.FileResponse(os.path.join(STATIC, "index.html"))

    app = web.Application(client_max_size=40 * 1024 * 1024)
    app.add_routes([web.get("/", index), web.post("/api/turn", turn), web.post("/api/reset", reset),
                    web.static("/static", STATIC)])
    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", default=os.environ.get("DUPLEX_LLM", "http://127.0.0.1:8090"))
    ap.add_argument("--mouth", default=os.environ.get("DUPLEX_MOUTH", "http://127.0.0.1:8091"))
    ap.add_argument("--voice", default=os.environ.get("DUPLEX_VOICE", ""), help="reference WAV for the voice (5-15 s)")
    ap.add_argument("--host", default=os.environ.get("DUPLEX_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("DUPLEX_PORT", "8443")))
    ap.add_argument("--cert", default=os.environ.get("DUPLEX_CERT", ""))
    ap.add_argument("--key", default=os.environ.get("DUPLEX_KEY", ""))
    a = ap.parse_args()
    voice = open(a.voice, "rb").read() if a.voice else None
    app = build_app(LLM(a.llm), Mouth(a.mouth, voice))
    ctx = None
    if a.cert:
        ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        ctx.load_cert_chain(a.cert, a.key or None)
    # handler_cancellation: when the page aborts a reply (the user talked over it), the turn is cancelled at once
    web.run_app(app, host=a.host, port=a.port, ssl_context=ctx, handler_cancellation=True)


if __name__ == "__main__":
    main()
