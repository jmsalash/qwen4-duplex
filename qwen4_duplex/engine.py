"""One spoken turn, end to end: the user's audio (or text, or an image) goes to Qwen4, the reply streams back as
text, finished sentences are spoken by the mouth while Qwen4 keeps writing, tool calls run in between, and an
interruption (the client closes the request) is recorded so the next prompt still matches the cache.

Events sent to the client (one JSON object per line):
  first_token {at}            text {d}                     audio {i, text, sec, wav (base64), at, tts_s, queued}
  tool {name, args, at}       tool_result {name, ok}       done {at}        error {msg}
"""
import asyncio
import base64
import json
import time

from .llm import without_old_media
from .speech import clean_for_speech, pop_sentences


def assistant_call_msg(text, calls, rnd):
    return {"role": "assistant", "content": text or None, "tool_calls": [
        {"id": c["id"] or f"call_{rnd}_{k}", "type": "function",
         "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}} for k, c in enumerate(calls)]}


async def run_turn(http, *, llm, mouth, system, history, content, send, tools=None, run_tool=None,
                   before_tool=None, after_tool=None, on_finish=None, max_rounds=6, slot=0,
                   last_round_note="(No more tool steps now: tell the user, briefly, what you found.)"):
    """
    http            aiohttp.ClientSession
    llm, mouth      LLM and Mouth instances
    system          the system prompt (keep it stable between turns: it is the start of the cached prefix)
    history         list of earlier messages (not modified; on_finish gets the new ones)
    content         the user message content parts, e.g. [{"type": "input_audio", ...}]
    send(ev)        async: send one event to the client
    tools           OpenAI-style tool list, or None
    run_tool(name, args_json) -> result (dict)                         async
    before_tool(call, say, send)  optional: say(text) queues speech     async
    after_tool(call, result, send) -> str content for the model        async, default json.dumps(result)[:4000]
    on_finish(new_msgs, said, interrupted, first_audio)               called on success AND on interruption
    """
    t0 = time.time()
    new_msgs = [{"role": "user", "content": content}]
    q: asyncio.Queue = asyncio.Queue()
    st = {"buf": "", "first": True, "n_chunks": 0, "said": "", "first_audio": None}

    def say(s):
        q.put_nowait((s, time.time()))
        st["n_chunks"] += 1

    async def speaker():
        i = 0
        while (item := await q.get()) is not None:
            s, queued_at = item
            text = clean_for_speech(s)
            if not text:
                continue
            t_tts = time.time()
            wav, sec = await mouth.speak(http, text)
            if st["first_audio"] is None:
                st["first_audio"] = round(time.time() - t0, 2)
            await send({"t": "audio", "i": i, "text": text, "sec": round(sec, 2), "queued": round(queued_at - t0, 2),
                        "tts_s": round(time.time() - t_tts, 2), "at": round(time.time() - t0, 2),
                        "wav": base64.b64encode(wav).decode()})
            i += 1

    async def on_text(d):
        if st["first"]:
            await send({"t": "first_token", "at": round(time.time() - t0, 2)})
            st["first"] = False
        st["buf"] += d
        st["said"] += d
        await send({"t": "text", "d": d})
        sents, st["buf"] = pop_sentences(st["buf"], first=(st["n_chunks"] == 0))
        for s in sents:
            say(s)

    def flush():
        for s in pop_sentences(st["buf"], final=True)[0]:
            say(s)
        st["buf"] = ""

    async def on_tool():                 # a tool call starts: speak what was said before it right away
        flush()

    async def finish(interrupted):
        if on_finish:
            r = on_finish(new_msgs, st["said"], interrupted, st["first_audio"])
            if asyncio.iscoroutine(r):
                await r

    spk = asyncio.create_task(speaker())
    try:
        for rnd in range(max_rounds + 1):
            messages = [{"role": "system", "content": system}] + without_old_media(history + new_msgs)
            last = rnd == max_rounds
            if last and tools:
                messages.append({"role": "user", "content": last_round_note})
            text, calls = await llm.round(http, messages, on_text, tools=None if last else tools, on_tool=on_tool,
                                          slot=slot)
            flush()
            if not calls or last or not run_tool:
                new_msgs.append({"role": "assistant", "content": text})
                break
            new_msgs.append(assistant_call_msg(text, calls, rnd))
            for k, c in enumerate(calls):
                await send({"t": "tool", "name": c["name"], "args": c["arguments"], "at": round(time.time() - t0, 2)})
                if before_tool:
                    await before_tool(c, say, send)
                result = await run_tool(c["name"], c["arguments"])
                content_s = (await after_tool(c, result, send)) if after_tool else \
                    json.dumps(result, ensure_ascii=False)[:4000]
                await send({"t": "tool_result", "name": c["name"],
                            "ok": not (isinstance(result, dict) and "error" in result)})
                new_msgs.append({"role": "tool", "tool_call_id": c["id"] or f"call_{rnd}_{k}", "content": content_s})
        q.put_nowait(None)
        await spk
        await finish(False)
        await send({"t": "done", "at": round(time.time() - t0, 2)})
    except (ConnectionResetError, asyncio.CancelledError):
        spk.cancel()
        # keep what was said, marked as cut off, so the model knows and the next prompt reuses the cache;
        # a tool call without its result would break the chat template, so those get an "interrupted" result
        calls_msg = next((m for m in reversed(new_msgs) if m.get("tool_calls")), None)
        if calls_msg:
            done_ids = {m.get("tool_call_id") for m in new_msgs if m["role"] == "tool"}
            for c in calls_msg["tool_calls"]:
                if c["id"] not in done_ids:
                    new_msgs.append({"role": "tool", "tool_call_id": c["id"], "content": '{"error": "interrupted"}'})
        if new_msgs[-1]["role"] != "assistant" or new_msgs[-1].get("tool_calls"):
            new_msgs.append({"role": "assistant", "content": (st["said"].strip() + " [interrupted]").strip()})
        else:                            # the text was complete but still being spoken: the user didn't hear it all
            new_msgs[-1] = {**new_msgs[-1], "content": ((new_msgs[-1]["content"] or "").strip() + " [interrupted]").strip()}
        await finish(True)
        raise
    except Exception as e:  # noqa: BLE001  (the client shows it)
        spk.cancel()
        await send({"t": "error", "msg": f"{type(e).__name__}: {e}"})
    return new_msgs
