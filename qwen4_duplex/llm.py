"""Qwen4 through llama-server's OpenAI-compatible streaming endpoint, plus history handling that keeps the prompt
prefix stable (Qwen4 is a hybrid recurrent model: a changed prefix means re-reading the whole conversation)."""
import json


class LLM:
    def __init__(self, url, temperature=0.7, top_p=0.8):
        self.url = url.rstrip("/")
        self.temperature, self.top_p = temperature, top_p

    async def round(self, http, messages, on_text=None, tools=None, thinking=False, max_tokens=500, on_tool=None,
                    slot=None):
        """One streamed completion. on_text(delta) gets visible text as it arrives; on_tool() is awaited once when
        the first tool call starts (so the caller can speak what was said so far). Returns (text, tool_calls).
        Audio input needs thinking off: the Ultravox projector was trained that way, and with thinking on the
        model comments on what it heard instead of answering it."""
        req = {"messages": messages, "stream": True, "max_tokens": max_tokens, "temperature": self.temperature,
               "top_p": self.top_p, "chat_template_kwargs": {"enable_thinking": thinking}}
        if tools:
            req["tools"] = tools
        if slot is not None:       # pin a conversation to one server slot, so its cached prefix is always there
            req["id_slot"] = slot
        text, calls = "", {}
        async with http.post(self.url + "/v1/chat/completions", json=req) as r:
            if r.status != 200:
                raise RuntimeError(f"llm HTTP {r.status}: {(await r.text())[:300]}")
            async for raw in r.content:
                line = raw.decode().strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                for ch in json.loads(line[6:]).get("choices", []):
                    delta = ch.get("delta") or {}
                    for tc in delta.get("tool_calls") or []:
                        if not calls and on_tool:
                            await on_tool()
                        c = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "arguments": ""})
                        c["id"] = tc.get("id") or c["id"]
                        f = tc.get("function") or {}
                        c["name"] += f.get("name") or ""
                        c["arguments"] += f.get("arguments") or ""
                    d = delta.get("content") or ""
                    if d:
                        text += d
                        if on_text:
                            await on_text(d)
        return text, [calls[k] for k in sorted(calls)]

    async def warm(self, http, messages, tools=None, slot=None):
        """Read a conversation into the server's cache ahead of time (e.g. after a restart). Pass the same tools
        the next turn will use: they are part of the prompt prefix."""
        await self.round(http, messages, tools=tools, max_tokens=1, slot=slot)


def without_old_media(msgs):
    """Images matter in the turn they were shown; older ones become a short note (saves context). The rule only
    depends on position, so the prompt prefix stays stable."""
    out = []
    for i, m in enumerate(msgs):
        c = m.get("content")
        if i < len(msgs) - 1 and isinstance(c, list) and any(p.get("type") == "image_url" for p in c):
            m = {**m, "content": [p for p in c if p.get("type") != "image_url"] +
                 [{"type": "text", "text": "(the user showed an image here)"}]}
        out.append(m)
    return out


def _text_size(m):
    c = m.get("content")
    if isinstance(c, list):
        return sum(len(x.get("text", "")) + (300 if x.get("type") != "text" else 0) for x in c)
    return len(c or "") + sum(len(t["function"]["arguments"]) for t in m.get("tool_calls") or [])


def trim_history(hist, max_turns=8, max_chars=40000, keep_chars=20000, tool_chars=700):
    """Drop old turns rarely and in one big step, so the prompt prefix stays identical (and cached) between
    turns. Counted in user turns (a turn with tool calls adds many messages), with a size backstop. When it cuts,
    long tool results in the kept part are shortened too, since the prefix is rebuilt anyway. In place."""
    users = [i for i, m in enumerate(hist) if m.get("role") == "user"]
    if len(users) <= 3 * max_turns and sum(_text_size(m) for m in hist) <= max_chars:
        return
    keep_from = users[-max_turns] if len(users) >= max_turns else users[0]
    while sum(_text_size(m) for m in hist[keep_from:]) > keep_chars:
        nxt = [i for i in users if i > keep_from]
        if len(nxt) < 2:
            break
        keep_from = nxt[0]
    del hist[:keep_from]
    last_user = max(i for i, m in enumerate(hist) if m.get("role") == "user")
    for m in hist[:last_user]:
        if m.get("role") == "tool" and isinstance(m.get("content"), str) and len(m["content"]) > tool_chars:
            m["content"] = m["content"][:tool_chars] + "…(trimmed)"
