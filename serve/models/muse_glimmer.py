"""The Muse Glimmer 1.5 dialect: Meta's Atem-style chat template, `to=self` reasoning blocks and Atem tool calls.

A reply is a list of blocks, each opened by ` to=RECIPIENT<|message|>` (the generation prompt ends in
`<|start|>assistant`): `to=self` thinks, `to=user` (or `to=commentary`) answers, and `to=NAME` calls tool `NAME` with
an `<atem:function_calls>` body holding one `<atem:invoke name="NAME">` of `<atem:parameter name="K">VALUE</atem:parameter>`
entries.  `<|eom|>` ends a block the assistant continues after, `<|eot|>` ends the turn.  The template takes
`reasoning_effort` as low, medium, high or xhigh (default xhigh) and writes the strength in its system block; thinking
cannot be switched off, so an off request renders as low, the least the template knows.
"""
from __future__ import annotations

import html
import json
import re

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect

BOS = "<|begin_of_text|>"
START = "<|start|>"
MESSAGE = "<|message|>"
EOM = "<|eom|>"
EOT = "<|eot|>"
EOS = "<|end_of_text|>"
PATCH = "<|patch|>"
VIDEO = "<|video|>"
VID_START = "<|vid_start|>"
VID_SEP = "<|vid_frame_separator|>"
VID_END = "<|vid_end|>"
OWN_TOKENS = (BOS, EOS, START, MESSAGE, EOM, EOT, PATCH, VIDEO, VID_START, VID_SEP, VID_END, "<|image|>")
MARK0 = 0xF2600
HOLD = (EOM, EOT, EOS, START)
_TO = re.compile(r"to=([^\s<|]+)")
_INVOKE = re.compile(r'<atem:invoke\s+name="([^"]*)">(.*?)</atem:invoke>', re.S)
_PARAM = re.compile(r'<atem:parameter\s+name="([^"]*)">(.*?)</atem:parameter>', re.S)
_CALLS = re.compile(r'<atem:function_calls>(.*?)</atem:function_calls>', re.S)


class _Renderer:
    """The pack's template.  A tool result takes its call's function name when it carries none; a tool call's
    arguments are a mapping (the frontend normalizes them for Jinja)."""

    def __init__(self, source: str):
        self.inner = frontend.ChatTemplate(source)
        self.source = source

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        out, calls, n = [], [], 0
        for m in messages:
            if m.get("role") == "tool":
                if not m.get("name") and n < len(calls):
                    name = (calls[n].get("function") or {}).get("name")
                    if name:
                        m = dict(m, name=name)
                n += 1
            else:
                calls, n = (m.get("tool_calls") or []) if m.get("role") == "assistant" else [], 0
            out.append(m)
        return self.inner.render(out, tools=tools, add_generation_prompt=add_generation_prompt, **kwargs)


class MuseGlimmerParser:
    """Incremental parser of a Muse Glimmer assistant reply.  `state` is "reasoning", "content" or "call": the block
    the current recipient names.  The Atem body of a tool recipient is collected up to its block's end, then its
    parameters are read with the tool's schema; text is held back while it may still be the start of a marker."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        self.state = "between"          # between blocks until the recipient header names one
        self.sub = "header"             # header | text | call
        self.buf = ""
        self.thinking = thinking
        self.stream_tools = stream_tools
        self.calls = bool(tools)        # no tools offered: a tool recipient's body is content
        self.props = {t.get("name"): frontend._tool_properties(t) for t in tools or [] if isinstance(t, dict)}
        self.body = ""
        self.ended = False

    # ------------------------------------------------------------------ blocks
    def _header(self, out: list) -> bool:
        s = self.buf
        # a new turn's opening before the recipient (between blocks or at the start)
        if s.startswith(START):
            self.buf = s[len(START):]
            return True
        mark = s.find(MESSAGE)
        if mark < 0:
            # A header is optional whitespace, `assistant` and `to=NAME` before `<|message|>`.  Anything else is answer
            # text (a reply the model began without its recipient header).
            t = s.lstrip()
            plausible = (not t or "assistant".startswith(t[:min(len(t), 9)]) or "to=".startswith(t[:min(len(t), 3)])
                         or t.startswith("assistant ") or t.startswith("to="))
            if not plausible or len(s) > 128 or "\n" in s[:128] or "\r" in s[:128]:
                self.sub, self.state = "text", "content"
                return True
            return False
        header = s[:mark]
        self.buf = s[mark + len(MESSAGE):]
        m = _TO.search(header)
        recipient = m.group(1) if m else ("user" if "assistant" in header else "")
        if header.lstrip().startswith("assistant"):
            recipient = recipient or "user"
        if recipient == "self":
            self.state = "reasoning"
        elif recipient in ("user", "commentary", ""):
            self.state = "content"
        elif recipient in self.props or recipient == "tool":
            self.state = "call" if self.calls else "content"
        else:
            self.state = "call" if self.calls else "content"
        self.sub = "text"
        self.body = ""
        return True

    def _text(self, out: list) -> bool:
        s = self.buf
        hits = [(i, tag) for tag in HOLD if (i := s.find(tag)) >= 0]
        if hits:
            i, tag = min(hits, key=lambda x: x[0])
            piece = s[:i]
            if self.state == "call":
                self.body += piece
            elif piece:
                out.append(Event(self.state, piece))
            self.buf = s[i + len(tag):]
            if self.state == "call":
                self._end_call(out)
            if tag in (EOM, START):
                self.sub, self.state = "header", "between"
                return True
            self.ended, self.sub, self.state = True, "done", "content"
            return True
        keep = frontend.hold_back(s, HOLD + (START,))
        take = s[:len(s) - keep]
        if take:
            if self.state == "call":
                self.body += take
            else:
                out.append(Event(self.state, take))
            self.buf = s[len(s) - keep:]
        return False

    # ------------------------------------------------------------------ the Atem call body
    def _end_call(self, out: list) -> None:
        body, self.body = self.body, ""
        if not body:
            return
        blocks = _CALLS.findall(body)
        if not blocks:
            # no wrapper: try the invokes as written
            blocks = [body]
        emitted = False
        for blk in blocks:
            for m in _INVOKE.finditer(blk):
                name = html.unescape(m.group(1))
                props = self.props.get(name, {})
                args = {}
                for pm in _PARAM.finditer(m.group(2)):
                    key = html.unescape(pm.group(1))
                    args[key] = frontend._decode_param(pm.group(2), props.get(key))
                call = ToolCall(name=name, arguments=args)
                if self.stream_tools:
                    out.append(Event("tool_start", call=call))
                    out.append(Event("tool_args", json.dumps(args, ensure_ascii=False, separators=(",", ":")), call=call))
                out.append(Event("tool_call", call=call))
                emitted = True
        if not emitted:
            out.append(Event("content", body))

    def feed(self, delta: str) -> list[Event]:
        if self.ended:
            return []
        self.buf += delta
        out: list[Event] = []
        while True:
            if self.sub == "done":
                return out
            if self.sub == "header":
                more = self._header(out)
            elif self.sub == "text":
                more = self._text(out)
            else:
                more = False
            if not more:
                return out

    def finish(self) -> list[Event]:
        out: list[Event] = []
        if self.state == "call" and self.body:
            self._end_call(out)
        elif self.buf and not self.ended:
            if self.state == "call":
                self.body += self.buf
                self._end_call(out)
            elif self.state in ("reasoning", "content"):
                out.append(Event(self.state, self.buf))
            elif self.state == "between":
                out.append(Event("content", self.buf))
        self.buf = ""
        return out


class MuseGlimmer(Dialect):
    name = "muse_glimmer"
    stop_texts = (EOT, EOS)
    reasoning_close = EOM
    answer_lead = START + "assistant"
    call_newlines = 0
    thinks_in_blocks = True
    image_pad = PATCH
    image_start = ""
    video_pad = VIDEO
    video_marker = VIDEO
    video_max_tokens = 256
    in_engine_vision = True
    cpu_sidecar = True      # --vision cpu runs the sidecar encoder on the CPU
    # chat_template.jinja: tools and calls, an effort level, a leading system block, and every assistant message's
    # reasoning kept in the prompt
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def effort_level(self, level):
        """The frontend's level as the template takes it: low, medium, high or xhigh (max collapses onto xhigh)."""
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use low, medium, high or max")
        return {"max": "xhigh"}.get(level, level)

    def template_kwargs(self, kwargs):
        out = dict(super().template_kwargs(kwargs))
        out.pop("preserve_thinking", None)      # the template keeps every message's reasoning_content
        if out.pop("enable_thinking", True) is False:
            out["reasoning_effort"] = "low"     # the template has no switch; its least level is low
        out["bos_token"] = BOS
        return out

    def template(self, source):
        return _Renderer(source)

    def parser(self, thinking, tools, stream_tools=True):
        return MuseGlimmerParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        own = {tok: chr(MARK0 + k) for k, tok in enumerate(OWN_TOKENS)}
        tags = {**frontend.literal_tags(controls), **own}
        return dict(sorted(tags.items(), key=lambda kv: -len(kv[0])))

    def video_text(self, times, rows):
        # one timestamp per temporal group, its run of video pads, between the start and end tokens
        out = [VID_START]
        for n, t in enumerate(times):
            out.append(f"Time: {t:.1f}s" + VIDEO * rows)
            out.append(VID_SEP if n + 1 < len(times) else VID_END)
        return "".join(out)

    def forced_opening(self, name):
        head = START + "assistant"
        if name is None:
            return head + " to="
        return head + f" to={name}{MESSAGE}<atem:function_calls>\n<atem:invoke name=\"{name}\">\n"
