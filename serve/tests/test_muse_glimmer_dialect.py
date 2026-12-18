"""The Muse Glimmer 1.5 dialect: the Atem template rendered with the pack's variables, the effort levels, and the
reply's recipient blocks parsed into reasoning, content and Atem tool calls, whole and streamed. Text only:
no engine, no pack."""
import unittest
from pathlib import Path

from serve.frontend import openai_to_messages
from serve.models import dialect_for
from serve.models.muse_glimmer import (EOM, EOT, EOS, MESSAGE, MuseGlimmer, MuseGlimmerParser, PATCH, START, VID_END,
                                       VID_SEP, VID_START, VIDEO)
from serve.tests.support import merged

FIXTURES = Path(__file__).resolve().parent / "fixtures"
OFFICIAL = (FIXTURES / "muse_glimmer_chat_template.jinja").read_text(encoding="utf-8")


def parse(text, chunk=None, tools=None):
    p = MuseGlimmerParser(tools=tools)
    events = []
    if chunk is None:
        events += p.feed(text)
    else:
        for i in range(0, len(text), chunk):
            events += p.feed(text[i:i + chunk])
    events += p.finish()
    return events


class Template(unittest.TestCase):
    def render(self, messages, **kwargs):
        d = MuseGlimmer()
        kw = d.template_kwargs({"enable_thinking": True, **kwargs})
        return d.template(OFFICIAL).render(messages, add_generation_prompt=True, **kw)

    def test_prompt_and_effort(self):
        msgs = [{"role": "user", "content": "hi"}]
        text = self.render(msgs)
        self.assertTrue(text.startswith("<|begin_of_text|><|start|>system<|message|>"))
        self.assertIn("Reasoning strength: 512.", text)
        self.assertIn("<|start|>user<|message|>hi<|eot|><|start|>assistant", text)
        for level, strength in (("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512)):
            self.assertIn(f"Reasoning strength: {strength}.", self.render(msgs, reasoning_effort=level), level)
        self.assertIn("Reasoning strength: 8.", self.render(msgs, enable_thinking=False))

    def test_reasoning_and_tool_round(self):
        msgs = [{"role": "user", "content": "hi"},
                {"role": "assistant", "content": "", "reasoning_content": "think",
                 "tool_calls": [{"id": "c1", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
                {"role": "tool", "content": "sunny", "tool_call_id": "c1"}]
        tools = [{"name": "get_weather", "description": "w",
                  "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]
        text = self.render(msgs, tools=tools)
        self.assertIn("<|start|>assistant to=self<|message|>think<|eom|>", text)
        self.assertIn('<|start|>assistant to=get_weather<|message|><atem:function_calls>\n'
                      '<atem:invoke name="get_weather">\n<atem:parameter name="city">Paris</atem:parameter>\n'
                      '</atem:invoke>\n</atem:function_calls><|eot|>', text)
        self.assertIn("<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\nsunny\n</tool_output><|eot|>", text)

    def test_openai_messages_render_the_tool_round(self):
        body = {"messages": [{"role": "user", "content": "hi"},
                             {"role": "assistant", "content": "",
                              "tool_calls": [{"id": "c1", "type": "function",
                                              "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
                             {"role": "tool", "tool_call_id": "c1", "content": "sunny"}],
                "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {
                    "type": "object", "properties": {"city": {"type": "string"}}}}}]}
        msgs, tools, kwargs = openai_to_messages(body)
        text = self.render(msgs, tools=tools, **kwargs)
        self.assertIn("<atem:parameter name=\"city\">Paris</atem:parameter>", text)
        self.assertIn("<tool_output name=\"get_weather\">", text)


class Controls(unittest.TestCase):
    def test_block_reply_controls_and_forced_opening(self):
        d = MuseGlimmer()
        self.assertTrue(d.thinks_in_blocks)
        self.assertEqual((d.reasoning_close, d.answer_lead, d.call_newlines), (EOM, START + "assistant", 0))
        tools = [{"name": "get_weather", "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}}, "required": ["city"]}}]
        p = d.parser(True, tools)
        self.assertEqual(p.state, "between")
        opening = d.forced_opening("get_weather")
        self.assertTrue(opening.startswith(START + "assistant to=get_weather" + MESSAGE + "<atem:function_calls>"))
        events = p.feed(opening + '<atem:parameter name="city">Paris</atem:parameter>\n'
                        '</atem:invoke>\n</atem:function_calls>' + EOT)
        self.assertEqual(merged([e for e in events if e.kind in ("reasoning", "content", "tool_call")])[-1],
                         ("call", "get_weather", {"city": "Paris"}))
        self.assertEqual(d.forced_opening(None), START + "assistant to=")

    def test_registry_and_vision_placeholders(self):
        d = dialect_for("muse_glimmer")
        self.assertIsInstance(d, MuseGlimmer)
        self.assertEqual((d.image_pad, d.image_start, d.video_pad), (PATCH, "", VIDEO))
        self.assertEqual(d.stop_texts, (EOT, EOS))
        self.assertEqual(d.video_text([0.0, 0.5], 4),
                         VID_START + "Time: 0.0s" + VIDEO * 4 + VID_SEP + "Time: 0.5s" + VIDEO * 4 + VID_END)


class Parse(unittest.TestCase):
    def test_reasoning_then_content(self):
        reply = " to=self" + MESSAGE + "Let me see." + EOM + START + "assistant to=user" + MESSAGE + "Four." + EOT
        for chunk in (None, 1, 2, 5, 11):
            self.assertEqual(merged(parse(reply, chunk)), [("reasoning", "Let me see."), ("content", "Four.")], chunk)

    def test_tool_call_and_chunks(self):
        tools = [{"name": "get_weather", "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "n": {"type": "integer"}, "opts": {"type": "object"}}}}]
        reply = (" to=get_weather" + MESSAGE + "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                 "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
                 "<atem:parameter name=\"n\">3</atem:parameter>\n"
                 "<atem:parameter name=\"opts\">{\"a\": 1}</atem:parameter>\n"
                 "</atem:invoke>\n</atem:function_calls>" + EOT)
        want = ("call", "get_weather", {"city": "Paris", "n": 3, "opts": {"a": 1}})
        for chunk in (None, 1, 3, 7, 13):
            events = parse(reply, chunk, tools)
            self.assertEqual(merged(events)[-1], want, chunk)
            args = "".join(e.text for e in events if e.kind == "tool_args")
            self.assertEqual(args, '{"city":"Paris","n":3,"opts":{"a":1}}', chunk)

    def test_tool_call_flushed_without_the_turn_end(self):
        tools = [{"name": "get_weather", "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}}, "required": ["city"]}}]
        reply = (" to=get_weather" + MESSAGE + "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                 "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
                 "</atem:invoke>\n</atem:function_calls>")
        events = parse(reply, tools=tools)
        self.assertEqual(merged(events)[-1], ("call", "get_weather", {"city": "Paris"}))

    def test_plain_text_and_cut_off(self):
        self.assertEqual(merged(parse("plain words")), [("content", "plain words")])
        reply = " to=user" + MESSAGE + "cut off"
        self.assertEqual(merged(parse(reply)), [("content", "cut off")])

    def test_without_tools_the_call_body_is_content(self):
        reply = " to=get_weather" + MESSAGE + "<atem:function_calls>" + EOT
        events = parse(reply, tools=None)
        self.assertFalse([e for e in events if e.kind in ("tool_start", "tool_call")])
        self.assertEqual(merged(events)[0][0], "content")
