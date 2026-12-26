"""OpenAI-compatible chat agent with native tool calling. Covers most models:

  hearing="audio"  audio-native models: the simulator's audio is sent as an audio content part.
                   audio_format="audio_url" (vLLM: Qwen3-Omni, Qwen2.5-Omni, Voxtral, ...) or "input_audio"
                   (OpenAI gpt-4o-audio style). Long audio is split into <= 50 s parts.
  hearing="asr"    cascade: the audio is transcribed locally (faster-whisper) and the transcript is sent as text.
                   The model never gets text it would not have heard.

The model replies with NOTES:/SAY: text (see protocol rules) and/or tool calls. Within one turn it may do several
rounds of tool calls (protocol.MAX_TOOL_ROUNDS); the turn ends when it answers without tool calls or the per-turn
command cap is reached. The SAY text is spoken with a fixed TTS voice (speech-out is handled by the harness).

Endpoint: --base-url / --api-key or VRGYM_AGENT_BASE_URL / VRGYM_AGENT_API_KEY (fallback OPENAI_BASE_URL /
OPENAI_API_KEY); spend cap VRGYM_AGENT_CAP (USD, estimate).
"""
import re

import numpy as np

from .. import speech
from ..llm import Endpoint
from ..protocol import MAX_TOOL_ROUNDS
from .base import Agent, Reply, run_tool, split_reply, text_tool_calls

MAX_AUDIO_SEC = 50     # one audio item must stay under vLLM's encoder cache (~80 s for Qwen3-Omni)


def audio_parts(wav, fmt="audio_url", max_sec=MAX_AUDIO_SEC):
    """Split long audio at the quietest 20 ms frame of the last 3 s before each limit; -> content parts (16 kHz wav)."""
    sr, lim = speech.SR, int(max_sec * speech.SR)
    parts, w = [], np.asarray(wav, dtype=np.float32)
    while len(w) > lim:
        lo, f = lim - 3 * sr, int(0.02 * sr)
        e = [float(np.sum(w[i:i + f] ** 2)) for i in range(lo, lim - f, f)]
        cut = lo + f * int(np.argmin(e))
        parts.append(w[:cut])
        w = w[cut:]
    parts.append(w)
    out = []
    for p in parts:
        b64 = speech.wav_b64(p, speech.SR, to_sr=16000)
        out.append({"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64," + b64}} if fmt == "audio_url"
                   else {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}})
    return out


class OpenAIChatAgent(Agent):
    def __init__(self, model, hearing="audio", audio_format="audio_url", base_url=None, api_key=None, name=None,
                 temperature=None, max_tokens=4000, reasoning_effort=None, seed=None):
        self.model, self.hearing, self.audio_format = model, hearing, audio_format
        self.ep = Endpoint("VRGYM_AGENT", model=model, base_url=base_url, api_key=api_key, tag="agent")
        self.name = name or (f"{model}-cascade" if hearing == "asr" else model)
        self.gen = {}
        new_style = model.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))
        self.gen["max_completion_tokens" if new_style else "max_tokens"] = max_tokens
        if temperature is not None:
            self.gen["temperature"] = temperature
        if reasoning_effort:
            self.gen["reasoning_effort"] = reasoning_effort
        if seed is not None:
            self.gen["seed"] = seed

    def info(self):
        return dict(model=self.model, hearing=self.hearing, audio_format=self.audio_format,
                    base_url_host=self.ep.base_url.split("//")[-1].split("/")[0].split(":")[0], **self.gen)

    def reset(self, briefing, tools, info):
        self.tools = tools
        self.partner = info.get("partner", "other person")
        self.asr_prompt = info.get("asr_prompt")
        system = briefing
        if self.hearing == "asr":
            system += f"\n- You hear the {self.partner} through a speech recognizer; the text you get is its transcript."
        self.msgs = [{"role": "system", "content": system}]
        self.raw = []

    def _observe(self, audio):
        if self.hearing == "audio":
            return {"role": "user", "content": audio_parts(audio, self.audio_format)}
        quiet = float(np.abs(np.asarray(audio)).max(initial=0)) < 1e-4       # Whisper hallucinates on silence
        heard = "" if quiet else speech.asr(audio, speech.SR, prompt=self.asr_prompt)
        self.raw.append(dict(heard=heard))
        return {"role": "user", "content": f"[{self.partner}: silence]" if quiet else
                f"[{self.partner}, transcribed] {heard}"}

    def turn(self, audio, call_tool):
        self.msgs.append(self._observe(audio))
        says, thoughts = [], []
        closed = getattr(call_tool, "closed", lambda: False)
        for step in range(MAX_TOOL_ROUNDS + 1):
            more = step < MAX_TOOL_ROUNDS and not closed()
            d = self.ep.chat(messages=self.msgs, tools=self.tools, tool_choice="auto" if more else "none", **self.gen)
            m = d["choices"][0]["message"]
            content, text_calls = text_tool_calls((m.get("content") or "").strip())
            tcs = [dict(id=t["id"], name=t["function"]["name"], arguments=t["function"].get("arguments") or "{}")
                   for t in (m.get("tool_calls") or [])] + text_calls
            self.raw.append(dict(content=content, tool_calls=[dict(name=t["name"], arguments=t["arguments"])
                                                              for t in tcs]))
            say, thought = split_reply(content) if content else ("", None)
            if say and not any(_same(say, x) for x in says):    # models often repeat their line every tool round
                says.append(say)
            thoughts += [thought] if thought else []
            served = (m.get("reasoning") or m.get("reasoning_content") or "").strip()   # server-side reasoning parser
            thoughts += [served] if served and not thought else []
            am = {"role": "assistant", "content": content or None}
            if tcs:     # native calls as returned (keeps provider fields, e.g. Gemini thought signatures) + text ones
                am["tool_calls"] = list(m.get("tool_calls") or []) + [
                    dict(id=t["id"], type="function", function=dict(name=t["name"], arguments=t["arguments"]))
                    for t in text_calls]
            self.msgs.append(am)
            if not tcs:
                break
            for t in tcs:
                _, res = run_tool(call_tool, t["name"], t["arguments"])
                self.msgs.append({"role": "tool", "tool_call_id": t["id"], "content": res})
        return Reply(text=" ".join(says).strip(), thought=" ".join(thoughts) or None)


def _same(a, b):
    """True if spoken line a repeats b (or is contained in it), ignoring case and punctuation."""
    n = lambda t: " ".join(re.sub(r"[^\w\s]", " ", t.lower()).split())
    a, b = n(a), n(b)
    return bool(a) and (a == b or a in b)
