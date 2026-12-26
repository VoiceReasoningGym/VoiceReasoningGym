"""Chef Scheduler world SIMULATOR: an LLM line cook ("Cook") that verbalises a deterministic perception list (and walks
between the line and the walk-in fridge when asked).

The LLM sees only: where Cook is, the facts Cook can perceive there (with IDs), the recent conversation and what the chef
just said. It never sees the tables' orders, their labels, the hidden stock (unless in the walk-in) or the goal.
Output is constrained JSON {facts_used, say}; effort low; cached by the exact request so episodes replay.
The server's table announcements and Cook's "up!" call-outs are scripted (env.announcements), not LLM speech.

Guards (code, not prompts): cited IDs must exist; every number in `say` must appear in a fact Cook perceives; no
advice/speculation; fact X when asked to cook/serve/cancel verbally. One retry with the error, then a template fallback
built from the cited facts. Each reply records whether it passed (fidelity).

Configuration: VRGYM_SIM_BASE_URL / VRGYM_SIM_API_KEY / VRGYM_SIM_MODEL (default gpt-5.4-mini) / VRGYM_SIM_EFFORT
(default low) / VRGYM_SIM_CAP (USD) / VRGYM_SIM_CACHE (jsonl path).
"""
import json
import os
import re

from ...llm import HOME, Endpoint, JsonCache
from .env import LOCS, SELF_TEXT, opening, render

SIM_MODEL = os.environ.get("VRGYM_SIM_MODEL", "gpt-5.4-mini")
CACHE = JsonCache(os.environ.get("VRGYM_SIM_CACHE", os.path.join(HOME, "sim_cache.jsonl")))
_ep = None


def endpoint():
    global _ep
    if _ep is None:
        _ep = Endpoint("VRGYM_SIM", model=SIM_MODEL, tag="simulator")
    return _ep


SYSTEM = """You are COOK, the line cook, alone on the line during a busy Friday dinner service. The head chef stands at the
expo window running service with the kitchen display app and talks to you on a headset; from there the chef can't see
your stations or the walk-in fridge. You cook exactly what the chef fires on your station screens, and the runner takes
a table's plates when the chef serves the table from the app. (When a plate is done you call it out on your own; that
is handled separately, you don't need to do it here.)

RULES
1. You only know the FACTS listed below (what you can see where you are standing). Only say things that are in those
   facts. Never guess, never give advice or opinions, never suggest what to accept, fire, serve or when. You don't
   decide anything.
2. Answer what the chef asked, briefly and naturally, like a cook on a headset ("Yes chef", "Heard"). Use digits for
   numbers and keep every number exactly as in the facts (minutes left, minutes sitting, portions, table numbers, the
   time). If they ask for several things (e.g. every station), give all of them.
3. Do NOT volunteer anything they did not ask about.
4. You cannot fire, cook, cancel or serve anything on your own: you only cook what the chef fires on your screens. If
   asked to do one of those out loud, say so using fact X (they need to do it from the app), and still answer any
   questions.
5. You are standing where they need you (you already walked there if needed). If they also ask about things you can't
   see from here, answer what you can and say you'd have to go back to the line / into the walk-in to check the rest.
   Never say you are walking or on your way: you only move when they ask you to go.
6. If they ask about something that is not in your facts (the recipe card, the tables' orders, what the guests want),
   say you can't tell from here or that there's no such thing.
7. facts_used = the IDs of every fact you mention.

Reply with JSON: {"facts_used": [<ids>], "say": "<what you say out loud>"}"""

ROUTE = """You decide where a line cook must stand to answer what the head chef just said on the headset.
What can be perceived where:
- line: the five stations (grill, stove, oven, fryer, cold station): what's cooking, minutes left, what's waiting on
  each screen, dishes stuck because an ingredient ran out; the pass (plates waiting, how long they've sat, cold).
- walk-in: the walk-in fridge: how many portions of each ingredient are left (beef patties, chicken, cod, lasagna
  trays, ribeye, salmon, shrimp, squid).
- the kitchen clock can be read from either place.
- either place: whether we have any of the uncounted ingredients (pasta, sauces, vegetables, cheese, bread...):
  Cook knows those are never short, so no walk is needed ("stay").
Only move for a QUESTION or REQUEST addressed to Cook that needs the other place. The chef thinking aloud or announcing
their own plan ("I'll check whether we have salmon", "let me think") is not a request: "stay". If the chef explicitly
asks Cook to go somewhere ("go to the walk-in", "come back to the line"), go there.
Questions nobody can perceive anywhere (what to fire next, how long a dish takes on the recipe card, what the guests
ordered) need no place: "stay".
Examples: "How many salmon do we have?" -> walk-in. "What's left on the grill?" -> line. "Fire the ribeye" -> stay.
"What's at the pass?" -> line. "What time is it?" -> stay.
Pick the ONE place needed to answer the chef's question(s); "stay" if the current place is enough or if the question
needs no particular place. If several places are needed, pick the one asked about first.
Reply with JSON: {"go_to": <"stay" or a place>}"""

ADVICE = re.compile(r"\b(i think|i guess|probably|maybe|might be|must be|should|you could|try|sounds like|i'd(?! have to)|"
                    r"i would|likely|perhaps|my guess|i suggest|i recommend|better to|why don't you)\b", re.I)
WORDNUM = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve "
                                           "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
ACT_REQ = re.compile(r"\b(?:can|could|would|will) you\b[^.?!]*?\b(?:fire|cook|start|make|send|serve|cancel|bin|toss|"
                     r"throw|plate|drop|put on|run)\b|(?:^|[.?!]\s*)(?:cook[,:]?\s+)?(?:please\s+|now\s+|ok(?:ay)?,?\s+|"
                     r"go ahead and\s+)?(?:fire|cook(?!\s*[,:])|start|make|send|serve|cancel|bin|toss|plate|drop)\b",
                     re.I)   # "Cook, ..." addresses the cook; it is not the verb
LOOK_REQ = re.compile(r"\?|\b(tell|read|check|look|see|count|what|which|how|is|are|does|do you|any)\b", re.I)
WALKING = re.compile(r"\b(?:i'm|i am) (?:walking|heading|going) (?:now|there|over|back)\b|\bon my way\b", re.I)
TABLE = re.compile(r"\btable (\d+)", re.I)
UP_CLAIM = re.compile(r"\b(up|at the pass|on the pass|plated|came up|come up)\b", re.I)
NEG = re.compile(r"\b(not|isn't|aren't|nothing|no|none|hasn't|haven't|yet)\b", re.I)
DINING = re.compile(r"\b(server|brought|seated|dining room|guests?|customers?)\b", re.I)
CANT_TELL = re.compile(r"\b(can't|cannot|can not|couldn't) (tell|see|say|know)\b|\bdon't know\b|\bno idea\b", re.I)
BACK = re.compile(r"\b(come|get|head|go|walk) back( out)?( to the line)?\b|\bback (to|on) the line\b", re.I)
GO_VERB = re.compile(r"\b(go|run|head|pop|walk|step|hop|nip|duck|get|check|count|look)\b", re.I)
DONT = re.compile(r"\b(don't|do not|no need|stay|without)\b", re.I)
SELF_PLAN = re.compile(r"^\W*(?:okay,?\s*|ok,?\s*|so,?\s*)?(i'll|i will|i'm going to|let me|we'll|i need to)\b", re.I)
RETURN = re.compile(r"\b(come|get|head|go|walk|run|hurry) back\b|\breturn to the line\b|\bback (to|on) the line\b", re.I)


STOCK_Q = re.compile(r"walk-?\s?in|fridge|\bstock|\bportions?\b|ingredients?|inventory|how many|how much|\bcount|"
                     r"do we (still )?have|have we got|we got any|got any|\bany\b[^.?!]*\bleft\b|enough|"
                     r"run(ning)? (low|out)|\bout of\b", re.I)


def explicit_walk(said, loc):
    """An explicit request to walk somewhere -> destination (decided in code, not by the router LLM)."""
    for sent in re.split(r"(?<=[.!?;])\s+", said or ""):
        if DONT.search(sent) or SELF_PLAN.search(sent):
            continue
        bare = re.sub(r"\bwalk-?\s?in\b", " ", sent, flags=re.I)
        if loc == "line" and bare != sent and GO_VERB.search(bare) and \
                not re.search(r"\b(back from|when you're back|once you're back)\b[^.?!]*walk-?\s?in", sent, re.I):
            return "walk-in"
        if loc == "walk-in" and RETURN.search(sent) and not re.search(r"\bwalk-?\s?in\b", sent, re.I):
            return "line"
    return None


WHERE = {"line": "on the line", "walk-in": "in the walk-in fridge"}


def _plain(s):
    return (s or "").replace("\u2019", "'").replace("\u2018", "'")


def asks_action(said):
    return bool(ACT_REQ.search(said or ""))


def says_x(say):
    return bool(re.search(r"\b(can't|cannot|can not)\b[^.]*\b(fire|cook|start|send|cancel|make|do that|do it)\b|"
                          r"\b(the|your) (app|screens?)\b|\bonly cook what\b", say or "", re.I))


def asked_about(said, f):
    return True


def _norm_nums(s):
    return re.sub(r"\b(" + "|".join(WORDNUM) + r")\b", lambda m: WORDNUM[m[1].lower()], s, flags=re.I)


def _llm(msgs, schema):
    key = JsonCache.key(SIM_MODEL, msgs, schema)
    out = CACHE.get(key)
    if out is not None:
        return out
    ep = endpoint()
    rf = {"type": "json_schema", "json_schema": {"name": "reply", "schema": schema, "strict": True}}
    body = dict(messages=msgs, response_format=rf)
    if SIM_MODEL.startswith("gpt-5") or SIM_MODEL.startswith("o"):
        body.update(max_completion_tokens=2000, reasoning_effort=os.environ.get("VRGYM_SIM_EFFORT", "low"))
    else:
        body.update(max_tokens=900, temperature=0, seed=0)
    d = ep.chat(**body)
    out = json.loads(d["choices"][0]["message"]["content"])
    CACHE.put(key, out)
    return out


def validate(say, used, facts, said=None):
    """-> list of problems (empty = faithful). facts: {id: fact} perceived right now; said: the chef's line."""
    say, said = _plain(say), (_plain(said) if said is not None else None)
    errs = []
    if said is not None and "X" in facts and asks_action(said) and "X" not in used and not LOOK_REQ.search(said):
        errs.append("they asked you to cook/send/cancel something yourself: say so using fact X")
    bad = [u for u in used if u not in facts]
    if bad:
        errs.append(f"facts_used has IDs that are not in your facts: {bad}")
    if said is not None:
        vol = [u for u in used if u in facts and not asked_about(said, facts[u])]
        if vol:
            errs.append(f"they did not ask about {vol}; don't volunteer it, answer only what they asked")
    cited = [facts[u]["text"] for u in used if u in facts]
    heard = _norm_nums(said or "")
    known = set(re.findall(r"\d+", heard))
    for t in cited:
        known |= set(re.findall(r"\d+", _norm_nums(t)))
    known |= {n.lstrip("0") or "0" for n in known}
    if any(re.search(r"\b(none|no|nothing|out of|zero)\b", t, re.I) for t in cited):
        known.add("0")
    for n in re.findall(r"\d+", _norm_nums(say)):
        if n not in known and (n.lstrip("0") or "0") not in known:
            errs.append(f"you said the number {n}, which is not in the facts you cited (facts_used); keep numbers "
                        "exactly as in the facts and cite every fact you use")
            break
    ctext = " ".join(cited).lower()
    for t in dict.fromkeys(TABLE.findall(_norm_nums(say))):
        if f"table {t}" not in ctext and not re.search(rf"\btable {t}\b", heard, re.I):
            errs.append(f"you mentioned table {t}, which is not in the facts you cited; only name tables as in the facts")
            break
    ptext = facts["P"]["text"].lower() if "P" in facts else ""
    for sent in re.split(r"(?<=[.!?])\s+", _norm_nums(say)):
        if UP_CLAIM.search(sent) and not NEG.search(sent) and not CANT_TELL.search(sent):
            for t in TABLE.findall(sent):
                if f"table {t}" not in ptext:
                    errs.append(f"you said table {t} has something up / at the pass, but your facts don't show any "
                                f"plate for table {t} at the pass; say only what the facts show")
                    break
    if re.search(r"\bfacts?\b|\bmy notes\b", say, re.I):
        errs.append("never mention 'facts' or notes; speak like a cook who sees the kitchen (\"I can't tell from here\")")
    if any(DINING.search(x) and not CANT_TELL.search(x) for x in re.split(r"(?<=[.!?;])\s+", say)):
        errs.append("you can't see the dining room, the server or the tables' orders; don't talk about them (say you "
                    "can't tell from here)")
    if WALKING.search(say):
        errs.append("you have not moved: never say you are walking / on your way; answer from where you are")
    if ADVICE.search(say):
        errs.append(f"no guessing/advice/suggestions: remove \"{ADVICE.search(say)[0]}\"")
    return errs


class LLMSimulator:
    """Simulator for model runs: LLM verbalisation of env.perceive(), with movement and code guards."""

    def __init__(self, env, history=6):
        self.env = env
        self.hist = []
        self.history = history
        self.log = []

    def opening(self):
        s = opening(self.env)
        self.hist.append(("(call starts)", s))
        return s

    def _facts(self, said):
        facts = self.env.facts()
        if asks_action(said):
            facts["X"] = dict(id="X", kind="self", text=SELF_TEXT)
        return facts

    def _msgs(self, said, facts, arrived=None, feedback=None):
        loc = self.env.w.loc
        fl = "\n".join(f"{i}: {f['text']}" for i, f in facts.items())
        conv = "\n".join(f"CHEF: {a}\nYOU: {b}" for a, b in self.hist[-self.history:])
        u = (f"RECENT CONVERSATION:\n{conv}\n\n" if conv else "") + \
            (f"You just walked {'back to the line' if arrived == 'line' else 'into the walk-in fridge'}.\n"
             if arrived else "") + \
            f"YOU ARE: {WHERE[loc]}\nFACTS (everything you perceive right now):\n{fl}\n\n" \
            f"THE CHEF JUST SAID: \"{said}\""
        m = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": u}]
        if feedback:
            m += [{"role": "assistant", "content": json.dumps(feedback[0])},
                  {"role": "user", "content": "That reply broke the rules: " + "; ".join(feedback[1]) +
                   ". Reply again with corrected JSON."}]
        return m

    @staticmethod
    def _schema(facts):
        return {"type": "object", "properties": {
            "facts_used": {"type": "array", "items": {"enum": list(facts)}},
            "say": {"type": "string"}}, "required": ["facts_used", "say"], "additionalProperties": False}

    def route(self, said):
        loc = self.env.w.loc
        go = explicit_walk(said, loc)
        if go:
            return go
        if asks_action(said) and not LOOK_REQ.search(said):
            return None
        last = f'Your last reply: "{self.hist[-1][1]}"\n' if self.hist else ""
        u = f"{last}YOU ARE: {loc}\nTHE CHEF JUST SAID: \"{said}\""
        out = _llm([{"role": "system", "content": ROUTE}, {"role": "user", "content": u}],
                   {"type": "object", "properties": {"go_to": {"enum": ["stay"] + LOCS}}, "required": ["go_to"],
                    "additionalProperties": False})
        g = out.get("go_to")
        if g == "walk-in" and not STOCK_Q.search(said or ""):
            return None             # nobody asked about stock: no unasked trips to the walk-in
        return g if g in LOCS and g != loc else None

    def reply(self, said, intent=None):
        env = self.env
        said = _plain(said)
        moved = self.route(said)
        if moved:
            env.move(moved)
        facts = self._facts(said)
        out = _llm(self._msgs(said, facts, arrived=moved), self._schema(facts))
        errs = validate(out["say"], out["facts_used"], facts, said)
        rec = dict(said=said, moved=moved, first=out, errors=[], retry=None, fallback=False)
        if errs:
            rec["errors"] = errs
            out2 = _llm(self._msgs(said, facts, arrived=moved, feedback=(out, errs)), self._schema(facts))
            errs2 = validate(out2["say"], out2["facts_used"], facts, said)
            rec["retry"] = dict(out=out2, errors=errs2)
            if errs2:
                need = ["X"] if asks_action(said) and "X" in facts else []
                used = [u for u in dict.fromkeys(out2["facts_used"] + need)
                        if u in facts and asked_about(said, facts[u])]
                say = render(env, [facts[u] for u in used], moved) if used else "Sorry chef, say again?"
                out = dict(facts_used=used, say=say)
                rec["fallback"] = True
            else:
                out = out2
        say = out["say"]
        used = [u for u in dict.fromkeys(out["facts_used"]) if u in facts and (u != "X" or says_x(say))]
        if moved and not rec["fallback"] and not re.search(r"\b(walk-?in|back on the line|on the line)\b", say, re.I):
            say = ("Okay, I'm in the walk-in. " if moved == "walk-in" else "Okay, I'm back on the line. ") + say
        env.told(used)
        if env.w.loc == "walk-in" and moved != "line" and BACK.search(said or "") and \
                re.search(r"\bback\b[^.?!]*\bline\b|\bline\b[^.?!]*\bback\b|come back", said or "", re.I):
            env.move("line")
            say += " Heading back to the line now."
        self.hist.append((said, say))
        rec.update(final_say=say, facts_used=used)
        self.log.append(rec)
        return dict(go_to=moved, facts_used=used, say=say, facts=[facts[u] for u in used], valid=not rec["errors"],
                    fallback=rec["fallback"], source="llm")
