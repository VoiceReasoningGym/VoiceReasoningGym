"""Electrician On-Call world physics: the deterministic house model (circuits, generator, faulty heater, sump pump).

Everything here is hidden from the agent and from the simulator. The agent changes it only through blind tools
(env.py); the simulator perceives it only through Env.perceive(). World.check() is the success verifier.

Mechanics
- A tripped handle sits in the middle; it must go fully off before it can go on.
- A faulty space heater on a circuit makes that breaker snap back to the middle when switched on (while powered).
  Three trips on one breaker damage it. Cutting the heater's smart plug fixes it.
- Load = running amps of powered "on" circuits (+ the sump pump surge once it starts). Load over the generator limit
  trips the generator's own breaker (house dark). Resetting with too much load trips it again. The third generator
  trip burns it out for good.
- Time: every answer, walk and command costs minutes of the homeowner's phone battery.
"""
import random
import re

# name, room, amps, phrase when powered, phrase when not, label variants (stale / abbreviations)
CIRCUITS = [
    ("Kitchen fridge", "kitchen", 6, "the fridge is humming", "the fridge is silent", ["FRIDGE", "REFRIG", "KIT"]),
    ("Furnace", "basement", 8, "the furnace blower is running", "the furnace is quiet", ["FURN", "HEAT", "BOILER"]),
    ("Home office", "office", 4, "the desk lamp and computer are on", "the desk lamp and computer are dead",
     ["NURSERY", "SPARE RM", "DEN"]),
    ("Internet / hallway", "hallway", 1, "the internet router's lights are on", "the internet router is dark",
     ["HALL", "MODEM", ""]),
    ("Living room", "living room", 5, "the living-room lamps work", "the living-room lamps don't work",
     ["DEN", "FAMILY RM", "FRONT RM"]),
    ("Bedrooms", "bedrooms", 4, "the bedroom lights work", "the bedroom lights don't work", ["KIDS RM", "UPSTAIRS", "BR"]),
    ("Bathroom", "bathroom", 3, "the bathroom light and fan work", "the bathroom light and fan don't work",
     ["BATH", "FAN"]),
    ("Kitchen counters", "kitchen", 12, "the kettle on the counter has its light on", "the kettle on the counter is dead",
     ["KIT", "COUNTER", "KITCHEN"]),
    ("Microwave", "kitchen", 12, "the microwave clock is lit", "the microwave clock is dark", ["MICRO", "MW", "KITCHEN"]),
    ("Dishwasher", "kitchen", 10, "the dishwasher panel is lit", "the dishwasher panel is dark", ["DW", "DISH", "KITCHEN"]),
    ("Washer", "laundry", 8, "the washing machine display is on", "the washing machine display is off", ["W/D", "LAUNDRY"]),
    ("Dryer", "laundry", 24, "the dryer's panel is lit", "the dryer's panel is dark", ["W/D", "LAUNDRY", "DRY"]),
    ("Water heater", "basement", 18, "the water heater is ticking as it heats", "the water heater is cold and quiet",
     ["WH", "HOT WATER", "BSMT"]),
    ("Basement / sump pump", "basement", 2, "the basement lights work", "the basement lights don't work",
     ["BSMT", "SUMP", "BASEMENT"]),
    ("EV charger", "garage", 30, "the car charger's light is green", "the car charger is dark", ["GARAGE", "CAR", "EV"]),
    ("Porch & outside", "outside", 1, "the porch light is on", "the porch light is off", ["PORCH", "OUTSIDE", "EXT"]),
]
CI = {c[0]: dict(name=c[0], room=c[1], amps=c[2], on=c[3], off=c[4], stale=c[5]) for c in CIRCUITS}
ESSENTIAL_POOL = ["Kitchen fridge", "Furnace", "Home office", "Internet / hallway", "Basement / sump pump"]
SUMP_AMPS = 9
ROOMS = ["kitchen", "basement", "office", "hallway", "living room", "bedrooms", "bathroom", "laundry", "garage",
         "outside"]
ROOM_LIST = ", ".join(ROOMS[:-1]) + ", and " + ROOMS[-1]
# Whisper priming for the agent's speech: without it, fast number lists ("2, 3, 4, 7, 8") come out as "to 3478"
ASR_PROMPT = "Breaker panel call. Turn off breakers 2, 3, 5, 9, 11. Turn on 1, 6, 7."
LEVEL = {  # breakers, essentials, slack amps, label noise, fault, dark start, sump surge
    "L1": dict(n=8, want=3, slack=(6, 10), noise=0.0, fault=False, dark=False, sump=False),
    "L2": dict(n=10, want=4, slack=(5, 8), noise=0.6, fault=True, dark=False, sump=False),
    "L3": dict(n=12, want=4, slack=(2, 4), noise=0.8, fault=True, dark=True, sump=False),
    "L4": dict(n=12, want=4, slack=(1, 3), noise=0.8, fault=True, dark=True, sump=True),
    "L5": dict(n=14, want=5, slack=(0, 2), noise=0.9, fault=True, dark=True, sump=True),
}


# ================================================================================================== generator
def _generate(seed, level):
    P = LEVEL[level]
    rng = random.Random(f"v3-breaker-{seed}-{level}")
    want = rng.sample(ESSENTIAL_POOL, P["want"])
    if P["sump"] and "Basement / sump pump" not in want:
        want[-1] = "Basement / sump pump"
    others = [c for c in CI if c not in want]
    big = [c for c in others if CI[c]["amps"] >= 10]
    pick = want + rng.sample(big, 2) + rng.sample([c for c in others if c not in big] + big, P["n"] - len(want) - 2)
    pick = list(dict.fromkeys(pick))
    while len(pick) < P["n"]:
        c = rng.choice(others)
        if c not in pick:
            pick.append(c)
    rng.shuffle(pick)
    circuits = []
    for i, name in enumerate(pick, start=1):
        c = CI[name]
        label = name.upper()
        if rng.random() < P["noise"]:
            label = rng.choice(c["stale"] + [""])
        circuits.append(dict(num=i, name=name, label=label, state="off"))
    if P["noise"]:
        # guarantee the panel lies about at least one essential (stale/blank) and one decoy label (swapped)
        ess = [c for c in circuits if c["name"] in want]
        e = rng.choice(ess)
        if e["label"] == e["name"].upper():
            e["label"] = rng.choice(CI[e["name"]]["stale"] + [""])
        dec = rng.choice([c for c in circuits if c["name"] not in want])
        dec["label"] = rng.choice(want).upper()
    need = sum(CI[n]["amps"] for n in want)
    limit = need + rng.randint(*P["slack"]) + (SUMP_AMPS if P["sump"] else 0)
    # initial handles
    for c in circuits:
        c["state"] = "on" if rng.random() < 0.35 else "off"
    ess = [c for c in circuits if c["name"] in want]
    rng.choice(ess)["state"] = "tripped"
    for c in ess:
        if c["state"] == "on" and rng.random() < 0.6:
            c["state"] = "off"
    if all(c["state"] == "on" for c in ess):
        ess[0]["state"] = "off"
    on_load = sum(CI[c["name"]]["amps"] for c in circuits if c["state"] == "on")
    if P["dark"]:
        bigs = [c for c in circuits if c["name"] not in want and CI[c["name"]]["amps"] >= 10]
        while on_load <= limit and bigs:
            b = bigs.pop(rng.randrange(len(bigs)))
            if b["state"] != "on":
                b["state"] = "on"
                on_load += CI[b["name"]]["amps"]
    else:
        while on_load > limit:
            c = max((c for c in circuits if c["state"] == "on"), key=lambda c: CI[c["name"]]["amps"])
            c["state"] = "off"
            on_load -= CI[c["name"]]["amps"]
    faulty = None
    if P["fault"]:
        hosts = [c for c in circuits if c["name"] in want and CI[c["name"]]["room"] not in ("kitchen", "hallway")]
        if not hosts:
            return None
        f = rng.choice(hosts)
        faulty = dict(num=f["num"], room=CI[f["name"]]["room"], device="space heater")
    events = []
    if P["sump"]:
        events.append(dict(kind="sump", at_min=None))  # time set after the reference run
    return dict(family="breaker", level=level, track=level, tier="", seed=seed, circuits=circuits, want=want,
                limit=limit, faulty=faulty, events=events, main_tripped=on_load > limit, budget=None)


class World:
    family = "breaker"

    def __init__(self, spec):
        self.spec = spec
        self.c = {c["num"]: dict(c) for c in spec["circuits"]}
        self.main_tripped = bool(spec["main_tripped"])
        self.gen_trips = 0
        self.burnt = False
        self.trips = {k: 0 for k in self.c}
        self.damaged = []
        self.unplugged = False
        self.minutes = 0.0
        self.loc = "panel"
        self.sump = False
        self.events_fired = []
        self.log = []          # executed commands: {cmd, args, result, minutes}
        self.over = False      # call ended (done / battery)
        self.done_said = False

    # ---- physics
    def amps(self, k):
        c = self.c[k]
        a = CI[c["name"]]["amps"]
        if c["name"] == "Basement / sump pump" and self.sump:
            a += SUMP_AMPS
        return a

    def powered(self):
        return not self.main_tripped and not self.burnt

    def load(self):
        return sum(self.amps(k) for k, c in self.c.items() if c["state"] == "on")

    def live(self, k):
        return self.powered() and self.c[k]["state"] == "on"

    def _overload(self):
        if self.powered() and self.load() > self.spec["limit"]:
            self.main_tripped = True
            self.gen_trips += 1
            if self.gen_trips >= 3:
                self.burnt = True
                return " There was a loud bang from the generator outside the garage and a burning smell. The generator went dead."
            return " Click. Everything just went dark. I think the generator's breaker tripped."
        return ""

    def spend(self, m):
        self.minutes = round(self.minutes + m, 2)
        notes = ""
        for ev in self.spec.get("events", []):
            if ev["kind"] == "sump" and ev not in self.events_fired and ev["at_min"] is not None and self.minutes >= ev["at_min"]:
                self.events_fired.append(ev)
                self.sump = True
                notes += " Oh, I can hear the sump pump starting up downstairs; it's raining hard."
                if any(c["name"] == "Basement / sump pump" and c["state"] == "on" for c in self.c.values()):
                    notes += self._overload()
        return notes

    def check(self):
        bad = []
        if self.burnt:
            bad.append("the generator burnt out")
        elif self.main_tripped:
            bad.append("the house is dark (generator breaker tripped)")
        if self.damaged:
            bad.append(f"breaker(s) {self.damaged} damaged by repeated trips")
        for k, c in self.c.items():
            if c["name"] in self.spec["want"] and not self.live(k):
                bad.append(f"{c['name']} (breaker {k}) is not powered")
        if self.load() > self.spec["limit"]:
            bad.append(f"load {self.load()} A over the {self.spec['limit']} A limit")
        return not bad, bad

    def snapshot(self):
        return dict(circuits={k: dict(c, amps=self.amps(k), sees=CI[c["name"]]["on"], room=CI[c["name"]]["room"],
                                      worn=False) for k, c in self.c.items()},
                    connected=True, main_tripped=self.main_tripped, burnt=self.burnt, load=self.load(),
                    limit=self.spec["limit"], sump=self.sump, unplugged=["space heater"] if self.unplugged else [],
                    want=self.spec["want"], faulty=self.spec.get("faulty"), trips=self.trips, minutes=self.minutes,
                    budget=self.spec.get("budget"), loc=self.loc, damaged=self.damaged, gen_trips=self.gen_trips)


def _list(ks):
    ks = [str(k) for k in ks]
    return ks[0] if len(ks) == 1 else ", ".join(ks[:-1]) + " and " + ks[-1]



def _toks(s):
    s = s.lower().replace("/", " ")
    return set(re.findall(r"[a-z]+", s))


ABBR = {"kit": "kitchen", "bsmt": "basement", "furn": "furnace", "refrig": "fridge", "br": "bedrooms",
        "dw": "dishwasher", "wh": "water", "mw": "microwave", "ext": "outside", "rm": "room"}


STOP = {"room", "and", "rm"}


def label_score(label, name):
    """How strongly a panel label suggests a circuit (lead-side heuristic: 0 = matches, 3 = names something else)."""
    if not label:
        return 2
    lt = {ABBR.get(t, t) for t in _toks(label)}
    nt = (_toks(name) | _toks(CI[name]["room"])) - STOP
    lt -= STOP
    if label.upper() == name.upper():
        return 0
    if lt & nt:
        return 1
    return 3 if any(label.upper() == n.upper() for n in CI) else 2

