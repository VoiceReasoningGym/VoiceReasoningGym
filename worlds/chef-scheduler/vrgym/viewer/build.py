"""Build the static call viewer from episode folders (episode.json + call.wav).

    vrgym view --runs runs/ --out site/

Tool calls happen before the agent speaks; to make them watchable a short silent window is inserted before the agent's
line (about 0.8 s per command) and each world snapshot is timed inside it. When the simulator walks somewhere, a short
walking window is inserted before its reply. Audio is transcoded to mp3 (needs ffmpeg). The output folder is a fully
static site (index.html + index.json + ep/*.json|mp3) that can be served by any web server or a static HF Space.
"""
import glob
import html
import json
import os
import shutil
import subprocess
import time

import numpy as np
import soundfile as sf

from .. import worlds
from ..hf import drop_private
from ..report import MULTIPLES, summarize

STATIC = os.path.join(os.path.dirname(__file__), "static")
PAUSE = 0.5


def retime(ep, wav, sr):
    out, t = [], 0.0
    for e in ep["timeline"]:
        seg = wav[int(e["start"] * sr):int(e["end"] * sr)]
        steps = []
        if e["who"] == "agent":
            steps = [dict(kind="tool", tool=c["name"], args=c["args"], result=c["result"], snap=c.get("snapshot"))
                     for c in e.get("calls") or []]
        elif e.get("go_to"):
            steps = [dict(kind="walk", tool="walks to", args={"place": e["go_to"]}, result="", snap=e.get("snapshot"))]
        if steps:
            gap = float(min(max(0.8 * len(steps), 1.2), 10.0))
            out.append(np.zeros(int(gap * sr), np.float32))
            e["act"] = [round(t, 2), round(t + gap, 2)]
            for i, s in enumerate(steps):
                s["at"] = round(t + (i + 0.6) * gap / len(steps), 2)
            t += gap
        dur = len(seg) / sr
        e["start"], e["end"] = round(t, 2), round(t + dur, 2)
        if e["who"] != "agent" and e.get("snapshot"):
            steps.append(dict(kind="look", tool="perceives", args={}, result="", snap=e["snapshot"], at=e["start"]))
        e["steps"] = steps
        e.pop("snapshot", None)
        for c in e.get("calls") or []:
            c.pop("snapshot", None)
        out.extend([seg.astype(np.float32), np.zeros(int(PAUSE * sr), np.float32)])
        t += dur + PAUSE
    return np.concatenate(out) if out else np.zeros(sr, np.float32), round(t, 2)


def inspector(ep):
    """World-specific 360° view (hidden spec with proofs, verifier checklist) computed before snapshots are retimed."""
    try:
        ins = getattr(worlds.get(ep["world"]), "inspector", None)
    except Exception:
        return None
    if ins is None or "spec" not in ep:
        return None
    ep["x360"] = dict(world=ins.explain(ep["spec"]), verdict=ins.checklist(ep))
    return ins


def add_effects(ep, ins):
    """Each step's hidden effect on the world (diff to the previous snapshot) and when the night failed."""
    prev, trig = ep.get("snapshot0"), (ep["x360"]["verdict"] or {}).get("trigger")
    for ti, e in enumerate(ep["timeline"]):
        for st in e.get("steps") or []:
            if not st.get("snap"):
                continue
            st["effect"] = ins.diff(prev, st["snap"])
            if trig and "at" not in trig and st["snap"].get("failures"):
                trig.update(at=st["at"], ti=ti)
            prev = st["snap"]
    if trig and "at" not in trig and ep["timeline"]:
        trig.update(at=ep["timeline"][-1]["end"], ti=len(ep["timeline"]) - 1)


def group_of(agent):
    return "oracle" if agent == "oracle" else "control" if agent.startswith("control") else "model"


def world_meta(name):
    w = worlds.get(name)
    return dict(name=name, title=getattr(w, "TITLE", name), summary=getattr(w, "SUMMARY", ""),
                partner=getattr(w, "PARTNER", "simulator"), agent_role=getattr(w, "AGENT_ROLE", "agent"),
                level_notes=getattr(w, "LEVEL_NOTES", {}), simulator_can=getattr(w, "SIMULATOR_CAN", []))


def write_page(out, title):
    """One self-contained index.html (styles and scripts inlined): only data files are fetched, which keeps the page
    working where separate asset requests would need cookies (e.g. a private HF Space inside an iframe)."""
    def read(f):
        with open(os.path.join(STATIC, f), encoding="utf-8") as fh:
            return fh.read()
    page = read("index.html")
    page = page.replace('<link rel="stylesheet" href="style.css">', "<style>\n" + read("style.css") + "</style>")
    for js in ("worlds.js", "app.js"):
        page = page.replace(f'<script src="{js}"></script>', "<script>\n" + read(js) + "</script>")
    page = page.replace("<title>VoiceReasoningGym · Call Viewer</title>", f"<title>{html.escape(title)}</title>")
    page = page.replace('text-decoration:none">VoiceReasoningGym</a>', f'text-decoration:none">{html.escape(title)}</a>')
    assert 'href="style.css"' not in page and '<script src=' not in page
    with open(os.path.join(out, "index.html"), "w", encoding="utf-8") as f:
        f.write(page)


def build(runs, out, title="VoiceReasoningGym"):
    runs = [runs] if isinstance(runs, str) else list(runs)
    if shutil.which("ffmpeg") is None:
        raise SystemExit("vrgym view needs ffmpeg on PATH to encode the call audio "
                         "(apt install ffmpeg, brew install ffmpeg or conda install -c conda-forge ffmpeg)")
    os.makedirs(f"{out}/ep", exist_ok=True)
    write_page(out, title)
    index, light, sims, wnames = [], [], set(), set()
    paths = sorted({p for r in runs for p in glob.glob(os.path.join(r, "**", "episode.json"), recursive=True)})
    for p in paths:
        ep = drop_private(json.load(open(p)))
        wavp = os.path.join(os.path.dirname(p), "call.wav")
        if not os.path.exists(wavp) or "timeline" not in ep:
            continue
        light.append({k: v for k, v in ep.items() if k != "timeline"})
        wav, sr = sf.read(wavp, dtype="float32")
        ins = inspector(ep)
        wav, total = retime(ep, wav, sr)
        if ins:
            add_effects(ep, ins)
        key = ep["id"]
        tmp = f"{out}/ep/{key}.wav"
        sf.write(tmp, wav, sr, subtype="PCM_16")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-ac", "1", "-b:a", "64k",
                        f"{out}/ep/{key}.mp3"], check=True)
        os.remove(tmp)
        g = group_of(ep["agent"])
        ep.update(audio=f"ep/{key}.mp3", duration=total, group=g, key=key)
        json.dump(ep, open(f"{out}/ep/{key}.json", "w"), default=str)
        sims.add(str(ep.get("simulator")))
        wnames.add(ep["world"])
        end = ep["end_reason"]
        end_label = {"submit": "wrong submit", "battery": "out of time"}.get(
            end, "hung up" if str(end).startswith("end_call") else "stalled" if str(end).startswith("stalled") else str(end))
        index.append(dict(key=key, group=g, world=ep["world"], task_id=ep["task_id"], level=ep["level"],
                          agent=ep["agent"], run=ep.get("run", 1), success=ep["success"], duration=total, turns=ep["turns"],
                          minutes=ep["minutes"], budget=ep["budget"], n_tools=ep["n_tools"], end_label=end_label,
                          reasons=ep["reasons"][:3]))
    order = {"oracle": 0, "model": 1, "control": 2}
    index.sort(key=lambda e: (e["task_id"], order.get(e["group"], 3), e["agent"]))
    rows = summarize(light) if light else []
    rows.sort(key=lambda r: (order.get(group_of(r["agent"]), 3), -r["success"], r["agent"]))
    mults = [f"{m:g}" for m in MULTIPLES]
    for r in rows:
        for m in MULTIPLES:
            r[f"success@{m:g}x"] = r.pop(f"success@{m}x")
    meta = dict(title=title, simulator=", ".join(sorted(sims)), built=time.strftime("%Y-%m-%d"))
    json.dump(dict(meta=meta, worlds={w: world_meta(w) for w in sorted(wnames)}, summary=rows, multiples=mults,
                   episodes=index), open(f"{out}/index.json", "w"), indent=1)
    print(f"built {len(index)} calls into {out}")
    return index
