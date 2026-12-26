"""Hugging Face exports: env tasksets and eval runs round-trip through `datasets` (no network)."""
import json
import os

import numpy as np
import pytest
import soundfile as sf

from vrgym import hf, tasks

datasets = pytest.importorskip("datasets")


def test_export_env_tasksets_round_trip(tmp_path):
    train = tmp_path / "train"
    tasks.generate("chef-scheduler", ["L2"], [5, 6], str(train), log=lambda *_: None)
    out = tmp_path / "hf_env"
    hf.export_env(str(out), train_dir=str(train))
    bench = datasets.load_dataset(str(out), "benchmark", split="test", cache_dir=str(tmp_path / "cache"))
    tr = datasets.load_dataset(str(out), "train", split="train", cache_dir=str(tmp_path / "cache"))
    assert len(bench) == 5 and len(tr) == 2 and set(tr["split"]) == {"train"}
    row = tr[0]
    spec = json.loads(row["spec"])
    assert spec == json.load(open(out / "tasks_train" / "chef-scheduler" / f"{row['task_id']}.json"))
    assert row["briefing"].startswith("You are the head chef") and json.loads(row["tools"])
    card = (out / "README.md").read_text()
    assert "{{" not in card and "- rl-environment" in card and "2 tasks: levels L2" in card


def _episode(d, agent, task_id, success, run=1):
    os.makedirs(d)
    sf.write(os.path.join(d, "call.wav"), np.zeros(2400, dtype="float32"), 24000)
    ep = dict(id=os.path.basename(d), world="chef-scheduler", task_id=task_id, level="L1", agent=agent, run=run,
              agent_info={"model": agent, "hearing": "audio", "base_url_host": "secret-gateway"}, simulator="sim",
              success=success, reasons=[] if success else ["no submit"], end_reason="submit" if success else "battery",
              minutes=10.0, budget=40.0, ref_minutes=8.0, turns=4, n_tools=3, tool_errors=0, spec={"hidden": 1},
              timeline=[dict(who="agent", text="hi", start=0, end=1, calls=[dict(name="submit", args={},
                                                                                  result="submitted", snapshot={})])])
    json.dump(ep, open(os.path.join(d, "episode.json"), "w"))


def test_export_runs_splits_leaderboard_and_privacy(tmp_path):
    runs = tmp_path / "runs"
    _episode(str(runs / "a1"), "model-x.1", "chef-scheduler-01", True)
    _episode(str(runs / "a2"), "model-x.1", "chef-scheduler-01", False, run=2)
    _episode(str(runs / "c1"), "control-random", "chef-scheduler-01", False)
    out = tmp_path / "hf_runs"
    hf.export_runs(str(runs), str(out))
    eps = datasets.load_dataset(str(out), "episodes", split="model_x_1", cache_dir=str(tmp_path / "cache")).cast_column("audio", datasets.Audio(decode=False))
    assert len(eps) == 2 and eps[0]["audio"]["bytes"][:4] == b"fLaC"
    assert len(datasets.load_dataset(str(out), "episodes", split="controls", cache_dir=str(tmp_path / "cache"))) == 1
    lb = {r["agent"]: r for r in datasets.load_dataset(str(out), "leaderboard", split="results", cache_dir=str(tmp_path / "cache"))}
    assert lb["model-x.1"]["pass_at_1"] == 0.5 and lb["model-x.1"]["pass_at_k"] == 1.0
    assert lb["model-x.1"]["chef-scheduler-01"] == "1/2" and lb["control-random"]["kind"] == "control"
    blob = json.dumps(eps[0]["episode"]) + eps[0]["agent_info"] + (out / "README.md").read_text()
    assert "secret-gateway" not in blob and '"hidden"' not in eps[0]["episode"] and "{{" not in blob
