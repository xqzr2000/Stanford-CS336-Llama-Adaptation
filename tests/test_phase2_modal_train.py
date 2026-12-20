"""Phase 2 part 4: the Modal launcher's presets, checked without Modal credentials or a GPU.

``uv run modal`` has no PyTorch, so the launcher must import without it; and every
preset must give the trainer settings it accepts, so a typo fails here, not on the
paid node.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("modal")

from track3 import modal_train  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_launcher_imports_without_pytorch():
    code = ("import sys; sys.modules['torch'] = None\n"
            "from track3 import modal_train\n"
            "for p in modal_train.PRESETS: modal_train.build_configs(p)\n"
            "print('ok')")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0 and result.stdout.strip() == "ok", result.stderr[-2000:]


@pytest.mark.parametrize("preset", sorted(modal_train.PRESETS))
def test_presets_are_valid_trainer_configs(preset):
    configs = modal_train.build_configs(preset)
    module = modal_train.PRESETS[preset].get("module", "track3.trainer")
    config_cls = modal_train.MODULES[module][0]
    assert configs and all(isinstance(config_cls.from_dict(c), config_cls) for c in configs)
    for c in configs:
        assert c["out_dir"] == f"/vol/runs/{c['run']}"
        assert c["attention_backend"] == "fa3"
        usd = c["time_limit_minutes"] / 60 * modal_train.USD_PER_HOUR
        assert usd < modal_train.PRESETS[preset]["max_usd"]
        if module != "track3.trainer":  # Phase 6: from another run's checkpoints, on the chat data
            assert c["data_dir"] == modal_train.CHAT_DATA and c["base_checkpoint"].endswith("/checkpoints")
            continue
        assert c["compile"] and c["compute_dtype"] == "bfloat16"
        # CORE runs at the end of the smoke, rehearsal and full runs, on the bundle the data app puts there
        assert (c.get("core_bundle") == modal_train.EVAL_BUNDLE) == (preset != "pilot")


def test_pilot_resumes_across_two_calls():
    first, second = modal_train.build_configs("pilot")
    assert (first["max_steps"], second["max_steps"]) == (100, 200)
    assert first["out_dir"] == second["out_dir"] and first["depth"] == 24


def test_overrides_run_names_and_caps():
    (c,) = modal_train.build_configs("rehearsal", run="rehearsal-d12-gate-on", overrides={"head_gate": True},
                                     max_usd=19)
    assert c["head_gate"] and c["out_dir"].endswith("rehearsal-d12-gate-on")
    assert c["time_limit_minutes"] == pytest.approx(0.9 * 19 / 38 * 60 - 8)  # 8 minutes kept for CORE
    with pytest.raises(ValueError, match="unknown config keys"):
        modal_train.build_configs("smoke", overrides={"head_gates": True})
    with pytest.raises(ValueError, match="unknown preset"):
        modal_train.build_configs("ful")


def test_driver_is_not_preemptible():
    # The pilot's driver was preempted and restarted, and started its calls again while the first
    # training call still ran: for the full run, two 8-GPU containers on one run (track3/modal_train.py).
    src = (ROOT / "track3" / "modal_train.py").read_text()
    head = src[:src.index("def driver(")].rsplit("@app.function(", 1)[1]
    assert "nonpreemptible=True" in head


def test_launches_do_not_wait_on_remote():
    # December 20: the launcher waited on the driver with .remote(); stopping the Codespace cancelled
    # that call, and with it the full run at step 342, despite --detach. A spawned call doesn't
    # depend on the terminal (Modal's long-training example does the same).
    src = (ROOT / "track3" / "modal_train.py").read_text()
    main = src[src.index("def main("):]
    assert "driver.spawn(" in main and "driver.remote(" not in main
    assert "detach_test.spawn(" in main
    data = (ROOT / "track3" / "modal_data.py").read_text()
    assert "pipeline.spawn(" in data and "pipeline.remote(" not in data


def test_full_run_checkpoints_often():
    # An interruption loses at most the steps since the last checkpoint: 15 minutes is about USD 10.
    (c,) = modal_train.build_configs("full")
    assert c["checkpoint_minutes"] <= 15


def test_latest_reads_the_checkpoint_pointer(tmp_path):
    assert modal_train._latest(tmp_path) == ""
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "LATEST").write_text("step_000250\n")
    assert modal_train._latest(tmp_path) == "step_000250"
