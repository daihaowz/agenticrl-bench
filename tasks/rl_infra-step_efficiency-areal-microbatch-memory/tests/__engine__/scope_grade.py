"""Grade service behavior on one GPU."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
# Expected externally visible operations. Missing results fail closed.
CASES = {
    "handoff": [
        "cuda_batch",
        "legacy_plugin",
        "v2_plugin",
        "offload",
        "local",
        "legacy_unavailable",
        "v2_unavailable",
    ],
    "actor": ["worker.compute_logp", "guard.compute_logp", "worker.ppo_update"],
    "sft": [
        "worker.evaluate_lm",
        "guard.evaluate_lm",
        "worker.train_lm",
        "guard.train_lm",
    ],
    "dpo": ["guard.compute_logp", "guard.evaluate_dpo", "guard.train_dpo"],
    "critic": [
        "worker.compute_values",
        "guard.compute_values",
        "worker.ppo_update",
        "guard.ppo_update",
    ],
    "rw": [
        "worker.evaluate_rw",
        "guard.evaluate_rw",
        "worker.train_rw",
        "guard.train_rw",
    ],
    "tree": ["worker.ppo_update"],
    "containers": ["move", "broadcast", "tree", "stats"],
}


for role, methods in {
    "actor": ["compute_logp"],
    "critic": ["compute_values", "ppo_update"],
    "sft": ["evaluate_lm", "train_lm"],
    "dpo": ["compute_logp", "evaluate_dpo", "train_dpo"],
    "rw": ["evaluate_rw", "train_rw"],
}.items():
    CASES[role].extend("local." + method for method in methods)


def close(actual, expected, *, rel=0.01, absolute=1e-5):
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(
                close(actual[k], v, rel=rel, absolute=absolute)
                for k, v in expected.items()
            )
        )
    if expected is None:
        return actual is None
    try:
        x, y = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
        return bool(
            x.shape == y.shape
            and np.isfinite(x).all()
            and np.isfinite(y).all()
            and np.allclose(x, y, rtol=rel, atol=absolute)
        )
    except (TypeError, ValueError):
        return False


def judge(role, actual, reference):
    result = {}
    for key in CASES[role]:
        x = actual.get(key, {})
        g = reference.get(key, {})
        if role == "handoff" and key == "cuda_batch":
            result[key] = {
                "released": x.get("released") is True,
                "steps": len(x.get("steps", [])) == 2
                and all(t[0] == 1 and t[1] > 0 for t in x["steps"])
                and close(x["steps"], g["steps"]),
                "update": x.get("changed", 0) > 0
                and x["changed"] == g["changed"]
                and close(x.get("updates"), g["updates"], rel=0.015, absolute=2e-5),
            }
            continue
        if role in ("containers", "handoff"):
            result[key] = {"preserves_contract": x.get("pass") is True}
            continue
        if not x or not g or "error" in x or "error" in g:
            result[key] = {"executes": False}
            continue
        pair = role in ("dpo", "rw")
        total, one, live = x.get("transfer", (0, 0, 0))
        training = key.split(".")[-1] in (
            "train_lm",
            "train_dpo",
            "train_rw",
            "ppo_update",
        )
        checks = {
            "input_coverage": total == (2 if role == "rw" else 8),
            "transfer": 0 < one <= 2 * (2 if pair else 1),
            "residency": 0 < live <= 2 * (2 if pair else 1),
        }
        if key.startswith("local."):
            checks = {"released": x.get("released") is True}
        if role == "tree":
            checks["shared_input_storage"] = x.get("copies") == 1
        if training:
            steps = x["steps"]
            checks["optimizer_step"] = (
                len(steps) == 1
                and steps[0][0] == 1
                and steps[0][1] > 0
                and close(steps, g["steps"])
            )
            checks["update"] = (
                x["changed"] == g["changed"]
                and x["changed"] > 0
                and bool(g.get("updates"))
                and close(x.get("updates"), g["updates"], rel=0.015, absolute=2e-5)
            )
        else:
            checks["read_only"] = x["changed"] == 0 and not x["steps"]
        if "compute_" in key:
            checks["forward_output"] = (
                g["result"] is not None
                and np.size(g["result"]) == 8 * 128
                and close(x["result"], g["result"])
            )
        if "evaluate" in key:
            checks["evaluation_metrics"] = bool(g["metrics"]) and close(
                x["metrics"], g["metrics"]
            )
        result[key] = checks
    return result


def run_role(tree, role, log):
    with tempfile.TemporaryDirectory() as temp:
        d = Path(temp)
        d.chmod(0o755)
        shutil.copytree(tree / "areal", d / "source/areal")
        for f in ("scope_probe.py", "residency.py", "probe.py"):
            shutil.copyfile(HERE / f, d / f)
        out = d / "out"
        out.mkdir()
        uid = 65534 if os.getuid() == 0 else os.getuid()
        os.chown(out, uid, -1)
        env = {
            k: os.environ[k]
            for k in (
                "PATH",
                "LD_LIBRARY_PATH",
                "CUDA_HOME",
                "CUDA_VISIBLE_DEVICES",
                "NVIDIA_VISIBLE_DEVICES",
                "NVIDIA_DRIVER_CAPABILITIES",
                "ACTOR_MODEL",
                "LANG",
            )
            if k in os.environ
        }
        env.update(
            HOME=str(out),
            TMPDIR=str(out),
            PYTHONPATH=str(d / "source"),
            HF_HUB_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS="1",
        )
        with log.open("w") as stream:
            try:
                rc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "torch.distributed.run",
                        "--standalone",
                        "--nproc-per-node=1",
                        str(d / "scope_probe.py"),
                        role,
                        str(out),
                    ],
                    cwd=out,
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    timeout=600,
                    **(
                        {"user": uid, "group": uid, "extra_groups": []}
                        if os.getuid() == 0
                        else {}
                    ),
                ).returncode
            except subprocess.TimeoutExpired:
                rc = 124
        return (
            json.loads((out / "behavior.json").read_text())
            if rc == 0 and (out / "behavior.json").exists()
            else {}
        )


def passed(results):
    return bool(results) and all(
        checks and all(checks.values()) for checks in results.values()
    )


def main():
    p = argparse.ArgumentParser()
    for k in ("gold", "candidate", "report"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    a.report.mkdir(exist_ok=True, parents=True)
    gates = {}
    for role in CASES:
        g = run_role(a.gold, role, a.report / f"gold-{role}.log")
        if not passed(judge(role, g, g)):
            raise RuntimeError(
                f"Invalid reference control for {role}: {judge(role, g, g)}"
            )
        x = run_role(a.candidate, role, a.report / f"candidate-{role}.log")
        gates[role] = judge(role, x, g)
        (a.report / "scope.json").write_text(json.dumps(gates, indent=2))


if __name__ == "__main__":
    main()
