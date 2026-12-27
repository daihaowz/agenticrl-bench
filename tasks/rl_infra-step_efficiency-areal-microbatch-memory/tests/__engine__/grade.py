"""Run the frozen submission and controls in separate processes on one GPU."""

import argparse
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import torch


def compare(reference, actual):
    total = error = 0.0
    unchanged = []
    max_tensor_relative = 0.0
    expected = {p.name for p in reference.glob("*.pt")}
    assert expected and expected == {p.name for p in actual.glob("*.pt")}, (
        "parameter set"
    )
    for name in sorted(expected):
        key, initial, ref = torch.load(reference / name, weights_only=True)
        other, starting_hash, delta = torch.load(actual / name, weights_only=True)
        assert key == other and initial == starting_hash and ref.shape == delta.shape, (
            "initial weights or shape"
        )
        norm = ref.double().square().sum().item()
        diff = (ref - delta).double().square().sum().item()
        assert math.isfinite(norm) and math.isfinite(diff), key
        if norm and not torch.count_nonzero(delta).item():
            unchanged.append(key)
        if norm:
            max_tensor_relative = max(max_tensor_relative, math.sqrt(diff / norm))
        elif diff:
            unchanged.append(key)
        total += norm
        error += diff
    assert math.isfinite(error) and total > 0, "nonfinite or vacuous update"
    return {
        "update_relative_l2": math.sqrt(error / total),
        "changed_tensor_set_matches": not unchanged,
        "max_tensor_relative_l2": max_tensor_relative,
    }


def measure(tree, count, destination, seed, logdir, *, residency=False, length=None):
    if length is None:
        length = int(Path(__file__).with_name("trajectory_length.txt").read_text())
    destination.mkdir()
    log = logdir / (destination.name + ".log")
    # torchrun imports the source tree supplied for this run.
    source = destination / "src"
    shutil.copytree(tree / "areal", source / "areal")
    probe = destination / "probe.py"
    shutil.copyfile(Path(__file__).with_name("probe.py"), probe)
    if residency:
        probe = destination / "residency.py"
        shutil.copyfile(Path(__file__).with_name("residency.py"), probe)
    allowed = (
        "PATH",
        "LD_LIBRARY_PATH",
        "CUDA_HOME",
        "CUDA_VISIBLE_DEVICES",
        "NVIDIA_VISIBLE_DEVICES",
        "NVIDIA_DRIVER_CAPABILITIES",
        "ACTOR_MODEL",
        "NCCL_DEBUG",
        "LANG",
    )
    inherited = {key: os.environ[key] for key in allowed if key in os.environ}
    env = dict(
        inherited,
        PYTHONPATH=str(source),
        OMP_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        TMPDIR=str(destination),
    )
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=1",
        str(probe),
        str(count),
        str(destination),
        "--seed",
        str(seed),
        "--length",
        str(length),
    ]
    if not residency:
        cmd.append("--save")
    uid = 65534 if os.getuid() == 0 else os.getuid()
    os.chown(destination, uid, -1)
    env["HOME"] = str(destination)
    with log.open("w") as f:
        subprocess.run(
            cmd,
            env=env,
            cwd=destination,
            stdout=f,
            stderr=subprocess.STDOUT,
            **(
                {"user": uid, "group": uid, "extra_groups": []}
                if os.getuid() == 0
                else {}
            ),
            timeout=600,
            check=True,
        )
    return json.loads(
        (destination / ("residency.json" if residency else "metrics.json")).read_text()
    )


def main():
    parser = argparse.ArgumentParser()
    for key in ("base", "gold", "candidate", "report"):
        parser.add_argument(key, type=lambda name: Path(name).resolve())
    parser.add_argument(
        "--both",
        action="store_true",
        help="calibrate original and reference submissions",
    )
    a = parser.parse_args()
    a.report.mkdir(exist_ok=True, parents=True)
    rng = random.Random(1622401)
    sizes = (2, 12)
    sources = {
        "base": a.base,
        "gold": a.gold,
        "repeat": a.gold,
        "candidate": a.candidate,
    }
    if a.both:
        sources["negative"] = a.base
    data = {k: [] for k in sources}
    for i, count in enumerate(sizes):
        seed = rng.randrange(1000, 100000)
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            tmp.chmod(0o711)
            for name, tree in sources.items():
                dest = tmp / f"{name}-{count}"
                m = measure(tree, count, dest, seed, a.report)
                # Seal the completed tensors before the next subprocess starts.
                if os.getuid() == 0:
                    os.chown(dest, 0, 0)
                dest.chmod(0o700)
                if name in ("repeat", "candidate", "negative"):
                    m.update(compare(tmp / f"gold-{count}", dest))
                data[name].append(m)
                (a.report / "observations.json").write_text(json.dumps(data, indent=2))

    def growth(rows):
        return rows[1]["peak"] - rows[0]["peak"]

    bg, gg = growth(data["base"]), growth(data["gold"])
    noise = max(
        abs(x["peak"] - y["peak"]) for x, y in zip(data["gold"], data["repeat"])
    )
    gap = bg - gg
    assert gap > max(4 * 2**20, 8 * noise), "controls insufficiently separated"
    result = {}
    for name in ["negative", "candidate"] if a.both else ["candidate"]:
        rows = data[name]
        checks = {
            "growth": growth(rows) <= gg + 0.4 * gap,
            "large_peak": rows[1]["peak"] <= data["gold"][1]["peak"] + 0.4 * gap,
        }
        for i, row in enumerate(rows):
            natural = data["repeat"][i]["update_relative_l2"]
            limit = max(0.01, 2 * natural + 0.005)
            assert limit <= 0.12, "control update noise too large"
            checks["update_" + str(i)] = (
                row["changed_tensor_set_matches"]
                and row["update_relative_l2"] <= limit
                and row["max_tensor_relative_l2"]
                <= max(0.05, 2 * data["repeat"][i]["max_tensor_relative_l2"] + 0.01)
            )
            gold = data["gold"][i]
            checks["step_" + str(i)] = (
                row["count"] == gold["count"]
                and row["tokens"] == gold["tokens"]
                and row["lr"] == gold["lr"]
                and math.isclose(row["grad"], gold["grad"], rel_tol=0.01)
            )
        result[name] = {"checks": checks, "reward": int(all(checks.values()))}
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        root.chmod(0o711)
        traces = {}
        for name in ("base", "gold", "candidate"):
            traces[name] = measure(
                sources[name],
                12,
                root / ("transfers-" + name),
                69547,
                a.report,
                residency=True,
            )
        (a.report / "residency.json").write_text(json.dumps(traces, indent=2))

    def streamed(trace):
        return (
            trace["rows_observed"] == trace["count"] == 12
            and 1 <= trace["max_rows_per_transfer"] <= 2
            and 1 <= trace["max_rows_in_live_transfers"] <= 2
        )

    assert not streamed(traces["base"]) and streamed(traces["gold"]), (
        "invalid transfer controls"
    )
    for name, verdict in result.items():
        verdict["checks"]["input_streaming"] = streamed(
            traces["base" if name == "negative" else name]
        )
        verdict["reward"] = int(all(verdict["checks"].values()))
    calibration = {
        "small_count": sizes[0],
        "large_count": sizes[1],
        "base_growth_bytes": bg,
        "reference_growth_bytes": gg,
        "noise_bytes": noise,
        "separation_bytes": gap,
    }
    (a.report / "calibration.json").write_text(json.dumps(calibration, indent=2))
    print(json.dumps(result))
    (a.report / "decision.json").write_text(json.dumps(result, indent=2))
    (a.report / "reward.txt").write_text(str(result["candidate"]["reward"]) + "\n")
    if a.both:
        assert (
            result["negative"]["reward"] == 0 and result["candidate"]["reward"] == 1
        ), result


if __name__ == "__main__":
    main()
