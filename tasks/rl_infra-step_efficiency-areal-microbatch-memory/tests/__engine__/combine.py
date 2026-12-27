"""Require every declared operation as well as the full long-context update."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scope_grade import CASES, passed


def combine(long_run, extra):
    result = dict(long_run)
    if len(result) != 7 or not all(type(v) is bool for v in result.values()):
        raise ValueError("incomplete PPO verdict")
    for role, ops in CASES.items():
        for op in ops:
            checks = extra.get(role, {}).get(op, {})
            result[f"{role}_{op.replace('.', '_')}"] = passed({op: checks})
    return {"checks": result, "reward": int(all(result.values()))}


if __name__ == "__main__":
    root = Path(sys.argv[1])
    ppo = json.loads((root / "ppo/decision.json").read_text())
    scope = json.loads((root / "scope/scope.json").read_text())
    final = combine(ppo["candidate"]["checks"], scope)
    (root / "decision.json").write_text(json.dumps({"candidate": final}, indent=2))
