"""Observe real input-ID transfers on the training thread during one PPO update."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe
import numpy as np
import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode


class InputTransfers(TorchDispatchMode):
    def __init__(self, input_ids):
        super().__init__()
        # Four consecutive IDs distinguish rows across packing, padding and views.
        self.prefixes = {tuple(row[:4].tolist()): i for i, row in enumerate(input_ids)}
        self.first = np.array([key[0] for key in self.prefixes])
        self.seen = set()
        self.live = {}
        self.max_transfer = 0
        self.max_resident = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func == torch.ops.aten._to_copy.default:
            source = args[0]
        elif func == torch.ops.aten.copy_.default:
            source = args[1]
        else:
            return out
        if (
            out.device.type != "cuda"
            or source.device.type != "cpu"
            or source.dtype not in (torch.long, torch.int32)
        ):
            return out
        flat = source.detach().contiguous().view(-1).numpy()
        positions = {}
        for start in np.flatnonzero(np.isin(flat, self.first)):
            index = self.prefixes.get(tuple(flat[start : start + 4]))
            if index is not None:
                positions[int(start)] = index
        if positions:
            rows = set(positions.values())
            self.seen.update(rows)
            self.live = {
                key: item for key, item in self.live.items() if not item[0].expired()
            }
            storage = out.untyped_storage()
            key = storage._cdata
            if key not in self.live:
                self.live[key] = (StorageWeakRef(storage), {})
            entries = self.live[key][1]
            # A preallocated staging buffer can be reused or sliced. Replace
            # overwritten row signatures instead of accumulating its past contents.
            for offset, index in positions.items():
                logical = np.unravel_index(offset, tuple(out.shape))
                physical = out.storage_offset() + sum(
                    int(i) * stride for i, stride in zip(logical, out.stride())
                )
                entries[physical] = index
            self.max_transfer = max(self.max_transfer, len(rows))
            self.max_resident = max(
                self.max_resident,
                len(set().union(*(item[1].values() for item in self.live.values()))),
            )
        return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("count", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--length", type=int, default=1024)
    a = p.parse_args()
    original = probe.update

    def observed(client, data):
        if data[0]["input_ids"].shape[0] != a.count:
            return original(client, data)
        monitor = InputTransfers(data[0]["input_ids"])
        probe.guard._submit_to_engine_thread("start-observation", monitor.__enter__)
        try:
            original(client, data)
        finally:
            probe.guard._submit_to_engine_thread(
                "finish-observation", lambda: monitor.__exit__(None, None, None)
            )
        a.out.mkdir(exist_ok=True, parents=True)
        result = dict(
            count=a.count,
            rows_observed=len(monitor.seen),
            max_rows_per_transfer=monitor.max_transfer,
            max_rows_in_live_transfers=monitor.max_resident,
        )
        (a.out / "residency.json").write_text(json.dumps(result, indent=2))

    probe.update = observed
    probe.main()


if __name__ == "__main__":
    main()
