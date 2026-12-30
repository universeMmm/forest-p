"""Compare exact weight payloads for two consecutive CPU SmallAdapter updates.

Synthetic download samples exercise WeightLink's real policy. Only its chosen
mode is counted. The measured payload excludes headers, network traffic,
initial synchronization and gradients. No transfer time is simulated.
"""
import argparse
from contextlib import ExitStack, closing
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from types import SimpleNamespace

import torch

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_frozen_sync import workload
from forest_p import _block_weight_policy, _weight_link as wire
from forest_p.hf import causal_lm_loss
from forest_p.hybrid import HybridTrainer


def _roundtrip(before, after, rate):
    with closing(wire.WeightLink()) as sender, closing(wire.WeightLink()) as peer:
        frame, payload, _ = sender.prepare("0", before, [peer.offer()], True)
        previous = peer.receive("0", frame, payload, len(before))
        if previous != before:
            raise ValueError("Invalid predecessor")
        if rate is not None:
            peer.observed_download(len(payload), len(payload) / rate, "0")
        sender.commit(frame, before)
        peer.commit(frame, previous)
        offers = [peer.offer()]
        started = perf_counter()
        frame, payload, info = sender.prepare("1", after, offers, True)
        encoded = perf_counter()
        decoded = peer.receive("1", frame, payload, len(after))
        finished = perf_counter()
        if decoded != after:
            raise ValueError(f"Weight round-trip mismatch in {frame['mode']}")
        return dict(mode=frame["mode"], reason=info["reason"], payload_bytes=len(payload),
                    prepare_s=encoded - started, receive_s=finished - encoded, exact=True)


def _measure(before, after, repeats):
    if before == after:
        raise ValueError("Expected an actual weight update")
    runs = []
    # Keep any policy fallback separate from successful encodes.
    for rate in (None, 1_000_000, 30_000_000):
        groups = {}
        for _ in range(repeats):
            row = _roundtrip(before, after, rate)
            key = (row["mode"], row["reason"], row["payload_bytes"])
            groups.setdefault(key, []).append(row)
        for rows in groups.values():
            runs.append(dict(rows[0], synthetic_download_Bps=rate, samples=len(rows),
                             prepare_s=median(r["prepare_s"] for r in rows),
                             receive_s=median(r["receive_s"] for r in rows)))
    return dict(raw_bytes=len(after), before_sha256=sha256(before).hexdigest(),
                after_sha256=sha256(after).hexdigest(), runs=runs,
                numpy_delta_size_ok=len(after) >= wire.MIN_WEIGHT_BYTES and len(after) % 4 == 0,
                native_block_size_ok=_block_weight_policy.supported_size(len(after)))


def compare(repeats=3, seed=737):
    if repeats < 1:
        raise ValueError("Expected at least one repeat")
    factory, rows, _ = workload(SimpleNamespace(model_dir=None, max_length=32))
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        model = factory()
        # Extend the real forward path just past the 4 MiB gate, without padding.
        model.base = torch.nn.Sequential(model.base, *(
            torch.nn.Linear(512, 512, bias=False).requires_grad_(False) for _ in range(3)))
        model.float()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=1.e-4, foreach=False, fused=False)
    snapshots = []
    with ExitStack() as stack:
        trainers = {}
        for name in ("full", "compact"):
            trainer = HybridTrainer(model, optimizer, None, rank=0, world_size=1, device="cpu",
                                    prefix=name, dynamic=False, frozen_base=name == "compact")
            trainers[name] = stack.enter_context(closing(trainer))
        for offset in (0, 2):
            def loss(start, stop):
                batch = {k: v[offset + start:offset + stop] for k, v in rows.items()}
                return causal_lm_loss(model, batch)

            trainers["compact"].step(2, loss, normalization="tokens", microbatch_size=1)
            snapshots.append({name: trainer._weights() for name, trainer in trainers.items()})
        pack = {name: [] for name in trainers}
        for _ in range(repeats):
            for name, trainer in trainers.items():
                started = perf_counter()
                packed = trainer._weights()
                pack[name].append(perf_counter() - started)
                if packed != snapshots[-1][name]:
                    raise ValueError("Inconsistent weight packing")
        # Reapply only the compact update to the previous full state. This
        # verifies omitted weights and retained buffers without assuming order.
        before, after = snapshots
        trainers["full"]._load(before["full"])
        trainers["compact"]._load(after["compact"])
        if trainers["full"]._weights() != after["full"]:
            raise ValueError("Compact update failed to reproduce full model bytes")
    states = {name: dict(_measure(before[name], after[name], repeats), pack_s=median(pack[name]))
              for name in trainers}
    return dict(model="SmallAdapter", extra_frozen_layers=3, dtype="float32", device="cpu",
                torch_version=str(torch.__version__), cpu_threads=torch.get_num_threads(),
                seed=seed, steps=[1, 2], repeats=repeats, compact_replay_exact=True,
                scope="Offline WeightLink payload only. Synthetic rate hints. Median CPU seconds. "
                      "Excludes headers, initial sync, gradients and network.",
                numpy_available=wire._optional_numpy() is not None, numpy_min_bytes=wire.MIN_WEIGHT_BYTES,
                native_block="Not run. Requires 4-byte aligned size >64 MiB and <=128 MiB.",
                states=states)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = json.dumps(compare(args.repeats), indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
