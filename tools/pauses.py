"""Reads a file of AV2_PROBE: where the start of each frame spends its time, by order, and what
the allocations take: pauses.py <probe> [slowest]"""
import statistics
import sys
from collections import defaultdict

STEPS = ["reset", "references", "samples", "residuals", "thread", "target", "filters", "predict"]
order, last, steps, calls = {}, {}, defaultdict(list), defaultdict(list)
slow = []
for line in open(sys.argv[1]):
    kind, *f = line.split()
    if kind == "J":
        order[f[0]], last[f[0]] = int(f[1]), float(f[2])
    elif kind in "TU" and f[0] in last:
        name, at = ("predict", float(f[1])) if kind == "U" else (f[1], float(f[2]))
        steps[order[f[0]], name].append(at - last[f[0]])
        slow.append((at - last[f[0]], at, f"frame {f[0]} order {order[f[0]]} {name}"))
        last[f[0]] = at
    elif kind == "A":
        begin, end = float(f[2]), float(f[3])
        calls[f[1], int(f[0]).bit_length()].append(end - begin)
        slow.append((end - begin, end, f"{f[1]} {int(f[0]) >> 10} KB"))
print("ms by order, median / max")
print("order " + "".join(f"{name:>15}" for name in STEPS))
for o in sorted(set(order.values())):
    cells = [steps[o, name] or [0] for name in STEPS]
    print(f"{o:5} " + "".join(f"{statistics.median(c):8.2f}/{max(c):6.2f}" for c in cells))
print("allocations: use, up to KB, count, total ms, median, max")
for (use, bits), c in sorted(calls.items()):
    size = (1 << bits) / 1024
    print(f"{use:9} {size:10.1f} {len(c):6} {sum(c):9.2f} {statistics.median(c):7.3f} {max(c):8.3f}")
print("slowest: ms, end, what")
for took, end, what in sorted(slow, reverse=True)[: int(sys.argv[2]) if len(sys.argv) > 2 else 30]:
    print(f"{took:8.2f} {end:10.2f} {what}")
