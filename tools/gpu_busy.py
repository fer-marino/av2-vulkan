"""Reads a file of AV2_PROBE: how much of the time the device works, and on what:
gpu_busy.py <probe>. Leaves out the first and the last quarter."""
import sys
from collections import defaultdict

jobs = []
frames = 0
for line in open(sys.argv[1]):
    kind, *f = line.split()
    frames += kind == "J"
    if kind == "G":
        marks = [(m.split(":")[0], float(m.split(":")[1])) for m in f[2:]]
        jobs.append((int(f[0]), marks))
low = min(m[0][1] for _, m in jobs)
high = max(m[-1][1] for _, m in jobs)
low, high = low + (high - low) / 4, high - (high - low) / 4
events, steps, counts = [], defaultdict(float), defaultdict(int)
for queue, marks in jobs:
    for (_, a), (label, b) in zip(marks, marks[1:]):
        a, b = max(a, low), min(b, high)
        if b > a:
            steps[label] += b - a
            counts[label] += 1
            events += [(a, 1, label), (b, -1, label)]
events.sort(key=lambda e: (e[0], e[1]))
running, at, by_count = defaultdict(int), low, defaultdict(float)
shared = defaultdict(float)
for time, change, label in events:
    total = sum(running.values())
    by_count[total] += time - at
    for name, n in running.items():
        if n:
            shared[name] += (time - at) * n / total
    at = time
    running[label] += change
by_count[0] += high - at
wall = high - low
print(f"wall {wall:.1f} ms, {wall / max(frames, 1) * 2:.3f} ms per frame")
print("submissions at once: " + ", ".join(f"{n}: {100 * t / wall:.1f}%" for n, t in sorted(by_count.items())))
print("step   share of the time (split between those at once), sum ms, count, mean ms")
for name in sorted(steps, key=lambda n: -shared[n]):
    print(f"{name:12} {100 * shared[name] / wall:6.1f}% {steps[name]:9.2f} {counts[name]:6} {steps[name] / counts[name]:8.4f}")
