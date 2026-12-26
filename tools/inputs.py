"""Reads a file of AV2_PROBE: what the slots waited for, by order. -1 is the key frame.
Leaves out the first quarter."""
import re
import statistics as st
import sys
from collections import defaultdict

rows = []
for line in open(sys.argv[1]):
    if line[0] == "K":
        number, order, *times = re.findall(r"[\d.]+", line)
        rows.append((int(number), int(order), [float(t) for t in times]))
rows.sort()
# The first of each two frames of order 0 in the order of the stream is the key frame.
was_key = False
for i, (number, order, times) in enumerate(rows):
    was_key = order == 0 and not was_key
    if was_key:
        rows[i] = (number, -1, times)
rows = rows[len(rows) // 4 :]
table, late = defaultdict(list), defaultdict(float)
for (_, _, before), (_, order, times) in zip(rows, rows[1:]):
    start, symbols, built, turn, uploaded, slot = times
    steps = [b - a for a, b in zip(times, times[1:])]
    table[order].append([before[5] - start] + steps)
    if slot - uploaded < 0.2:
        late[order] += max(0, uploaded - before[5])
wall = rows[-1][2][5] - rows[0][2][5]
print(f"{len(rows)} frames in {wall:.1f} ms, {wall / len(rows):.2f} each; input late {sum(late.values()):.1f} ms")
print("medians in ms: start before the slot of the previous frame, symbols, build the input,")
print("wait for the turn to upload, upload, wait for the slot; sum of late input")
for order in sorted(table):
    cells = [st.median(column) for column in zip(*table[order])]
    print(f"{order:4} {len(table[order]):4}" + "".join(f"{c:9.2f}" for c in cells) + f" | {late[order]:8.2f}")
