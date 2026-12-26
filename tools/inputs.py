"""Order -1 is the key frame. What the slots waited for, from a file of AV2_TRACE. Leaves out the first quarter."""
import re, sys, statistics as st
from collections import defaultdict
rows = []
for line in open(sys.argv[1]):
    m = re.match(r"(\d+): ([\d. ]+) \(", line)
    if m:
        t = [float(x) for x in m[2].split()]
        if len(t) == 5: rows.append((t[3], int(m[1]), t))
rows.sort()
zeros = [t[2] - t[0] for _, o, t in rows if o == 0]
rows = [(b, -1 if o == 0 and t[2] - t[0] > sum(zeros) / len(zeros) else o, t) for b, o, t in rows]
rows = rows[len(rows) // 4:]
late, sym, prep, ahead, held, lead = (defaultdict(list) for _ in range(6))
for (before, _, _), (_, o, t) in zip(rows, rows[1:]):
    start, symbols, prepared, slot, sent = t
    sym[o].append(symbols - start); prep[o].append(prepared - symbols)
    ahead[o].append(slot - prepared); held[o].append(sent - slot)
    lead[o].append(before - start)
    late[o].append(max(0, prepared - before) if slot - prepared < .2 else 0)
wall = rows[-1][0] - rows[0][0]
print(f"{len(rows)} frames in {wall:.1f} ms, {wall / len(rows):.2f} each")
print(f"input came late: {sum(map(sum, late.values())):.1f} ms in all")
print("order  n | start before slot of previous frame | medians ms: symbols (with waiting for earlier symbols), prepare, input ready before slot, slot to all submitted | late: sum")
for o in sorted(late):
    print(f"{o:5} {len(late[o]):3} | {st.median(lead[o]):8.2f} | {st.median(sym[o]):8.2f} {st.median(prep[o]):8.2f} {st.median(ahead[o]):8.2f} {st.median(held[o]):8.2f} | {sum(late[o]):8.2f}")
