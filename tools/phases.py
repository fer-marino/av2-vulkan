# phases.py LOG: what the threads that code frames do, from the T, R and G lines of the timers
import sys, collections
spans, runs, gpu = [], [], []
for line in open(sys.argv[1], errors="replace"):
    w = line.split()
    if line.startswith("T ") and len(w) == 5: spans.append((int(w[1]), w[2], float(w[3]), float(w[4])))
    if line.startswith("R ") and len(w) == 5: runs.append((float(w[2]), int(w[1]), int(w[3]), int(w[4])))
    if line.startswith("G ") and len(w) == 4: gpu.append((float(w[2]), float(w[3])))
end = max(s[3] for s in spans)
print("end %.0f ms, frames started %d" % (end, len(runs)))
total = collections.Counter(); n = collections.Counter()
for h, name, a, b in spans:
    if name in ("trialpart",): continue
    total[name] += b - a; n[name] += 1
for k, v in total.most_common(): print("%-12s n %4d  sum %8.0f ms  mean %6.1f  in flight %.2f" % (k, n[k], v, v / n[k], v / end))
# how many frames are between the header and the end at the same time
own = [s for s in spans if s[0] < 1000 and s[1] in ("header", "search", "tipsearch", "tip", "analysis", "symbols", "filters", "rest", "finish")]
frames = {}
for h, name, a, b in own:
    x = frames.setdefault(h, [a, b]); x[0] = min(x[0], a); x[1] = max(x[1], b)
hist = collections.Counter(); step = 5; t = 1000.0
while t < end - 500:
    hist[sum(a <= t < b for a, b in frames.values())] += 1; t += step
all_ = sum(hist.values()) or 1
print("frames at the same time:", "  ".join("%d: %.0f%%" % (k, 100 * v / all_) for k, v in sorted(hist.items())))
print("ready but not started when one starts, mean: %.2f" % (sum(r[3] for r in runs) / max(len(runs), 1)))
gpu = sorted(set(gpu)); busy = 0; last = 0
for a, b in gpu:
    a = max(a, last)
    if b > a: busy += b - a; last = b
if gpu: print("GPU busy %.0f of %.0f ms" % (busy, gpu[-1][1] - gpu[0][0]))
first = {}
for h, (a, b) in sorted(frames.items())[:34]: print("%d %.0f-%.0f" % (h, a, b), end="; ")
print()
