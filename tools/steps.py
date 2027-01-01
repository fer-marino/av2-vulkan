"""Sums the time of each step on the GPU: python tools/steps.py < stderr of av2enc"""
import collections, sys
sums = collections.defaultdict(lambda: [0.0, 0])
for line in sys.stdin:
    words = line.split()
    if not words or words[0] != 'P':
        continue
    kind = words[2] if any(w.startswith('costs=') for w in words) or words[2] != 'plan' else (
        'key' if 'copyfound' not in line else 'vectors')
    for word in words[3:]:
        name, _, time = word.partition('=')
        entry = sums[kind, name]
        entry[0] += float(time)
        entry[1] += 1
for (kind, name), (time, count) in sorted(sums.items(), key=lambda s: -s[1][0]):
    print(f'{kind:8} {name:12} {time:9.1f} ms {count:5}')
print(f'all {sum(s[0] for s in sums.values()):.1f} ms')
