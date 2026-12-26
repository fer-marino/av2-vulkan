"""Temporary: finds which steps the end of a stream waited for. Usage: critical_path.py FILE"""
import sys, collections
J, D, P, Q, S, C, M, U, order = {}, {}, {}, {}, {}, {}, {}, {}, []
C2 = []
bands_of = collections.defaultdict(list)
pts = lambda t: [] if t == '-' else [tuple(map(int, p.split(':'))) for p in t.split(',')]
ints = lambda t: [int(x) for x in t[1:].split(',') if x]
for line in open(sys.argv[1]):
    k, *f = line.split()
    if k == 'J': J[int(f[0])] = (float(f[2]), int(f[3]), int(f[1])); order.append(int(f[0]))
    elif k == 'D': D[int(f[0]), int(f[1])] = dict(start=float(f[2]), proj=float(f[3]), turn=float(f[4]), end=float(f[5]), wait=float(f[6]), refs=ints(f[7]))
    elif k == 'P': P[int(f[0]), int(f[1])] = float(f[2])
    elif k == 'Q': Q[int(f[0]), int(f[1])] = float(f[2])
    elif k == 'S':
        q = (int(f[0]), int(f[1])); S[q] = dict(id=int(f[2]), kind=f[3], begin=float(f[4]), ready=float(f[5]), end=float(f[6]), after=pts(f[7]), slices=ints(f[8]), parts=int(f[9]))
        bands_of[int(f[2])].append(q)
    elif k == 'C': C[int(f[0]), int(f[1])] = float(f[2])
    elif k == 'M': M[int(f[0]), int(f[1])] = (float(f[2]), pts(f[3])[:1]); seen = pts(f[3])[:1] and C2.append((pts(f[3])[0], float(f[4])))
    elif k == 'U': U[int(f[0])] = float(f[1])
# Another thread can see a completion first, and a queue completes in order.
for q, t in C2: C[q] = min(C.get(q, t), t)
for q in sorted(C, reverse=True):
    if (q[0], q[1] + 1) in C: C[q] = min(C[q], C[q[0], q[1] + 1])
prevJ = {b: a for a, b in zip(order, order[1:])}
number = {id: i for i, id in enumerate(order)}
total, count = collections.Counter(), collections.Counter()
MIN = 0.0
def preds(n):
    """Returns the end of a step and those that it can have waited for, with a label each."""
    k, key = n
    if k == 'M':
        t, src = M[key]
        return t, ([(C[src[0]], ('C', src[0]), 'store motion after GPU')] if src else [(D[key]['end'], ('D', key), 'store motion without GPU')])
    if k == 'C':
        s, kind = S[key], 'refine' if S[key]['kind'] == 'R' else 'band'
        out = [(s['end'], ('S', key), 'GPU %s, idle before' % kind)]
        for a in s['after']:
            if a in C: out.append((C[a], ('C', a), 'GPU %s after %s' % (kind, 'refine' if S[a]['kind'] == 'R' else 'band')))
        q = (key[0], key[1] - 1)
        if q in C: out.append((C[q], ('C', q), 'GPU %s after others on the queue' % kind))
        return C[key], out
    if k == 'S':
        s = S[key]; id = s['id']
        out = [(J[id][0], ('J', id), 'submit after slot')]
        slices = s['slices']
        if s['kind'] != 'R' and id in U: out.append((U[id], ('U', id), 'submit after uploads'))
        for x in slices:
            if s['kind'] == 'R' and (id, x) in P: out.append((P[id, x], ('P', (id, x)), 'submit after plan'))
            if s['kind'] != 'R' and (id, x) in Q: out.append((Q[id, x], ('Q', (id, x)), 'submit after plan of the rest'))
        for a in s['after']:
            if S.get(a, s)['id'] != id: out.append((S[a]['end'], ('S', a), 'submit after submission of reference'))
        for q in bands_of[id]:
            if S[q]['end'] < s['end']: out.append((S[q]['end'], ('S', q), 'submit after own submission'))
        return s['end'], out
    if k == 'U': return U[key], [(J[key][0], ('J', key), 'uploads')]
    if k == 'Q': return Q[key], [(D[key]['end'], ('D', key), 'plan of the rest')]
    if k == 'P': return P[key], [(D[key]['end'], ('D', key), 'plan')]
    if k == 'D':
        d = D[key]; id, x = key
        out = [(J[id][0], ('J', id), 'derive after slot')]
        if (id, x - 1) in D: out.append((D[id, x - 1]['end'], ('D', (id, x - 1)), 'derive after slice above'))
        for y in range(1, 4):
            if (id, x - y) in Q and Q[id, x - y] <= d['start'] + .005: out.append((Q[id, x - y], ('Q', (id, x - y)), 'derive after own plan'))
        if d['wait'] > .01:
            out += [(M[r, x][0], ('M', (r, x)), 'derive after stored motion') for r in d['refs'] if (r, x) in M and M[r, x][0] <= d['proj']]
        return d['end'], out
    if k == 'J':
        t, i = J[key][0], number[key]
        out = [(J[prevJ[key]][0], ('J', prevJ[key]), 'slot after slot of previous frame')] if key in prevJ else []
        for id in order[max(0, i - 24):i]:
            last = max((q for q in bands_of[id] if S[q]['kind'] != 'R' and q in C), key=lambda q: S[q]['end'], default=None)
            if last and C[last] <= t: out.append((C[last], ('C', last), 'slot after end of a frame'))
        return t, out
first = J[order[len(order) // 4]][0]
n = ('C', max(C, key=lambda q: C[q])); end = C[n[1]]; path = []
while True:
    t, out = preds(n)
    out = [o for o in out if o[0] < t]
    if not out or t < first: break
    p, m, label = max(out, key=lambda o: o[0])
    total[label] += t - p; count[label] += 1; path.append((t, t - p, label, n)); n = m
frames = len(order) - len(order) // 4
name = lambda n: '%s %s' % (n[0], (J[n[1]][2] if n[0] in 'JU' else ('%d/%s' % (J[S[n[1]]['id']][2], S[n[1]]['kind']) if n[0] in 'CS' else '%d/%d' % (J[n[1][0]][2], n[1][1]))))
print('%d frames, path %.1f ms, %.3f ms per frame, %d steps' % (frames, end - t, (end - t) / frames, len(path)))
for label, v in total.most_common(): print('%-42s %8.2f ms %5.1f%%  %5d times  %.3f each' % (label, v, 100 * v / (end - t), count[label], v / count[label]))
mean = lambda v: sum(v) / max(1, len(v))
for kind in 'RB':
    s = [q for q in S if S[q]['kind'][0] == kind and q in C and J[S[q]['id']][1] > 1]
    run = [C[q] - max([S[q]['end']] + [C[a] for a in S[q]['after'] if a in C] + [C.get((q[0], q[1] - 1), 0)]) for q in s]
    if run: print(kind, len(s), 'submissions, GPU alone: mean %.3f median %.3f; begin to submitted %.3f' % (mean(run), sorted(run)[len(run) // 2], mean([S[q]['end'] - S[q]['ready'] for q in s])))
print('derive %.3f, project %.3f, plan %.3f' % (mean([D[k]['end'] - D[k]['turn'] for k in D]), mean([D[k]['proj'] - D[k]['start'] - D[k]['wait'] for k in D]), mean([P[k] - D[k]['end'] for k in P])))
mid = len(path) // 2
for t, d, label, n in reversed(path[mid:mid + 45]): print('%.2f +%.2f %s: %s' % (t, d, name(n), label))
# Which submissions of the device the end waited for, and how long the steps in them took.
G = {}
for line in open(sys.argv[1]):
    k, *f = line.split()
    if k == 'G': G[int(f[0]), int(f[1])] = [(m.split(':')[0], float(m.split(':')[1])) for m in f[2:]]
groups = collections.defaultdict(lambda: [0, 0.0, collections.Counter()])
for t, d, label, n in path:
    if n[0] != 'C': continue
    group = groups[name(n), label.split(', ')[-1].split(' after ')[-1]]
    group[0] += 1; group[1] += d
    marks = G.get(n[1], [])
    for (_, a), (step, b) in zip(marks, marks[1:]): group[2][step] += b - a
print('submissions on the path: name, waited for, times, ms on the path each, ms of each step')
for (n, label), (times, d, steps) in sorted(groups.items(), key=lambda g: -g[1][1])[:40]:
    print('%-10s %-22s %4d %7.3f  %s' % (n, label, times, d / times, ' '.join('%s %.3f' % (s, v / times) for s, v in steps.most_common(5))))
