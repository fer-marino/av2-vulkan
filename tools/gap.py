"""Sizes at equal PSNR against AVM: python tools/gap.py <av2enc> <av2dec> <folder with src and out> <work folder> "K=V K=V" ...
Prints the mean for each configuration, in percent more than AVM, and all sizes."""
import sys, os, glob, subprocess, hashlib, json, numpy as np
enc, dec, data, work, *configs = sys.argv[1:]
E = os.environ.get
CL = E('CL', 'crosswalk dance dinner driving').split(); Q = [int(q) for q in E('Q', '170 200 230').split()]; N = int(E('N', '33'))
w, h = 960, 544; Y = w * h
os.makedirs(work, exist_ok=True); cache = os.path.join(work, 'gap.json')
C = json.load(open(cache)) if os.path.exists(cache) else {}
def psnr(c, dec_file):
    a = np.fromfile(os.path.join(data, 'src', c + '.yuv'), '<u2', count=N * Y * 3 // 2).reshape(N, -1).astype(np.float64)
    raw = open(dec_file, 'rb'); raw.readline(); d = []
    while len(d) < N and raw.readline(): d.append(np.frombuffer(raw.read(Y * 3), '<u2'))
    b = np.array(d).astype(np.float64)
    p = lambda s: float(np.mean([10 * np.log10(1023**2 / max(np.mean((a[i, s] - b[i, s])**2), 1e-9)) for i in range(N)]))
    return p(slice(0, Y)), (p(slice(Y, Y * 5 // 4)) + p(slice(Y * 5 // 4, None))) / 2
exe = hashlib.md5(open(enc, 'rb').read()).hexdigest()[:8]
def ours(cfg, c, q):
    key = f'{exe} {cfg} {c} {q} {N}'
    if key not in C:
        o = os.path.join(work, 'x.obu'); kv = dict(k.split('=') for k in cfg.split() if '=' in k); extra = [k for k in cfg.split() if '=' not in k]
        r = subprocess.run([enc, os.path.join(data, 'src', c + '.y4m'), o, str(q), str(N), '65', '16', *extra], env=dict(os.environ, AV2_ENC_GPU='1', **kv), capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-500:]
        subprocess.run([dec, o, o + '.y4m'], check=True, capture_output=True)
        C[key] = [os.path.getsize(o), *psnr(c, o + '.y4m'), [l[2:] for l in r.stderr.splitlines() if l.startswith('F ')]]; json.dump(C, open(cache, 'w'))
    return C[key][:3]
AV = {}
for c in CL:
    for f in sorted(glob.glob(os.path.join(data, 'score', c + '_avm9_*.json'))):
        d = json.load(open(f)); AV.setdefault(c, []).append((d['bytes'], d['psnr'][0], (d['psnr'][1] + d['psnr'][2]) / 2))
def more(a, b, f):
    "percent of size that b takes more than a"
    (xa, ya), (xb, yb) = ((np.array([f(p) for p in v]), np.log([p[0] for p in v])) for v in (a, b))
    (xa, ya), (xb, yb) = ((x[np.argsort(x)], y[np.argsort(x)]) for x, y in ((xa, ya), (xb, yb)))
    at = np.linspace(max(xa[0], xb[0]), min(xa[-1], xb[-1]), 50)
    return 100 * (np.exp(np.mean(np.interp(at, xb, yb) - np.interp(at, xa, ya))) - 1)
F = {'luma': lambda p: p[1], '3:1': lambda p: .75 * p[1] + .25 * p[2]}
for cfg in configs:
    R = {c: [ours(cfg, c, q) for q in Q] for c in CL}
    for name, f in F.items():
        t = [more(AV[c], R[c], f) for c in CL]; print(f'{cfg:40} {name:5} {np.mean(t):+6.1f}', *(f'{c} {v:+.1f}' for c, v in zip(CL, t)), flush=True)
