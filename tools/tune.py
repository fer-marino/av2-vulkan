"""Encodes a clip with each setting at three qualities and compares sizes at equal PSNR.
usage: tune.py av2enc av2dec clip.y4m frames width height "K_A=1 K_B=2" "K_C=3" ...
The first setting is always the usual one. Needs numpy."""
import os, subprocess, sys, time
import numpy as np

enc, dec, clip, frames, w, h = sys.argv[1:7]
n, w, h = int(frames), int(w), int(h)
size = w * h
cw, ch = (w + 1) // 2, (h + 1) // 2
full = size + 2 * cw * ch
group = os.environ.get("GROUP", "8")


def source():
    f = open(clip, "rb")
    f.readline()
    for _ in range(n):
        f.readline()
        yield np.frombuffer(f.read(full), "u1")


def run(setting, q):
    env = dict(os.environ, AV2_ENC_GPU="1", **dict(k.split("=") for k in setting.split()))
    out = "tune.obu"
    g = env.pop("GROUP", group)
    t = time.time()
    subprocess.run([enc, clip, out, str(q), str(n), "0", g, "fast"], env=env, check=True, capture_output=True)
    t = time.time() - t
    subprocess.run([dec, out, "tune.y4m"], check=True, capture_output=True)
    d = open("tune.y4m", "rb")
    d.readline()
    ps = []
    for s in source():
        d.readline()
        r = np.frombuffer(d.read(full), "u1")
        e = (r.astype("i2") - s.astype("i2")).astype("i4") ** 2
        ps.append([10 * np.log10(65025 / max(x.mean(), 1e-3)) for x in (e[:size], e[size:])])
    d.close()
    return [np.log(os.path.getsize(out)), *np.mean(ps, 0), t]


def bd(a, b, k):
    """The average difference of the logarithm of the size over the common range of PSNR"""
    pa, pb = (np.polyfit([x[k] for x in v], [x[0] for x in v], 2) for v in (a, b))
    lo = max(min(x[k] for x in v) for v in (a, b))
    hi = min(max(x[k] for x in v) for v in (a, b))
    at = np.linspace(lo, hi, 50)
    return 100 * (np.exp(np.mean(np.polyval(pb, at) - np.polyval(pa, at))) - 1)


base = None
for setting in ["", *sys.argv[7:]]:
    r = [run(setting, q) for q in (120, 150, 180)]
    base = base or r
    text = " ".join("%d/%.2f/%.2f/%.1fs" % (np.exp(x[0]), *x[1:]) for x in r)
    print("%-28s luma %+.2f%% chroma %+.2f%%  %s" % (setting or "usual", bd(base, r, 1), bd(base, r, 2), text), flush=True)
