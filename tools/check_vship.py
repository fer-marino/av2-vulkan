# check.py make <src.yuv> <outdir>: distorts 9 pictures of a 960x544 10 bit clip with integer arithmetic only,
#   so that every machine makes the same pixels (MD5 printed).
# check.py vship <outdir>: scores them with FFVSHIP, tagged as BT.709 video and once more as sRGB.
import sys, os, json, hashlib, subprocess
import numpy as np
w, h, F = 960, 544, 9
def boxes(p, n):
    H, W = p.shape; m = p.reshape(H // n, n, W // n, n).sum((1, 3)); return np.repeat(np.repeat((m + n * n // 2) // (n * n), n, 0), n, 1)
def noise(f):
    y, x = np.mgrid[0:h, 0:w].astype(np.int64); v = (x * 73856093) ^ (y * 19349663) ^ ((f + 1) * 83492791); v = (v * 1103515245 + 12345) & 0x7fffffff
    return (v >> 12) % 49 - 24
def distort(k, f, y, u, v):
    if k == 'blur': y = (y + 3 * boxes(y, 4) + 2) // 4
    if k == 'bands': y = y // 20 * 20 + 10
    if k == 'noise': y = np.clip(y + noise(f), 64, 940)
    if k == 'chroma': u, v = boxes(u, 8), boxes(v, 8)
    return y, u, v
K = ('blur', 'bands', 'noise', 'chroma')
def make(src, out):
    os.makedirs(out, exist_ok=True); a = np.fromfile(src, '<u2').reshape(-1, w * h * 3 // 2)[:33:4].astype(np.int64); s = w * h
    a.astype('<u2').tofile(os.path.join(out, 'ref.yuv'))
    for k in K:
        b = b''
        for f, r in enumerate(a):
            p = distort(k, f, r[:s].reshape(h, w), r[s:s*5//4].reshape(h // 2, w // 2), r[s*5//4:].reshape(h // 2, w // 2)); b += b''.join(x.astype('<u2').tobytes() for x in p)
        open(os.path.join(out, k + '.yuv'), 'wb').write(b); print(os.path.basename(out), k, hashlib.md5(b).hexdigest(), flush=True)
def vship(out):
    FF, FFV = os.environ['FFMPEG'], os.environ['FFVSHIP']
    for name, t in (('bt709', 'bt709'), ('srgb', 'iec61966-2-1')):
        def mkv(k):
            o = os.path.join(out, f'{k}-{name}.mkv')
            subprocess.run([FF, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', '-s', f'{w}x{h}', '-r', '30', '-i', os.path.join(out, k + '.yuv'), '-vf',
                f'setparams=range=tv:color_primaries=bt709:color_trc={t}:colorspace=bt709', '-c:v', 'ffv1', '-level', '3', '-color_range', 'tv', '-colorspace', 'bt709',
                '-color_primaries', 'bt709', '-color_trc', t, '-chroma_sample_location', 'left', o], check=True); return o
        r = mkv('ref')
        for k in K:
            e = mkv(k); q = []
            for m in ('SSIMULACRA2', 'Butteraugli', 'CVVDP'):
                j = os.path.join(out, 't.json'); subprocess.run([FFV, '-s', r, '-e', e, '-m', m, '--json', j, '-g', '1'] + (['--intensity-target', '203'] if m[0] == 'B' else []), check=True, capture_output=True)
                x = np.array(json.load(open(j)), float).reshape(F, -1); q.append(np.round(x[-1] if m == 'CVVDP' else x.mean(0), 3).tolist())
            print(os.path.basename(out), name, k, *q, flush=True)
if sys.argv[1] == 'make': make(*sys.argv[2:4])
else: vship(sys.argv[2])
