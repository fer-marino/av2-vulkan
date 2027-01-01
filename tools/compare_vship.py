# vsc.py <step> [workers]: compares av2enc with avmenc on four film crops, scored by FFVship.
# Steps: src, avm, ours, score, table. Every step skips what is done. All files stay below W.
import sys, os, json, glob, hashlib, subprocess, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
W = os.environ['VSC_DIR']; E = os.environ.get
AVMENC, AVMDEC, AV2ENC, FFV, FF = E('AVMENC'), E('AVMDEC'), E('AV2ENC'), E('FFVSHIP'), E('FFMPEG')
p = lambda *a: os.path.join(W, *a)
for d in ('src', 'out', 'rec', 'mkv', 'score'): os.makedirs(p(d), exist_ok=True)
B = 'http://download.opencontent.netflix.com.s3.amazonaws.com/Netflix_test_conditions/'
CL = {'dinner': ('Chimera-DinnerScene_3840x2160_2997fps_10bit_420.yuv', 30000, '2cbae10f0582f2ac70e7e85170708f4e'),
      'driving': ('Chimera-DrivingPOV_3840x2160_2997fps_10bit_420.yuv', 30000, 'd63b0178b85717339f87091296941889'),
      'dance': ('ElFuente-RitualDance_3840x2160_60fps_10bit_420.yuv', 60000, '6de5e5f16dff32cdc0c4cf4d672b02f9'),
      'crosswalk': ('ElFuente-Crosswalk_3840x2160_60fps_10bit_420.yuv', 60000, '02dca5beefda0e6c27bc9e11ede4beb4')}
w, h, N, FS = 960, 544, 33, 960 * 544 * 3
AQ, OQ = (90, 125, 160, 195), (140, 155, 170, 185, 200, 215, 230, 245)
def run(c, **k):
    r = subprocess.run(c, capture_output=True, text=True, errors='replace', **k)
    if r.returncode: raise RuntimeError(f'{c}\n{r.stdout[-500:]}\n{r.stderr[-800:]}')
    return r
def half(a, W2, H2):
    a = a.reshape(H2, W2).astype(np.uint32)
    return ((a[::2, ::2] + a[::2, 1::2] + a[1::2, ::2] + a[1::2, 1::2] + 2) >> 2).astype('<u2')
def source(c):
    name, rate, md5 = CL[c]; y4m = p('src', c + '.y4m')
    if os.path.exists(y4m): return
    S = 3840 * 2160; out = []
    for i in range(200, 200 + N):
        for t in range(6):
            try:
                q = urllib.request.Request(B + name, headers={'Range': f'bytes={i*S*3}-{(i+1)*S*3-1}'})
                d = urllib.request.urlopen(q, timeout=120).read(); assert len(d) == S * 3; break
            except Exception:
                if t == 5: raise
        a = np.frombuffer(d, '<u2'); k = S // 4
        y, u, v = half(a[:S], 3840, 2160), half(a[S:S+k], 1920, 1080), half(a[S+k:], 1920, 1080)
        out.append(b''.join(x.tobytes() for x in (y[268:812, 480:1440], u[134:406, 240:720], v[134:406, 240:720])))
    m = hashlib.md5(b''.join(out)).hexdigest(); assert m == md5, (c, m)
    open(p('src', c + '.yuv'), 'wb').write(b''.join(out))
    with open(y4m + '.part', 'wb') as f:
        f.write(f'YUV4MPEG2 W{w} H{h} F{rate}:1001 Ip A1:1 C420p10 XYSCSS=420P10\n'.encode())
        for d in out: f.write(b'FRAME\n' + d)
    os.replace(y4m + '.part', y4m); mkv(p('src', c + '.yuv'), p('mkv', c + '.mkv'), c); print('source', c, 'md5 as expected', flush=True)
def mkv(yuv, out, c):
    T = '-color_range tv -colorspace bt709 -color_primaries bt709 -color_trc bt709'.split()
    run([FF, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', '-s', f'{w}x{h}', '-r', f'{CL[c][1]}/1001', '-i', yuv, '-vf',
         'setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709', '-c:v', 'ffv1', '-level', '3', '-slices', '4', *T, '-chroma_sample_location', 'left', out])
def decode(n, stream):
    yuv = p('rec', n + '.yuv'); run([AVMDEC, '--rawvideo', '--i420', '--output-bit-depth=10', '-o', yuv, stream])
    k = os.path.getsize(yuv) / FS; assert k == N, (n, 'pictures', k)
def avm(j):
    q, c = j; n = f'{c}_avm9_{q}'; o = p('out', n + '.ivf')
    if not os.path.exists(o):
        r = run([AVMENC, '--ivf', '-w', str(w), '-h', str(h), f'--fps={CL[c][1]}/1001', '--input-bit-depth=10', '--bit-depth=10', '--end-usage=q', '--kf-min-dist=0', '--kf-max-dist=65',
             '--lag-in-frames=19', '--threads=1', '--cpu-used=9', f'--qp={q}', f'--limit={N}', '-o', o + '.part', p('src', c + '.yuv')])
        decode(n, o + '.part'); os.replace(o + '.part', o)
    print(n, os.path.getsize(o), hashlib.md5(open(o, 'rb').read()).hexdigest(), flush=True)
def ours(j):
    q, c, k = j; n = f'{c}_{k}_{q}'; o = p('out', n + '.obu')
    if os.path.exists(o): return
    a = [AV2ENC, p('src', c + '.y4m'), o + '.part', str(q), str(N), '65', '16'] + (['fast'] if k == 'fast' else [])
    r = run(a, env=dict(os.environ, AV2_ENC_GPU='1')); decode(n, o + '.part'); os.replace(o + '.part', o); print(n, r.stdout.strip(), flush=True)
def psnr(a, b):
    a, b = (np.fromfile(x, '<u2').reshape(N, -1).astype(np.float64) for x in (a, b)); y = w * h
    return [float(np.mean([10 * np.log10(1023**2 / max(np.mean((a[i, s] - b[i, s])**2), 1e-9)) for i in range(N)])) for s in (slice(0, y), slice(y, y * 5 // 4), slice(y * 5 // 4, None))]
def score(f):
    n = os.path.splitext(os.path.basename(f))[0]; c = n.split('_')[0]; o = p('score', n + '.json')
    if os.path.exists(o): return
    m = p('mkv', n + '.mkv'); mkv(p('rec', n + '.yuv'), m, c); d = dict(bytes=os.path.getsize(f), psnr=psnr(p('src', c + '.yuv'), p('rec', n + '.yuv')))
    for k in ('SSIMULACRA2', 'Butteraugli', 'CVVDP'):
        t = p('score', n + '.tmp'); x = [FFV, '-s', p('mkv', c + '.mkv'), '-e', m, '-m', k, '--json', t, '-g', '1']
        r = run(x + (['--verbose'] if k == 'SSIMULACRA2' else []) + (['--intensity-target', '203'] if k == 'Butteraugli' else []))
        if k == 'SSIMULACRA2' and not os.path.exists(p('verbose.txt')): open(p('verbose.txt'), 'w').write(r.stdout + r.stderr)
        d[k] = json.load(open(t)); os.remove(t)
    os.remove(m); json.dump(d, open(o, 'w')); print(n, flush=True)
def table():
    for f in sorted(glob.glob(p('score', '*.json'))):
        d = json.load(open(f)); r = lambda v: [round(float(x), 3) for x in np.atleast_1d(v)]
        m = {k: np.array(d[k], float).reshape(len(d[k]), -1) for k in ('SSIMULACRA2', 'Butteraugli', 'CVVDP')}
        print(os.path.basename(f)[:-5], d['bytes'], *r(d['psnr']), '|', *r(m['SSIMULACRA2'].mean(0)), *r(m['SSIMULACRA2'][::4].mean(0)), '|', *r(m['Butteraugli'].mean(0)), '/', *r(m['Butteraugli'][::4].mean(0)), '|', *r(m['CVVDP'][-1]), len(m['CVVDP']))
if __name__ == '__main__':
    s = sys.argv[1]; k = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    if s == 'src': jobs, f = list(CL), source
    if s == 'avm': jobs, f = [(q, c) for q in (160, 90, 125, 195) for c in CL], avm
    if s == 'ours': jobs, f = [(q, c, v) for v in ('normal', 'fast') for c in CL for q in OQ], ours; k = 1
    if s == 'score': jobs, f = sorted(glob.glob(p('out', '*.ivf')) + glob.glob(p('out', '*.obu'))), score; k = 1
    if s == 'table': table(); sys.exit()
    with ThreadPoolExecutor(k) as e: list(e.map(f, jobs))
