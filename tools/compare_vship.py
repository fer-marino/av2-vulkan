# vsc.py <step> [workers]: compares av2enc with avmenc on four film crops, scored by FFVship.
# Steps: src, avm, ours, score, table, curves. Every step skips what is done. All files stay below W.
# VSC_SET=film4k takes five other clips: regions of 1280x720 at full 4K detail, and src also writes the whole
# 4K pictures to W/full. The clips are CC BY-NC-ND (dragons: CC BY 3.0), so do not publish what this makes.
import sys, os, json, glob, hashlib, subprocess, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
W = os.environ['VSC_DIR']; E = os.environ.get
AVMENC, AVMDEC, AV2ENC, FFV, FF = E('AVMENC'), E('AVMDEC'), E('AV2ENC'), E('FFVSHIP'), E('FFMPEG')
p = lambda *a: os.path.join(W, *a)
for d in ('src', 'out', 'rec', 'mkv', 'score'): os.makedirs(p(d), exist_ok=True)
B = 'http://download.opencontent.netflix.com.s3.amazonaws.com/Netflix_test_conditions/'
# file, height, rate, first picture, halved first, left, top, MD5 of the region as raw video
CL = {'dinner': ('Chimera-DinnerScene_3840x2160_2997fps_10bit_420.yuv', 2160, '30000/1001', 200, True, 480, 268, '2cbae10f0582f2ac70e7e85170708f4e'),
      'driving': ('Chimera-DrivingPOV_3840x2160_2997fps_10bit_420.yuv', 2160, '30000/1001', 200, True, 480, 268, 'd63b0178b85717339f87091296941889'),
      'dance': ('ElFuente-RitualDance_3840x2160_60fps_10bit_420.yuv', 2160, '60000/1001', 200, True, 480, 268, '6de5e5f16dff32cdc0c4cf4d672b02f9'),
      'crosswalk': ('ElFuente-Crosswalk_3840x2160_60fps_10bit_420.yuv', 2160, '60000/1001', 200, True, 480, 268, '02dca5beefda0e6c27bc9e11ede4beb4')}
w, h, N = 960, 544, 33
if E('VSC_SET') == 'film4k':
    w, h = 1280, 720
    CL = {'dinner4k': ('Chimera-DinnerScene_3840x2160_2997fps_10bit_420.yuv', 2160, '30000/1001', 345, False, 720, 320, '5671d3b331394db4ac59176255b389fd'),
          'fountain4k': ('Chimera-ToddlerFountain_3840x2160_2997fps_10bit_420.yuv', 2160, '30000/1001', 155, False, 640, 960, '31c540e10c9e229ba227870868f08e24'),
          'tango4k': ('ElFuente-Tango_3840x2160_60fps_10bit_420.yuv', 2160, '60000/1001', 200, False, 640, 560, '56a85e7c0289c766fb1f8099d03a5968'),
          'tunnel4k': ('ElFuente-TunnelFlag_3840x2160_60fps_10bit_420.yuv', 2160, '60000/1001', 255, False, 1280, 1100, '4acc49c2253dedd88b50afb1170f4af4'),
          'dragons4k': ('Sintel-Dragons_3840x1632_24fps_10bit_420.yuv', 1632, '24/1', 120, False, 2000, 300, '2169df696dec3850457a187a1d781288')}
FS = w * h * 3
AQ, OQ = (90, 125, 160, 195), (140, 155, 170, 185, 200, 215, 230, 245)
def run(c, **k):
    r = subprocess.run(c, capture_output=True, text=True, errors='replace', **k)
    if r.returncode: raise RuntimeError(f'{c}\n{r.stdout[-500:]}\n{r.stderr[-800:]}')
    return r
def half(a, W2, H2):
    a = a.reshape(H2, W2).astype(np.uint32)
    return ((a[::2, ::2] + a[::2, 1::2] + a[1::2, ::2] + a[1::2, 1::2] + 2) >> 2).astype('<u2')
def y4m(f, W2, H2, rate): f.write(f'YUV4MPEG2 W{W2} H{H2} F{rate.replace("/", ":")} Ip A1:1 C420p10 XYSCSS=420P10\n'.encode())
def source(c):
    name, H, rate, first, halve, x, y, md5 = CL[c]; o = p('src', c + '.y4m')
    if os.path.exists(o): return
    S = 3840 * H; k = S // 4; m = hashlib.md5(); full = None
    if not halve: os.makedirs(p('full'), exist_ok=True); full = open(p('full', c + '.y4m'), 'wb'); y4m(full, 3840, H, rate)
    with open(o + '.part', 'wb') as f, open(p('src', c + '.yuv'), 'wb') as g:
        y4m(f, w, h, rate)
        for i in range(first, first + N):
            for t in range(6):
                try:
                    q = urllib.request.Request(B + name, headers={'Range': f'bytes={i*S*3}-{(i+1)*S*3-1}'})
                    d = urllib.request.urlopen(q, timeout=120).read(); assert len(d) == S * 3; break
                except Exception:
                    if t == 5: raise
            if full: full.write(b'FRAME\n' + d)
            a = np.frombuffer(d, '<u2'); r = b''
            for j, (v, W2, H2) in enumerate(((a[:S], 3840, H), (a[S:S+k], 1920, H // 2), (a[S+k:], 1920, H // 2))):
                v = half(v, W2, H2) if halve else v.reshape(H2, W2); e = 1 if j else 0
                r += v[y >> e:(y + h) >> e, x >> e:(x + w) >> e].tobytes()
            m.update(r); g.write(r); f.write(b'FRAME\n' + r)
    if full: full.close()
    assert md5 in (None, m.hexdigest()), (c, m.hexdigest())
    mkv(p('src', c + '.yuv'), p('mkv', c + '.mkv'), c); os.replace(o + '.part', o); print('source', c, m.hexdigest(), flush=True)
def mkv(yuv, out, c):
    T = '-color_range tv -colorspace bt709 -color_primaries bt709 -color_trc bt709'.split()
    run([FF, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', '-s', f'{w}x{h}', '-r', CL[c][2], '-i', yuv, '-vf',
         'setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709', '-c:v', 'ffv1', '-level', '3', '-slices', '4', *T, '-chroma_sample_location', 'left', out])
def decode(n, stream):
    yuv = p('rec', n + '.yuv'); run([AVMDEC, '--rawvideo', '--i420', '--output-bit-depth=10', '-o', yuv, stream])
    k = os.path.getsize(yuv) / FS; assert k == N, (n, 'pictures', k)
def avm(j):
    q, c = j; n = f'{c}_avm9_{q}'; o = p('out', n + '.ivf')
    if not os.path.exists(o):
        r = run([AVMENC, '--ivf', '-w', str(w), '-h', str(h), f'--fps={CL[c][2]}', '--input-bit-depth=10', '--bit-depth=10', '--end-usage=q', '--kf-min-dist=0', '--kf-max-dist=65',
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
def curves():
    # How much more data av2enc needs than AVM for the same score, over the scores that both reach (BD-rate).
    from scipy.interpolate import PchipInterpolator as P
    M = ('PSNR luma', 'SSIMULACRA2', 'Butteraugli', 'CVVDP'); D = {}
    for f in glob.glob(p('score', '*.json')):
        c, k, q = os.path.basename(f)[:-5].split('_'); d = json.load(open(f)); m = lambda x: np.array(d[x], float).reshape(len(d[x]), -1)
        if k == 'avm9' or int(q) in OQ: D.setdefault((c, k), []).append((d['bytes'], [d['psnr'][0], m('SSIMULACRA2').mean(), -m('Butteraugli').mean(0)[1], m('CVVDP')[-1][0]]))
    def curve(c, k, j):
        x = sorted(D[c, k]); return np.array([t[1][j] for t in x]), np.log([t[0] for t in x])
    for k in ('normal', 'fast'):
        print(f'{k}: % more data than AVM'.ljust(34), *[f'{m:>12}' for m in M]); A = []
        for c in CL:
            if (c, k) not in D or (c, 'avm9') not in D: continue
            r = []
            for j in range(4):
                (v, a), (w_, b) = curve(c, k, j), curve(c, 'avm9', j); lo, hi = max(v[0], w_[0]), min(v[-1], w_[-1])
                if (np.diff(v) <= 0).any() or (np.diff(w_) <= 0).any() or hi <= lo: r.append(np.nan); continue
                g = np.linspace(lo, hi, 400); r.append((np.exp(np.mean(P(v, a)(g) - P(w_, b)(g))) - 1) * 100)
            A.append(r); print(f'  {c} ({len(D[c, k])} and {len(D[c, "avm9"])} levels)'.ljust(34), *[f'{x:+12.1f}' for x in r])
        if A: print('  mean'.ljust(34), *[f'{x:+12.1f}' for x in np.mean(A, 0)])
if __name__ == '__main__':
    s = sys.argv[1]; k = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    if s == 'src': jobs, f = list(CL), source
    if s == 'avm': jobs, f = [(q, c) for q in (160, 125, 195, 90) for c in CL], avm
    if s == 'ours': jobs, f = [(q, c, v) for v in ('normal', 'fast') for c in CL for q in OQ], ours; k = 1
    if s == 'score': jobs, f = sorted(glob.glob(p('out', '*.ivf')) + glob.glob(p('out', '*.obu'))), score; k = 1
    if s in ('table', 'curves'): globals()[s](); sys.exit()
    with ThreadPoolExecutor(k) as e: list(e.map(f, jobs))
