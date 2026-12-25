// The solution of optical flow, section 7.13.3.12.

// Factors for two references from their distances to the frame.
ivec2 flowDirections(int a, int b) {
    if (a == 0 || b == 0) return ivec2(0);
    // Only the ratio of the distances matters: 1:1, 1:2 or 2:1.
    return ivec2(sign(a) * (abs(a) > abs(b) ? 2 : 1), sign(b) * (abs(a) < abs(b) ? 2 : 1));
}

int bits(int v) { return 1 + findMSB(max(abs(v), 1)); }

// DIV_LUT with 8 bits
int divLut(int i) { return ((1 << 17) / (128 + i) + 1) >> 1; }

int flowDivide(int v, int inverse, int denominatorShift) {
    int t = abs(v);
    int reduce = max(findMSB(max(t, 1)) + findMSB(inverse) + 4 - 26, 0);
    t = round2(t, reduce);
    int shift = 3 + reduce - denominatorShift;
    if (shift <= -31) {
        t = round2(round2(t, min(-shift - 30, 30)) * inverse, 30);
    } else if (shift >= 0) {
        // Results are limited to 16 later.
        t = min(t * inverse, 16) << min(shift, 5);
    } else {
        t = round2(t * inverse, -shift);
    }
    return v < 0 ? -t : t;
}

// The second part of section 7.13.3.12: the displacement along x and y.
// The arguments are sums of products of the gradients u and v and the difference w.
ivec2 solveFlow(int uu, int vv, int uv, int uw, int vw) {
    int most = max(max(bits(uu) + bits(vv), bits(vv) + bits(uw)),
        max(max(bits(uv) + bits(vw), bits(uu) + bits(vw)), bits(uv) + bits(uw)));
    int shift = max(most - 26 + 3, 0) >> 1;
    uu = round2Signed(uu, shift);
    vv = round2Signed(vv, shift);
    uv = round2Signed(uv, shift);
    uw = round2Signed(uw, shift);
    vw = round2Signed(vw, shift);
    int det = uu * vv - uv * uv;
    if (det <= 0) return ivec2(0);
    int inverse = 1, denominatorShift = 0;
    if (det > 1) {
        int n = findMSB(det), rest = det - (1 << n);
        inverse = divLut(n > 7 ? round2(rest, n - 7) : rest << (7 - n));
        denominatorShift = n + 9;
    }
    return ivec2(flowDivide(vv * uw - uv * vw, inverse, denominatorShift),
        flowDivide(uu * vw - uv * uw, inverse, denominatorShift));
}
