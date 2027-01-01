// Predictions from pictures that have a border of samples around each plane

struct PlaneLayout {
    uint offset; // of the first sample. There are BORDER samples around each plane.
    uint stride;
    int width;
    int height;
};

// Two 16-bit samples per word: the source, then the references
#ifdef WRITES_SAMPLES
layout(std430, binding = 0) buffer Samples { uint samples[]; };
#else
layout(std430, binding = 0) readonly buffer Samples { uint samples[]; };
#endif
// Three for each picture
layout(std430, binding = 1) readonly buffer Layouts { PlaneLayout layouts[]; };

const int BORDER = 96;

// The regular filters for each 1/16 of the distance between samples. In a buffer they crash the
// software driver of Mesa 25.2.
#ifdef INTERPOLATES
const vec4 TAPS[2 * 16 * 2] = {
    // The sharp filters, for blocks of more than 4 samples
    vec4(0, 0, 0, 128), vec4(0, 0, 0, 0),
    vec4(-2, 2, -6, 126), vec4(8, -2, 2, 0),
    vec4(-2, 6, -12, 124), vec4(16, -6, 4, -2),
    vec4(-2, 8, -18, 120), vec4(26, -10, 6, -2),
    vec4(-4, 10, -22, 116), vec4(38, -14, 6, -2),
    vec4(-4, 10, -22, 108), vec4(48, -18, 8, -2),
    vec4(-4, 10, -24, 100), vec4(60, -20, 8, -2),
    vec4(-4, 10, -24, 90), vec4(70, -22, 10, -2),
    vec4(-4, 12, -24, 80), vec4(80, -24, 12, -4),
    vec4(-2, 10, -22, 70), vec4(90, -24, 10, -4),
    vec4(-2, 8, -20, 60), vec4(100, -24, 10, -4),
    vec4(-2, 8, -18, 48), vec4(108, -22, 10, -4),
    vec4(-2, 6, -14, 38), vec4(116, -22, 10, -4),
    vec4(-2, 6, -10, 26), vec4(120, -18, 8, -2),
    vec4(-2, 4, -6, 16), vec4(124, -12, 6, -2),
    vec4(0, 2, -2, 8), vec4(126, -6, 2, -2),
    // For 4 samples
    vec4(0, 0, 0, 128), vec4(0, 0, 0, 0),
    vec4(0, 0, -4, 126), vec4(8, -2, 0, 0),
    vec4(0, 0, -8, 122), vec4(18, -4, 0, 0),
    vec4(0, 0, -10, 116), vec4(28, -6, 0, 0),
    vec4(0, 0, -12, 110), vec4(38, -8, 0, 0),
    vec4(0, 0, -12, 102), vec4(48, -10, 0, 0),
    vec4(0, 0, -14, 94), vec4(58, -10, 0, 0),
    vec4(0, 0, -12, 84), vec4(66, -10, 0, 0),
    vec4(0, 0, -12, 76), vec4(76, -12, 0, 0),
    vec4(0, 0, -10, 66), vec4(84, -12, 0, 0),
    vec4(0, 0, -10, 58), vec4(94, -14, 0, 0),
    vec4(0, 0, -10, 48), vec4(102, -12, 0, 0),
    vec4(0, 0, -8, 38), vec4(110, -12, 0, 0),
    vec4(0, 0, -6, 28), vec4(116, -10, 0, 0),
    vec4(0, 0, -4, 18), vec4(122, -8, 0, 0),
    vec4(0, 0, -2, 8), vec4(126, -4, 0, 0)
};
#else
const vec4 TAPS[2 * 16 * 2] = {
    // For blocks of more than 4 samples
    vec4(0, 0, 0, 128), vec4(0, 0, 0, 0),
    vec4(0, 2, -6, 126), vec4(8, -2, 0, 0),
    vec4(0, 2, -10, 122), vec4(18, -4, 0, 0),
    vec4(0, 2, -12, 116), vec4(28, -8, 2, 0),
    vec4(0, 2, -14, 110), vec4(38, -10, 2, 0),
    vec4(0, 2, -14, 102), vec4(48, -12, 2, 0),
    vec4(0, 2, -16, 94), vec4(58, -12, 2, 0),
    vec4(0, 2, -14, 84), vec4(66, -12, 2, 0),
    vec4(0, 2, -14, 76), vec4(76, -14, 2, 0),
    vec4(0, 2, -12, 66), vec4(84, -14, 2, 0),
    vec4(0, 2, -12, 58), vec4(94, -16, 2, 0),
    vec4(0, 2, -12, 48), vec4(102, -14, 2, 0),
    vec4(0, 2, -10, 38), vec4(110, -14, 2, 0),
    vec4(0, 2, -8, 28), vec4(116, -12, 2, 0),
    vec4(0, 0, -4, 18), vec4(122, -10, 2, 0),
    vec4(0, 0, -2, 8), vec4(126, -6, 2, 0),
    // For 4 samples
    vec4(0, 0, 0, 128), vec4(0, 0, 0, 0),
    vec4(0, 0, -4, 126), vec4(8, -2, 0, 0),
    vec4(0, 0, -8, 122), vec4(18, -4, 0, 0),
    vec4(0, 0, -10, 116), vec4(28, -6, 0, 0),
    vec4(0, 0, -12, 110), vec4(38, -8, 0, 0),
    vec4(0, 0, -12, 102), vec4(48, -10, 0, 0),
    vec4(0, 0, -14, 94), vec4(58, -10, 0, 0),
    vec4(0, 0, -12, 84), vec4(66, -10, 0, 0),
    vec4(0, 0, -12, 76), vec4(76, -12, 0, 0),
    vec4(0, 0, -10, 66), vec4(84, -12, 0, 0),
    vec4(0, 0, -10, 58), vec4(94, -14, 0, 0),
    vec4(0, 0, -10, 48), vec4(102, -12, 0, 0),
    vec4(0, 0, -8, 38), vec4(110, -12, 0, 0),
    vec4(0, 0, -6, 28), vec4(116, -10, 0, 0),
    vec4(0, 0, -4, 18), vec4(122, -8, 0, 0),
    vec4(0, 0, -2, 8), vec4(126, -4, 0, 0)
};
#endif

// Four samples next to each other
vec4 samples_at(PlaneLayout p, ivec2 at) {
    uint first_sample = p.offset + at.y * p.stride + at.x, word = first_sample >> 1;
    uvec3 w = uvec3(samples[word], samples[word + 1], samples[word + 2]);
    if ((first_sample & 1) == 1) w.xy = w.xy >> 16 | w.yz << 16;
    return vec4(w.x & 0xffff, w.x >> 16, w.y & 0xffff, w.y >> 16);
}

// Blocks are predicted in units of 4x4 samples, which need few registers. The code has no arrays
// with indices that compilers do not know, because these are slow on GPUs. Floating point numbers
// are exact here, and faster to multiply than integers.
vec4 unit[4];

float max_sample; // set by main

// What the sums of the columns are divided by. Predictions that are averaged later have four more
// bits.
#ifdef INTERPOLATES
const float DIVISOR = 128.0;
const float MORE = 16.0;
#else
const float DIVISOR = 2048.0;
#endif

#ifdef INTERPOLATES
// The least and the greatest position that is read, x and y
ivec4 limits;

float limited_sample(uint row, int x) {
    uint at = row + clamp(x, limits.x, limits.z);
    return float(samples[at >> 1] >> 16 * (at & 1) & 0xffff);
}
#endif

// Predicts a unit. `position` is in units of 1/16 sample.
void predict_unit(PlaneLayout p, ivec2 position, int filter_set) {
#ifndef INTERPOLATES
    // Keep what is read in the border.
    ivec2 at = clamp(position >> 4, ivec2(16 - BORDER), ivec2(p.width, p.height) + BORDER - 24);
#else
    ivec2 at = position >> 4;
#endif
    ivec2 phase = position & 15;
    if (phase == ivec2(0)) {
        [[unroll]] for (int y = 0; y < 4; y++) {
#ifdef INTERPOLATES
            uint row = p.offset + clamp(at.y + y, limits.y, limits.w) * p.stride;
            [[unroll]] for (int x = 0; x < 4; x++) unit[y][x] = MORE * limited_sample(row, at.x + x);
#else
            unit[y] = samples_at(p, at + ivec2(0, y));
#endif
        }
        return;
    }
#ifndef INTERPOLATES
    // The first and the last tap of these filters are always zero.
    int index = 2 * (filter_set * 16 + phase.x);
    vec3 a = TAPS[index].yzw, b = TAPS[index + 1].xyz;
    vec4 rows[9];
    [[unroll]] for (int y = 0; y < 9; y++) {
        uint first_sample = p.offset + (at.y + y - 2) * p.stride + at.x - 2, word = first_sample >> 1;
        uvec4 v = uvec4(samples[word], samples[word + 1], samples[word + 2], samples[word + 3]);
        uint w = samples[word + 4];
        if ((first_sample & 1) == 1) {
            v = v >> 16 | uvec4(v.yzw, w) << 16;
            w >>= 16;
        }
        vec4 s = vec4(v.x & 0xffff, v.x >> 16, v.y & 0xffff, v.y >> 16);
        vec4 t = vec4(v.z & 0xffff, v.z >> 16, v.w & 0xffff, v.w >> 16);
        float u = float(w & 0xffff);
        rows[y] = floor((a.x * s + a.y * vec4(s.yzw, t.x) + a.z * vec4(s.zw, t.xy)
            + b.x * vec4(s.w, t.xyz) + b.y * t + b.z * vec4(t.yzw, u) + 4.0) / 8.0);
    }
    index = 2 * (filter_set * 16 + phase.y);
    a = TAPS[index].yzw;
    b = TAPS[index + 1].xyz;
    [[unroll]] for (int y = 0; y < 4; y++) {
        vec4 sum = a.x * rows[y] + a.y * rows[y + 1] + a.z * rows[y + 2]
            + b.x * rows[y + 3] + b.y * rows[y + 4] + b.z * rows[y + 5];
        unit[y] = clamp(floor((sum + DIVISOR / 2.0) / DIVISOR), 0.0, max_sample);
    }
#else
    int index = 2 * (filter_set * 16 + phase.x);
    vec4 a = TAPS[index], b = TAPS[index + 1];
    vec4 rows[11];
    [[unroll]] for (int y = 0; y < 11; y++) {
        uint row = p.offset + clamp(at.y + y - 3, limits.y, limits.w) * p.stride;
        vec4 s, t, u;
        [[unroll]] for (int x = 0; x < 4; x++) {
            s[x] = limited_sample(row, at.x - 3 + x);
            t[x] = limited_sample(row, at.x + 1 + x);
            u[x] = limited_sample(row, at.x + 5 + x);
        }
        rows[y] = floor((a.x * s + a.y * vec4(s.yzw, t.x) + a.z * vec4(s.zw, t.xy)
            + a.w * vec4(s.w, t.xyz) + b.x * t + b.y * vec4(t.yzw, u.x)
            + b.z * vec4(t.zw, u.xy) + b.w * vec4(t.w, u.xyz) + 4.0) / 8.0);
    }
    index = 2 * (filter_set * 16 + phase.y);
    a = TAPS[index];
    b = TAPS[index + 1];
    [[unroll]] for (int y = 0; y < 4; y++) {
        vec4 sum = a.x * rows[y] + a.y * rows[y + 1] + a.z * rows[y + 2] + a.w * rows[y + 3]
            + b.x * rows[y + 4] + b.y * rows[y + 5] + b.z * rows[y + 6] + b.w * rows[y + 7];
        unit[y] = floor((sum + DIVISOR / 2.0) / DIVISOR);
    }
#endif
}
