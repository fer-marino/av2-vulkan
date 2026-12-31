// What the passes of the encoder that look at all areas of all superblocks share. Areas are
// the blocks that a superblock can be divided into. Mirrors src/plan.rs.

struct PlaneLayout {
    uint offset; // of the first sample. There are BORDER samples around each plane.
    uint stride;
    int width;
    int height;
};
struct Found {
    int mv;      // row in the low half, column in the high half, in units of 1/8 sample
    float cost;  // without the bits for the reference. At least UNKNOWN if the area was skipped
    float error; // the squared error of luma
};
struct Pair {
    int references; // the first and 16 times the second, or -1
    int mvs[2];
};

struct Warp {
    int reference; // or -1
    float bits;    // for the vector and the model
    vec2 moved;    // the movement of the center in samples: x and y
    vec4 model;    // how the movement in x and in y changes with the distances from it in x and y
};

// Two 16-bit samples per word: the source, then the references
layout(std430, binding = 0) readonly buffer Samples { uint samples[]; };
// Three for each picture
layout(std430, binding = 1) readonly buffer Layouts { PlaneLayout layouts[]; };
// x, y, width and height in bytes, and the area that this one is a part of. Larger ones first.
layout(std430, binding = 2) readonly buffer Areas { uvec2 areas[]; };
// Two vectors for each superblock and reference
layout(std430, binding = 3) readonly buffer Starts { int starts[]; };
layout(std430, binding = 4) readonly buffer Numbers {
    float steps[5 * 5 * 3 * 2]; // by log2 of width and height minus 2, plane, and DC or AC
    float weights[3];
    float lambda;      // squared errors for a bit
    float lambda_root; // absolute errors for a bit
    float single_bits[8];
    float tip_bits;
    float pair_bits[8 * 8];
    float past[8]; // whether the reference is shown before the picture
    float intra_bits; // besides the coefficients
    float intra_most; // compared to the cost of motion
    float divided_bits; // the fewest that it takes to divide an area
};
// For each superblock, area and reference
layout(std430, binding = 5) buffer Vectors { Found found[]; };
// For each superblock and area
layout(std430, binding = 6) buffer Pairs { Pair pairs[]; };
// For each superblock, area and kind of prediction
layout(std430, binding = 7) buffer Costs { float costs[]; };

// Two for each superblock and area: for the best reference and the second best one
layout(std430, binding = 8) buffer Warps { Warp warps[]; };
// Of luma and of chroma with the best intra modes, for each superblock and area
layout(std430, binding = 9) writeonly buffer IntraCosts { vec2 intra_costs[]; };

layout(push_constant) uniform Push {
    int first;           // the first area of the dispatch
    int area_count;
    int reference_count; // with the interpolation, which is the last one
    int has_tip;
    int columns;         // of superblocks
    int mv_step;
    int intra_layout;    // the first of what intra modes predict from
};

const float UNKNOWN = 1e30;

const int MARGIN = 8;
const int BORDER = 96;
const float NEAR_BITS[3] = {1.4, 2.4, 3.4};
const float NEW_BITS = 2.1;

ivec2 unpack_mv(int v) { return ivec2(bitfieldExtract(v, 0, 16), v >> 16); }
int pack_mv(ivec2 mv) { return (mv.x & 0xffff) | (mv.y << 16); }

// About how many bits a difference of vectors takes
float difference_bits(ivec2 d) {
    d = abs(d / mv_step);
    int sum = d.x + d.y;
    return sum == 0 ? 1.0 : 4.0 + 2.5 * log2(float(sum));
}

int found_at(uint superblock, uint area, uint reference) {
    return int((superblock * area_count + area) * reference_count + reference);
}

// Whether no division of the area around this one can be better than the whole
bool is_hopeless(uint superblock, uint area) {
    if (area == 0) return false;
    float least = UNKNOWN;
    for (int i = 0; i < reference_count; i++) {
        Found around = found[found_at(superblock, areas[area].y, i)];
        if (around.cost < UNKNOWN) least = min(least, around.error);
        else return true;
    }
    return weights[0] * least < lambda * divided_bits;
}

// The vectors that an area begins with: those of the areas around it, then those of the superblock
void starts_of(uint superblock, uint area, uint reference, out ivec2 result[3]) {
    int n = 0;
    while (area > 0 && n < 3) {
        area = areas[area].y;
        result[n++] = unpack_mv(found[found_at(superblock, area, reference)].mv);
    }
    for (int i = 0; n < 3; n++, i = min(i + 1, 1)) {
        result[n] = unpack_mv(starts[(superblock * reference_count + reference) * 2 + i]);
    }
}

// The two references with the lowest costs, or -1
int[2] best_references(uint superblock, uint index) {
    int order[2] = {-1, -1};
    float least[2] = {1e30, 1e30};
    for (int i = 0; i < reference_count - has_tip; i++) {
        float cost = found[found_at(superblock, index, i)].cost + lambda_root * single_bits[i];
        if (cost < least[0]) {
            order[1] = order[0];
            least[1] = least[0];
            order[0] = i;
            least[0] = cost;
        } else if (cost < least[1]) {
            order[1] = i;
            least[1] = cost;
        }
    }
    return order;
}

// The bits for a vector with the best of the places to begin with
float vector_bits(ivec2 near[3], ivec2 mv) {
    float best = 1e9;
    for (int i = 0; i < 3; i++) {
        float bits = near[i] == mv ? NEAR_BITS[i] : NEW_BITS + difference_bits(mv - near[i]);
        best = min(best, bits);
    }
    return best;
}

// The regular filters for each 1/16 of the distance between samples. In a buffer they crash the
// software driver of Mesa 25.2.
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

// Predicts a unit. `position` is in units of 1/16 sample.
void predict_unit(PlaneLayout p, ivec2 position, int filter_set) {
    // Keep what is read in the border.
    ivec2 at = clamp(position >> 4, ivec2(16 - BORDER), ivec2(p.width, p.height) + BORDER - 24);
    ivec2 phase = position & 15;
    if (phase == ivec2(0)) {
        [[unroll]] for (int y = 0; y < 4; y++) unit[y] = samples_at(p, at + ivec2(0, y));
        return;
    }
    int index = 2 * (filter_set * 16 + phase.x);
    vec4 a = TAPS[index], b = TAPS[index + 1];
    vec4 rows[11];
    [[unroll]] for (int y = 0; y < 11; y++) {
        uint first_sample = p.offset + (at.y + y - 3) * p.stride + at.x - 3, word = first_sample >> 1;
        uvec4 v = uvec4(samples[word], samples[word + 1], samples[word + 2], samples[word + 3]);
        uvec2 w = uvec2(samples[word + 4], samples[word + 5]);
        if ((first_sample & 1) == 1) {
            v = v >> 16 | uvec4(v.yzw, w.x) << 16;
            w = w >> 16 | uvec2(w.y, 0) << 16;
        }
        vec4 s = vec4(v.x & 0xffff, v.x >> 16, v.y & 0xffff, v.y >> 16);
        vec4 t = vec4(v.z & 0xffff, v.z >> 16, v.w & 0xffff, v.w >> 16);
        vec4 u = vec4(w.x & 0xffff, w.x >> 16, w.y & 0xffff, 0);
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
        unit[y] = clamp(floor((sum + 1024.0) / 2048.0), 0.0, max_sample);
    }
}

vec4 target[4]; // what a unit should be

// 8 times about the sum of the absolute coefficients of the difference. A difference of brightness
// counts less, because larger transforms have few coefficients for it.
uint transformed() {
    vec4 r0 = target[0] - unit[0], r1 = target[1] - unit[1];
    vec4 r2 = target[2] - unit[2], r3 = target[3] - unit[3];
    vec4 a = r0 + r1, b = r0 - r1, c = r2 + r3, d = r2 - r3;
    float sum = 0.0;
    vec4 m[4] = {a + c, b + d, a - c, b - d};
    [[unroll]] for (int y = 0; y < 4; y++) {
        vec4 r = m[y];
        vec4 s = vec4(r.x + r.y, r.x - r.y, r.z + r.w, r.z - r.w);
        vec4 t = abs(vec4(s.x + s.z, s.y + s.w, s.x - s.z, s.y - s.w));
        sum += (y == 0 ? 1.0 : 2.0) * t.x + 2.0 * (t.y + t.z + t.w);
    }
    return uint(sum);
}
