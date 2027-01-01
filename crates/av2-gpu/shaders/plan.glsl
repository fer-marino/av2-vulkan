// What the passes of the encoder that look at all areas of all superblocks share. Areas are
// the blocks that a superblock can be divided into. Mirrors src/plan.rs.

#include "prediction.glsl"

struct Found {
    int mv;      // row in the low half, column in the high half, in units of 1/8 sample
    float cost;  // without the bits for the reference. At least UNKNOWN if the area was skipped
};
struct Pair {
    int references; // the first and 16 times the second, or -1
    int mvs[2];
};

struct Warp {
    int reference; // or -1
    float bits;    // for the vector and the model
    int moved;     // the movement of the center as a vector
    int model[2];  // four numbers as in pack_model()
};

// x, y, width and height in bytes, and the area that this one is a part of. Larger ones first.
layout(std430, binding = 2) readonly buffer Areas { uvec2 areas[]; };
// For each superblock and reference: a near and a far vector, and far ones of its quarters
const int STARTS = 6;
layout(std430, binding = 3) buffer Starts { int starts[]; };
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
    float warp_bits;    // the fewest that a warp has to save
    float most_loss;    // how much worse than the best a reference can be around an area to be tried
    int visible_width;  // in luma samples
    int visible_height;
};
// For each superblock, area and reference
layout(std430, binding = 5) buffer Vectors { Found found[]; };
// For each superblock and area
layout(std430, binding = 6) buffer Pairs { Pair pairs[]; };
// For each superblock, area and kind of prediction
layout(std430, binding = 7) buffer Costs { float costs[]; };

// Two for each superblock and area: for the best reference and the second best one
layout(std430, binding = 8) buffer Warps { Warp warps[]; };
// The squared errors of luma for what is in `found`
layout(std430, binding = 12) buffer Errors { float errors[]; };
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

// Whether samples of a plane from `at` on are shown. Errors of others do not count.
bool is_visible(ivec2 at, int ss) {
    return at.x << ss < visible_width && at.y << ss < visible_height;
}

const float UNKNOWN = 1e30;
// The cost and the error for references that were not tried, unlike those of others for the area
const float NOT_TRIED = 1e29;

const int MARGIN = 8;
const float NEAR_BITS[3] = {1.4, 2.4, 3.4};
const float NEW_BITS = 2.1;

ivec2 unpack_mv(int v) { return ivec2(bitfieldExtract(v, 0, 16), v >> 16); }
int pack_mv(ivec2 mv) { return (mv.x & 0xffff) | (mv.y << 16); }

// How the movement of a warp in x and in y changes with the distances from its center in x and y.
// These are multiples of 1 / MODEL_UNITS.
const float MODEL_UNITS = 64.0;
int[2] pack_model(vec4 model) {
    ivec4 units = ivec4(round(model * MODEL_UNITS));
    return int[2](pack_mv(units.xy), pack_mv(units.zw));
}
vec4 unpack_model(int v[2]) { return vec4(unpack_mv(v[0]), unpack_mv(v[1])) / MODEL_UNITS; }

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
        int around = found_at(superblock, areas[area].y, i);
        if (found[around].cost < UNKNOWN) least = min(least, errors[around]);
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
        result[n] = unpack_mv(starts[(superblock * reference_count + reference) * STARTS + i]);
    }
}

// The two references with the lowest costs, or -1
int[2] best_references(uint superblock, uint index) {
    int order[2] = {-1, -1};
    float least[2] = {1e30, 1e30};
    for (int i = 0; i < reference_count - has_tip; i++) {
        float cost = found[found_at(superblock, index, i)].cost;
        if (cost >= NOT_TRIED) continue;
        cost += lambda_root * single_bits[i];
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
