// The input and output of the shaders for inter prediction, which handle one part of a block
// in each workgroup.
#include "references.glsl"

// The following mirror the types with the same names in src/inter.rs.
struct Part {
    uint flags;
    uint position;      // x | y << 16, in luma samples
    uint size;          // width | height << 8 | filter << 16 | wedge << 24
    uint areaPosition;  // x | y << 16
    uint areaSize;      // width | height << 16
    uint references;    // first | second << 8
    int weight;
    uint warp;          // position of the first of two warps
    ivec4 mvs;          // x and y of the first, then of the second reference
};
struct Warp {
    int params[6];
    int hasShear;
    int unused;
    ivec4 shear;   // alpha, beta, gamma, delta
    ivec4 limits;  // least x, y, greatest x, y of the motion
};
struct Plane {
    int width, height, stride, offset;
};

layout(std430, binding = 0) readonly buffer Parts { Part parts[]; };
layout(std430, binding = 1) writeonly buffer Samples { uint samples[]; };
layout(std430, binding = 2) readonly buffer Warps { Warp warps[]; };
layout(std430, binding = 3) readonly buffer References { Reference references[]; };
layout(std430, binding = 4) readonly buffer Tables { int tables[]; };
// Refined motion vectors for each 8x8 luma block, with 16 bits for each component.
layout(std430, binding = 5) writeonly buffer Refined { uvec2 refined[]; };

layout(push_constant) uniform Push {
    uint firstPart;
    int bitDepth;
    ivec2 subsampling;
    int planeCount;
    int flowThreshold;  // the least difference for optical flow in TIP blocks
    Plane planes[3];
};

// Positions in tables[], see table_data() in src/inter.rs.
const int SUBPEL_FILTERS = 0;
const int WARPED_FILTERS = SUBPEL_FILTERS + 6 * 16 * 8;
const int EXT_WARPED_FILTERS = WARPED_FILTERS + 449 * 8;

// Bits of Part.flags, as in av2_decoder::plan::part_flags.
const uint LUMA = 1u << 0, CHROMA = 1u << 1;
const uint COMPOUND = 1u << 2, CHROMA_COMPOUND = 1u << 3;
const uint IN_TIP = 1u << 4, BUILD_TIP = 1u << 5;
const uint REFINE = 1u << 6, SEARCH = 1u << 7, FLOW = 1u << 8;
const uint LIMIT_CHROMA = 1u << 9;
const uint ALLOW_CENTER = 1u << 10, FAVOR_INSIDE = 1u << 11;
const uint WARP = 1u << 12;  // and the next one for the second reference
const uint WEDGE = 1u << 14, DIFFERENCE = 1u << 15, INVERSE = 1u << 16;
const uint STORE = 1u << 17;

const int SHARP = 2;
const int UNSCALED = 1 << 14;

int round2(int v, int shift) { return (v + (1 << shift >> 1)) >> shift; }
int round2Signed(int v, int shift) { return v < 0 ? -round2(-v, shift) : round2(v, shift); }
ivec2 round2Signed(ivec2 v, ivec2 shift) {
    return ivec2(round2Signed(v.x, shift.x), round2Signed(v.y, shift.y));
}
