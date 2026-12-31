// Declarations shared by the in-loop filter shaders. Only core Vulkan 1.3
// compute features are used. Samples are packed two per word.
//
// A = CurrFrame (reconstructed, then deblocked), B = CdefFrame, C = LrFrame.

layout(local_size_x = 8, local_size_y = 8) in;

// Mirrors PlaneInfo in src/filters.rs.
struct Plane {
    int width, height, stride;
    int offset;       // first sample in the sample buffers
    int ssX, ssY;
    int unitOffset;   // first entry in units[]
    int unitStride;
    int lrUnitSize;
    int lrUnits;      // in side[]
    int lrUnitCols;
    int lrFilters;    // in side[]
    int lrFilterCount;
    int ccsoStep;
    int ccsoDy, ccsoDx;
    int ccsoClassifier;
    int ccsoBandShift;
    int ccsoBandOnly;
    int ccsoOffsets;  // in side[]
};

// Mirrors FrameInfo in src/filters.rs.
layout(std430, binding = 0) readonly buffer Frame {
    int bitDepth;
    int miRows, miCols;
    int cellCols;
    int cells;            // the following are positions in side[]
    int cdefStrengths;
    int subclasses;
    int classBias;
    int cdefDamping;
    int lumaFilter;       // cfl_ds_filter_index
    int pcWienerSet;
    int gdf;              // index of the quantizer range, or -1
    int gdfReference;     // index of the distance to the references, 0 for intra frames
    int gdfPixScale;
    // For units.comp and rasterize.comp.
    int transformLists[2];  // the following are positions in lists[]
    int blockList;
    int partList;
    int hasParts;           // allow_df_sub_pu
    int acrossTiles;
    int tipPart;            // zero, or the size of the parts of a frame that is all TIP
    Plane planes[3];
};
// One word for each 4x4 unit of luma and of chroma, see units.comp.
layout(std430, binding = 1) buffer Units { uint units[]; };
layout(std430, binding = 2) buffer SamplesA { uint a[]; };
layout(std430, binding = 3) buffer SamplesB { uint b[]; };
layout(std430, binding = 4) buffer SamplesC { uint c[]; };
layout(std430, binding = 5) readonly buffer Side { int side[]; };
layout(std430, binding = 6) readonly buffer Tables { int tables[]; };

layout(push_constant) uniform Push {
    int planeIndex;
    int pass;
};

const uint LEFT_EDGE = 1u;
const uint TOP_EDGE = 2u;
const uint TILE_EDGE = 4u;
const uint LOSSLESS = 1u << 9;
const uint SKIP = 1u << 10;
// The edge is only between parts that were predicted on their own.
const uint LEFT_WEAK = 1u << 11;
const uint TOP_WEAK = 1u << 12;
const uint WITHOUT_CDEF = 1u << 15;

// Entries of a cell, which is a 64x64 luma area.
const int CELL_SIZE = 10;
const int CELL_TILE = 0;    // x0, x1, y0, y1 of the tile; ends are exclusive
const int CELL_REGION = 4;  // the same for the area that filters can read
const int CELL_CDEF = 8;    // index of the strengths, or -1
const int CELL_FLAGS = 9;   // CCSO for planes 0 to 2, then GDF, then whether the cell is a copy

int cellAt(int x, int y) {
    return cells + ((y >> 6) * cellCols + (x >> 6)) * CELL_SIZE;
}

ivec4 bounds(int at) {
    return ivec4(side[at], side[at + 1], side[at + 2], side[at + 3]);
}

uint unitAt(int plane, int x, int y) {
    return units[planes[plane].unitOffset + y * planes[plane].unitStride + x];
}

int sampleA(int at) { return int(a[at >> 1] >> ((at & 1) * 16) & 0xffffu); }
int sampleB(int at) { return int(b[at >> 1] >> ((at & 1) * 16) & 0xffffu); }
int position(int plane, int x, int y) {
    return planes[plane].offset + y * planes[plane].stride + x;
}

int round2(int x, int n) { return n == 0 ? x : (x + (1 << (n - 1))) >> n; }
int round2Signed(int x, int n) { return x < 0 ? -round2(-x, n) : round2(x, n); }
int clip(int x) { return clamp(x, 0, (1 << bitDepth) - 1); }
