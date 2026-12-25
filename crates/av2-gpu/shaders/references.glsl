// Reference frames, which are read through buffer device addresses. The shader must
// define a readonly buffer block with a member `references`.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require

// Two 16-bit samples per word.
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Picture {
    uint words[];
};
struct ReferencePlane {
    int width, height, stride, offset;
};
// Mirrors `Reference` in src/inter.rs.
struct Reference {
    uvec2 address;
    ivec2 scale;   // of width and height, times 1 << 14
    int distance;  // FrameDistance
    int unused[3];
    ReferencePlane planes[3];
};
