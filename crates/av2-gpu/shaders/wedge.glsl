// The wedge mask process, section 7.13.3.27.

// Direction, first offset, change of the offset, and number of wedges of each angle.
const ivec4 WEDGES[20] = ivec4[](
    ivec4(4, 0, 5, 4), ivec4(4, -1, 4, 4), ivec4(4, -2, 4, 4), ivec4(2, -2, 4, 4),
    ivec4(2, -4, 4, 4), ivec4(0, -4, 4, 3), ivec4(-2, -4, 4, 4), ivec4(-2, -2, 4, 4),
    ivec4(-4, -2, 4, 4), ivec4(-4, -1, 4, 4), ivec4(-4, 0, 3, 4), ivec4(-4, 1, 3, 4),
    ivec4(-4, 2, 3, 4), ivec4(-2, 2, 3, 4), ivec4(-2, 4, 4, 5), ivec4(0, 4, 4, 5),
    ivec4(2, 4, 4, 5), ivec4(2, 2, 5, 4), ivec4(4, 2, 5, 4), ivec4(4, 1, 5, 4));
const ivec3 WEDGE_STEPS[20] = ivec3[](
    ivec3(1, 0, 3), ivec3(1, 0, 4), ivec3(1, 0, 4), ivec3(1, 0, 4), ivec3(0, -1, 4),
    ivec3(0, -1, 3), ivec3(0, -1, 4), ivec3(-1, 0, 4), ivec3(-1, 0, 4), ivec3(-1, 0, 4),
    ivec3(-1, 0, 3), ivec3(-1, 0, 3), ivec3(-1, 0, 3), ivec3(-1, 0, 3), ivec3(0, 1, 3),
    ivec3(0, 1, 3), ivec3(0, 1, 3), ivec3(1, 0, 3), ivec3(1, 0, 3), ivec3(1, 0, 3));
const int WEDGE_WEIGHTS[32] = int[](8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14,
    14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 16, 16, 16, 16);

struct Wedge {
    ivec2 direction;
    ivec2 center;
    int sharpness;
};

Wedge findWedge(int index, ivec2 size) {
    int angle = 0;
    while (index >= WEDGE_STEPS[angle].z) index -= WEDGE_STEPS[angle++].z;
    ivec2 offset = WEDGES[angle].zw + index * WEDGE_STEPS[angle].xy;
    int sharpness = size.x <= 16 && size.y <= 16 ? 2 : 1;
    return Wedge(WEDGES[angle].xy, (offset * size) >> 3, sharpness);
}

// The weight of the first prediction, in units of 1/64, at a luma position in the block.
int wedgeWeight(Wedge wedge, ivec2 at) {
    ivec2 d = (2 * (at - wedge.center) + 1) * wedge.direction;
    int distance_ = clamp((d.x + d.y) * wedge.sharpness, -31, 31);
    int weight = WEDGE_WEIGHTS[abs(distance_)];
    return 4 * (distance_ >= 0 ? weight : 16 - weight);
}

// The mean for a sample of a plane.
int wedgeWeight(Wedge wedge, ivec2 at, ivec2 ss) {
    int sum = 0;
    for (int dy = 0; dy <= ss.y; dy++)
        for (int dx = 0; dx <= ss.x; dx++) sum += wedgeWeight(wedge, (at << ss) + ivec2(dx, dy));
    int shift = ss.x + ss.y;
    return (sum + (1 << shift >> 1)) >> shift;
}
