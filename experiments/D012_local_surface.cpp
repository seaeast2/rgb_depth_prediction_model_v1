// Test whether exactly one reference belongs to the target's local depth surface.
#include <algorithm>
#include <cmath>
#include <vector>

extern "C" void classify_surface(
    const float* log_depth, int height, int width, const int* targets,
    const int* anchors, int count, int radius, float edge_threshold, signed char* labels
) {
    const int extent = 2 * radius + 1;
    std::vector<int> seen(extent * extent, -1);
    std::vector<int> queue(extent * extent);
    for (int i = 0; i < count; ++i) {
        labels[i] = -1;
        const int target = targets[i];
        const int near = anchors[2 * i];
        const int far = anchors[2 * i + 1];
        if (near < 0 || far < 0 || !std::isfinite(log_depth[target]) ||
            !(log_depth[far] - log_depth[near] > edge_threshold)) {
            continue;
        }
        const int top = std::max(0, target / width - radius);
        const int bottom = std::min(height - 1, target / width + radius);
        const int left = std::max(0, target % width - radius);
        const int right = std::min(width - 1, target % width + radius);
        const auto inside = [&](int y, int x) {
            return y >= top && y <= bottom && x >= left && x <= right;
        };
        if (!inside(near / width, near % width) || !inside(far / width, far % width)) {
            continue;
        }
        const auto local = [&](int y, int x) {
            return (y - top) * extent + x - left;
        };
        queue[0] = target;
        seen[local(target / width, target % width)] = i;
        int end = 1;
        bool reached_near = false;
        bool reached_far = false;
        constexpr int dy[] = {-1, 1, 0, 0};
        constexpr int dx[] = {0, 0, -1, 1};
        for (int begin = 0; begin < end; ++begin) {
            const int p = queue[begin];
            reached_near |= p == near;
            reached_far |= p == far;
            if (reached_near && reached_far) {
                break;
            }
            for (int d = 0; d < 4; ++d) {
                const int y = p / width + dy[d];
                const int x = p % width + dx[d];
                if (!inside(y, x) || seen[local(y, x)] == i) {
                    continue;
                }
                const int q = y * width + x;
                if (std::abs(log_depth[q] - log_depth[p]) <= edge_threshold) {
                    seen[local(y, x)] = i;
                    queue[end++] = q;
                }
            }
        }
        if (reached_near != reached_far) {
            labels[i] = reached_far ? 1 : 0;
        }
    }
}
