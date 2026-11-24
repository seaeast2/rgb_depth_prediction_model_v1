// Reverse Dijkstra for the cheapest reachable anchor on each side of a target depth.
#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

extern "C" void direction_paths(
    int node_count, int target_count, const int* indptr, const int* edges,
    const double* weights, const double* node_anchor_z, const double* component_min_z,
    const double* component_max_z, const int* targets, const double* target_z,
    int* chosen, double* chosen_cost
) {
    using Entry = std::pair<double, int>;
    std::vector<double> dist(node_count);
    std::vector<int> visit(node_count, -1);
    const double infinity = std::numeric_limits<double>::infinity();

    for (int i = 0; i < target_count; ++i) {
        const int start = targets[i];
        const double center = target_z[i];
        const bool has_near = component_min_z[i] < center;
        const bool has_far = component_max_z[i] > center;
        chosen[2 * i] = chosen[2 * i + 1] = -1;
        chosen_cost[2 * i] = chosen_cost[2 * i + 1] = infinity;
        if (!has_near && !has_far) {
            continue;
        }
        std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> frontier;
        visit[start] = i;
        dist[start] = 0;
        frontier.emplace(0, start);
        while (!frontier.empty()) {
            auto [cost, node] = frontier.top();
            frontier.pop();
            if (cost != dist[node]) {
                continue;
            }
            const double anchor = node_anchor_z[node];
            if (anchor > 0) {
                const int side = anchor < center ? 0 : (anchor > center ? 1 : -1);
                if (side >= 0 && chosen[2 * i + side] < 0) {
                    chosen[2 * i + side] = node;
                    chosen_cost[2 * i + side] = cost;
                }
                if ((!has_near || chosen[2 * i] >= 0) && (!has_far || chosen[2 * i + 1] >= 0)) {
                    break;
                }
            }
            for (int j = indptr[node]; j < indptr[node + 1]; ++j) {
                const int next = edges[j];
                const double next_cost = cost + weights[j];
                if (visit[next] != i || next_cost < dist[next]) {
                    visit[next] = i;
                    dist[next] = next_cost;
                    frontier.emplace(next_cost, next);
                }
            }
        }
    }
}
