#pragma once

#include <algorithm>

namespace transport {

// Outer window rectangles, relative to the primary desktop's usable area.
// The wider RViz window contains both its 3D viewport and the diagnostic dock.
struct PairLayout {
    int leftX, top, width, height, rightX, rightWidth;
};

inline PairLayout pairLayout(int availableWidth, int availableHeight) {
    const int gap = std::min(16, std::max(2, availableWidth / 140));
    const int total = std::max(4, std::min(2480, availableWidth - 2 * gap));
    const int height = std::max(1, std::min(840, availableHeight - 2 * gap));
    const int width = (total - gap) * 40 / 100;
    const int x = (availableWidth - total) / 2;
    return {x, (availableHeight - height) / 2, width, height, x + width + gap,
            total - gap - width};
}

} // namespace transport
