// Ray cast the two triangles of each DSM grid cell; texture with the DOM.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

static bool slab(double origin, double direction, double low, double high,
                 double &enter, double &leave) {
    if (std::abs(direction) < 1e-15) return origin >= low && origin <= high;
    double a = (low - origin) / direction, b = (high - origin) / direction;
    if (a > b) std::swap(a, b);
    enter = std::max(enter, a);
    leave = std::min(leave, b);
    return enter <= leave;
}

extern "C" int render(const float *terrain, const uint8_t *texture, int rows, int cols,
                      double ox, double oy, double oz, double rx, double ry,
                      const double *rotation, double fx, double fy, double cx, double cy,
                      int width, int height, uint8_t *output) {
    double low = std::numeric_limits<double>::infinity(), high = -low;
    for (int i = 0; i < rows * cols; ++i) {
        if (std::isfinite(terrain[i])) {
            low = std::min(low, double(terrain[i]));
            high = std::max(high, double(terrain[i]));
        }
    }
    int hits = 0;
    #pragma omp parallel for num_threads(4) reduction(+:hits)
    for (int v = 0; v < height; ++v) {
        for (int u = 0; u < width; ++u) {
            double x = (u - cx) / fx, y = (v - cy) / fy;
            double dx = (rotation[0] * x + rotation[1] * y + rotation[2]) / rx;
            double dy = -(rotation[3] * x + rotation[4] * y + rotation[5]) / ry;
            double dz = rotation[6] * x + rotation[7] * y + rotation[8];
            double enter = 0, leave = std::numeric_limits<double>::infinity();
            if (!slab(ox, dx, 0, cols - 1, enter, leave) ||
                !slab(oy, dy, 0, rows - 1, enter, leave) ||
                !slab(oz, dz, low, high, enter, leave)) continue;

            int ix = std::clamp(int(std::floor(ox + dx * (enter + 1e-8))), 0, cols - 2);
            int iy = std::clamp(int(std::floor(oy + dy * (enter + 1e-8))), 0, rows - 2);
            int sx = (dx > 0) - (dx < 0), sy = (dy > 0) - (dy < 0);
            double inf = std::numeric_limits<double>::infinity();
            double tx = sx ? (ix + (sx > 0) - ox) / dx : inf;
            double ty = sy ? (iy + (sy > 0) - oy) / dy : inf;
            double stepx = sx ? std::abs(1 / dx) : inf;
            double stepy = sy ? std::abs(1 / dy) : inf;

            while (ix >= 0 && iy >= 0 && ix < cols - 1 && iy < rows - 1 && enter <= leave + 1e-8) {
                double end = std::min({tx, ty, leave});
                double h00 = terrain[iy * cols + ix], h10 = terrain[iy * cols + ix + 1];
                double h01 = terrain[(iy + 1) * cols + ix], h11 = terrain[(iy + 1) * cols + ix + 1];
                double hit = inf;
                auto triangle = [&](double a, double b, bool lower) {
                    double denominator = dz - a * dx - b * dy;
                    if (!std::isfinite(a + b + h00) || std::abs(denominator) < 1e-12) return;
                    double t = (h00 + a * (ox - ix) + b * (oy - iy) - oz) / denominator;
                    if (t < std::max(enter, 0.0) - 1e-8 || t > end + 1e-8) return;
                    double xx = ox + dx * t - ix, yy = oy + dy * t - iy;
                    if (xx < -1e-7 || yy < -1e-7 || xx > 1 + 1e-7 || yy > 1 + 1e-7) return;
                    if (lower ? yy <= xx + 1e-7 : yy >= xx - 1e-7) hit = std::min(hit, t);
                };
                triangle(h10 - h00, h11 - h10, true);
                triangle(h11 - h01, h01 - h00, false);
                if (std::isfinite(hit)) {
                    double px = std::clamp(ox + dx * hit, 0.0, double(cols - 1));
                    double py = std::clamp(oy + dy * hit, 0.0, double(rows - 1));
                    int c = std::min(int(px), cols - 2), r = std::min(int(py), rows - 2);
                    double ax = px - c, ay = py - r;
                    for (int k = 0; k < 3; ++k) {
                        auto color = [&](int rr, int cc) { return texture[(rr * cols + cc) * 3 + k]; };
                        double value = (1 - ay) * ((1 - ax) * color(r, c) + ax * color(r, c + 1))
                                     + ay * ((1 - ax) * color(r + 1, c) + ax * color(r + 1, c + 1));
                        output[(v * width + u) * 3 + k] = uint8_t(std::lround(value));
                    }
                    ++hits;
                    break;
                }
                if (end >= leave) break;
                bool cross_x = tx <= ty, cross_y = ty <= tx;
                enter = end;
                if (cross_x) { ix += sx; tx += stepx; }
                if (cross_y) { iy += sy; ty += stepy; }
            }
        }
    }
    return hits;
}
