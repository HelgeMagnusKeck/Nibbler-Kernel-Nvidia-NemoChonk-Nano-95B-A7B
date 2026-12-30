// media_tests.cpp - the plan of a picture: the grid of patches it gets, and the largest grid of each size limit, which the
// encoder's work memory is made for. No GPU, no model files.
#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <utility>

#include "media/media.h"

using namespace fp4::media;

namespace {

long long g_checks = 0, g_fails = 0;

void expect(bool ok, const char* fmt, ...) {
    ++g_checks;
    if (ok) return;
    ++g_fails;
    std::va_list ap;
    va_start(ap, fmt);
    std::printf("  FAIL ");
    std::vprintf(fmt, ap);
    std::printf("\n");
    va_end(ap);
}

}  // namespace

int main() {
    auto p = plan_pixtral(300, 200);
    expect(p && p->grid.t == 1 && p->grid.h == 16 && p->grid.w == 22 && p->width == 308 && p->height == 224,
           "pixtral: 300 x 200 -> 16 x 22 patches, 308 x 224 pixels (mistral_common)");
    for (const int size : {28, 100, 999, 1000, 1024, 1300, 1539, 1540}) {
        const int64_t cap = pixtral_max_patch_rows(size);
        int64_t largest = 0;
        bool fits = true;
        const std::pair<int, int> shapes[] = {{size, size}, {size + 500, size + 1}, {size, size / 3 + 1}, {size / 3 + 1, size},
                                              {4 * size, 4 * size - 7}, {1, size}, {size, 1}, {size - 1, size - 1}};
        for (const auto& [w, h] : shapes) {
            auto q = plan_pixtral(w, h, size);
            fits = fits && q && q->rows() <= cap;
            if (q) largest = std::max(largest, q->rows());
        }
        expect(fits && largest == cap, "pixtral: image-size %d: largest grid %lld rows, workspace %lld", size,
               static_cast<long long>(largest), static_cast<long long>(cap));
    }
    expect(pixtral_max_patch_rows(1540) == 12100 && pixtral_max_patch_rows(1024) == 74 * 74,
           "pixtral: workspace 110 x 110 at 1540, 74 x 74 at 1024");
    std::printf("%lld checks, %lld failed\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
