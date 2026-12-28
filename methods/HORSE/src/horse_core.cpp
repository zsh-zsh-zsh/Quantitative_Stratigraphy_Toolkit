/* HORSE penalty core: error (0-cells) + teaser_rate * teaser (-1-cells)
 * inside each taxon's global range in a candidate horizon sequence.
 * Matrix layout: row-major [H horizons, T taxa], int8 codes:
 *   1 observed, 2 local gap inside local range, 0 unobserved in section outside local range, -1 absent in section.
 */
#include <cstdint>

extern "C" {

int horse_version() { return 1; }

double horse_penalty(const int32_t* order, const int8_t* mat, int32_t H, int32_t T,
                     double teaser_rate, double* error_out, double* teaser_out) {
    double error = 0.0, teaser = 0.0;
    for (int32_t t = 0; t < T; ++t) {
        int32_t first = -1, last = -1;
        for (int32_t r = 0; r < H; ++r) {
            if (mat[(size_t)order[r] * T + t] == 1) { first = r; break; }
        }
        if (first < 0) continue;
        for (int32_t r = H - 1; r >= first; --r) {
            if (mat[(size_t)order[r] * T + t] == 1) { last = r; break; }
        }
        int32_t zc = 0, mc = 0;
        for (int32_t r = first; r <= last; ++r) {
            int8_t v = mat[(size_t)order[r] * T + t];
            if (v == 0) ++zc;
            else if (v == -1) ++mc;
        }
        error += zc;
        teaser += mc;
    }
    if (error_out) *error_out = error;
    if (teaser_out) *teaser_out = teaser;
    return error + teaser_rate * teaser;
}

}
