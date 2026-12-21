#include "encoding.h"

#include <cstring>

namespace cn {

static int16_t MOVE_TABLE[64 * 64 * 4];
static bool ready = false;

void init_encoding() {
    if (ready) return;
    ready = true;
    init_tables();
    for (auto& v : MOVE_TABLE) v = -1;
    static const int QD[8][2] = {{0, 1}, {1, 1}, {1, 0}, {1, -1}, {0, -1}, {-1, -1}, {-1, 0}, {-1, 1}};
    static const int ND[8][2] = {{1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}};
    for (int plane = 0; plane < 73; plane++) {
        int dx, dy, promo = 0;
        if (plane < 56) {
            int d = plane / 7, k = plane % 7;
            dx = QD[d][0] * (k + 1); dy = QD[d][1] * (k + 1);
        } else if (plane < 64) {
            dx = ND[plane - 56][0]; dy = ND[plane - 56][1];
        } else {
            int pi = (plane - 64) / 3, dxi = (plane - 64) % 3;
            dx = dxi - 1; dy = 1; promo = pi + 1;
        }
        for (int frm = 0; frm < 64; frm++) {
            int fx = frm & 7, fy = frm >> 3;
            int tx = fx + dx, ty = fy + dy;
            if (tx >= 0 && tx < 8 && ty >= 0 && ty < 8) {
                int to = ty * 8 + tx;
                MOVE_TABLE[(frm * 64 + to) * 4 + promo] = (int16_t)plane;
            }
        }
    }
}

static inline U64 flipv(U64 b) { return bswap64(b); }

void pack(const Position& p, Packed& o) {
    int us = p.stm, them = us ^ 1;
    for (int t = 0; t < 6; t++) {
        U64 a = p.pieces[us][t], b = p.pieces[them][t];
        if (us == BLACK) { a = flipv(a); b = flipv(b); }
        o.bb[t] = a;
        o.bb[6 + t] = b;
    }
    int c = p.castling;
    if (us == WHITE)
        o.castle = ((c & WK) ? 1 : 0) | ((c & WQ) ? 2 : 0) | ((c & BK) ? 4 : 0) | ((c & BQ) ? 8 : 0);
    else
        o.castle = ((c & BK) ? 1 : 0) | ((c & BQ) ? 2 : 0) | ((c & WK) ? 4 : 0) | ((c & WQ) ? 8 : 0);
    o.epfile = (p.ep >= 0 && p.has_legal_ep()) ? (uint8_t)(p.ep & 7) : 8;
    o.hm = (uint8_t)(p.hm > 255 ? 255 : p.hm);
}

void planes_from_packed(const Packed& pk, float* out) {
    memset(out, 0, sizeof(float) * PLANE_FLOATS);
    for (int pl = 0; pl < 12; pl++) {
        U64 b = pk.bb[pl];
        float* o = out + pl * 64;
        while (b) o[pop_lsb(b)] = 1.0f;
    }
    for (int i = 0; i < 4; i++)
        if (pk.castle >> i & 1) for (int s = 0; s < 64; s++) out[(12 + i) * 64 + s] = 1.0f;
    if (pk.epfile < 8) out[16 * 64 + 5 * 8 + pk.epfile] = 1.0f;
    float h = (float)pk.hm / 100.0f;
    for (int s = 0; s < 64; s++) { out[17 * 64 + s] = h; out[18 * 64 + s] = 1.0f; }
}

int move_index(Move m, int stm) {
    int x = stm == BLACK ? 56 : 0;
    int f = mfrom(m) ^ x, t = mto(m) ^ x;
    int pr = mpromo(m);
    int code = (pr == KNIGHT || pr == BISHOP || pr == ROOK) ? pr : 0;
    int plane = MOVE_TABLE[(f * 64 + t) * 4 + code];
    return plane < 0 ? -1 : plane * 64 + f;
}

}  // namespace cn
