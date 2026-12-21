// Exact port of chessnet/encoding.py: 19 input planes (side-to-move perspective, vertical mirror for black)
// and the 8x8x73 = 4672 policy index.
#pragma once
#include "position.h"

namespace cn {

constexpr int NUM_PLANES = 19;
constexpr int POLICY_SIZE = 4672;
constexpr int PLANE_FLOATS = NUM_PLANES * 64;

struct Packed {
    U64 bb[12];       // own P,N,B,R,Q,K then opponent, side-to-move perspective
    uint8_t castle;   // bit0 own K-side, bit1 own Q-side, bit2 opp K-side, bit3 opp Q-side
    uint8_t epfile;   // 0..7 or 8
    uint8_t hm;       // min(halfmove, 255)
};

void init_encoding();
void pack(const Position& p, Packed& out);
void planes_from_packed(const Packed& pk, float* out);   // float[19*64], [plane][rank][file]
int move_index(Move m, int stm);                          // policy index of a legal move

}  // namespace cn
