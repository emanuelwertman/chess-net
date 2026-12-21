// Bitboard chess position + legal move generator (written from scratch; no third-party chess code).
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

namespace cn {

typedef uint64_t U64;
enum Color { WHITE = 0, BLACK = 1 };
enum PieceType { PAWN = 0, KNIGHT = 1, BISHOP = 2, ROOK = 3, QUEEN = 4, KING = 5, NO_PT = 6 };
// Piece code = color*6 + type, 12 = empty.
constexpr int EMPTY = 12;
// Castling right bits.
enum { WK = 1, WQ = 2, BK = 4, BQ = 8 };

// Move: from | to<<6 | promo<<12, promo = 0 none, otherwise PieceType (KNIGHT..QUEEN).
typedef uint16_t Move;
constexpr Move NO_MOVE = 0;
inline int mfrom(Move m) { return m & 63; }
inline int mto(Move m) { return (m >> 6) & 63; }
inline int mpromo(Move m) { return m >> 12; }
inline Move make_move(int f, int t, int promo = 0) { return (Move)(f | (t << 6) | (promo << 12)); }

constexpr int MAX_MOVES = 256;

struct Position {
    U64 pieces[2][6];
    U64 occ[2];
    U64 all;
    uint8_t board[64];
    int stm;          // Color
    int castling;     // WK|WQ|BK|BQ
    int ep;           // en-passant target square or -1 (set after every double push)
    int hm;           // halfmove clock
    int fullmove;
    U64 key;          // zobrist; ep only when a legal en-passant capture exists

    void clear();
    bool set_fen(const std::string& fen);
    std::string fen() const;
    void set_startpos();

    int piece_at(int sq) const { return board[sq]; }
    U64 attackers_to(int sq, U64 occupancy) const;       // all pieces (both colors) attacking sq
    bool attacked_by(int sq, int by, U64 occupancy) const;
    bool in_check() const;
    int king_sq(int c) const;

    // Make a (legal) move. Updates key incrementally.
    void make(Move m);
    int gen_legal(Move* out) const;
    int gen_pseudo(Move* out) const;
    bool is_legal_move(Move m) const;  // via generation
    bool has_legal_ep() const;          // is the ep square (if any) capturable legally
    bool insufficient_material() const;
    U64 compute_key() const;
    Move parse_uci(const std::string& s) const;  // NO_MOVE if illegal
};

std::string move_to_uci(Move m);
void init_tables();
U64 perft(const Position& p, int depth);

#if defined(_MSC_VER) && !defined(__clang__)
inline int popcount(U64 b) { return (int)__popcnt64(b); }
inline int lsb(U64 b) { unsigned long i; _BitScanForward64(&i, b); return (int)i; }
inline int msb64(U64 b) { unsigned long i; _BitScanReverse64(&i, b); return (int)i; }
inline U64 bswap64(U64 b) { return _byteswap_uint64(b); }
#else
inline int popcount(U64 b) { return __builtin_popcountll(b); }
inline int lsb(U64 b) { return __builtin_ctzll(b); }
inline int msb64(U64 b) { return 63 - __builtin_clzll(b); }
inline U64 bswap64(U64 b) { return __builtin_bswap64(b); }
#endif
inline int pop_lsb(U64& b) { int s = lsb(b); b &= b - 1; return s; }

}  // namespace cn
