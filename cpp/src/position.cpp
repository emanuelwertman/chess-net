#include "position.h"

#include <cctype>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace cn {

static U64 knight_att[64], king_att[64], pawn_att[2][64], ray[8][64];
static U64 zob_piece[12][64], zob_castle[16], zob_ep[8], zob_side;
static uint8_t castle_mask[64];
static bool tables_ready = false;

static inline U64 bit(int s) { return 1ULL << s; }
static inline int msb(U64 b) { return msb64(b); }

static const int DR[8] = {1, 1, 0, -1, -1, -1, 0, 1};   // rank delta: N NE E SE S SW W NW
static const int DF[8] = {0, 1, 1, 1, 0, -1, -1, -1};

static inline U64 ray_att(int dir, int sq, U64 occ) {
    U64 a = ray[dir][sq];
    U64 b = a & occ;
    if (b) {
        int s2 = (dir <= 2 || dir == 7) ? lsb(b) : msb(b);
        a ^= ray[dir][s2];
    }
    return a;
}
static inline U64 bishop_att(int sq, U64 occ) {
    return ray_att(1, sq, occ) | ray_att(3, sq, occ) | ray_att(5, sq, occ) | ray_att(7, sq, occ);
}
static inline U64 rook_att(int sq, U64 occ) {
    return ray_att(0, sq, occ) | ray_att(2, sq, occ) | ray_att(4, sq, occ) | ray_att(6, sq, occ);
}

void init_tables() {
    if (tables_ready) return;
    tables_ready = true;
    for (int s = 0; s < 64; s++) {
        int r = s >> 3, f = s & 7;
        for (int d = 0; d < 8; d++) {
            U64 b = 0;
            int rr = r + DR[d], ff = f + DF[d];
            while (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) {
                b |= bit(rr * 8 + ff);
                rr += DR[d]; ff += DF[d];
            }
            ray[d][s] = b;
            // king
            int kr = r + DR[d], kf = f + DF[d];
            if (kr >= 0 && kr < 8 && kf >= 0 && kf < 8) king_att[s] |= bit(kr * 8 + kf);
        }
        static const int KN[8][2] = {{1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}};
        for (auto& k : KN) {
            int rr = r + k[0], ff = f + k[1];
            if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) knight_att[s] |= bit(rr * 8 + ff);
        }
        for (int df = -1; df <= 1; df += 2) {
            if (f + df >= 0 && f + df < 8) {
                if (r < 7) pawn_att[WHITE][s] |= bit((r + 1) * 8 + f + df);
                if (r > 0) pawn_att[BLACK][s] |= bit((r - 1) * 8 + f + df);
            }
        }
    }
    U64 x = 0x9E3779B97F4A7C15ULL;
    auto rnd = [&]() { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x * 0x2545F4914F6CDD1DULL; };
    for (auto& a : zob_piece) for (auto& v : a) v = rnd();
    for (auto& v : zob_castle) v = rnd();
    for (auto& v : zob_ep) v = rnd();
    zob_side = rnd();
    for (int s = 0; s < 64; s++) castle_mask[s] = 15;
    castle_mask[0] = 15 & ~WQ; castle_mask[7] = 15 & ~WK; castle_mask[4] = 15 & ~(WK | WQ);
    castle_mask[56] = 15 & ~BQ; castle_mask[63] = 15 & ~BK; castle_mask[60] = 15 & ~(BK | BQ);
}

void Position::clear() {
    memset(this, 0, sizeof(*this));
    memset(board, EMPTY, sizeof(board));
    ep = -1; fullmove = 1;
}

int Position::king_sq(int c) const { return lsb(pieces[c][KING]); }

U64 Position::attackers_to(int sq, U64 o) const {
    return (pawn_att[BLACK][sq] & pieces[WHITE][PAWN]) | (pawn_att[WHITE][sq] & pieces[BLACK][PAWN]) |
           (knight_att[sq] & (pieces[WHITE][KNIGHT] | pieces[BLACK][KNIGHT])) |
           (king_att[sq] & (pieces[WHITE][KING] | pieces[BLACK][KING])) |
           (bishop_att(sq, o) & (pieces[WHITE][BISHOP] | pieces[BLACK][BISHOP] | pieces[WHITE][QUEEN] | pieces[BLACK][QUEEN])) |
           (rook_att(sq, o) & (pieces[WHITE][ROOK] | pieces[BLACK][ROOK] | pieces[WHITE][QUEEN] | pieces[BLACK][QUEEN]));
}

bool Position::attacked_by(int sq, int by, U64 o) const {
    if (pawn_att[by ^ 1][sq] & pieces[by][PAWN]) return true;
    if (knight_att[sq] & pieces[by][KNIGHT]) return true;
    if (king_att[sq] & pieces[by][KING]) return true;
    if (bishop_att(sq, o) & (pieces[by][BISHOP] | pieces[by][QUEEN])) return true;
    if (rook_att(sq, o) & (pieces[by][ROOK] | pieces[by][QUEEN])) return true;
    return false;
}

bool Position::in_check() const { return attacked_by(king_sq(stm), stm ^ 1, all); }

U64 Position::compute_key() const {
    U64 k = 0;
    for (int s = 0; s < 64; s++) if (board[s] != EMPTY) k ^= zob_piece[board[s]][s];
    k ^= zob_castle[castling];
    if (stm == BLACK) k ^= zob_side;
    if (ep >= 0 && has_legal_ep()) k ^= zob_ep[ep & 7];
    return k;
}

// Is a pseudo-legal move legal (own king not left in check)?  Handles ep; castling path handled by the generator.
static inline bool legal_after(const Position& p, Move m) {
    int us = p.stm, them = us ^ 1;
    int f = mfrom(m), t = mto(m);
    int pt = p.board[f] - 6 * us;
    U64 o = (p.all ^ bit(f)) | bit(t);
    if (pt == KING) {
        return !p.attacked_by(t, them, o);
    }
    U64 cap = bit(t) & p.occ[them];
    if (pt == PAWN && t == p.ep && !(p.all & bit(t))) {
        int cs = t + (us == WHITE ? -8 : 8);
        cap = bit(cs);
        o &= ~cap;
    }
    int ks = lsb(p.pieces[us][KING]);
    U64 nc = ~cap;
    if (pawn_att[us][ks] & p.pieces[them][PAWN] & nc) return false;
    if (knight_att[ks] & p.pieces[them][KNIGHT] & nc) return false;
    if (bishop_att(ks, o) & (p.pieces[them][BISHOP] | p.pieces[them][QUEEN]) & nc) return false;
    if (rook_att(ks, o) & (p.pieces[them][ROOK] | p.pieces[them][QUEEN]) & nc) return false;
    return true;
}

bool Position::has_legal_ep() const {
    if (ep < 0) return false;
    int us = stm, them = us ^ 1;
    U64 cands = pawn_att[them][ep] & pieces[us][PAWN];
    while (cands) {
        int f = pop_lsb(cands);
        if (legal_after(*this, make_move(f, ep))) return true;
    }
    return false;
}

int Position::gen_pseudo(Move* out) const {
    int n = 0;
    int us = stm, them = us ^ 1;
    U64 own = occ[us], opp = occ[them];
    U64 empty = ~all;
    // pawns
    U64 pw = pieces[us][PAWN];
    int up = us == WHITE ? 8 : -8;
    int promo_rank = us == WHITE ? 6 : 1;   // rank from which a push promotes
    int start_rank = us == WHITE ? 1 : 6;
    while (pw) {
        int f = pop_lsb(pw);
        int r = f >> 3;
        int t = f + up;
        if (!(all & bit(t))) {
            if (r == promo_rank) {
                for (int pr = QUEEN; pr >= KNIGHT; pr--) out[n++] = make_move(f, t, pr);
            } else {
                out[n++] = make_move(f, t);
                if (r == start_rank && !(all & bit(t + up))) out[n++] = make_move(f, t + up);
            }
        }
        U64 caps = pawn_att[us][f] & opp;
        while (caps) {
            int c = pop_lsb(caps);
            if (r == promo_rank) {
                for (int pr = QUEEN; pr >= KNIGHT; pr--) out[n++] = make_move(f, c, pr);
            } else out[n++] = make_move(f, c);
        }
        if (ep >= 0 && (pawn_att[us][f] & bit(ep))) out[n++] = make_move(f, ep);
    }
    U64 b = pieces[us][KNIGHT];
    while (b) {
        int f = pop_lsb(b);
        U64 t = knight_att[f] & ~own;
        while (t) out[n++] = make_move(f, pop_lsb(t));
    }
    b = pieces[us][BISHOP];
    while (b) {
        int f = pop_lsb(b);
        U64 t = bishop_att(f, all) & ~own;
        while (t) out[n++] = make_move(f, pop_lsb(t));
    }
    b = pieces[us][ROOK];
    while (b) {
        int f = pop_lsb(b);
        U64 t = rook_att(f, all) & ~own;
        while (t) out[n++] = make_move(f, pop_lsb(t));
    }
    b = pieces[us][QUEEN];
    while (b) {
        int f = pop_lsb(b);
        U64 t = (bishop_att(f, all) | rook_att(f, all)) & ~own;
        while (t) out[n++] = make_move(f, pop_lsb(t));
    }
    {
        int f = lsb(pieces[us][KING]);
        U64 t = king_att[f] & ~own;
        while (t) out[n++] = make_move(f, pop_lsb(t));
        if (us == WHITE) {
            if ((castling & WK) && !(all & (bit(5) | bit(6))) && f == 4 &&
                !attacked_by(4, them, all) && !attacked_by(5, them, all) && !attacked_by(6, them, all))
                out[n++] = make_move(4, 6);
            if ((castling & WQ) && !(all & (bit(1) | bit(2) | bit(3))) && f == 4 &&
                !attacked_by(4, them, all) && !attacked_by(3, them, all) && !attacked_by(2, them, all))
                out[n++] = make_move(4, 2);
        } else {
            if ((castling & BK) && !(all & (bit(61) | bit(62))) && f == 60 &&
                !attacked_by(60, them, all) && !attacked_by(61, them, all) && !attacked_by(62, them, all))
                out[n++] = make_move(60, 62);
            if ((castling & BQ) && !(all & (bit(57) | bit(58) | bit(59))) && f == 60 &&
                !attacked_by(60, them, all) && !attacked_by(59, them, all) && !attacked_by(58, them, all))
                out[n++] = make_move(60, 58);
        }
    }
    (void)empty;
    return n;
}

int Position::gen_legal(Move* out) const {
    Move tmp[MAX_MOVES];
    int n = gen_pseudo(tmp);
    int k = 0;
    for (int i = 0; i < n; i++)
        if (legal_after(*this, tmp[i])) out[k++] = tmp[i];
    return k;
}

bool Position::is_legal_move(Move m) const {
    Move mv[MAX_MOVES];
    int n = gen_legal(mv);
    for (int i = 0; i < n; i++) if (mv[i] == m) return true;
    return false;
}

void Position::make(Move m) {
    int us = stm, them = us ^ 1;
    int f = mfrom(m), t = mto(m), pr = mpromo(m);
    int pc = board[f];
    int pt = pc - 6 * us;
    int cp = board[t];
    U64 k = key;
    if (ep >= 0 && has_legal_ep()) k ^= zob_ep[ep & 7];   // remove old ep contribution
    k ^= zob_castle[castling];

    auto remove_piece = [&](int s) {
        int p = board[s];
        int c = p >= 6;
        pieces[c][p - 6 * c] &= ~bit(s);
        occ[c] &= ~bit(s);
        board[s] = EMPTY;
        k ^= zob_piece[p][s];
    };
    auto put_piece = [&](int p, int s) {
        int c = p >= 6;
        pieces[c][p - 6 * c] |= bit(s);
        occ[c] |= bit(s);
        board[s] = (uint8_t)p;
        k ^= zob_piece[p][s];
    };
    if (cp != EMPTY) remove_piece(t);
    remove_piece(f);
    int placed = pr ? (6 * us + pr) : pc;
    put_piece(placed, t);
    int newep = -1;
    if (pt == PAWN) {
        if (t == ep && cp == EMPTY) remove_piece(t + (us == WHITE ? -8 : 8));
        if (std::abs(t - f) == 16) newep = (f + t) / 2;
    } else if (pt == KING && std::abs(t - f) == 2) {
        if (t > f) { remove_piece(f + 3); put_piece(6 * us + ROOK, f + 1); }
        else       { remove_piece(f - 4); put_piece(6 * us + ROOK, f - 1); }
    }
    castling &= castle_mask[f] & castle_mask[t];
    k ^= zob_castle[castling];
    k ^= zob_side;
    all = occ[0] | occ[1];
    hm = (pt == PAWN || cp != EMPTY) ? 0 : hm + 1;
    if (us == BLACK) fullmove++;
    stm = them;
    ep = newep;
    if (ep >= 0 && has_legal_ep()) k ^= zob_ep[ep & 7];
    key = k;
}

bool Position::insufficient_material() const {
    static const U64 DARK = 0xAA55AA55AA55AA55ULL;
    U64 bishops = pieces[0][BISHOP] | pieces[1][BISHOP];
    U64 knights = pieces[0][KNIGHT] | pieces[1][KNIGHT];
    U64 pawns = pieces[0][PAWN] | pieces[1][PAWN];
    for (int c = 0; c < 2; c++) {
        if (pieces[c][PAWN] | pieces[c][ROOK] | pieces[c][QUEEN]) return false;
        if (pieces[c][KNIGHT]) {
            bool insuf = popcount(occ[c]) <= 2 &&
                         !(occ[c ^ 1] & ~(pieces[c ^ 1][KING] | pieces[c ^ 1][QUEEN]));
            if (!insuf) return false;
        } else if (pieces[c][BISHOP]) {
            bool same = !(bishops & DARK) || !(bishops & ~DARK);
            if (!(same && !pawns && !knights)) return false;
        }
    }
    return true;
}

void Position::set_startpos() {
    set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
}

bool Position::set_fen(const std::string& fen) {
    init_tables();
    clear();
    std::istringstream ss(fen);
    std::string pl, side, cs, eps;
    if (!(ss >> pl >> side)) return false;
    ss >> cs >> eps;
    int hmv = 0, fmv = 1;
    ss >> hmv >> fmv;
    int r = 7, f = 0;
    static const std::string PC = "PNBRQKpnbrqk";
    for (char ch : pl) {
        if (ch == '/') { r--; f = 0; }
        else if (isdigit((unsigned char)ch)) f += ch - '0';
        else {
            size_t i = PC.find(ch);
            if (i == std::string::npos || r < 0 || f > 7) return false;
            int s = r * 8 + f;
            int c = i >= 6;
            pieces[c][i - 6 * c] |= bit(s);
            occ[c] |= bit(s);
            board[s] = (uint8_t)i;
            f++;
        }
    }
    all = occ[0] | occ[1];
    if (!pieces[0][KING] || !pieces[1][KING]) return false;
    stm = side == "b" ? BLACK : WHITE;
    castling = 0;
    if (cs != "-") for (char ch : cs) {
        if (ch == 'K') castling |= WK; else if (ch == 'Q') castling |= WQ;
        else if (ch == 'k') castling |= BK; else if (ch == 'q') castling |= BQ;
    }
    // sanitize castling rights against piece placement
    if (board[4] != 0 * 6 + KING || board[7] != ROOK) castling &= ~WK;
    if (board[4] != KING || board[0] != ROOK) castling &= ~WQ;
    if (board[60] != 6 + KING || board[63] != 6 + ROOK) castling &= ~BK;
    if (board[60] != 6 + KING || board[56] != 6 + ROOK) castling &= ~BQ;
    ep = -1;
    if (eps.size() == 2 && eps[0] >= 'a' && eps[0] <= 'h') ep = (eps[1] - '1') * 8 + (eps[0] - 'a');
    hm = hmv; fullmove = fmv;
    key = compute_key();
    return true;
}

std::string Position::fen() const {
    static const char* PC = "PNBRQKpnbrqk";
    std::string s;
    for (int r = 7; r >= 0; r--) {
        int e = 0;
        for (int f = 0; f < 8; f++) {
            int p = board[r * 8 + f];
            if (p == EMPTY) e++;
            else { if (e) { s += char('0' + e); e = 0; } s += PC[p]; }
        }
        if (e) s += char('0' + e);
        if (r) s += '/';
    }
    s += stm == WHITE ? " w " : " b ";
    std::string c;
    if (castling & WK) c += 'K'; if (castling & WQ) c += 'Q';
    if (castling & BK) c += 'k'; if (castling & BQ) c += 'q';
    s += c.empty() ? "-" : c;
    s += ' ';
    if (ep >= 0) { s += char('a' + (ep & 7)); s += char('1' + (ep >> 3)); } else s += '-';
    s += " " + std::to_string(hm) + " " + std::to_string(fullmove);
    return s;
}

std::string move_to_uci(Move m) {
    if (m == NO_MOVE) return "0000";
    std::string s;
    s += char('a' + (mfrom(m) & 7)); s += char('1' + (mfrom(m) >> 3));
    s += char('a' + (mto(m) & 7)); s += char('1' + (mto(m) >> 3));
    static const char* PR = " nbrq";
    if (mpromo(m)) s += PR[mpromo(m)];
    return s;
}

Move Position::parse_uci(const std::string& s) const {
    Move mv[MAX_MOVES];
    int n = gen_legal(mv);
    for (int i = 0; i < n; i++) if (move_to_uci(mv[i]) == s) return mv[i];
    return NO_MOVE;
}

U64 perft(const Position& p, int depth) {
    Move mv[MAX_MOVES];
    int n = p.gen_legal(mv);
    if (depth == 1) return n;
    U64 total = 0;
    for (int i = 0; i < n; i++) {
        Position q = p;
        q.make(mv[i]);
        total += perft(q, depth - 1);
    }
    return total;
}

}  // namespace cn
