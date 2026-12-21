// Developer tools: perft, packed-encoding dump (for Python parity checks).
#include <cstdio>
#include <cstring>
#include <iostream>
#include <algorithm>
#include <chrono>
#include "encoding.h"

using namespace cn;

int main(int argc, char** argv) {
    init_tables(); init_encoding();
    std::string cmd = argc > 1 ? argv[1] : "";
    if (cmd == "perft") {   // perft <depth> <fen...>
        int d = atoi(argv[2]);
        std::string fen;
        for (int i = 3; i < argc; i++) fen += std::string(i > 3 ? " " : "") + argv[i];
        Position p;
        if (!p.set_fen(fen)) { puts("bad fen"); return 1; }
        auto t0 = std::chrono::steady_clock::now();
        U64 n = perft(p, d);
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("%llu  (%.2fs, %.1f Mnps)\n", (unsigned long long)n, s, n / s / 1e6);
        return 0;
    }
    if (cmd == "dump") {    // reads FENs from stdin; per FEN: bitboards, meta, key-free list of "uci:index" sorted
        std::string line;
        while (std::getline(std::cin, line)) {
            Position p;
            if (!p.set_fen(line)) { puts("BAD"); continue; }
            Packed pk; pack(p, pk);
            printf("%s|", p.fen().c_str());
            for (int i = 0; i < 12; i++) printf("%llx,", (unsigned long long)pk.bb[i]);
            printf("%d,%d,%d|", pk.castle, pk.epfile, pk.hm);
            Move mv[MAX_MOVES];
            int n = p.gen_legal(mv);
            std::vector<std::string> v;
            for (int i = 0; i < n; i++) v.push_back(move_to_uci(mv[i]) + ":" + std::to_string(move_index(mv[i], p.stm)));
            std::sort(v.begin(), v.end());
            for (auto& s : v) printf("%s ", s.c_str());
            printf("|%d|%d\n", p.insufficient_material() ? 1 : 0, p.in_check() ? 1 : 0);
        }
        return 0;
    }
    fprintf(stderr, "usage: tools perft <depth> <fen> | dump < fens\n");
    return 1;
}
