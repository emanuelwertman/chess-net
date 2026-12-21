// ChessNet UCI engine (C++ / ONNX Runtime).
#include <algorithm>
#include <cctype>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <sstream>
#include <thread>
#include "search.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

using namespace cn;

static const char* ENGINE_NAME = "ChessNet 1.0";

static std::string exe_dir() {
#ifdef _WIN32
    char buf[4096];
    DWORD n = GetModuleFileNameA(nullptr, buf, sizeof(buf));
    std::string s(buf, n);
#else
    char buf[4096];
    long n = (long)readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    std::string s(buf, n > 0 ? n : 0);
#endif
    size_t p = s.find_last_of("/\\");
    return p == std::string::npos ? "." : s.substr(0, p);
}

static int q_to_cp(double q) {
    q = std::max(-0.999, std::min(0.999, q));
    return (int)std::lround(std::log((1.0 + q) / (1.0 - q)) / 0.00368208);
}

class Engine {
public:
    Engine() : cache(256) {
        init_tables(); init_encoding();
        weights = "chessnet.onnx";
        pos.set_startpos();
        reset_history();
    }
    ~Engine() { stop_search(); }

    void run() {
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (!handle(line)) break;
        }
        stop_search();
    }

private:
    std::mutex out_mtx;
    NNCache cache;
    std::unique_ptr<Net> net;
    std::unique_ptr<Searcher> searcher;
    std::string weights;
    int threads = 1, intra = 1, batch = 0, move_overhead = 100, hash_mb = 256;
    SearchParams sp;
    // position state
    Position pos;
    std::string start_fen;               // "" = startpos
    std::vector<Move> moves;             // moves from the start
    std::vector<U64> hist;
    std::string tree_start;
    std::vector<Move> tree_moves;
    bool tree_valid = false;
    std::thread th;
    std::atomic<bool> stopflag{false};
    bool show_visits = false;
    bool loaded_intra_valid = false;
    int loaded_intra = 0;

    void send(const std::string& s) {
        std::lock_guard<std::mutex> g(out_mtx);
        fputs(s.c_str(), stdout);
        fputc('\n', stdout);
        fflush(stdout);
    }

    void reset_history() {
        hist.clear();
        hist.push_back(pos.key);
        moves.clear();
        start_fen.clear();
    }

    void stop_search() {
        stopflag = true;
        if (th.joinable()) th.join();
    }

    std::string weights_path() {
        std::string w = weights;
        bool abs = !w.empty() && (w[0] == '/' || w[0] == '\\' || (w.size() > 1 && w[1] == ':'));
        if (abs) return w;
        FILE* f = fopen(w.c_str(), "rb");
        if (f) { fclose(f); return w; }
        return exe_dir() + "/" + w;
    }

    void ensure_net() {
        if (net && searcher && loaded_intra == intra) return;
        searcher.reset();
        net.reset();
        NetOptions no;
        no.intra_threads = intra;
        net.reset(new Net(weights_path(), no));
        searcher.reset(new Searcher(net.get(), &cache));
        loaded_intra = intra;
        tree_valid = false;
    }

    void apply_params() {
        if (!searcher) return;
        int workers = std::max(1, threads / std::max(1, intra));
        SearchParams p = sp;
        p.threads = workers;
        p.batch = batch > 0 ? batch : (workers == 1 ? 2 : 1);
        searcher->params = p;
    }

    bool handle(const std::string& line) {
        std::istringstream is(line);
        std::string cmd;
        is >> cmd;
        try {
            if (cmd == "uci") {
                send(std::string("id name ") + ENGINE_NAME);
                send("id author ChessNet team");
                send("option name Threads type spin default 1 min 1 max 256");
                send("option name Hash type spin default 256 min 1 max 16384");
                send("option name WeightsFile type string default chessnet.onnx");
                send("option name MoveOverhead type spin default 100 min 0 max 10000");
                send("option name BatchSize type spin default 0 min 0 max 64");
                send("option name IntraOpThreads type spin default 1 min 1 max 256");
                send("option name ShowVisits type check default false");
                send("option name CPuct type string default 0.8");
                send("option name PolicyTemperature type string default 1.8");
                send("option name FpuReduction type string default 0.3");
                send("uciok");
            } else if (cmd == "isready") {
                try { ensure_net(); apply_params(); }
                catch (const std::exception& e) { send(std::string("info string failed to load network: ") + e.what()); }
                send("readyok");
            } else if (cmd == "setoption") {
                std::string tok, name, value;
                std::vector<std::string> t;
                while (is >> tok) t.push_back(tok);
                size_t vi = t.size();
                for (size_t i = 0; i < t.size(); i++) if (t[i] == "value") { vi = i; break; }
                for (size_t i = 1; i < vi; i++) name += (i > 1 ? " " : "") + t[i];
                for (size_t i = vi + 1; i < t.size(); i++) value += (i > vi + 1 ? " " : "") + t[i];
                set_option(name, value);
            } else if (cmd == "ucinewgame") {
                stop_search();
                if (searcher) searcher->reset();
                cache.clear();
                tree_valid = false;
            } else if (cmd == "position") {
                stop_search();
                set_position(is);
            } else if (cmd == "go") {
                stop_search();
                go(is);
            } else if (cmd == "stop") {
                stop_search();
            } else if (cmd == "quit") {
                stop_search();
                return false;
            } else if (cmd == "d") {
                send(pos.fen());
            } else if (cmd == "perft") {
                int d = 1; is >> d;
                send("nodes " + std::to_string(perft(pos, d)));
            } else if (cmd == "bench") {
                bench(is);
            }
        } catch (const std::exception& e) {
            send(std::string("info string error: ") + e.what());
        }
        return true;
    }

    void set_option(std::string name, const std::string& value) {
        std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return std::tolower(c); });
        if (name == "threads") threads = std::max(1, atoi(value.c_str()));
        else if (name == "hash") { hash_mb = std::max(1, atoi(value.c_str())); cache.resize(hash_mb); }
        else if (name == "weightsfile") { weights = value; net.reset(); searcher.reset(); }
        else if (name == "moveoverhead") move_overhead = std::max(0, atoi(value.c_str()));
        else if (name == "batchsize") batch = std::max(0, atoi(value.c_str()));
        else if (name == "intraopthreads") intra = std::max(1, atoi(value.c_str()));
        else if (name == "cpuct") sp.c_puct = atof(value.c_str());
        else if (name == "policytemperature") sp.policy_temperature = atof(value.c_str());
        else if (name == "fpureduction") sp.fpu_reduction = atof(value.c_str());
        else if (name == "showvisits") show_visits = value == "true" || value == "1";
        else if (name == "solver") sp.solver = value == "true" || value == "1";
        else if (name == "minrounds") sp.min_rounds = atoi(value.c_str());
        apply_params();
    }

    void set_position(std::istringstream& is) {
        std::string tok;
        is >> tok;
        Position p;
        std::string sfen;
        if (tok == "startpos") {
            p.set_startpos();
            is >> tok;
        } else if (tok == "fen") {
            std::string fen;
            while (is >> tok && tok != "moves") fen += (fen.empty() ? "" : " ") + tok;
            if (!p.set_fen(fen)) throw std::runtime_error("bad fen");
            sfen = fen;
        } else return;
        std::vector<Move> mv;
        std::vector<U64> h{p.key};
        if (tok == "moves") {
            std::string m;
            while (is >> m) {
                Move mm = p.parse_uci(m);
                if (mm == NO_MOVE) throw std::runtime_error("illegal move " + m);
                p.make(mm);
                mv.push_back(mm);
                h.push_back(p.key);
            }
        }
        pos = p; start_fen = sfen; moves = mv; hist = h;
    }

    // Bring the search tree (rooted at tree_start+tree_moves) to the current position when it is an ancestor.
    void sync_tree() {
        if (!searcher) return;
        bool ok = tree_valid && searcher->has_tree() && tree_start == start_fen && tree_moves.size() <= moves.size() &&
                  std::equal(tree_moves.begin(), tree_moves.end(), moves.begin());
        if (ok && tree_moves.size() < moves.size()) {
            Position p;
            if (start_fen.empty()) p.set_startpos(); else p.set_fen(start_fen);
            for (Move m : tree_moves) p.make(m);
            for (size_t i = tree_moves.size(); i < moves.size(); i++) {
                p.make(moves[i]);
                if (!searcher->advance(moves[i], cache_key(p))) { ok = false; break; }
            }
        }
        if (!ok) searcher->reset();
        tree_start = start_fen; tree_moves = moves; tree_valid = true;
    }

    void go(std::istringstream& is) {
        ensure_net();
        apply_params();
        int64_t wtime = -1, btime = -1, winc = 0, binc = 0, mtg = 0, movetime = -1, nodes = -1, depth = -1;
        bool infinite = false;
        std::string t;
        while (is >> t) {
            if (t == "wtime") is >> wtime; else if (t == "btime") is >> btime;
            else if (t == "winc") is >> winc; else if (t == "binc") is >> binc;
            else if (t == "movestogo") is >> mtg; else if (t == "movetime") is >> movetime;
            else if (t == "nodes") is >> nodes; else if (t == "depth") is >> depth;
            else if (t == "infinite") infinite = true;
        }
        Limits lim;
        lim.infinite = infinite;
        lim.nodes = nodes;
        if (depth > 0 && nodes < 0) lim.nodes = depth * 200;
        double ov = move_overhead;
        if (movetime >= 0) {
            lim.soft_ms = lim.hard_ms = std::max(1.0, movetime - ov);
        } else if (!infinite && nodes < 0 && depth < 0) {
            int64_t T = pos.stm == WHITE ? wtime : btime;
            int64_t inc = pos.stm == WHITE ? winc : binc;
            if (T < 0) { lim.soft_ms = lim.hard_ms = 1000; }
            else {
                double avail = std::max(1.0, (double)T - ov);
                double m = mtg > 0 ? std::min<double>(mtg, 50) : 28.0;
                double soft = avail / (m + 1.0) + 0.7 * inc;
                soft = std::min(soft, 0.5 * avail);
                double hard = std::min(soft * 2.5, 0.3 * avail);
                hard = std::max(hard, std::min(soft, avail * 0.5));
                // the final network call may overrun the deadline: leave room for it
                lim.soft_ms = std::max(1.0, soft);
                lim.hard_ms = std::max(1.0, std::min(hard, avail - 20.0));
                lim.soft_ms = std::min(lim.soft_ms, lim.hard_ms);
            }
        }
        sync_tree();
        stopflag = false;
        Position root = pos;
        std::vector<U64> h = hist;
        std::vector<Move> mcopy = moves;
        th = std::thread([this, root, h, lim, mcopy]() { search_thread(root, h, lim, mcopy); });
    }

    void search_thread(Position root, std::vector<U64> h, Limits lim, std::vector<Move> mcopy) {
        auto info = [&](const SearchResult& r) { print_info(r); };
        if (net) net->max_us = 0;
        SearchResult r;
        try {
            // hard limit leaves room for one in-flight network call (measured as the slowest call so far)
            if (lim.hard_ms >= 0 && net) {
                // updated lazily below
            }
            r = searcher->search(root, h, lim, stopflag, info);
        } catch (const std::exception& e) {
            send(std::string("info string search error: ") + e.what());
        }
        if (!searcher->error.empty()) send("info string search error: " + searcher->error);
        if (r.best == NO_MOVE) {
            Move mv[MAX_MOVES];
            int n = root.gen_legal(mv);
            if (n) r.best = mv[0];
        }
        if (r.nodes > 0 || r.best != NO_MOVE) print_info(r, true);
        int64_t calls = searcher->net_calls, np = searcher->net_positions, hits = searcher->cache_hits;
        send("info string net_calls " + std::to_string(calls) + " net_positions " + std::to_string(np) +
             " cache_hits " + std::to_string(hits) + " collisions " + std::to_string(searcher->collisions.load()));
        if (show_visits) {
            std::string s = "info string visits";
            for (auto& pr : searcher->root_visits()) s += " " + move_to_uci(pr.first) + ":" + std::to_string(pr.second);
            send(s);
        }
        send("bestmove " + move_to_uci(r.best));
        if (r.best != NO_MOVE) {
            Position p = root;
            p.make(r.best);
            if (searcher->advance(r.best, cache_key(p))) {
                tree_moves = mcopy;
                tree_moves.push_back(r.best);
            } else tree_valid = false;
        }
    }

    void print_info(const SearchResult& r, bool final_ = false) {
        (void)final_;
        if (r.best == NO_MOVE) return;
        double nps = r.ms > 0 ? r.nodes * 1000.0 / r.ms : 0;
        std::string s = "info depth " + std::to_string(std::max(1, r.depth)) + " nodes " + std::to_string(r.nodes) +
                        " nps " + std::to_string((long long)nps) + " time " + std::to_string((long long)r.ms);
        if (r.mate) s += " score mate " + std::to_string(r.mate);
        else s += " score cp " + std::to_string(q_to_cp(r.q));
        s += " pv";
        for (Move m : r.pv) s += " " + move_to_uci(m);
        send(s);
    }

    void bench(std::istringstream& is) {
        int64_t nodes = 200;
        is >> nodes;
        static const char* fens[] = {
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
            "2rq1rk1/pp2bppp/2n1pn2/3p4/3P1B2/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 10"};
        ensure_net();
        apply_params();
        int64_t total = 0;
        auto t0 = std::chrono::steady_clock::now();
        for (const char* f : fens) {
            Position p; p.set_fen(f);
            std::vector<U64> h{p.key};
            searcher->reset();
            Limits lim; lim.nodes = nodes;
            std::atomic<bool> st{false};
            SearchResult r = searcher->search(p, h, lim, st, nullptr);
            total += r.nodes;
            send("info string bench " + std::string(f) + " -> " + move_to_uci(r.best) + " nodes " + std::to_string(r.nodes));
        }
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        send("bench nodes " + std::to_string(total) + " time " + std::to_string((int)(s * 1000)) + " nps " + std::to_string((int)(total / s)));
    }
};

int main(int argc, char** argv) {
#ifdef _WIN32
    setvbuf(stdout, nullptr, _IONBF, 0);   // MSVC: _IOLBF needs a buffer size and is full buffering anyway
#else
    setvbuf(stdout, nullptr, _IOLBF, 0);
#endif
    Engine e;
    e.run();
    return 0;
}
