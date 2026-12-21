// PUCT MCTS (port of chessnet/search.py) with a shared tree, virtual loss and several worker threads.
#pragma once
#include <atomic>
#include <chrono>
#include <functional>
#include <mutex>
#include <vector>
#include "nn.h"

namespace cn {

constexpr int8_t PROVEN_NONE = 2;   // node.proven: 1 win, 0 draw, -1 loss (side to move), 2 unknown

struct Node;
struct Edge {
    double W = 0;
    Node* child = nullptr;
    float P = 0;
    int N = 0;
    Move move = 0;
    int8_t est = 0;   // solver, selector's view: 1 proven win, -1 proven loss, 2 draw, 0 unknown
};

struct Node {
    Edge* edges = nullptr;
    int n = 0;
    double wsum = 0;
    int nsum = 0;
    float v0 = 0, visp = 0;
    float term = 0;
    bool is_term = false;
    uint8_t state = 0;       // 0 new, 1 pending evaluation, 2 expanded
    int8_t proven = PROVEN_NONE;
    int pdist = 0;
    int pend_owner = -1, pend_idx = -1;
    ~Node();
};

struct SearchParams {
    double c_puct = 0.8, c_puct_base = 19652, fpu_reduction = 0.3, policy_temperature = 1.8;
    bool solver = true;
    int batch = 4;            // leaves per network call and thread (time-limited searches)
    int batch_cap = 64;       // fixed-node searches: min(batch_cap, ceil(nodes / min_rounds))
    int min_rounds = 128;
    int threads = 1;
    size_t max_nodes = 3000000;   // expanded nodes in the tree before the search stops
};

struct Limits {
    int64_t nodes = -1;        // simulations to run in this search (-1 = unlimited)
    double soft_ms = -1;       // target thinking time (<0: none)
    double hard_ms = -1;       // never exceed
    bool infinite = false;
};

struct SearchResult {
    Move best = NO_MOVE;
    double q = 0;
    int mate = 0;              // non-zero: proven mate in |mate| moves (negative: being mated)
    int64_t nodes = 0;
    double ms = 0;
    std::vector<Move> pv;
    int depth = 0;
};

class Searcher {
public:
    Searcher(Net* net, NNCache* cache) : net(net), cache(cache) {}
    ~Searcher();
    SearchParams params;

    void reset();                    // drop the tree
    bool advance(Move m, U64 new_root_key);   // re-root on the child reached by m (false -> tree dropped)
    bool has_tree() const { return root != nullptr; }
    std::vector<std::pair<Move, int>> root_visits() const;   // (move, visits) for visited root edges
    // Run a search. hist = zobrist keys of all game positions up to and including root_pos.
    SearchResult search(const Position& root_pos, const std::vector<U64>& hist, const Limits& lim,
                        std::atomic<bool>& stop, const std::function<void(const SearchResult&)>& info);

    struct Leaf;
    struct PathEnt { Node* node; int i; };
    typedef std::vector<PathEnt> Path;

    // statistics
    std::atomic<int64_t> net_positions{0}, net_calls{0}, cache_hits{0}, collisions{0};

private:
    Net* net;
    NNCache* cache;
    Node* root = nullptr;
    U64 root_key = 0;
    int root_hm = 0;
    std::mutex mtx;
    std::atomic<size_t> expanded{0};

    // shared per-search state
    Position rpos;
    std::vector<U64> rhist;
    int64_t started = 0, target = -1;
    int cur_batch = 1;
    std::atomic<bool> done{false};
    std::atomic<int> active{0};
public:
    std::string error;   // set when a worker thread failed (e.g. network error)
private:

    int select(const Node* nd) const;
    void backup(const Path& path, double v);
    void prove(const Path& path);
    void expand(Node* nd, const Move* moves, const float* pri, int n, float v);
    void undo_vl(const Path& path);
    void worker(int id);
    void worker_body(int id);
    SearchResult result_locked(int64_t nodes, double ms) const;
    int best_index(const Node* r) const;
    Position root_position_copy() const { return rpos; }
};

}  // namespace cn
