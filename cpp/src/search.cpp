#include "search.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>

namespace cn {

Node::~Node() {
    if (edges) {
        for (int i = 0; i < n; i++) delete edges[i].child;
        delete[] edges;
    }
}

struct Searcher::Leaf {
    Node* node;
    Position pos;
    std::vector<Path> paths;
    Move moves[MAX_MOVES];
    float pri[MAX_MOVES];
    int n = 0;
    float v = 0, d = 0;
    U64 ckey = 0;
    int row = -1;       // row in the network batch, -1 = cache hit
    int dup = -1;       // index of an earlier leaf with the same key (shares its row)
};

Searcher::~Searcher() { reset(); }

void Searcher::reset() {
    delete root;
    root = nullptr;
    expanded = 0;
}

bool Searcher::advance(Move m, U64 new_root_key) {
    if (!root || root->state != 2) { reset(); return false; }
    for (int i = 0; i < root->n; i++) {
        if (root->edges[i].move == m) {
            Node* c = root->edges[i].child;
            if (!c || c->state != 2) { reset(); return false; }
            root->edges[i].child = nullptr;
            delete root;
            root = c;
            root_key = new_root_key;
            return true;
        }
    }
    reset();
    return false;
}

// ---------------------------------------------------------------------------
int Searcher::select(const Node* nd) const {
    const Edge* E = nd->edges;
    const int n_e = nd->n;
    if (params.solver) {
        for (int i = 0; i < n_e; i++) if (E[i].est == 1) return i;
    }
    double n = nd->nsum;
    double c = params.c_puct + std::log((n + params.c_puct_base + 1.0) / params.c_puct_base);
    double parent_q = (nd->v0 + nd->wsum) / (1.0 + n);
    double fpu_q = parent_q - params.fpu_reduction * std::sqrt((double)nd->visp);
    double sc = c * std::sqrt(n > 1.0 ? n : 1.0);
    int best = -1, best_lose = 0;
    double bs = -1e300;
    bool all_lose = true;
    if (params.solver) for (int i = 0; i < n_e; i++) if (E[i].est != -1) { all_lose = false; break; }
    for (int i = 0; i < n_e; i++) {
        const Edge& e = E[i];
        double q = e.N > 0 ? e.W / e.N : fpu_q;
        double s = q + sc * e.P / (1.0 + e.N);
        if (params.solver && !all_lose && e.est == -1) continue;
        if (s > bs) { bs = s; best = i; }
    }
    (void)best_lose;
    return best < 0 ? 0 : best;
}

void Searcher::backup(const Path& path, double v) {
    double val = -v;
    const bool solver = params.solver;
    for (int j = (int)path.size() - 1; j >= 0; j--) {
        Node* nd = path[j].node;
        Edge& e = nd->edges[path[j].i];
        if (solver) {
            int p = e.child->proven;
            if (p != PROVEN_NONE) val = p ? -(double)p : 0.0;
        }
        double dw = val + 1.0;   // virtual loss 1 is undone, the visit itself was counted at selection
        e.W += dw;
        nd->wsum += dw;
        val = -val;
    }
}

void Searcher::undo_vl(const Path& path) {
    for (int j = (int)path.size() - 1; j >= 0; j--) {
        Node* nd = path[j].node;
        Edge& e = nd->edges[path[j].i];
        e.N -= 1; e.W += 1.0; nd->nsum -= 1; nd->wsum += 1.0;
        if (e.N == 0) nd->visp -= e.P;
    }
}

void Searcher::prove(const Path& path) {
    for (int j = (int)path.size() - 1; j >= 0; j--) {
        Node* nd = path[j].node;
        Edge& e = nd->edges[path[j].i];
        int p = e.child->proven;
        e.est = p == -1 ? 1 : (p == 1 ? -1 : 2);
        if (nd->proven != PROVEN_NONE) return;
        int n_win = 0, n_unk = 0, n_draw = 0;
        int mn_win = 1 << 30, mn_draw = 1 << 30, mx_all = 0;
        for (int k = 0; k < nd->n; k++) {
            const Edge& f = nd->edges[k];
            if (f.est == 1) { n_win++; mn_win = std::min(mn_win, f.child->pdist); }
            else if (f.est == 0) n_unk++;
            else if (f.est == 2) { n_draw++; mn_draw = std::min(mn_draw, f.child->pdist); }
            if (f.child) mx_all = std::max(mx_all, f.child->pdist);
        }
        if (n_win) { nd->proven = 1; nd->pdist = 1 + mn_win; }
        else if (n_unk == 0) {
            if (n_draw) { nd->proven = 0; nd->pdist = 1 + mn_draw; }
            else { nd->proven = -1; nd->pdist = 1 + mx_all; }
        } else return;
    }
}

void Searcher::expand(Node* nd, const Move* moves, const float* pri, int n, float v) {
    nd->edges = new Edge[n];
    nd->n = n;
    for (int i = 0; i < n; i++) { nd->edges[i].move = moves[i]; nd->edges[i].P = pri[i]; }
    nd->v0 = v;
    nd->state = 2;
    nd->pend_owner = -1;
    expanded++;
}

static inline bool is_repetition(const std::vector<U64>& hist, int hm) {
    int sz = (int)hist.size();
    U64 k = hist[sz - 1];
    for (int back = 4; back <= hm && back < sz; back += 2)
        if (hist[sz - 1 - back] == k) return true;
    return false;
}

// ---------------------------------------------------------------------------
namespace {
struct Buffers {
    std::vector<float> planes, policy, value;
    std::vector<int> miss;
};
}

static void softmax_priors(const float* logits_row, const Move* moves, int n, int stm, double temp, float* pri) {
    double mx = -1e300;
    double tmp[MAX_MOVES];
    for (int i = 0; i < n; i++) {
        int idx = move_index(moves[i], stm);
        double l = (idx >= 0 ? logits_row[idx] : -1e9) / temp;
        tmp[i] = l;
        if (l > mx) mx = l;
    }
    double s = 0;
    for (int i = 0; i < n; i++) { tmp[i] = std::exp(tmp[i] - mx); s += tmp[i]; }
    for (int i = 0; i < n; i++) pri[i] = (float)(tmp[i] / s);
}

// Fill priors/values of all leaves (cache lookup, then one network call for the misses).
static void evaluate_leaves(std::vector<Searcher::Leaf*>& leaves, Net* net, NNCache* cache, double temp, Buffers& b,
                            std::atomic<int64_t>& hits, std::atomic<int64_t>& npos, std::atomic<int64_t>& ncalls);

// ---------------------------------------------------------------------------
void Searcher::worker(int id) {
    try {
        worker_body(id);
    } catch (const std::exception& e) {
        error = e.what();
        done = true;
    }
    active--;
}

void Searcher::worker_body(int id) {
    std::vector<Leaf> leaves;
    leaves.reserve(64);
    Buffers buf;
    std::vector<U64> hist;
    while (true) {
        leaves.clear();
        bool collided = false;
        {
            std::lock_guard<std::mutex> g(mtx);
            if (done.load(std::memory_order_relaxed)) break;
            if (target >= 0 && started >= target) break;
            if (params.solver && root->proven != PROVEN_NONE) break;
            if (expanded >= params.max_nodes) break;
            int k = cur_batch;
            if (target >= 0) k = (int)std::min<int64_t>(k, target - started);
            leaves.reserve(k + 1);   // no reallocation while pointers are held
            hist = rhist;
            const size_t base = hist.size();
            for (int s = 0; s < k; s++) {
                Position pos = rpos;
                Node* node = root;
                Path path;
                Node* child = nullptr;
                while (true) {
                    int i = select(node);
                    Edge& e = node->edges[i];
                    if (e.N == 0) node->visp += e.P;
                    e.N += 1; e.W -= 1.0; node->nsum += 1; node->wsum -= 1.0;
                    path.push_back({node, i});
                    pos.make(e.move);
                    hist.push_back(pos.key);
                    child = e.child;
                    if (!child) {
                        child = new Node;
                        e.child = child;
                        Move mv[MAX_MOVES];
                        int nm = pos.gen_legal(mv);
                        if (nm == 0) { child->is_term = true; child->term = pos.in_check() ? -1.0f : 0.0f; }
                        else if (pos.insufficient_material() || pos.hm >= 100) { child->is_term = true; child->term = 0; }
                        else if (pos.hm >= 4 && is_repetition(hist, pos.hm)) { child->is_term = true; child->term = 0; }
                        if (params.solver && child->is_term) {
                            int pr = PROVEN_NONE;
                            if (child->term != 0.0f) pr = -1;
                            else if (pos.insufficient_material() || pos.hm >= 100 || nm == 0) pr = 0;
                            if (pr != PROVEN_NONE) { child->proven = (int8_t)pr; prove(path); }
                        }
                    }
                    if (params.solver && child->proven != PROVEN_NONE) break;
                    if (child->state != 2) break;
                    node = child;
                }
                hist.resize(base);
                started++;
                if (params.solver && child->proven != PROVEN_NONE) backup(path, 0.0);
                else if (child->is_term) backup(path, child->term);
                else if (child->state == 0) {
                    child->state = 1;
                    child->pend_owner = id;
                    child->pend_idx = (int)leaves.size();
                    leaves.emplace_back();
                    Leaf& L = leaves.back();
                    L.node = child; L.pos = pos;
                    L.paths.push_back(std::move(path));
                } else {   // pending
                    if (child->pend_owner == id) leaves[child->pend_idx].paths.push_back(std::move(path));
                    else { undo_vl(path); started--; collided = true; collisions++; break; }
                }
            }
        }
        if (leaves.empty()) {
            if (collided) std::this_thread::yield();
            continue;
        }
        std::vector<Leaf*> lp;
        for (auto& L : leaves) lp.push_back(&L);
        evaluate_leaves(lp, net, cache, params.policy_temperature, buf, cache_hits, net_positions, net_calls);
        {
            std::lock_guard<std::mutex> g(mtx);
            for (auto& L : leaves) {
                expand(L.node, L.moves, L.pri, L.n, L.v);
                L.node->pend_idx = -1;
                for (auto& p : L.paths) backup(p, L.v);
            }
        }
    }
}

static void evaluate_leaves(std::vector<Searcher::Leaf*>& leaves, Net* net, NNCache* cache, double temp, Buffers& b,
                            std::atomic<int64_t>& hits, std::atomic<int64_t>& npos, std::atomic<int64_t>& ncalls) {
    b.miss.clear();
    for (size_t i = 0; i < leaves.size(); i++) {
        Searcher::Leaf& L = *leaves[i];
        L.n = L.pos.gen_legal(L.moves);
        L.ckey = cache_key(L.pos);
        EvalResult r;
        L.dup = -1;
        if (cache->probe(L.ckey, L.n, r)) {
            L.v = r.v; L.d = r.d; memcpy(L.pri, r.pri, sizeof(float) * L.n);
            L.row = -1;
            hits++;
            continue;
        }
        for (int m : b.miss)
            if (leaves[m]->ckey == L.ckey) { L.dup = m; break; }
        if (L.dup >= 0) { L.row = -1; hits++; continue; }
        L.row = (int)b.miss.size();
        b.miss.push_back((int)i);
    }
    int B = (int)b.miss.size();
    if (B) {
        b.planes.resize((size_t)B * PLANE_FLOATS);
        b.policy.resize((size_t)B * POLICY_SIZE);
        b.value.resize((size_t)B * 3);
        for (int r = 0; r < B; r++) {
            Packed pk;
            pack(leaves[b.miss[r]]->pos, pk);
            planes_from_packed(pk, &b.planes[(size_t)r * PLANE_FLOATS]);
        }
        net->infer(b.planes.data(), B, b.policy.data(), b.value.data());
        npos += B; ncalls++;
        for (int r = 0; r < B; r++) {
            Searcher::Leaf& L = *leaves[b.miss[r]];
            softmax_priors(&b.policy[(size_t)r * POLICY_SIZE], L.moves, L.n, L.pos.stm, temp, L.pri);
            const float* vl = &b.value[(size_t)r * 3];
            float mx = std::max(vl[0], std::max(vl[1], vl[2]));
            float e0 = std::exp(vl[0] - mx), e1 = std::exp(vl[1] - mx), e2 = std::exp(vl[2] - mx);
            float s = e0 + e1 + e2;
            L.v = (e0 - e2) / s; L.d = e1 / s;
            EvalResult er;
            er.v = L.v; er.d = L.d; er.n = L.n;
            memcpy(er.pri, L.pri, sizeof(float) * L.n);
            cache->store(L.ckey, er);
        }
    }
    for (auto* Lp : leaves) {
        if (Lp->dup >= 0) {
            Searcher::Leaf& S = *leaves[Lp->dup];
            Lp->v = S.v; Lp->d = S.d; memcpy(Lp->pri, S.pri, sizeof(float) * Lp->n);
        }
    }
}

// ---------------------------------------------------------------------------
std::vector<std::pair<Move, int>> Searcher::root_visits() const {
    std::vector<std::pair<Move, int>> v;
    if (root && root->state == 2)
        for (int i = 0; i < root->n; i++) if (root->edges[i].N > 0) v.push_back({root->edges[i].move, root->edges[i].N});
    return v;
}

int Searcher::best_index(const Node* r) const {
    const Edge* E = r->edges;
    int n = r->n;
    for (int i = 0; i < n; i++)
        if (E[i].child && E[i].child->is_term && E[i].child->term == -1.0f) return i;
    bool lost_any = false, lost_all = true;
    if (params.solver) {
        int bw = -1;
        for (int i = 0; i < n; i++) if (E[i].est == 1 && (bw < 0 || E[i].child->pdist < E[bw].child->pdist)) bw = i;
        if (bw >= 0) return bw;
        for (int i = 0; i < n; i++) { if (E[i].est == -1) lost_any = true; else lost_all = false; }
        if (lost_all) {
            int b = 0;
            for (int i = 1; i < n; i++)
                if (E[i].child->pdist > E[b].child->pdist ||
                    (E[i].child->pdist == E[b].child->pdist && E[i].N > E[b].N)) b = i;
            return b;
        }
    }
    int top = -1;
    for (int i = 0; i < n; i++) {
        if (lost_any && E[i].est == -1) continue;
        top = std::max(top, E[i].N);
    }
    if (top <= 0) {
        int b = -1;
        for (int i = 0; i < n; i++) {
            if (lost_any && E[i].est == -1) continue;
            if (b < 0 || E[i].P > E[b].P) b = i;
        }
        return b < 0 ? 0 : b;
    }
    int b = -1;
    double bq = -1e300;
    for (int i = 0; i < n; i++) {
        if (E[i].N != top || (lost_any && E[i].est == -1)) continue;
        double q = E[i].W / E[i].N;
        if (q > bq) { bq = q; b = i; }
    }
    return b;
}

SearchResult Searcher::result_locked(int64_t nodes, double ms) const {
    SearchResult r;
    r.nodes = nodes; r.ms = ms;
    const Node* rt = root;
    if (!rt || rt->state != 2 || rt->n == 0) return r;
    int b = best_index(rt);
    const Edge& e = rt->edges[b];
    r.best = e.move;
    r.q = e.N > 0 ? e.W / e.N : rt->v0;
    if (params.solver && (e.est == 1 || e.est == -1) && e.child) {
        r.q = e.est;
        int plies = 1 + e.child->pdist;
        r.mate = e.est == 1 ? (plies + 1) / 2 : -((plies + 1) / 2);
    }
    r.pv.push_back(e.move);
    const Node* nd = e.child;
    while (nd && nd->state == 2 && r.pv.size() < 48) {
        int bj = -1, bn = 0;
        for (int j = 0; j < nd->n; j++) if (nd->edges[j].N > bn) { bn = nd->edges[j].N; bj = j; }
        if (bj < 0) break;
        r.pv.push_back(nd->edges[bj].move);
        nd = nd->edges[bj].child;
    }
    r.depth = (int)r.pv.size();
    return r;
}

SearchResult Searcher::search(const Position& root_pos, const std::vector<U64>& hist, const Limits& lim,
                              std::atomic<bool>& stop, const std::function<void(const SearchResult&)>& info) {
    using clk = std::chrono::steady_clock;
    auto t0 = clk::now();
    auto elapsed_ms = [&]() { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); };
    rpos = root_pos;
    rhist = hist;
    U64 key = cache_key(root_pos);
    if (root && root_key != key) reset();
    if (!root) { root = new Node; root_key = key; }
    if (root->state != 2) {
        Leaf L;
        L.node = root; L.pos = root_pos;
        std::vector<Leaf*> lp{&L};
        Buffers buf;
        evaluate_leaves(lp, net, cache, params.policy_temperature, buf, cache_hits, net_positions, net_calls);
        if (L.n == 0) { SearchResult r; r.q = root_pos.in_check() ? -1.0 : 0.0; reset(); return r; }
        expand(root, L.moves, L.pri, L.n, L.v);
    }
    if (root->n == 1 && lim.nodes < 0 && !lim.infinite && (lim.soft_ms >= 0)) {
        SearchResult r = result_locked(0, elapsed_ms());
        r.q = root->v0;
        return r;   // only move: play it at once
    }
    started = 0;
    error.clear();
    target = lim.nodes;
    cur_batch = params.batch;
    if (target >= 0 && params.min_rounds > 0)
        cur_batch = std::max<int64_t>(1, std::min<int64_t>(params.batch_cap, (target + params.min_rounds - 1) / params.min_rounds));
    done = false;
    int nt = std::max(1, params.threads);
    active = nt;
    std::vector<std::thread> th;
    for (int i = 0; i < nt; i++) th.emplace_back(&Searcher::worker, this, i);

    double last_info = 0;
    int last_best = -1;
    double last_change = 0;
    double next_check = 0;
    while (true) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        double el = elapsed_ms();
        if (active.load() == 0) break;
        if (stop.load()) break;
        if (!lim.infinite && lim.hard_ms >= 0 && el >= lim.hard_ms - 1.2 * net->max_us.load() / 1000.0) break;
        if (el >= next_check) {
            next_check = el + 10;
            std::unique_lock<std::mutex> g(mtx);
            int64_t st = started;
            int b = best_index(root);
            if (b != last_best) { last_best = b; last_change = el; }
            if (!lim.infinite && lim.soft_ms >= 0 && el >= 0.05 * lim.soft_ms && root->n > 1) {
                int n1 = 0, n2 = 0;
                for (int i = 0; i < root->n; i++) {
                    int N = root->edges[i].N;
                    if (N > n1) { n2 = n1; n1 = N; } else if (N > n2) n2 = N;
                }
                double nps = st / std::max(el, 1.0);   // per ms
                double left = nps * std::max(lim.soft_ms - el, 0.0);
                bool unstable = n1 < 1.35 * n2 || (el - last_change) < 0.2 * el;
                double limit = unstable ? std::min(lim.hard_ms >= 0 ? lim.hard_ms : 1e18, lim.soft_ms * 1.5) : lim.soft_ms;
                if (n1 - n2 > left * 1.0 && el >= 0.3 * lim.soft_ms) break;   // runner-up cannot catch up
                if (el >= limit) break;
            }
            if (info && el - last_info >= 1000) {
                last_info = el;
                SearchResult r = result_locked(st, el);
                g.unlock();
                info(r);
            }
        }
    }
    done = true;
    for (auto& t : th) t.join();
    if (lim.infinite) while (!stop.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    SearchResult r = result_locked(started, elapsed_ms());
    return r;
}

}  // namespace cn
