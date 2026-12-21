// ONNX Runtime wrapper + NN evaluation cache.
#pragma once
#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include "encoding.h"

namespace cn {

struct NetOptions {
    int intra_threads = 1;
    bool spin = false;
};

class Net {
public:
    Net(const std::string& path, const NetOptions& opt);
    ~Net();
    // planes: B*19*64 floats; policy: B*4672 floats out; value: B*3 floats out (W,D,L logits). Thread-safe.
    void infer(const float* planes, int B, float* policy, float* value);
    std::string path;
    std::atomic<int> max_us{0};   // slowest infer() call since last reset (microseconds)
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

// Result of evaluating one position.
struct EvalResult {
    float v;        // pW - pL from the side to move
    float d;        // pD
    int n;          // number of legal moves
    float pri[MAX_MOVES];
};

// Direct-mapped, striped-lock cache: key -> (priors in movegen order, value).
class NNCache {
public:
    explicit NNCache(size_t mb);
    ~NNCache();
    bool probe(U64 key, int nmoves, EvalResult& out);
    void store(U64 key, const EvalResult& r);
    void clear();
    void resize(size_t mb);
    size_t entries() const { return nslots; }
private:
    struct Slot { U64 key; float v, d; int n; float* pri; };
    std::vector<Slot> slots;
    size_t nslots = 0;
    std::vector<std::mutex> locks;
    static constexpr size_t NLOCKS = 256;
    void free_all();
};

inline U64 cache_key(const Position& p) { return p.key ^ ((U64)(p.hm > 255 ? 255 : p.hm) * 0x9E3779B97F4A7C15ULL); }

}  // namespace cn
