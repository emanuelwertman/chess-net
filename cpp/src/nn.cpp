#include "nn.h"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <onnxruntime_cxx_api.h>

namespace cn {

struct Net::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_ERROR, "chessnet"};
    Ort::SessionOptions so;
    std::unique_ptr<Ort::Session> session;
    Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
};

Net::Net(const std::string& p, const NetOptions& opt) : path(p), impl(new Impl) {
    auto& so = impl->so;
    so.SetIntraOpNumThreads(opt.intra_threads);
    so.SetInterOpNumThreads(1);
    so.SetExecutionMode(ORT_SEQUENTIAL);
    so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    so.AddConfigEntry("session.intra_op.allow_spinning", opt.spin ? "1" : "0");
#ifdef _WIN32
    std::wstring wp(p.begin(), p.end());
    impl->session.reset(new Ort::Session(impl->env, wp.c_str(), so));
#else
    impl->session.reset(new Ort::Session(impl->env, p.c_str(), so));
#endif
}
Net::~Net() {}

void Net::infer(const float* planes, int B, float* policy, float* value) {
    int64_t ishape[4] = {B, NUM_PLANES, 8, 8};
    int64_t pshape[2] = {B, POLICY_SIZE};
    int64_t vshape[2] = {B, 3};
    Ort::Value in = Ort::Value::CreateTensor<float>(impl->mem, const_cast<float*>(planes), (size_t)B * PLANE_FLOATS, ishape, 4);
    Ort::Value outs[2] = {
        Ort::Value::CreateTensor<float>(impl->mem, policy, (size_t)B * POLICY_SIZE, pshape, 2),
        Ort::Value::CreateTensor<float>(impl->mem, value, (size_t)B * 3, vshape, 2)};
    const char* in_names[1] = {"planes"};
    const char* out_names[2] = {"policy", "value"};
    auto t0 = std::chrono::steady_clock::now();
    impl->session->Run(Ort::RunOptions{nullptr}, in_names, &in, 1, out_names, outs, 2);
    int us = (int)std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    int cur = max_us.load();
    while (us > cur && !max_us.compare_exchange_weak(cur, us)) {}
}

// ---------------------------------------------------------------------------
NNCache::NNCache(size_t mb) : locks(NLOCKS) { resize(mb); }
NNCache::~NNCache() { free_all(); }

void NNCache::free_all() {
    for (auto& s : slots) { free(s.pri); s.pri = nullptr; }
}
void NNCache::resize(size_t mb) {
    free_all();
    size_t n = mb * 1024 * 1024 / 200;
    if (n < 1024) n = 1024;
    slots.assign(n, Slot{0, 0, 0, 0, nullptr});
    nslots = n;
}
void NNCache::clear() {
    for (auto& l : locks) l.lock();
    free_all();
    for (auto& s : slots) { s.key = 0; s.n = 0; }
    for (auto& l : locks) l.unlock();
}
bool NNCache::probe(U64 key, int nmoves, EvalResult& out) {
    size_t i = key % nslots;
    std::lock_guard<std::mutex> g(locks[i % NLOCKS]);
    Slot& s = slots[i];
    if (s.pri && s.key == key && s.n == nmoves) {
        out.v = s.v; out.d = s.d; out.n = s.n;
        memcpy(out.pri, s.pri, sizeof(float) * s.n);
        return true;
    }
    return false;
}
void NNCache::store(U64 key, const EvalResult& r) {
    size_t i = key % nslots;
    std::lock_guard<std::mutex> g(locks[i % NLOCKS]);
    Slot& s = slots[i];
    if (s.pri && s.n != r.n) { free(s.pri); s.pri = nullptr; }
    if (!s.pri) s.pri = (float*)malloc(sizeof(float) * (r.n ? r.n : 1));
    s.key = key; s.v = r.v; s.d = r.d; s.n = r.n;
    memcpy(s.pri, r.pri, sizeof(float) * r.n);
}

}  // namespace cn
