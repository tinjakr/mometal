// Qwen4 input projections on the Neural Engine. See qwen4_ane.hpp.
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>

#include "qwen4_ane.hpp"

#include "ane_builder.hpp"
#include "ane_runtime.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace q4m {

struct AneProj::Impl {
    struct Call {
        id<MLFeatureProvider> prov = nil;
        MLPredictionOptions* opts = nil;
    };
    struct Pack {
        MLModel* model = nil;
        int in_plane = 0;
        int out_plane = 0;
        std::string label;
        Call calls[kSlots][8];
    };
    id<MTLDevice> dev = nil;
    std::vector<mi::AneIoPlane> planes; // [plane][slot][sub]
    std::vector<Pack> packs_in;  // [layer]
    std::vector<Pack> packs_sh;  // [layer] (empty if !has_sh_)
    std::vector<Pack> packs_out; // [layer] (empty if !has_out_)
    int n_subs = 2;
    id<MTLSharedEvent> gpu_ev[kSlots] = {}, ane_ev[kSlots] = {};
    MTLSharedEventListener* listener = nil;
    dispatch_queue_t queue = nil;
    std::mutex err_mtx;
    std::mutex ev_mtx;
    std::string err;
    std::atomic<int> in_flight{0};
    std::atomic<bool> cancelled{false};
    std::atomic<uint64_t> generation{1};
    std::atomic<bool> poisoned{false};
    std::atomic<bool> circuit_open{false};
    std::atomic<uint32_t> fault_count{0};
    std::atomic<uint64_t> override_wait_ms{0};
    std::atomic<uint64_t> abandon_deadline_ms{30000};
    std::atomic<double> ema_call_ms{0.0};
    std::atomic<int> fault_mode{0};
    std::atomic<int> fault_after{0};
    std::atomic<int> submit_seq{0};
    std::atomic<uint64_t> offload_calls{0};
    std::atomic<uint64_t> offload_tokens{0};

    mi::AneIoPlane& plane(int p, int slot, int sub) {
        return planes[(size_t(p) * kSlots + size_t(slot)) * size_t(n_subs) + size_t(sub)];
    }
    void fail(const std::string& e) {
        std::lock_guard<std::mutex> lk(err_mtx);
        if (err.empty()) err = e;
    }
    void raise(id<MTLSharedEvent> ev, uint64_t v) {
        mi::monotonic_signal_shared_event(ev, v, ev_mtx);
    }
    ~Impl() {
        for (auto& P : planes) mi::destroy_ane_io_plane(P);
    }
};

AneProj::AneProj(id<MTLDevice> dev, const std::string& dir, const std::string& fmt, const std::vector<bool>& is_attn,
                 const uint32_t channels[PLANES], int max_chunk, bool skip_bundle_check,
                 const std::atomic<bool>* cancel)
    : impl_(std::make_shared<Impl>()) {
    auto is_cancelled = [&]() noexcept -> bool {
        return cancel != nullptr && cancel->load(std::memory_order_relaxed);
    };
    const auto t0 = std::chrono::steady_clock::now();
    Impl& I = *impl_;
    I.dev = dev;
    const int n_layers = static_cast<int>(is_attn.size());
    for (int p = 0; p < PLANES; ++p) channels_[p] = channels[p];

    // Inspect optional pack family (L<i>_sh) and detect actual OUT_ATTN channel count (with/without index_qk_proj).
    auto all_exist = [&](const char* suffix) {
        for (int L = 0; L < n_layers; ++L) {
            std::error_code fec;
            if (!std::filesystem::is_regular_file(dir + "/L" + std::to_string(L) + suffix + fmt + ".mlmodelc/model.mil", fec) || fec)
                return false;
        }
        return n_layers > 0;
    };
    has_sh_ = channels_[OUT_D] > 0 && all_exist("_sh_");
    has_out_ = channels_[OUT_D] > 0 && channels_[IN_OUT] > 0 && all_exist("_out_");
    if (!has_sh_ && !has_out_) channels_[OUT_D] = 0;
    if (!has_out_) channels_[IN_OUT] = 0;

    for (int L = 0; L < n_layers; ++L) {
        if (is_attn[size_t(L)]) {
            int tmp_rows = 0;
            bool tmp_c4d = false;
            uint32_t oc = 0u;
            (void)mi::detect_mil_layout(dir + "/L" + std::to_string(L) + "_in_" + fmt + ".mlmodelc",
                                        tmp_rows, tmp_c4d, &oc);
            if (oc > 0u) channels_[OUT_ATTN] = oc;
            break;
        }
    }

    struct PackJob {
        std::string path;
        std::string label;
        Impl::Pack* dst = nullptr;
        int in_plane = 0;
        int out_plane = 0;
    };
    I.packs_in.resize(size_t(n_layers));
    if (has_sh_) I.packs_sh.resize(size_t(n_layers));
    if (has_out_) I.packs_out.resize(size_t(n_layers));
    std::vector<PackJob> jobs;
    jobs.reserve(size_t(n_layers) * (1u + (has_sh_ ? 1u : 0u) + (has_out_ ? 1u : 0u)));
    for (int L = 0; L < n_layers; ++L) {
        jobs.push_back({dir + "/L" + std::to_string(L) + "_in_" + fmt + ".mlmodelc", "L" + std::to_string(L) + "_in",
                        &I.packs_in[size_t(L)], IN_X, is_attn[size_t(L)] ? OUT_ATTN : OUT_GDN});
        if (has_sh_)
            jobs.push_back({dir + "/L" + std::to_string(L) + "_sh_" + fmt + ".mlmodelc", "L" + std::to_string(L) + "_sh",
                            &I.packs_sh[size_t(L)], IN_X, OUT_D});
        if (has_out_)
            jobs.push_back({dir + "/L" + std::to_string(L) + "_out_" + fmt + ".mlmodelc", "L" + std::to_string(L) + "_out",
                            &I.packs_out[size_t(L)], IN_OUT, OUT_D});
    }

    // Every bundle must match the integrity sum written when it was built unless already verified by verify_ane_linear_packs.
    if (!skip_bundle_check) {
        std::atomic<size_t> next_chk{0};
        const size_t nw = std::max<size_t>(1, std::min<size_t>(8, jobs.size()));
        std::vector<std::thread> th;
        th.reserve(nw);
        for (size_t w = 0; w < nw; ++w) {
            th.emplace_back([&]() {
                try {
                    for (size_t j; !is_cancelled() && (j = next_chk.fetch_add(1)) < jobs.size();) {
                        std::string why;
                        if (!mi::validate_mlmodelc_bundle(jobs[j].path, &why)) {
                            I.fail(why);
                            return;
                        }
                        if (!mi::ane_linear_bundle_check(jobs[j].path, &why)) {
                            I.fail(why);
                            return;
                        }
                    }
                } catch (const std::exception& ce) {
                    I.fail(std::string("bundle check exception: ") + ce.what());
                } catch (...) {
                    I.fail("bundle check unknown exception");
                }
            });
        }
        for (auto& t : th) t.join();
        if (is_cancelled()) throw std::runtime_error("cancelled");
        if (!I.err.empty()) throw std::runtime_error(I.err);
    } else {
        // Defect #33 (M1): even when mometal.sum was already verified, validate bundle structure before CoreML load.
        for (const auto& jb : jobs) {
            std::string why;
            if (!mi::validate_mlmodelc_bundle(jb.path, &why)) {
                throw std::runtime_error(why);
            }
        }
    }

    rows_ = 0;
    bool is_c4d = false;
    (void)mi::detect_mil_layout(dir + "/L0_in_" + fmt + ".mlmodelc", rows_, is_c4d);
    if (!is_c4d || rows_ < 16 || rows_ > 1024)
        throw std::runtime_error("ANE pack " + dir + "/L0_in_" + fmt + ".mlmodelc: cannot read its rows");
    subs_ = std::max(1, (max_chunk + rows_ - 1) / rows_);
    if (subs_ > 8) throw std::runtime_error("ANE packs: too many sub-blocks per chunk");
    I.n_subs = subs_;

    // IO planes via shared mi::create_ane_io_plane (IOSurface-backed CVPixelBuffer + MLMultiArray + no-copy MTLBuffer).
    I.planes.resize(size_t(PLANES) * kSlots * size_t(subs_));
    for (int p = 0; p < PLANES; ++p) {
        if (channels_[p] == 0) continue;
        for (int s = 0; s < kSlots; ++s) {
            for (int b = 0; b < subs_; ++b) {
                mi::AneIoPlane& P = I.plane(p, s, b);
                P = mi::create_ane_io_plane(dev, rows_, static_cast<int>(channels_[p]),
                                            /*conv4d=*/true, /*require_mtl_buffer=*/true);
                if (b == 0 && s == 0) stride_[p] = static_cast<uint32_t>(P.bytes_per_row / 2u);
                else if (stride_[p] != P.bytes_per_row / 2u) throw std::runtime_error("ANE packs: IOSurface row strides differ");
            }
        }
    }

    // Load all packs on up to 8 threads; each gets a provider and output backing per (slot, sub).
    {
        std::atomic<size_t> next{0};
        const size_t nw = std::max<size_t>(1, std::min<size_t>(8, jobs.size()));
        std::vector<std::thread> th;
        th.reserve(nw);
        for (size_t t = 0; t < nw; ++t) {
            th.emplace_back([&, this]() {
                @autoreleasepool {
                    try {
                        @try {
                            MLModelConfiguration* cfg = [MLModelConfiguration new];
                            cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
                            for (size_t j; !is_cancelled() && (j = next.fetch_add(1)) < jobs.size();) {
                                const PackJob& jb = jobs[j];
                                NSError* e = nil;
                                MLModel* m = nil;
                                @try {
                                    m = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:jb.path.c_str()]]
                                                          configuration:cfg error:&e];
                                } @catch (NSException* load_ex) {
                                    I.fail("exception loading " + jb.path + ": " + mi::ane_ns_ex_str(load_ex));
                                    return;
                                }
                                if (m == nil) {
                                    I.fail("cannot load " + jb.path + ": " + mi::ane_ns_err_str(e));
                                    return;
                                }
                                Impl::Pack& pk = *jb.dst;
                                pk.model = m;
                                pk.in_plane = jb.in_plane;
                                pk.out_plane = jb.out_plane;
                                pk.label = jb.label;
                                for (int s = 0; s < kSlots; ++s) {
                                    for (int b = 0; b < subs_; ++b) {
                                        MLFeatureValue* fv = [MLFeatureValue featureValueWithMultiArray:(MLMultiArray*)I.plane(pk.in_plane, s, b).multi_array];
                                        pk.calls[s][b].prov = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x" : fv} error:&e];
                                        if (pk.calls[s][b].prov == nil) {
                                            I.fail("feature provider for " + jb.path + ": " + mi::ane_ns_err_str(e));
                                            return;
                                        }
                                        MLPredictionOptions* o = [MLPredictionOptions new];
                                        o.outputBackings = @{@"y" : (MLMultiArray*)I.plane(pk.out_plane, s, b).multi_array};
                                        pk.calls[s][b].opts = o;
                                    }
                                }
                            }
                        } @catch (NSException* ex) {
                            I.fail("pack load ObjC exception: " + mi::ane_ns_ex_str(ex));
                        }
                    } catch (const std::exception& ce) {
                        I.fail(std::string("pack load exception: ") + ce.what());
                    } catch (...) {
                        I.fail("pack load unknown exception");
                    }
                }
            });
        }
        for (auto& t : th) t.join();
    }
    if (is_cancelled()) throw std::runtime_error("cancelled");
    if (!I.err.empty()) throw std::runtime_error("ANE packs: " + I.err);

    for (int s = 0; s < kSlots; ++s) {
        I.gpu_ev[s] = [dev newSharedEvent];
        I.ane_ev[s] = [dev newSharedEvent];
    }
    I.queue = dispatch_queue_create("mometal.qwen4.ane", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_CONCURRENT,
                                                                                                    QOS_CLASS_USER_INTERACTIVE, 0));
    I.listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:I.queue];

    // Warm up every pack once in parallel across distinct (slot, sub) IOSurfaces so the ANE compiles and caches every
    // program and we verify CoreML writes directly into each IOSurface output backing.
    {
        const size_t max_w = static_cast<size_t>(kSlots * subs_);
        const size_t nw = std::max<size_t>(1, std::min({size_t(8), max_w, jobs.size()}));
        std::atomic<size_t> next{0};
        std::vector<std::thread> th;
        th.reserve(nw);
        for (size_t w = 0; w < nw; ++w) {
            const int ws = static_cast<int>(w / size_t(subs_));
            const int wb = static_cast<int>(w % size_t(subs_));
            th.emplace_back([&, ws, wb]() {
                @autoreleasepool {
                    try {
                        @try {
                            for (size_t j; !is_cancelled() && (j = next.fetch_add(1)) < jobs.size();) {
                                Impl::Pack& pk = *jobs[j].dst;
                                NSError* e = nil;
                                id<MLFeatureProvider> r = [pk.model predictionFromFeatures:pk.calls[ws][wb].prov options:pk.calls[ws][wb].opts error:&e];
                                if (r == nil) {
                                    I.fail("warm-up of pack " + pk.label + " failed: " + mi::ane_ns_err_str(e));
                                    return;
                                }
                                MLMultiArray* got = [r featureValueForName:@"y"].multiArrayValue;
                                if (!mi::same_backing_iosurface(got.pixelBuffer, I.plane(pk.out_plane, ws, wb).pixel_buffer)) {
                                    I.fail("CoreML did not write into the IOSurface output backing for " + pk.label);
                                    return;
                                }
                            }
                        } @catch (NSException* ex) {
                            I.fail("warm-up ObjC exception: " + mi::ane_ns_ex_str(ex));
                        }
                    } catch (const std::exception& ce) {
                        I.fail(std::string("warm-up exception: ") + ce.what());
                    } catch (...) {
                        I.fail("warm-up unknown exception");
                    }
                }
            });
        }
        for (auto& t : th) t.join();
    }
    if (is_cancelled()) throw std::runtime_error("cancelled");
    if (!I.err.empty()) throw std::runtime_error("ANE packs: " + I.err);
    load_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

AneProj::~AneProj() {
    if (impl_ && impl_->in_flight.load() > 0) abandon();
}

id AneProj::buffer(Plane p, int slot, int sub) const { return impl_->plane(p, slot, sub).mtl_buffer; }
std::vector<id> AneProj::all_buffers() const {
    std::vector<id> out;
    for (const auto& P : impl_->planes)
        if (P.mtl_buffer != nil) out.push_back(P.mtl_buffer);
    return out;
}
id AneProj::gpu_event(int slot) const { return impl_->gpu_ev[slot]; }
id AneProj::ane_event(int slot) const { return impl_->ane_ev[slot]; }

std::string AneProj::take_error() {
    std::lock_guard<std::mutex> lk(impl_->err_mtx);
    std::string e;
    e.swap(impl_->err);
    return e;
}

void AneProj::release_waits() {
    for (int s = 0; s < kSlots; ++s) impl_->raise(impl_->ane_ev[s], ane_val_[s]);
}

void AneProj::abandon() {
    Impl& I = *impl_;
    // Defect #31 (M1): advance generation & set cancelled BEFORE raising gpu_ev so queued listeners
    // short-circuit. If any run remains in flight past the abandon deadline, permanently poison the
    // engine and trip its circuit breaker instead of leaving a sticky silent cancel latch.
    I.generation.fetch_add(1, std::memory_order_acq_rel);
    I.cancelled.store(true, std::memory_order_release);
    for (int s = 0; s < kSlots; ++s) I.raise(I.gpu_ev[s], gpu_val_[s]);
    const uint64_t wait_ms = std::max<uint64_t>(1u, I.abandon_deadline_ms.load(std::memory_order_acquire));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(wait_ms);
    while (I.in_flight.load(std::memory_order_acquire) > 0 && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const int stuck = I.in_flight.load(std::memory_order_acquire);
    if (stuck > 0) {
        std::fprintf(stderr, "[qwen4] ANE: %d pack runs still in flight after %llu ms abandon; poisoning ANE and opening circuit breaker\n",
                     stuck, static_cast<unsigned long long>(wait_ms));
        I.poisoned.store(true, std::memory_order_release);
        I.circuit_open.store(true, std::memory_order_release);
        I.fault_count.fetch_add(1, std::memory_order_acq_rel);
    }
    release_waits();
    take_error();
    if (stuck == 0) {
        I.cancelled.store(false, std::memory_order_release);
    }
}

void AneProj::ping() {
    if (!is_usable()) return;
    Impl& I = *impl_;
    if (I.packs_in.empty() || I.in_flight.load(std::memory_order_acquire) > 0) return;
    @autoreleasepool {
        Impl::Pack& pk = I.packs_in[0];
        NSError* e = nil;
        (void)[pk.model predictionFromFeatures:pk.calls[0][0].prov options:pk.calls[0][0].opts error:&e];
    }
}

uint64_t AneProj::offload_calls() const noexcept {
    return impl_ ? impl_->offload_calls.load(std::memory_order_relaxed) : 0u;
}

uint64_t AneProj::offload_tokens() const noexcept {
    return impl_ ? impl_->offload_tokens.load(std::memory_order_relaxed) : 0u;
}

void AneProj::reset_offload_counters() noexcept {
    if (impl_) {
        impl_->offload_calls.store(0, std::memory_order_relaxed);
        impl_->offload_tokens.store(0, std::memory_order_relaxed);
    }
}

bool AneProj::is_usable() const noexcept {
    return impl_ &&
           !impl_->poisoned.load(std::memory_order_acquire) &&
           !impl_->circuit_open.load(std::memory_order_acquire) &&
           !impl_->cancelled.load(std::memory_order_acquire);
}

bool AneProj::is_poisoned() const noexcept {
    return !impl_ || impl_->poisoned.load(std::memory_order_acquire);
}

bool AneProj::circuit_open() const noexcept {
    return !impl_ || impl_->circuit_open.load(std::memory_order_acquire);
}

uint32_t AneProj::fault_count() const noexcept {
    return impl_ ? impl_->fault_count.load(std::memory_order_acquire) : 0u;
}

uint64_t AneProj::wait_deadline_ms() const noexcept {
    if (!impl_) return 5000u;
    const uint64_t ov = impl_->override_wait_ms.load(std::memory_order_acquire);
    if (ov > 0u) return ov;
    // NORTH_STAR.md 4.8: max(cold floor, 10 * moving average)
    const double ema = impl_->ema_call_ms.load(std::memory_order_relaxed);
    const uint64_t dyn = static_cast<uint64_t>(ema * 10.0);
    return std::max<uint64_t>(5000u, dyn);
}

void AneProj::record_fault(bool fatal_poison) noexcept {
    if (!impl_) return;
    const uint32_t fc = impl_->fault_count.fetch_add(1, std::memory_order_acq_rel) + 1u;
    if (fatal_poison) {
        impl_->poisoned.store(true, std::memory_order_release);
        impl_->circuit_open.store(true, std::memory_order_release);
    } else if (fc >= kCircuitBreakerLimit) {
        impl_->circuit_open.store(true, std::memory_order_release);
    }
}

void AneProj::set_wait_deadline_ms(uint64_t ms) noexcept {
    if (impl_) impl_->override_wait_ms.store(ms, std::memory_order_release);
}

void AneProj::set_abandon_deadline_ms(uint64_t ms) noexcept {
    if (impl_) impl_->abandon_deadline_ms.store(ms, std::memory_order_release);
}

void AneProj::set_fault_mode(FaultMode mode, int trigger_after_calls) noexcept {
    if (!impl_) return;
    impl_->fault_mode.store(static_cast<int>(mode), std::memory_order_release);
    impl_->fault_after.store(trigger_after_calls, std::memory_order_release);
    impl_->submit_seq.store(0, std::memory_order_release);
}

void AneProj::submit(int layer, int slot, int n_subs, uint64_t wait, uint64_t signal, PackKind kind) {
    std::shared_ptr<Impl> I = impl_;
    const uint64_t rows_per_sub = static_cast<uint64_t>(rows_);
    auto& vec = (kind == PACK_IN) ? I->packs_in : ((kind == PACK_SH) ? I->packs_sh : I->packs_out);
    if (layer < 0 || size_t(layer) >= vec.size() || slot < 0 || slot >= kSlots || n_subs < 1 || n_subs > subs_)
        throw std::out_of_range("AneProj::submit: bad layer, kind, slot or sub-block count");
    id<MTLSharedEvent> done_ev = I->ane_ev[slot];
    // Defect #31: never silently skip a submit and let the GPU read stale planes.
    if (I->poisoned.load(std::memory_order_acquire) ||
        I->circuit_open.load(std::memory_order_acquire) ||
        I->cancelled.load(std::memory_order_acquire)) {
        I->raise(done_ev, signal);
        const std::string msg = "AneProj::submit refused: ANE engine is poisoned, cancelled, or circuit-broken";
        I->fail(msg);
        throw std::runtime_error(msg);
    }
    Impl::Pack* pk = &vec[size_t(layer)];
    const uint64_t my_gen = I->generation.load(std::memory_order_acquire);
    const int seq = I->submit_seq.fetch_add(1, std::memory_order_acq_rel);
    const FaultMode fmode = static_cast<FaultMode>(I->fault_mode.load(std::memory_order_acquire));
    const bool inject_fault = (fmode != FaultMode::None) && (seq >= I->fault_after.load(std::memory_order_acquire));

    if (inject_fault && fmode == FaultMode::ForceStuckInFlight) {
        // Test hook: simulate a permanently hung in-flight run so abandon() hits its deadline & poisons cleanly.
        I->in_flight.fetch_add(1, std::memory_order_acq_rel);
        I->raise(done_ev, signal);
        return;
    }

    I->in_flight.fetch_add(1, std::memory_order_acq_rel);
    @try {
        [I->gpu_ev[slot] notifyListener:I->listener atValue:wait block:^(id<MTLSharedEvent>, uint64_t) {
            if (I->generation.load(std::memory_order_acquire) != my_gen ||
                I->cancelled.load(std::memory_order_acquire) ||
                I->poisoned.load(std::memory_order_acquire)) {
                if (I->generation.load(std::memory_order_acquire) == my_gen) {
                    I->fail(pk->label + " pack aborted: ANE engine cancelled or poisoned");
                }
                I->raise(done_ev, signal);
                I->in_flight.fetch_sub(1, std::memory_order_acq_rel);
                return;
            }
            if (inject_fault && fmode == FaultMode::PredictionError) {
                I->fail(pk->label + " pack: injected ANE prediction fault");
                I->raise(done_ev, signal);
                I->in_flight.fetch_sub(1, std::memory_order_acq_rel);
                return;
            }
            if (inject_fault && fmode == FaultMode::HangTimeout) {
                // Intentionally hold done_ev unsignaled until abandoned/timed out so deadline triggers cleanly.
                const auto stop_at = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (I->generation.load(std::memory_order_acquire) == my_gen &&
                       !I->cancelled.load(std::memory_order_acquire) &&
                       std::chrono::steady_clock::now() < stop_at) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
                I->fail(pk->label + " pack: injected ANE wait timeout");
                I->raise(done_ev, signal);
                I->in_flight.fetch_sub(1, std::memory_order_acq_rel);
                return;
            }
            auto left = std::make_shared<std::atomic<int>>(n_subs);
            const auto t_sub0 = std::chrono::steady_clock::now();
            auto finish_one = [I, left, done_ev, signal, t_sub0]() {
                if (left->fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_sub0).count();
                    const double prev = I->ema_call_ms.load(std::memory_order_relaxed);
                    I->ema_call_ms.store(prev <= 0.0 ? ms : (0.9 * prev + 0.1 * ms), std::memory_order_relaxed);
                    I->raise(done_ev, signal);
                    I->in_flight.fetch_sub(1, std::memory_order_acq_rel);
                }
            };
            for (int b = 0; b < n_subs; ++b) {
                if (I->generation.load(std::memory_order_acquire) != my_gen ||
                    I->cancelled.load(std::memory_order_acquire)) {
                    finish_one();
                    continue;
                }
                const Impl::Call& c = pk->calls[slot][b];
                void* want = I->plane(pk->out_plane, slot, b).pixel_buffer;
                @try {
                    [pk->model predictionFromFeatures:c.prov options:c.opts completionHandler:^(id<MLFeatureProvider> r, NSError* e) {
                        @try {
                            if (r == nil) I->fail(pk->label + " pack: " + mi::ane_ns_err_str(e));
                            else if (!mi::same_backing_iosurface([r featureValueForName:@"y"].multiArrayValue.pixelBuffer, want))
                                I->fail(pk->label + " pack: CoreML did not write into the output backing");
                            else {
                                I->offload_calls.fetch_add(1, std::memory_order_relaxed);
                                if (kind == PACK_IN) {
                                    I->offload_tokens.fetch_add(rows_per_sub, std::memory_order_relaxed);
                                }
                            }
                        } @catch (NSException* ex) {
                            I->fail(pk->label + " pack exception: " + mi::ane_ns_ex_str(ex));
                        }
                        finish_one();
                    }];
                } @catch (NSException* ex) {
                    I->fail(pk->label + " pack submit exception: " + mi::ane_ns_ex_str(ex));
                    finish_one();
                }
            }
        }];
    } @catch (NSException* ex) {
        I->in_flight.fetch_sub(1, std::memory_order_acq_rel);
        throw std::runtime_error("AneProj::submit notifyListener exception: " +
                                 (ex.reason ? std::string([ex.reason UTF8String]) : std::string("NSException")));
    }
}

}  // namespace q4m
