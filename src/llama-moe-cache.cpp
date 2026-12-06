#include "llama-moe-cache.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <string>
#include <vector>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <atomic>
#include <memory>
#include <map>
#include <array>

#if defined(__linux__)
#include <unistd.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#endif

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor
    int class_of(int32_t key) const {
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }
};

using llama_moe_cache_scales = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer, const llama_weight_scales * ws = nullptr, std::vector<llama_moe_cache_scales> * scales = nullptr) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
            if (scales != nullptr) {
                scales->push_back({ ws->get(t), ws->get_input(t) });
            }
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

// memory the page cache of the model files can use: MemAvailable, or less under a cgroup memory limit, 0 if unknown
static size_t llama_moe_cache_mem_available() {
#if defined(__linux__)
    size_t avail = 0;
    {
        std::ifstream f("/proc/meminfo");
        std::string key;
        size_t kib;
        std::string unit;
        while (f >> key >> kib) {
            std::getline(f, unit);
            if (key == "MemAvailable:") {
                avail = kib*1024;
                break;
            }
        }
    }
    std::string cg;
    {
        std::ifstream f("/proc/self/cgroup");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("0::", 0) == 0) {
                cg = line.substr(3);
            }
        }
    }
    auto read_file = [](const std::string & path) {
        std::ifstream f(path);
        std::stringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    // the limits of the cgroup and of its parents, the file pages charged to them can be reclaimed
    while (!cg.empty()) {
        const std::string dir = "/sys/fs/cgroup" + cg;
        const std::string max = read_file(dir + "/memory.max");
        if (!max.empty() && max.rfind("max", 0) != 0) {
            const size_t limit   = std::strtoull(max.c_str(), nullptr, 10);
            const size_t current = std::strtoull(read_file(dir + "/memory.current").c_str(), nullptr, 10);
            size_t file = 0;
            std::istringstream stat(read_file(dir + "/memory.stat"));
            std::string key;
            size_t val;
            while (stat >> key >> val) {
                if (key == "file") {
                    file = val;
                    break;
                }
            }
            const size_t used     = current > file ? current - file : 0;
            const size_t cg_avail = limit > used ? limit - used : 0;
            avail = avail == 0 ? cg_avail : std::min(avail, cg_avail);
        }
        const size_t pos = cg.find_last_of('/');
        cg = pos == std::string::npos || pos == 0 ? "" : cg.substr(0, pos);
    }
    return avail;
#elif defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (size_t) st.ullAvailPhys : 0;
#else
    return 0;
#endif
}

// reads host experts from the mmap'd model files with O_DIRECT into a ring of pinned slots, and uploads each slot as soon as its read is done
// when the model does not fit in RAM, an upload from mmap reads the missing pages one fault at a time, and faults from more threads wait on the page cache lock of the file
struct moe_cache_reader {
    struct range {
        ggml_tensor   * dst;
        size_t          offs; // in dst
        const uint8_t * src;  // in a mapping
        size_t          size;
    };

    static constexpr int32_t n_threads = 8;
    static constexpr size_t  slot_size = 2ull*1024*1024; // per read
    static constexpr int32_t n_slots   = 4*n_threads;    // per device, so that the reads run ahead of the uploads

#ifdef _WIN32
    using native_file = HANDLE; // opened for overlapped I/O, so that the reads of the threads run concurrently
#else
    using native_file = int;
#endif

    struct file {
        const uint8_t * addr;
        size_t size;
        size_t align;
        std::unique_ptr<llama_file> f;
        native_file fd;
    };

    // a read into a slot and the upload from it
    struct piece {
        native_file     fd;
        size_t          offs;   // aligned
        size_t          size;   // aligned
        size_t          n_need; // bytes that must be read, less than size at the end of the file
        size_t          align;
        uint8_t       * buf;    // the slot, nullptr if the piece is uploaded from src
        ggml_tensor   * dst;
        size_t          dst_offs;
        const uint8_t * src;
        size_t          skew;   // of src in buf
        size_t          n;      // bytes uploaded
    };

    struct slot {
        uint8_t            * data;
        ggml_backend_event_t event; // recorded after the upload from the slot, nullptr if the device has no events
        bool                 busy;
    };

    struct stage {
        ggml_backend_buffer_ptr buf;
        std::vector<slot> slots;
        size_t next = 0; // slot of the next piece
    };

    std::vector<file> files;
    std::unordered_map<ggml_backend_t, stage> stages;
    bool   ok    = true; // false after a failed read, then the uploads read through mmap
    size_t bytes = 0;    // read with direct I/O

    // the workers read pieces[n_taken, n_ready), the calling thread uploads them in order
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<piece>   pieces;
    std::vector<uint8_t> state; // of each piece: 0 = pending, 1 = read, 2 = failed
    size_t n_ready = 0;
    size_t n_taken = 0;
    bool   stop    = false;

    moe_cache_reader(const llama_model & model, const std::vector<ggml_backend_t> & backends) {
#if defined(__linux__) || defined(_WIN32)
        size_t align_max = 1;
        for (const auto & m : model.get_mappings()) {
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", true);
            const size_t align = f->read_alignment();
            if (!f->has_direct_io() || f->size() != m.size || align == 0 || (align & (align - 1)) != 0 || align > slot_size) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#ifdef _WIN32
            const HANDLE fd = ReOpenFile((HANDLE) _get_osfhandle(f->file_id()), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED);
            if (fd == INVALID_HANDLE_VALUE) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#else
            const int fd = f->file_id();
#endif
            align_max = std::max(align_max, align);
            files.push_back({ (const uint8_t *) m.addr, m.size, align, std::move(f), fd });
        }
        if (files.empty()) {
            LLAMA_LOG_WARN("%s: the experts are not mmap'd from the model files, direct I/O is not used\n", __func__);
            return;
        }
        for (ggml_backend_t backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
            ggml_backend_buffer_ptr buf(buft ? ggml_backend_buft_alloc_buffer(buft, n_slots*slot_size) : nullptr);
            uint8_t * base = buf ? (uint8_t *) ggml_backend_buffer_get_base(buf.get()) : nullptr;
            if (base == nullptr || (uintptr_t) base % align_max != 0) {
                LLAMA_LOG_WARN("%s: no pinned buffer for %s, its experts are read through mmap\n", __func__, ggml_backend_name(backend));
                continue;
            }
            stage & st = stages[backend];
            st.buf = std::move(buf);
            for (int32_t i = 0; i < n_slots; ++i) {
                st.slots.push_back({ base + i*slot_size, ggml_backend_event_new(dev), false });
            }
        }
        for (int32_t i = 0; i < n_threads; ++i) {
            workers.emplace_back([this] { worker(); });
        }
        LLAMA_LOG_INFO("%s: reading the uploaded experts with direct I/O, %d threads, %d pinned slots of %zu MiB per device\n", __func__, n_threads, n_slots, slot_size/1024/1024);
#else
        GGML_UNUSED(model);
        GGML_UNUSED(backends);
        GGML_UNUSED(n_slots);
        LLAMA_LOG_WARN("%s: direct I/O is not supported on this platform, the experts are read through mmap\n", __func__);
#endif
    }

    ~moe_cache_reader() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : workers) {
            t.join();
        }
        // the backends may already be freed, the events belong to the devices
        for (auto & [backend, st] : stages) {
            for (slot & s : st.slots) {
                if (s.event) {
                    if (s.busy) {
                        ggml_backend_event_synchronize(s.event);
                    }
                    ggml_backend_event_free(s.event);
                }
            }
        }
#ifdef _WIN32
        for (const file & f : files) {
            CloseHandle(f.fd);
        }
#endif
    }

    const file * find(const uint8_t * p, size_t size) const {
        for (const file & f : files) {
            if (p >= f.addr && p + size <= f.addr + f.size) {
                return &f;
            }
        }
        return nullptr;
    }

    // a short read continues at an aligned offset
    static bool read_piece(const piece & p) {
#if defined(__linux__) || defined(_WIN32)
        size_t done = 0;
        while (done < p.n_need) {
#ifdef _WIN32
            const uint64_t offs = p.offs + done;
            OVERLAPPED ov = {};
            ov.Offset     = (DWORD) offs;
            ov.OffsetHigh = (DWORD) (offs >> 32);
            ov.hEvent     = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (ov.hEvent == nullptr) {
                return false;
            }
            DWORD n = 0;
            const bool res = (ReadFile(p.fd, p.buf + done, (DWORD) (p.size - done), nullptr, &ov) || GetLastError() == ERROR_IO_PENDING) &&
                GetOverlappedResult(p.fd, &ov, &n, TRUE);
            CloseHandle(ov.hEvent);
            if (!res || n == 0) {
                return false;
            }
#else
            const ssize_t n = pread(p.fd, p.buf + done, p.size - done, (off_t) (p.offs + done));
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                return false;
            }
#endif
            if (done + (size_t) n >= p.n_need) {
                break;
            }
            const size_t next = (done + (size_t) n) & ~(p.align - 1);
            if (next <= done) {
                return false;
            }
            done = next;
        }
        return true;
#else
        GGML_UNUSED(p);
        return false;
#endif
    }

    void worker() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv_work.wait(lock, [this] { return stop || n_taken < n_ready; });
            if (stop) {
                return;
            }
            const size_t i = n_taken++;
            const piece p = pieces[i];
            lock.unlock();
            const bool res = read_piece(p);
            lock.lock();
            state[i] = res ? 1 : 2;
            cv_done.notify_all();
        }
    }

    // the ranges outside of the mappings with direct I/O are uploaded from their source
    void upload(ggml_backend_t backend, const std::vector<range> & ranges) {
        const auto it = stages.find(backend);
        if (!ok || it == stages.end()) {
            for (const range & r : ranges) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
            }
            return;
        }
        stage & st = it->second;

        // the workers are idle between uploads
        pieces.clear();
        for (const range & r : ranges) {
            const file * f = find(r.src, r.size);
            if (f == nullptr) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
                continue;
            }
            for (size_t done = 0; done < r.size; ) {
                const size_t offs   = (r.src - f->addr) + done;
                const size_t skew   = offs & (f->align - 1);
                const size_t n      = std::min(r.size - done, slot_size - skew);
                const size_t n_read = GGML_PAD(skew + n, f->align);
                const size_t start  = offs - skew;
                pieces.push_back({ f->fd, start, n_read, std::min(n_read, f->size - start), f->align, nullptr, r.dst, r.offs + done, r.src + done, skew, n });
                done += n;
            }
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            state.assign(pieces.size(), 0);
            n_ready = 0;
            n_taken = 0;
        }

        // keep up to n_slots reads in flight, a slot is reused once the upload from it is done
        size_t n_disp = 0;
        for (size_t i = 0; i < pieces.size(); ++i) {
            while (ok && n_disp < pieces.size() && n_disp < i + st.slots.size()) {
                slot & s = st.slots[(st.next + n_disp) % st.slots.size()];
                if (s.busy) {
                    if (s.event) {
                        ggml_backend_event_synchronize(s.event);
                    } else {
                        ggml_backend_synchronize(backend);
                    }
                    s.busy = false;
                }
                pieces[n_disp].buf = s.data;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    n_ready = ++n_disp;
                }
                cv_work.notify_one();
            }

            const piece & p = pieces[i];
            if (p.buf != nullptr) {
                std::unique_lock<std::mutex> lock(mutex);
                cv_done.wait(lock, [&] { return state[i] != 0; });
                if (state[i] == 2 && ok) {
                    LLAMA_LOG_WARN("%s: direct I/O read failed, reading the experts through mmap from now on\n", __func__);
                    ok = false;
                }
            }
            if (p.buf != nullptr && state[i] == 1) {
                ggml_backend_tensor_set_async(backend, p.dst, p.buf + p.skew, p.dst_offs, p.n);
                slot & s = st.slots[(st.next + i) % st.slots.size()];
                if (s.event) {
                    ggml_backend_event_record(s.event, backend);
                }
                s.busy = true;
                bytes += p.n;
            } else {
                ggml_backend_tensor_set_async(backend, p.dst, p.src, p.dst_offs, p.n);
            }
        }

        st.next = (st.next + n_disp) % st.slots.size();
    }
};

}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_lru lru;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        ggml_tensor * pred_ids = nullptr;   // i31: [k_la, n_tokens] predicted experts for layer il + 1
        ggml_tensor * route_bias = nullptr; // [n_expert] F32 GPU tensor for Deterministic Cache-Aware Routing
        std::vector<float> route_bias_host;
        ggml_tensor * weights_src = nullptr; // [1, n_used, n_tokens] router weights for weight-aware dynamic skip
        ggml_tensor * renorm_dev  = nullptr; // [1, 1, 8] F32 GPU tensor for surviving-weight renormalization
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        llama_moe_cache_scales scales;
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    // LLAMA_MOE_CACHE_TIMERS=1: wall time of each step of copy(), per ubatch, logged at exit (i12.1 measurement build)
    // between = from the end of one layer's copy() to the start of the next layer's in the same ubatch: the CPU part of
    // the graph (CPU-miss matmuls) plus scheduling; sync = waiting for the GPU to finish everything up to the router
    struct timers {
        double scan = 0, sync = 0, plan = 0, prefetch = 0, upload = 0, evict = 0, between = 0; // seconds
        size_t ubatches = 0, layers = 0, prefetch_bytes = 0;
        size_t faults = 0; // i14.1: process page faults (soft + hard) between consecutive copy() calls, charged to this bucket
    };
    size_t tm_last_faults = 0;
    const bool timing = [] { const char * v = getenv("LLAMA_MOE_CACHE_TIMERS"); return v != nullptr && atoi(v) != 0; }();
    timers tm_small, tm_large;
    int32_t tm_last_il = -1;
    std::chrono::steady_clock::time_point tm_last_exit;

    // i14: one I/O worker for the CPU-miss prefetch and the evict of uploaded experts in generation-sized ubatches
    // (LLAMA_MOE_CACHE_ASYNC=0 keeps both synchronous, as i12)
    const bool async_io = [] { const char * v = getenv("LLAMA_MOE_CACHE_ASYNC"); return v == nullptr || atoi(v) != 0; }();
    struct io_job {
        bool evict;
        llama_memory_ranges mr;
        std::chrono::steady_clock::time_point pushed;
        // i16: copies into pinned staging (dst, src); done is set and *outstanding decremented when they are complete
        std::vector<std::pair<uint8_t *, llama_memory_range>> stage;
        std::shared_ptr<std::atomic<bool>> done;
        std::atomic<int> * outstanding = nullptr;
        int arm = -1; // i18: A/B arm of the token that pushed it (generation only), -1 otherwise
        bool cached = false; // i20: filter resident ranges, then read the cold ones with buffered ReadFile
    };
    // i15: LLAMA_MOE_CACHE_IO_THREADS = number of I/O workers (default 1); with several, the CPU-miss prefetch of each
    // expert tensor is its own job, so reads of one layer run at queue depth > 1
    const int io_n_threads = [] { const char * v = getenv("LLAMA_MOE_CACHE_IO_THREADS"); const int n = v ? atoi(v) : 1; return n < 1 ? 1 : (n > 16 ? 16 : n); }();
    std::vector<std::thread> io_threads;
    std::mutex              io_mutex;
    std::condition_variable io_cv;
    std::deque<io_job>      io_jobs;
    bool                    io_stop = false;
    double                  io_prefetch_s = 0, io_evict_s = 0; // worker-side time, under io_mutex
    double                  io_prefetch_lat_s = 0;             // push-to-done of the prefetch jobs (queueing + read)
    size_t                  io_n_prefetch = 0, io_n_evict = 0;
    double                  io_stage_s = 0;
    size_t                  io_n_stage = 0;

    // i16: deferred uploads. A fill of a one-token ubatch is computed on the CPU this token (its slot is reserved), a worker
    // copies it from the mmap into pinned staging, and the next copy() of the layer uploads it from there without the
    // pageable-memory staging copy on this thread. LLAMA_MOE_CACHE_DEFER=1 enables it; LLAMA_MOE_CACHE_AB=N alternates
    // on/off in blocks of N generated tokens and logs both arms (needs LLAMA_MOE_CACHE_TIMERS=1 for the timing part)
    const int  ab_block  = [] { const char * v = getenv("LLAMA_MOE_CACHE_AB"); return v ? std::max(0, atoi(v)) : 0; }();
    // i23.1: LLAMA_MOE_CACHE_AB_FLIP=1 inverts the per-request parity, so a pair of runs (0 and 1) gives every request both orders
    const int  ab_flip   = [] { const char * v = getenv("LLAMA_MOE_CACHE_AB_FLIP"); return v != nullptr && atoi(v) != 0 ? 1 : 0; }();
    const bool defer_env = [] { const char * v = getenv("LLAMA_MOE_CACHE_DEFER"); return v != nullptr && atoi(v) != 0; }();
    struct defer_stage {
        ggml_backend_buffer_ptr buf;
        uint8_t * base = nullptr;
        size_t    cap  = 0;           // per half
        size_t    used[2] = {0, 0};
        int64_t   tok[2]  = {-1, -1}; // generated token that last reset the half
        std::atomic<int> outstanding[2];
    };
    std::vector<std::unique_ptr<defer_stage>> dstages; // per device, null if none
    struct pending {
        int32_t e, s, key;
        std::vector<uint8_t *> ptr; // per expert tensor of the layer
        std::shared_ptr<std::atomic<bool>> done;
        int     half = 0;   // staging half the copy went to
        int64_t tok  = -1;  // ds.tok[half] when the copy was queued
        bool    early = false; // i27: already uploaded from staging by another device's copy()
    };
    // i27: LLAMA_MOE_CACHE_EARLY_COMMIT=1 - in a one-token ubatch, copy() of a layer on one device uploads the staged
    // deferred fills of the OTHER device's layers right away, on that device's stream, while that device is idle; the
    // owning layer's commit then keeps the bookkeeping and skips the upload. A/B bit 16384.
    const bool early_env = [] { const char * v = getenv("LLAMA_MOE_CACHE_EARLY_COMMIT"); return v != nullptr && atoi(v) != 0; }();
    bool   early_on = false;
    size_t n_commit_early = 0, n_commit_late = 0;
    std::vector<std::vector<pending>> pend; // per layer
    int64_t tok_gen  = 0;     // one-token ubatches so far
    int32_t last_il_any = -1;
    bool    ubatch_signalled = false; // llama_context calls begin_ubatch() before each ubatch (looped layers revisit il)
    bool    ubatch_started   = false;
    int64_t gen_run  = 0;     // consecutive one-token ubatches
    bool    defer_on = false; // arm of the current token
    size_t  n_deferred = 0, n_commit_staged = 0, n_commit_fallback = 0, n_commit_stale = 0, n_defer_full = 0;
    size_t  n_commit_reused = 0; // commits whose staging half had been reused (uploaded from the mmap)

    // A/B bookkeeping: token period = layer-0 entry to the next layer-0 entry of consecutive one-token ubatches
    struct arm_stats {
        std::vector<double> periods; // s
        double upload = 0, prefetch = 0, between = 0, sum = 0; // s
        size_t faults = 0;
    };
    arm_stats arms[2]; // [0] off, [1] on
    std::vector<std::pair<double, int>> blocks; // per block: summed period, count
    bool    ab_prev_valid = false;
    bool    ab_prev_arm   = false;
    int64_t ab_prev_tok   = 0;
    std::chrono::steady_clock::time_point ab_prev_start;
    timers ab_snap; // tm_small at the last boundary

    // i17: in the on arm the I/O worker takes prefetch and staging jobs before evicts (evicts only when nothing else waits)
    std::atomic<bool> worker_prio{false};
    // i28: LLAMA_MOE_CACHE_IO_AUX=1 - a second I/O thread runs the staging copies and evicts while aux_on is set, and
    // the main worker then runs only prefetch jobs. A/B bit 32768. Counters: push-to-pick and a per-job fit
    // service = a + b x MiB for prefetch jobs, by arm.
    const bool aux_env = [] { const char * v = getenv("LLAMA_MOE_CACHE_IO_AUX"); return v != nullptr && atoi(v) != 0; }();
    std::atomic<bool> aux_on{false};
    bool   aux_started = false;
    double pick_lat_s[2] = {0, 0}; size_t pick_n[2] = {0, 0};
    double fit_n[2] = {0, 0}, fit_x[2] = {0, 0}, fit_y[2] = {0, 0}, fit_xx[2] = {0, 0}, fit_xy[2] = {0, 0};
    std::atomic<bool> worker_prio2{false}; // i18.2 (A/B bit 8): prefetch jobs first, then staging copies, then evicts
    // i17: robust A/B judging and the slow-token log
    // i16.1: arm fix - blocks count from the start of each request (gen_run) and the order flips every request, so every
    // in-request position gets both arms; LLAMA_MOE_CACHE_AB_WHAT selects what the arm switches (1 defer, 2 prio, 3 both)
    struct tok_rec { int64_t req; int64_t pos_block; bool arm; double period; };
    std::vector<tok_rec> tok_periods;  // every counted token (position > 2 in its request)
    int64_t req_n = 0;                 // requests seen (a non-generation ubatch after generation starts a new one)
    int64_t ab_prev_req = 0, ab_prev_pos = 0;
    bool    ab_prev_gen = false;       // the previous ubatch was a one-token ubatch (its period can be measured)
    const int ab_what = [] { const char * v = getenv("LLAMA_MOE_CACHE_AB_WHAT"); const int w = v ? atoi(v) : 1; return w < 1 || w > 65535 ? 1 : w; }();
    // i25: LLAMA_MOE_CACHE_WS_FLOOR_MIB=F - at each request start the process gets a hard working-set maximum of
    // working set + available - F, so about F MiB of RAM stays available (excess pages go to standby, still cached).
    // A/B bit 2048, per request like i24 (the cap is process-wide); the off arm removes the cap.
    const int64_t ws_floor_mib = [] { const char * v = getenv("LLAMA_MOE_CACHE_WS_FLOOR_MIB"); return v ? std::max(0LL, atoll(v)) : 0LL; }();
    size_t ws_cap_set = 0, ws_cap_fail = 0; double ws_cap_ms = 0, ws_avail_sum[2] = {0, 0}; size_t ws_avail_n[2] = {0, 0};
    int    req_arm_floor = 0; // arm of the current request for the floor
    int64_t ws_floor_req = -1;
    // i24: LLAMA_MOE_CACHE_PROMPT_ASYNC=1 - prompt ubatches (n_tok > 8) send their CPU-miss prefetch and their evicts to the
    // I/O worker like one-token ubatches do, instead of blocking the caller. A/B bit 1024: the arm is per request (on, off,
    // off, on by request number, inverted by AB_FLIP). Wall time of each large ubatch is summed per arm.
    const bool prompt_async_env = [] { const char * v = getenv("LLAMA_MOE_CACHE_PROMPT_ASYNC"); return v != nullptr && atoi(v) != 0; }();
    bool   prompt_async_on = false;
    bool   lg_prev = false; int lg_prev_arm = 0;
    std::chrono::steady_clock::time_point lg_prev_start;
    double lg_sum[2] = {0, 0}; size_t lg_n[2] = {0, 0};
    std::vector<std::pair<int64_t, std::pair<int, double>>> lg_recs; // (request, (arm, seconds))
    // i22: the shared expert in the GPU split of the cached experts, so it runs while the CPU computes the misses
    const bool shexp_env = [] { const char * v = getenv("LLAMA_MOE_CACHE_SHEXP_EARLY"); return v != nullptr && atoi(v) != 0; }();
    ggml_tensor * early_expand = nullptr;
    int  shexp_pred = -1;           // arm predicted at the last one-token graph build, -1 none
    size_t shexp_pred_ok = 0, shexp_pred_bad = 0, shexp_graphs[2] = {0, 0};
    // i21: A/B bit 128 switches work stealing in the one-token expert matmul (GGML_MMID_STEAL) per token, through the CPU
    // backend's proc address; outside the A/B the env decides
    void (*mmid_set_steal)(int) = [] {
        ggml_backend_reg_t reg = ggml_backend_reg_by_name("CPU");
        return reg ? (void (*)(int)) ggml_backend_reg_get_proc_address(reg, "ggml_cpu_mmid_set_steal") : nullptr;
    }();
    size_t io_fast_jobs[2] = {0, 0}, io_cold_jobs[2] = {0, 0}; // i21 rider: prefetch jobs under / over 0.2 ms, by arm
    // i18.5 (LOSSY): LLAMA_MOE_CACHE_SKIP_RANK=R - a CPU-miss expert whose best rank among the ubatch's tokens is R or
    // worse (0 = highest router weight) is dropped: it reads a zero slot on the device and is not computed on the CPU,
    // so it contributes nothing and costs no read. Cached experts and deferred uploads are never dropped. A/B bit 32.
    // i29a / i30 Gate 0: LLAMA_MOE_CACHE_SKIP_RANK=all drops all CPU misses (skip_rank = 0, VRAM-only); 0 stays off.
    const int skip_rank = [] {
        const char * v = getenv("LLAMA_MOE_CACHE_SKIP_RANK");
        if (!v || !*v) { return -1; }
        if (strcmp(v, "all") == 0) { return 0; }
        const int r = atoi(v);
        return r > 0 ? r : -1;
    }();
    bool skip_on = false;
    std::vector<int8_t>  min_rank;   // [n_expert] best rank of the expert in the current ubatch, 127 if not selected
    std::vector<uint8_t> skip_mark;  // [n_expert] 1 if the expert is dropped in the current layer
    size_t n_skipped_arm[2] = {0, 0}, n_cpu_arm[2] = {0, 0}; // dropped / CPU-miss experts in one-token ubatches, by arm
    size_t n_skipped_total = 0, n_cpu_total = 0;
    // i18: LLAMA_MOE_CACHE_PF_COLD=N - skip the CPU-miss prefetch of experts the CPU split touched in the last N tokens
    // (their pages are likely still resident); on by itself with N > 0, or on the A/B arm with LLAMA_MOE_CACHE_AB_WHAT bit 4
    const int pf_cold_n = [] { const char * v = getenv("LLAMA_MOE_CACHE_PF_COLD"); return v ? std::max(0, atoi(v)) : 0; }();
    bool   pf_cold_on = false;
    // i19: LLAMA_MOE_CACHE_PF_WS=1 - before the worker prefetch, drop the CPU-miss ranges whose sampled pages (first,
    // middle, last) are already in the working set: PrefetchVirtualMemory would only walk them. A/B bit 16.
    const bool pf_ws_env = [] { const char * v = getenv("LLAMA_MOE_CACHE_PF_WS"); return v != nullptr && atoi(v) != 0; }();
    bool   pf_ws_on = false;
    // i20: LLAMA_MOE_CACHE_PF_READ=K - the CPU-miss ranges of a generation token are cut into <= 512 KiB pieces and spread
    // over K worker jobs; each job drops its resident ranges (working-set query on the worker) and reads the cold ones
    // through the file cache with buffered ReadFile, K in parallel. A/B bit 64.
    const int pf_read_k = [] { const char * v = getenv("LLAMA_MOE_CACHE_PF_READ"); return v ? std::max(0, std::min(16, atoi(v))) : 0; }();
    bool   pf_read_on = false;
    size_t io_cold_read_bytes[2] = {0, 0}; // under io_mutex
    size_t pf_ws_skipped[2] = {0, 0}, pf_ws_checked[2] = {0, 0}; // bytes, by arm (generation tokens)
    std::vector<uint8_t> ws_resident;
    std::vector<std::vector<int64_t>> last_cpu_tok; // [layer][expert] generated token that last computed it on the CPU
    // i31: cross-layer quasi-hidden-state lookahead prefetch (100% lossless, prefetch-only)
    const int32_t lookahead_k    = [] { const char * v = getenv("LLAMA_MOE_CACHE_LOOKAHEAD"); return v ? std::max(0, std::min(64, atoi(v))) : 0; }();
    const int32_t lookahead_dist = [] { const char * v = getenv("LLAMA_MOE_CACHE_LOOKAHEAD_DIST"); return v ? std::max(1, std::min(3, atoi(v))) : 1; }();
    // Deterministic Cache-Aware Routing (near-lossless): LLAMA_MOE_CACHE_ROUTE_BIAS=alpha (e.g. 0.05..1.00)
    const float   route_bias_alpha = [] { const char * v = getenv("LLAMA_MOE_CACHE_ROUTE_BIAS"); return v && *v ? std::max(0.0f, (float) atof(v)) : 0.0f; }();
    // Router-Weight-Aware Dynamic Expert Skip + Surviving-Weight Renormalization: LLAMA_MOE_CACHE_SKIP_WT=tau (e.g. 0.25..0.55)
    // Drops a CPU-miss expert if for every token selecting it, w < tau * w_max (never drops rank 0 or VRAM hits), and renormalizes surviving weights.
    const float   skip_wt_ratio    = [] { const char * v = getenv("LLAMA_MOE_CACHE_SKIP_WT"); return v && *v ? std::max(0.0f, (float) atof(v)) : 0.0f; }();
    std::vector<float> weights_buf;
    std::vector<float> max_rel_w;
    const bool    lookahead_dry  = [] { const char * v = getenv("LLAMA_MOE_CACHE_LOOKAHEAD_DRY"); return v != nullptr && atoi(v) != 0; }();
    std::vector<int32_t> pred_ids_buf;
    std::vector<std::vector<int64_t>> la_pred_tok;   // [layer][expert] tok_gen when predicted by layer il - 1
    std::vector<std::vector<int64_t>> la_pushed_tok; // [layer][expert] tok_gen when prefetched by layer il - 1
    size_t la_cold_total = 0, la_cold_hit = 0, la_pred_cold = 0, la_pushed_bytes = 0, la_dup_skipped = 0;
    double io_prefetch_arm_s[2] = {0, 0};            // worker prefetch time by arm of the pushing token, under io_mutex
    size_t io_n_prefetch_arm[2] = {0, 0};
    double io_prefetch_lat_arm_s[2] = {0, 0}, io_stage_lat_arm_s[2] = {0, 0}; // push-to-done, by arm, under io_mutex
    size_t io_n_stage_arm[2] = {0, 0};
    double defer_spin_s = 0; // main thread waiting for a staging half to drain
    size_t pf_skipped_bytes[2] = {0, 0}, pf_pushed_bytes[2] = {0, 0}; // CPU-miss ranges skipped / pushed, by arm
    bool defer_sel = false;            // deferral is active for the current token
    // LLAMA_MOE_CACHE_TOKLOG=path: one CSV line per generated token (including tokens #1 and #2)
    FILE * toklog = [] { const char * v = getenv("LLAMA_MOE_CACHE_TOKLOG"); FILE * f = v && *v ? fopen(v, "w") : nullptr;
        if (f) { fprintf(f, "req,pos,arm,period_ms,sync_ms,prefetch_ms,upload_ms,evict_ms,between_ms,rest_ms,faults,fills,cpu_misses,io_qmax,max_between_ms,max_between_layer,kernel_ms\n"); }
        return f; }();
    size_t  tok_fills_n = 0, tok_cpu_n = 0;             // misses of the current token (before deferral)
    // i23.1: LLAMA_MOE_CACHE_STALL_LOG=1 - a one-token layer gap over 250 ms logs memory state (at token begin and now),
    // kernel ms over the gap and the I/O worker's job in flight
    const bool stall_log = [] { const char * v = getenv("LLAMA_MOE_CACHE_STALL_LOG"); return v != nullptr && atoi(v) != 0; }();
    double stall_avail0 = 0, stall_cache0 = 0, stall_ws0 = 0, stall_kern_exit = 0;
    std::atomic<int>     wk_kind{0};   // 0 idle, 1 prefetch, 2 evict, 3 stage, 4 cached read
    std::atomic<size_t>  wk_bytes{0};
    std::atomic<int64_t> wk_t0{0};     // steady_clock ns at job start
    size_t n_stalls = 0;
    double  tok_max_between = 0;                        // largest single-layer gap of the current token, s
    int32_t tok_max_between_il = -1;
    size_t  io_qmax = 0;                                // longest I/O queue since the last token, under io_mutex
    size_t  n_slow_logged = 0;
    double  tok_last_kern = -1; // i18: process kernel CPU time (ms) at the last token boundary
    static bool ab_arm_of(size_t b) { return b % 4 == 0 || b % 4 == 3; } // blocks on, off, off, on, ...

    // a new ubatch starts: A/B accounting and the CSV line of the token that just ended, then the arm of this one
    void on_new_ubatch(int64_t n_tok, std::chrono::steady_clock::time_point t) {
        on_new_ubatch_inner(n_tok, t);
        skip_on = skip_rank >= 0 && ((ab_block > 0 && (ab_what & 32)) ? (n_tok <= 8 && defer_on) : true);
    }

    void on_new_ubatch_inner(int64_t n_tok, std::chrono::steady_clock::time_point t) {
        const bool measure = timing && (ab_block > 0 || toklog != nullptr);
        if (measure) {
            if (n_tok == 1 && ab_prev_gen) {
                const double per    = std::chrono::duration<double>(t - ab_prev_start).count();
                const double phases = (tm_small.scan + tm_small.sync + tm_small.plan + tm_small.prefetch + tm_small.upload + tm_small.evict + tm_small.between)
                                    - (ab_snap.scan + ab_snap.sync + ab_snap.plan + ab_snap.prefetch + ab_snap.upload + ab_snap.evict + ab_snap.between);
                size_t qmax;
                {
                    std::lock_guard<std::mutex> lock(io_mutex);
                    qmax = io_qmax;
                }
                const size_t faults = tm_small.faults - ab_snap.faults;
                if (toklog) {
                    const double kern = llama_process_kernel_ms();
                    fprintf(toklog, "%lld,%lld,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%zu,%zu,%zu,%zu,%.3f,%d,%.3f\n",
                        (long long) ab_prev_req, (long long) ab_prev_pos, ab_prev_arm ? 1 : 0, per*1000.0,
                        (tm_small.sync - ab_snap.sync)*1000.0, (tm_small.prefetch - ab_snap.prefetch)*1000.0,
                        (tm_small.upload - ab_snap.upload)*1000.0, (tm_small.evict - ab_snap.evict)*1000.0,
                        (tm_small.between - ab_snap.between)*1000.0, (per - phases)*1000.0, faults, tok_fills_n, tok_cpu_n, qmax,
                        tok_max_between*1000.0, tok_max_between_il, tok_last_kern >= 0 ? kern - tok_last_kern : 0.0);
                    tok_last_kern = kern;
                }
                if (ab_block > 0 && ab_prev_valid) {
                    arm_stats & a = arms[ab_prev_arm ? 1 : 0];
                    a.periods.push_back(per);
                    a.upload   += tm_small.upload   - ab_snap.upload;
                    a.prefetch += tm_small.prefetch - ab_snap.prefetch;
                    a.between  += tm_small.between  - ab_snap.between;
                    a.sum      += phases;
                    a.faults   += faults;
                    tok_periods.push_back({ ab_prev_req, (ab_prev_pos - 1)/ab_block, ab_prev_arm, per });
                    if (per > 0.150 && n_slow_logged < 200) {
                        n_slow_logged++;
                        LLAMA_LOG_INFO("llama_moe_cache: slow token (request %lld, #%lld, %s): %.1f ms = sync %.1f, prefetch %.1f, upload %.1f, "
                            "evict %.1f, between %.1f (max %.1f at layer %d), rest %.1f; faults %zu, fills %zu, CPU misses %zu, io queue max %zu\n",
                            (long long) ab_prev_req, (long long) ab_prev_pos, ab_prev_arm ? "on" : "off", per*1000.0,
                            (tm_small.sync - ab_snap.sync)*1000.0, (tm_small.prefetch - ab_snap.prefetch)*1000.0,
                            (tm_small.upload - ab_snap.upload)*1000.0, (tm_small.evict - ab_snap.evict)*1000.0,
                            (tm_small.between - ab_snap.between)*1000.0, tok_max_between*1000.0, tok_max_between_il,
                            (per - phases)*1000.0, faults, tok_fills_n, tok_cpu_n, qmax);
                    }
                }
            }
            ab_snap       = tm_small;
            ab_prev_start = t;
        }
        tok_fills_n = tok_cpu_n = 0;
        tok_max_between = 0;
        tok_max_between_il = -1;
        if (stall_log && n_tok == 1) {
            llama_mem_state(stall_avail0, stall_cache0, stall_ws0);
            if (ws_floor_mib > 0) {
                ws_avail_sum[req_arm_floor] += stall_avail0;
                ws_avail_n[req_arm_floor]++;
            }
        }
        {
            std::lock_guard<std::mutex> lock(io_mutex);
            io_qmax = io_jobs.size();
        }
        if (lg_prev) {
            const double d = std::chrono::duration<double>(t - lg_prev_start).count();
            lg_sum[lg_prev_arm] += d;
            lg_n[lg_prev_arm]++;
            lg_recs.push_back({ req_n, { lg_prev_arm, d } });
            lg_prev = false;
        }
        if (n_tok > 8 && gen_run > 0) {
            req_n++; // generation ended: the next prompt is a new request
            tok_gen += pf_cold_n + 1; // i18.2: the prompt's reads churn RAM, so no stamp counts as recent across requests
            gen_run = 0;
        }
        // i25.3: the floor is refreshed at every request start, also when the whole prompt is <= 8 tokens
        if (ws_floor_mib > 0 && ws_floor_req != req_n) {
            ws_floor_req = req_n;
            const bool fab = ab_block > 0 && (ab_what & 2048);
            const bool farm = fab ? ab_arm_of((size_t) req_n) != (bool) ab_flip : true;
            req_arm_floor = farm ? 1 : 0;
            const auto t0 = std::chrono::steady_clock::now();
            bool ok;
            if (farm) {
                double av, ca, ws;
                llama_mem_state(av, ca, ws);
                const double cap_gib = ws + av - ws_floor_mib/1024.0;
                ok = cap_gib > 4.0 && llama_ws_hard_max((size_t) (cap_gib*1073741824.0));
                if (timing) {
                    double pws, pb;
                    llama_mem_private(pws, pb);
                    LLAMA_LOG_INFO("llama_moe_cache: request %lld mem: working set %.2f GiB (private %.2f, mapped %.2f), "
                        "private bytes %.2f GiB, avail %.2f GiB, sys cache %.2f GiB -> cap %.2f GiB\n",
                        (long long) req_n, ws, pws, ws - pws, pb, av, ca, cap_gib);
                }
            } else {
                ok = llama_ws_hard_max(0);
            }
            (ok ? ws_cap_set : ws_cap_fail)++;
            ws_cap_ms += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()*1000.0;
        }
        if (n_tok <= 8) {
            tok_gen++;
            gen_run++;
            if (ab_block > 0) {
                // blocks from the start of the request, order on-off-off-on, flipped on odd requests
                defer_on = ab_arm_of((size_t) ((gen_run - 1)/ab_block)) != (bool) ((req_n + ab_flip) & 1);
            } else {
                defer_on = defer_env;
            }
            defer_sel = (ab_block > 0 && (ab_what & 1)) ? defer_on : defer_env;
            worker_prio.store(defer_on && ab_block > 0 && (ab_what & 2), std::memory_order_relaxed);
            worker_prio2.store(defer_on && ab_block > 0 && (ab_what & 8), std::memory_order_relaxed);
            {
                const bool a = (ab_block > 0 && (ab_what & 32768)) ? defer_on : aux_env;
                if (a != aux_on.load(std::memory_order_relaxed)) {
                    aux_on.store(a, std::memory_order_relaxed);
                    io_cv.notify_all();
                }
            }
            pf_cold_on = pf_cold_n > 0 && ((ab_block > 0 && (ab_what & 4)) ? defer_on : true);
            early_on   = (ab_block > 0 && (ab_what & 16384)) ? defer_on : early_env;
            pf_ws_on   = (ab_block > 0 && (ab_what & 16)) ? defer_on : pf_ws_env;
            pf_read_on = pf_read_k > 0 && ((ab_block > 0 && (ab_what & 64)) ? defer_on : true);
            if (mmid_set_steal && ab_block > 0 && (ab_what & 128)) {
                mmid_set_steal(defer_on ? 1 : 0);
            }
            if (ab_block > 0 && (ab_what & 256) && shexp_pred >= 0) {
                (shexp_pred == (int) defer_on ? shexp_pred_ok : shexp_pred_bad)++;
                shexp_pred = -1;
            }
            ab_prev_valid = n_tok == 1 && gen_run > 2; // the A/B statistic skips the first two tokens of each request
            ab_prev_arm   = defer_on;
            ab_prev_tok   = tok_gen;
            ab_prev_req   = req_n;
            ab_prev_pos   = gen_run;
            ab_prev_gen   = n_tok == 1;
        } else {
            const bool ab = ab_block > 0 && (ab_what & 1024);
            const bool arm = ab ? ab_arm_of((size_t) req_n) != (bool) ab_flip : prompt_async_env;
            prompt_async_on = arm;
            lg_prev = true; lg_prev_arm = arm ? 1 : 0; lg_prev_start = t;
            ab_prev_valid = false;
            ab_prev_gen   = false;
            defer_sel     = false;
            early_on      = false;
            pf_cold_on    = false;
            worker_prio.store(false, std::memory_order_relaxed);
            if (mmid_set_steal && ab_block > 0 && (ab_what & 128)) {
                mmid_set_steal(0);
            }
        }
    }

    void init_defer() {
        pend.resize(layers.size());
        const size_t ne = n_expert_model > 0 ? (size_t) n_expert_model : 1024;
        last_cpu_tok.assign(layers.size(), std::vector<int64_t>(ne, -1));
        if (lookahead_k > 0) {
            la_pred_tok.assign(layers.size(), std::vector<int64_t>(ne, -1));
            la_pushed_tok.assign(layers.size(), std::vector<int64_t>(ne, -1));
        }
        if (!defer_env && ab_block == 0) {
            return;
        }
        size_t cap = (size_t) 64 << 20;
        if (const char * v = getenv("LLAMA_MOE_CACHE_DEFER_MIB"); v != nullptr && *v != '\0') {
            cap = (size_t) std::max(8LL, atoll(v)) << 20;
        }
        dstages.resize(devices.size());
        for (size_t id = 0; id < devices.size(); ++id) {
            if (!devices[id].buf) {
                continue;
            }
            ggml_backend_buffer_type_t hbt = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(devices[id].backend));
            if (hbt == nullptr) {
                continue;
            }
            auto ds = std::make_unique<defer_stage>();
            ds->buf.reset(ggml_backend_buft_alloc_buffer(hbt, 2*cap + 4096));
            if (!ds->buf) {
                continue;
            }
            ds->base = (uint8_t *) GGML_PAD((uintptr_t) ggml_backend_buffer_get_base(ds->buf.get()), 4096);
            ds->cap  = cap;
            ds->outstanding[0] = 0;
            ds->outstanding[1] = 0;
            dstages[id] = std::move(ds);
        }
        LLAMA_LOG_INFO("llama_moe_cache: deferred uploads through 2 x %zu MiB pinned staging per GPU (%s)\n", cap >> 20,
            ab_block > 0 ? "A/B blocks" : "on");
    }

    void worker_push(bool evict, llama_memory_ranges && mr) {
        {
            std::lock_guard<std::mutex> lock(io_mutex);
            if (io_threads.empty()) {
                for (int i = 0; i < std::max(io_n_threads, pf_read_k); ++i) {
                    io_threads.emplace_back([this] { worker_loop(0); });
                }
                if (aux_env || (ab_block > 0 && (ab_what & 32768))) {
                    io_threads.emplace_back([this] { worker_loop(2); });
                }
            }
            io_jobs.push_back({ evict, std::move(mr), std::chrono::steady_clock::now(), {}, nullptr, nullptr,
                ab_prev_gen ? (defer_on ? 1 : 0) : -1 });
            io_qmax = std::max(io_qmax, io_jobs.size());
        }
        io_cv.notify_all();
    }

    void worker_push_cached(llama_memory_ranges && mr) {
        {
            std::lock_guard<std::mutex> lock(io_mutex);
            if (io_threads.empty()) {
                for (int i = 0; i < std::max(io_n_threads, pf_read_k); ++i) {
                    io_threads.emplace_back([this] { worker_loop(0); });
                }
                if (aux_env || (ab_block > 0 && (ab_what & 32768))) {
                    io_threads.emplace_back([this] { worker_loop(2); });
                }
            }
            io_job j { false, std::move(mr), std::chrono::steady_clock::now(), {}, nullptr, nullptr, ab_prev_gen ? (defer_on ? 1 : 0) : -1 };
            j.cached = true;
            io_jobs.push_back(std::move(j));
            io_qmax = std::max(io_qmax, io_jobs.size());
        }
        io_cv.notify_all();
    }

    void worker_push_stage(std::vector<std::pair<uint8_t *, llama_memory_range>> && stage, std::shared_ptr<std::atomic<bool>> done,
            std::atomic<int> * outstanding) {
        outstanding->fetch_add(1);
        {
            std::lock_guard<std::mutex> lock(io_mutex);
            if (io_threads.empty()) {
                for (int i = 0; i < std::max(io_n_threads, pf_read_k); ++i) {
                    io_threads.emplace_back([this] { worker_loop(0); });
                }
                if (aux_env || (ab_block > 0 && (ab_what & 32768))) {
                    io_threads.emplace_back([this] { worker_loop(2); });
                }
            }
            io_jobs.push_back({ false, {}, std::chrono::steady_clock::now(), std::move(stage), std::move(done), outstanding,
                ab_prev_gen ? (defer_on ? 1 : 0) : -1 });
            io_qmax = std::max(io_qmax, io_jobs.size());
        }
        io_cv.notify_all();
    }

    void worker_loop(int role) {
        // role 0: any job (only prefetch jobs while aux_on and not stopping); role 2: staging copies and evicts while aux_on
        auto is_aux_job = [](const io_job & j) { return j.evict || !j.stage.empty(); };
        auto find = [&]() {
            const bool aux = aux_on.load(std::memory_order_relaxed) && !io_stop;
            if (role == 2) {
                if (!aux) {
                    return io_jobs.end();
                }
                for (auto j = io_jobs.begin(); j != io_jobs.end(); ++j) { if (is_aux_job(*j)) { return j; } }
                return io_jobs.end();
            }
            if (aux) {
                for (auto j = io_jobs.begin(); j != io_jobs.end(); ++j) { if (!is_aux_job(*j)) { return j; } }
                return io_jobs.end();
            }
            return io_jobs.begin();
        };
        for (;;) {
            io_job job;
            {
                std::unique_lock<std::mutex> lock(io_mutex);
                io_cv.wait(lock, [&] { return (io_stop && (role == 2 || io_jobs.empty())) || find() != io_jobs.end(); });
                if (io_stop && (role == 2 || io_jobs.empty())) {
                    return; // stop requested (the main worker drains the queue)
                }
                auto pick = find();
                if (role == 0 && !(aux_on.load(std::memory_order_relaxed) && !io_stop) && worker_prio2.load(std::memory_order_relaxed)) {
                    auto first_stage = io_jobs.end();
                    bool found = false;
                    for (auto j = io_jobs.begin(); j != io_jobs.end(); ++j) {
                        if (!j->evict && j->stage.empty()) {
                            pick = j;
                            found = true;
                            break;
                        }
                        if (!j->stage.empty() && first_stage == io_jobs.end()) {
                            first_stage = j;
                        }
                    }
                    if (!found && first_stage != io_jobs.end()) {
                        pick = first_stage;
                    }
                } else if (worker_prio.load(std::memory_order_relaxed)) {
                    for (auto j = io_jobs.begin(); j != io_jobs.end(); ++j) {
                        if (!j->evict) {
                            pick = j;
                            break;
                        }
                    }
                }
                job = std::move(*pick);
                io_jobs.erase(pick);
                if (!job.evict && job.stage.empty() && job.arm >= 0) {
                    pick_lat_s[job.arm] += std::chrono::duration<double>(std::chrono::steady_clock::now() - job.pushed).count();
                    pick_n[job.arm]++;
                }
            }
            auto wk_set = [&](int kind, size_t bytes) {
                if (stall_log) {
                    wk_bytes.store(bytes, std::memory_order_relaxed);
                    wk_t0.store(std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_relaxed);
                    wk_kind.store(kind, std::memory_order_release);
                }
            };
            auto mr_bytes = [](const llama_memory_ranges & mr) { size_t b = 0; for (const auto & r : mr) { b += r.size; } return b; };
            if (!job.stage.empty()) {
                if (stall_log) {
                    size_t b = 0;
                    for (const auto & c : job.stage) { b += c.second.size; }
                    wk_set(3, b);
                }
                const auto t0 = std::chrono::steady_clock::now();
                for (const auto & c : job.stage) {
                    memcpy(c.first, c.second.addr, c.second.size);
                }
                job.done->store(true, std::memory_order_release);
                job.outstanding->fetch_sub(1, std::memory_order_release);
                wk_set(0, 0);
                std::lock_guard<std::mutex> lock(io_mutex);
                io_stage_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                io_n_stage++;
                if (job.arm >= 0) {
                    io_stage_lat_arm_s[job.arm] += std::chrono::duration<double>(std::chrono::steady_clock::now() - job.pushed).count();
                    io_n_stage_arm[job.arm]++;
                }
                continue;
            }
            const size_t job_bytes = mr_bytes(job.mr);
            wk_set(job.evict ? 2 : job.cached ? 4 : 1, stall_log ? job_bytes : 0);
            const auto t0 = std::chrono::steady_clock::now();
            size_t cold_read = 0;
            if (job.evict) {
                llama_evict(job.mr);
            } else if (job.cached) {
                static thread_local std::vector<uint8_t> res;
                llama_ranges_resident(job.mr, res);
                size_t k = 0;
                for (size_t i = 0; i < job.mr.size(); ++i) {
                    if (!res[i]) {
                        job.mr[k++] = job.mr[i];
                    }
                }
                job.mr.resize(k);
                cold_read = llama_read_cached(job.mr);
            } else {
                llama_prefetch(std::move(job.mr));
            }
            const auto t1 = std::chrono::steady_clock::now();
            wk_set(0, 0);
            std::lock_guard<std::mutex> lock(io_mutex);
            (job.evict ? io_evict_s : io_prefetch_s) += std::chrono::duration<double>(t1 - t0).count();
            (job.evict ? io_n_evict : io_n_prefetch)++;
            if (!job.evict && job.arm >= 0) {
                (std::chrono::duration<double>(t1 - t0).count() < 0.0002 ? io_fast_jobs : io_cold_jobs)[job.arm]++;
                io_cold_read_bytes[job.arm] += cold_read;
                io_prefetch_arm_s[job.arm] += std::chrono::duration<double>(t1 - t0).count();
                io_prefetch_lat_arm_s[job.arm] += std::chrono::duration<double>(t1 - job.pushed).count();
                io_n_prefetch_arm[job.arm]++;
                {
                    const double x = job_bytes/1048576.0, y = std::chrono::duration<double>(t1 - t0).count()*1000.0;
                    fit_n[job.arm] += 1; fit_x[job.arm] += x; fit_y[job.arm] += y; fit_xx[job.arm] += x*x; fit_xy[job.arm] += x*y;
                }
            }
            if (!job.evict) {
                io_prefetch_lat_s += std::chrono::duration<double>(t1 - job.pushed).count();
            }
        }
    }

    void worker_stop() {
        {
            std::lock_guard<std::mutex> lock(io_mutex);
            io_stop = true;
        }
        io_cv.notify_all();
        for (auto & t : io_threads) {
            t.join();
        }
        io_threads.clear();
    }

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    ggml_backend_buffer_ptr d2h_pin_buf; // persistent pinned host buffer for fast D2H readback of ids/pred/weights
    uint8_t * d2h_pin_ptr = nullptr;
    size_t    d2h_pin_cap = 0;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    std::unique_ptr<moe_cache_reader> reader;
    std::vector<moe_cache_reader::range> uploads;

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // use counts of each (layer, expert) in generation-sized ubatches; LLAMA_MOE_CACHE_PROFILE_OUT accumulates them into a
    // file at exit, LLAMA_MOE_CACHE_PROFILE_IN prefills the cache (and warms RAM) from such a file at load
    int32_t n_expert_model = 0;
    std::vector<uint32_t> prof;

    // direct uploads: misses are read from the model files without buffering into pinned staging memory and uploaded from
    // there, instead of faulting the mmap pages in (and through the page cache); opt-in with LLAMA_MOE_CACHE_DIRECT=1
    struct staging {
        ggml_backend_buffer_ptr buf;
        uint8_t * base = nullptr; // 4096-aligned
        size_t    cap  = 0;
    };
    bool direct = false;
    std::vector<staging> stagings; // per device
    std::vector<llama_direct_op> dops;
    struct dst_of { ggml_tensor * bank; size_t off; size_t size; };
    std::vector<dst_of> ddsts;

    // reads the fills of layer l from disk into the device's staging and uploads them to the banks of g
    // async: the next copy() on this backend synchronizes before the staging is reused; returns false if direct reads fail
    bool upload_direct(group & g, const layer & l, ggml_backend_t backend, bool async, size_t & bytes) {
        staging & st = stagings[g.id];
        size_t used = 0;
        dops.clear();
        ddsts.clear();
        auto flush = [&]() -> bool {
            if (dops.empty()) {
                return true;
            }
            if (!llama_direct_read(dops)) {
                return false;
            }
            for (size_t k = 0; k < dops.size(); ++k) {
                if (async) {
                    ggml_backend_tensor_set_async(backend, ddsts[k].bank, dops[k].data, ddsts[k].off, ddsts[k].size);
                } else {
                    ggml_backend_tensor_set(ddsts[k].bank, dops[k].data, ddsts[k].off, ddsts[k].size);
                }
                bytes += ddsts[k].size;
            }
            if (async) {
                ggml_backend_synchronize(backend); // the staging is reused by the next batch
            }
            dops.clear();
            ddsts.clear();
            used = 0;
            return true;
        };
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w  = l.experts[ip];
            const size_t        sz = w->nb[2];
            const size_t span = GGML_PAD(llama_direct_span(sz), 4096);
            if (span > st.cap) {
                return false;
            }
            for (const auto & f : fills) {
                if (used + span > st.cap && !flush()) {
                    return false;
                }
                dops.push_back({ (const uint8_t *) w->data + (size_t) f.expert*sz, sz, st.base + used });
                ddsts.push_back({ g.banks[ip], (size_t) f.slot*sz, sz });
                used += span;
            }
        }
        // the last batch stays in flight when async: the next copy() synchronizes this backend before reusing the staging
        if (dops.empty()) {
            return true;
        }
        if (!llama_direct_read(dops)) {
            return false;
        }
        for (size_t k = 0; k < dops.size(); ++k) {
            if (async) {
                ggml_backend_tensor_set_async(backend, ddsts[k].bank, dops[k].data, ddsts[k].off, ddsts[k].size);
            } else {
                ggml_backend_tensor_set(ddsts[k].bank, dops[k].data, ddsts[k].off, ddsts[k].size);
            }
            bytes += ddsts[k].size;
        }
        return true;
    }

    void init_direct() {
        // opt-in: i10 measured it slower (session -22%), unbuffered reads skip experts the page cache already holds
        const char * env = getenv("LLAMA_MOE_CACHE_DIRECT");
        if (env == nullptr || strcmp(env, "1") != 0) {
            return;
        }
        const ggml_tensor * probe = nullptr;
        for (const group & g : groups) {
            if (g.n_slots > 0) {
                probe = layers[g.layers[0]].experts[0];
                break;
            }
        }
        if (probe == nullptr || !llama_direct_available(probe->data)) {
            return;
        }
        size_t cap = (size_t) 64 << 20;
        if (const char * v = getenv("LLAMA_MOE_CACHE_STAGING_MIB"); v != nullptr && *v != '\0') {
            cap = (size_t) std::max(8LL, atoll(v)) << 20;
        }
        stagings.resize(devices.size());
        for (size_t id = 0; id < devices.size(); ++id) {
            if (!devices[id].buf) {
                continue;
            }
            ggml_backend_buffer_type_t hbt = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(devices[id].backend));
            if (hbt == nullptr) {
                stagings.clear();
                return;
            }
            stagings[id].buf.reset(ggml_backend_buft_alloc_buffer(hbt, cap + 4096));
            if (!stagings[id].buf) {
                stagings.clear();
                return;
            }
            uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(stagings[id].buf.get());
            stagings[id].base = (uint8_t *) GGML_PAD((uintptr_t) base, 4096);
            stagings[id].cap  = cap;
        }
        direct = true;
        LLAMA_LOG_INFO("llama_moe_cache: direct unbuffered uploads through %zu MiB pinned staging per GPU\n", cap >> 20);
    }

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        n_expert_model = (int32_t) model.hparams.n_expert;
        prof.assign((size_t) model.layers.size()*n_expert_model, 0);

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        // looped architectures give their extra passes their own layer entries that point at the same expert tensors:
        // cache each physical layer once (build_lookup maps the passes back to it)
        std::unordered_map<const ggml_tensor *, size_t> seen_experts;
        for (size_t il = 0; il < model.layers.size(); ++il) {
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            if (!seen_experts.emplace(experts[0], il).second) {
                continue; // a later pass of a looped layer
            }
            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * s = scales[ip][k];
                    if (s != nullptr) {
                        GGML_ASSERT(s->type == GGML_TYPE_F32 && ggml_is_contiguous(s));
                        if (ggml_nelements(s) > 1) {
                            GGML_ASSERT((s->ne[0] == experts[ip]->ne[2] && s->ne[1] == 1) ||
                                        (s->ne[0] == experts[ip]->ne[1] && s->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(s)/experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows; });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
                it->scale_rows = scale_rows;
            }
            it->layers.push_back(il);
            it->n_scalar += n_scalar;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                const size_t bytes = ggml_nbytes(experts[ip]) + (scale_rows[ip][0] + scale_rows[ip][1])*experts[ip]->ne[2]*sizeof(float);
                it->host_bytes         += bytes;
                devices[id].host_bytes += bytes;
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + 1), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(n_slots + n_zero + 1), alignment);
                    }
                }
            }
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        // LLAMA_MOE_CACHE_SPLIT=a,b: budget share per GPU in device order; unlike -ts, the dense layers stay where they are
        if (const char * v = getenv("LLAMA_MOE_CACHE_SPLIT"); v != nullptr && *v != '\0') {
            split_sum = 0.0;
            for (device & d : devices) {
                char * end = nullptr;
                const double x = strtod(v, &end);
                v = *end == ',' ? end + 1 : end;
                d.split = d.host_bytes > 0 ? std::max(x, 0.0) : 0.0;
                split_sum += d.split;
            }
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            const size_t extra_dev = (route_bias_alpha > 0.0f ? g.layers.size() : 0) + (skip_wt_ratio > 0.0f ? g.layers.size() : 0);
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar + extra_dev;
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + 1);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                l.scales.resize(l.experts.size());
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached, bound };
                }
                if (route_bias_alpha > 0.0f) {
                    l.route_bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, g.ref[0]->ne[2]);
                    ggml_format_name(l.route_bias, "moe_cache.route_bias-%d", il);
                    l.route_bias_host.assign((size_t) g.ref[0]->ne[2], 1.0f);
                }
                if (skip_wt_ratio > 0.0f) {
                    l.renorm_dev = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 1, 8);
                    ggml_format_name(l.renorm_dev, "moe_cache.renorm-%d", il);
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            // zero and unfilled slots keep a unit input scale: activations are divided by it
            for (group & g : groups) {
                for (const auto & banks : g.scale_banks) {
                    if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                        const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                        ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                    }
                }
            }

            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                    if (layers[il].route_bias != nullptr) {
                        ggml_backend_tensor_set(layers[il].route_bias, layers[il].route_bias_host.data(), 0, ggml_nbytes(layers[il].route_bias));
                    }
                    if (layers[il].renorm_dev != nullptr) {
                        const float ones[8] = { 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f };
                        ggml_backend_tensor_set(layers[il].renorm_dev, ones, 0, sizeof(ones));
                    }
                }
            }
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        // when the mmap'd experts do not fit in the page cache, read the uploaded experts with direct I/O
        // close to the limit the page cache still serves most of the misses after the first batches, so mmap stays faster in decode
        // LLAMA_MOE_CACHE_DIRECT_IO=0/1 turns it off/on
        size_t mapped = 0;
        {
            const auto mappings = model.get_mappings();
            for (const layer & l : layers) {
                for (const ggml_tensor * t : l.experts) {
                    const uint8_t * data = (const uint8_t *) t->data;
                    for (const auto & m : mappings) {
                        if (data >= (const uint8_t *) m.addr && data + ggml_nbytes(t) <= (const uint8_t *) m.addr + m.size) {
                            mapped += ggml_nbytes(t);
                            break;
                        }
                    }
                }
            }
        }
        const char * env_direct_io = getenv("LLAMA_MOE_CACHE_DIRECT_IO");
        const size_t mem_avail     = mapped > 0 ? llama_moe_cache_mem_available() : 0;
        bool direct_io = mem_avail > 0 && (double) mapped > 1.2*(double) mem_avail;
        if (env_direct_io != nullptr && *env_direct_io != '\0') {
            direct_io = atoi(env_direct_io) != 0;
        }
        if (mapped > 0 && !no_alloc) {
            LLAMA_LOG_INFO("%s: %.2f GiB of mmap'd host experts, %.2f GiB of memory available, direct I/O %s%s\n", __func__,
                mapped/1024.0/1024.0/1024.0, mem_avail/1024.0/1024.0/1024.0, direct_io ? "on" : "off",
                env_direct_io != nullptr && *env_direct_io != '\0' ? " (LLAMA_MOE_CACHE_DIRECT_IO)" : "");
        }
        if (direct_io && mapped > 0 && !no_alloc) {
            std::vector<ggml_backend_t> cache_backends;
            for (const device & d : devices) {
                if (d.host_bytes > 0) {
                    cache_backends.push_back(d.backend);
                }
            }
            reader = std::make_unique<moe_cache_reader>(model, cache_backends);
            if (reader->stages.empty()) {
                reader.reset();
            }
        }

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }
        if (!no_alloc) {
            init_direct();
            init_defer();
            if (const char * path = getenv("LLAMA_MOE_CACHE_PROFILE_IN"); path != nullptr && *path != '\0') {
                prefill(path);
            }
        }
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    static bool read_profile(const char * path, uint32_t n_layer, uint32_t n_expert, std::vector<uint32_t> & cnt) {
        FILE * f = fopen(path, "rb");
        if (f == nullptr) {
            return false;
        }
        char magic[4];
        uint32_t nl = 0, ne = 0;
        bool ok = fread(magic, 1, 4, f) == 4 && memcmp(magic, "MCP1", 4) == 0 &&
                  fread(&nl, sizeof(nl), 1, f) == 1 && fread(&ne, sizeof(ne), 1, f) == 1 && nl == n_layer && ne == n_expert;
        if (ok) {
            cnt.assign((size_t) nl*ne, 0);
            ok = fread(cnt.data(), sizeof(uint32_t), cnt.size(), f) == cnt.size();
        }
        fclose(f);
        return ok;
    }

    void save_profile(const char * path) const {
        std::vector<uint32_t> cnt;
        if (!read_profile(path, (uint32_t) layers.size(), (uint32_t) n_expert_model, cnt)) {
            cnt.assign(prof.size(), 0);
        }
        uint64_t added = 0;
        for (size_t i = 0; i < prof.size(); ++i) {
            cnt[i] += prof[i];
            added  += prof[i];
        }
        if (added == 0) {
            return;
        }
        const std::string tmp = std::string(path) + ".tmp";
        FILE * f = fopen(tmp.c_str(), "wb");
        if (f == nullptr) {
            LLAMA_LOG_WARN("llama_moe_cache: cannot write the profile %s\n", tmp.c_str());
            return;
        }
        const uint32_t hdr[2] = { (uint32_t) layers.size(), (uint32_t) n_expert_model };
        const bool ok = fwrite("MCP1", 1, 4, f) == 4 && fwrite(hdr, sizeof(uint32_t), 2, f) == 2 &&
                        fwrite(cnt.data(), sizeof(uint32_t), cnt.size(), f) == cnt.size();
        fclose(f);
        if (ok) {
            std::remove(path);
            std::rename(tmp.c_str(), path);
            LLAMA_LOG_INFO("llama_moe_cache: profile %s: +%llu expert uses\n", path, (unsigned long long) added);
        }
    }

    void sync_route_bias(int32_t il) {
        if (route_bias_alpha <= 0.0f || il < 0 || il >= (int32_t) layers.size()) { return; }
        layer & l = layers[il];
        if (l.route_bias == nullptr || l.ig < 0) { return; }
        const group & g = groups[l.ig];
        const int32_t * slots = (const int32_t *) l.slot_map->data;
        const size_t ne = l.route_bias_host.size();
        const float hi = 1.0f + route_bias_alpha;
        bool changed = false;
        for (size_t e = 0; e < ne; ++e) {
            const float v = slots[e] < g.n_slots ? hi : 1.0f;
            if (l.route_bias_host[e] != v) {
                l.route_bias_host[e] = v;
                changed = true;
            }
        }
        if (changed) {
            ggml_backend_tensor_set_async(backend(il), l.route_bias, l.route_bias_host.data(), 0, ggml_nbytes(l.route_bias));
        }
    }

    // fill each group's slots with its most used experts of the profile, then warm RAM with the next most used ones
    void prefill(const char * path) {
        std::vector<uint32_t> cnt;
        if (!read_profile(path, (uint32_t) layers.size(), (uint32_t) n_expert_model, cnt)) {
            LLAMA_LOG_WARN("llama_moe_cache: no usable profile %s, not prefilling\n", path);
            return;
        }
        const int64_t t_start = ggml_time_us();

        // seed the CRF of every profiled expert with its steady-state value for its use frequency, so the prefilled slots
        // rank by profile (classes by count) instead of all starting at CRF 1 in class 0, and profiled misses outrank one-offs
        const float crf_max = 1.0f/(1.0f - std::exp2(-1.0f/moe_cache_lru::crf_half_life));
        for (group & g : groups) {
            if (g.n_slots == 0) {
                continue;
            }
            for (int32_t il : g.layers) {
                uint64_t sum = 0;
                for (int32_t e = 0; e < n_expert_model; ++e) {
                    sum += cnt[(size_t) il*n_expert_model + e];
                }
                if (sum == 0) {
                    continue;
                }
                for (int32_t e = 0; e < n_expert_model; ++e) {
                    if (const uint32_t c = cnt[(size_t) il*n_expert_model + e]; c > 0) {
                        const int32_t key = g.lru.make_key(il, e);
                        g.lru.crf[key]      = crf_max*(float) c*(float) n_expert_used/(float) sum;
                        g.lru.last_use[key] = 0;
                    }
                }
            }
        }

        struct cand { uint32_t c; int32_t il; int32_t e; };
        auto by_count = [](const cand & a, const cand & b) { return a.c != b.c ? a.c > b.c : (a.il != b.il ? a.il < b.il : a.e < b.e); };
        std::vector<cand> rest;
        size_t n_up = 0, bytes_up = 0;
        for (group & g : groups) {
            if (g.n_slots == 0) {
                continue;
            }
            std::vector<cand> cs;
            for (int32_t il : g.layers) {
                for (int32_t e = 0; e < n_expert_model; ++e) {
                    if (const uint32_t c = cnt[(size_t) il*n_expert_model + e]; c > 0) {
                        cs.push_back({ c, il, e });
                    }
                }
            }
            std::sort(cs.begin(), cs.end(), by_count);
            const size_t n_take = std::min(cs.size(), (size_t) g.n_slots);
            rest.insert(rest.end(), cs.begin() + n_take, cs.end());
            std::vector<std::vector<int32_t>> sel(layers.size());
            for (size_t i = 0; i < n_take; ++i) {
                sel[cs[i].il].push_back(cs[i].e);
            }
            for (int32_t il : g.layers) {
                if (sel[il].empty()) {
                    continue;
                }
                size_t n_hit = 0;
                auto no_cpu = [](size_t) { return (size_t) 0; };
                if (!g.lru.plan(il, sel[il].data(), sel[il].size(), 1, (int32_t) sel[il].size(), n_zero, no_cpu, fills, cpu, n_hit)) {
                    continue;
                }
                const layer & l = layers[il];
                if (direct) {
                    size_t b = 0;
                    if (upload_direct(g, l, devices[g.id].backend, false, b)) {
                        bytes_up += b;
                        n_up += fills.size();
                        continue;
                    }
                }
                llama_memory_ranges mr;
                for (const ggml_tensor * w : l.experts) {
                    for (const auto & f : fills) {
                        mr.push_back({ (const uint8_t *) w->data + (size_t) f.expert*w->nb[2], w->nb[2] });
                    }
                }
                llama_prefetch(mr);
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    const size_t sz = w->nb[2];
                    for (const auto & f : fills) {
                        ggml_backend_tensor_set(g.banks[ip], (const uint8_t *) w->data + (size_t) f.expert*sz, (size_t) f.slot*sz, sz);
                        bytes_up += sz;
                    }
                }
                n_up += fills.size();
                llama_evict(mr);
            }
        }
        size_t ram_budget = (size_t) 12288 << 20;
        if (const char * v = getenv("LLAMA_MOE_CACHE_PREFILL_RAM_MIB"); v != nullptr && *v != '\0') {
            ram_budget = (size_t) std::max(0LL, atoll(v)) << 20;
        }
        std::sort(rest.begin(), rest.end(), by_count);
        llama_memory_ranges mr;
        size_t bytes_ram = 0;
        for (const cand & c : rest) {
            const layer & l = layers[c.il];
            size_t sz = 0;
            for (const ggml_tensor * w : l.experts) {
                sz += w->nb[2];
            }
            if (bytes_ram + sz > ram_budget) {
                break;
            }
            for (const ggml_tensor * w : l.experts) {
                mr.push_back({ (const uint8_t *) w->data + (size_t) c.e*w->nb[2], w->nb[2] });
            }
            bytes_ram += sz;
        }
        llama_prefetch(std::move(mr));
        if (route_bias_alpha > 0.0f) {
            for (const group & g : groups) {
                for (int32_t il : g.layers) {
                    sync_route_bias(il);
                }
            }
        }
        LLAMA_LOG_INFO("llama_moe_cache: prefilled %zu experts (%.0f MiB) into VRAM and prefetched %.0f MiB into RAM from %s in %.1f s\n",
            n_up, bytes_up/1048576.0, bytes_ram/1048576.0, path, (ggml_time_us() - t_start)/1e6);
    }

    ~impl() {
        worker_stop(); // drains the queue first, so no range is touched after the cache is gone
        if (toklog) {
            fclose(toklog);
        }
        if (const char * path = getenv("LLAMA_MOE_CACHE_PROFILE_OUT"); path != nullptr && *path != '\0') {
            save_profile(path);
        }
        log_stats();
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.scales[kind] : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];

        using clk = std::chrono::steady_clock;
        const clk::time_point t_entry = timing ? clk::now() : clk::time_point();
        clk::time_point t_mark = t_entry;
        auto lap = [&](double & acc) {
            if (timing) {
                const clk::time_point t = clk::now();
                acc += std::chrono::duration<double>(t - t_mark).count();
                t_mark = t;
            }
        };
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));
        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tok  = ggml_nelements(sel)/n_used;
        // a new ubatch: signalled by llama_context (begin_ubatch); without that signal, inferred from the layer order
        const bool new_ub = ubatch_signalled ? ubatch_started : !(last_il_any >= 0 && il > last_il_any);
        ubatch_started = false;
        if (new_ub) {
            on_new_ubatch(n_tok, t_entry);
        }
        last_il_any = il;

        timers & tm = n_tok <= 8 ? tm_small : tm_large;
        if (timing) {
            if (!new_ub && tm_last_il >= 0) {
                const double gap = std::chrono::duration<double>(t_entry - tm_last_exit).count();
                tm.between += gap;
                if (n_tok == 1 && gap > tok_max_between) {
                    tok_max_between    = gap;
                    tok_max_between_il = il;
                }
                if (stall_log && n_tok == 1 && gap > 0.250) {
                    double av, ca, ws;
                    llama_mem_state(av, ca, ws);
                    const int    kind = wk_kind.load(std::memory_order_acquire);
                    const double wk_ms = kind ? (std::chrono::steady_clock::now().time_since_epoch().count() - wk_t0.load(std::memory_order_relaxed))/1e6 : 0.0;
                    size_t qn;
                    {
                        std::lock_guard<std::mutex> lock(io_mutex);
                        qn = io_jobs.size();
                    }
                    n_stalls++;
                    LLAMA_LOG_INFO("llama_moe_cache: STALL #%zu layer %d gap %.1f ms (token #%lld %s): kernel %.1f ms over the gap; "
                        "avail %.2f -> %.2f GiB, sys cache %.2f -> %.2f GiB, working set %.2f -> %.2f GiB; "
                        "worker %s %.1f MiB for %.1f ms, queue %zu\n",
                        n_stalls, il, gap*1000.0, (long long) gen_run, defer_on ? "on" : "off",
                        llama_process_kernel_ms() - stall_kern_exit, stall_avail0, av, stall_cache0, ca, stall_ws0, ws,
                        kind == 1 ? "prefetch" : kind == 2 ? "evict" : kind == 3 ? "stage" : kind == 4 ? "cached-read" : "idle",
                        wk_bytes.load(std::memory_order_relaxed)/1048576.0, wk_ms, qn);
                }
            } else {
                tm.ubatches++;
            }
            tm.layers++;
            const size_t pf = llama_page_fault_count();
            if (tm_last_faults != 0 && pf >= tm_last_faults) {
                tm.faults += pf - tm_last_faults;
            }
            tm_last_faults = pf;
        }
        lap(tm.scan);

        ids.resize(ggml_nelements(sel));
        const size_t sel_nb = ggml_nbytes(sel);
        const bool has_pred = lookahead_k > 0 && n_tok <= 8 && l.pred_ids != nullptr && l.pred_ids->buffer != nullptr &&
                              ggml_is_contiguous(l.pred_ids) && l.pred_ids->type == GGML_TYPE_I32 &&
                              il + lookahead_dist < (int32_t) layers.size() && layers[il + lookahead_dist].ig >= 0;
        const size_t pred_nb = has_pred ? ggml_nbytes(l.pred_ids) : 0;
        const bool has_weights = skip_wt_ratio > 0.0f && n_tok <= 8 && l.weights_src != nullptr && l.weights_src->buffer != nullptr &&
                                 ggml_is_contiguous(l.weights_src) && l.weights_src->type == GGML_TYPE_F32 &&
                                 ggml_nelements(l.weights_src) == (int64_t) ids.size();
        const size_t wt_nb = has_weights ? ggml_nbytes(l.weights_src) : 0;
        const size_t need_pin = GGML_PAD(sel_nb, 64) + GGML_PAD(pred_nb, 64) + GGML_PAD(wt_nb, 64);
        if (need_pin > d2h_pin_cap) {
            ggml_backend_buffer_type_t hbt = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
            if (hbt != nullptr) {
                const size_t alloc_sz = std::max<size_t>(need_pin, 65536);
                d2h_pin_buf.reset(ggml_backend_buft_alloc_buffer(hbt, alloc_sz));
                d2h_pin_ptr = d2h_pin_buf ? (uint8_t *) ggml_backend_buffer_get_base(d2h_pin_buf.get()) : nullptr;
                d2h_pin_cap = d2h_pin_ptr ? alloc_sz : 0;
            }
        }
        uint8_t * pin_sel  = d2h_pin_ptr ? d2h_pin_ptr : nullptr;
        uint8_t * pin_pred = pin_sel ? (pin_sel + GGML_PAD(sel_nb, 64)) : nullptr;
        uint8_t * pin_wt   = pin_pred ? (pin_pred + GGML_PAD(pred_nb, 64)) : nullptr;
        ggml_backend_tensor_get_async(backend, sel, pin_sel ? (void *) pin_sel : (void *) ids.data(), 0, sel_nb);
        if (has_pred) {
            pred_ids_buf.resize(ggml_nelements(l.pred_ids));
            ggml_backend_tensor_get_async(backend, l.pred_ids, pin_pred ? (void *) pin_pred : (void *) pred_ids_buf.data(), 0, pred_nb);
        }
        if (has_weights) {
            weights_buf.resize(ids.size());
            ggml_backend_tensor_get_async(backend, l.weights_src, pin_wt ? (void *) pin_wt : (void *) weights_buf.data(), 0, wt_nb);
        }
        ggml_backend_synchronize(backend);
        if (pin_sel) {
            memcpy(ids.data(), pin_sel, sel_nb);
            if (has_pred)    { memcpy(pred_ids_buf.data(), pin_pred, pred_nb); }
            if (has_weights) { memcpy(weights_buf.data(), pin_wt, wt_nb); }
        }
        lap(tm.sync);

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        const bool to_worker = async_io && (n_tok <= 8 || prompt_async_on);

        // i16: upload the fills deferred by the last ubatch, before plan() so that they count as hits
        size_t commit_bytes = 0;
        if (!pend[il].empty()) {
            int32_t * slots = g.lru.slot_map[il];
            llama_memory_ranges mr_ev;
            for (const pending & p : pend[il]) {
                if (g.lru.key_of[p.s] != p.key) {
                    n_commit_stale++; // the slot was given to another expert meanwhile
                    continue;
                }
                if (p.early) {
                    // i27: the bytes are on the device already; only the bookkeeping is left
                    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                        const size_t sz = l.experts[ip]->nb[2];
                        mr_ev.push_back({ (const uint8_t *) l.experts[ip]->data + (size_t) p.e*sz, sz });
                    }
                    slots[p.e] = p.s;
                    if (!last_cpu_tok.empty()) {
                        last_cpu_tok[il][p.e] = -1;
                    }
                    n_commit_staged++;
                    continue;
                }
                if (early_on) {
                    n_commit_late++;
                }
                static const bool nostage = [] { const char * v = getenv("LLAMA_MOE_CACHE_DEFER_NOSTAGE"); return v && atoi(v) != 0; }();
                // a layer can go several ubatches without a copy() (e.g. the last layer when a ubatch has no outputs);
                // if its staging half was reused meanwhile, the staged bytes are gone: upload from the mmap instead
                const bool fresh  = dstages[g.id] && dstages[g.id]->tok[p.half] == p.tok;
                const bool staged = !nostage && fresh && p.done->load(std::memory_order_acquire);
                if (!fresh) {
                    n_commit_reused++;
                }
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w  = l.experts[ip];
                    const size_t        sz = w->nb[2];
                    const uint8_t * src_e  = (const uint8_t *) w->data + (size_t) p.e*sz;
                    // debug: LLAMA_MOE_CACHE_DEFER_VERIFY=1 compares the staged copy with the mmap before the upload
                    static const bool verify = [] { const char * v = getenv("LLAMA_MOE_CACHE_DEFER_VERIFY"); return v && atoi(v) != 0; }();
                    if (verify && staged && memcmp(p.ptr[ip], src_e, sz) != 0) {
                        size_t off = 0;
                        while (off < sz && p.ptr[ip][off] == src_e[off]) { off++; }
                        const defer_stage & ds = *dstages[g.id];
                        const size_t rel = (size_t) (p.ptr[ip] - ds.base);
                        LLAMA_LOG_WARN("DEFER_VERIFY: mismatch tok %lld layer %d expert %d tensor %zu slot %d: first diff at %zu of %zu; "
                            "staging half %zu offset %zu; half tok %lld/%lld used %zu/%zu\n",
                            (long long) tok_gen, il, p.e, ip, p.s, off, sz, rel/ds.cap, rel%ds.cap,
                            (long long) ds.tok[0], (long long) ds.tok[1], ds.used[0], ds.used[1]);
                    }
                    ggml_backend_tensor_set_async(backend, g.banks[ip], staged ? p.ptr[ip] : src_e, (size_t) p.s*sz, sz);
                    commit_bytes += sz;
                    mr_ev.push_back({ src_e, sz });
                }
                slots[p.e] = p.s;
                if (!last_cpu_tok.empty()) {
                    last_cpu_tok[il][p.e] = -1; // i18.2: its host pages are evicted below, so it is cold again
                }
                (staged ? n_commit_staged : n_commit_fallback)++;
            }
            pend[il].clear();
            if (!mr_ev.empty()) {
                if (to_worker) {
                    worker_push(true, std::move(mr_ev));
                } else {
                    llama_evict(mr_ev);
                }
            }
        }

        // i27 / i29a: upload the other device's staged deferred fills now, while that device is idle
        if (early_on && n_tok <= 8) {
            for (size_t jl = 0; jl < pend.size(); ++jl) {
                if (pend[jl].empty() || layers[jl].ig < 0) {
                    continue;
                }
                group & gj = groups[layers[jl].ig];
                if (gj.id == g.id || !dstages[gj.id]) {
                    continue;
                }
                ggml_backend_t bj = devices[gj.id].backend;
                for (pending & p : pend[jl]) {
                    if (p.early || gj.lru.key_of[p.s] != p.key || dstages[gj.id]->tok[p.half] != p.tok ||
                        !p.done->load(std::memory_order_acquire)) {
                        continue;
                    }
                    for (size_t ip = 0; ip < layers[jl].experts.size(); ++ip) {
                        const size_t sz = layers[jl].experts[ip]->nb[2];
                        ggml_backend_tensor_set_async(bj, gj.banks[ip], p.ptr[ip], (size_t) p.s*sz, sz);
                    }
                    p.early = true;
                    n_commit_early++;
                }
            }
        }

        size_t n_hit = 0;
        if (!g.lru.plan(il, ids.data(), ids.size(), n_tok, n_used, n_zero, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }

        if (n_tok == 1) {
            tok_fills_n += fills.size();
            tok_cpu_n   += cpu.size();
        }

        // i18.5 / weight-aware dynamic skip + surviving-weight renormalization (near-lossless / lossy)
        size_t n_skip_layer = 0;
        const bool do_wt_skip = has_weights && has_cpu && !cpu.empty();
        if ((skip_on || do_wt_skip) && has_cpu && !cpu.empty()) {
            if (min_rank.size() < (size_t) n_expert_model) {
                min_rank.assign(n_expert_model, 127);
                skip_mark.assign(n_expert_model, 0);
            }
            if (do_wt_skip && max_rel_w.size() < (size_t) n_expert_model) {
                max_rel_w.assign(n_expert_model, 0.0f);
            }
            for (int64_t t = 0; t < n_tok; ++t) {
                float w_max = 0.0f;
                if (do_wt_skip) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        w_max = std::max(w_max, weights_buf[t*n_used + k]);
                    }
                }
                for (int32_t k = 0; k < n_used; ++k) {
                    const int32_t e = ids[t*n_used + k];
                    int8_t & r = min_rank[e];
                    r = std::min<int8_t>(r, (int8_t) k);
                    if (do_wt_skip && w_max > 1e-8f) {
                        max_rel_w[e] = std::max(max_rel_w[e], weights_buf[t*n_used + k] / w_max);
                    }
                }
            }
            for (const auto & f : cpu) {
                const bool by_rank = skip_on && min_rank[f.expert] >= skip_rank;
                const bool by_wt   = do_wt_skip && min_rank[f.expert] > 0 && max_rel_w[f.expert] < skip_wt_ratio;
                if (by_rank || by_wt) {
                    skip_mark[f.expert] = 1;
                    n_skip_layer++;
                }
            }
            for (int64_t t = 0; t < n_tok; ++t) {
                for (int32_t k = 0; k < n_used; ++k) {
                    const int32_t e = ids[t*n_used + k];
                    min_rank[e] = 127;
                    if (do_wt_skip) { max_rel_w[e] = 0.0f; }
                }
            }
        }
        if (l.renorm_dev != nullptr && n_tok <= 8) {
            float renorm_host[8] = { 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f };
            if (has_weights && n_skip_layer > 0) {
                for (int64_t t = 0; t < n_tok; ++t) {
                    float s_all = 0.0f, s_kept = 0.0f;
                    for (int32_t k = 0; k < n_used; ++k) {
                        const int32_t e = ids[t*n_used + k];
                        const float   w = weights_buf[t*n_used + k];
                        s_all += w;
                        if (skip_mark.empty() || !skip_mark[e]) {
                            s_kept += w;
                        }
                    }
                    renorm_host[t] = s_kept > 1e-6f ? std::min(s_all / s_kept, 2.0f) : 1.0f;
                }
            }
            ggml_backend_tensor_set_async(backend, l.renorm_dev, renorm_host, 0, (size_t) n_tok * sizeof(float));
        }
        if (n_tok == 1 && ab_prev_gen) {
            const int a = defer_on ? 1 : 0;
            n_skipped_arm[a] += n_skip_layer;
            n_cpu_arm[a]     += cpu.size();
        }
        n_skipped_total += n_skip_layer;
        n_cpu_total     += cpu.size();
        auto skipped = [&](int32_t e) { return n_skip_layer > 0 && skip_mark[e] != 0; };

        // i16 / i29a: defer this ubatch's fills (n_tok <= 8): computed on the CPU now using per-token zero slots, staged by
        // the worker, uploaded next time; any fill that hits a zero-slot coloring conflict or staging cap stays synchronous
        std::vector<std::pair<uint8_t *, llama_memory_range>> stage_job;
        std::shared_ptr<std::atomic<bool>> stage_done;
        std::atomic<int> * stage_out = nullptr;
        if (defer_sel && n_tok <= 8 && has_cpu && to_worker && !direct && !fills.empty() &&
                g.id < (int) dstages.size() && dstages[g.id]) {
            defer_stage & ds = *dstages[g.id];
            const int h = (int) (tok_gen & 1);
            if (ds.tok[h] != tok_gen) {
                const auto ts = std::chrono::steady_clock::now();
                while (ds.outstanding[h].load(std::memory_order_acquire) > 0) {
                    std::this_thread::yield(); // a staging job of two ubatches ago is still copying
                }
                defer_spin_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
                ds.used[h] = 0;
                ds.tok[h]  = tok_gen;
            }
            size_t one_need = 0;
            for (const ggml_tensor * w : l.experts) {
                one_need += GGML_PAD(w->nb[2], 256);
            }
            if (cpu.empty()) {
                g.lru.token_zero.assign(n_tok, 0);
            }
            int32_t * slots = g.lru.slot_map[il];
            decltype(fills) keep_fills;
            bool full_hit = false;
            for (const auto & f : fills) {
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tok; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == f.expert) {
                            used |= g.lru.token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < n_zero && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    keep_fills.push_back(f);
                    continue;
                }
                if (ds.used[h] + one_need > ds.cap) {
                    full_hit = true;
                    keep_fills.push_back(f);
                    continue;
                }
                if (!stage_done) {
                    stage_done = std::make_shared<std::atomic<bool>>(false);
                    stage_out  = &ds.outstanding[h];
                }
                for (int64_t it = 0; it < n_tok; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == f.expert) {
                            g.lru.token_zero[it] |= 1ull << z;
                        }
                    }
                }
                pending p { f.expert, f.slot, g.lru.key_of[f.slot], {}, stage_done, h, ds.tok[h] };
                for (const ggml_tensor * w : l.experts) {
                    const size_t sz = w->nb[2];
                    uint8_t * dstp = ds.base + (size_t) h*ds.cap + ds.used[h];
                    ds.used[h] += GGML_PAD(sz, 256);
                    p.ptr.push_back(dstp);
                    stage_job.push_back({ dstp, { (const uint8_t *) w->data + (size_t) f.expert*sz, sz } });
                }
                slots[f.expert] = g.lru.n_slots + z;
                cpu.push_back({ f.expert, g.lru.n_slots + z });
                pend[il].push_back(std::move(p));
                n_deferred++;
            }
            if (full_hit) {
                n_defer_full++;
            }
            fills.swap(keep_fills);
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                if (skipped(f.expert)) {
                    continue; // dropped: no CPU compute, its zero slot gives 0 on the device
                }
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }
        lap(tm.plan);

        // prefetch the host pages of every expert this layer still reads from the mmap (uploads and CPU misses) in one
        // call: large concurrent reads instead of single-thread 4K faults inside the uploads and the CPU matmul
        // i14: in generation-sized ubatches the CPU-miss ranges go to the worker first (the matmul waits on in-flight pages
        // instead of the whole read blocking here); the upload ranges stay synchronous so the uploads never take 4K faults
        llama_memory_ranges mr_cpu;
        if ((!direct && !fills.empty()) || !cpu.empty()) {
            llama_memory_ranges mr;
            mr.reserve(l.experts.size()*(fills.size() + cpu.size()));
            for (const ggml_tensor * w : l.experts) {
                const size_t sz = w->nb[2];
                if (!direct) {
                    for (const auto & f : fills) { mr.push_back({ (const uint8_t *) w->data + (size_t) f.expert*sz, sz }); }
                }
                for (const auto & f : cpu) {
                    if (skipped(f.expert)) {
                        continue; // dropped: nothing to read
                    }
                    if (to_worker && n_tok <= 8 && !last_cpu_tok.empty()) {
                        const int64_t last = last_cpu_tok[il][f.expert];
                        const int a = defer_on ? 1 : 0;
                        if (pf_cold_on && last >= 0 && tok_gen - last <= pf_cold_n) {
                            pf_skipped_bytes[a] += sz; // i18 / i29a: touched by the CPU in the last N ubatches, likely resident
                            continue;
                        }
                        if (lookahead_k > 0 && !la_pushed_tok.empty() && la_pushed_tok[il][f.expert] == tok_gen) {
                            if (w == l.experts[0]) {
                                la_dup_skipped++;
                            }
                            continue; // i31: already prefetched by layer il - 1 lookahead
                        }
                        pf_pushed_bytes[a] += sz;
                    }
                    (to_worker ? mr_cpu : mr).push_back({ (const uint8_t *) w->data + (size_t) f.expert*sz, sz });
                }
                // i15: with several workers, one job per expert tensor (gate, up, down) so they read in parallel; each job
                // keeps its own adjacent ranges together for the merge in llama_prefetch
                if (io_n_threads > 1 && !mr_cpu.empty()) {
                    if (timing) {
                        for (const auto & r : mr_cpu) { tm.prefetch_bytes += r.size; }
                    }
                    worker_push(false, std::move(mr_cpu));
                    mr_cpu.clear();
                }
            }
            if (timing) {
                for (const auto & r : mr)     { tm.prefetch_bytes += r.size; }
                for (const auto & r : mr_cpu) { tm.prefetch_bytes += r.size; }
            }
            if (pf_ws_on && to_worker && n_tok <= 8 && !mr_cpu.empty()) {
                llama_ranges_resident(mr_cpu, ws_resident);
                const int a = defer_on ? 1 : 0;
                size_t k = 0;
                for (size_t i = 0; i < mr_cpu.size(); ++i) {
                    pf_ws_checked[a] += mr_cpu[i].size;
                    if (ws_resident[i]) {
                        pf_ws_skipped[a] += mr_cpu[i].size;
                    } else {
                        mr_cpu[k++] = mr_cpu[i];
                    }
                }
                mr_cpu.resize(k);
            }
            if (pf_read_on && to_worker && n_tok <= 8 && !mr_cpu.empty()) {
                if (pf_read_k == 1) {
                    worker_push_cached(std::move(mr_cpu));
                } else {
                    std::vector<llama_memory_ranges> parts(pf_read_k);
                    size_t next = 0;
                    const size_t piece = (size_t) 512 << 10;
                    for (const auto & r : mr_cpu) {
                        for (size_t o = 0; o < r.size; o += piece) {
                            parts[next++ % pf_read_k].push_back({ (const uint8_t *) r.addr + o, std::min(piece, r.size - o) });
                        }
                    }
                    for (auto & p : parts) {
                        if (!p.empty()) {
                            worker_push_cached(std::move(p));
                        }
                    }
                }
                mr_cpu.clear();
            }
            if (!mr.empty()) {
                llama_prefetch(std::move(mr));
            }
        }
        // i31 / i31.1: recall check + append layer il+1 lookahead ranges into the same single prefetch job as layer il
        if (lookahead_k > 0 && n_tok <= 8 && !la_pred_tok.empty()) {
            if (il >= lookahead_dist) {
                for (const auto & f : cpu) {
                    if (skipped(f.expert)) { continue; }
                    const int64_t last = !last_cpu_tok.empty() ? last_cpu_tok[il][f.expert] : -1;
                    if (pf_cold_on && last >= 0 && tok_gen - last <= pf_cold_n) { continue; }
                    la_cold_total++;
                    if (la_pred_tok[il][f.expert] == tok_gen) {
                        la_cold_hit++;
                    }
                }
            }
            if (has_pred) {
                const int32_t nl = il + lookahead_dist;
                const layer & ln = layers[nl];
                const group & gn = groups[ln.ig];
                const int32_t * slots_n = gn.lru.slot_map[nl];
                for (int32_t e : pred_ids_buf) {
                    if (e < 0 || e >= n_expert_model) { continue; }
                    if (la_pred_tok[nl][e] == tok_gen) { continue; } // dedup across tokens
                    if (slots_n[e] < gn.n_slots) { continue; }       // already in VRAM
                    const int64_t last = !last_cpu_tok.empty() ? last_cpu_tok[nl][e] : -1;
                    if (pf_cold_on && last >= 0 && tok_gen - last <= pf_cold_n) { continue; } // warm in RAM
                    la_pred_tok[nl][e] = tok_gen;
                    la_pred_cold++;
                    if (!lookahead_dry && to_worker) {
                        la_pushed_tok[nl][e] = tok_gen;
                        for (const ggml_tensor * w : ln.experts) {
                            const size_t sz = w->nb[2];
                            mr_cpu.push_back({ (const uint8_t *) w->data + (size_t) e*sz, sz });
                            la_pushed_bytes += sz;
                        }
                    }
                }
            }
        }
        if (!mr_cpu.empty()) {
            worker_push(false, std::move(mr_cpu));
        }
        if (!stage_job.empty()) {
            worker_push_stage(std::move(stage_job), stage_done, stage_out);
        }
        // i18 / i29a: stamps for the cold-only prefetch (both arms, so the arm only changes what is skipped); a filled expert's
        // host pages get evicted after its upload, so it is cold again
        if (!last_cpu_tok.empty() && n_tok <= 8) {
            for (const auto & f : cpu)   { if (!skipped(f.expert)) { last_cpu_tok[il][f.expert] = tok_gen; } }
            for (const auto & f : fills) { last_cpu_tok[il][f.expert] = -1; }
        }
        lap(tm.prefetch);

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        bool uploaded = false;
        if (direct && !fills.empty()) {
            uploaded = upload_direct(g, l, backend, true, bytes);
            if (!uploaded) {
                bytes = 0;
                ggml_backend_synchronize(backend);
            }
        }
        for (size_t ip = 0; ip < l.experts.size() && !uploaded; ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                const uint8_t * src = (const uint8_t *) w->data + fills[i].expert*expert_size;
                if (reader) {
                    uploads.push_back({ bank, fills[i].slot*expert_size, src, n*expert_size });
                } else {
                    ggml_backend_tensor_set_async(backend, bank, src, fills[i].slot*expert_size, n*expert_size);
                }
                bytes += n*expert_size;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + fills[i].expert*rows, fills[i].slot*scale_size, n*scale_size);
                        bytes += n*scale_size;
                    }
                }
                i += n;
            }
        }
        lap(tm.upload);

        // the uploaded experts now live in VRAM: drop their host pages so RAM holds the CPU-side experts instead of duplicates
        // (cudaMemcpyAsync from pageable memory has copied to staging before returning; a re-touch just faults back in)
        if (!fills.empty() && !uploaded) {
            llama_memory_ranges mr;
            mr.reserve(l.experts.size()*fills.size());
            for (const ggml_tensor * w : l.experts) {
                const size_t sz = w->nb[2];
                for (const auto & f : fills) { mr.push_back({ (const uint8_t *) w->data + (size_t) f.expert*sz, sz }); }
            }
            if (to_worker) {
                worker_push(true, std::move(mr));
            } else {
                llama_evict(mr);
            }
        }
        lap(tm.evict);

        if (ids.size() <= (size_t) 8*n_expert_used) {
            for (int32_t e : g.lru.uniq) {
                prof[(size_t) il*n_expert_model + e]++;
            }
        }

        if (!uploads.empty()) {
            reader->upload(backend, uploads);
            uploads.clear();
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        if (n_skip_layer > 0) {
            for (const auto & f : cpu) { skip_mark[f.expert] = 0; }
        }
        st.bytes  += bytes + commit_bytes;

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));

        if (timing) {
            tm_last_il   = il;
            tm_last_exit = clk::now();
            if (stall_log) {
                stall_kern_exit = llama_process_kernel_ms();
            }
        }

        if (route_bias_alpha > 0.0f) {
            sync_route_bias(il);
        }

        return true;
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        auto log_tm = [](const char * name, const timers & t) {
            if (t.ubatches == 0) {
                return;
            }
            const double k = 1000.0/t.ubatches; // ms per ubatch
            LLAMA_LOG_INFO("llama_moe_cache: timers %s: %zu ubatches, %zu layer lookups; ms per ubatch: scan %.2f, sync %.2f, plan %.2f, "
                "prefetch %.2f, upload %.2f, evict %.2f, between %.2f, sum %.2f; prefetched %.2f MiB per ubatch; page faults %.0f per ubatch\n",
                name, t.ubatches, t.layers, t.scan*k, t.sync*k, t.plan*k, t.prefetch*k, t.upload*k, t.evict*k, t.between*k,
                (t.scan + t.sync + t.plan + t.prefetch + t.upload + t.evict + t.between)*k, t.prefetch_bytes/1048576.0/t.ubatches,
                (double) t.faults/t.ubatches);
        };
        log_tm("ubatch <= 8", tm_small);
        if (n_deferred > 0 || ab_block > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: deferred uploads: %zu deferred, committed %zu from staging, %zu fallback, %zu stale; "
                "%zu tokens with staging full; staging copies %.2f ms per job (%zu jobs); %zu commits after their staging half was reused\n",
                n_deferred, n_commit_staged, n_commit_fallback, n_commit_stale, n_defer_full,
                io_n_stage ? io_stage_s*1000.0/io_n_stage : 0.0, io_n_stage, n_commit_reused);
        }
        if (ab_block > 0 && timing) {
            for (int a = 1; a >= 0; --a) {
                const arm_stats & s = arms[a];
                if (s.periods.empty()) {
                    continue;
                }
                std::vector<double> v = s.periods;
                std::sort(v.begin(), v.end());
                double sum = 0;
                for (double x : v) { sum += x; }
                const double n = (double) v.size();
                LLAMA_LOG_INFO("llama_moe_cache: A/B %s: %zu tokens, period mean %.2f ms, median %.2f ms; per token: upload %.2f, prefetch %.2f, "
                    "between %.2f, copy-timer sum %.2f ms, page faults %.0f\n",
                    a ? "on " : "off", v.size(), sum*1000.0/n, v[v.size()/2]*1000.0, s.upload*1000.0/n, s.prefetch*1000.0/n,
                    s.between*1000.0/n, s.sum*1000.0/n, (double) s.faults/n);
            }
            // i16.1: paired difference of the in-request block pairs (2k, 2k+1), which always have opposite arms, raw and
            // winsorised (each period capped at 2x the pooled median); and the per-position readout (mean on - off per
            // in-request block, averaged over the positions that have both arms)
            std::vector<double> all;
            for (const auto & tp : tok_periods) { all.push_back(tp.period); }
            std::sort(all.begin(), all.end());
            const double cap = all.empty() ? 0.0 : 2.0*all[all.size()/2];
            for (int w = 0; w < 2; ++w) {
                std::map<std::pair<int64_t, int64_t>, std::pair<double, int>> bl; // (request, block) -> sum, n
                std::map<int64_t, std::array<std::pair<double, int>, 2>> pos;      // block position -> per arm sum, n
                double off_sum = 0;
                size_t off_n = 0;
                std::map<std::pair<int64_t, int64_t>, bool> arm_of_block;
                for (const auto & tp : tok_periods) {
                    const double v = w ? std::min(tp.period, cap) : tp.period;
                    auto & e = bl[{ tp.req, tp.pos_block }];
                    e.first += v;
                    e.second++;
                    arm_of_block[{ tp.req, tp.pos_block }] = tp.arm;
                    auto & q = pos[tp.pos_block][tp.arm ? 1 : 0];
                    q.first += v;
                    q.second++;
                    if (!tp.arm) {
                        off_sum += v;
                        off_n++;
                    }
                }
                std::vector<double> d;
                for (const auto & kv : bl) {
                    if (kv.first.second % 2 != 0) {
                        continue;
                    }
                    const auto it2 = bl.find({ kv.first.first, kv.first.second + 1 });
                    if (it2 == bl.end()) {
                        continue;
                    }
                    const double m0 = kv.second.first/kv.second.second, m1 = it2->second.first/it2->second.second;
                    d.push_back(arm_of_block[kv.first] ? m0 - m1 : m1 - m0);
                }
                const double off_mean = off_n ? off_sum/off_n : 0.0;
                if (d.size() >= 2) {
                    double m = 0;
                    for (double x : d) { m += x; }
                    m /= d.size();
                    double var = 0;
                    for (double x : d) { var += (x - m)*(x - m); }
                    var /= (d.size() - 1);
                    const double se = std::sqrt(var/d.size());
                    LLAMA_LOG_INFO("llama_moe_cache: A/B paired %s (on - off): %zu in-request block pairs, mean %+.2f ms, SE %.2f ms (%.1f SE), %+.1f%% of the off period%s\n",
                        w ? "winsorised" : "raw", d.size(), m*1000.0, se*1000.0, se > 0 ? m/se : 0.0, off_mean > 0 ? 100.0*m/off_mean : 0.0,
                        w ? " (cap 2x pooled median)" : "");
                }
                double pd = 0;
                int np = 0;
                std::string per_pos;
                for (const auto & kv : pos) {
                    if (kv.second[0].second == 0 || kv.second[1].second == 0) {
                        continue;
                    }
                    const double diff = kv.second[1].first/kv.second[1].second - kv.second[0].first/kv.second[0].second;
                    pd += diff;
                    np++;
                    char buf[64];
                    snprintf(buf, sizeof(buf), " b%lld:%+.1f(%d/%d)", (long long) kv.first, diff*1000.0, kv.second[1].second, kv.second[0].second);
                    per_pos += buf;
                }
                if (np > 0) {
                    LLAMA_LOG_INFO("llama_moe_cache: A/B by position %s (on - off): mean over %d positions %+.2f ms;%s\n",
                        w ? "winsorised" : "raw", np, pd/np*1000.0, per_pos.c_str());
                }
            }
        }
        if (io_n_prefetch_arm[0] + io_n_prefetch_arm[1] > 0 || pf_skipped_bytes[0] + pf_skipped_bytes[1] > 0) {
            for (int a = 1; a >= 0; --a) {
                const size_t ntok = arms[a].periods.size();
                LLAMA_LOG_INFO("llama_moe_cache: A/B %s io: worker prefetch %.2f ms per token (%zu jobs), CPU-miss ranges pushed %.1f MiB, "
                    "skipped %.1f MiB per token (cold-only N=%d)\n", a ? "on " : "off",
                    ntok ? io_prefetch_arm_s[a]*1000.0/ntok : 0.0, io_n_prefetch_arm[a],
                    ntok ? pf_pushed_bytes[a]/1048576.0/ntok : 0.0, ntok ? pf_skipped_bytes[a]/1048576.0/ntok : 0.0, pf_cold_n);
                LLAMA_LOG_INFO("llama_moe_cache: A/B %s shexp-early graphs %zu (arm predicted ok %zu, wrong %zu)\n",
                    a ? "on " : "off", shexp_graphs[a], shexp_pred_ok, shexp_pred_bad);
                LLAMA_LOG_INFO("llama_moe_cache: A/B %s ws-floor: mean avail at token start %.2f GiB (%zu tokens); cap set %zu, failed %zu, %.1f ms total\n",
                    a ? "on " : "off", ws_avail_n[a] ? ws_avail_sum[a]/ws_avail_n[a] : 0.0, ws_avail_n[a], ws_cap_set, ws_cap_fail, ws_cap_ms);
                LLAMA_LOG_INFO("llama_moe_cache: A/B %s early commit: %zu early, %zu late in early-arm tokens\n",
                    a ? "on " : "off", n_commit_early, n_commit_late);
                LLAMA_LOG_INFO("llama_moe_cache: A/B %s prompt ubatches: %zu, mean wall %.1f ms (PROMPT_ASYNC arm)\n",
                    a ? "on " : "off", lg_n[a], lg_n[a] ? lg_sum[a]*1000.0/lg_n[a] : 0.0);
                if (a == 1 && !lg_recs.empty()) {
                    std::string rl;
                    for (const auto & r : lg_recs) { rl += " " + std::to_string(r.first) + ":" + std::to_string(r.second.first) + ":" + std::to_string((int) (r.second.second*1000.0)); }
                    LLAMA_LOG_INFO("llama_moe_cache: prompt ubatches (request:arm:ms):%s\n", rl.c_str());
                }
                LLAMA_LOG_INFO("llama_moe_cache: A/B %s io: prefetch jobs < 0.2 ms %zu, >= 0.2 ms %zu\n",
                    a ? "on " : "off", io_fast_jobs[a], io_cold_jobs[a]);
                LLAMA_LOG_INFO("llama_moe_cache: A/B %s io: cached-read cold %.1f MiB per token (PF_READ=%d)\n",
                    a ? "on " : "off", ntok ? io_cold_read_bytes[a]/1048576.0/ntok : 0.0, pf_read_k);
                LLAMA_LOG_INFO("llama_moe_cache: A/B %s io: working-set filter checked %.1f MiB, skipped %.1f MiB per token\n",
                    a ? "on " : "off", ntok ? pf_ws_checked[a]/1048576.0/ntok : 0.0, ntok ? pf_ws_skipped[a]/1048576.0/ntok : 0.0);
                {
                    const double n = fit_n[a], den = n*fit_xx[a] - fit_x[a]*fit_x[a];
                    const double b = den > 0 ? (n*fit_xy[a] - fit_x[a]*fit_y[a])/den : 0.0, c = n > 0 ? (fit_y[a] - b*fit_x[a])/n : 0.0;
                    LLAMA_LOG_INFO("llama_moe_cache: A/B %s io-aux: prefetch push-to-pick %.3f ms per job (%zu); service fit %.3f ms + %.3f ms/MiB, mean %.2f MiB %.3f ms\n",
                        a ? "on " : "off", pick_n[a] ? pick_lat_s[a]*1000.0/pick_n[a] : 0.0, pick_n[a], c, b,
                        n > 0 ? fit_x[a]/n : 0.0, n > 0 ? fit_y[a]/n : 0.0);
                }
                LLAMA_LOG_INFO("llama_moe_cache: A/B %s io: prefetch push-to-done %.3f ms per job, staging push-to-done %.3f ms per job (%zu jobs)\n",
                    a ? "on " : "off", io_n_prefetch_arm[a] ? io_prefetch_lat_arm_s[a]*1000.0/io_n_prefetch_arm[a] : 0.0,
                    io_n_stage_arm[a] ? io_stage_lat_arm_s[a]*1000.0/io_n_stage_arm[a] : 0.0, io_n_stage_arm[a]);
            }
            LLAMA_LOG_INFO("llama_moe_cache: staging half-reuse wait %.1f ms total\n", defer_spin_s*1000.0);
        }
        if ((skip_rank > 0 || skip_wt_ratio > 0.0f) && n_cpu_total > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: LOSSY skip (R=%d, WT=%.2f): dropped %zu of %zu CPU-miss experts (%.1f%%); generation on arm %zu/%zu, off arm %zu/%zu\n",
                skip_rank, skip_wt_ratio, n_skipped_total, n_cpu_total, 100.0*n_skipped_total/n_cpu_total,
                n_skipped_arm[1], n_cpu_arm[1], n_skipped_arm[0], n_cpu_arm[0]);
        }
        if (lookahead_k > 0 && la_cold_total > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: i31 lookahead K=%d D=%d (%s): cold-miss recall = %.1f%% (%zu/%zu), pred cold = %zu (%.1f MiB/ub), dup skipped = %zu\n",
                lookahead_k, lookahead_dist, lookahead_dry ? "DRY" : "ACTIVE",
                100.0*la_cold_hit/la_cold_total, la_cold_hit, la_cold_total, la_pred_cold,
                tm_small.ubatches ? la_pushed_bytes/1048576.0/tm_small.ubatches : 0.0, la_dup_skipped);
        }
        log_tm("ubatch  > 8", tm_large);
        if (timing && tm_small.ubatches > 0 && (io_n_prefetch > 0 || io_n_evict > 0)) {
            LLAMA_LOG_INFO("llama_moe_cache: timers io worker (%d threads): %zu prefetch jobs, %zu evict jobs; ms per ubatch <= 8: prefetch %.2f, evict %.2f "
                "(summed over threads); prefetch push-to-done %.3f ms per job\n",
                io_n_threads, io_n_prefetch, io_n_evict, io_prefetch_s*1000.0/tm_small.ubatches, io_evict_s*1000.0/tm_small.ubatches,
                io_n_prefetch ? io_prefetch_lat_s*1000.0/io_n_prefetch : 0.0);
        }
        if (reader) {
            LLAMA_LOG_INFO("llama_moe_cache: direct I/O: %.2f MiB read%s\n", reader->bytes/1024.0/1024.0, reader->ok ? "" : ", disabled after a failed read");
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

int32_t llama_moe_cache::lookahead_k() const {
    return pimpl->lookahead_k;
}

int32_t llama_moe_cache::lookahead_dist() const {
    return pimpl->lookahead_dist;
}

ggml_tensor * llama_moe_cache::route_bias(int32_t il) const {
    if (il < 0 || il >= (int32_t) pimpl->layers.size()) {
        return nullptr;
    }
    return pimpl->layers[il].route_bias;
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts, ggml_tensor * pred_next_experts) const {
    // looped architectures (e.g. inkling2_loop) number the extra passes as virtual layers past the physical ones; the
    // cache is per physical layer, which the binding of the layer's expert tensor names
    int32_t il = layer.il;
    for (ggml_tensor * w : { layer.down_exps, layer.gate_up_exps, layer.up_exps, layer.gate_exps }) {
        if (w != nullptr) {
            const auto it = pimpl->bindings.find(w);
            if (it != pimpl->bindings.end()) {
                il = it->second.il;
            }
            break;
        }
    }
    if (il >= 0 && il < (int32_t) pimpl->layers.size()) {
        pimpl->layers[il].pred_ids    = pred_next_experts;
        pimpl->layers[il].weights_src = layer.weights;
    }
    ggml_context * ctx0 = g.ctx0;

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT)  : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s))) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }
    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    ggml_tensor * renorm = nullptr;
    if (pimpl->layers[il].renorm_dev != nullptr && selected_experts->ne[1] <= 8) {
        ggml_tensor * rd = pimpl->layers[il].renorm_dev;
        renorm = ggml_view_3d(ctx0, rd, 1, 1, selected_experts->ne[1], rd->nb[1], rd->nb[2], 0);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids, renorm };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        if (pimpl->early_expand != nullptr) {
            ggml_build_forward_expand(g.gf, pimpl->early_expand); // i22: same GPU split as the cached experts
            pimpl->early_expand = nullptr;
        }
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

bool llama_moe_cache::shexp_early(int64_t n_tokens) const {
    auto & p = *pimpl;
    if (p.ab_block > 0 && (p.ab_what & 256)) {
        if (n_tokens != 1) {
            return false;
        }
        // the arm on_new_ubatch will give this token: gen_run is still the previous count here
        const bool arm = p.ab_arm_of((size_t) (p.gen_run/p.ab_block)) != (bool) ((p.req_n + p.ab_flip) & 1);
        p.shexp_pred = arm ? 1 : 0;
        p.shexp_graphs[arm ? 1 : 0]++;
        return arm;
    }
    return p.shexp_env;
}

void llama_moe_cache::set_early(ggml_tensor * t) const {
    pimpl->early_expand = t;
}

void llama_moe_cache::begin_ubatch() {
    pimpl->ubatch_signalled = true;
    pimpl->ubatch_started   = true;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
    return pimpl->get_scales(w, kind);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

bool llama_moe_cache::upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size) {
    if (!pimpl->reader) {
        return false;
    }
    pimpl->uploads.push_back({ dst, offset, (const uint8_t *) w->data + offset, size });
    return true;
}

void llama_moe_cache::flush_uploads(ggml_backend_t backend) {
    if (!pimpl->uploads.empty()) {
        pimpl->reader->upload(backend, pimpl->uploads);
        pimpl->uploads.clear();
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    if (pimpl->reader) {
        for (const auto & [backend, st] : pimpl->reader->stages) {
            res[ggml_backend_buffer_get_type(st.buf.get())] += ggml_backend_buffer_get_size(st.buf.get());
        }
    }
    return res;
}
