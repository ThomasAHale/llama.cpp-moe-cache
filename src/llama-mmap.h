#pragma once

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <cstdio>

// staging buffer size for direct I/O reads, 64MB works well for NVMe drives
#define LLAMA_DIRECT_IO_BUFFER_SIZE (64 * 1024 * 1024)

struct llama_file;
struct llama_mmap;
struct llama_mlock;

using llama_files  = std::vector<std::unique_ptr<llama_file>>;
using llama_mmaps  = std::vector<std::unique_ptr<llama_mmap>>;
using llama_mlocks = std::vector<std::unique_ptr<llama_mlock>>;

struct llama_file {
    llama_file(const char * fname, const char * mode, bool use_direct_io = false);
    llama_file(FILE * file);
    ~llama_file();

    size_t tell() const;
    size_t size() const;

    int file_id() const; // fileno overload

    void seek(size_t offset, int whence) const;

    void read_raw(void * ptr, size_t len);
    void read_raw_unsafe(void * ptr, size_t len);
    void read_aligned_chunk(void * dest, size_t size);
    uint32_t read_u32();

    void write_raw(const void * ptr, size_t len) const;
    void write_u32(uint32_t val) const;

    size_t read_alignment() const;
    const char * path() const;
    bool has_direct_io() const;
private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_mmap {
    // list of [first, last) byte ranges within a file
    using ranges = std::vector<std::pair<size_t, size_t>>;

    llama_mmap(const llama_mmap &) = delete;
    llama_mmap(struct llama_file * file, size_t prefetch = (size_t) -1, bool numa = false,
               const ranges & lazy_ranges = {});
    ~llama_mmap();

    size_t size() const;
    void * addr() const;

    void unmap_fragment(size_t first, size_t last);

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_mlock {
    llama_mlock();
    ~llama_mlock();

    void init(void * ptr);
    void grow_to(size_t target_size);

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_memory_range {
    const void * addr;
    size_t size;
};

using llama_memory_ranges = std::vector<llama_memory_range>;

// Prefetch the host pages covering these memory ranges.
void llama_prefetch(llama_memory_ranges mr);

// Drop the host pages fully inside these ranges from the process working set (Windows: to the standby list).
// The mapping stays valid; a later touch faults the pages back in. No-op elsewhere.
void llama_evict(const llama_memory_ranges & mr);

// Installed physical memory in bytes, 0 if unknown.
size_t llama_physical_memory();

// Page faults (soft + hard) of this process so far, 0 if unknown (Windows only).
size_t llama_page_fault_count();

// For each range: true if its first, middle and last pages are in this process's working set (Windows only; false
// elsewhere or on error). One batched query for all ranges.
void llama_ranges_resident(const llama_memory_ranges & mr, std::vector<uint8_t> & resident);

// Read byte ranges of mapped model files through the file cache (buffered positional ReadFile into a scratch buffer,
// data discarded): the mapped view shares those pages, so they become resident. Safe from several threads at once.
// Returns the bytes read (0 elsewhere or on error).
size_t llama_read_cached(const llama_memory_ranges & mr);

// Kernel-mode CPU time of this process so far, in ms (Windows only, 0 elsewhere).
double llama_process_kernel_ms();

// i23.1: system available memory, system file cache and this process's working set, in GiB (Windows only, 0 elsewhere)
void llama_mem_state(double & avail_gib, double & cache_gib, double & ws_gib);

// i25: hard working-set maximum for this process (pages over it go to standby); max_bytes 0 removes the hard maximum.
// Returns false on error (Windows only; false elsewhere).
bool llama_ws_hard_max(size_t max_bytes);

// i26.1: private working set and private bytes (commit) of this process, in GiB (Windows only, 0 elsewhere)
void llama_mem_private(double & private_ws_gib, double & private_bytes_gib);

// Unbuffered direct reads of byte ranges of mapped model files, bypassing the page cache (Windows only).
// src is an address inside a llama_mmap view; buf must be 4096-aligned with room for llama_direct_span(size) bytes.
// On success data points at the bytes of src inside buf.
struct llama_direct_op {
    const void    * src;
    size_t          size;
    uint8_t       * buf;
    const uint8_t * data = nullptr;
};
size_t llama_direct_span(size_t size);
bool   llama_direct_available(const void * src);
bool   llama_direct_read(std::vector<llama_direct_op> & ops);
