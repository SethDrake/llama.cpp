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

    // a private copy-on-write view of [first, last) of the file, at the returned address, or nullptr if not supported
    // unlike the read-only mapping it can be pinned for device reads (Windows); it lives until unmap_copy or the end of the mapping
    void * map_copy(size_t first, size_t last);
    void   unmap_copy(void * ptr);

    // reads [first, last) of the file from the disk past the file cache, so that it takes no memory but buf (Windows only)
    // buf holds at least last - first + 3*4096 bytes, of any alignment; returns the address of first in buf, or nullptr
    // may be called from several threads at once
    const void * read_direct(void * buf, size_t first, size_t last) const;

    // false: read_direct() always fails, or the file is held in memory by a copy-on-write view
    bool can_read_direct() const;

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

// reads the pages of [addr, addr + size) into memory (a file mapping is paged in from the disk), blocking until they are resident
void llama_page_in(const void * addr, size_t size);

// the same for many ranges at once, given as (address, size)
void llama_page_in(const std::vector<std::pair<const void *, size_t>> & ranges);

// takes the whole pages of a file mapping in [addr, addr + size) out of the working set of the process (Windows only):
// they stay cached until the memory is needed, and are then reused before the pages the process still holds
// other memory and the pages locked in RAM are left alone; returns the bytes taken out
size_t llama_page_out(const void * addr, size_t size);

// true if [addr, addr + size) is in the working set of the process, checked for one page in 64 KiB; always true if unknown (not Windows)
bool llama_page_resident(const void * addr, size_t size);

// the physical memory available without paging other memory out, SIZE_MAX if unknown (only known on Windows)
size_t llama_ram_available();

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
