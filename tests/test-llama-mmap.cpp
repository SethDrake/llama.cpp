#include "testing.h"

#include "../src/llama-mmap.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#include <malloc.h>
#endif

static constexpr size_t test_file_size = LLAMA_DIRECT_IO_BUFFER_SIZE + 3*1024*1024 + 1;
static constexpr size_t test_io_size   = 1024*1024;

static uint8_t test_byte(size_t offset) {
    // Mix high offset bits into each byte to detect repeated chunks.
    uint64_t value = offset;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return static_cast<uint8_t>(value ^ (value >> 31));
}

static bool matches(const void * data, size_t offset, size_t size) {
    const auto * bytes = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < size; ++i) {
        if (bytes[i] != test_byte(offset + i)) {
            return false;
        }
    }
    return true;
}

static void check_test_pattern(testing & t) {
    uint8_t buffer[256];
    for (size_t i = 0; i < sizeof(buffer); ++i) {
        buffer[i] = test_byte(i);
    }
    t.assert_true("reject data repeated after 512 KiB", !matches(buffer, 512 * 1024, sizeof(buffer)));
    t.assert_true("reject data repeated after a direct I/O chunk", !matches(buffer, LLAMA_DIRECT_IO_BUFFER_SIZE, sizeof(buffer)));
}

struct temporary_file {
    std::filesystem::path path;

    temporary_file() {
        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() / ("test-llama-mmap-" + std::to_string(now) + ".bin");
    }

    ~temporary_file() {
        std::error_code error;
        std::filesystem::remove(path, error);
    }
};

struct aligned_buffer {
    void * data = nullptr;

    aligned_buffer(size_t alignment, size_t size) {
        alignment = std::max(alignment, alignof(std::max_align_t));
#if defined(_WIN32)
        data = _aligned_malloc(size, alignment);
#else
        if (posix_memalign(&data, alignment, size) != 0) {
            data = nullptr;
        }
#endif
    }

    ~aligned_buffer() {
#if defined(_WIN32)
        _aligned_free(data);
#else
        free(data);
#endif
    }

    aligned_buffer(const aligned_buffer &) = delete;
    aligned_buffer & operator=(const aligned_buffer &) = delete;
};

static void write_test_file(const std::filesystem::path & path) {
    std::ofstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("failed to create test file");
    }

    std::vector<uint8_t> buffer(test_io_size);
    for (size_t offset = 0; offset < test_file_size; offset += buffer.size()) {
        const size_t size = std::min(buffer.size(), test_file_size - offset);
        for (size_t i = 0; i < size; ++i) {
            buffer[i] = test_byte(offset + i);
        }
        file.write(reinterpret_cast<const char *>(buffer.data()), size);
        if (!file) {
            throw std::runtime_error("failed to write test file");
        }
    }
}

static void check_file(testing & t, const std::filesystem::path & path, bool use_direct_io) {
    llama_file file(path.string().c_str(), "rb", use_direct_io);
    if (use_direct_io && !file.has_direct_io()) {
        t.skip("direct I/O is unavailable for the test file");
        return;
    }
    t.assert_equal("requested I/O mode", use_direct_io, file.has_direct_io());
    t.assert_equal(test_file_size, file.size());
    t.assert_true("read alignment is nonzero", file.read_alignment() != 0);

    const size_t alignment = file.read_alignment();
    const std::vector<std::pair<size_t, size_t>> ranges = {
        { 0, 1 },
        { 1, 31 },
        { alignment - 1, alignment + 3 },
        { LLAMA_DIRECT_IO_BUFFER_SIZE - 11, 27 },
        { test_file_size - 31, 31 },
        { 1, LLAMA_DIRECT_IO_BUFFER_SIZE + 31 },
        { 1, test_file_size - 1 },
        {0, test_file_size}
    };
    for (const auto & range : ranges) {
        std::vector<uint8_t> buffer(range.second);
        file.seek(range.first, SEEK_SET);
        file.read_raw(buffer.data(), buffer.size());
        t.assert_equal("I/O mode after read", use_direct_io, file.has_direct_io());
        t.assert_true("read expected bytes", matches(buffer.data(), range.first, buffer.size()));
        t.assert_equal(range.first + range.second, file.tell());
    }

    std::vector<uint8_t> buffer(test_io_size - 1);
    file.seek(0, SEEK_SET);
    for (size_t offset = 0; offset < test_file_size; offset += buffer.size()) {
        const size_t size = std::min(buffer.size(), test_file_size - offset);
        file.read_raw(buffer.data(), size);
        t.assert_equal("I/O mode after sequential read", use_direct_io, file.has_direct_io());
        t.assert_true("sequential read expected bytes", matches(buffer.data(), offset, size));
        t.assert_equal(offset + size, file.tell());
    }

    const size_t unsafe_size = ((LLAMA_DIRECT_IO_BUFFER_SIZE + 3 * alignment - 1) / alignment) * alignment;
    aligned_buffer buffer_aligned(alignment, unsafe_size);
    t.assert_true("allocate aligned buffer", buffer_aligned.data != nullptr);
    if (buffer_aligned.data != nullptr) {
        const size_t offset = 7 * alignment;
        file.seek(offset, SEEK_SET);
        file.read_raw_unsafe(buffer_aligned.data, unsafe_size);
        t.assert_equal("I/O mode after unsafe read", use_direct_io, file.has_direct_io());
        t.assert_true("unsafe read expected bytes", matches(buffer_aligned.data, offset, unsafe_size));
        t.assert_equal(offset + unsafe_size, file.tell());

        const size_t final_offset = (test_file_size - 1) & ~(alignment - 1);
        file.seek(final_offset, SEEK_SET);
        file.read_raw_unsafe(buffer_aligned.data, alignment);
        t.assert_equal("I/O mode after unsafe EOF read", use_direct_io, file.has_direct_io());
        t.assert_true("unsafe EOF read expected bytes", matches(buffer_aligned.data, final_offset, test_file_size - final_offset));
        t.assert_equal(test_file_size, file.tell());
    }
}

static void check_direct_io_fallback(testing & t, const std::filesystem::path & path) {
    llama_file file(path.string().c_str(), "rb", true);
    if (!file.has_direct_io()) {
        t.skip("direct I/O is unavailable for the test file");
        return;
    }
    t.assert_true("direct I/O is enabled before fallback", file.has_direct_io());

    const size_t alignment = file.read_alignment();
    aligned_buffer buffer(alignment, alignment + 1);
    if (!t.assert_true("allocate aligned buffer", buffer.data != nullptr)) {
        return;
    }
    auto * unaligned = static_cast<uint8_t *>(buffer.data) + 1;
    const size_t offset = 7 * alignment;
    file.seek(offset, SEEK_SET);
    file.read_raw_unsafe(unaligned, alignment);

#ifdef _WIN32
    t.assert_true("unaligned read disables direct I/O", !file.has_direct_io());
    t.assert_equal(size_t(1), file.read_alignment());
#endif
    t.assert_true("fallback read expected bytes", matches(unaligned, offset, alignment));
    t.assert_equal(offset + alignment, file.tell());

    file.read_raw(unaligned, alignment);
#ifdef _WIN32
    t.assert_true("subsequent read stays buffered", !file.has_direct_io());
#endif
    t.assert_true("subsequent read expected bytes", matches(unaligned, offset + alignment, alignment));
    t.assert_equal(offset + 2 * alignment, file.tell());
}

static void check_mmap(testing & t, const std::filesystem::path & path) {
    if (!llama_mmap::SUPPORTED) {
        return;
    }

    llama_file file(path.string().c_str(), "rb");
    llama_mmap mapping(&file, 0, false);
    t.assert_equal(test_file_size, mapping.size());
    const auto * data = static_cast<const uint8_t *>(mapping.addr());
    t.assert_true("mapping has an address", data != nullptr);
    if (data != nullptr) {
        t.assert_true("first byte", matches(data, 0, 1));
        t.assert_true("chunk boundary", matches(data + LLAMA_DIRECT_IO_BUFFER_SIZE - 11, LLAMA_DIRECT_IO_BUFFER_SIZE - 11, 27));
        t.assert_true("last bytes", matches(data + test_file_size - 31, test_file_size - 31, 31));
    }
}

#if defined(_WIN32)
// the pages of [addr, addr + size) in the working set of the process
static size_t resident_pages(const uint8_t * addr, size_t size) {
    std::vector<PSAPI_WORKING_SET_EX_INFORMATION> pages(size/4096);
    for (size_t i = 0; i < pages.size(); ++i) {
        pages[i].VirtualAddress = const_cast<uint8_t *>(addr) + i*4096;
    }
    if (!K32QueryWorkingSetEx(GetCurrentProcess(), pages.data(), (DWORD) (pages.size()*sizeof(pages[0])))) {
        throw std::runtime_error("QueryWorkingSetEx failed");
    }
    return std::count_if(pages.begin(), pages.end(), [](const auto & p) { return p.VirtualAttributes.Valid != 0; });
}
#endif

static void check_page_out(testing & t, const std::filesystem::path & path) {
#if defined(_WIN32)
    llama_file file(path.string().c_str(), "rb");
    llama_mmap mapping(&file, 0, false);
    const auto * data = static_cast<const uint8_t *>(mapping.addr());

    const size_t page  = 4096;
    const size_t total = test_file_size/page*page;

    llama_page_in(data, test_file_size);
    t.assert_equal("paged in", total/page, resident_pages(data, total));

    // the range starts and ends inside a page: these two pages stay
    const size_t first = 100*page;
    const size_t n     = 8000;
    const auto   t0    = std::chrono::steady_clock::now();
    const size_t out   = llama_page_out(data + first - 1, n*page + 2);
    const auto   t1    = std::chrono::steady_clock::now();
    printf("paged out %zu MiB in %.2f ms\n", out/1024/1024, std::chrono::duration<double, std::milli>(t1 - t0).count());
    t.assert_equal("bytes paged out", n*page, out);
    t.assert_equal("not resident", size_t(0), resident_pages(data + first, n*page));
    t.assert_equal("pages before", size_t(100), resident_pages(data, first));
    t.assert_equal("pages after", total/page - 100 - n, resident_pages(data + first + n*page, total - first - n*page));
    t.assert_true("contents after the page-out", matches(data, 0, test_file_size));

    // an unaligned range of several chunks, paged in by several threads
    const size_t n_tail = total/page - 100;
    t.assert_equal("tail paged out", n_tail*page, llama_page_out(data + first, n_tail*page));
    t.assert_equal("tail not resident", size_t(0), resident_pages(data + first, n_tail*page));
    llama_page_in(data + first + 1, (n_tail - 1)*page);
    t.assert_equal("tail paged in", n_tail, resident_pages(data + first, n_tail*page));
    t.assert_true("contents after the page-in", matches(data, 0, test_file_size));

    // scattered ranges, as the cached experts of a restore; an empty and a null range are skipped
    t.assert_equal("paged out for the ranges", n_tail*page, llama_page_out(data + first, n_tail*page));
    std::vector<std::pair<const void *, size_t>> ranges = { { nullptr, page }, { data + first, 0 } };
    const size_t n_ranges = n_tail/64;
    for (size_t i = 0; i < n_ranges; ++i) {
        ranges.emplace_back(data + first + i*64*page, 16*page);
    }
    llama_page_in(ranges);
    size_t n_in = 0;
    for (size_t i = 0; i < n_ranges; ++i) {
        n_in += resident_pages(data + first + i*64*page, 16*page);
    }
    t.assert_equal("ranges paged in", n_ranges*16, n_in);
    t.assert_true("contents after the page-in of ranges", matches(data, 0, test_file_size));
    llama_page_in(std::vector<std::pair<const void *, size_t>>());

    t.assert_equal("less than a page", size_t(0), llama_page_out(data + 1, page));

    // private memory would go to the page file
    std::vector<uint8_t> heap(1024*1024, 1);
    t.assert_equal("private memory is left alone", size_t(0), llama_page_out(heap.data(), heap.size()));

    const size_t avail = llama_ram_available();
    t.assert_true("available memory", avail > 0 && avail != SIZE_MAX);
#else
    (void) path;
    t.skip("Windows only");
#endif
}

static void check_read_direct(testing & t, const std::filesystem::path & path) {
#if defined(_WIN32)
    auto file = std::make_unique<llama_file>(path.string().c_str(), "rb");
    llama_mmap mapping(file.get(), 0, false);
    file.reset(); // the model closes its files after the load
    const auto * data = static_cast<const uint8_t *>(mapping.addr());

    if (!mapping.can_read_direct()) {
        t.skip("unbuffered reads are unavailable for the test file");
        return;
    }

    const size_t page = 4096;
    std::vector<uint8_t> buf(4*1024*1024 + 3*page);

    llama_page_in(data, test_file_size);
    llama_page_out(data, test_file_size);
    const size_t resident = resident_pages(data, test_file_size/page*page);

    const std::pair<size_t, size_t> ranges[] = {
        { 0, 1 }, { 0, page }, { 1, page + 1 }, { page - 1, page + 1 }, { 123457, 123457 + 4*1024*1024 },
        { test_file_size - 1, test_file_size }, { test_file_size - 3*page - 5, test_file_size },
    };
    for (const auto & [first, last] : ranges) {
        for (size_t shift : { 0, 1 }) {
            const void * res = mapping.read_direct(buf.data() + shift, first, last - shift*(last - first > 1));
            t.assert_true("direct read", res != nullptr && matches(res, first, last - first - shift*(last - first > 1)));
        }
    }
    t.assert_true("empty range",         mapping.read_direct(buf.data(), 5, 5) == nullptr);
    t.assert_true("past the end",        mapping.read_direct(buf.data(), 0, test_file_size + 1) == nullptr);

    // several threads on the same mapping
    std::atomic<size_t> n_ok { 0 };
    std::vector<std::thread> threads;
    const size_t chunk    = 1024*1024;
    const size_t n_chunks = (test_file_size + chunk - 1)/chunk;
    for (size_t ith = 0; ith < 4; ++ith) {
        threads.emplace_back([&, ith] {
            std::vector<uint8_t> own(chunk + 3*page);
            for (size_t i = ith; i < n_chunks; i += 4) {
                const size_t last = std::min(test_file_size, (i + 1)*chunk);
                const void * res  = mapping.read_direct(own.data(), i*chunk, last);
                n_ok += res != nullptr && matches(res, i*chunk, last - i*chunk);
            }
        });
    }
    for (auto & th : threads) {
        th.join();
    }
    t.assert_equal("threads", n_chunks, n_ok.load());
    t.assert_equal("the reads page nothing in", resident, resident_pages(data, test_file_size/page*page));

    llama_page_in(data, test_file_size);
    t.assert_true("resident", llama_page_resident(data + 1, test_file_size - 1));
    llama_page_out(data + 8*1024*1024, 64*1024*4);
    t.assert_true("a hole", !llama_page_resident(data, test_file_size));
    t.assert_true("before the hole", llama_page_resident(data, 8*1024*1024));
    t.assert_true("one byte", llama_page_resident(data, 1));

    // the pages of a copy-on-write view are in memory for the device
    void * view = mapping.map_copy(page, 5*page);
    t.assert_true("copy view", view != nullptr && !mapping.can_read_direct());
    mapping.unmap_copy(view);
    t.assert_true("no copy view", mapping.can_read_direct());
#else
    (void) path;
    t.skip("Windows only");
#endif
}

int main() {
    testing t;
    temporary_file test_file;
    t.test("test_pattern", [&] (testing & t) { check_test_pattern(t); });
    t.test("write_test_file", [&] (testing &) { write_test_file(test_file.path); });

    t.test("llama_file.buffered", [&] (testing & t) { check_file(t, test_file.path, false); });
    t.test("llama_file.direct", [&] (testing & t) { check_file(t, test_file.path, true); });
    t.test("llama_file.direct_fallback", [&] (testing & t) { check_direct_io_fallback(t, test_file.path); });
    t.test("llama_mmap", [&] (testing & t) { check_mmap(t, test_file.path); });
    t.test("llama_page_out", [&] (testing & t) { check_page_out(t, test_file.path); });
    t.test("llama_mmap.read_direct", [&] (testing & t) { check_read_direct(t, test_file.path); });
    return t.summary();
}
