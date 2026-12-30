#pragma once
// The decode kernels from the host's side (kernels/hip/decode_shell.h). A program is what a launch refers to: the parameter table, the memory the phases work in, the reply. There are two, the window
// pass over the trunk and the draft chain of the MTP block. A code object holds the kernel of a program for one number of tokens per pass.
#include <cstddef>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "gpu/device.h"
#include "gpu/module.h"
#include "kernels/hip/round_params.h"

namespace maavo::engine {

// What a launch leaves for the host
struct DecodeReply {
    maavo_pk::Ctl ctl;
    int tokens[64];                                             // PGlobalW::out_token: best token of every position; or PMtp::d_tok: the drafts
    int routes[maavo_pk::kWMax * maavo_pk::kLogLayers * 8];     // PGlobalW::route_log
};
static_assert(maavo_pk::kMaxCatch + maavo_pk::kMaxDraft - 1 <= maavo_pk::kWMax * maavo_pk::kLogLayers);   // rows of a draft chain

class DecodeProgram {
public:
    maavo_pk::PGlobalW g{};         // host copy of the table
    DecodeReply* reply = nullptr;   // pinned: see read()

    DecodeProgram() = default;
    ~DecodeProgram();
    DecodeProgram(const DecodeProgram&) = delete;
    DecodeProgram& operator=(const DecodeProgram&) = delete;

    // Divides a grid of `wgs` workgroups between workers and streamers (kernels/hip/decode_stream.h): `streamers` of them, fewer when too few have a WGP to themselves. depth: pages a wave of
    // theirs has on their way (4, 8 or 16), mib: how far they read ahead. Before open(), or later while no launch runs: another number of workers gives other rounding.
    void split_grid(int wgs, int streamers, int depth, int mib);
    // The caller has put the model and the dimensions into g (the fields up to engram_type). layers and mtp are the host's copies of what g.layers and g.mtp point to; mtp null: the trunk.
    // Chooses the function of every phase, allocates the memory and uploads the table. Throws `unsupported: ..` when blocks differ in the type of a matrix that must be the same in all of them.
    // log_routes: keep the experts of every token; profile: memory for the stamps.
    void open(const maavo_pk::PLayer* layers, const maavo_pk::PMtp* mtp, bool log_routes, bool profile);
    const maavo_pk::PGlobalW* table() const { return table_.as<maavo_pk::PGlobalW>(); }
    std::size_t bytes() const { return memory_.size(); }
    int static_pages() const { return static_pages_; }   // of 4 KB: the matrices that do not depend on the routing, with the screened head if there is one

    // Queues the copy of the results into `reply`: the control block, `tokens` tokens and `rows` rows of the routing log. And of the stamps, if there are any
    void read(hipStream_t stream, int tokens, int rows);
    // After a launch that gave up at a barrier: the next one starts from zero
    void clear_control();
    // The stamps of the last launch that read() copied: (phase, microseconds from the barrier before it to the one behind it), and per barrier and workgroup the times at which the workgroup had done
    // its work and saw the barrier open, in microseconds from the start. ticks per millisecond: the device's wall clock
    std::vector<std::pair<int, double>> phase_times(int ticks) const;
    std::vector<double> workgroup_times(int ticks) const;

private:
    void choose_functions(const maavo_pk::PLayer* layers, const maavo_pk::PMtp* mtp);
    std::vector<maavo_pk::PStream> matrices(const maavo_pk::PLayer* layers) const;
    gpu::DeviceBuffer table_, memory_;
    unsigned long long* prof_ = nullptr;   // pinned
    int static_pages_ = 0;
};

class DecodeObject {
public:
    // Loads the embedded code object `name`, or the one in `file`, and tells its kernel where the functions are that a pass of the program calls. Throws `unsupported: ..` when one is missing.
    DecodeObject(const std::string& name, const char* kernel, const maavo_pk::PGlobalW& g, const std::string& file = "");
    const gpu::Module& module() const { return *mod_; }
    // One cooperative launch: every workgroup is on the GPU for as long as the pass takes
    template <class... A>
    void launch(hipStream_t stream, const DecodeProgram& p, A... args) const {
        const maavo_pk::PGlobalW* table = p.table();
        void* argv[] = {static_cast<void*>(&table), static_cast<void*>(&args)...};
        MAAVO_HIP(hipModuleLaunchCooperativeKernel(fn_, static_cast<unsigned>(p.g.n_wg + p.g.streamers), 1, 1, 256, 1, 1, 0, stream, argv));
    }

private:
    std::unique_ptr<gpu::Module> mod_;
    hipFunction_t fn_ = nullptr;
};

// Several arrays in one zeroed device allocation, each at a multiple of 256 bytes
class ArrayPlan {
public:
    template <class T>
    void add(T*& p, std::size_t bytes) { wants_.push_back({reinterpret_cast<void**>(const_cast<std::remove_const_t<T>**>(&p)), (bytes + 255) / 256 * 256}); }
    void place(gpu::DeviceBuffer& buf) const;   // allocates and sets the pointers

private:
    struct Want { void** at; std::size_t bytes; };
    std::vector<Want> wants_;
};

} // namespace maavo::engine
