#include "ggml-rpc.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "transport.h"
#include "log.h"

#include <array>
#include <chrono>
#include <cinttypes>
#include <cstddef>
#include <optional>
#include <string>
#include <thread>
#include <vector>
#include <queue>
#include <type_traits>
#include <condition_variable>
#include <future>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <algorithm>
#include <map>
#include <tuple>
#include <atomic>

namespace fs = std::filesystem;

// macro for nicer error messages on server crash
#define RPC_STATUS_ASSERT(x) if (!(x)) GGML_ABORT("Remote RPC server crashed or returned malformed response")

// all RPC structures must be packed
#pragma pack(push, 1)
// ggml_tensor is serialized into rpc_tensor
struct rpc_tensor {
    uint64_t id;
    uint32_t type;
    uint64_t buffer;
    uint32_t ne[GGML_MAX_DIMS];
    uint32_t nb[GGML_MAX_DIMS];
    uint32_t op;
    int32_t  op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];
    int32_t  flags;
    uint64_t src[GGML_MAX_SRC];
    uint64_t view_src;
    uint64_t view_offs;
    uint64_t data;
    char name[GGML_MAX_NAME];

    int32_t use_count;
};

static_assert(sizeof(rpc_tensor) % 8 == 0, "rpc_tensor size must be multiple of 8");

// RPC commands
enum rpc_cmd {
    RPC_CMD_ALLOC_BUFFER = 0,
    RPC_CMD_GET_ALIGNMENT,
    RPC_CMD_GET_MAX_SIZE,
    RPC_CMD_BUFFER_GET_BASE,
    RPC_CMD_FREE_BUFFER,
    RPC_CMD_BUFFER_CLEAR,
    RPC_CMD_SET_TENSOR,
    RPC_CMD_SET_TENSOR_HASH,
    RPC_CMD_GET_TENSOR,
    RPC_CMD_COPY_TENSOR,
    RPC_CMD_GRAPH_COMPUTE,
    RPC_CMD_GET_DEVICE_MEMORY,
    RPC_CMD_INIT_TENSOR,
    RPC_CMD_GET_ALLOC_SIZE,
    RPC_CMD_HELLO,
    RPC_CMD_DEVICE_COUNT,
    RPC_CMD_GRAPH_RECOMPUTE,
    RPC_CMD_MEMSET_TENSOR,
    RPC_CMD_SET_TENSOR_2D,
    RPC_CMD_GET_TENSOR_2D,
    RPC_CMD_COMM_INIT,
    RPC_CMD_COMM_ALLREDUCE,
    RPC_CMD_COMM_FREE,
    RPC_CMD_SUPPORTS_OP,
    // fork extension: only sent when the server advertises RPC_DISPATCHER_FLAGS_SET_TENSOR_FILE
    RPC_CMD_SET_TENSOR_FILE,
    RPC_CMD_FILE_IDENTITY,
    // fork extension: only sent when the server advertises RPC_DISPATCHER_FLAGS_SET_TENSOR_DELTA
    RPC_CMD_SET_TENSOR_DELTA,
    // fork extension: only sent when the server advertises RPC_DISPATCHER_FLAGS_TENSOR_F16
    RPC_CMD_SET_TENSOR_F16,
    RPC_CMD_GET_TENSOR_F16,
    RPC_CMD_NONE,
    RPC_CMD_COUNT,
};

static_assert(RPC_CMD_HELLO == 14, "RPC_CMD_HELLO must be always 14");

static const char * rpc_cmd_name(enum rpc_cmd cmd) {
    switch (cmd) {
        case RPC_CMD_ALLOC_BUFFER:      return "ALLOC_BUFFER";
        case RPC_CMD_GET_ALIGNMENT:     return "GET_ALIGNMENT";
        case RPC_CMD_GET_MAX_SIZE:      return "GET_MAX_SIZE";
        case RPC_CMD_BUFFER_GET_BASE:   return "BUFFER_GET_BASE";
        case RPC_CMD_FREE_BUFFER:       return "FREE_BUFFER";
        case RPC_CMD_BUFFER_CLEAR:      return "BUFFER_CLEAR";
        case RPC_CMD_SET_TENSOR:        return "SET_TENSOR";
        case RPC_CMD_SET_TENSOR_HASH:   return "SET_TENSOR_HASH";
        case RPC_CMD_GET_TENSOR:        return "GET_TENSOR";
        case RPC_CMD_COPY_TENSOR:       return "COPY_TENSOR";
        case RPC_CMD_GRAPH_COMPUTE:     return "GRAPH_COMPUTE";
        case RPC_CMD_GET_DEVICE_MEMORY: return "GET_DEVICE_MEMORY";
        case RPC_CMD_INIT_TENSOR:       return "INIT_TENSOR";
        case RPC_CMD_GET_ALLOC_SIZE:    return "GET_ALLOC_SIZE";
        case RPC_CMD_HELLO:             return "HELLO";
        case RPC_CMD_DEVICE_COUNT:      return "DEVICE_COUNT";
        case RPC_CMD_GRAPH_RECOMPUTE:   return "GRAPH_RECOMPUTE";
        case RPC_CMD_MEMSET_TENSOR:     return "MEMSET_TENSOR";
        case RPC_CMD_SET_TENSOR_2D:     return "SET_TENSOR_2D";
        case RPC_CMD_GET_TENSOR_2D:     return "GET_TENSOR_2D";
        case RPC_CMD_COMM_INIT:         return "COMM_INIT";
        case RPC_CMD_COMM_ALLREDUCE:    return "COMM_ALLREDUCE";
        case RPC_CMD_COMM_FREE:         return "COMM_FREE";
        case RPC_CMD_SUPPORTS_OP:       return "SUPPORTS_OP";
        case RPC_CMD_SET_TENSOR_FILE:   return "SET_TENSOR_FILE";
        case RPC_CMD_FILE_IDENTITY:     return "FILE_IDENTITY";
        case RPC_CMD_SET_TENSOR_DELTA:  return "SET_TENSOR_DELTA";
        case RPC_CMD_SET_TENSOR_F16:    return "SET_TENSOR_F16";
        case RPC_CMD_GET_TENSOR_F16:    return "GET_TENSOR_F16";
        case RPC_CMD_NONE:              return "NONE";
        default:                        return "UNKNOWN";
    }
}

// Try RPC_CMD_SET_TENSOR_HASH first when data size is larger than this threshold
const size_t HASH_THRESHOLD = 10 * 1024 * 1024;

// Maximum number of graphs cached per device; client and server must use the same value
// so that both sides clear their caches at the same point in the message stream
const size_t GRAPH_CACHE_MAX = 1024;

struct rpc_msg_hello_req {
    uint8_t conn_caps[RPC_CONN_CAPS_SIZE];
};

// server feature flags in rpc_msg_hello_rsp::flags
enum rpc_dispatcher_flags : uint8_t {
    RPC_DISPATCHER_FLAGS_SEND_TENSOR_HASH = 1 << 0, // client should try SET_TENSOR_HASH before sending tensor data
    // fork extension (high bits to stay clear of upstream flag allocations): the server was started
    // with --model-dir and accepts RPC_CMD_FILE_IDENTITY + RPC_CMD_SET_TENSOR_FILE. Stock clients ignore unknown bits.
    // 1 << 7 was the first version of the extension (file size check only); it is no longer advertised,
    // so clients of that version keep sending tensor data to these servers instead of skipping the check.
    RPC_DISPATCHER_FLAGS_SET_TENSOR_FILE  = 1 << 6,
    // fork extension, third version: only set together with SET_TENSOR_FILE. The server also accepts the extended
    // FILE_IDENTITY request (rpc_msg_file_identity_ext trailer: load totals) and answers it with
    // rpc_msg_file_identity_rsp_ext (refusal reason). Second-version clients do not know the bit and keep sending the
    // plain request, which these servers still accept; to second-version servers new clients send the plain request.
    RPC_DISPATCHER_FLAGS_FILE_LOAD_TOTALS = 1 << 5,
    // fork extension: the server accepts RPC_CMD_SET_TENSOR_DELTA. It keeps the last payload of each delta region
    // and writes the whole region to the device on every delta, so the device memory may be reused in between.
    // Bits 5-7 are taken, so this one sits lower; the -Wswitch duplicate-case guard below catches an upstream collision
    RPC_DISPATCHER_FLAGS_SET_TENSOR_DELTA = 1 << 4,
    // fork extension: the server accepts RPC_CMD_SET_TENSOR_F16 and RPC_CMD_GET_TENSOR_F16: a whole contiguous f32
    // tensor crosses the connection as f16 and is converted on the server. Used for the activations that the
    // scheduler copies between devices, never for weights or for results read by the application.
    RPC_DISPATCHER_FLAGS_TENSOR_F16       = 1 << 3,
    // fork extension, first version: never set any more, but reserved so that upstream cannot reuse the bit
    RPC_DISPATCHER_FLAGS_FORK_V1_RESERVED = 1 << 7,
};

struct rpc_msg_hello_rsp {
    uint8_t major;
    uint8_t minor;
    uint8_t patch;
    uint8_t flags;
    uint8_t conn_caps[RPC_CONN_CAPS_SIZE];
};

struct rpc_msg_device_count_rsp {
    uint32_t device_count;
};

struct rpc_msg_get_alloc_size_req {
    uint32_t   device;
    rpc_tensor tensor;
    rpc_tensor srcs[GGML_MAX_SRC];
};

struct rpc_msg_get_alloc_size_rsp {
    uint64_t alloc_size;
};

struct rpc_msg_init_tensor_req {
    rpc_tensor tensor;
};

struct rpc_msg_alloc_buffer_req {
    uint32_t device;
    uint64_t size;
};

struct rpc_msg_alloc_buffer_rsp {
    uint64_t remote_ptr;
    uint64_t remote_size;
};

struct rpc_msg_get_alignment_req {
    uint32_t device;
};

struct rpc_msg_get_alignment_rsp {
    uint64_t alignment;
};

struct rpc_msg_get_max_size_req {
    uint32_t device;
};

struct rpc_msg_get_max_size_rsp {
    uint64_t max_size;
};

struct rpc_msg_buffer_get_base_req {
    uint64_t remote_ptr;
};

struct rpc_msg_buffer_get_base_rsp {
    uint64_t base_ptr;
};

struct rpc_msg_free_buffer_req {
    uint64_t remote_ptr;
};

struct rpc_msg_buffer_clear_req {
    uint64_t remote_ptr;
    uint8_t value;
};

struct rpc_msg_memset_tensor_req {
    rpc_tensor tensor;
    uint64_t offset;
    uint64_t size;
    uint8_t value;
};

struct rpc_msg_set_tensor_hash_req {
    rpc_tensor tensor;
    uint64_t offset;
    uint64_t hash;
};

struct rpc_msg_set_tensor_hash_rsp {
    uint8_t result;
};

// RPC_CMD_SET_TENSOR_FILE request: this header followed by path_len bytes of path (no NUL)
// the server reads [file_offset, file_offset + size) of its own copy of the file into
// [offset, offset + size) of the tensor
struct rpc_msg_set_tensor_file_req {
    rpc_tensor tensor;
    uint64_t offset;      // offset inside the tensor
    uint64_t size;        // number of bytes
    uint64_t file_offset; // offset inside the file
    uint64_t file_size;   // total size of the client's file, the server's copy must match
    uint32_t path_len;
};

struct rpc_msg_set_tensor_file_rsp {
    uint8_t result; // 1 = data loaded, 0 = refused or failed (client must send the data itself)
};

// RPC_CMD_FILE_IDENTITY request: this header followed by path_len bytes of path (no NUL).
// Must succeed for a file before the server accepts RPC_CMD_SET_TENSOR_FILE for it (see rpc_file_digest)
struct rpc_msg_file_identity_req {
    uint64_t file_size; // total size of the client's file
    uint64_t head_size; // bytes at the start of the file hashed in full (GGUF header, metadata, tensor infos)
    uint64_t digest;    // rpc_file_digest of the client's file
    uint32_t path_len;
};

struct rpc_msg_file_identity_rsp {
    uint8_t  result; // 1 = same file, 0 = refused or different (client must send the data itself)
    uint64_t digest; // rpc_file_digest of the server's copy, 0 if it was not found or could not be read
};

// Extended RPC_CMD_FILE_IDENTITY (only to servers with RPC_DISPATCHER_FLAGS_FILE_LOAD_TOTALS): the plain request,
// path included, followed by this trailer. The server tells the two forms apart by the exact message length
// (sizeof(req) + path_len, or that + sizeof(ext)) and answers the extended form with rpc_msg_file_identity_rsp_ext.
struct rpc_msg_file_identity_ext {
    uint64_t n_tensors; // tensors the client will load from this file on this server with SET_TENSOR_FILE
    uint64_t n_bytes;   // their total size in bytes
};

enum rpc_file_identity_reason : uint8_t {
    RPC_FILE_IDENTITY_OK            = 0,
    RPC_FILE_IDENTITY_REFUSED       = 1, // no --model-dir, not found / outside it, unreadable, bad head size
    RPC_FILE_IDENTITY_SIZE_MISMATCH = 2,
    RPC_FILE_IDENTITY_DIGEST_MISMATCH = 3,
};

struct rpc_msg_file_identity_rsp_ext {
    uint8_t  result; // same as rpc_msg_file_identity_rsp (the plain response is a prefix of this one)
    uint64_t digest;
    uint8_t  reason; // rpc_file_identity_reason
};

struct rpc_msg_get_tensor_req {
    rpc_tensor tensor;
    uint64_t offset;
    uint64_t size;
};

// RPC_CMD_SET_TENSOR_F16: this header, then n_elements f16 values. No response.
// RPC_CMD_GET_TENSOR_F16: this header. Response: rpc_msg_tensor_f16_rsp, then n_elements f16 values
// (zeros when ok == 0: a value of the tensor does not fit f16, the client then reads it with GET_TENSOR).
struct rpc_msg_tensor_f16_req {
    rpc_tensor tensor;
    uint64_t   n_elements;
};

struct rpc_msg_tensor_f16_rsp {
    uint64_t ok;
};

struct rpc_msg_copy_tensor_req {
    rpc_tensor src;
    rpc_tensor dst;
};

struct rpc_msg_copy_tensor_rsp {
    uint8_t result;
};

struct rpc_msg_get_device_memory_req {
    uint32_t device;
};

struct rpc_msg_get_device_memory_rsp {
    uint64_t free_mem;
    uint64_t total_mem;
};

struct rpc_msg_graph_recompute_req {
    uint32_t device;
    uint64_t uid;
};

// GET_TENSOR_2D request and SET_TENSOR_2D header
struct rpc_msg_tensor_2d_req {
    rpc_tensor tensor;
    uint64_t offset;
    uint64_t size;
    uint64_t n_copies;
    uint64_t stride;
};

struct rpc_msg_comm_init_req {
    uint32_t device;
    uint32_t rank;
    uint32_t world;
    uint32_t port;      // rank 0: port to listen on; rank > 0: rank 0's comm port
    char     host[64];  // rank > 0: rank 0's host
};

struct rpc_msg_comm_init_rsp {
    uint8_t ok;
};

struct rpc_msg_comm_allreduce_req {
    uint32_t   device;
    rpc_tensor tensor;
};

struct rpc_msg_comm_free_req {
    uint32_t device;
};

// SET_TENSOR header, followed by the data
// RPC_CMD_SET_TENSOR_DELTA: this header, n_runs rpc_delta_run, then the payload (n_runs == 0: the whole region,
// otherwise the bytes of each run in order). The server keeps the region's last payload per (buffer, address, size),
// patches the runs into it and writes the whole region to the tensor; n_runs == 0 (re)starts the region.
struct rpc_msg_set_tensor_delta_req {
    rpc_tensor tensor;
    uint64_t   offset;
    uint64_t   size;
    uint32_t   n_runs;
    uint32_t   mode; // rpc_delta_mode
};

enum rpc_delta_mode : uint32_t {
    RPC_DELTA_PATCH     = 0, // patch the runs into the kept payload
    RPC_DELTA_BASE      = 1, // the payload is the whole region, keep it
    RPC_DELTA_BASE_DROP = 2, // like BASE, after dropping every other kept region of this connection
};

struct rpc_delta_run {
    uint64_t offset; // within the region
    uint64_t size;
};

struct rpc_msg_set_tensor_req {
    rpc_tensor tensor;
    uint8_t    cache_flag;
    uint64_t   offset;
};

// GRAPH_COMPUTE header, followed by the node ids and the tensors
struct rpc_msg_graph_compute_req {
    uint32_t device;
    uint64_t uid;
    uint32_t n_nodes;
};

#pragma pack(pop)

// fork wire layout guards. Deployed workers and stock peers depend on these numbers and sizes, so an upstream sync
// that moves any of them must fail the build. After checking the change against upstream and the Potluck changelog
// (CHANGELOG_FOR_POTLUCK.md, "Wire format"), update the numbers here.
static_assert(RPC_PROTO_MAJOR_VERSION == 11 && RPC_PROTO_MINOR_VERSION == 0,
              "upstream changed the RPC protocol version: re-check the fork commands and HELLO flags below");
static_assert(RPC_CMD_SUPPORTS_OP == 23, "upstream renumbered its commands: the fork commands move with them");
static_assert(RPC_CMD_SET_TENSOR_FILE == RPC_CMD_SUPPORTS_OP + 1 && RPC_CMD_SET_TENSOR_FILE == 24,
              "RPC_CMD_SET_TENSOR_FILE must directly follow upstream's last command, RPC_CMD_SUPPORTS_OP");
static_assert(RPC_CMD_FILE_IDENTITY == RPC_CMD_SUPPORTS_OP + 2 && RPC_CMD_FILE_IDENTITY == 25,
              "RPC_CMD_FILE_IDENTITY must directly follow RPC_CMD_SET_TENSOR_FILE");
static_assert(RPC_CMD_SET_TENSOR_DELTA == RPC_CMD_SUPPORTS_OP + 3 && RPC_CMD_SET_TENSOR_DELTA == 26,
              "RPC_CMD_SET_TENSOR_DELTA must directly follow RPC_CMD_FILE_IDENTITY");
static_assert(RPC_CMD_SET_TENSOR_F16 == RPC_CMD_SET_TENSOR_DELTA + 1 && RPC_CMD_SET_TENSOR_F16 == 27 &&
              RPC_CMD_GET_TENSOR_F16 == 28, "the f16 commands must directly follow RPC_CMD_SET_TENSOR_DELTA");
static_assert(RPC_CMD_NONE == RPC_CMD_GET_TENSOR_F16 + 1 && RPC_CMD_COUNT == RPC_CMD_NONE + 1,
              "a command was added after the fork commands: upstream commands go before them");
static_assert(sizeof(rpc_msg_set_tensor_delta_req) == sizeof(rpc_tensor) + 2*8 + 2*4 && sizeof(rpc_delta_run) == 16,
              "SET_TENSOR_DELTA request layout changed");
static_assert(sizeof(rpc_msg_hello_rsp) == 4 + RPC_CONN_CAPS_SIZE && offsetof(rpc_msg_hello_rsp, flags) == 3,
              "HELLO response layout changed: the fork flags live in its flags byte");
static_assert(sizeof(rpc_msg_set_tensor_file_req) == sizeof(rpc_tensor) + 4*sizeof(uint64_t) + sizeof(uint32_t), "SET_TENSOR_FILE request layout");
static_assert(sizeof(rpc_msg_set_tensor_file_rsp) == 1, "SET_TENSOR_FILE response layout");
static_assert(sizeof(rpc_msg_file_identity_req) == 28 && sizeof(rpc_msg_file_identity_rsp) == 9, "FILE_IDENTITY layout");
static_assert(sizeof(rpc_msg_file_identity_ext) == 16 && sizeof(rpc_msg_file_identity_rsp_ext) == 10, "extended FILE_IDENTITY layout");
static_assert(RPC_FILE_IDENTITY_OK == 0 && RPC_FILE_IDENTITY_REFUSED == 1 && RPC_FILE_IDENTITY_SIZE_MISMATCH == 2 &&
              RPC_FILE_IDENTITY_DIGEST_MISMATCH == 3, "FILE_IDENTITY reason codes are on the wire");
static_assert(GGML_RPC_FILE_LOAD_OK == 0 && GGML_RPC_FILE_LOAD_NO_CAPABILITY == 1 && GGML_RPC_FILE_LOAD_REFUSED == 2 &&
              GGML_RPC_FILE_LOAD_IDENTITY_MISMATCH == 3, "src/llama-model-loader.cpp maps these values to reason names");
static_assert(RPC_DISPATCHER_FLAGS_SET_TENSOR_FILE == 0x40 && RPC_DISPATCHER_FLAGS_FILE_LOAD_TOTALS == 0x20 &&
              RPC_DISPATCHER_FLAGS_FORK_V1_RESERVED == 0x80, "fork HELLO flag bits are on the wire");

// Every HELLO flag must be listed in this switch. A flag that upstream adds fails the build until it is listed here
// (-Wswitch is made an error), and a listed flag that reuses a fork bit fails it as a duplicate case value.
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic error "-Wswitch"
#endif
static constexpr bool rpc_dispatcher_flag_is_fork(rpc_dispatcher_flags flag) {
    switch (flag) {
        case RPC_DISPATCHER_FLAGS_SEND_TENSOR_HASH:
            return false;
        case RPC_DISPATCHER_FLAGS_SET_TENSOR_FILE:
        case RPC_DISPATCHER_FLAGS_FILE_LOAD_TOTALS:
        case RPC_DISPATCHER_FLAGS_SET_TENSOR_DELTA:
        case RPC_DISPATCHER_FLAGS_TENSOR_F16:
        case RPC_DISPATCHER_FLAGS_FORK_V1_RESERVED:
            return true;
    }
    return false;
}
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
static_assert(rpc_dispatcher_flag_is_fork(RPC_DISPATCHER_FLAGS_SET_TENSOR_FILE) &&
              !rpc_dispatcher_flag_is_fork(RPC_DISPATCHER_FLAGS_SEND_TENSOR_HASH), "HELLO flag table");

// request and response types of the commands with fixed-size requests, void when there is no response
template <rpc_cmd cmd> struct rpc_msg_types;

#define RPC_MSG_TYPES(cmd, req_t, rsp_t) \
    template <> struct rpc_msg_types<cmd> { using req = req_t; using rsp = rsp_t; }

RPC_MSG_TYPES(RPC_CMD_ALLOC_BUFFER,      rpc_msg_alloc_buffer_req,      rpc_msg_alloc_buffer_rsp);
RPC_MSG_TYPES(RPC_CMD_GET_ALIGNMENT,     rpc_msg_get_alignment_req,     rpc_msg_get_alignment_rsp);
RPC_MSG_TYPES(RPC_CMD_GET_MAX_SIZE,      rpc_msg_get_max_size_req,      rpc_msg_get_max_size_rsp);
RPC_MSG_TYPES(RPC_CMD_GET_ALLOC_SIZE,    rpc_msg_get_alloc_size_req,    rpc_msg_get_alloc_size_rsp);
RPC_MSG_TYPES(RPC_CMD_GET_DEVICE_MEMORY, rpc_msg_get_device_memory_req, rpc_msg_get_device_memory_rsp);
RPC_MSG_TYPES(RPC_CMD_BUFFER_GET_BASE,   rpc_msg_buffer_get_base_req,   rpc_msg_buffer_get_base_rsp);
RPC_MSG_TYPES(RPC_CMD_FREE_BUFFER,       rpc_msg_free_buffer_req,       void);
RPC_MSG_TYPES(RPC_CMD_BUFFER_CLEAR,      rpc_msg_buffer_clear_req,      void);
RPC_MSG_TYPES(RPC_CMD_INIT_TENSOR,       rpc_msg_init_tensor_req,       void);
RPC_MSG_TYPES(RPC_CMD_MEMSET_TENSOR,     rpc_msg_memset_tensor_req,     void);
RPC_MSG_TYPES(RPC_CMD_SET_TENSOR_HASH,   rpc_msg_set_tensor_hash_req,   rpc_msg_set_tensor_hash_rsp);
RPC_MSG_TYPES(RPC_CMD_GET_TENSOR,        rpc_msg_get_tensor_req,        std::vector<uint8_t>);
RPC_MSG_TYPES(RPC_CMD_GET_TENSOR_2D,     rpc_msg_tensor_2d_req,         std::vector<uint8_t>);
RPC_MSG_TYPES(RPC_CMD_GET_TENSOR_F16,    rpc_msg_tensor_f16_req,        std::vector<uint8_t>);
RPC_MSG_TYPES(RPC_CMD_COPY_TENSOR,       rpc_msg_copy_tensor_req,       rpc_msg_copy_tensor_rsp);
RPC_MSG_TYPES(RPC_CMD_GRAPH_RECOMPUTE,   rpc_msg_graph_recompute_req,   void);
RPC_MSG_TYPES(RPC_CMD_COMM_INIT,         rpc_msg_comm_init_req,         rpc_msg_comm_init_rsp);
RPC_MSG_TYPES(RPC_CMD_COMM_ALLREDUCE,    rpc_msg_comm_allreduce_req,    void);
RPC_MSG_TYPES(RPC_CMD_COMM_FREE,         rpc_msg_comm_free_req,         void);

#undef RPC_MSG_TYPES

// RPC data structures

static ggml_guid_t ggml_backend_rpc_guid() {
    static ggml_guid guid = {0x99, 0x68, 0x5b, 0x6c, 0xd2, 0x83, 0x3d, 0x24, 0x25, 0x36, 0x72, 0xe1, 0x5b, 0x0e, 0x14, 0x03};
    return &guid;
}

struct ggml_backend_rpc_device_context {
    std::string                        endpoint;
    uint32_t                           device;
    std::string                        name;
    std::string                        description;
    std::mutex                         supports_op_mutex;
    std::unordered_map<uint64_t, bool> supports_op_cache;
};

struct ggml_backend_rpc_buffer_type_context {
    std::string                          endpoint;
    uint32_t                             device;
    std::string                          name;
    size_t                               alignment;
    size_t                               max_size;
    std::mutex                           alloc_size_mutex;
    std::unordered_map<uint64_t, size_t> alloc_size_cache;
};

class rpc_dispatcher;
struct ggml_backend_rpc_context {
    std::shared_ptr<rpc_dispatcher> dispatcher;
    std::string                     endpoint;
    uint32_t                        device;
    std::string                     name;
};

struct ggml_backend_rpc_buffer_context {
    std::shared_ptr<rpc_dispatcher>   dispatcher;
    void                            * base_ptr;
    uint64_t                          remote_ptr;
};

// RPC helper functions

// Computes FNV-1a hash of the data
static uint64_t fnv_hash(const uint8_t * data, size_t len, uint64_t hash = 0xcbf29ce484222325ULL) {
    const uint64_t fnv_prime = 0x100000001b3ULL;

    for (size_t i = 0; i < len; ++i) {
        hash ^= data[i];
        hash *= fnv_prime;
    }
    return hash;
}

// full layout of the op and its sources, without ids, addresses, names and buffers
// used as the cache key for both supports_op and get_alloc_size
static uint64_t op_layout_key(const ggml_tensor * op) {
    struct op_layout_key_tensor {
        uint32_t type;
        uint32_t op;
        int32_t  op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];
        int64_t  ne[GGML_MAX_DIMS];
        uint64_t nb[GGML_MAX_DIMS];
    };
    op_layout_key_tensor key[1 + GGML_MAX_SRC];
    memset(key, 0, sizeof(key));
    for (int i = 0; i < 1 + GGML_MAX_SRC; i++) {
        const ggml_tensor * t = i == 0 ? op : op->src[i - 1];
        if (t == nullptr) {
            key[i].type = UINT32_MAX;
            continue;
        }
        key[i].type = t->type;
        if (i == 0) {
            key[i].op = t->op;
            memcpy(key[i].op_params, t->op_params, sizeof(key[i].op_params));
        }
        for (int j = 0; j < GGML_MAX_DIMS; j++) {
            key[i].ne[j] = t->ne[j];
            key[i].nb[j] = t->nb[j];
        }
    }
    return fnv_hash((const uint8_t *)key, sizeof(key));
}

// builds a variable-size request; the buffer must not change once queued
struct rpc_writer {
    std::shared_ptr<std::vector<uint8_t>> buf = std::make_shared<std::vector<uint8_t>>();

    explicit rpc_writer(size_t capacity) { buf->reserve(capacity); }

    void write_bytes(const void * data, size_t size) {
        const uint8_t * p = (const uint8_t *) data;
        buf->insert(buf->end(), p, p + size);
    }

    template <typename T>
    void write(const T & value) {
        static_assert(std::is_trivially_copyable_v<T>);
        write_bytes(&value, sizeof(value));
    }

    std::shared_ptr<const void> data() const { return std::shared_ptr<const void>(buf, buf->data()); }
    size_t size() const { return buf->size(); }
};

// bounds-checked cursor over a received request
struct rpc_reader {
    const uint8_t * ptr;
    size_t          left;

    explicit rpc_reader(const std::vector<uint8_t> & input) : ptr(input.data()), left(input.size()) {}

    // n elements of elem_size bytes, returned in place: the pointer has no alignment guarantee
    bool read_bytes(const uint8_t *& out, size_t n, size_t elem_size = 1) {
        if (elem_size != 0 && n > left / elem_size) {
            return false;
        }
        out   = ptr;
        ptr  += n*elem_size;
        left -= n*elem_size;
        return true;
    }

    template <typename T>
    bool read(T & value) {
        static_assert(std::is_trivially_copyable_v<T>);
        const uint8_t * p;
        if (!read_bytes(p, sizeof(T))) {
            return false;
        }
        memcpy(&value, p, sizeof(T));
        return true;
    }

    bool empty() const { return left == 0; }
};

// fork extension: cheap identity of a model file that may be tens of GB on a network share, computed by
// both the client and the RPC server before the server loads tensor data from its own copy. FNV-1a over
// the file size, the first head_size bytes (GGUF header + metadata + tensor infos) and RPC_FILE_ID_N_BLOCKS
// blocks of RPC_FILE_ID_BLOCK_SIZE bytes at offsets spread evenly over the file, derived only from its size.
// Reads head_size + 4 MiB at most; a difference outside the hashed ranges is not detected.
static constexpr uint64_t RPC_FILE_ID_BLOCK_SIZE = 64*1024;
static constexpr uint64_t RPC_FILE_ID_N_BLOCKS   = 64;
static constexpr uint64_t RPC_FILE_ID_MAX_HEAD   = 256*1024*1024;

static bool rpc_file_digest(std::istream & f, uint64_t file_size, uint64_t head_size, uint64_t & digest) {
    if (head_size > file_size || head_size > RPC_FILE_ID_MAX_HEAD) {
        return false;
    }
    uint64_t hash = fnv_hash((const uint8_t *) &file_size, sizeof(file_size));
    hash = fnv_hash((const uint8_t *) &head_size, sizeof(head_size), hash);
    std::vector<uint8_t> buf(RPC_FILE_ID_BLOCK_SIZE);
    auto hash_range = [&](uint64_t offset, uint64_t size) {
        f.clear();
        f.seekg((std::streamoff) offset, std::ios::beg);
        while (size > 0) {
            const size_t n = (size_t) std::min<uint64_t>(size, buf.size());
            if (!f.read((char *) buf.data(), (std::streamsize) n)) {
                return false;
            }
            hash = fnv_hash(buf.data(), n, hash);
            size -= n;
        }
        return true;
    };
    if (!hash_range(0, head_size)) {
        return false;
    }
    const uint64_t block = std::min(file_size, RPC_FILE_ID_BLOCK_SIZE);
    for (uint64_t i = 0; i < RPC_FILE_ID_N_BLOCKS; i++) {
        if (!hash_range((file_size - block) * i / (RPC_FILE_ID_N_BLOCKS - 1), block)) {
            return false;
        }
    }
    digest = hash;
    return true;
}

static bool send_msg(socket_ptr sock, const void * msg, size_t msg_size) {
    if (!sock->send_data(&msg_size, sizeof(msg_size))) {
        return false;
    }
    if (!sock->send_data(msg, msg_size)) {
        return false;
    }
    return sock->flush();
}

static bool recv_msg(socket_ptr sock, void * msg, size_t msg_size) {
    uint64_t size;
    if (!sock->recv_data(&size, sizeof(size))) {
        return false;
    }
    if (size != msg_size) {
        return false;
    }
    return sock->recv_data(msg, msg_size);
}

static bool recv_msg(socket_ptr sock, std::vector<uint8_t> & input) {
    uint64_t size;
    if (!sock->recv_data(&size, sizeof(size))) {
        return false;
    }
    try {
        input.resize(size);
    } catch (const std::length_error &) {
        LOG_ERROR("Failed to allocate input buffer of size %" PRIu64 "\n", size);
        return false;
    } catch (const std::bad_alloc &) {
        LOG_ERROR("Failed to allocate input buffer of size %" PRIu64 "\n", size);
        return false;
    }
    return sock->recv_data(input.data(), size);
}

static bool parse_endpoint(const std::string & endpoint, std::string & host, int & port) {
    size_t pos = endpoint.find(':');
    if (pos == std::string::npos) {
        return false;
    }
    host = endpoint.substr(0, pos);
    try {
        port = std::stoi(endpoint.substr(pos + 1));
    } catch (...) {
        return false;
    }
    return true;
}

// RPC request : | rpc_cmd (1 byte) | request_size (8 bytes) | request_data (request_size bytes) |
// request_data is input followed by an optional payload, so large data does not need to be copied into input
// No response
static bool send_rpc_cmd_payload(socket_ptr sock, enum rpc_cmd cmd, const void * input, size_t input_size, const void * payload, size_t payload_size) {
    uint8_t cmd_byte = cmd;
    if (!sock->send_data(&cmd_byte, sizeof(cmd_byte))) {
        return false;
    }
    const size_t request_size = input_size + payload_size;
    if (!sock->send_data(&request_size, sizeof(request_size))) {
        return false;
    }
    if (!sock->send_data(input, input_size)) {
        return false;
    }
    if (payload_size > 0 && !sock->send_data(payload, payload_size)) {
        return false;
    }
    return sock->flush();
}

static bool send_rpc_cmd(socket_ptr sock, enum rpc_cmd cmd, const void * input, size_t input_size) {
    return send_rpc_cmd_payload(sock, cmd, input, input_size, nullptr, 0);
}

// RPC request : | rpc_cmd (1 byte) | request_size (8 bytes) | request_data (request_size bytes) |
// RPC response: | response_size (8 bytes) | response_data (response_size bytes) |
static bool send_rpc_cmd(socket_ptr sock, enum rpc_cmd cmd, const void * input, size_t input_size, void * output, size_t output_size) {
    if (!send_rpc_cmd(sock, cmd, input, input_size)) {
        return false;
    }
    uint64_t out_size;
    if (!sock->recv_data(&out_size, sizeof(out_size))) {
        return false;
    }
    if (out_size != output_size) {
        return false;
    }
    if (!sock->recv_data(output, output_size)) {
        return false;
    }
    return true;
}

// RPC client-side implementation

// with busy spinning on, the dispatcher still blocks on its queue after this long without commands
static constexpr auto RPC_BUSY_SPIN_IDLE_TIME = std::chrono::milliseconds(100);

static inline void rpc_cpu_relax() {
#if defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
    __asm__ volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

// Performs HELLO handshake with transport auto-negotiation.
// Advertises local capabilities via conn_caps; if the server responds with
// matching capabilities, the socket is upgraded transparently.
static bool negotiate_hello(const std::shared_ptr<socket_t> & sock, rpc_dispatcher_flags & flags) {
    rpc_msg_hello_req request = {};
    rpc_msg_hello_rsp response = {};

    sock->get_caps(request.conn_caps);

    bool status = send_rpc_cmd(sock, RPC_CMD_HELLO, &request, sizeof(request), &response, sizeof(response));
    if (!status) {
        LOG_ERROR("RPC hello exchange with the server failed\n");
        return false;
    }

    if (response.major != RPC_PROTO_MAJOR_VERSION || response.minor > RPC_PROTO_MINOR_VERSION) {
        LOG_ERROR("RPC server version mismatch: %d.%d.%d\n",
                       response.major, response.minor, response.patch);
        return false;
    }

    sock->update_caps(response.conn_caps);
    flags = (rpc_dispatcher_flags) response.flags;
    LOG_DBG("[%s] handshake ok: server version %d.%d.%d, transport: %s\n",
            __func__, response.major, response.minor, response.patch, sock->transport_name());
    return true;
}

template <typename T>
class message_queue {
public:
    message_queue() {}

    bool push(const T &value) {
        std::unique_lock<std::mutex> lock(mutex);
        if (interrupted) {
            return false;
        }
        queue.push(value);
        cvar.notify_all();
        return true;
    }

    bool pop(T* out) {
        std::unique_lock<std::mutex> lock(mutex);
        cvar.wait(lock, [this] { return !queue.empty() || interrupted; });
        if (interrupted) {
            return false;
        }
        *out = queue.front();
        queue.pop();
        return true;
    }

    bool try_pop(T* out) {
        std::unique_lock<std::mutex> lock(mutex);
        if (interrupted || queue.empty()) {
            return false;
        }
        *out = queue.front();
        queue.pop();
        return true;
    }

    void interrupt() {
        std::unique_lock<std::mutex> lock(mutex);
        interrupted = true;
        lock.unlock();
        cvar.notify_all();
    }

private:
    bool interrupted = false;
    std::queue<T> queue;
    std::mutex mutex;
    std::condition_variable cvar;
};

class rpc_dispatcher {
public:
    rpc_dispatcher() {
    }

    void send(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size, const void * payload, size_t payload_size, void * output, size_t output_size);
    void send_async(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size, void * output = nullptr, size_t output_size = 0);
    // fork extension: like send() without payload, but aborts with a clear error when the server has not answered
    // `timeout` after the command went out (time queued behind other commands does not count). There is no
    // fallback: the connection is out of sync once a response is missing, so the load cannot continue
    void send_timeout(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size, void * output, size_t output_size,
                      std::chrono::seconds timeout);

    // sends the request of `cmd` and waits for the response, if the command has one
    template <rpc_cmd cmd>
    typename rpc_msg_types<cmd>::rsp call(const typename rpc_msg_types<cmd>::req & request) {
        using req_t = typename rpc_msg_types<cmd>::req;
        using rsp_t = typename rpc_msg_types<cmd>::rsp;
        auto input = std::make_shared<req_t>(request);
        if constexpr (std::is_void_v<rsp_t>) {
            send(cmd, input, sizeof(req_t), nullptr, 0, nullptr, 0);
        } else {
            static_assert(std::is_trivially_copyable_v<rsp_t>, "variable-size responses are read into caller memory with send()");
            rsp_t response = {};
            send(cmd, input, sizeof(req_t), nullptr, 0, &response, sizeof(response));
            return response;
        }
    }

    // queues the request of `cmd`; *response, if given, is written when the command completes
    template <rpc_cmd cmd>
    void call_async(const typename rpc_msg_types<cmd>::req & request, typename rpc_msg_types<cmd>::rsp * response = nullptr) {
        using req_t = typename rpc_msg_types<cmd>::req;
        using rsp_t = typename rpc_msg_types<cmd>::rsp;
        auto input = std::make_shared<req_t>(request);
        if constexpr (std::is_void_v<rsp_t>) {
            send_async(cmd, input, sizeof(req_t));
        } else {
            static_assert(std::is_trivially_copyable_v<rsp_t>, "variable-size responses are read into caller memory with send_async()");
            send_async(cmd, input, sizeof(req_t), response, sizeof(rsp_t));
        }
    }

    ggml_backend_event_t event_new(ggml_backend_dev_t dev);
    void event_free(ggml_backend_event_t event);
    void event_synchronize(ggml_backend_event_t event);
    void event_record(ggml_backend_event_t event);
    void synchronize();
    void busy_spin_acquire();
    void busy_spin_release();
    void graph_compute(uint32_t device, const ggml_cgraph * cgraph);
    void free_buffer(uint64_t remote_ptr);

    bool start(const std::string & endpoint);
    void work();

    bool get_send_tensor_hash() const { return flags & RPC_DISPATCHER_FLAGS_SEND_TENSOR_HASH; }
    bool get_set_tensor_file() const { return flags & RPC_DISPATCHER_FLAGS_SET_TENSOR_FILE; }
    bool get_set_tensor_delta() const { return flags & RPC_DISPATCHER_FLAGS_SET_TENSOR_DELTA; }
    bool get_tensor_f16() const { return flags & RPC_DISPATCHER_FLAGS_TENSOR_F16; }
    // last payload of each SET_TENSOR_DELTA region (remote buffer, remote address, size), mirrors the server's copy
    std::mutex delta_mutex;
    std::map<std::tuple<uint64_t, uint64_t, uint64_t>, std::vector<uint8_t>> delta_regions;
    size_t delta_bytes = 0;
    bool get_file_load_totals() const {
        return (flags & RPC_DISPATCHER_FLAGS_SET_TENSOR_FILE) && (flags & RPC_DISPATCHER_FLAGS_FILE_LOAD_TOTALS);
    }

    // set after the first refused SET_TENSOR_FILE, so the remaining tensors go straight to the normal upload
    std::atomic_bool set_tensor_file_disabled{false};
    // FILE_IDENTITY verdict per client file path, see rpc_file_identity_check
    std::mutex file_identity_mutex;
    std::unordered_map<std::string, ggml_rpc_file_load_status> file_identity;

    std::string endpoint;

    ~rpc_dispatcher();

private:
    struct rpc_msg {
        rpc_cmd                       cmd;
        std::shared_ptr<const void>   input;
        size_t                        input_size;
        void                        * output;
        size_t                        output_size;
        const void                  * payload      = nullptr;
        size_t                        payload_size = 0;
        std::promise<void>            completion;
        std::atomic<int64_t>          sent_at_ns{0}; // steady_clock time the command went out, 0 while queued
    };
    using rpc_msg_ptr   = std::shared_ptr<rpc_msg>;
    using rpc_msg_queue = message_queue<rpc_msg_ptr>;

    struct rpc_event {
        rpc_msg_ptr              msg;
        std::shared_future<void> sf;
    };

    std::mutex graph_mutex;
    std::unordered_map<uint32_t, std::unordered_set<uint64_t>> graph_uids;

    rpc_msg_queue queue;
    socket_ptr    sock;

    rpc_dispatcher_flags flags = {};

    std::atomic_uint busy_spin_users = 0;
    std::atomic_bool running;
    std::thread      thread;
};

static void rpc_dispatcher_trampoline(rpc_dispatcher * dispatcher)
{
    dispatcher->work();
}

void rpc_dispatcher::send(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size, const void * payload, size_t payload_size, void * output, size_t output_size) {
    auto msg = std::make_shared<rpc_msg>();
    msg->cmd = cmd;
    msg->input = std::move(input);
    msg->input_size = input_size;
    msg->output = output;
    msg->output_size = output_size;
    msg->payload = payload;
    msg->payload_size = payload_size;
    GGML_ASSERT(queue.push(msg));
    auto future = msg->completion.get_future();
    future.wait();
}

void rpc_dispatcher::send_timeout(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size, void * output, size_t output_size,
                                  std::chrono::seconds timeout) {
    auto msg = std::make_shared<rpc_msg>();
    msg->cmd = cmd;
    msg->input = std::move(input);
    msg->input_size = input_size;
    msg->output = output;
    msg->output_size = output_size;
    GGML_ASSERT(queue.push(msg));
    auto future = msg->completion.get_future();
    while (future.wait_for(std::chrono::milliseconds(250)) != std::future_status::ready) {
        const int64_t sent_at_ns = msg->sent_at_ns.load();
        const int64_t now_ns = std::chrono::steady_clock::now().time_since_epoch() / std::chrono::nanoseconds(1);
        if (sent_at_ns != 0 && now_ns - sent_at_ns > std::chrono::nanoseconds(timeout).count()) {
            GGML_ABORT("rpc_file_load_timeout: endpoint=%s command=%s timeout_s=%lld -- the RPC server did not answer within the timeout "
                       "(stalled read of its model file?), aborting the load; "
                       "raise GGML_RPC_FILE_LOAD_TIMEOUT or start the client with LLAMA_RPC_FILE_LOAD=0",
                       endpoint.c_str(), rpc_cmd_name(cmd), (long long) timeout.count());
        }
    }
}

void rpc_dispatcher::send_async(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size, void * output, size_t output_size) {
    auto msg = std::make_shared<rpc_msg>();
    msg->cmd = cmd;
    msg->input = std::move(input);
    msg->input_size = input_size;
    msg->output = output;
    msg->output_size = output_size;
    GGML_ASSERT(queue.push(msg));
}

ggml_backend_event_t rpc_dispatcher::event_new(ggml_backend_dev_t dev) {
    rpc_event * ev = new rpc_event;
    ev->msg = std::make_shared<rpc_msg>();
    ev->msg->cmd = RPC_CMD_NONE;
    ev->sf = ev->msg->completion.get_future().share();
    GGML_ASSERT(queue.push(ev->msg));
    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ ev,
    };
}

void rpc_dispatcher::event_free(ggml_backend_event_t event) {
    rpc_event * ev = (rpc_event *)event->context;
    delete ev;
}

void rpc_dispatcher::event_synchronize(ggml_backend_event_t event) {
    rpc_event * ev = (rpc_event *)event->context;
    ev->sf.wait();
}

void rpc_dispatcher::event_record(ggml_backend_event_t event) {
    rpc_event * ev = (rpc_event *)event->context;
    ev->msg = std::make_shared<rpc_msg>();
    ev->msg->cmd = RPC_CMD_NONE;
    ev->sf = ev->msg->completion.get_future().share();
    GGML_ASSERT(queue.push(ev->msg));
}

void rpc_dispatcher::synchronize() {
    // to ensure all messages are processed, submit dummy message and wait for it to complete
    auto msg = std::make_shared<rpc_msg>();
    msg->cmd = RPC_CMD_NONE;
    GGML_ASSERT(queue.push(msg));
    msg->completion.get_future().wait();
}

void rpc_dispatcher::busy_spin_acquire() {
    busy_spin_users.fetch_add(1, std::memory_order_relaxed);
}

void rpc_dispatcher::busy_spin_release() {
    const unsigned previous = busy_spin_users.fetch_sub(1, std::memory_order_relaxed);
    GGML_ASSERT(previous > 0);
}

bool rpc_dispatcher::start(const std::string & endpoint) {
    std::string host;
    int port;
    if (!parse_endpoint(endpoint, host, port)) {
        LOG_ERROR("Failed to parse endpoint: %s\n", endpoint.c_str());
        return false;
    }
    if (!rpc_transport_init()) {
        LOG_ERROR("RPC transport initialization failed\n");
        return false;
    }

    sock = socket_t::connect(host.c_str(), port);
    if (sock == nullptr) {
        LOG_ERROR("Failed to connect to %s\n", endpoint.c_str());
        return false;
    }
    if (!negotiate_hello(sock, flags)) {
        LOG_ERROR("RPC handshake failed for %s\n", endpoint.c_str());
        return false;
    }
    LOG_DBG("[%s] connected to %s\n", __func__, endpoint.c_str());
    this->endpoint = endpoint;
    running = true;
    thread = std::thread(rpc_dispatcher_trampoline, this);
    return true;
}

void rpc_dispatcher::work() {
    auto last_cmd = std::chrono::steady_clock::now();
    while (running) {
        rpc_msg_ptr msg_ptr;
        // spin only while commands keep coming, so an idle dispatcher does not keep a core busy
        const bool spin = busy_spin_users.load(std::memory_order_relaxed) != 0 &&
                          std::chrono::steady_clock::now() - last_cmd < RPC_BUSY_SPIN_IDLE_TIME;
        if (spin) {
            if (!queue.try_pop(&msg_ptr)) {
                rpc_cpu_relax();
                continue;
            }
        } else if (!queue.pop(&msg_ptr)) {
            break;
        }
        if (msg_ptr->cmd != RPC_CMD_NONE) {
            LOG_DBG2("[%s] %s (in: %s, out: %s)\n", __func__, rpc_cmd_name(msg_ptr->cmd),
                     rpc_log_format_size(msg_ptr->input_size).c_str(), rpc_log_format_size(msg_ptr->output_size).c_str());
            const bool trace = rpc_log_debug_level() >= 3;
            const auto t0 = std::chrono::steady_clock::now();
            msg_ptr->sent_at_ns = t0.time_since_epoch() / std::chrono::nanoseconds(1);
            if (msg_ptr->output) {
                bool status = send_rpc_cmd(sock, msg_ptr->cmd, msg_ptr->input.get(), msg_ptr->input_size, msg_ptr->output, msg_ptr->output_size);
                RPC_STATUS_ASSERT(status);
            } else {
                bool status = send_rpc_cmd_payload(sock, msg_ptr->cmd, msg_ptr->input.get(), msg_ptr->input_size, msg_ptr->payload, msg_ptr->payload_size);
                RPC_STATUS_ASSERT(status);
            }
            if (trace) {
                const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - t0;
                LOG_DBG3("[%s] %s done in %.3f ms\n", __func__, rpc_cmd_name(msg_ptr->cmd), elapsed.count());
            }
        } else {
            LOG_DBG3("[%s] sync barrier\n", __func__);
        }
        msg_ptr->completion.set_value();
        last_cmd = std::chrono::steady_clock::now();
    }
}

rpc_dispatcher::~rpc_dispatcher() {
    running = false;
    queue.interrupt();
    sock = nullptr;
    if (thread.joinable()) {
        thread.join();
    }
}

static std::shared_ptr<rpc_dispatcher> get_dispatcher(const std::string & endpoint) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    static std::unordered_map<std::string, std::weak_ptr<rpc_dispatcher>> dispatchers;

    auto it = dispatchers.find(endpoint);
    if (it != dispatchers.end()) {
        if (auto dispatcher = it->second.lock()) {
            return dispatcher;
        }
    }

    auto dispatcher = std::make_shared<rpc_dispatcher>();
    if (!dispatcher->start(endpoint)) {
        return nullptr;
    }
    dispatchers[endpoint] = dispatcher;
    return dispatcher;
}

static void ggml_backend_rpc_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    LOG_DBG2("[%s] remote_ptr: 0x%" PRIx64 "\n", __func__, ctx->remote_ptr);
    ctx->dispatcher->free_buffer(ctx->remote_ptr);
    delete ctx;
}

static void * ggml_backend_rpc_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    if (ctx->base_ptr != nullptr) {
        return ctx->base_ptr;
    }
    LOG_DBG2("[%s] remote_ptr: 0x%" PRIx64 "\n", __func__, ctx->remote_ptr);
    const auto response = ctx->dispatcher->call<RPC_CMD_BUFFER_GET_BASE>({ ctx->remote_ptr });
    ctx->base_ptr = reinterpret_cast<void *>(response.base_ptr);
    return ctx->base_ptr;
}

static bool ggml_backend_buffer_is_rpc(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_rpc_buffer_free_buffer;
}

static rpc_tensor serialize_tensor(const ggml_tensor * tensor, const rpc_dispatcher * dispatcher = nullptr) {
    rpc_tensor result;
    if (!tensor) {
        memset(&result, 0, sizeof(result));
        return result;
    }

    result.id = reinterpret_cast<uint64_t>(tensor);
    result.type = tensor->type;
    if (tensor->buffer && ggml_backend_buffer_is_rpc(tensor->buffer)) {
        ggml_backend_buffer_t buffer = tensor->buffer;
        ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
        // ref: https://github.com/ggml-org/llama.cpp/pull/26500
        if (ctx != nullptr && (dispatcher == nullptr || ctx->dispatcher.get() == dispatcher)) {
            result.buffer = ctx->remote_ptr;
            result.data = reinterpret_cast<uint64_t>(tensor->data);
        } else {
            result.buffer = 0;
            result.data = 0;
        }
    } else {
        result.buffer = 0;
        result.data   = 0;
    }
    for (uint32_t i = 0; i < GGML_MAX_DIMS; i++) {
        result.ne[i] = tensor->ne[i];
        result.nb[i] = tensor->nb[i];
    }
    result.op = tensor->op;
    for (uint32_t i = 0; i < GGML_MAX_OP_PARAMS / sizeof(int32_t); i++) {
        result.op_params[i] = tensor->op_params[i];
    }
    result.flags = tensor->flags;
    for (uint32_t i = 0; i < GGML_MAX_SRC; i++) {
        result.src[i] = reinterpret_cast<uint64_t>(tensor->src[i]);
    }
    result.view_src = reinterpret_cast<uint64_t>(tensor->view_src);
    result.view_offs = tensor->view_offs;

    // Avoid sending uninitialized data over the wire
    memset(result.name, 0, sizeof(result.name));
    result.use_count = 0;

    snprintf(result.name, GGML_MAX_NAME, "%s", tensor->name);
    return result;
}

static enum ggml_status ggml_backend_rpc_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;

    // CUDA backend on the server pads everything to 512 due to CUDA limitations.
    // Due to bandwidth constraints, we only call the server init tensor functions if necessary.
    // In particular, only quantized tensors need padding
    if (ggml_is_quantized(tensor->type) && (tensor->ne[0] % 512 != 0) && (tensor->view_src == nullptr)) {
        LOG_DBG2("[%s] tensor: %s\n", __func__, rpc_log_format_tensor(tensor).c_str());
        ctx->dispatcher->call<RPC_CMD_INIT_TENSOR>({ serialize_tensor(tensor) });
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_rpc_buffer_memset_tensor(
        ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    LOG_DBG2("[%s] tensor: %s, offset: %zu, size: %s, value: %u\n", __func__, rpc_log_format_tensor(tensor).c_str(), offset,
             rpc_log_format_size(size).c_str(), value);
    ctx->dispatcher->call<RPC_CMD_MEMSET_TENSOR>({ serialize_tensor(tensor), offset, size, value });
}

// the hash cache is meant for weights, so that a model reload can skip re-sending them.
// compute-buffer inputs (the activations ggml_backend_sched copies between backends) must not
// take this path, otherwise with `rpc-server -c` every ubatch above the threshold is written
// to the cache directory and later served from there.
// hashing is slow (~1 GB/s), so only do it when the server asks for tensor hashes.
static bool rpc_use_hash_cache(const rpc_dispatcher & dispatcher, const ggml_tensor * tensor, size_t size) {
    return dispatcher.get_send_tensor_hash() && size > HASH_THRESHOLD && tensor->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

// true if the server loaded the data from its cache; on a miss, cache_flag asks it to cache the data sent next
static bool rpc_set_tensor_from_cache(rpc_dispatcher & dispatcher, const ggml_tensor * tensor, const rpc_tensor & wire,
                                      const void * data, size_t offset, size_t size, uint8_t & cache_flag) {
    cache_flag = 0;
    if (!rpc_use_hash_cache(dispatcher, tensor, size)) {
        return false;
    }
    // TODO: make this async
    const rpc_msg_set_tensor_hash_req request = { wire, offset, fnv_hash((const uint8_t *) data, size) };
    const auto response = dispatcher.call<RPC_CMD_SET_TENSOR_HASH>(request);
    LOG_DBG2("[%s] tensor: %s, hash: 0x%" PRIx64 ", cache: %s\n", __func__, rpc_log_format_tensor(tensor).c_str(),
             request.hash, response.result ? "hit" : "miss");
    cache_flag = response.result ? 0 : 1;
    return response.result != 0;
}

// fork: graph inputs that grow with the context (attention masks, QSA pool index lists) repeat almost all of the
// previous token's bytes. SET_TENSOR_DELTA sends only the changed 64-byte blocks; the server patches its copy of
// the region and writes the whole region to the device, so device memory reused by other graphs does not matter.
// GGML_RPC_NO_DELTA=1 turns it off; GGML_RPC_DELTA_MIN_SIZE=<bytes> moves the size threshold (the tests use 0).
// Each side keeps at most RPC_DELTA_MAX_BYTES of regions; GGML_RPC_DELTA_MAX_BYTES=<bytes> lowers the host's cap
// (the tests use a tiny one to drop the regions often). The worker refuses regions over RPC_DELTA_MAX_SIZE and
// more than RPC_DELTA_MAX_BYTES in all.
static constexpr size_t   RPC_DELTA_MAX_SIZE  = 1024*1024;
static constexpr size_t   RPC_DELTA_MAX_BYTES = 32*1024*1024;
static constexpr size_t   RPC_DELTA_BLOCK     = 64;
static constexpr uint32_t RPC_DELTA_MAX_RUNS  = 64;

static bool rpc_delta_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_RPC_NO_DELTA");
        return !(e != nullptr && atoi(e) != 0);
    }();
    return enabled;
}

static size_t rpc_delta_max_bytes() {
    static const size_t max_bytes = [] {
        const char * e = getenv("GGML_RPC_DELTA_MAX_BYTES");
        return e != nullptr ? std::min((size_t) strtoull(e, nullptr, 10), RPC_DELTA_MAX_BYTES) : RPC_DELTA_MAX_BYTES;
    }();
    return max_bytes;
}

static size_t rpc_delta_min_size() {
    static const size_t min_size = [] {
        const char * e = getenv("GGML_RPC_DELTA_MIN_SIZE");
        return e != nullptr ? (size_t) strtoull(e, nullptr, 10) : (size_t) 4096;
    }();
    return min_size;
}

// fills runs with the changed blocks of cur against prev (same size); returns the changed byte count
static size_t rpc_delta_runs(const uint8_t * prev, const uint8_t * cur, size_t size, std::vector<rpc_delta_run> & runs) {
    size_t n_changed = 0;
    runs.clear();
    for (size_t b = 0; b < size; b += RPC_DELTA_BLOCK) {
        const size_t n = std::min(RPC_DELTA_BLOCK, size - b);
        if (memcmp(prev + b, cur + b, n) == 0) {
            continue;
        }
        if (!runs.empty() && runs.back().offset + runs.back().size == b) {
            runs.back().size += n;
        } else {
            runs.push_back({ b, n });
        }
        n_changed += n;
    }
    return n_changed;
}

// returns false when the tensor goes the normal way
static bool rpc_set_tensor_delta(rpc_dispatcher & dispatcher, const ggml_tensor * tensor, const rpc_tensor & wire,
                                 const void * data, size_t offset, size_t size) {
    if (!dispatcher.get_set_tensor_delta() || !rpc_delta_enabled() || (tensor->flags & GGML_TENSOR_FLAG_INPUT) == 0 ||
        size < rpc_delta_min_size() || size > RPC_DELTA_MAX_SIZE || wire.buffer == 0) {
        return false;
    }
    const uint8_t * src = (const uint8_t *) data;

    std::vector<rpc_delta_run> runs;
    size_t         n_changed = 0;
    rpc_delta_mode mode      = RPC_DELTA_BASE;
    // held until the request is queued: the worker must see the requests in the order of the host's copies
    std::lock_guard<std::mutex> lock(dispatcher.delta_mutex);
    {
        const auto key = std::make_tuple(wire.buffer, wire.data + offset, (uint64_t) size);
        auto it = dispatcher.delta_regions.find(key);
        if (it == dispatcher.delta_regions.end()) {
            // stale regions pile up as graphs move their inputs: start over, on both sides, past the bound
            if (dispatcher.delta_bytes + size > rpc_delta_max_bytes()) {
                dispatcher.delta_regions.clear();
                dispatcher.delta_bytes = 0;
                mode = RPC_DELTA_BASE_DROP;
            }
            it = dispatcher.delta_regions.emplace(key, std::vector<uint8_t>()).first;
            dispatcher.delta_bytes += size;
        } else {
            n_changed = rpc_delta_runs(it->second.data(), src, size, runs);
            if (runs.size() <= RPC_DELTA_MAX_RUNS && n_changed <= size/2) {
                mode = RPC_DELTA_PATCH;
            }
        }
        it->second.assign(src, src + size);
    }

    const bool   patch   = mode == RPC_DELTA_PATCH;
    const size_t payload = patch ? n_changed : size;
    rpc_writer writer(sizeof(rpc_msg_set_tensor_delta_req) + (patch ? runs.size()*sizeof(rpc_delta_run) : 0) + payload);
    writer.write(rpc_msg_set_tensor_delta_req{ wire, offset, size, patch ? (uint32_t) runs.size() : 0u, (uint32_t) mode });
    if (patch) {
        for (const auto & r : runs) {
            writer.write(r);
        }
        for (const auto & r : runs) {
            writer.write_bytes(src + r.offset, r.size);
        }
    } else {
        writer.write_bytes(src, size);
    }
    LOG_DBG2("[%s] tensor: %s, size: %s, mode: %u, runs: %zu, sent: %zu\n", __func__, rpc_log_format_tensor(tensor).c_str(),
             rpc_log_format_size(size).c_str(), (unsigned) mode, runs.size(), payload);
    dispatcher.send_async(RPC_CMD_SET_TENSOR_DELTA, writer.data(), writer.size());
    return true;
}

static void ggml_backend_rpc_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    const rpc_tensor wire = serialize_tensor(tensor);
    LOG_DBG2("[%s] tensor: %s, offset: %zu, size: %s\n", __func__, rpc_log_format_tensor(tensor).c_str(), offset,
             rpc_log_format_size(size).c_str());
    if (rpc_set_tensor_delta(*ctx->dispatcher, tensor, wire, data, offset, size)) {
        return;
    }
    uint8_t cache_flag;
    if (rpc_set_tensor_from_cache(*ctx->dispatcher, tensor, wire, data, offset, size, cache_flag)) {
        return;
    }
    // | rpc_msg_set_tensor_req | data (size bytes) |
    auto request = std::make_shared<rpc_msg_set_tensor_req>(rpc_msg_set_tensor_req{ wire, cache_flag, offset });
    ctx->dispatcher->send(RPC_CMD_SET_TENSOR, request, sizeof(*request), data, size, nullptr, 0);
}

static void ggml_backend_rpc_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    LOG_DBG2("[%s] tensor: %s, offset: %zu, size: %s, n_copies: %zu, stride: %zu\n", __func__,
             rpc_log_format_tensor(tensor).c_str(), offset, rpc_log_format_size(size).c_str(), n_copies, stride_tensor);
    // | rpc_msg_tensor_2d_req | data (size * n_copies bytes) |
    rpc_writer writer(sizeof(rpc_msg_tensor_2d_req) + size*n_copies);
    writer.write(rpc_msg_tensor_2d_req{ serialize_tensor(tensor), offset, size, n_copies, stride_tensor });
    for (size_t i = 0; i < n_copies; i++) {
        writer.write_bytes((const char *) data + i*stride_data, size);
    }
    ctx->dispatcher->send(RPC_CMD_SET_TENSOR_2D, writer.data(), writer.size(), nullptr, 0, nullptr, 0);
}

static void ggml_backend_rpc_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    LOG_DBG2("[%s] tensor: %s, offset: %zu, size: %s, n_copies: %zu, stride: %zu\n", __func__,
             rpc_log_format_tensor(tensor).c_str(), offset, rpc_log_format_size(size).c_str(), n_copies, stride_tensor);
    auto request = std::make_shared<rpc_msg_tensor_2d_req>();
    request->tensor   = serialize_tensor(tensor);
    request->offset   = offset;
    request->size     = size;
    request->n_copies = n_copies;
    request->stride   = stride_tensor;
    if (stride_data == size) {
        ctx->dispatcher->send(RPC_CMD_GET_TENSOR_2D, request, sizeof(*request), nullptr, 0, data, size*n_copies);
    } else {
        std::vector<uint8_t> packed(size*n_copies);
        ctx->dispatcher->send(RPC_CMD_GET_TENSOR_2D, request, sizeof(*request), nullptr, 0, packed.data(), packed.size());
        for (size_t i = 0; i < n_copies; i++) {
            memcpy((char *)data + i*stride_data, packed.data() + i*size, size);
        }
    }
}

static void ggml_backend_rpc_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    LOG_DBG2("[%s] tensor: %s, offset: %zu, size: %s\n", __func__, rpc_log_format_tensor(tensor).c_str(), offset,
             rpc_log_format_size(size).c_str());
    auto request = std::make_shared<rpc_msg_get_tensor_req>();
    request->tensor = serialize_tensor(tensor);
    request->offset = offset;
    request->size = size;
    ctx->dispatcher->send(RPC_CMD_GET_TENSOR, request, sizeof(*request), nullptr, 0, data, size);
}

// fork: f16 on the wire for activations. GGML_RPC_NO_F16=1 turns it off on the host (nothing is sent as f16)
// or on a worker (the capability is not advertised).
static bool rpc_f16_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_RPC_NO_F16");
        return !(e != nullptr && atoi(e) != 0);
    }();
    return enabled;
}

static bool ggml_backend_rpc_buffer_set_tensor_f16(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const ggml_fp16_t * data, size_t n_elements) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    if (!rpc_f16_enabled() || !ctx->dispatcher->get_tensor_f16()) {
        return false;
    }
    LOG_DBG2("[%s] tensor: %s, elements: %zu\n", __func__, rpc_log_format_tensor(tensor).c_str(), n_elements);
    // | rpc_msg_tensor_f16_req | data (n_elements f16) |
    rpc_writer writer(sizeof(rpc_msg_tensor_f16_req) + n_elements*sizeof(ggml_fp16_t));
    writer.write(rpc_msg_tensor_f16_req{ serialize_tensor(tensor), (uint64_t) n_elements });
    writer.write_bytes(data, n_elements*sizeof(ggml_fp16_t));
    ctx->dispatcher->send(RPC_CMD_SET_TENSOR_F16, writer.data(), writer.size(), nullptr, 0, nullptr, 0);
    return true;
}

static bool ggml_backend_rpc_buffer_get_tensor_f16(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, ggml_fp16_t * data, size_t n_elements) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    if (!rpc_f16_enabled() || !ctx->dispatcher->get_tensor_f16()) {
        return false;
    }
    LOG_DBG2("[%s] tensor: %s, elements: %zu\n", __func__, rpc_log_format_tensor(tensor).c_str(), n_elements);
    auto request = std::make_shared<rpc_msg_tensor_f16_req>();
    request->tensor     = serialize_tensor(tensor);
    request->n_elements = n_elements;
    // | rpc_msg_tensor_f16_rsp | data (n_elements f16) |
    std::vector<uint8_t> response(sizeof(rpc_msg_tensor_f16_rsp) + n_elements*sizeof(ggml_fp16_t));
    ctx->dispatcher->send(RPC_CMD_GET_TENSOR_F16, request, sizeof(*request), nullptr, 0, response.data(), response.size());
    rpc_msg_tensor_f16_rsp header;
    memcpy(&header, response.data(), sizeof(header));
    if (header.ok != 1) {
        return false;
    }
    memcpy(data, response.data() + sizeof(header), n_elements*sizeof(ggml_fp16_t));
    return true;
}

static bool ggml_backend_rpc_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_rpc(src->buffer)) {
        // check if src and dst are on the same server
        ggml_backend_buffer_t src_buffer = src->buffer;
        ggml_backend_rpc_buffer_context * src_ctx = (ggml_backend_rpc_buffer_context *)src_buffer->context;
        ggml_backend_buffer_t dst_buffer = dst->buffer;
        ggml_backend_rpc_buffer_context * dst_ctx = (ggml_backend_rpc_buffer_context *)dst_buffer->context;
        if (src_ctx->dispatcher != dst_ctx->dispatcher) {
            LOG_DBG2("[%s] src and dst are on different servers, falling back to a host copy\n", __func__);
            return false;
        }
        ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
        LOG_DBG2("[%s] src: %s -> dst: %s\n", __func__, rpc_log_format_tensor(src).c_str(), rpc_log_format_tensor(dst).c_str());
        return ctx->dispatcher->call<RPC_CMD_COPY_TENSOR>({ serialize_tensor(src), serialize_tensor(dst) }).result;
    }
    return false;
}

static void ggml_backend_rpc_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    LOG_DBG2("[%s] remote_ptr: 0x%" PRIx64 ", value: %u\n", __func__, ctx->remote_ptr, value);
    ctx->dispatcher->call<RPC_CMD_BUFFER_CLEAR>({ ctx->remote_ptr, value });
}

static ggml_backend_buffer_i ggml_backend_rpc_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_rpc_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_rpc_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_rpc_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_rpc_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_rpc_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_rpc_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_rpc_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_rpc_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_rpc_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_rpc_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
    /* .set_tensor_f16  = */ ggml_backend_rpc_buffer_set_tensor_f16,
    /* .get_tensor_f16  = */ ggml_backend_rpc_buffer_get_tensor_f16,
};

static const char * ggml_backend_rpc_buffer_type_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    return buft_ctx->name.c_str();
}

// fork extension: time the server gets to answer FILE_IDENTITY / SET_TENSOR_FILE of `size` bytes before the
// client gives up: GGML_RPC_FILE_LOAD_TIMEOUT seconds (default 60) plus 1 s per 8 MiB to read
static std::chrono::seconds rpc_file_load_timeout(uint64_t size) {
    static const long long base = [] {
        const char * env = std::getenv("GGML_RPC_FILE_LOAD_TIMEOUT");
        const long long v = env ? std::atoll(env) : 0;
        return v > 0 ? v : 60;
    }();
    return std::chrono::seconds(base + (long long) (size / (8*1024*1024)));
}

// Text safe for the log: client-supplied strings (paths, tensor names) are printed with every byte that is not
// printable ASCII replaced by '?', and at most max_len bytes of them, so a log never gets binary data from the wire.
static std::string rpc_log_safe(const char * s, size_t max_len) {
    std::string out;
    for (size_t i = 0; i < max_len && s[i] != '\0'; i++) {
        const unsigned char c = (unsigned char) s[i];
        out.push_back(c >= 0x20 && c <= 0x7e ? (char) c : '?');
    }
    return out;
}

static std::string rpc_log_safe(const std::string & s) {
    return rpc_log_safe(s.c_str(), s.size());
}

// Order-independent digest of the bytes SET_TENSOR_FILE hands to the backend (GGML_RPC_FILE_LOAD_DIGEST=1).
// Per request (one file range): 64-bit FNV-1a style hash over the file offset, the size and the bytes (8 bytes at a
// time, little endian, a short tail bytewise; every step is a bijection of the state, so one changed byte always
// changes the result). The per-request values are added modulo 2^64 into the load digest, so the order in which
// tensors arrive does not matter.
static constexpr uint64_t RPC_DIGEST_BASIS = 0xcbf29ce484222325ULL;
static constexpr uint64_t RPC_DIGEST_PRIME = 0x100000001b3ULL;

static inline uint64_t rpc_digest_word(uint64_t h, uint64_t w) {
    return (h ^ w) * RPC_DIGEST_PRIME;
}

// data of one chunk; only the last chunk of a range can have a tail (chunks are a multiple of 8 bytes)
static uint64_t rpc_digest_bytes(uint64_t h, const char * p, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        memcpy(&w, p + i, 8);
        h = rpc_digest_word(h, w);
    }
    for (; i < n; i++) {
        h = (h ^ (uint8_t) p[i]) * RPC_DIGEST_PRIME;
    }
    return h;
}

// request header followed by the path bytes, as FILE_IDENTITY and SET_TENSOR_FILE expect
template <typename T>
static std::shared_ptr<uint8_t> rpc_pack_path_msg(const T & hdr, const char * path, size_t path_len, size_t & input_size) {
    input_size = sizeof(hdr) + path_len;
    uint8_t * input = new uint8_t[input_size];
    memcpy(input, &hdr, sizeof(hdr));
    memcpy(input + sizeof(hdr), path, path_len);
    return std::shared_ptr<uint8_t>(input, std::default_delete<uint8_t[]>());
}

static const char * rpc_file_load_status_name(ggml_rpc_file_load_status s) {
    switch (s) {
        case GGML_RPC_FILE_LOAD_OK:                return "ok";
        case GGML_RPC_FILE_LOAD_NO_CAPABILITY:     return "no_capability";
        case GGML_RPC_FILE_LOAD_REFUSED:           return "refused";
        case GGML_RPC_FILE_LOAD_IDENTITY_MISMATCH: return "identity_mismatch";
    }
    return "unknown";
}

// fork extension: before the server loads anything from its own copy of `path`, compare size + rpc_file_digest
// of both copies (FILE_IDENTITY). The verdict is cached per server and path; what happens on a mismatch is up to
// the caller (llama: upload the tensors of that file over the socket, or fail the load with LLAMA_RPC_FILE_LOAD=required).
// totals (n_tensors, n_bytes) are announced in the same message to servers that advertise FILE_LOAD_TOTALS;
// totals == nullptr (the lazy check from set_tensor_from_file) sends the plain request.
static ggml_rpc_file_load_status rpc_file_identity_check(rpc_dispatcher & dispatcher, const char * path, size_t path_len,
                                                         uint64_t file_size, const rpc_msg_file_identity_ext * totals) {
    std::lock_guard<std::mutex> lock(dispatcher.file_identity_mutex);
    auto it = dispatcher.file_identity.find(path);
    if (it != dispatcher.file_identity.end()) {
        return it->second;
    }
    ggml_rpc_file_load_status status = GGML_RPC_FILE_LOAD_REFUSED;
    rpc_msg_file_identity_req hdr = {};
    hdr.file_size = file_size;
    hdr.path_len  = (uint32_t) path_len;
    {
        gguf_init_params params = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
        gguf_context * gctx = gguf_init_from_file(path, params);
        if (gctx) {
            hdr.head_size = gguf_get_data_offset(gctx);
            gguf_free(gctx);
        }
    }
    std::ifstream f(path, std::ios::binary);
    uint64_t digest = 0;
    if (hdr.head_size == 0 || !f.is_open() || !rpc_file_digest(f, file_size, hdr.head_size, digest)) {
        LOG_WARN("[%s] %s: cannot fingerprint local file '%s'; this server will not load it from its own copy\n",
                 __func__, dispatcher.endpoint.c_str(), path);
    } else {
        hdr.digest = digest;
        const bool ext = totals != nullptr && dispatcher.get_file_load_totals();
        size_t input_size;
        std::shared_ptr<uint8_t> input;
        if (ext) {
            // plain request + path + totals trailer, see rpc_msg_file_identity_ext
            auto plain = rpc_pack_path_msg(hdr, path, path_len, input_size);
            uint8_t * buf = new uint8_t[input_size + sizeof(*totals)];
            memcpy(buf, plain.get(), input_size);
            memcpy(buf + input_size, totals, sizeof(*totals));
            input_size += sizeof(*totals);
            input = std::shared_ptr<uint8_t>(buf, std::default_delete<uint8_t[]>());
        } else {
            input = rpc_pack_path_msg(hdr, path, path_len, input_size);
        }
        rpc_msg_file_identity_rsp_ext response = {};
        dispatcher.send_timeout(RPC_CMD_FILE_IDENTITY, input, input_size, &response,
                                ext ? sizeof(rpc_msg_file_identity_rsp_ext) : sizeof(rpc_msg_file_identity_rsp),
                                rpc_file_load_timeout(hdr.head_size + RPC_FILE_ID_N_BLOCKS*RPC_FILE_ID_BLOCK_SIZE));
        const uint64_t server_digest = response.digest;
        if (response.result && server_digest == digest) {
            status = GGML_RPC_FILE_LOAD_OK;
        } else if (ext) {
            status = response.reason == RPC_FILE_IDENTITY_SIZE_MISMATCH || response.reason == RPC_FILE_IDENTITY_DIGEST_MISMATCH
                   ? GGML_RPC_FILE_LOAD_IDENTITY_MISMATCH : GGML_RPC_FILE_LOAD_REFUSED;
        } else {
            // second-version server: no reason code; a digest means it found and read a same-size file with other content
            status = server_digest != 0 ? GGML_RPC_FILE_LOAD_IDENTITY_MISMATCH : GGML_RPC_FILE_LOAD_REFUSED;
        }
        if (status == GGML_RPC_FILE_LOAD_OK) {
            if (ext) {
                LOG_INFO("[%s] %s: its copy of '%s' matches (size %" PRIu64 ", digest %016" PRIx64 "), it loads the tensor data itself "
                         "(announced %" PRIu64 " tensors, %" PRIu64 " bytes)\n", __func__, dispatcher.endpoint.c_str(), path, file_size,
                         digest, totals->n_tensors, totals->n_bytes);
            } else {
                LOG_INFO("[%s] %s: its copy of '%s' matches (size %" PRIu64 ", digest %016" PRIx64 "), it loads the tensor data itself\n",
                         __func__, dispatcher.endpoint.c_str(), path, file_size, digest);
            }
        } else {
            LOG_WARN("[%s] %s: its copy of '%s' is missing, refused or different (reason=%s, digest %016" PRIx64 " here, %016" PRIx64 " there, "
                     "0 = not found/refused, see the rpc-server log)\n",
                     __func__, dispatcher.endpoint.c_str(), path, rpc_file_load_status_name(status), digest, server_digest);
        }
    }
    dispatcher.file_identity[path] = status;
    return status;
}

// fork extension: ask the server owning tensor->buffer to fill [offset, offset + size) of the tensor from
// [file_offset, file_offset + size) of its own copy of `path`, instead of sending the bytes.
// Returns false (and nothing is written) when the buffer is not an RPC buffer, the server did not
// advertise the capability, its copy of the file is not identical (rpc_file_identity_check) or the server
// refused/failed; the caller must then upload the data itself.
bool ggml_backend_rpc_buffer_set_tensor_from_file(ggml_tensor * tensor, const char * path, uint64_t file_offset,
                                                  uint64_t file_size, size_t offset, size_t size) {
    if (tensor == nullptr || tensor->buffer == nullptr || !ggml_backend_buffer_is_rpc(tensor->buffer) ||
        path == nullptr || path[0] == '\0') {
        return false;
    }
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)tensor->buffer->context;
    rpc_dispatcher & dispatcher = *ctx->dispatcher;
    if (!dispatcher.get_set_tensor_file() || dispatcher.set_tensor_file_disabled.load()) {
        return false;
    }
    const size_t path_len = strlen(path);
    if (path_len > 4096 || rpc_file_identity_check(dispatcher, path, path_len, file_size, nullptr) != GGML_RPC_FILE_LOAD_OK) {
        return false;
    }
    rpc_msg_set_tensor_file_req hdr = {};
    hdr.tensor      = serialize_tensor(tensor);
    hdr.offset      = offset;
    hdr.size        = size;
    hdr.file_offset = file_offset;
    hdr.file_size   = file_size;
    hdr.path_len    = (uint32_t) path_len;
    size_t input_size;
    auto input_ptr = rpc_pack_path_msg(hdr, path, path_len, input_size);

    rpc_msg_set_tensor_file_rsp response = {};
    dispatcher.send_timeout(RPC_CMD_SET_TENSOR_FILE, input_ptr, input_size, &response, sizeof(response), rpc_file_load_timeout(size));
    LOG_DBG2("[%s] tensor: %s, file: %s @ %" PRIu64 ", size: %s -> %s\n", __func__, rpc_log_format_tensor(tensor).c_str(),
             path, file_offset, rpc_log_format_size(size).c_str(), response.result ? "ok" : "refused");
    if (!response.result) {
        if (!dispatcher.set_tensor_file_disabled.exchange(true)) {
            LOG_WARN("[%s] %s: RPC server refused to load '%s' from its local file (see the rpc-server log); "
                     "no further file loads are asked of this server\n", __func__, dispatcher.endpoint.c_str(), path);
        }
        return false;
    }
    return true;
}

// fork extension: true if buft is an RPC buffer type whose server accepts RPC_CMD_SET_TENSOR_FILE
bool ggml_backend_rpc_buft_supports_set_tensor_file(ggml_backend_buffer_type_t buft) {
    if (buft == nullptr || buft->iface.get_name != ggml_backend_rpc_buffer_type_name) {
        return false;
    }
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    auto dispatcher = get_dispatcher(buft_ctx->endpoint);
    return dispatcher != nullptr && dispatcher->get_set_tensor_file();
}

const char * ggml_backend_rpc_buft_endpoint(ggml_backend_buffer_type_t buft) {
    if (buft == nullptr || buft->iface.get_name != ggml_backend_rpc_buffer_type_name) {
        return nullptr;
    }
    return ((ggml_backend_rpc_buffer_type_context *)buft->context)->endpoint.c_str();
}

ggml_rpc_file_load_status ggml_backend_rpc_buft_prepare_file_load(ggml_backend_buffer_type_t buft, const char * path,
                                                                  uint64_t file_size, uint64_t n_tensors, uint64_t n_bytes) {
    if (!ggml_backend_rpc_buft_supports_set_tensor_file(buft) || path == nullptr || path[0] == '\0') {
        return GGML_RPC_FILE_LOAD_NO_CAPABILITY;
    }
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    auto dispatcher = get_dispatcher(buft_ctx->endpoint);
    const size_t path_len = strlen(path);
    if (path_len > 4096) {
        return GGML_RPC_FILE_LOAD_REFUSED;
    }
    const rpc_msg_file_identity_ext totals = { n_tensors, n_bytes };
    return rpc_file_identity_check(*dispatcher, path, path_len, file_size, &totals);
}

static ggml_backend_buffer_t ggml_backend_rpc_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    auto dispatcher = get_dispatcher(buft_ctx->endpoint);
    if (dispatcher == nullptr) {
        return nullptr;
    }
    const auto response = dispatcher->call<RPC_CMD_ALLOC_BUFFER>({ buft_ctx->device, size });
    if (response.remote_ptr != 0) {
        LOG_DBG("[%s] endpoint: %s, device: %u, size: %s -> remote_ptr: 0x%" PRIx64 ", remote_size: %s\n",
                __func__, buft_ctx->endpoint.c_str(), buft_ctx->device, rpc_log_format_size(size).c_str(),
                response.remote_ptr, rpc_log_format_size(response.remote_size).c_str());
        ggml_backend_buffer_t buffer = ggml_backend_buffer_init(buft,
            ggml_backend_rpc_buffer_interface,
            new ggml_backend_rpc_buffer_context{dispatcher, nullptr, response.remote_ptr},
            response.remote_size);
        return buffer;
    } else {
        LOG_WARN("[%s] endpoint: %s, device: %u, size: %s -> failed\n",
                __func__, buft_ctx->endpoint.c_str(), buft_ctx->device, rpc_log_format_size(size).c_str());
        return nullptr;
    }
}

static size_t get_alignment(const std::shared_ptr<rpc_dispatcher> & dispatcher, uint32_t device) {
    const auto response = dispatcher->call<RPC_CMD_GET_ALIGNMENT>({ device });
    LOG_DBG2("[%s] device: %u, alignment: %s\n", __func__, device, rpc_log_format_size(response.alignment).c_str());
    return response.alignment;
}

static size_t ggml_backend_rpc_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    return buft_ctx->alignment;
}

static size_t get_max_size(const std::shared_ptr<rpc_dispatcher> & dispatcher, uint32_t device) {
    const auto response = dispatcher->call<RPC_CMD_GET_MAX_SIZE>({ device });
    LOG_DBG2("[%s] device: %u, max_size: %s\n", __func__, device, rpc_log_format_size(response.max_size).c_str());
    return response.max_size;
}

static size_t ggml_backend_rpc_get_max_size(ggml_backend_buffer_type_t buft) {
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    return buft_ctx->max_size;
}

static size_t ggml_backend_rpc_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    // should we query the remote server for the actual size
    bool rpc_get = false;

    // See comments in init_tensor.
    rpc_get |= ggml_is_quantized(tensor->type) && (tensor->ne[0] % 512 != 0) && (tensor->view_src == nullptr);

    // [TAG_ALLOC_SIZE_EXPAND]
    // ops that may require additional memory for fleeting data on certain backends
    // ref: https://github.com/ggml-org/llama.cpp/pull/15966
    rpc_get |= ggml_op_alloc_size_may_expand(tensor->op);

    if (rpc_get) {
        ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;

        // the reported size must never be below ggml_nbytes: rpc_tensor stores nb[] as uint32_t,
        // so a stride over 4 GiB is truncated on the wire and the remote size comes back too small
        // TODO: change rpc_tensor nb to 64-bit int
        const size_t min_size = ggml_nbytes(tensor);

        // alloc sizes are immutable for a given layout of the tensor and its srcs
        // the srcs must be part of the key: some backends reserve extra memory that scales with a src,
        // e.g. FLASH_ATTN_EXT with the KV length or TOP_K with nelements(src0)
        // ref: https://github.com/ggml-org/llama.cpp/issues/30794
        const uint64_t key = op_layout_key(tensor);
        {
            std::lock_guard<std::mutex> lock(buft_ctx->alloc_size_mutex);
            auto it = buft_ctx->alloc_size_cache.find(key);
            if (it != buft_ctx->alloc_size_cache.end()) {
                LOG_DBG3("[%s] cache hit: %s -> %s\n", __func__, rpc_log_format_tensor(tensor).c_str(),
                         rpc_log_format_size(it->second).c_str());
                return std::max<size_t>(it->second, min_size);
            }
        }

        rpc_msg_get_alloc_size_req request = {};
        request.device = buft_ctx->device;
        request.tensor = serialize_tensor(tensor);

        // .get_alloc_size could be a function of the tensor's srcs, so we must serialize them as well
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            request.srcs[i] = serialize_tensor(tensor->src[i]);
        }

        LOG_DBG2("[%s] cache miss: %s, querying server\n", __func__, rpc_log_format_tensor(tensor).c_str());
        auto dispatcher = get_dispatcher(buft_ctx->endpoint);
        if (dispatcher == nullptr) {
            return min_size;
        }
        const auto response = dispatcher->call<RPC_CMD_GET_ALLOC_SIZE>(request);

        {
            std::lock_guard<std::mutex> lock(buft_ctx->alloc_size_mutex);
            buft_ctx->alloc_size_cache[key] = response.alloc_size;
        }

        LOG_DBG2("[%s] %s -> alloc_size: %s\n", __func__, rpc_log_format_tensor(tensor).c_str(),
                 rpc_log_format_size(response.alloc_size).c_str());

        return std::max<size_t>(response.alloc_size, min_size);
    }

    return ggml_nbytes(tensor);
}

static ggml_backend_buffer_type_i ggml_backend_rpc_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_rpc_buffer_type_name,
    /* .alloc_buffer        = */ ggml_backend_rpc_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_rpc_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_rpc_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_rpc_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

static const char * ggml_backend_rpc_name(ggml_backend_t backend) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;

    return rpc_ctx->name.c_str();
}

static void ggml_backend_rpc_free(ggml_backend_t backend) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;
    delete rpc_ctx;
    delete backend;
}

static void ggml_backend_rpc_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_rpc_context * ctx = (ggml_backend_rpc_context *)backend->context;
    const rpc_tensor wire = serialize_tensor(tensor);
    LOG_DBG2("[%s] tensor: %s, offset: %zu, size: %s\n", __func__, rpc_log_format_tensor(tensor).c_str(), offset,
             rpc_log_format_size(size).c_str());
    if (rpc_set_tensor_delta(*ctx->dispatcher, tensor, wire, data, offset, size)) {
        return;
    }
    uint8_t cache_flag;
    if (rpc_set_tensor_from_cache(*ctx->dispatcher, tensor, wire, data, offset, size, cache_flag)) {
        return;
    }
    // the caller may reuse data once this returns, so it is copied into the request
    rpc_writer writer(sizeof(rpc_msg_set_tensor_req) + size);
    writer.write(rpc_msg_set_tensor_req{ wire, cache_flag, offset });
    writer.write_bytes(data, size);
    ctx->dispatcher->send_async(RPC_CMD_SET_TENSOR, writer.data(), writer.size());
}

static void ggml_backend_rpc_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_rpc_context * ctx = (ggml_backend_rpc_context *)backend->context;
    LOG_DBG2("[%s] tensor: %s, offset: %zu, size: %s\n", __func__, rpc_log_format_tensor(tensor).c_str(), offset,
             rpc_log_format_size(size).c_str());
    auto request = std::make_shared<rpc_msg_get_tensor_req>();
    request->tensor = serialize_tensor(tensor);
    request->offset = offset;
    request->size = size;
    ctx->dispatcher->send_async(RPC_CMD_GET_TENSOR, request, sizeof(*request), data, size);
}

static void ggml_backend_rpc_synchronize(ggml_backend_t backend) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;
    rpc_ctx->dispatcher->synchronize();
}

// adds the tensor after its sources and view_src, so that the server can build the graph in one pass
static void add_tensor(ggml_tensor * tensor, const ggml_cgraph * cgraph, const rpc_dispatcher * dispatcher, std::vector<rpc_tensor> & tensors, std::unordered_set<ggml_tensor*> & visited) {
    if (tensor == nullptr) {
        return;
    }
    if (visited.find(tensor) != visited.end()) {
        return;
    }
    visited.insert(tensor);
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        add_tensor(tensor->src[i], cgraph, dispatcher, tensors, visited);
    }
    add_tensor(tensor->view_src, cgraph, dispatcher, tensors, visited);
    rpc_tensor result = serialize_tensor(tensor, dispatcher);
    const size_t hash_pos = ggml_hash_find(&cgraph->visited_hash_set, tensor);
    if (hash_pos != GGML_HASHSET_FULL && ggml_bitset_get(cgraph->visited_hash_set.used, hash_pos)) {
        result.use_count = cgraph->use_counts[hash_pos];
    }
    tensors.push_back(result);
}

// | rpc_msg_graph_compute_req | nodes (n_nodes * uint64_t) | n_tensors (uint32_t) | tensors (n_tensors * rpc_tensor) |
static rpc_writer serialize_graph(uint32_t device, const ggml_cgraph * cgraph, const rpc_dispatcher * dispatcher) {
    const uint32_t n_nodes = cgraph->n_nodes;
    std::vector<rpc_tensor> tensors;
    std::unordered_set<ggml_tensor*> visited;
    for (uint32_t i = 0; i < n_nodes; i++) {
        add_tensor(cgraph->nodes[i], cgraph, dispatcher, tensors, visited);
    }
    const uint32_t n_tensors = tensors.size();
    rpc_writer writer(sizeof(rpc_msg_graph_compute_req) + n_nodes*sizeof(uint64_t) + sizeof(n_tensors) + n_tensors*sizeof(rpc_tensor));
    writer.write(rpc_msg_graph_compute_req{ device, cgraph->uid, n_nodes });
    for (uint32_t i = 0; i < n_nodes; i++) {
        writer.write(reinterpret_cast<uint64_t>(cgraph->nodes[i]));
    }
    writer.write(n_tensors);
    writer.write_bytes(tensors.data(), n_tensors*sizeof(rpc_tensor));
    return writer;
}

void rpc_dispatcher::graph_compute(uint32_t device, const ggml_cgraph * cgraph) {
    std::lock_guard<std::mutex> lock(graph_mutex);
    GGML_ASSERT(cgraph->n_nodes > 0);
    auto & device_graph_uids = graph_uids[device];
    bool reuse = cgraph->uid != 0 && device_graph_uids.count(cgraph->uid) > 0;
    LOG_DBG("[%s] device: %u, uid: %" PRIu64 ", n_nodes: %u, reuse: %s\n", __func__, device, cgraph->uid, cgraph->n_nodes, reuse ? "yes" : "no");
    if (reuse) {
        call_async<RPC_CMD_GRAPH_RECOMPUTE>({ device, cgraph->uid });
    } else {
        if (cgraph->uid != 0) {
            if (device_graph_uids.size() >= GRAPH_CACHE_MAX) {
                LOG_DBG("[%s] clearing graph cache for device %u (%zu entries)\n",
                        __func__, device, device_graph_uids.size());
                device_graph_uids.clear();
            }
            device_graph_uids.insert(cgraph->uid);
        }
        rpc_writer writer = serialize_graph(device, cgraph, this);
        LOG_DBG2("[%s] serialized graph: %s\n", __func__, rpc_log_format_size(writer.size()).c_str());
        send_async(RPC_CMD_GRAPH_COMPUTE, writer.data(), writer.size());
    }
}

void rpc_dispatcher::free_buffer(uint64_t remote_ptr) {
    // the server discards all of its cached graphs when a buffer is freed, forget them here too
    {
        std::lock_guard<std::mutex> lock(graph_mutex);
        graph_uids.clear();
    }
    // the server drops the delta regions of a freed buffer too; the lock is held over FREE_BUFFER (the dispatcher
    // thread never takes it), so no delta for the buffer can be queued on the other side of it
    std::lock_guard<std::mutex> lock(delta_mutex);
    for (auto it = delta_regions.begin(); it != delta_regions.end(); ) {
        if (std::get<0>(it->first) == remote_ptr) {
            delta_bytes -= it->second.size();
            it = delta_regions.erase(it);
        } else {
            ++it;
        }
    }
    call<RPC_CMD_FREE_BUFFER>({ remote_ptr });
}

static enum ggml_status ggml_backend_rpc_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;
    rpc_ctx->dispatcher->graph_compute(rpc_ctx->device, cgraph);
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_rpc_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;
    rpc_ctx->dispatcher->event_record(event);
}

static void ggml_backend_rpc_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    // this is noop for RPC as we have a single stream
    GGML_UNUSED(backend);
    GGML_UNUSED(event);
}

static void ggml_backend_rpc_set_tensor_2d_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_tensor_set_2d(tensor, data, offset, size, n_copies, stride_tensor, stride_data);
    GGML_UNUSED(backend);
}

static void ggml_backend_rpc_get_tensor_2d_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_tensor_get_2d(tensor, data, offset, size, n_copies, stride_tensor, stride_data);
    GGML_UNUSED(backend);
}

static ggml_backend_i ggml_backend_rpc_interface = {
    /* .get_name                = */ ggml_backend_rpc_name,
    /* .free                    = */ ggml_backend_rpc_free,
    /* .set_tensor_async        = */ ggml_backend_rpc_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_rpc_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_rpc_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_rpc_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ ggml_backend_rpc_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_rpc_graph_compute,
    /* .event_record            = */ ggml_backend_rpc_event_record,
    /* .event_wait              = */ ggml_backend_rpc_event_wait,
    /* .graph_optimize          = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_rpc_buffer_type(const char * endpoint, uint32_t device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    std::string buft_name = "RPC" + std::to_string(device) + "[" + std::string(endpoint) + "]";
    // NOTE: buffer types are allocated and never freed; this is by design
    static std::unordered_map<std::string, ggml_backend_buffer_type_t> buft_map;
    auto it = buft_map.find(buft_name);
    if (it != buft_map.end()) {
        return it->second;
    }
    auto dispatcher = get_dispatcher(endpoint);
    if (dispatcher == nullptr) {
        return nullptr;
    }
    size_t alignment = get_alignment(dispatcher, device);
    size_t max_size = get_max_size(dispatcher, device);
    ggml_backend_rpc_buffer_type_context * buft_ctx = new ggml_backend_rpc_buffer_type_context {
        /* .endpoint         = */ endpoint,
        /* .device           = */ device,
        /* .name             = */ buft_name,
        /* .alignment        = */ alignment,
        /* .max_size         = */ max_size,
        /* .alloc_size_mutex = */ {},
        /* .alloc_size_cache = */ {},
    };
    auto reg = ggml_backend_rpc_add_server(endpoint);
    ggml_backend_buffer_type_t buft = new ggml_backend_buffer_type {
        /* .iface   = */ ggml_backend_rpc_buffer_type_interface,
        /* .device  = */ ggml_backend_reg_dev_get(reg, device),
        /* .context = */ buft_ctx
    };
    buft_map[buft_name] = buft;
    LOG_DBG("[%s] created %s (alignment: %s, max_size: %s)\n", __func__, buft_name.c_str(),
            rpc_log_format_size(alignment).c_str(), rpc_log_format_size(max_size).c_str());
    return buft;
}

ggml_backend_t ggml_backend_rpc_init(const char * endpoint, uint32_t device) {
    std::string dev_name = "RPC" + std::to_string(device) + "[" + std::string(endpoint) + "]";
    auto dispatcher = get_dispatcher(endpoint);
    if (dispatcher == nullptr) {
        return nullptr;
    }
    ggml_backend_rpc_context * ctx = new ggml_backend_rpc_context {
        /* .dispatcher = */ dispatcher,
        /* .endpoint   = */ endpoint,
        /* .device     = */ device,
        /* .name       = */ dev_name,
    };
    auto reg = ggml_backend_rpc_add_server(endpoint);
    LOG_DBG("[%s] %s\n", __func__, dev_name.c_str());
    ggml_backend_t backend = new ggml_backend {
        /* .guid    = */ ggml_backend_rpc_guid(),
        /* .iface   = */ ggml_backend_rpc_interface,
        /* .device  = */ ggml_backend_reg_dev_get(reg, device),
        /* .context = */ ctx
    };
    return backend;
}

bool ggml_backend_is_rpc(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_rpc_guid());
}

void ggml_backend_rpc_get_device_memory(const char * endpoint, uint32_t device, size_t * free, size_t * total) {
    auto dispatcher = get_dispatcher(endpoint);
    if (dispatcher == nullptr) {
        *free  = 0;
        *total = 0;
        return;
    }
    const auto response = dispatcher->call<RPC_CMD_GET_DEVICE_MEMORY>({ device });
    LOG_DBG2("[%s] device: %u, free: %s, total: %s\n", __func__, device,
             rpc_log_format_size(response.free_mem).c_str(), rpc_log_format_size(response.total_mem).c_str());
    *free = response.free_mem;
    *total = response.total_mem;
}

// RPC server-side implementation

// ggml_nbytes on the wire values, false if it overflows
static bool rpc_tensor_nbytes(const rpc_tensor & tensor, uint64_t & nbytes) {
    nbytes = 0;
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if (tensor.ne[i] == 0) {
            return true;
        }
    }
    // ne and nb are 32-bit on the wire, so every product fits in 64 bits and only the sums can overflow
    const ggml_type type      = (ggml_type) tensor.type;
    const uint64_t  blck_size = ggml_blck_size(type);
    uint64_t n = blck_size == 1 ? ggml_type_size(type) + (uint64_t) (tensor.ne[0] - 1)*tensor.nb[0]
                                : (uint64_t) tensor.ne[0]*tensor.nb[0]/blck_size;
    for (int i = 1; i < GGML_MAX_DIMS; i++) {
        const uint64_t term = (uint64_t) (tensor.ne[i] - 1)*tensor.nb[i];
        if (term > UINT64_MAX - n) {
            return false;
        }
        n += term;
    }
    if (n != (size_t) n) {
        return false;
    }
    nbytes = n;
    return true;
}

static bool rpc_in_buffer(ggml_backend_buffer_t buffer, uint64_t addr, uint64_t size) {
    const uint64_t base     = (uint64_t) ggml_backend_buffer_get_base(buffer);
    const uint64_t buf_size = (uint64_t) ggml_backend_buffer_get_size(buffer);
    return addr >= base && addr - base <= buf_size && size <= buf_size - (addr - base);
}

// checks [offset, offset + (n_copies - 1)*stride + size) against the tensor size, which ggml_backend_tensor_set/get assert on
static bool rpc_check_region(const char * func, const ggml_tensor * tensor, uint64_t offset, uint64_t size,
                             uint64_t n_copies = 1, uint64_t stride = 0) {
    if (tensor == nullptr || tensor->buffer == nullptr || tensor->data == nullptr) {
        LOG_ERROR("[%s] invalid or unallocated tensor\n", func);
        return false;
    }
    // rows must not overlap, so size * n_copies <= span
    if (n_copies == 0 || (n_copies > 1 && stride < size) ||
        (n_copies > 1 && stride != 0 && n_copies - 1 > (UINT64_MAX - size) / stride)) {
        LOG_ERROR("[%s] invalid region: size=%" PRIu64 ", n_copies=%" PRIu64 ", stride=%" PRIu64 "\n", func, size, n_copies, stride);
        return false;
    }
    const uint64_t span   = (n_copies - 1)*stride + size;
    const uint64_t nbytes = ggml_nbytes(tensor);
    if (offset > nbytes || span > nbytes - offset) {
        LOG_ERROR("[%s] region (offset=%" PRIu64 ", span=%" PRIu64 ") out of tensor '%s' bounds (%" PRIu64 ")\n",
                  func, offset, span, tensor->name, nbytes);
        return false;
    }
    return true;
}

// some backends address a view through view_src->data + view_offs, so that range must lie inside view_src's buffer
static bool rpc_check_view(const ggml_tensor * tensor) {
    const ggml_tensor * view_src = tensor->view_src;
    if (view_src == nullptr || tensor->buffer == nullptr || ggml_nbytes(tensor) == 0) {
        return true;
    }
    if (view_src->buffer == nullptr) {
        return false;
    }
    const uint64_t addr = (uint64_t) view_src->data;
    return tensor->view_offs <= UINT64_MAX - addr && rpc_in_buffer(view_src->buffer, addr + tensor->view_offs, ggml_nbytes(tensor));
}

// a computed node and its sources must be allocated on this server
static bool rpc_check_node(const ggml_tensor * node) {
    if (ggml_op_is_empty(node->op)) {
        return true;
    }
    if (ggml_nelements(node) > 0 && node->buffer == nullptr) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        const ggml_tensor * src = node->src[i];
        if (src != nullptr && ggml_nelements(src) > 0 && src->buffer == nullptr) {
            return false;
        }
    }
    return true;
}

class rpc_server {
public:
    rpc_server(std::vector<ggml_backend_t> all_backends, const char * cache_dir, const fs::path & model_dir = {})
        : backends(std::move(all_backends)), cache_dir(cache_dir), model_dir(model_dir) {
        const char * dg = getenv("GGML_RPC_FILE_LOAD_DIGEST");
        file_load_digest = dg != nullptr && dg[0] == '1';
        stored_graphs.resize(backends.size());
        comm_states.resize(backends.size());
        ggml_init_params params {
            /*.mem_size   =*/ ggml_tensor_overhead()*(1 + GGML_MAX_SRC),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        req_ctx.reset(ggml_init(params));
        GGML_ASSERT(req_ctx != nullptr);
    }
    ~rpc_server();

    void hello(rpc_msg_hello_rsp & response);
    bool alloc_buffer(const rpc_msg_alloc_buffer_req & request, rpc_msg_alloc_buffer_rsp & response);
    bool get_alignment(const rpc_msg_get_alignment_req & request, rpc_msg_get_alignment_rsp & response);
    bool get_max_size(const rpc_msg_get_max_size_req & request, rpc_msg_get_max_size_rsp & response);
    bool buffer_get_base(const rpc_msg_buffer_get_base_req & request, rpc_msg_buffer_get_base_rsp & response);
    bool free_buffer(const rpc_msg_free_buffer_req & request);
    bool buffer_clear(const rpc_msg_buffer_clear_req & request);
    bool memset_tensor(const rpc_msg_memset_tensor_req & request);
    bool set_tensor(socket_ptr sock, uint64_t input_size);
    bool set_tensor_2d(const std::vector<uint8_t> & input);
    bool set_tensor_delta(const std::vector<uint8_t> & input);
    bool set_tensor_hash(const rpc_msg_set_tensor_hash_req & request, rpc_msg_set_tensor_hash_rsp & response);
    bool set_tensor_file(const std::vector<uint8_t> & input, rpc_msg_set_tensor_file_rsp & response);
    // response_size: sizeof(rpc_msg_file_identity_rsp) for the plain request, sizeof(rpc_msg_file_identity_rsp_ext) for the extended one
    bool file_identity(const std::vector<uint8_t> & input, rpc_msg_file_identity_rsp_ext & response, size_t & response_size);
    void file_load_log(bool done);
    bool get_tensor(const rpc_msg_get_tensor_req & request, std::vector<uint8_t> & response);
    bool get_tensor_2d(const rpc_msg_tensor_2d_req & request, std::vector<uint8_t> & response);
    bool set_tensor_f16(const std::vector<uint8_t> & input);
    bool get_tensor_f16(const rpc_msg_tensor_f16_req & request, std::vector<uint8_t> & response);
    bool copy_tensor(const rpc_msg_copy_tensor_req & request, rpc_msg_copy_tensor_rsp & response);
    bool graph_compute(const std::vector<uint8_t> & input);
    bool graph_recompute(const rpc_msg_graph_recompute_req & request);
    bool comm_init(const rpc_msg_comm_init_req & request, rpc_msg_comm_init_rsp & response);
    bool comm_allreduce(const rpc_msg_comm_allreduce_req & request);
    bool comm_free(const rpc_msg_comm_free_req & request);
    bool init_tensor(const rpc_msg_init_tensor_req & request);
    bool get_alloc_size(const rpc_msg_get_alloc_size_req & request, rpc_msg_get_alloc_size_rsp & response);
    bool supports_op(const std::vector<uint8_t> & input, std::vector<uint8_t> & response);
    bool get_device_memory(const rpc_msg_get_device_memory_req & request, rpc_msg_get_device_memory_rsp & response);

    struct stored_graph {
        std::vector<uint8_t>   buffer;
        ggml_cgraph          * graph;
    };

private:
    // empty context for the tensors of one request, valid until the next call
    ggml_context * request_ctx() {
        ggml_reset(req_ctx.get());
        return req_ctx.get();
    }
    // nullptr if the buffer was not allocated by this server
    ggml_backend_buffer_t find_buffer(uint64_t remote_ptr) const {
        ggml_backend_buffer_t buffer = reinterpret_cast<ggml_backend_buffer_t>(remote_ptr);
        return buffers.find(buffer) != buffers.end() ? buffer : nullptr;
    }
    void sync_all_backends();
    void comm_free_device(uint32_t dev_id);
    static bool comm_allreduce_pairwise(void * comm_ctx_v, ggml_tensor ** tensors);
    static bool comm_bootstrap_exchange(void * user_data, const void * send_buf, void * recv_buf, size_t size);
    bool get_cached_file(uint64_t hash, std::vector<uint8_t> & data);
    ggml_tensor * deserialize_tensor(struct ggml_context * ctx, const rpc_tensor * tensor);
    bool deserialize_tensors(struct ggml_context * ctx, const rpc_tensor * tensors, uint32_t n_tensors,
                             std::vector<ggml_tensor *> & created, std::unordered_map<uint64_t, uint32_t> & tensor_idx);


    // Per-device state for one communicator.
    struct comm_state {
        // Sockets to the other servers. Rank 0 holds one per peer in rank order, so peers[i] is
        // rank i + 1. Every other rank holds one to rank 0. The pairwise path reduces over peers[0].
        std::vector<socket_ptr> peers;
        uint32_t                rank = 0;
        uint32_t                world = 0;
        ggml_backend_t          pairwise_backend = nullptr;
        ggml_backend_buffer_ptr scratch;
        size_t                  scratch_size = 0;
        std::vector<uint8_t>    send_buf;
        std::vector<uint8_t>    recv_buf;

        // The backend's communicator. Null on the pairwise path, which has none.
        void *                              backend_comm_ctx = nullptr;

        // The chosen reduction, set once a path is agreed. Receives backend_comm_ctx, or
        // comm_state on the pairwise path. A communicator covers one device, so the caller
        // passes a one-element tensor array.
        ggml_backend_comm_allreduce_tensor_t allreduce_fn    = nullptr;
    };

    std::vector<ggml_backend_t> backends;
    const char * cache_dir;
    // canonical allow-listed directory for SET_TENSOR_FILE; empty = feature disabled
    fs::path model_dir;
    // files that passed FILE_IDENTITY, keyed by the canonical path, kept open for the connection;
    // SET_TENSOR_FILE only reads from these, through the same stream the identity was computed on
    std::unordered_map<std::string, std::unique_ptr<std::ifstream>> tensor_files;
    // bytes loaded by SET_TENSOR_FILE since the last "file_load done" line (file_load_log)
    struct file_load_stats {
        uint64_t bytes        = 0;
        uint64_t tensors      = 0;
        uint64_t bytes_logged = 0;
        // GGML_RPC_FILE_LOAD_DIGEST=1: sum of the per-request digests of the bytes handed to the backend
        uint64_t digest       = 0;
        // sums of the totals announced with extended FILE_IDENTITY requests that passed; logged only if has_total
        bool     has_total     = false;
        uint64_t total_bytes   = 0;
        uint64_t total_tensors = 0;
        std::chrono::steady_clock::time_point t_start;
        std::chrono::steady_clock::time_point t_logged;
    } file_load;
    // GGML_RPC_FILE_LOAD_DIGEST=1 in the server environment: "[file_load] done" gets a digest= field
    bool file_load_digest = false;
    std::unordered_set<ggml_backend_buffer_t> buffers;
    // computed graphs cached per backend, keyed by uid
    std::vector<std::unordered_map<uint64_t, stored_graph>> stored_graphs;
    std::vector<comm_state> comm_states;
    // SET_TENSOR data is received in chunks through this buffer
    std::vector<uint8_t> set_tensor_buf;
    // scratch of the f16 commands
    std::vector<ggml_fp16_t> f16_half;
    std::vector<float>       f16_full;
    // SET_TENSOR_DELTA: last payload per (buffer, device address, size), see rpc_set_tensor_delta
    std::map<std::tuple<ggml_backend_buffer_t, uint64_t, uint64_t>, std::vector<uint8_t>> delta_regions;
    size_t delta_bytes = 0;
    ggml_context_ptr req_ctx;
};

void rpc_server::hello(rpc_msg_hello_rsp & response) {
    response.major = RPC_PROTO_MAJOR_VERSION;
    response.minor = RPC_PROTO_MINOR_VERSION;
    response.patch = RPC_PROTO_PATCH_VERSION;
    response.flags = cache_dir ? RPC_DISPATCHER_FLAGS_SEND_TENSOR_HASH : 0;
    if (!model_dir.empty()) {
        response.flags |= RPC_DISPATCHER_FLAGS_SET_TENSOR_FILE | RPC_DISPATCHER_FLAGS_FILE_LOAD_TOTALS;
    }
    response.flags |= RPC_DISPATCHER_FLAGS_SET_TENSOR_DELTA;
    if (rpc_f16_enabled()) {
        response.flags |= RPC_DISPATCHER_FLAGS_TENSOR_F16;
    }
    LOG_DBG("[%s] version: %d.%d.%d\n", __func__, response.major, response.minor, response.patch);
}

bool rpc_server::get_alloc_size(const rpc_msg_get_alloc_size_req & request, rpc_msg_get_alloc_size_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    ggml_backend_buffer_type_t buft;
    ggml_context * ctx = request_ctx();

    ggml_tensor * tensor = deserialize_tensor(ctx, &request.tensor);
    if (tensor == nullptr) {
        LOG_ERROR("Null tensor pointer passed to server get_alloc_size function.\n");
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (request.srcs[i].id != 0) {
            tensor->src[i] = deserialize_tensor(ctx, &request.srcs[i]);
            if (tensor->src[i] == nullptr) {
                return false;
            }
        }
    }

    LOG_DBG2("[%s] device: %u, tensor: %s, buffer: %p, data: %p\n", __func__, dev_id, rpc_log_format_tensor(tensor).c_str(),
             (void*)tensor->buffer, tensor->data);
    if (tensor->buffer == nullptr) {
        //No buffer allocated.
        buft = ggml_backend_get_default_buffer_type(backends[dev_id]);
    } else {
        buft = tensor->buffer->buft;
    }

    response.alloc_size = ggml_backend_buft_get_alloc_size(buft, tensor);

    return true;
}

// Rebuilds the tensors of a request into `created`, in request order. They must be in topological order (see
// add_tensor): a source sent after its user is rejected; a tensor may be its own source (ggml_cast).
// `tensor_idx` receives the index in `created` by tensor id. Returns false on a malformed request.
bool rpc_server::deserialize_tensors(struct ggml_context * ctx, const rpc_tensor * tensors, uint32_t n_tensors,
                                     std::vector<ggml_tensor *> & created, std::unordered_map<uint64_t, uint32_t> & tensor_idx) {
    tensor_idx.reserve(n_tensors);
    created.assign(n_tensors, nullptr);
    auto lookup = [&](uint64_t id, ggml_tensor ** out) {
        if (id == 0) {
            *out = nullptr;
            return true;
        }
        auto it = tensor_idx.find(id);
        if (it == tensor_idx.end()) {
            return false;
        }
        *out = created[it->second];
        return true;
    };
    for (uint32_t i = 0; i < n_tensors; i++) {
        const rpc_tensor & wire = tensors[i];
        ggml_tensor * result = deserialize_tensor(ctx, &wire);
        if (result == nullptr) {
            return false;
        }
        if (result->buffer == nullptr && result->data != nullptr) {
            LOG_ERROR("[%s] tensor %u (id=%" PRIu64 ") has a data pointer but no buffer\n", __func__, i, wire.id);
            return false;
        }
        if (wire.id == 0 || !tensor_idx.emplace(wire.id, i).second) {
            LOG_ERROR("[%s] tensor %u has a zero or duplicate id %" PRIu64 "\n", __func__, i, wire.id);
            return false;
        }
        created[i] = result;
        bool found = lookup(wire.view_src, &result->view_src);
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            found = found && lookup(wire.src[s], &result->src[s]);
        }
        if (!found) {
            LOG_ERROR("[%s] tensor %u (id=%" PRIu64 ") references a tensor that was not sent before it\n", __func__, i, wire.id);
            return false;
        }
        result->view_offs = wire.view_offs;
        if (!rpc_check_view(result)) {
            LOG_ERROR("[%s] view %u (id=%" PRIu64 ", view_offs=%" PRIu64 ") out of view_src bounds\n", __func__, i, wire.id, wire.view_offs);
            return false;
        }
    }
    return true;
}

bool rpc_server::supports_op(const std::vector<uint8_t> & input, std::vector<uint8_t> & response) {
    // the request has the same format as GRAPH_COMPUTE, see serialize_graph
    rpc_reader reader(input);
    rpc_msg_graph_compute_req request;
    const uint8_t * node_ids;
    uint32_t        n_tensors;
    const uint8_t * tensor_data;
    if (!reader.read(request) || !reader.read_bytes(node_ids, request.n_nodes, sizeof(uint64_t)) ||
        !reader.read(n_tensors) || !reader.read_bytes(tensor_data, n_tensors, sizeof(rpc_tensor)) || !reader.empty()) {
        LOG_ERROR("[%s] malformed request\n", __func__);
        return false;
    }
    const uint32_t device  = request.device;
    const uint32_t n_nodes = request.n_nodes;
    if (device >= backends.size()) {
        return false;
    }
    const rpc_tensor * tensors = (const rpc_tensor *) tensor_data;
    ggml_backend_dev_t dev = ggml_backend_get_device(backends[device]);

    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead()*((size_t)n_tensors + 1),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    if (ctx_ptr == nullptr) {
        LOG_ERROR("[%s] failed to allocate context for %u tensors\n", __func__, n_tensors);
        return false;
    }
    ggml_context * ctx = ctx_ptr.get();

    std::vector<ggml_tensor *> created;
    std::unordered_map<uint64_t, uint32_t> tensor_idx;
    if (!deserialize_tensors(ctx, tensors, n_tensors, created, tensor_idx)) {
        return false;
    }

    LOG_DBG2("[%s] device: %u, n_nodes: %u, n_tensors: %u\n", __func__, device, n_nodes, n_tensors);
    response.assign(n_nodes, 0);
    for (uint32_t i = 0; i < n_nodes; i++) {
        uint64_t id;
        memcpy(&id, node_ids + (size_t)i*sizeof(id), sizeof(id));
        auto it = tensor_idx.find(id);
        if (it == tensor_idx.end()) {
            LOG_ERROR("[%s] node %u (id=%" PRIu64 ") is not in the tensor list\n", __func__, i, id);
            return false;
        }
        response[i] = ggml_backend_dev_supports_op(dev, created[it->second]);
    }
    return true;
}

bool rpc_server::alloc_buffer(const rpc_msg_alloc_buffer_req & request, rpc_msg_alloc_buffer_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backends[dev_id]);
#ifdef GGML_RPC_TEST_HOOKS
    // test hook (cmake -DGGML_RPC_TEST_HOOKS=ON only): GGML_RPC_TEST_ALLOC_FAIL_AFTER=<n> refuses every allocation after the first n
    static const char * test_fail_after = getenv("GGML_RPC_TEST_ALLOC_FAIL_AFTER");
    static std::atomic<int> test_n_alloc{0};
    const bool test_fail = test_fail_after != nullptr && ++test_n_alloc > atoi(test_fail_after);
#else
    const bool test_fail = false;
#endif
    ggml_backend_buffer_t buffer = test_fail ? nullptr : ggml_backend_buft_alloc_buffer(buft, request.size);
    response.remote_ptr = 0;
    response.remote_size = 0;
    if (buffer != nullptr) {
        response.remote_ptr = reinterpret_cast<uint64_t>(buffer);
        response.remote_size = buffer->size;
        LOG_DBG("[%s] device: %u, size: %s -> remote_ptr: 0x%" PRIx64 ", remote_size: %s\n",
                __func__, dev_id, rpc_log_format_size(request.size).c_str(), response.remote_ptr,
                rpc_log_format_size(response.remote_size).c_str());
        buffers.insert(buffer);
    } else {
        LOG_WARN("[%s] device: %u, size: %s -> failed\n", __func__, dev_id, rpc_log_format_size(request.size).c_str());
    }
    return true;
}

bool rpc_server::get_alignment(const rpc_msg_get_alignment_req & request, rpc_msg_get_alignment_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backends[dev_id]);
    size_t alignment = ggml_backend_buft_get_alignment(buft);
    LOG_DBG2("[%s] device: %u, alignment: %s\n", __func__, dev_id, rpc_log_format_size(alignment).c_str());
    response.alignment = alignment;
    return true;
}

bool rpc_server::get_max_size(const rpc_msg_get_max_size_req & request, rpc_msg_get_max_size_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backends[dev_id]);
    size_t max_size = ggml_backend_buft_get_max_size(buft);
    LOG_DBG2("[%s] device: %u, max_size: %s\n", __func__, dev_id, rpc_log_format_size(max_size).c_str());
    response.max_size = max_size;
    return true;
}

bool rpc_server::buffer_get_base(const rpc_msg_buffer_get_base_req & request, rpc_msg_buffer_get_base_rsp & response) {
    LOG_DBG2("[%s] remote_ptr: 0x%" PRIx64 "\n", __func__, request.remote_ptr);
    ggml_backend_buffer_t buffer = find_buffer(request.remote_ptr);
    if (buffer == nullptr) {
        LOG_ERROR("[%s] buffer not found\n", __func__);
        return false;
    }
    void * base = ggml_backend_buffer_get_base(buffer);
    response.base_ptr = reinterpret_cast<uint64_t>(base);
    return true;
}

bool rpc_server::free_buffer(const rpc_msg_free_buffer_req & request) {
    sync_all_backends();
    LOG_DBG2("[%s] remote_ptr: 0x%" PRIx64 "\n", __func__, request.remote_ptr);
    ggml_backend_buffer_t buffer = find_buffer(request.remote_ptr);
    if (buffer == nullptr) {
        LOG_ERROR("[%s] buffer not found\n", __func__);
        return false;
    }
    // Discard all cached graphs to avoid use-after-free in graph_recompute,
    // since their nodes may hold pointers to the buffer being freed. The client
    // will have to re-serialize its graphs from now on.
    for (auto & sgs : stored_graphs) {
        for (auto & sg : sgs) {
            sg.second.graph = nullptr;
        }
    }
    for (auto it = delta_regions.begin(); it != delta_regions.end(); ) {
        if (std::get<0>(it->first) == buffer) {
            delta_bytes -= it->second.size();
            it = delta_regions.erase(it);
        } else {
            ++it;
        }
    }
    ggml_backend_buffer_free(buffer);
    buffers.erase(buffer);
    return true;
}

bool rpc_server::buffer_clear(const rpc_msg_buffer_clear_req & request) {
    sync_all_backends();
    LOG_DBG2("[%s] remote_ptr: 0x%" PRIx64 ", value: %u\n", __func__, request.remote_ptr, request.value);
    ggml_backend_buffer_t buffer = find_buffer(request.remote_ptr);
    if (buffer == nullptr) {
        LOG_ERROR("[%s] buffer not found\n", __func__);
        return false;
    }
    ggml_backend_buffer_clear(buffer, request.value);
    return true;
}

bool rpc_server::memset_tensor(const rpc_msg_memset_tensor_req & request) {
    sync_all_backends();
    ggml_tensor * tensor = deserialize_tensor(request_ctx(), &request.tensor);
    if (!rpc_check_region(__func__, tensor, request.offset, request.size)) {
        return false;
    }

    LOG_DBG2("[%s] tensor: %s, buffer: %p, data: %p, offset: %" PRIu64 ", size: %s, value: %u\n",
            __func__, rpc_log_format_tensor(tensor).c_str(), (void *) tensor->buffer, tensor->data, request.offset,
            rpc_log_format_size(request.size).c_str(), request.value);
    ggml_backend_tensor_memset(tensor, request.value, request.offset, request.size);
    return true;
}

// rejects the values that ggml_new_tensor or the backends would assert on
ggml_tensor * rpc_server::deserialize_tensor(struct ggml_context * ctx, const rpc_tensor * tensor) {
    if (tensor->type >= GGML_TYPE_COUNT || ggml_blck_size((ggml_type) tensor->type) == 0) {
        LOG_ERROR("[%s] invalid tensor type: %u\n", __func__, tensor->type);
        return nullptr;
    }
    const ggml_type type = (ggml_type) tensor->type;
    if (tensor->op >= GGML_OP_COUNT) {
        LOG_ERROR("[%s] invalid tensor op: %u\n", __func__, tensor->op);
        return nullptr;
    }
    if (tensor->ne[0] % ggml_blck_size(type) != 0) {
        LOG_ERROR("[%s] ne[0] = %u is not a multiple of the %s block size\n", __func__, tensor->ne[0], ggml_type_name(type));
        return nullptr;
    }
    // same element count check as ggml_new_tensor
    uint64_t nelements = tensor->ne[0];
    for (int i = 1; i < GGML_MAX_DIMS; i++) {
        if (tensor->ne[i] > 1) {
            if ((uint64_t) INT64_MAX / tensor->ne[i] <= nelements) {
                LOG_ERROR("[%s] element count overflows int64_t\n", __func__);
                return nullptr;
            }
            nelements *= tensor->ne[i];
        }
    }
    uint64_t nbytes;
    if (!rpc_tensor_nbytes(*tensor, nbytes)) {
        LOG_ERROR("[%s] tensor size overflows\n", __func__);
        return nullptr;
    }

    ggml_backend_buffer_t buffer = find_buffer(tensor->buffer);
    if (buffer && nbytes > 0 && !rpc_in_buffer(buffer, tensor->data, nbytes)) {
        LOG_ERROR("[%s] tensor '%.*s' (op %s, type %s) data 0x%" PRIx64 " with size %" PRIu64 " out of buffer bounds "
                  "(base %p, size %zu)\n", __func__, (int) sizeof(tensor->name), tensor->name, ggml_op_name((ggml_op) tensor->op),
                  ggml_type_name(type), tensor->data, nbytes, ggml_backend_buffer_get_base(buffer), ggml_backend_buffer_get_size(buffer));
        return nullptr;
    }

    ggml_tensor * result = ggml_new_tensor_4d(ctx, type, tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3]);
    for (uint32_t i = 0; i < GGML_MAX_DIMS; i++) {
        result->nb[i] = tensor->nb[i];
    }
    result->buffer = buffer;
    result->op = (ggml_op) tensor->op;
    for (uint32_t i = 0; i < GGML_MAX_OP_PARAMS / sizeof(int32_t); i++) {
        result->op_params[i] = tensor->op_params[i];
    }
    result->flags = tensor->flags;
    result->data = reinterpret_cast<void *>(tensor->data);
    ggml_set_name(result, tensor->name);
    return result;
}


bool rpc_server::set_tensor(socket_ptr sock, uint64_t input_size) {
    sync_all_backends();
    // | rpc_msg_set_tensor_req | data (size bytes) |
    rpc_msg_set_tensor_req request;
    if (input_size < sizeof(request) || !sock->recv_data(&request, sizeof(request))) {
        return false;
    }
    const uint8_t  cache_flag = request.cache_flag;
    const uint64_t offset     = request.offset;
    const size_t   size       = input_size - sizeof(request);

    ggml_tensor * tensor = deserialize_tensor(request_ctx(), &request.tensor);
    if (!rpc_check_region(__func__, tensor, offset, size)) {
        return false;
    }
    LOG_DBG2("[%s] tensor: %s, buffer: %p, data: %p, offset: %" PRIu64 ", size: %s\n",
            __func__, rpc_log_format_tensor(tensor).c_str(), (void*)tensor->buffer, tensor->data, offset,
            rpc_log_format_size(size).c_str());

    if (cache_dir && cache_flag) {
        // the whole data is needed to compute the hash
        std::vector<uint8_t> data(size);
        if (!sock->recv_data(data.data(), size)) {
            return false;
        }
        uint64_t hash = fnv_hash(data.data(), size);
        char hash_str[17];
        snprintf(hash_str, sizeof(hash_str), "%016" PRIx64, hash);
        // save to cache_dir/hash_str
        fs::path cache_file = fs::path(cache_dir) / hash_str;
        std::ofstream ofs(cache_file, std::ios::binary);
        ofs.write((const char *)data.data(), size);
        LOG_INFO("[%s] saved to '%s'\n", __func__, cache_file.string().c_str());
        ggml_backend_tensor_set(tensor, data.data(), offset, size);
        return true;
    }

    // a buffer of the tensor size would be allocated and page faulted for every tensor, which is slow
    const size_t chunk_size = 16*1024*1024;
    if (set_tensor_buf.size() < std::min(size, chunk_size)) {
        set_tensor_buf.resize(std::min(size, chunk_size));
    }
    for (size_t done = 0; done < size; ) {
        const size_t n = std::min(size - done, chunk_size);
        if (!sock->recv_data(set_tensor_buf.data(), n)) {
            return false;
        }
        ggml_backend_tensor_set(tensor, set_tensor_buf.data(), offset + done, n);
        done += n;
    }
    return true;
}

bool rpc_server::set_tensor_2d(const std::vector<uint8_t> & input) {
    sync_all_backends();
    // | rpc_msg_tensor_2d_req | data (size * n_copies bytes) |
    rpc_reader reader(input);
    rpc_msg_tensor_2d_req request;
    if (!reader.read(request)) {
        return false;
    }

    ggml_tensor * tensor = deserialize_tensor(request_ctx(), &request.tensor);
    if (!rpc_check_region(__func__, tensor, request.offset, request.size, request.n_copies, request.stride)) {
        return false;
    }
    const uint8_t * data;
    if (!reader.read_bytes(data, request.n_copies, request.size) || !reader.empty()) {
        LOG_ERROR("[%s] data size does not match size * n_copies\n", __func__);
        return false;
    }
    LOG_DBG2("[%s] tensor: %s, buffer: %p, data: %p, offset: %" PRIu64 ", size: %s, n_copies: %" PRIu64 ", stride: %" PRIu64 "\n",
            __func__, rpc_log_format_tensor(tensor).c_str(), (void*)tensor->buffer, tensor->data, request.offset,
            rpc_log_format_size(request.size).c_str(), request.n_copies, request.stride);

    ggml_backend_tensor_set_2d(tensor, data, request.offset, request.size, request.n_copies, request.stride, request.size);
    return true;
}

bool rpc_server::set_tensor_delta(const std::vector<uint8_t> & input) {
    sync_all_backends();
    // | rpc_msg_set_tensor_delta_req | n_runs * rpc_delta_run | payload |
    rpc_reader reader(input);
    rpc_msg_set_tensor_delta_req request;
    if (!reader.read(request) || request.mode > RPC_DELTA_BASE_DROP) {
        return false;
    }
    ggml_tensor * tensor = deserialize_tensor(request_ctx(), &request.tensor);
    if (!rpc_check_region(__func__, tensor, request.offset, request.size)) {
        return false;
    }
    // the host keeps to the same bounds, so a request over them is a host bug or a hostile client
    if (request.size > RPC_DELTA_MAX_SIZE) {
        LOG_ERROR("[%s] region of %" PRIu64 " bytes, over the %zu byte limit\n", __func__, request.size, RPC_DELTA_MAX_SIZE);
        return false;
    }
    if (request.mode == RPC_DELTA_BASE_DROP) {
        delta_regions.clear();
        delta_bytes = 0;
    }
    const auto key = std::make_tuple(tensor->buffer, (uint64_t) (uintptr_t) tensor->data + request.offset, request.size);
    auto it = delta_regions.find(key);
    if (it == delta_regions.end()) {
        if (request.mode == RPC_DELTA_PATCH) {
            LOG_ERROR("[%s] patch for a region the server does not hold\n", __func__);
            return false;
        }
        if (delta_bytes + request.size > RPC_DELTA_MAX_BYTES) {
            LOG_ERROR("[%s] regions would hold %zu bytes, over the %zu byte limit\n", __func__,
                      delta_bytes + (size_t) request.size, RPC_DELTA_MAX_BYTES);
            return false;
        }
        it = delta_regions.emplace(key, std::vector<uint8_t>(request.size)).first;
        delta_bytes += request.size;
    }
    std::vector<uint8_t> & region = it->second;

    if (request.mode == RPC_DELTA_PATCH) {
        const uint8_t * runs_p;
        if (!reader.read_bytes(runs_p, request.n_runs, sizeof(rpc_delta_run))) {
            return false;
        }
        for (uint32_t i = 0; i < request.n_runs; ++i) {
            rpc_delta_run r;
            memcpy(&r, runs_p + (size_t) i*sizeof(r), sizeof(r));
            const uint8_t * bytes;
            if (r.offset > request.size || r.size > request.size - r.offset || !reader.read_bytes(bytes, r.size)) {
                LOG_ERROR("[%s] invalid run\n", __func__);
                return false;
            }
            memcpy(region.data() + r.offset, bytes, r.size);
        }
    } else {
        const uint8_t * bytes;
        if (request.n_runs != 0 || !reader.read_bytes(bytes, request.size)) {
            return false;
        }
        memcpy(region.data(), bytes, request.size);
    }
    if (!reader.empty()) {
        LOG_ERROR("[%s] trailing bytes\n", __func__);
        return false;
    }
    LOG_DBG2("[%s] tensor: %s, size: %s, mode: %u, runs: %u\n", __func__, rpc_log_format_tensor(tensor).c_str(),
             rpc_log_format_size(request.size).c_str(), request.mode, request.n_runs);
    // the whole region every time: the device memory may have held other tensors since the last write
    ggml_backend_tensor_set(tensor, region.data(), request.offset, request.size);
    return true;
}

bool rpc_server::get_cached_file(uint64_t hash, std::vector<uint8_t> & data) {
    if (!cache_dir) {
        return false;
    }
    char hash_str[17];
    snprintf(hash_str, sizeof(hash_str), "%016" PRIx64, hash);
    fs::path cache_file = fs::path(cache_dir) / hash_str;
    std::error_code ec;
    if (!fs::exists(cache_file, ec)) {
        return false;
    }
    std::ifstream ifs(cache_file, std::ios::binary);
    ifs.seekg(0, std::ios::end);
    size_t size = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    data.resize(size);
    ifs.read((char *)data.data(), size);
    return true;
}

bool rpc_server::set_tensor_hash(const rpc_msg_set_tensor_hash_req & request, rpc_msg_set_tensor_hash_rsp & response)
{
    sync_all_backends();
    ggml_tensor * tensor = deserialize_tensor(request_ctx(), &request.tensor);
    if (!rpc_check_region(__func__, tensor, request.offset, 0)) {
        return false;
    }

    std::vector<uint8_t> cached_file;
    if (!get_cached_file(request.hash, cached_file)) {
        LOG_DBG2("[%s] tensor: %s, offset: %" PRIu64 ", hash: 0x%" PRIx64 ", cache miss\n",
                __func__, rpc_log_format_tensor(tensor).c_str(), request.offset, request.hash);
        response.result = 0;
        return true;
    }
    size_t size = cached_file.size();
    LOG_DBG2("[%s] tensor: %s, buffer: %p, data: %p, offset: %" PRIu64 ", size: %s, hash: 0x%" PRIx64 ", cache hit\n",
            __func__, rpc_log_format_tensor(tensor).c_str(), (void*)tensor->buffer, tensor->data, request.offset,
            rpc_log_format_size(size).c_str(), request.hash);

    if (!rpc_check_region(__func__, tensor, request.offset, size)) {
        return false;
    }
    ggml_backend_tensor_set(tensor, cached_file.data(), request.offset, size);
    response.result = 1;
    return true;
}

// true if `p` (canonical) is `dir` (canonical) or below it, compared component by component
static bool rpc_path_is_within(const fs::path & dir, const fs::path & p) {
    auto it_d = dir.begin();
    auto it_p = p.begin();
    for (; it_d != dir.end(); ++it_d, ++it_p) {
        if (it_d->empty()) {
            continue; // trailing separator
        }
        if (it_p == p.end() || *it_d != *it_p) {
            return false;
        }
    }
    return true;
}

// Resolve a client-supplied path to a canonical regular file inside model_dir. The path only names the file,
// it is never opened as given: its trailing components are looked up below model_dir, longest first
// (/a/b/x.gguf -> DIR/a/b/x.gguf, DIR/b/x.gguf, DIR/x.gguf), which covers a client that mounts the same export
// somewhere else. A path that is empty, contains a NUL byte or an empty, "." or ".." component is refused as a
// whole. Symlinks are resolved before the containment check, so a link pointing outside model_dir is refused.
static bool rpc_resolve_model_file(const fs::path & model_dir, const std::string & req, fs::path & out) {
    if (req.empty() || req.find('\0') != std::string::npos) {
        return false;
    }
    std::vector<fs::path> parts;
    for (const auto & part : fs::path(req).relative_path()) {
        if (part.empty() || part == "." || part == "..") {
            return false;
        }
        parts.push_back(part);
    }
    for (size_t first = 0; first < parts.size(); first++) {
        fs::path cand = model_dir;
        for (size_t i = first; i < parts.size(); i++) {
            cand /= parts[i];
        }
        std::error_code ec;
        fs::path c = fs::canonical(cand, ec);
        if (ec || !rpc_path_is_within(model_dir, c) || !fs::is_regular_file(c, ec) || ec) {
            continue;
        }
        out = c;
        return true;
    }
    return false;
}

// FILE_IDENTITY / SET_TENSOR_FILE request: header T followed by path_len bytes of path; false if malformed
template <typename T>
static bool rpc_parse_path_msg(const std::vector<uint8_t> & input, T & request, std::string & path) {
    if (input.size() < sizeof(T)) {
        return false;
    }
    memcpy(&request, input.data(), sizeof(T));
    if (request.path_len > 4096 || input.size() != sizeof(T) + request.path_len) {
        return false;
    }
    path.assign((const char *) input.data() + sizeof(T), request.path_len);
    return true;
}

bool rpc_server::file_identity(const std::vector<uint8_t> & input, rpc_msg_file_identity_rsp_ext & response, size_t & response_size) {
    // malformed messages close the connection (return false), refusals only answer result = 0
    response = {};
    response.reason = RPC_FILE_IDENTITY_REFUSED;
    response_size = sizeof(rpc_msg_file_identity_rsp);
    rpc_msg_file_identity_req request;
    std::string req_path;
    // plain form: header + path; extended form: header + path + rpc_msg_file_identity_ext (told apart by the length)
    rpc_msg_file_identity_ext totals = {};
    if (input.size() < sizeof(request)) {
        return false;
    }
    memcpy(&request, input.data(), sizeof(request));
    const bool has_totals = request.path_len <= 4096 && input.size() == sizeof(request) + request.path_len + sizeof(totals);
    if (has_totals) {
        memcpy(&totals, input.data() + sizeof(request) + request.path_len, sizeof(totals));
    }
    const std::vector<uint8_t> plain(input.begin(), input.end() - (has_totals ? sizeof(totals) : 0));
    if (!rpc_parse_path_msg(plain, request, req_path)) {
        return false;
    }
    if (has_totals) {
        response_size = sizeof(rpc_msg_file_identity_rsp_ext);
    }
    if (model_dir.empty()) {
        LOG_ERROR("[%s] refused '%s': rpc-server was started without --model-dir\n", __func__, rpc_log_safe(req_path).c_str());
        return true;
    }
    fs::path file_path;
    if (!rpc_resolve_model_file(model_dir, req_path, file_path)) {
        LOG_ERROR("[%s] refused '%s': not an existing regular file inside --model-dir '%s'\n",
                  __func__, rpc_log_safe(req_path).c_str(), model_dir.string().c_str());
        return true;
    }
    const std::string key = file_path.string();
    std::error_code ec;
    const uint64_t file_size = fs::file_size(file_path, ec);
    if (ec || file_size != request.file_size) {
        LOG_ERROR("[%s] refused '%s': local file size %" PRIu64 " != client file size %" PRIu64 " (different file?)\n",
                  __func__, key.c_str(), ec ? 0 : file_size, (uint64_t) request.file_size);
        if (!ec) {
            response.reason = RPC_FILE_IDENTITY_SIZE_MISMATCH;
        }
        return true;
    }
    auto ifs = std::make_unique<std::ifstream>(file_path, std::ios::binary);
    uint64_t digest = 0;
    if (!ifs->is_open() || !rpc_file_digest(*ifs, file_size, request.head_size, digest)) {
        LOG_ERROR("[%s] refused '%s': read failed or bad head size %" PRIu64 "\n", __func__, key.c_str(), (uint64_t) request.head_size);
        return true;
    }
    response.digest = digest;
    if (digest != request.digest) {
        LOG_ERROR("[%s] refused '%s': same size but different content (digest %016" PRIx64 " here, %016" PRIx64 " on the client)\n",
                  __func__, key.c_str(), digest, (uint64_t) request.digest);
        response.reason = RPC_FILE_IDENTITY_DIGEST_MISMATCH;
        tensor_files.erase(key);
        return true;
    }
    if (has_totals) {
        LOG_INFO("[%s] loading tensor data from local file '%s' (client path '%s', digest %016" PRIx64 "), client announced "
                 "%" PRIu64 " tensors, %" PRIu64 " bytes\n", __func__, key.c_str(), rpc_log_safe(req_path).c_str(), digest,
                 (uint64_t) totals.n_tensors, (uint64_t) totals.n_bytes);
        file_load.has_total      = true;
        file_load.total_bytes   += totals.n_bytes;
        file_load.total_tensors += totals.n_tensors;
    } else {
        LOG_INFO("[%s] loading tensor data from local file '%s' (client path '%s', digest %016" PRIx64 ")\n",
                 __func__, key.c_str(), rpc_log_safe(req_path).c_str(), digest);
    }
    tensor_files[key] = std::move(ifs);
    response.result = 1;
    response.reason = RPC_FILE_IDENTITY_OK;
    return true;
}

// "[file_load] progress|done bytes=N [total=M] tensors=N [tensors_total=K] elapsed_ms=N" lines for log scrapers:
// progress at most every 64 MiB or 250 ms while SET_TENSOR_FILE reads, done on the first graph computation after
// loading or when the client disconnects. The total fields are the sums the client announced in extended
// FILE_IDENTITY requests; they are left out when nothing was announced (older clients).
void rpc_server::file_load_log(bool done) {
    if (file_load.bytes == 0) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    if (!done && file_load.bytes - file_load.bytes_logged < 64*1024*1024 && now - file_load.t_logged < std::chrono::milliseconds(250)) {
        return;
    }
    const long long elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - file_load.t_start).count();
    char digest_field[40] = "";
    if (done && file_load_digest) {
        snprintf(digest_field, sizeof(digest_field), " digest=%016" PRIx64, file_load.digest);
    }
    if (file_load.has_total) {
        LOG_INFO("[file_load] %s bytes=%" PRIu64 " total=%" PRIu64 " tensors=%" PRIu64 " tensors_total=%" PRIu64 " elapsed_ms=%lld%s\n",
                 done ? "done" : "progress", file_load.bytes, file_load.total_bytes, file_load.tensors, file_load.total_tensors, elapsed_ms, digest_field);
    } else {
        LOG_INFO("[file_load] %s bytes=%" PRIu64 " tensors=%" PRIu64 " elapsed_ms=%lld%s\n",
                 done ? "done" : "progress", file_load.bytes, file_load.tensors, elapsed_ms, digest_field);
    }
    if (done) {
        file_load = file_load_stats();
    } else {
        file_load.bytes_logged = file_load.bytes;
        file_load.t_logged     = now;
    }
}

bool rpc_server::set_tensor_file(const std::vector<uint8_t> & input, rpc_msg_set_tensor_file_rsp & response) {
    // malformed messages close the connection (return false), refusals only answer result = 0
    response.result = 0;
    rpc_msg_set_tensor_file_req request;
    std::string req_path;
    if (!rpc_parse_path_msg(input, request, req_path)) {
        return false;
    }

    if (model_dir.empty()) {
        LOG_ERROR("[%s] refused '%s': rpc-server was started without --model-dir\n", __func__, rpc_log_safe(req_path).c_str());
        return true;
    }

    sync_all_backends();
    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    ggml_tensor * tensor = deserialize_tensor(ctx, &request.tensor);
    if (tensor == nullptr || tensor->buffer == nullptr) {
        LOG_ERROR("[%s] error deserializing tensor\n", __func__);
        return false;
    }

    // sanitize the destination region, same rule as set_tensor
    {
        const uint64_t p0 = (uint64_t) ggml_backend_buffer_get_base(tensor->buffer);
        const uint64_t p1 = p0 + ggml_backend_buffer_get_size(tensor->buffer);
        const uint64_t d  = request.tensor.data;
        if (request.offset > UINT64_MAX - d || d + request.offset < p0 || d + request.offset >= p1 ||
            request.size > p1 - d - request.offset) {
            LOG_ERROR("[%s] tensor data region (data=0x%" PRIx64 ", offset=%" PRIu64 ", size=%" PRIu64 ") out of buffer bounds [0x%" PRIx64 ", 0x%" PRIx64 ")\n",
                      __func__, d, request.offset, request.size, p0, p1);
            return false;
        }
    }

    fs::path file_path;
    if (!rpc_resolve_model_file(model_dir, req_path, file_path)) {
        LOG_ERROR("[%s] refused '%s': not an existing regular file inside --model-dir '%s'\n",
                  __func__, rpc_log_safe(req_path).c_str(), model_dir.string().c_str());
        return true;
    }
    std::error_code ec;
    const uint64_t file_size = fs::file_size(file_path, ec);
    if (ec || file_size != request.file_size) {
        LOG_ERROR("[%s] refused '%s': local file size %" PRIu64 " != client file size %" PRIu64 " (different file?)\n",
                  __func__, file_path.string().c_str(), ec ? 0 : file_size, request.file_size);
        return true;
    }
    if (request.file_offset > file_size || request.size > file_size - request.file_offset) {
        LOG_ERROR("[%s] refused '%s': range [%" PRIu64 ", +%" PRIu64 ") beyond end of file (%" PRIu64 ")\n",
                  __func__, file_path.string().c_str(), request.file_offset, request.size, file_size);
        return true;
    }

    const std::string key = file_path.string();
    auto it = tensor_files.find(key);
    if (it == tensor_files.end()) {
        LOG_ERROR("[%s] refused '%s': not verified with FILE_IDENTITY on this connection\n", __func__, key.c_str());
        return true;
    }
    std::ifstream & ifs = *it->second;

    LOG_DBG2("[%s] tensor: %s, offset: %" PRIu64 ", size: %s, file: %s @ %" PRIu64 "\n", __func__,
             rpc_log_format_tensor(tensor).c_str(), request.offset, rpc_log_format_size(request.size).c_str(),
             key.c_str(), request.file_offset);

    if (file_load.bytes == 0) {
        file_load.t_start = file_load.t_logged = std::chrono::steady_clock::now();
    }
    const bool is_host = ggml_backend_buffer_is_host(tensor->buffer);
    const size_t chunk_size = 16*1024*1024;
    if (!is_host && set_tensor_buf.size() < std::min<uint64_t>(request.size, chunk_size)) {
        set_tensor_buf.resize(std::min<uint64_t>(request.size, chunk_size));
    }
    ifs.clear();
    ifs.seekg((std::streamoff) request.file_offset, std::ios::beg);
    uint64_t range_digest = rpc_digest_word(rpc_digest_word(RPC_DIGEST_BASIS, request.file_offset), request.size);
    for (uint64_t done = 0; done < request.size; ) {
        const size_t n = (size_t) std::min<uint64_t>(request.size - done, chunk_size);
        // host buffers (CPU backend) are read into directly, others are staged through set_tensor_buf
        char * dst = is_host ? (char *) tensor->data + request.offset + done : (char *) set_tensor_buf.data();
        ifs.read(dst, (std::streamsize) n);
        if (!ifs || (size_t) ifs.gcount() != n) {
            // the region may now be partially written; the client re-sends the whole region on fallback
            LOG_ERROR("[%s] read of '%s' failed at offset %" PRIu64 " (got %zu of %zu bytes)\n", __func__, key.c_str(),
                      request.file_offset + done, (size_t) ifs.gcount(), n);
            tensor_files.erase(it);
            return true;
        }
        if (file_load_digest) {
            // exactly the bytes the backend gets: the destination for host buffers, the staging buffer otherwise
            range_digest = rpc_digest_bytes(range_digest, dst, n);
        }
        if (!is_host) {
            ggml_backend_tensor_set(tensor, dst, request.offset + done, n);
        }
        done += n;
        file_load.bytes += n;
        file_load_log(false);
    }
    file_load.tensors++;
    file_load.digest += range_digest;
    response.result = 1;
    return true;
}

bool rpc_server::init_tensor(const rpc_msg_init_tensor_req & request) {
    sync_all_backends();
    ggml_tensor * tensor = deserialize_tensor(request_ctx(), &request.tensor);
    if (tensor == nullptr) {
        LOG_ERROR("Null tensor pointer passed to server init_tensor function.\n");
        return false;
    }
    LOG_DBG2("[%s] tensor: %s, buffer: %p, data: %p\n", __func__, rpc_log_format_tensor(tensor).c_str(),
            (void*)tensor->buffer, tensor->data);
    // Call the backend's buffer_init_tensor function
    ggml_backend_buffer_t buffer = tensor->buffer;
    if (buffer && buffer->iface.init_tensor) {
        buffer->iface.init_tensor(buffer, tensor);
    } else {
        if (!buffer) {
            LOG_ERROR("Tensor with null buffer passed to init_tensor function\n");
        }
    }

    if (tensor->extra != nullptr) {
        // This pointer can either be passed around client/server, or probably better stored server-side and kept track of.
        // Currently unimplemented.
        LOG_ERROR("tensor->extra populated by the backend, this is currently unsupported.\n");
        return false;
    }

    return true;
}

bool rpc_server::get_tensor(const rpc_msg_get_tensor_req & request, std::vector<uint8_t> & response) {
    sync_all_backends();
    ggml_tensor * tensor = deserialize_tensor(request_ctx(), &request.tensor);
    if (!rpc_check_region(__func__, tensor, request.offset, request.size)) {
        return false;
    }
    LOG_DBG2("[%s] tensor: %s, buffer: %p, data: %p, offset: %" PRIu64 ", size: %s\n", __func__,
             rpc_log_format_tensor(tensor).c_str(), (void*)tensor->buffer, tensor->data, request.offset,
             rpc_log_format_size(request.size).c_str());

    response.resize(request.size, 0);
    ggml_backend_tensor_get(tensor, response.data(), request.offset, request.size);
    return true;
}

// the tensor of an f16 request: f32, contiguous, exactly n_elements, inside its buffer
static bool rpc_check_f16_tensor(const char * func, const ggml_tensor * tensor, uint64_t n_elements) {
    if (!rpc_check_region(func, tensor, 0, n_elements*sizeof(float))) {
        return false;
    }
    if (tensor->type != GGML_TYPE_F32 || (uint64_t) ggml_nelements(tensor) != n_elements || !ggml_is_contiguous(tensor) ||
            ggml_nbytes(tensor) != n_elements*sizeof(float)) {
        LOG_ERROR("[%s] not a whole contiguous f32 tensor of %" PRIu64 " elements\n", func, n_elements);
        return false;
    }
    return true;
}

bool rpc_server::set_tensor_f16(const std::vector<uint8_t> & input) {
    sync_all_backends();
    // | rpc_msg_tensor_f16_req | data (n_elements f16) |
    rpc_reader reader(input);
    rpc_msg_tensor_f16_req request;
    if (!reader.read(request) || request.n_elements > (input.size() - sizeof(request))/sizeof(ggml_fp16_t) ||
            input.size() != sizeof(request) + request.n_elements*sizeof(ggml_fp16_t)) {
        return false;
    }
    ggml_tensor * tensor = deserialize_tensor(request_ctx(), &request.tensor);
    if (!rpc_check_f16_tensor(__func__, tensor, request.n_elements)) {
        return false;
    }
    LOG_DBG2("[%s] tensor: %s, elements: %" PRIu64 "\n", __func__, rpc_log_format_tensor(tensor).c_str(), request.n_elements);
    f16_half.resize(request.n_elements);
    f16_full.resize(request.n_elements);
    memcpy(f16_half.data(), input.data() + sizeof(request), request.n_elements*sizeof(ggml_fp16_t));
    ggml_fp16_to_fp32_row(f16_half.data(), f16_full.data(), (int64_t) request.n_elements);
    ggml_backend_tensor_set(tensor, f16_full.data(), 0, request.n_elements*sizeof(float));
    return true;
}

bool rpc_server::get_tensor_f16(const rpc_msg_tensor_f16_req & request, std::vector<uint8_t> & response) {
    sync_all_backends();
    ggml_tensor * tensor = deserialize_tensor(request_ctx(), &request.tensor);
    if (!rpc_check_f16_tensor(__func__, tensor, request.n_elements)) {
        return false;
    }
    LOG_DBG2("[%s] tensor: %s, elements: %" PRIu64 "\n", __func__, rpc_log_format_tensor(tensor).c_str(), request.n_elements);
    f16_half.resize(request.n_elements);
    f16_full.resize(request.n_elements);
    ggml_backend_tensor_get(tensor, f16_full.data(), 0, request.n_elements*sizeof(float));
    ggml_fp32_to_fp16_row(f16_full.data(), f16_half.data(), (int64_t) request.n_elements);
    // GGML_RPC_F16_LIMIT=<x> lowers the largest |value| sent as f16 (default: the f16 range); above it the client reads f32
    static const float limit = [] {
        const char * e = getenv("GGML_RPC_F16_LIMIT");
        return e != nullptr ? (float) atof(e) : 65504.0f;
    }();
    rpc_msg_tensor_f16_rsp header = { 1 };
    for (uint64_t i = 0; i < request.n_elements; i++) {
        // an inf or nan result: the value was outside the f16 range (or was not finite to begin with)
        if ((f16_half[i] & 0x7C00) == 0x7C00 || !(std::fabs(f16_full[i]) <= limit)) {
            header.ok = 0;
            break;
        }
    }
    // | rpc_msg_tensor_f16_rsp | data (n_elements f16) |
    response.assign(sizeof(header) + request.n_elements*sizeof(ggml_fp16_t), 0);
    memcpy(response.data(), &header, sizeof(header));
    if (header.ok == 1) {
        memcpy(response.data() + sizeof(header), f16_half.data(), request.n_elements*sizeof(ggml_fp16_t));
    }
    return true;
}

bool rpc_server::get_tensor_2d(const rpc_msg_tensor_2d_req & request, std::vector<uint8_t> & response) {
    sync_all_backends();
    ggml_tensor * tensor = deserialize_tensor(request_ctx(), &request.tensor);
    if (!rpc_check_region(__func__, tensor, request.offset, request.size, request.n_copies, request.stride)) {
        return false;
    }
    LOG_DBG2("[%s] tensor: %s, buffer: %p, data: %p, offset: %" PRIu64 ", size: %s, n_copies: %" PRIu64 ", stride: %" PRIu64 "\n",
            __func__, rpc_log_format_tensor(tensor).c_str(), (void*)tensor->buffer, tensor->data, request.offset,
            rpc_log_format_size(request.size).c_str(), request.n_copies, request.stride);

    response.resize(request.size * request.n_copies, 0);
    ggml_backend_tensor_get_2d(tensor, response.data(), request.offset, request.size, request.n_copies, request.stride, request.size);
    return true;
}

bool rpc_server::copy_tensor(const rpc_msg_copy_tensor_req & request, rpc_msg_copy_tensor_rsp & response) {
    sync_all_backends();
    ggml_context * ctx = request_ctx();

    ggml_tensor * src = deserialize_tensor(ctx, &request.src);
    ggml_tensor * dst = deserialize_tensor(ctx, &request.dst);
    if (src == nullptr || src->buffer == nullptr || !rpc_check_region(__func__, dst, 0, ggml_nbytes(src))) {
        LOG_ERROR("[%s] invalid tensors\n", __func__);
        return false;
    }

    LOG_DBG2("[%s] src: %s -> dst: %s\n", __func__, rpc_log_format_tensor(src).c_str(), rpc_log_format_tensor(dst).c_str());

#ifdef GGML_RPC_TEST_HOOKS
    // test hook (cmake -DGGML_RPC_TEST_HOOKS=ON only): GGML_RPC_TEST_COPY_TENSOR_FAIL=1 answers "not copied",
    // the client then copies through the host
    static const bool test_fail = getenv("GGML_RPC_TEST_COPY_TENSOR_FAIL") != nullptr;
#else
    const bool test_fail = false;
#endif
    response.result = test_fail ? false : ggml_backend_buffer_copy_tensor(src, dst);
    return true;
}

bool rpc_server::graph_compute(const std::vector<uint8_t> & input) {
    file_load_log(true);
    // | rpc_msg_graph_compute_req | nodes (n_nodes * uint64_t) | n_tensors (uint32_t) | tensors (n_tensors * rpc_tensor) |
    rpc_reader reader(input);
    rpc_msg_graph_compute_req request;
    const uint8_t * node_ids;
    uint32_t        n_tensors;
    const uint8_t * tensor_data;
    if (!reader.read(request) || !reader.read_bytes(node_ids, request.n_nodes, sizeof(uint64_t)) ||
        !reader.read(n_tensors) || !reader.read_bytes(tensor_data, n_tensors, sizeof(rpc_tensor)) || !reader.empty()) {
        LOG_ERROR("[%s] malformed request\n", __func__);
        return false;
    }
    const uint32_t device  = request.device;
    const uint64_t uid     = request.uid;
    const uint32_t n_nodes = request.n_nodes;
    if (device >= backends.size()) {
        return false;
    }
    const rpc_tensor * tensors = (const rpc_tensor *) tensor_data;
    LOG_DBG("[%s] device: %u, uid: %" PRIu64 ", n_nodes: %u, n_tensors: %u\n", __func__, device, uid, n_nodes, n_tensors);

    // graphs with uid == 0 are not cached, see GRAPH_CACHE_MAX for the eviction policy
    if (uid != 0 && stored_graphs[device].size() >= GRAPH_CACHE_MAX) {
        LOG_DBG("[%s] clearing graph cache for device %u (%zu entries)\n",
                __func__, device, stored_graphs[device].size());
        stored_graphs[device].clear();
    }
    stored_graph sg_tmp;
    stored_graph & sg = uid != 0 ? stored_graphs[device][uid] : sg_tmp;

    size_t buf_size = ggml_tensor_overhead()*(n_nodes + n_tensors) + ggml_graph_overhead_custom(n_nodes, false);
    if (sg.buffer.size() < buf_size) {
        sg.buffer.resize(buf_size);
    }
    struct ggml_init_params params = {
        /*.mem_size   =*/ buf_size,
        /*.mem_buffer =*/ sg.buffer.data(),
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    struct ggml_cgraph * graph = ggml_new_graph_custom(ctx, n_nodes, false);
    graph->n_nodes = n_nodes;

    // the compute itself is asynchronous, so building the graph is the only server-side cost
    // observable here - the round trip is timed on the client
    const auto t_deserialize = std::chrono::steady_clock::now();

    std::vector<ggml_tensor *> created;
    std::unordered_map<uint64_t, uint32_t> tensor_idx;
    if (!deserialize_tensors(ctx, tensors, n_tensors, created, tensor_idx)) {
        return false;
    }
    for (uint32_t i = 0; i < n_nodes; i++) {
        uint64_t id;
        memcpy(&id, node_ids + i*sizeof(id), sizeof(id));
        auto it = tensor_idx.find(id);
        if (it == tensor_idx.end()) {
            LOG_ERROR("[%s] graph node %u (id=%" PRIu64 ") is not in the tensor list\n", __func__, i, id);
            return false;
        }
        ggml_tensor * node = created[it->second];
        if (!rpc_check_node(node)) {
            LOG_ERROR("[%s] graph node %u (%s) or one of its sources is not allocated on this server\n", __func__, i, node->name);
            return false;
        }
        const size_t hash_pos = ggml_hash_insert(&graph->visited_hash_set, node);
        if (hash_pos == GGML_HASHSET_ALREADY_EXISTS) {
            LOG_ERROR("[%s] graph node %u (id=%" PRIu64 ") is a duplicate\n", __func__, i, id);
            return false;
        }
        graph->nodes[i] = node;
        graph->use_counts[hash_pos] = tensors[it->second].use_count;
        LOG_DBG3("[%s] node %u: id=%" PRIu64 ", %s\n", __func__, i, id, rpc_log_format_tensor(node).c_str());
    }
    const std::chrono::duration<double, std::milli> deserialize_ms = std::chrono::steady_clock::now() - t_deserialize;

    ggml_status status = ggml_backend_graph_compute_async(backends[device], graph);
    GGML_ASSERT(status == GGML_STATUS_SUCCESS && "Unsuccessful graph computations are not supported with RPC");
    sg.graph = graph;
    LOG_DBG3("[%s] device: %u, graph build: %.3f ms\n", __func__, device, deserialize_ms.count());
    return true;
}

bool rpc_server::graph_recompute(const rpc_msg_graph_recompute_req & request) {
    uint32_t device = request.device;
    if (device >= backends.size()) {
        return false;
    }
    auto it = stored_graphs[device].find(request.uid);
    if (it == stored_graphs[device].end() || it->second.graph == nullptr) {
        LOG_ERROR("[%s] device: %u, graph with uid %" PRIu64 " not found\n", __func__, device, request.uid);
        return false;
    }
    ggml_cgraph * graph = it->second.graph;
    LOG_DBG("[%s] device: %u, uid: %" PRIu64 "\n", __func__, device, request.uid);
    ggml_status status = ggml_backend_graph_compute_async(backends[device], graph);
    GGML_ASSERT(status == GGML_STATUS_SUCCESS && "Unsuccessful graph computations are not supported with RPC");
    return true;
}

// graph compute is asynchronous; commands that read or write buffer data synchronize first
void rpc_server::sync_all_backends() {
    for (ggml_backend_t backend : backends) {
        ggml_backend_synchronize(backend);
    }
}

void rpc_server::comm_free_device(uint32_t dev_id) {
    comm_state & state = comm_states[dev_id];
    if (state.backend_comm_ctx != nullptr) {
        auto comm_free = (ggml_backend_comm_free_t) ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(ggml_backend_get_device(backends[dev_id])), "ggml_backend_comm_free");
        if (comm_free != nullptr) {
            comm_free(state.backend_comm_ctx);
        }
    }
    state = comm_state();
}

// Exchange RPC transport capabilities over a peer connection. recv_first selects which side
// receives first. Both sides receiving first would deadlock.
static bool comm_caps_handshake(const socket_ptr & peer, bool recv_first) {
    uint8_t local_caps[RPC_CONN_CAPS_SIZE]  = {};
    uint8_t remote_caps[RPC_CONN_CAPS_SIZE] = {};
    peer->get_caps(local_caps);
    if (recv_first) {
        if (!peer->recv_data(remote_caps, sizeof(remote_caps)) ||
            !peer->send_data(local_caps, sizeof(local_caps))) {
            return false;
        }
    } else {
        if (!peer->send_data(local_caps, sizeof(local_caps)) ||
            !peer->recv_data(remote_caps, sizeof(remote_caps))) {
            return false;
        }
    }
    peer->update_caps(remote_caps);
    return true;
}

// The comm link between servers uses the same caps negotiation as the client HELLO,
// so it gets the same transport upgrades (e.g. RDMA).
bool rpc_server::comm_init(const rpc_msg_comm_init_req & request, rpc_msg_comm_init_rsp & response) {
    response.ok = 0;
    if (request.device >= backends.size() || request.world < 2 || request.rank >= request.world) {
        return true;
    }
    const uint32_t dev_id = request.device;
    comm_state & state = comm_states[dev_id];
    if (state.allreduce_fn != nullptr) {
        response.ok = 1;
        return true;
    }

    // Joining a communicator blocks until every rank arrives, so drain outstanding work first.
    sync_all_backends();

    // Rank 0 listens and accepts world-1 peers; every other rank connects back to it.
    if (request.rank == 0) {
        socket_ptr srv = socket_t::create_server("0.0.0.0", request.port);
        if (srv == nullptr) {
            LOG_ERROR("[%s] failed to listen on comm port %u\n", __func__, request.port);
            return true;
        }
        // Store peers[i] as rank i + 1, as comm_bootstrap_exchange needs.
        // Each peer sends its rank because peers may connect in any order.
        state.peers.resize(request.world - 1);
        for (uint32_t i = 1; i < request.world; i++) {
            socket_ptr peer = srv->accept();
            uint32_t peer_rank = 0;
            if (peer == nullptr || !comm_caps_handshake(peer, /*recv_first =*/ true) ||
                !peer->recv_data(&peer_rank, sizeof(peer_rank)) ||
                peer_rank == 0 || peer_rank >= request.world || state.peers[peer_rank - 1] != nullptr) {
                LOG_ERROR("[%s] bad peer connection (rank %u)\n", __func__, peer_rank);
                state.peers.clear();
                return true;
            }
            state.peers[peer_rank - 1] = std::move(peer);
        }
    } else {
        const std::string host(request.host, strnlen(request.host, sizeof(request.host)));
        socket_ptr peer;
        // rank 0 may not be listening yet, retry for a few seconds
        for (int i = 0; i < 100 && peer == nullptr; i++) {
            peer = socket_t::connect(host.c_str(), request.port);
            if (peer == nullptr) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        }
        if (peer == nullptr) {
            LOG_ERROR("[%s] failed to connect to peer %s:%u\n", __func__, host.c_str(), request.port);
            return true;
        }
        if (!comm_caps_handshake(peer, /*recv_first =*/ false) ||
            !peer->send_data(&request.rank, sizeof(request.rank)) || !peer->flush()) {
            return true;
        }
        state.peers.push_back(std::move(peer));
    }

    state.rank  = request.rank;
    state.world = request.world;

    // Forces the pairwise path, for comparing the two on one build. Setting it on any one rank
    // is enough, because the negotiation spreads the decision.
    const bool no_backend_communicator = std::getenv("GGML_RPC_NO_BACKEND_COMMUNICATOR") != nullptr;

    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backends[dev_id]));
    auto init_rank    = (ggml_backend_comm_init_rank_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_init_rank");
    auto allreduce_fn = (ggml_backend_comm_allreduce_tensor_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allreduce_tensor");

    // The ranks must agree on backend communicator or pairwise. Every rank shares whether its
    // backend provides a communicator, and all ranks use it only if every rank can.
    const uint8_t self_can_use_backend_comm = !no_backend_communicator && init_rank != nullptr && allreduce_fn != nullptr;
    std::vector<uint8_t> all_can_use_backend_comm(request.world);
    if (!comm_bootstrap_exchange(&state, &self_can_use_backend_comm, all_can_use_backend_comm.data(),
                                 sizeof(self_can_use_backend_comm))) {
        state.peers.clear();
        return true;
    }
    const bool use_backend_communicator = std::all_of(all_can_use_backend_comm.begin(), all_can_use_backend_comm.end(),
                                                      [](uint8_t c) { return c != 0; });

    if (use_backend_communicator) {
        void * backend_ctx = init_rank(backends[dev_id], (int) request.rank, (int) request.world, comm_bootstrap_exchange, &state);
        if (backend_ctx == nullptr) {
            LOG_ERROR("[%s] failed to join communicator as rank %u/%u\n", __func__, request.rank, request.world);
            state.peers.clear();
            return true;
        }
        state.backend_comm_ctx = backend_ctx;
        state.allreduce_fn     = allreduce_fn;
        // The sockets have done their job; the collective runs between the backends from here on.
        state.peers.clear();
        LOG_INFO("[%s] device %u using backend communicator, rank %u/%u\n", __func__, dev_id, request.rank, request.world);
        response.ok = 1;
        return true;
    }

    // No backend communicator, so fall back to the pairwise exchange, which only covers two ranks.
    if (request.world != 2) {
        LOG_ERROR("[%s] world size %u requires a backend communicator\n", __func__, request.world);
        state.peers.clear();
        return true;
    }
    state.pairwise_backend = backends[dev_id];
    state.allreduce_fn     = comm_allreduce_pairwise;
    LOG_INFO("[%s] device %u using pairwise communicator, rank %u\n", __func__, dev_id, request.rank);
    response.ok = 1;
    return true;
}

// Bootstrap callback for ggml_backend_comm_init_rank_t, over the peer sockets. Rank 0 collects
// size bytes from every rank in rank order, then sends the whole array back to every rank.
// user_data is the comm_state.
bool rpc_server::comm_bootstrap_exchange(void * user_data, const void * send_buf, void * recv_buf, size_t size) {
    comm_state & state = *(comm_state *) user_data;
    uint8_t * recv = (uint8_t *) recv_buf;
    const size_t total = (size_t) state.world * size;

    if (state.rank == 0) {
        memcpy(recv, send_buf, size);
        for (size_t i = 0; i < state.peers.size(); i++) {
            if (!state.peers[i]->recv_data(recv + (i + 1) * size, size)) {
                return false;
            }
        }
        for (const socket_ptr & peer : state.peers) {
            if (!peer->send_data(recv, total) || !peer->flush()) {
                return false;
            }
        }
        return true;
    }
    return state.peers[0]->send_data(send_buf, size) && state.peers[0]->flush() &&
           state.peers[0]->recv_data(recv, total);
}

// Reduces this rank's contribution in place, exchanging partials with the peer over peers[0].
// Used when the backend provides no communicator. comm_ctx_v is the comm_state.
bool rpc_server::comm_allreduce_pairwise(void * comm_ctx_v, ggml_tensor ** tensors) {
    comm_state & state = *(comm_state *) comm_ctx_v;
    ggml_tensor * t_dst = tensors[0];
    ggml_backend_t backend = state.pairwise_backend;

    const size_t  nbytes = ggml_nbytes(t_dst);
    const int64_t ne     = ggml_nelements(t_dst);

    size_t ctx_size = 16*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(8, false);
    struct ggml_init_params params = {
        /*.mem_size   =*/ ctx_size,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();

    // reduce large partials in bf16 to halve the wire bytes; small (decode-sized) ones
    // stay f32 since the extra casts and sync cost more than the bytes saved
    const bool   wire_bf16  = t_dst->type == GGML_TYPE_F32 && ne >= 32768;
    const size_t wire_bytes = wire_bf16 ? (size_t) ne*2 : nbytes;
    const size_t need       = wire_bf16 ? 2*nbytes : nbytes;
    if (state.scratch_size < need) {
        state.scratch.reset(ggml_backend_alloc_buffer(backend, need));
        state.scratch_size = need;
    }
    char * scratch_base = (char *) ggml_backend_buffer_get_base(state.scratch.get());
    state.send_buf.resize(wire_bytes);
    state.recv_buf.resize(wire_bytes);

    auto new_scratch_tensor = [&](ggml_type type, size_t offset) {
        ggml_tensor * t = ggml_new_tensor_4d(ctx, type, t_dst->ne[0], t_dst->ne[1], t_dst->ne[2], t_dst->ne[3]);
        t->buffer = state.scratch.get();
        t->data   = scratch_base + offset;
        return t;
    };
    auto new_cpy_node = [&](ggml_tensor * src, ggml_tensor * dst) {
        ggml_tensor * t = ggml_new_tensor_4d(ctx, dst->type, dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3]);
        t->op     = GGML_OP_CPY;
        t->src[0] = src;
        t->src[1] = dst;
        t->buffer = dst->buffer;
        t->data   = dst->data;
        t->flags |= GGML_TENSOR_FLAG_COMPUTE;
        return t;
    };
    auto compute_nodes = [&](ggml_tensor * n0, ggml_tensor * n1) {
        ggml_cgraph * graph = ggml_new_graph_custom(ctx, 2, false);
        graph->nodes[0] = n0;
        graph->nodes[1] = n1;
        graph->n_nodes  = n1 != nullptr ? 2 : 1;
        ggml_status status = ggml_backend_graph_compute_async(backend, graph);
        GGML_ASSERT(status == GGML_STATUS_SUCCESS && "Unsuccessful graph computations are not supported with RPC");
    };

    // wait for the pending subgraph that produced this partial
    ggml_backend_synchronize(backend);

    ggml_tensor * t_wire_send = nullptr;
    ggml_tensor * t_wire_recv = nullptr;
    if (wire_bf16) {
        t_wire_send = new_scratch_tensor(GGML_TYPE_BF16, 0);
        t_wire_recv = new_scratch_tensor(GGML_TYPE_BF16, ne*2);
        compute_nodes(new_cpy_node(t_dst, t_wire_send), nullptr);
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(t_wire_send, state.send_buf.data(), 0, wire_bytes);
    } else {
        ggml_backend_tensor_get(t_dst, state.send_buf.data(), 0, wire_bytes);
    }

    // rank 0 sends first, rank 1 receives first, so large payloads cannot deadlock
    if (state.rank == 0) {
        if (!state.peers[0]->send_data(state.send_buf.data(), wire_bytes) || !state.peers[0]->flush() ||
            !state.peers[0]->recv_data(state.recv_buf.data(), wire_bytes)) {
            return false;
        }
    } else {
        if (!state.peers[0]->recv_data(state.recv_buf.data(), wire_bytes) ||
            !state.peers[0]->send_data(state.send_buf.data(), wire_bytes) || !state.peers[0]->flush()) {
            return false;
        }
    }

    ggml_tensor * t_peer = new_scratch_tensor(t_dst->type, wire_bf16 ? (size_t) ne*4 : 0);
    ggml_tensor * t_cast = nullptr;
    if (wire_bf16) {
        ggml_backend_tensor_set(t_wire_recv, state.recv_buf.data(), 0, wire_bytes);
        t_cast = new_cpy_node(t_wire_recv, t_peer);
    } else {
        ggml_backend_tensor_set(t_peer, state.recv_buf.data(), 0, wire_bytes);
    }

    ggml_tensor * t_red = ggml_new_tensor_4d(ctx, t_dst->type, t_dst->ne[0], t_dst->ne[1], t_dst->ne[2], t_dst->ne[3]);
    t_red->op     = GGML_OP_ADD;
    t_red->src[0] = t_dst;
    t_red->src[1] = t_peer;
    t_red->buffer = t_dst->buffer;
    t_red->data   = t_dst->data;
    t_red->flags |= GGML_TENSOR_FLAG_COMPUTE;

    if (t_cast != nullptr) {
        compute_nodes(t_cast, t_red);
    } else {
        compute_nodes(t_red, nullptr);
    }
    return true;
}

bool rpc_server::comm_allreduce(const rpc_msg_comm_allreduce_req & request) {
    if (request.device >= backends.size()) {
        return false;
    }
    comm_state & state = comm_states[request.device];
    if (state.allreduce_fn == nullptr) {
        LOG_ERROR("[%s] no communicator for device %u\n", __func__, request.device);
        return false;
    }

    ggml_tensor * t_dst = deserialize_tensor(request_ctx(), &request.tensor);
    if (t_dst == nullptr || t_dst->buffer == nullptr) {
        LOG_ERROR("[%s] error deserializing tensor\n", __func__);
        return false;
    }
    if (ggml_nbytes(t_dst) == 0) {
        return true;
    }

    // Neither path needs a wait here. The pairwise path waits internally, and the backend orders
    // its reduction after the work that produced the partial sum.
    void * comm_ctx = state.backend_comm_ctx != nullptr ? state.backend_comm_ctx : &state;
    if (!state.allreduce_fn(comm_ctx, &t_dst)) {
        LOG_ERROR("[%s] allreduce failed for tensor %s\n", __func__, t_dst->name);
        return false;
    }
    return true;
}

bool rpc_server::comm_free(const rpc_msg_comm_free_req & request) {
    if (request.device >= backends.size()) {
        return false;
    }
    // Wait for outstanding work. Destroying a communicator while its kernels are still running
    // is unsafe.
    sync_all_backends();
    comm_free_device(request.device);
    return true;
}

bool rpc_server::get_device_memory(const rpc_msg_get_device_memory_req & request, rpc_msg_get_device_memory_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    size_t free, total;
    ggml_backend_dev_t dev = ggml_backend_get_device(backends[dev_id]);
    ggml_backend_dev_memory(dev, &free, &total);
    response.free_mem = free;
    response.total_mem = total;
    LOG_DBG2("[%s] device: %u, free: %s, total: %s\n", __func__, dev_id,
             rpc_log_format_size(response.free_mem).c_str(), rpc_log_format_size(response.total_mem).c_str());
    return true;
}

rpc_server::~rpc_server() {
    file_load_log(true);
    // Wait for outstanding work. Destroying a communicator while its kernels are still running
    // is unsafe.
    sync_all_backends();

    // Free any communicator still open. A client can disconnect without sending COMM_FREE.
    for (uint32_t dev_id = 0; dev_id < comm_states.size(); dev_id++) {
        comm_free_device(dev_id);
    }
    for (auto buffer : buffers) {
        ggml_backend_buffer_free(buffer);
    }
}

template <typename T>
static bool rpc_send_rsp(const socket_ptr & sock, const T & response) {
    return send_msg(sock, &response, sizeof(response));
}

static bool rpc_send_rsp(const socket_ptr & sock, const std::vector<uint8_t> & response) {
    return send_msg(sock, response.data(), response.size());
}

// receives the request of `cmd`, runs the handler and sends the response, if the command has one
template <rpc_cmd cmd, typename handler_t>
static bool rpc_serve(const socket_ptr & sock, rpc_server & server, handler_t handler) {
    using req_t = typename rpc_msg_types<cmd>::req;
    using rsp_t = typename rpc_msg_types<cmd>::rsp;
    req_t request;
    if (!recv_msg(sock, &request, sizeof(request))) {
        return false;
    }
    if constexpr (std::is_void_v<rsp_t>) {
        return (server.*handler)(request);
    } else {
        rsp_t response = {};
        return (server.*handler)(request, response) && rpc_send_rsp(sock, response);
    }
}

static void rpc_serve_client(const std::vector<ggml_backend_t> & backends, const char * cache_dir,
                             const fs::path & model_dir, socket_ptr sock) {
    rpc_server server(backends, cache_dir, model_dir);
    uint8_t cmd;
    if (!sock->recv_data(&cmd, 1)) {
        return;
    }
    if (cmd != RPC_CMD_HELLO) {
        LOG_ERROR("Expected HELLO command, update client\n");
        return;
    }

    // Read input_size and validate protocol version
    uint64_t hello_input_size;
    if (!sock->recv_data(&hello_input_size, sizeof(hello_input_size))) {
        return;
    }

    if (hello_input_size != sizeof(rpc_msg_hello_req)) {
        LOG_ERROR("HELLO request size mismatch (%zu vs %zu) — client needs upgrade to protocol v%d.x\n",
                       (size_t)hello_input_size, sizeof(rpc_msg_hello_req), RPC_PROTO_MAJOR_VERSION);
        return;
    }

    rpc_msg_hello_req req = {};
    if (!sock->recv_data(&req, sizeof(req))) {
        return;
    }

    rpc_msg_hello_rsp rsp = {};
    server.hello(rsp);
    // Advertise server transport capabilities based on client's caps
    sock->get_caps(rsp.conn_caps);
    if (!send_msg(sock, &rsp, sizeof(rsp))) {
        return;
    }

    // Activate transport upgrade using client's caps
    sock->update_caps(req.conn_caps);
    LOG_DBG("[%s] client connected, transport: %s\n", __func__, sock->transport_name());
    std::vector<uint8_t> input;
    while (true) {
        if (!sock->recv_data(&cmd, 1)) {
            break;
        }
        if (cmd >= RPC_CMD_COUNT) {
            // fail fast if the command is invalid
            LOG_ERROR("Unknown command: %d\n", cmd);
            break;
        }
        LOG_DBG2("[%s] %s\n", __func__, rpc_cmd_name((enum rpc_cmd)cmd));
        bool ok = false;
        try {
            switch (cmd) {
                case RPC_CMD_DEVICE_COUNT: {
                    const rpc_msg_device_count_rsp response = { (uint32_t) backends.size() };
                    ok = recv_msg(sock, nullptr, 0) && send_msg(sock, &response, sizeof(response));
                    break;
                }
                case RPC_CMD_SET_TENSOR: {
                    // the handler streams the data from the socket
                    uint64_t input_size;
                    ok = sock->recv_data(&input_size, sizeof(input_size)) && server.set_tensor(sock, input_size);
                    break;
                }
                case RPC_CMD_SET_TENSOR_FILE: {
                    rpc_msg_set_tensor_file_rsp response;
                    ok = recv_msg(sock, input) && server.set_tensor_file(input, response) && send_msg(sock, &response, sizeof(response));
                    break;
                }
                case RPC_CMD_FILE_IDENTITY: {
                    // the plain response is the first sizeof(rpc_msg_file_identity_rsp) bytes of the extended one
                    rpc_msg_file_identity_rsp_ext response;
                    size_t response_size = 0;
                    ok = recv_msg(sock, input) && server.file_identity(input, response, response_size) && send_msg(sock, &response, response_size);
                    break;
                }
                case RPC_CMD_SET_TENSOR_2D:     ok = recv_msg(sock, input) && server.set_tensor_2d(input); break;
                case RPC_CMD_SET_TENSOR_DELTA:  ok = recv_msg(sock, input) && server.set_tensor_delta(input); break;
                case RPC_CMD_SET_TENSOR_F16:    ok = recv_msg(sock, input) && server.set_tensor_f16(input); break;
                case RPC_CMD_GET_TENSOR_F16:    ok = rpc_serve<RPC_CMD_GET_TENSOR_F16>   (sock, server, &rpc_server::get_tensor_f16);    break;
                case RPC_CMD_GRAPH_COMPUTE:     ok = recv_msg(sock, input) && server.graph_compute(input); break;
                case RPC_CMD_SUPPORTS_OP: {
                    std::vector<uint8_t> response;
                    ok = recv_msg(sock, input) && server.supports_op(input, response) && send_msg(sock, response.data(), response.size());
                    break;
                }
                case RPC_CMD_ALLOC_BUFFER:      ok = rpc_serve<RPC_CMD_ALLOC_BUFFER>     (sock, server, &rpc_server::alloc_buffer);      break;
                case RPC_CMD_GET_ALIGNMENT:     ok = rpc_serve<RPC_CMD_GET_ALIGNMENT>    (sock, server, &rpc_server::get_alignment);     break;
                case RPC_CMD_GET_MAX_SIZE:      ok = rpc_serve<RPC_CMD_GET_MAX_SIZE>     (sock, server, &rpc_server::get_max_size);      break;
                case RPC_CMD_GET_ALLOC_SIZE:    ok = rpc_serve<RPC_CMD_GET_ALLOC_SIZE>   (sock, server, &rpc_server::get_alloc_size);    break;
                case RPC_CMD_GET_DEVICE_MEMORY: ok = rpc_serve<RPC_CMD_GET_DEVICE_MEMORY>(sock, server, &rpc_server::get_device_memory); break;
                case RPC_CMD_BUFFER_GET_BASE:   ok = rpc_serve<RPC_CMD_BUFFER_GET_BASE>  (sock, server, &rpc_server::buffer_get_base);   break;
                case RPC_CMD_FREE_BUFFER:       ok = rpc_serve<RPC_CMD_FREE_BUFFER>      (sock, server, &rpc_server::free_buffer);       break;
                case RPC_CMD_BUFFER_CLEAR:      ok = rpc_serve<RPC_CMD_BUFFER_CLEAR>     (sock, server, &rpc_server::buffer_clear);      break;
                case RPC_CMD_INIT_TENSOR:       ok = rpc_serve<RPC_CMD_INIT_TENSOR>      (sock, server, &rpc_server::init_tensor);       break;
                case RPC_CMD_MEMSET_TENSOR:     ok = rpc_serve<RPC_CMD_MEMSET_TENSOR>    (sock, server, &rpc_server::memset_tensor);     break;
                case RPC_CMD_SET_TENSOR_HASH:   ok = rpc_serve<RPC_CMD_SET_TENSOR_HASH>  (sock, server, &rpc_server::set_tensor_hash);   break;
                case RPC_CMD_GET_TENSOR:        ok = rpc_serve<RPC_CMD_GET_TENSOR>       (sock, server, &rpc_server::get_tensor);        break;
                case RPC_CMD_GET_TENSOR_2D:     ok = rpc_serve<RPC_CMD_GET_TENSOR_2D>    (sock, server, &rpc_server::get_tensor_2d);     break;
                case RPC_CMD_COPY_TENSOR:       ok = rpc_serve<RPC_CMD_COPY_TENSOR>      (sock, server, &rpc_server::copy_tensor);       break;
                case RPC_CMD_GRAPH_RECOMPUTE:   ok = rpc_serve<RPC_CMD_GRAPH_RECOMPUTE>  (sock, server, &rpc_server::graph_recompute);   break;
                case RPC_CMD_COMM_INIT:         ok = rpc_serve<RPC_CMD_COMM_INIT>        (sock, server, &rpc_server::comm_init);         break;
                case RPC_CMD_COMM_ALLREDUCE:    ok = rpc_serve<RPC_CMD_COMM_ALLREDUCE>   (sock, server, &rpc_server::comm_allreduce);    break;
                case RPC_CMD_COMM_FREE:         ok = rpc_serve<RPC_CMD_COMM_FREE>        (sock, server, &rpc_server::comm_free);         break;
                default:
                    // HELLO is only valid as the first command
                    LOG_ERROR("Unhandled command: %s\n", rpc_cmd_name((enum rpc_cmd)cmd));
                    break;
            }
        } catch (const std::bad_alloc &) {
            // allocation sizes come from the client, e.g. a large GET_TENSOR response
            LOG_ERROR("[%s] %s: out of memory\n", __func__, rpc_cmd_name((enum rpc_cmd)cmd));
            ok = false;
        }
        if (!ok) {
            return;
        }
    }
}

void ggml_backend_rpc_start_server(const char * endpoint, const char * cache_dir,
                                   size_t n_threads, size_t n_devices, ggml_backend_dev_t * devices) {
    ggml_backend_rpc_start_server_ext(endpoint, cache_dir, nullptr, n_threads, n_devices, devices);
}

void ggml_backend_rpc_start_server_ext(const char * endpoint, const char * cache_dir, const char * model_dir,
                                       size_t n_threads, size_t n_devices, ggml_backend_dev_t * devices) {
    if (n_devices == 0 || devices == nullptr) {
        LOG_ERROR("Invalid arguments to ggml_backend_rpc_start_server\n");
        return;
    }
    fs::path model_dir_path;
    if (model_dir != nullptr && model_dir[0] != '\0') {
        std::error_code ec;
        model_dir_path = fs::canonical(model_dir, ec);
        if (ec || !fs::is_directory(model_dir_path, ec)) {
            LOG_ERROR("Invalid --model-dir '%s': not an existing directory\n", model_dir);
            return;
        }
    }
    std::vector<ggml_backend_t> backends;
    LOG_INFO("Starting RPC server v%d.%d.%d\n",
        RPC_PROTO_MAJOR_VERSION,
        RPC_PROTO_MINOR_VERSION,
        RPC_PROTO_PATCH_VERSION);
    LOG_INFO("  endpoint       : %s\n", endpoint);
    LOG_INFO("  local cache    : %s\n", cache_dir ? cache_dir : "n/a");
    LOG_INFO("  model dir      : %s\n", model_dir_path.empty() ? "n/a" : model_dir_path.string().c_str());
    LOG_INFO("Devices:\n");
    for (size_t i = 0; i < n_devices; i++) {
        auto dev = devices[i];
        size_t free, total;
        ggml_backend_dev_memory(dev, &free, &total);
        LOG_INFO("  %s: %s (%zu MiB, %zu MiB free)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev),
                 total / 1024 / 1024, free / 1024 / 1024);
        auto backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            LOG_ERROR("Failed to create backend for device %s\n", dev->iface.get_name(dev));
            return;
        }
        backends.push_back(backend);
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg) {
            auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
            if (ggml_backend_set_n_threads_fn) {
                ggml_backend_set_n_threads_fn(backend, n_threads);
            }
        }
    }

    std::string host;
    int port;
    if (!parse_endpoint(endpoint, host, port)) {
        return;
    }

#ifdef GGML_RPC_RDMA
    LOG_INFO("  transport      : TCP (RDMA auto-negotiate enabled)\n");
#else
    LOG_INFO("  transport      : TCP\n");
#endif // GGML_RPC_RDMA
    if (!rpc_transport_init()) {
        LOG_ERROR("Failed to initialize RPC transport\n");
        return;
    }
    auto server_socket = socket_t::create_server(host.c_str(), port);
    if (server_socket == nullptr) {
        LOG_ERROR("Failed to create server socket\n");
        return;
    }
    while (true) {
        auto client_socket = server_socket->accept();
        if (client_socket == nullptr) {
            LOG_ERROR("Failed to accept client connection\n");
            return;
        }
        LOG_INFO("Accepted client connection\n");
        rpc_serve_client(backends, cache_dir, model_dir_path, client_socket);
        LOG_INFO("Client connection closed\n");
    }
    rpc_transport_shutdown();
    for (auto backend : backends) {
        ggml_backend_free(backend);
    }
}

static const char * ggml_backend_rpc_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    return ctx->name.c_str();
}

static const char * ggml_backend_rpc_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    return ctx->description.c_str();
}

static void ggml_backend_rpc_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    ggml_backend_rpc_get_device_memory(ctx->endpoint.c_str(), ctx->device, free, total);
}

static enum ggml_backend_dev_type ggml_backend_rpc_device_get_type(ggml_backend_dev_t dev) {
    // TODO: obtain value from the server
    return GGML_BACKEND_DEVICE_TYPE_GPU;

    GGML_UNUSED(dev);
}

static void ggml_backend_rpc_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_rpc_device_get_name(dev);
    props->description = ggml_backend_rpc_device_get_description(dev);
    props->type        = ggml_backend_rpc_device_get_type(dev);
    ggml_backend_rpc_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ true,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
}

static ggml_backend_t ggml_backend_rpc_device_init(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    return ggml_backend_rpc_init(ctx->endpoint.c_str(), ctx->device);

    GGML_UNUSED(params);
}

static ggml_backend_buffer_type_t ggml_backend_rpc_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    return ggml_backend_rpc_buffer_type(ctx->endpoint.c_str(), ctx->device);

    GGML_UNUSED(dev);
}

// ask the server about the whole graph in a single round trip, unless every node already has an answer
static void ggml_backend_rpc_device_supports_op_prefetch(ggml_backend_dev_t dev, const struct ggml_cgraph * graph) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;
    auto dispatcher = get_dispatcher(ctx->endpoint);
    if (dispatcher == nullptr) {
        return;
    }

    std::vector<uint64_t> keys(graph->n_nodes);
    bool all_cached = true;
    {
        std::lock_guard<std::mutex> lock(ctx->supports_op_mutex);
        for (int i = 0; i < graph->n_nodes; i++) {
            keys[i] = op_layout_key(graph->nodes[i]);
            all_cached = all_cached && ctx->supports_op_cache.count(keys[i]) > 0;
        }
    }
    if (all_cached) {
        return;
    }

    rpc_writer writer = serialize_graph(ctx->device, graph, dispatcher.get());
    std::vector<uint8_t> response(graph->n_nodes);
    dispatcher->send(RPC_CMD_SUPPORTS_OP, writer.data(), writer.size(), nullptr, 0, response.data(), response.size());

    std::lock_guard<std::mutex> lock(ctx->supports_op_mutex);
    for (int i = 0; i < graph->n_nodes; i++) {
        ctx->supports_op_cache[keys[i]] = response[i] != 0;
    }
}

// cached answer if the layout was seen, else ask the server about this op
static bool ggml_backend_rpc_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;
    const uint64_t key = op_layout_key(op);
    {
        std::lock_guard<std::mutex> lock(ctx->supports_op_mutex);
        auto it = ctx->supports_op_cache.find(key);
        if (it != ctx->supports_op_cache.end()) {
            return it->second;
        }
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_graph_overhead_custom(1, false),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    if (ctx_ptr == nullptr) {
        return false;
    }
    ggml_cgraph * graph = ggml_new_graph_custom(ctx_ptr.get(), 1, false);
    // TODO: consider adding a dedicated single-op command to avoid the const_cast here
    ggml_graph_add_node(graph, const_cast<ggml_tensor *>(op));
    ggml_backend_rpc_device_supports_op_prefetch(dev, graph);

    std::lock_guard<std::mutex> lock(ctx->supports_op_mutex);
    auto it = ctx->supports_op_cache.find(key);
    return it != ctx->supports_op_cache.end() && it->second;
}

// called once per graph before scheduling; fetch everything we will need from the server
static void ggml_backend_rpc_device_graph_preprocess(ggml_backend_dev_t dev, const struct ggml_cgraph * graph) {
    ggml_backend_rpc_device_supports_op_prefetch(dev, graph);
}

static bool ggml_backend_rpc_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    if (!buft || buft->iface.get_name != ggml_backend_rpc_buffer_type_name) {
        return false;
    }
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    ggml_backend_rpc_device_context * dev_ctx = (ggml_backend_rpc_device_context *)dev->context;
    return buft_ctx->endpoint == dev_ctx->endpoint && buft_ctx->device == dev_ctx->device;
}

static ggml_backend_event_t ggml_backend_rpc_device_event_new(ggml_backend_dev_t dev) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;
    auto dispatcher = get_dispatcher(ctx->endpoint);
    if (dispatcher == nullptr) {
        return nullptr;
    }
    return dispatcher->event_new(dev);
}

static void ggml_backend_rpc_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;
    auto dispatcher = get_dispatcher(ctx->endpoint);
    if (dispatcher == nullptr) {
        return;
    }
    dispatcher->event_free(event);
}

static void ggml_backend_rpc_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;
    auto dispatcher = get_dispatcher(ctx->endpoint);
    if (dispatcher == nullptr) {
        return;
    }
    dispatcher->event_synchronize(event);
}

static const struct ggml_backend_device_i ggml_backend_rpc_device_i = {
    /* .get_name             = */ ggml_backend_rpc_device_get_name,
    /* .get_description      = */ ggml_backend_rpc_device_get_description,
    /* .get_memory           = */ ggml_backend_rpc_device_get_memory,
    /* .get_type             = */ ggml_backend_rpc_device_get_type,
    /* .get_props            = */ ggml_backend_rpc_device_get_props,
    /* .init_backend         = */ ggml_backend_rpc_device_init,
    /* .get_buffer_type      = */ ggml_backend_rpc_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ NULL,
    /* .supports_op          = */ ggml_backend_rpc_device_supports_op,
    /* .supports_buft        = */ ggml_backend_rpc_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ ggml_backend_rpc_device_event_new,
    /* .event_free           = */ ggml_backend_rpc_device_event_free,
    /* .event_synchronize    = */ ggml_backend_rpc_device_event_synchronize,
};

// backend reg interface

struct ggml_backend_rpc_reg_context {
    std::string                     name;
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_rpc_reg_get_name(ggml_backend_reg_t reg) {
    ggml_backend_rpc_reg_context * ctx = (ggml_backend_rpc_reg_context *)reg->context;
    return ctx ? ctx->name.c_str() : "RPC";
}

static size_t ggml_backend_rpc_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_rpc_reg_context * ctx = (ggml_backend_rpc_reg_context *)reg->context;
    return ctx ? ctx->devices.size() : 0;
}

static ggml_backend_dev_t ggml_backend_rpc_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_rpc_reg_context * ctx = (ggml_backend_rpc_reg_context *)reg->context;
    if (ctx == nullptr) {
        GGML_ABORT("The RPC backend does not have enumerated devices - use ggml_backend_rpc_add_server instead");
    } else {
        GGML_ASSERT(index < ctx->devices.size());
        return ctx->devices[index];
    }
}

// Pairwise allreduce between two RPC servers over a direct server-to-server connection.
// The client only sends fire-and-forget COMM_ALLREDUCE commands; the tensor data is
// exchanged between the servers and never passes through the client.
struct ggml_backend_rpc_comm_context {
    struct rank_info {
        std::string                     endpoint;
        uint32_t                        device;
        std::shared_ptr<rpc_dispatcher> dispatcher;
    };
    std::vector<rank_info> ranks;
};

static void ggml_backend_rpc_comm_free(void * comm_ctx_v) {
    ggml_backend_rpc_comm_context * comm_ctx = (ggml_backend_rpc_comm_context *) comm_ctx_v;
    if (comm_ctx == nullptr) {
        return;
    }
    for (const auto & rank : comm_ctx->ranks) {
        rank.dispatcher->call<RPC_CMD_COMM_FREE>({ rank.device });
        rank.dispatcher->busy_spin_release();
    }
    delete comm_ctx;
}

static void * ggml_backend_rpc_comm_init(ggml_backend_t * backends, size_t n_backends) {
    if (n_backends < 2 || std::getenv("GGML_RPC_NO_COMM") != nullptr) {
        return nullptr;
    }
    std::vector<ggml_backend_rpc_comm_context::rank_info> ranks;
    ranks.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_rpc(backends[i])) {
            return nullptr;
        }
        ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *) backends[i]->context;
        // one rank per endpoint: a server processes its socket sequentially, so a second
        // COMM_INIT on the same connection would deadlock behind the first
        for (const auto & rank : ranks) {
            if (rank.endpoint == rpc_ctx->endpoint) {
                LOG_WARN("%s: multiple ranks on endpoint %s are not supported\n", __func__, rpc_ctx->endpoint.c_str());
                return nullptr;
            }
        }
        ranks.push_back({rpc_ctx->endpoint, rpc_ctx->device, rpc_ctx->dispatcher});
    }

    // TODO: simplify this logic
    // rank 1 connects to rank 0 on its serving host; endpoints must be mutually reachable
    // (e.g. do not bind the servers to 127.0.0.1 when they run on different machines)
    std::string host0;
    int port0;
    if (!parse_endpoint(ranks[0].endpoint, host0, port0)) {
        return nullptr;
    }
    const uint32_t comm_port = (uint32_t) port0 + 1000;
    if (host0.size() >= 64) {
        return nullptr;
    }

    for (const auto & rank : ranks) {
        rank.dispatcher->busy_spin_acquire();
    }

    // Send all init requests before reading any response: rank 0 blocks in accept
    // until rank 1 has connected.
    std::vector<rpc_msg_comm_init_rsp> responses(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        rpc_msg_comm_init_req request = {};
        request.device = ranks[i].device;
        request.rank   = (uint32_t) i;
        request.world  = (uint32_t) n_backends;
        request.port   = comm_port;
        if (i > 0) {
            memcpy(request.host, host0.c_str(), host0.size());
        }
        ranks[i].dispatcher->call_async<RPC_CMD_COMM_INIT>(request, &responses[i]);
    }
    for (size_t i = 0; i < n_backends; i++) {
        ranks[i].dispatcher->synchronize();
    }
    bool ok = true;
    for (size_t i = 0; i < n_backends; i++) {
        if (!responses[i].ok) {
            LOG_WARN("%s: rank %zu (%s) failed to initialize\n", __func__, i, ranks[i].endpoint.c_str());
            ok = false;
        }
    }
    if (!ok) {
        for (const auto & rank : ranks) {
            rank.dispatcher->busy_spin_release();
        }
        return nullptr;
    }
    LOG_INFO("%s: pairwise communicator initialized (%s <-> %s)\n", __func__,
             ranks[0].endpoint.c_str(), ranks[1].endpoint.c_str());
    return new ggml_backend_rpc_comm_context{std::move(ranks)};
}

static bool ggml_backend_rpc_comm_allreduce_tensor(void * comm_ctx_v, ggml_tensor ** tensors) {
    ggml_backend_rpc_comm_context * comm_ctx = (ggml_backend_rpc_comm_context *) comm_ctx_v;
    if (comm_ctx == nullptr) {
        return false;
    }
    const size_t n_ranks = comm_ctx->ranks.size();
    const int64_t ne = ggml_nelements(tensors[0]);
    if (ne == 0) {
        return true;
    }
    for (size_t i = 0; i < n_ranks; i++) {
        if (tensors[i] == nullptr || tensors[i]->type != GGML_TYPE_F32 || ggml_nelements(tensors[i]) != ne ||
                !ggml_is_contiguously_allocated(tensors[i]) ||
                tensors[i]->buffer == nullptr || !ggml_backend_buffer_is_rpc(tensors[i]->buffer)) {
            return false;
        }
        // a rank with a disabled node has garbage in its partial and must contribute zeros,
        // which only the fallback path handles
        if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
    }
    for (size_t i = 0; i < n_ranks; i++) {
        comm_ctx->ranks[i].dispatcher->call_async<RPC_CMD_COMM_ALLREDUCE>({ comm_ctx->ranks[i].device, serialize_tensor(tensors[i]) });
    }
    return true;
}

static void * ggml_backend_rpc_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    if (std::strcmp(name, "ggml_backend_rpc_add_server") == 0) {
        return (void *)ggml_backend_rpc_add_server;
    }
    if (std::strcmp(name, "ggml_backend_rpc_start_server") == 0) {
        return (void *)ggml_backend_rpc_start_server;
    }
    if (std::strcmp(name, "ggml_backend_rpc_start_server_ext") == 0) {
        return (void *)ggml_backend_rpc_start_server_ext;
    }
    if (std::strcmp(name, "ggml_backend_rpc_buffer_set_tensor_from_file") == 0) {
        return (void *)ggml_backend_rpc_buffer_set_tensor_from_file;
    }
    if (std::strcmp(name, "ggml_backend_rpc_buft_supports_set_tensor_file") == 0) {
        return (void *)ggml_backend_rpc_buft_supports_set_tensor_file;
    }
    if (std::strcmp(name, "ggml_backend_rpc_buft_endpoint") == 0) {
        return (void *)ggml_backend_rpc_buft_endpoint;
    }
    if (std::strcmp(name, "ggml_backend_rpc_buft_prepare_file_load") == 0) {
        return (void *)ggml_backend_rpc_buft_prepare_file_load;
    }
    if (std::strcmp(name, "ggml_backend_dev_graph_preprocess") == 0) {
        return (void *)ggml_backend_rpc_device_graph_preprocess;
    }
    if (std::strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_rpc_comm_init;
    }
    if (std::strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_rpc_comm_free;
    }
    if (std::strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_rpc_comm_allreduce_tensor;
    }
    return NULL;

    GGML_UNUSED(reg);
}

static const struct ggml_backend_reg_i ggml_backend_rpc_reg_i = {
    /* .get_name         = */ ggml_backend_rpc_reg_get_name,
    /* .get_device_count = */ ggml_backend_rpc_reg_get_device_count,
    /* .get_device       = */ ggml_backend_rpc_reg_get_device,
    /* .get_proc_address = */ ggml_backend_rpc_get_proc_address,
};

ggml_backend_reg_t ggml_backend_rpc_reg(void) {
    static struct ggml_backend_reg ggml_backend_rpc_reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_rpc_reg_i,
        /* .context     = */ NULL,
    };

    return &ggml_backend_rpc_reg;
}

static uint32_t ggml_backend_rpc_get_device_count(const char * endpoint) {
    auto dispatcher = get_dispatcher(endpoint);
    if (dispatcher == nullptr) {
        return 0;
    }
    rpc_msg_device_count_rsp response;
    dispatcher->send(RPC_CMD_DEVICE_COUNT, nullptr, 0, nullptr, 0, &response, sizeof(response));
    return response.device_count;
}

static const ggml_backend_reg_i ggml_backend_rpc_reg_interface = {
    /* .get_name          = */ ggml_backend_rpc_reg_get_name,
    /* .get_device_count  = */ ggml_backend_rpc_reg_get_device_count,
    /* .get_device        = */ ggml_backend_rpc_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_rpc_get_proc_address,
};

ggml_backend_reg_t ggml_backend_rpc_add_server(const char * endpoint) {
    static std::unordered_map<std::string, ggml_backend_reg_t> reg_map;
    static std::mutex mutex;
    static uint32_t dev_id = 0;
    std::lock_guard<std::mutex> lock(mutex);
    if (reg_map.find(endpoint) != reg_map.end()) {
        LOG_DBG3("[%s] endpoint %s already registered\n", __func__, endpoint);
        return reg_map[endpoint];
    }
    uint32_t dev_count = ggml_backend_rpc_get_device_count(endpoint);
    LOG_DBG2("[%s] endpoint: %s, device count: %u\n", __func__, endpoint, dev_count);
    if (dev_count == 0) {
        return nullptr;
    }
    ggml_backend_rpc_reg_context * ctx = new ggml_backend_rpc_reg_context;
    ctx->name = "RPC[" + std::string(endpoint) + "]";
    for (uint32_t ind = 0; ind < dev_count; ind++) {
        std::string dev_name = "RPC" + std::to_string(dev_id);
        std::string dev_desc = std::string(endpoint);
        ggml_backend_rpc_device_context * dev_ctx = new ggml_backend_rpc_device_context {
            /* .endpoint          = */ endpoint,
            /* .device            = */ ind,
            /* .name              = */ dev_name,
            /* .description       = */ dev_desc,
            /* .supports_op_mutex = */ {},
            /* .supports_op_cache = */ {},
        };

        ggml_backend_dev_t dev = new ggml_backend_device {
            /* .iface   = */ ggml_backend_rpc_device_i,
            /* .reg     = */ ggml_backend_rpc_reg(),
            /* .context = */ dev_ctx,
        };
        ctx->devices.push_back(dev);
        dev_id++;
    }
    ggml_backend_reg_t reg = new ggml_backend_reg {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_rpc_reg_interface,
        /* .context     = */ ctx
    };
    reg_map[endpoint] = reg;
    return reg;
}


GGML_BACKEND_DL_IMPL(ggml_backend_rpc_reg)
