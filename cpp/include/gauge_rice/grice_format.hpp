#pragma once

#include <cstdint>
#include <cstring>

namespace gauge_rice {

constexpr char GRICE_MAGIC[8] = {'G', 'R', 'I', 'C', '0', '0', '0', '1'};
constexpr uint32_t GRICE_VERSION = 1;

enum class GriceArchType : uint32_t {
    UFORMER_V4 = 1,
};

enum class GriceDType : uint32_t {
    FP32 = 0,
    BF16 = 1,
};

#pragma pack(push, 1)
struct GriceHeader {
    char     magic[8];
    uint32_t version;
    uint32_t arch_type;
    uint32_t M_modes;
    uint32_t d_model;
    uint32_t depth;
    uint32_t heads;
    uint32_t d_ff;
    uint32_t d_fine;
    uint32_t anchor_ape12;
    uint32_t n_ape;
    uint32_t n_tensors;
    uint32_t default_nu_post;
    uint32_t default_coarse_iters;
    float    ape_alpha;
    float    default_omega_sor;
    uint64_t n_params;
    uint64_t payload_fnv1a64;
    char     model_name[64];
    char     notes[96];
    uint32_t rope_mode;   // 0=none (EXP08), 1=axial, 2=plane2d, 3=phys_axial (EXP16A), 4=phys_plane2d
    uint8_t  reserved[8];
};
static_assert(sizeof(GriceHeader) == 256, "GriceHeader must be exactly 256 bytes");

struct GriceTensorEntry {
    char     name[64];
    uint32_t dtype;       // 0 = FP32, 1 = BF16
    uint32_t ndim;
    uint32_t shape[4];
    uint64_t byte_offset; // Offset from start of file (256-byte aligned)
    uint64_t byte_size;
    uint8_t  reserved[24];
};
static_assert(sizeof(GriceTensorEntry) == 128, "GriceTensorEntry must be exactly 128 bytes");
#pragma pack(pop)

inline uint64_t fnv1a64(const void* data, size_t len, uint64_t seed = 14695981039346656037ULL) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

} // namespace gauge_rice
