// Tail-biting Viterbi quantizer for NariQ tiles.
//
// Derived from exllamav3's `quantize_tiles_kernel` (exllamav3_ext/quant/quantize_tiles_kernel.cuh and
// codebook.cuh), MIT licensed, Copyright (c) 2025 Turboderp.  The trellis structure, the state
// convention, the two-pass ring closure, the half2 pairing of adjacent states and the incremental
// multiplier update are all theirs.  What changes here:
//
//   * the codebook.  EXL3's mul1 sums the four whole bytes of `state * 0x83DCD12D` and maps the sum
//     through fp16; NariQ sums the four bytes' top 6 bits and subtracts 126, giving the integer grid
//     [-126, 126].  Scored as `v / 128`, which is exact in fp16 and keeps the 256-step cost sum in
//     range -- an unscaled NariQ cost would overflow fp16, where EXL3's unit-variance codebook does not.
//   * only one codebook and only L = 256, so the (K, cb, L) instance tables collapse to a template on K.
//   * no dense sm_120 specialisation: sm_80 runs the generic kernel in exllamav3 too.
//
// Costs for K >= 2 live in shared memory (2 * (65536 >> K) halves); K = 1 keeps them in the caller's
// scratch.  The per-tile edge history is always in the caller's scratch: 256 * (65536 >> K) uint16.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cstdint>

#define NARIQ_MUL 0x83DCD12Du
#define H_INF __ushort_as_half(0x7c00)
#define RING 256
#define NT 512                      // threads per block; each step has (65536 >> K) / 2 half2 units
#define SHARED_COSTS_MIN_K 2
#define QUEUED_WAVES 4      // launches per host round trip, in resident waves

union half_uint16 { uint16_t as_uint16; half as_half; __device__ half_uint16(uint16_t u) : as_uint16(u) {} };

// grid value / 128 of the two states whose products are x0, x1.  (1024 + s) is exact in fp16 for
// s <= 252, 1/128 and 1150/128 are exact, so the result is exactly (s - 126) / 128.
__device__ __forceinline__ half2 decode_nariq_product_2(uint32_t x0, uint32_t x1)
{
    const uint32_t y0 = (x0 >> 2) & 0x3F3F3F3Fu;     // each byte's top 6 bits, in place
    const uint32_t y1 = (x1 >> 2) & 0x3F3F3F3Fu;
    const uint32_t s0 = __dp4a(y0, 0x01010101u, 0x6400u);   // 0x6400 -> 1024.0 as fp16 bits
    const uint32_t s1 = __dp4a(y1, 0x01010101u, 0x6400u);
    const half2 inv = __half2half2(__ushort_as_half(0x2000));   //  1 / 128
    const half2 bias = __half2half2(__ushort_as_half(0xC87E));  // -1150 / 128 = -8.984375
    half_uint16 h0((uint16_t) s0), h1((uint16_t) s1);
    return __hfma2(__halves2half2(h0.as_half, h1.as_half), inv, bias);
}

__device__ __forceinline__ half decode_nariq(uint32_t state)
{
    const uint32_t x = state * NARIQ_MUL;
    const uint32_t s = __dp4a((x >> 2) & 0x3F3F3F3Fu, 0x01010101u, 0x6400u);
    half_uint16 h((uint16_t) s);
    return __hfma(h.as_half, __ushort_as_half(0x2000), __ushort_as_half(0xC87E));
}

__device__ __forceinline__ uint32_t warp_min_u32(uint32_t value)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_min_sync(0xffffffff, value);
#else
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        value = min(value, __shfl_xor_sync(0xffffffff, value, offset));
    return value;
#endif
}

template <int K>
__global__ __launch_bounds__(NT, K == 6 ? 1 : 2)
void nariq_quantize_tiles_kernel
(
    const float* __restrict__ input_tiles_ptr,
    float* __restrict__ output_tiles_ptr,
    uint16_t* __restrict__ output_indices_ptr,
    half* __restrict__ temp_costs_ptr,
    uint16_t* __restrict__ temp_edges_ptr
)
{
    extern __shared__ uint8_t shbuf[];
    uint8_t* sh = shbuf;

    constexpr int NW = NT / 32;
    constexpr int Kr = 16 - K;
    constexpr int max_q = 1 << K;
    constexpr int edges = 65536 >> K;

    const int tile_idx = blockIdx.x;
    const int thread = threadIdx.x;
    const float* input_tile = input_tiles_ptr + RING * tile_idx;
    float* output_tile = output_tiles_ptr + RING * tile_idx;
    uint16_t* output_indices = output_indices_ptr + RING * tile_idx;
    uint16_t* temp_edges = temp_edges_ptr + (size_t) RING * edges * tile_idx;

    half* sh_input_tile = (half*) sh; sh += RING * sizeof(half);
    half* sh_min = (half*) sh; sh += 32 * sizeof(half);
    int* sh_idx = (int*) sh; sh += 32 * sizeof(int);
    (void) sh_min;

    half* temp_costs = K >= SHARED_COSTS_MIN_K ? (half*) sh : temp_costs_ptr + (size_t) 2 * edges * tile_idx;
    half* temp_costs_inc = temp_costs + edges;

    for (int i = thread; i < RING; i += NT) sh_input_tile[i] = __float2half_rn(input_tile[i]);
    __syncthreads();

    auto ring = [&](int i, int roll) { int ri = i + roll; return ri >= RING ? ri - RING : ri; };

    // One trellis step over every out-edge.  FIRST peels position 0 (no incoming cost, and the
    // closing pass's boundary constraint), exactly as exllamav3's kernel does, so the hot loop carries
    // no branch on the step index.
    auto step = [&](int ri, int pre_state, bool first)
    {
        half* t = temp_costs;
        temp_costs = temp_costs_inc;
        temp_costs_inc = t;
        const half* prev = temp_costs_inc;

        for (int out_edge_idx = 2 * thread; out_edge_idx < edges; out_edge_idx += 2 * NT)
        {
            const half2 w2 = __half2half2(sh_input_tile[ri]);
            int in_edge_idx = out_edge_idx >> K;
            uint32_t product0 = out_edge_idx * NARIQ_MUL;
            uint32_t product1 = product0 + NARIQ_MUL;
            half2 decoded2 = decode_nariq_product_2(product0, product1);
            half2 dh2 = __hsub2(decoded2, w2);
            half2 min_err2;
            int min_in_edge0 = in_edge_idx;
            int min_in_edge1 = in_edge_idx;
            if (first)
            {
                min_err2 = __hmul2(dh2, dh2);
                if (pre_state >= 0 && in_edge_idx != pre_state) min_err2 = __half2half2(H_INF);
                #pragma unroll
                for (int q = 1; q < max_q; ++q)
                {
                    const int state0 = (q << Kr) | out_edge_idx;
                    in_edge_idx = state0 >> K;
                    constexpr uint32_t product_step = NARIQ_MUL << Kr;
                    product0 += product_step;
                    product1 += product_step;
                    decoded2 = decode_nariq_product_2(product0, product1);
                    dh2 = __hsub2(decoded2, w2);
                    half2 err2 = __hmul2(dh2, dh2);
                    if (pre_state >= 0 && in_edge_idx != pre_state) err2 = __half2half2(H_INF);
                    if (__hlt(__low2half(err2), __low2half(min_err2)))
                    {
                        min_err2 = __halves2half2(__low2half(err2), __high2half(min_err2));
                        min_in_edge0 = in_edge_idx;
                    }
                    if (__hlt(__high2half(err2), __high2half(min_err2)))
                    {
                        min_err2 = __halves2half2(__low2half(min_err2), __high2half(err2));
                        min_in_edge1 = in_edge_idx;
                    }
                }
            }
            else
            {
                min_err2 = __hfma2(dh2, dh2, __half2half2(prev[in_edge_idx]));
                #pragma unroll
                for (int q = 1; q < max_q; ++q)
                {
                    const int state0 = (q << Kr) | out_edge_idx;
                    in_edge_idx = state0 >> K;
                    constexpr uint32_t product_step = NARIQ_MUL << Kr;
                    product0 += product_step;
                    product1 += product_step;
                    decoded2 = decode_nariq_product_2(product0, product1);
                    dh2 = __hsub2(decoded2, w2);
                    half2 err2 = __hfma2(dh2, dh2, __half2half2(prev[in_edge_idx]));
                    if (__hlt(__low2half(err2), __low2half(min_err2)))
                    {
                        min_err2 = __halves2half2(__low2half(err2), __high2half(min_err2));
                        min_in_edge0 = in_edge_idx;
                    }
                    if (__hlt(__high2half(err2), __high2half(min_err2)))
                    {
                        min_err2 = __halves2half2(__low2half(min_err2), __high2half(err2));
                        min_in_edge1 = in_edge_idx;
                    }
                }
            }

            reinterpret_cast<half2*>(temp_costs)[out_edge_idx >> 1] = min_err2;
            // the first pass only traces back to position 0, so its history for the rolled second
            // half (ri >= RING / 2) is never read
            if (pre_state >= 0 || ri < RING / 2)
            {
                temp_edges[edges * ri + out_edge_idx] = (uint16_t) min_in_edge0;
                temp_edges[edges * ri + out_edge_idx + 1] = (uint16_t) min_in_edge1;
            }
        }
        __syncthreads();
    };

    auto forward = [&](int roll, int pre_state)
    {
        step(ring(0, roll), pre_state, true);
        for (int i = 1; i < RING; ++i) step(ring(i, roll), pre_state, false);
    };

    auto argmin_cost = [&]()
    {
        // the rank keeps the tie order independent of the block size, as in exllamav3: bit-reversed
        // warp, then bit-reversed lane, then increasing 1024-state stripe
        uint32_t best = 0x7c00ffffu;
        for (int e = thread; e < edges; e += NT)
        {
            unsigned v = e & 1023;
            unsigned rank = ((__brev(v >> 5) >> 27) << 10) | ((__brev(v & 31) >> 27) << 5) | (e >> 10);
            unsigned key = ((uint32_t) __half_as_ushort(temp_costs[e]) << 16) | rank;
            best = min(best, key);
        }
        best = warp_min_u32(best);
        if ((thread & 31) == 0) ((uint32_t*) sh_idx)[thread >> 5] = best;
        __syncthreads();
        if (thread < 32)
        {
            best = thread < NW ? ((uint32_t*) sh_idx)[thread] : 0x7c00ffffu;
            best = warp_min_u32(best);
        }
        unsigned rank = best & 65535;
        unsigned v = ((__brev(rank >> 10) >> 27) << 5) | (__brev((rank >> 5) & 31) >> 27);
        return best >= 0x7c000000u ? 0 : (int) (((rank & 31) << 10) | v);
    };

    auto backward = [&](int roll, bool write, int edge)
    {
        if (thread == 0)
        {
            for (int i = RING - 1; i >= 0; --i)
            {
                const int ri = ring(i, roll);
                const int prev_edge = (int) temp_edges[edges * ri + edge];
                const int encoded = (prev_edge << K) | edge;
                edge = prev_edge;
                if (write)
                {
                    output_indices[ri] = (uint16_t) encoded;
                    output_tile[ri] = __half2float(decode_nariq((uint32_t) encoded));
                }
                else if (ri == 0) break;
            }
            sh_idx[0] = edge;
        }
        __syncthreads();
        return sh_idx[0];
    };

    forward(RING / 2, -1);
    int end_state = backward(RING / 2, false, argmin_cost());
    forward(0, end_state);
    backward(0, true, end_state);
}

typedef void (*fp_kernel)(const float*, float*, uint16_t*, half*, uint16_t*);

static fp_kernel kernel_for(int bits)
{
    switch (bits)
    {
        case 1: return nariq_quantize_tiles_kernel<1>;
        case 2: return nariq_quantize_tiles_kernel<2>;
        case 3: return nariq_quantize_tiles_kernel<3>;
        case 4: return nariq_quantize_tiles_kernel<4>;
        case 5: return nariq_quantize_tiles_kernel<5>;
        case 6: return nariq_quantize_tiles_kernel<6>;
        default: TORCH_CHECK(false, "bits must be 1..6, got ", bits); return nullptr;
    }
}

static int shared_bytes(int bits)
{
    const int edges = 65536 >> bits;
    return (bits >= SHARED_COSTS_MIN_K ? 2 * edges * (int) sizeof(half) : 0)
           + RING * (int) sizeof(half) + 32 * (int) sizeof(half) + 32 * (int) sizeof(int);
}

// (resident tiles per wave, shared bytes, history uint16 per tile, cost halves per tile) for one bitrate
std::vector<int64_t> nariq_scratch(int64_t device, int64_t bits)
{
    const c10::cuda::CUDAGuard guard((c10::DeviceIndex) device);
    const int edges = 65536 >> bits;
    const int shmem = shared_bytes((int) bits);
    auto kernel = kernel_for((int) bits);
    C10_CUDA_CHECK(cudaFuncSetAttribute((const void*) kernel,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, shmem));
    int blocks_per_sm = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, (const void*) kernel,
                                                                 NT, shmem));
    const auto* props = at::cuda::getDeviceProperties((int) device);
    return {(int64_t) blocks_per_sm * props->multiProcessorCount, shmem,
            (int64_t) RING * edges, bits >= SHARED_COSTS_MIN_K ? 0 : (int64_t) 2 * edges};
}

void nariq_quantize_tiles(at::Tensor input_tiles, at::Tensor output_tiles, at::Tensor output_indices,
                          at::Tensor temp_costs, at::Tensor temp_edges, int64_t bits)
{
    const at::cuda::OptionalCUDAGuard guard(input_tiles.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(input_tiles.dim() == 2 && input_tiles.size(1) == RING, "input_tiles must be (T, 256)");
    TORCH_CHECK(input_tiles.scalar_type() == at::kFloat, "input_tiles must be float32");
    TORCH_CHECK(output_tiles.sizes() == input_tiles.sizes() && output_tiles.scalar_type() == at::kFloat,
                "output_tiles must match input_tiles and be float32");
    TORCH_CHECK(output_indices.sizes() == input_tiles.sizes() && output_indices.scalar_type() == at::kShort,
                "output_indices must match input_tiles and be int16");
    TORCH_CHECK(temp_costs.scalar_type() == at::kHalf && temp_edges.scalar_type() == at::kShort,
                "scratch dtypes must be (half, int16)");
    for (const auto& t : {input_tiles, output_tiles, output_indices, temp_costs, temp_edges})
        TORCH_CHECK(t.is_contiguous() && t.device() == input_tiles.device(), "tensors must share a device and be contiguous");

    const int edges = 65536 >> bits;
    const int64_t num_tiles = input_tiles.size(0);
    if (!num_tiles) return;
    auto scratch = nariq_scratch(input_tiles.device().index(), bits);
    const int64_t resident = scratch[0];
    const int shmem = (int) scratch[1];
    int64_t batch = temp_edges.numel() / ((int64_t) RING * edges);
    if (bits < SHARED_COSTS_MIN_K)
        batch = std::min(batch, temp_costs.numel() / (2 * (int64_t) edges));
    // More than one resident wave per launch: the blocks queue, but each launch costs a host round
    // trip, and a whole-model run makes hundreds of thousands of them.  The scratch is per tile, so
    // the only limit is what the caller allocated.
    batch = std::min(batch, resident * QUEUED_WAVES);
    TORCH_CHECK(batch > 0, "scratch must hold at least one tile");

    auto kernel = kernel_for((int) bits);
    for (int64_t start = 0; start < num_tiles; start += batch)
    {
        const int bsz = (int) std::min(batch, num_tiles - start);
        kernel<<<bsz, NT, shmem, stream>>>
        (
            input_tiles.data_ptr<float>() + RING * start,
            output_tiles.data_ptr<float>() + RING * start,
            (uint16_t*) output_indices.data_ptr<int16_t>() + RING * start,
            (half*) temp_costs.data_ptr(),
            (uint16_t*) temp_edges.data_ptr<int16_t>()
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

// the 65536-entry grid, for tests: value(state) * 128 must equal nariq.format.codebook()
at::Tensor nariq_codebook(at::Tensor out);

__global__ void nariq_codebook_kernel(float* out)
{
    const int state = blockIdx.x * blockDim.x + threadIdx.x;
    out[state] = __half2float(decode_nariq((uint32_t) state));
}

at::Tensor nariq_codebook(at::Tensor out)
{
    const at::cuda::OptionalCUDAGuard guard(out.device());
    TORCH_CHECK(out.numel() == 65536 && out.scalar_type() == at::kFloat && out.is_contiguous(),
                "codebook output must be a contiguous float32 tensor of 65536 entries");
    nariq_codebook_kernel<<<256, 256, 0, at::cuda::getCurrentCUDAStream().stream()>>>(out.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("quantize_tiles", &nariq_quantize_tiles, "NariQ tail-biting Viterbi over 16x16 tiles");
    m.def("scratch", &nariq_scratch, "(resident tiles, shared bytes, history uint16/tile, cost halves/tile)");
    m.def("codebook", &nariq_codebook, "the 65536-entry grid / 128, as the kernel computes it");
}
