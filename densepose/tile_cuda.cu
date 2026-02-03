#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <vector>
#include <limits>

#ifndef C10_CUDA_KERNEL_LAUNCH_CHECK
#define C10_CUDA_KERNEL_LAUNCH_CHECK() \
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, cudaGetErrorString(cudaGetLastError()))
#endif

// Tune here
static constexpr int TILE = 16;     // 16x16 pixels per tile
static constexpr int BLOCK_TRIS = 256; // optional: load tri ids in chunks (small shared)

__device__ __forceinline__ float edge_fn(float ax, float ay, float bx, float by, float px, float py) {
    return (px - ax) * (by - ay) - (py - ay) * (bx - ax);
}
__device__ __forceinline__ float ndc_to_px(float x_ndc, int W) {
    return (x_ndc * 0.5f + 0.5f) * (float)(W - 1);
}
__device__ __forceinline__ float ndc_to_py(float y_ndc, int H) {
    return (1.0f - (y_ndc * 0.5f + 0.5f)) * (float)(H - 1);
}
__device__ __forceinline__ int clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// 1) count triangles per tile
__global__ void bin_count_kernel(
    const float* __restrict__ v, // [B,M,3,3]
    int* __restrict__ tile_cnt,  // [B,T]
    int B, int M, int H, int W, int tiles_x, int tiles_y
){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * M;
    if (tid >= total) return;
    int b = tid / M;
    int tri = tid - b * M;

    const float* vt = v + ((size_t)b * (size_t)M + (size_t)tri) * 9;

    float x0 = ndc_to_px(vt[0], W), y0 = ndc_to_py(vt[1], H);
    float x1 = ndc_to_px(vt[3], W), y1 = ndc_to_py(vt[4], H);
    float x2 = ndc_to_px(vt[6], W), y2 = ndc_to_py(vt[7], H);

    float minx_f = fminf(x0, fminf(x1, x2));
    float maxx_f = fmaxf(x0, fmaxf(x1, x2));
    float miny_f = fminf(y0, fminf(y1, y2));
    float maxy_f = fmaxf(y0, fmaxf(y1, y2));

    int minx = clampi((int)floorf(minx_f), 0, W-1);
    int maxx = clampi((int)ceilf (maxx_f), 0, W-1);
    int miny = clampi((int)floorf(miny_f), 0, H-1);
    int maxy = clampi((int)ceilf (maxy_f), 0, H-1);
    if (minx > maxx || miny > maxy) return;

    int tx0 = clampi(minx / TILE, 0, tiles_x - 1);
    int tx1 = clampi(maxx / TILE, 0, tiles_x - 1);
    int ty0 = clampi(miny / TILE, 0, tiles_y - 1);
    int ty1 = clampi(maxy / TILE, 0, tiles_y - 1);

    int T = tiles_x * tiles_y;
    int base = b * T;
    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            atomicAdd(tile_cnt + base + ty * tiles_x + tx, 1);
        }
    }
}

// 2) batch_tot[b] = tile_off[b,T-1] + tile_cnt[b,T-1]
__global__ void compute_batch_tot_kernel(
    const int* __restrict__ tile_cnt,
    const int* __restrict__ tile_off,
    int* __restrict__ batch_tot,
    int B, int T
){
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int idx = b * T + (T - 1);
    batch_tot[b] = tile_off[idx] + tile_cnt[idx];
}

// 3) init tile_wptr = tile_off + batch_base[b]
__global__ void init_wptr_kernel(
    const int* __restrict__ tile_off,
    const int* __restrict__ batch_base,
    int* __restrict__ tile_wptr,
    int B, int T
){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = B * T;
    if (idx >= n) return;
    int b = idx / T;
    tile_wptr[idx] = tile_off[idx] + batch_base[b];
}

// 4) fill tile_tris (packed global)
__global__ void bin_fill_kernel(
    const float* __restrict__ v,
    int* __restrict__ tile_wptr, // NOTE: mutated by atomicAdd
    int* __restrict__ tile_tris,
    int B, int M, int H, int W, int tiles_x, int tiles_y
){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * M;
    if (tid >= total) return;
    int b = tid / M;
    int tri = tid - b * M;

    const float* vt = v + ((size_t)b * (size_t)M + (size_t)tri) * 9;

    float x0 = ndc_to_px(vt[0], W), y0 = ndc_to_py(vt[1], H);
    float x1 = ndc_to_px(vt[3], W), y1 = ndc_to_py(vt[4], H);
    float x2 = ndc_to_px(vt[6], W), y2 = ndc_to_py(vt[7], H);

    float minx_f = fminf(x0, fminf(x1, x2));
    float maxx_f = fmaxf(x0, fmaxf(x1, x2));
    float miny_f = fminf(y0, fminf(y1, y2));
    float maxy_f = fmaxf(y0, fmaxf(y1, y2));

    int minx = clampi((int)floorf(minx_f), 0, W-1);
    int maxx = clampi((int)ceilf (maxx_f), 0, W-1);
    int miny = clampi((int)floorf(miny_f), 0, H-1);
    int maxy = clampi((int)ceilf (maxy_f), 0, H-1);
    if (minx > maxx || miny > maxy) return;

    int tx0 = clampi(minx / TILE, 0, tiles_x - 1);
    int tx1 = clampi(maxx / TILE, 0, tiles_x - 1);
    int ty0 = clampi(miny / TILE, 0, tiles_y - 1);
    int ty1 = clampi(maxy / TILE, 0, tiles_y - 1);

    int T = tiles_x * tiles_y;
    int base = b * T;

    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            int tile = base + ty * tiles_x + tx;
            int pos = atomicAdd(tile_wptr + tile, 1);
            tile_tris[pos] = tri;
        }
    }
}

// Raster: 1 block per tile, 1 thread per pixel
__global__ void raster_tile_kernel(
    const float* __restrict__ v,
    const float* __restrict__ vc,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ tile_off,
    const int* __restrict__ batch_base,
    const int* __restrict__ tile_tris,
    float* __restrict__ front_d,
    float* __restrict__ back_d,
    float* __restrict__ front_c,
    float* __restrict__ back_c,
    int* __restrict__ front_fid,
    int* __restrict__ back_fid,
    float* __restrict__ front_bary,
    float* __restrict__ back_bary,
    int B, int M, int H, int W, int tiles_x, int tiles_y
){
    int tx = blockIdx.x;
    int ty = blockIdx.y;
    int b  = blockIdx.z;

    int lx = threadIdx.x;
    int ly = threadIdx.y;

    int px = tx * TILE + lx;
    int py = ty * TILE + ly;
    if (px >= W || py >= H) return;

    int T = tiles_x * tiles_y;
    int tile_id = b * T + ty * tiles_x + tx;

    int start = tile_off[tile_id] + batch_base[b];
    int count = tile_cnt[tile_id];
    int end   = start + count;

    int pix_id = (b * H + py) * W + px;
    int pix_c0 = pix_id * 3;

    float fz = front_d[pix_id];
    float bz = back_d[pix_id];

    float fcr = front_c[pix_c0 + 0];
    float fcg = front_c[pix_c0 + 1];
    float fcb = front_c[pix_c0 + 2];

    float bcr = back_c[pix_c0 + 0];
    float bcg = back_c[pix_c0 + 1];
    float bcb = back_c[pix_c0 + 2];

    int fid_f = front_fid[pix_id];
    int fid_b = back_fid[pix_id];

    float bf0 = front_bary[pix_c0 + 0];
    float bf1 = front_bary[pix_c0 + 1];
    float bf2 = front_bary[pix_c0 + 2];

    float bb0 = back_bary[pix_c0 + 0];
    float bb1 = back_bary[pix_c0 + 1];
    float bb2 = back_bary[pix_c0 + 2];

    float x = (float)px + 0.5f;
    float y = (float)py + 0.5f;

    // Robustness knobs (pixel space)
    const float eps  = 1e-4f; // inside tolerance (reduce cracks)
    const float aeps = 1e-8f; // degenerate area

    const float* v_b  = v  + (size_t)b * (size_t)M * 9;
    const float* vc_b = vc + (size_t)b * (size_t)M * 9;

    // Optional: shared cache for tri ids
    __shared__ int tri_s[BLOCK_TRIS];

    for (int base = start; base < end; base += BLOCK_TRIS) {
        int chunk = min(BLOCK_TRIS, end - base);

        // load tri ids into shared
        int lane = (threadIdx.y * blockDim.x + threadIdx.x);
        if (lane < chunk) tri_s[lane] = tile_tris[base + lane];
        __syncthreads();

        for (int k = 0; k < chunk; ++k) {
            int tri = tri_s[k];
            if (tri < 0 || tri >= M) continue;

            const float* vt  = v_b  + (size_t)tri * 9;
            const float* vct = vc_b + (size_t)tri * 9;

            float x0 = ndc_to_px(vt[0], W), y0 = ndc_to_py(vt[1], H);
            float x1 = ndc_to_px(vt[3], W), y1 = ndc_to_py(vt[4], H);
            float x2 = ndc_to_px(vt[6], W), y2 = ndc_to_py(vt[7], H);

            float area = edge_fn(x0, y0, x1, y1, x2, y2);
            if (!isfinite(area) || fabsf(area) < aeps) continue;

            float e0 = edge_fn(x1, y1, x2, y2, x, y);
            float e1 = edge_fn(x2, y2, x0, y0, x, y);
            float e2 = edge_fn(x0, y0, x1, y1, x, y);

            bool inside = (area > 0)
                ? (e0 >= -eps && e1 >= -eps && e2 >= -eps)
                : (e0 <=  eps && e1 <=  eps && e2 <=  eps);
            if (!inside) continue;

            float invA = 1.0f / area;
            float a0 = e0 * invA;
            float a1 = e1 * invA;
            float a2 = e2 * invA;

            float z = a0 * vt[2] + a1 * vt[5] + a2 * vt[8];
            if (!isfinite(z)) continue;

            float cr = a0 * vct[0] + a1 * vct[3] + a2 * vct[6];
            float cg = a0 * vct[1] + a1 * vct[4] + a2 * vct[7];
            float cb = a0 * vct[2] + a1 * vct[5] + a2 * vct[8];

            if (z < fz) {
                fz = z; fcr = cr; fcg = cg; fcb = cb;
                fid_f = tri;
                bf0 = a0; bf1 = a1; bf2 = a2;
            }
            if (z > bz) {
                bz = z; bcr = cr; bcg = cg; bcb = cb;
                fid_b = tri;
                bb0 = a0; bb1 = a1; bb2 = a2;
            }
        }
        __syncthreads();
    }

    front_d[pix_id] = fz;
    back_d[pix_id]  = bz;

    front_c[pix_c0+0] = fcr;
    front_c[pix_c0+1] = fcg;
    front_c[pix_c0+2] = fcb;

    back_c[pix_c0+0] = bcr;
    back_c[pix_c0+1] = bcg;
    back_c[pix_c0+2] = bcb;

    front_fid[pix_id] = fid_f;
    back_fid[pix_id]  = fid_b;

    front_bary[pix_c0+0] = bf0;
    front_bary[pix_c0+1] = bf1;
    front_bary[pix_c0+2] = bf2;

    back_bary[pix_c0+0] = bb0;
    back_bary[pix_c0+1] = bb1;
    back_bary[pix_c0+2] = bb2;
}

// CUB temp query
int64_t get_cub_temp_bytes(int64_t n) {
    void* temp = nullptr;
    size_t bytes = 0;
    int* in = nullptr;
    int* out = nullptr;
    cub::DeviceScan::ExclusiveSum(temp, bytes, in, out, (int)n);
    return (int64_t)bytes;
}

int64_t get_tiles_count(int64_t res, int64_t tile) {
    int64_t tiles_x = (res + tile - 1) / tile;
    int64_t tiles_y = (res + tile - 1) / tile;
    return tiles_x * tiles_y;
}

std::vector<int64_t> get_tiles_xy(int64_t res, int64_t tile) {
    int64_t tiles_x = (res + tile - 1) / tile;
    int64_t tiles_y = (res + tile - 1) / tile;
    return {tiles_x, tiles_y, tiles_x * tiles_y};
}

// wrapper: scan int32 using user-provided cub_tmp
static inline void cub_exscan_i32(void* temp, size_t temp_bytes, const int* in, int* out, int n, cudaStream_t stream) {
    cub::DeviceScan::ExclusiveSum(temp, temp_bytes, in, out, n, stream);
}

static inline void init_outputs(float* front_d, float* back_d, float* front_c, float* back_c, int64_t n_pix, cudaStream_t stream) {
    // front_d = +inf, back_d = -inf, colors = 0
    // Use cudaMemset for colors, and a kernel for inf init.
    // (memset can't set inf)
}

__global__ void init_depth_kernel(float* front_d, float* back_d, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    front_d[i] = INFINITY;
    back_d[i]  = -INFINITY;
}

std::vector<torch::Tensor> tile_cuda_static_render(
    torch::Tensor v, torch::Tensor vc, int64_t res,
    torch::Tensor tile_cnt, torch::Tensor tile_off, torch::Tensor tile_wptr,
    torch::Tensor tile_tris, torch::Tensor batch_tot, torch::Tensor batch_base,
    torch::Tensor cub_tmp
){
    const int B = (int)v.size(0);
    const int M = (int)v.size(1);
    const int H = (int)res;
    const int W = (int)res;

    auto xy = get_tiles_xy(res, TILE);
    const int tiles_x = (int)xy[0];
    const int tiles_y = (int)xy[1];
    const int T = (int)xy[2];

    TORCH_CHECK(tile_cnt.size(1) == T, "tile_cnt must be [B,T] with T=ceil(res/TILE)^2");

    cudaStream_t stream = at::cuda::getDefaultCUDAStream();
    void* temp = (void*)cub_tmp.data_ptr<uint8_t>();
    size_t temp_bytes = (size_t)cub_tmp.numel();

    // 0) reset tile_cnt
    tile_cnt.zero_();

    // 1) count
    {
        int threads = 256;
        int blocks = (B * M + threads - 1) / threads;
        bin_count_kernel<<<blocks, threads, 0, stream>>>(
            v.data_ptr<float>(),
            tile_cnt.data_ptr<int>(),
            B, M, H, W, tiles_x, tiles_y
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // 2) per-batch scan tile_cnt -> tile_off
    for (int b = 0; b < B; ++b) {
        const int* in = tile_cnt.data_ptr<int>() + b * T;
        int* out      = tile_off.data_ptr<int>() + b * T;
        cub_exscan_i32(temp, temp_bytes, in, out, T, stream);
    }

    // 3) batch_tot[b]
    {
        int threads = 128;
        int blocks = (B + threads - 1) / threads;
        compute_batch_tot_kernel<<<blocks, threads, 0, stream>>>(
            tile_cnt.data_ptr<int>(),
            tile_off.data_ptr<int>(),
            batch_tot.data_ptr<int>(),
            B, T
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // 4) scan batch_tot -> batch_base
    cub_exscan_i32(temp, temp_bytes, batch_tot.data_ptr<int>(), batch_base.data_ptr<int>(), B, stream);

    // 5) capacity check (same style as你FOF static，用一次 .item<int>() 同步)
    int Kall = 0;
    if (B > 0) {
        int last_base = batch_base[B-1].item<int>();
        int last_tot  = batch_tot[B-1].item<int>();
        Kall = last_base + last_tot;
    }
    TORCH_CHECK((int64_t)tile_tris.numel() >= (int64_t)Kall,
        "tile_tris capacity too small: need ", Kall, " but got ", tile_tris.numel(),
        ". Increase Kmax."
    );

    // 6) init wptr
    {
        int threads = 256;
        int n = B * T;
        int blocks = (n + threads - 1) / threads;
        init_wptr_kernel<<<blocks, threads, 0, stream>>>(
            tile_off.data_ptr<int>(),
            batch_base.data_ptr<int>(),
            tile_wptr.data_ptr<int>(),
            B, T
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // 7) fill
    {
        int threads = 256;
        int blocks = (B * M + threads - 1) / threads;
        bin_fill_kernel<<<blocks, threads, 0, stream>>>(
            v.data_ptr<float>(),
            tile_wptr.data_ptr<int>(),
            tile_tris.data_ptr<int>(),
            B, M, H, W, tiles_x, tiles_y
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // 8) outputs (alloc inside)
    auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(v.device());
    auto front_d = torch::empty({B, H, W}, fopts);
    auto back_d  = torch::empty({B, H, W}, fopts);
    auto front_c = torch::zeros({B, H, W, 3}, fopts);
    auto back_c  = torch::zeros({B, H, W, 3}, fopts);
    auto front_fid = torch::full({B, H, W}, -1, torch::TensorOptions().dtype(torch::kInt32).device(v.device()));
    auto back_fid  = torch::full({B, H, W}, -1, torch::TensorOptions().dtype(torch::kInt32).device(v.device()));
    auto front_bary = torch::zeros({B, H, W, 3}, fopts);
    auto back_bary  = torch::zeros({B, H, W, 3}, fopts);

    // init depth (+inf, -inf)
    {
        int64_t n_pix = (int64_t)B * H * W;
        int threads = 256;
        int blocks = (int)((n_pix + threads - 1) / threads);
        init_depth_kernel<<<blocks, threads, 0, stream>>>(front_d.data_ptr<float>(), back_d.data_ptr<float>(), n_pix);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // 9) raster
    {
        dim3 threads(TILE, TILE, 1);
        dim3 blocks(tiles_x, tiles_y, B);
        raster_tile_kernel<<<blocks, threads, 0, stream>>>(
            v.data_ptr<float>(), vc.data_ptr<float>(),
            tile_cnt.data_ptr<int>(), tile_off.data_ptr<int>(), batch_base.data_ptr<int>(),
            tile_tris.data_ptr<int>(),
            front_d.data_ptr<float>(), back_d.data_ptr<float>(),
            front_c.data_ptr<float>(), back_c.data_ptr<float>(),
            front_fid.data_ptr<int>(), back_fid.data_ptr<int>(),
            front_bary.data_ptr<float>(), back_bary.data_ptr<float>(),
            B, M, H, W, tiles_x, tiles_y
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {front_d, back_d, front_c, back_c};
}

void tile_cuda_static_render_out(
    torch::Tensor v, torch::Tensor vc, int64_t res,
    torch::Tensor tile_cnt, torch::Tensor tile_off, torch::Tensor tile_wptr,
    torch::Tensor tile_tris, torch::Tensor batch_tot, torch::Tensor batch_base,
    torch::Tensor cub_tmp,
    torch::Tensor front_d, torch::Tensor back_d, torch::Tensor front_c, torch::Tensor back_c, 
    torch::Tensor front_fid, torch::Tensor back_fid, torch::Tensor front_bary, torch::Tensor back_bary
){
    const int B = (int)v.size(0);
    const int M = (int)v.size(1);
    const int H = (int)res;
    const int W = (int)res;

    auto xy = get_tiles_xy(res, TILE);
    const int tiles_x = (int)xy[0];
    const int tiles_y = (int)xy[1];
    const int T = (int)xy[2];

    cudaStream_t stream = at::cuda::getDefaultCUDAStream();
    void* temp = (void*)cub_tmp.data_ptr<uint8_t>();
    size_t temp_bytes = (size_t)cub_tmp.numel();

    // reset + count
    tile_cnt.zero_();
    {
        int threads = 256;
        int blocks = (B * M + threads - 1) / threads;
        bin_count_kernel<<<blocks, threads, 0, stream>>>(
            v.data_ptr<float>(), tile_cnt.data_ptr<int>(),
            B, M, H, W, tiles_x, tiles_y
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // scan per batch
    for (int b = 0; b < B; ++b) {
        cub_exscan_i32(temp, temp_bytes,
            tile_cnt.data_ptr<int>() + b * T,
            tile_off.data_ptr<int>() + b * T,
            T, stream);
    }

    // batch_tot + batch_base
    {
        int threads = 128;
        int blocks = (B + threads - 1) / threads;
        compute_batch_tot_kernel<<<blocks, threads, 0, stream>>>(
            tile_cnt.data_ptr<int>(), tile_off.data_ptr<int>(), batch_tot.data_ptr<int>(), B, T
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    cub_exscan_i32(temp, temp_bytes, batch_tot.data_ptr<int>(), batch_base.data_ptr<int>(), B, stream);

    int Kall = 0;
    if (B > 0) {
        int last_base = batch_base[B-1].item<int>();
        int last_tot  = batch_tot[B-1].item<int>();
        Kall = last_base + last_tot;
    }
    TORCH_CHECK((int64_t)tile_tris.numel() >= (int64_t)Kall, "tile_tris capacity too small");

    // init wptr + fill
    {
        int threads = 256;
        int n = B * T;
        int blocks = (n + threads - 1) / threads;
        init_wptr_kernel<<<blocks, threads, 0, stream>>>(
            tile_off.data_ptr<int>(), batch_base.data_ptr<int>(), tile_wptr.data_ptr<int>(), B, T
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    {
        int threads = 256;
        int blocks = (B * M + threads - 1) / threads;
        bin_fill_kernel<<<blocks, threads, 0, stream>>>(
            v.data_ptr<float>(), tile_wptr.data_ptr<int>(), tile_tris.data_ptr<int>(),
            B, M, H, W, tiles_x, tiles_y
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // init outputs (no alloc)
    front_c.zero_(); back_c.zero_();
    {
        int64_t n_pix = (int64_t)B * H * W;
        int threads = 256;
        int blocks = (int)((n_pix + threads - 1) / threads);
        init_depth_kernel<<<blocks, threads, 0, stream>>>(front_d.data_ptr<float>(), back_d.data_ptr<float>(), n_pix);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // raster
    {
        dim3 th(TILE, TILE, 1);
        dim3 bl(tiles_x, tiles_y, B);
        raster_tile_kernel<<<bl, th, 0, stream>>>(
            v.data_ptr<float>(), vc.data_ptr<float>(),
            tile_cnt.data_ptr<int>(), tile_off.data_ptr<int>(), batch_base.data_ptr<int>(),
            tile_tris.data_ptr<int>(),
            front_d.data_ptr<float>(), back_d.data_ptr<float>(),
            front_c.data_ptr<float>(), back_c.data_ptr<float>(),
            front_fid.data_ptr<int>(), back_fid.data_ptr<int>(),
            front_bary.data_ptr<float>(), back_bary.data_ptr<float>(),
            B, M, H, W, tiles_x, tiles_y
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}
