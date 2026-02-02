#include <torch/extension.h>
#include <vector>

std::vector<torch::Tensor> tile_cuda_static_render(
    torch::Tensor v, torch::Tensor vc, int64_t res,
    torch::Tensor tile_cnt, torch::Tensor tile_off, torch::Tensor tile_wptr,
    torch::Tensor tile_tris, torch::Tensor batch_tot, torch::Tensor batch_base,
    torch::Tensor cub_tmp
);

void tile_cuda_static_render_out(
    torch::Tensor v, torch::Tensor vc, int64_t res,
    torch::Tensor tile_cnt, torch::Tensor tile_off, torch::Tensor tile_wptr,
    torch::Tensor tile_tris, torch::Tensor batch_tot, torch::Tensor batch_base,
    torch::Tensor cub_tmp,
    torch::Tensor front_d, torch::Tensor back_d, torch::Tensor front_c, torch::Tensor back_c, 
    torch::Tensor front_fid, torch::Tensor back_fid, torch::Tensor front_bary, torch::Tensor back_bary
);

int64_t get_cub_temp_bytes(int64_t n);
int64_t get_tiles_count(int64_t res, int64_t tile); // returns T
std::vector<int64_t> get_tiles_xy(int64_t res, int64_t tile); // [tiles_x, tiles_y, T]

static inline void check_cuda_contig(torch::Tensor t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be CUDA");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

static inline void check_f32(torch::Tensor t, const char* name) {
    TORCH_CHECK(t.dtype() == torch::kFloat32, name, " must be float32");
}

static inline void check_i32(torch::Tensor t, const char* name) {
    TORCH_CHECK(t.dtype() == torch::kInt32, name, " must be int32");
}

static inline void check_u8(torch::Tensor t, const char* name) {
    TORCH_CHECK(t.dtype() == torch::kUInt8, name, " must be uint8");
}

std::vector<torch::Tensor> static_render(
    torch::Tensor v, torch::Tensor vc, int64_t res,
    torch::Tensor tile_cnt, torch::Tensor tile_off, torch::Tensor tile_wptr,
    torch::Tensor tile_tris, torch::Tensor batch_tot, torch::Tensor batch_base,
    torch::Tensor cub_tmp
) {
    check_cuda_contig(v, "v"); check_cuda_contig(vc, "vc");
    check_f32(v, "v"); check_f32(vc, "vc");
    TORCH_CHECK(v.sizes() == vc.sizes(), "vc must match v shape");
    TORCH_CHECK(v.dim() == 4 && v.size(2) == 3 && v.size(3) == 3, "v must be [B,M,3,3]");
    TORCH_CHECK(res > 0, "res must be > 0");

    auto B = v.size(0);

    check_cuda_contig(tile_cnt, "tile_cnt"); check_i32(tile_cnt, "tile_cnt");
    check_cuda_contig(tile_off, "tile_off"); check_i32(tile_off, "tile_off");
    check_cuda_contig(tile_wptr,"tile_wptr");check_i32(tile_wptr,"tile_wptr");
    check_cuda_contig(tile_tris,"tile_tris");check_i32(tile_tris,"tile_tris");
    check_cuda_contig(batch_tot,"batch_tot");check_i32(batch_tot,"batch_tot");
    check_cuda_contig(batch_base,"batch_base");check_i32(batch_base,"batch_base");
    check_cuda_contig(cub_tmp, "cub_tmp");  check_u8(cub_tmp, "cub_tmp");

    TORCH_CHECK(tile_cnt.dim()==2 && tile_cnt.size(0)==B, "tile_cnt must be [B,T]");
    TORCH_CHECK(tile_off.sizes()==tile_cnt.sizes(), "tile_off must be [B,T]");
    TORCH_CHECK(tile_wptr.sizes()==tile_cnt.sizes(),"tile_wptr must be [B,T]");
    TORCH_CHECK(batch_tot.numel()==B, "batch_tot must be [B]");
    TORCH_CHECK(batch_base.numel()==B,"batch_base must be [B]");
    TORCH_CHECK(tile_tris.numel()>0, "tile_tris must be non-empty");
    TORCH_CHECK(cub_tmp.numel()>0, "cub_tmp must be non-empty");

    return tile_cuda_static_render(
        v, vc, res,
        tile_cnt, tile_off, tile_wptr,
        tile_tris, batch_tot, batch_base,
        cub_tmp
    );
}

void static_render_out(
    torch::Tensor v, torch::Tensor vc, int64_t res,
    torch::Tensor tile_cnt, torch::Tensor tile_off, torch::Tensor tile_wptr,
    torch::Tensor tile_tris, torch::Tensor batch_tot, torch::Tensor batch_base,
    torch::Tensor cub_tmp,
    torch::Tensor front_d, torch::Tensor back_d, torch::Tensor front_c, torch::Tensor back_c, 
    torch::Tensor front_fid, torch::Tensor back_fid, torch::Tensor front_bary, torch::Tensor back_bary
) {
    check_cuda_contig(front_d,"front_d"); check_f32(front_d,"front_d");
    check_cuda_contig(back_d, "back_d");  check_f32(back_d, "back_d");
    check_cuda_contig(front_c,"front_c"); check_f32(front_c,"front_c");
    check_cuda_contig(back_c, "back_c");  check_f32(back_c, "back_c");

    check_cuda_contig(front_fid,"front_fid"); check_i32(front_fid,"front_fid");
    check_cuda_contig(back_fid, "back_fid");  check_i32(back_fid, "back_fid");
    check_cuda_contig(front_bary,"front_bary"); check_f32(front_bary,"front_bary");
    check_cuda_contig(back_bary, "back_bary");  check_f32(back_bary, "back_bary");
    

    tile_cuda_static_render_out(
        v, vc, res,
        tile_cnt, tile_off, tile_wptr,
        tile_tris, batch_tot, batch_base,
        cub_tmp,
        front_d, back_d, front_c, back_c, 
        front_fid, back_fid, front_bary, back_bary
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("static_render", &static_render, "tile static render (alloc outputs inside)");
    m.def("static_render_out", &static_render_out, "tile static render (write into preallocated outputs)");
    m.def("get_cub_temp_bytes", &get_cub_temp_bytes, "CUB temp bytes for ExclusiveSum(int32,n)");
    m.def("get_tiles_count", &get_tiles_count, "get tiles count T");
    m.def("get_tiles_xy", &get_tiles_xy, "get tiles_x, tiles_y, T");
}
