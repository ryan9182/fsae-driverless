#include <cuda_runtime.h>
#include <cstdio>

// runs pillarization on the gpu via custom cuda kernel

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { printf("CUDA error: %s\n", cudaGetErrorString(e)); exit(1); }} while (0)


__global__ void pillarization(const float4* pts, int n, int* count, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 p = pts[i];

    // reject points outside of range
    if (p.x <= 0.f || p.x >= 20.f || p.y <= -10.f || p.y >= 10.f) return;

    // assign pillar ids and offsets
    int x_cell = (int)(p.x / 0.25f);
    int y_cell = min(79, (int)((p.y + 10.f) / 0.25f));
    int id = x_cell * 80 + y_cell;

    int slot = atomicAdd(&count[id], 1);
    if (slot >= 24) return; // stops if there are already 24+ points in the pillar. 

    float dx = p.x - (x_cell + 0.5f) * 0.25f;
    float dy = p.y - ((y_cell + 0.5f) * 0.25f - 10.f);

    out[(0 * 6400 + id) * 24 + slot] = p.x;
    out[(1 * 6400 + id) * 24 + slot] = p.y;
    out[(2 * 6400 + id) * 24 + slot] = p.z;
    out[(3 * 6400 + id) * 24 + slot] = p.w;
    out[(4 * 6400 + id) * 24 + slot] = dx;
    out[(5 * 6400 + id) * 24 + slot] = dy;
}


const int OUT_SIZE = 6 * 6400 * 24;

static float4* d_pts; static int* d_count; static float* d_out;
static int max_n = 0;

extern "C" void pillarize_init(int max_points) {
    max_n = max_points;
    CHECK(cudaMalloc(&d_pts, max_points * sizeof(float4)));
    CHECK(cudaMalloc(&d_count, 6400 * sizeof(int)));
    CHECK(cudaMalloc(&d_out, OUT_SIZE * sizeof(float)));
}

extern "C" void run_pillarize(const float* pts, int n, float* out, int* count) {
    if (n > max_n) { printf("too many points: %d\n", n); exit(1); }

    CHECK(cudaMemcpy(d_pts, pts, n * sizeof(float4), cudaMemcpyHostToDevice));
    CHECK(cudaMemset(d_count, 0, 6400 * sizeof(int)));
    CHECK(cudaMemset(d_out, 0, OUT_SIZE * sizeof(float)));

    int threads = 256, blocks = (n + threads - 1) / threads;
    pillarization<<<blocks, threads>>>(d_pts, n, d_count, d_out);
    CHECK(cudaGetLastError());

    CHECK(cudaMemcpy(out, d_out, OUT_SIZE * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(count, d_count, 6400 * sizeof(int), cudaMemcpyDeviceToHost));
}

extern "C" void pillarize_free() {
    cudaFree(d_pts); cudaFree(d_count); cudaFree(d_out);
}
