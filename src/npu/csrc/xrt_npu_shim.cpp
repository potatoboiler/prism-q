// Minimal C++17 -> extern "C" XRT shim for AMD XDNA 2 (zero Python at runtime).
// Links directly against /opt/xilinx/xrt/lib64/libxrt_coreutil.so.2.

#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_kernel.h"
#include "xrt/experimental/xrt_xclbin.h"

static thread_local std::string g_last_err;

struct PrismNpuCtx {
    xrt::device device;
    xrt::hw_context hw_ctx;
    xrt::kernel kernel;
    xrt::bo bo_insts;
    xrt::bo bo_a;
    xrt::bo bo_b;
    xrt::bo bo_c;
    size_t insts_len;
    size_t a_bytes;
    size_t b_bytes;
    size_t c_bytes;
    uint16_t* a_map;
    uint16_t* b_map;
    float* c_map;
};

extern "C" {

const char* prism_npu_last_error() {
    return g_last_err.c_str();
}

PrismNpuCtx* prism_npu_init(
    const char* xclbin_path,
    const char* insts_path,
    size_t a_bytes,
    size_t b_bytes,
    size_t c_bytes
) {
    try {
        std::ifstream ifs(insts_path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            g_last_err = std::string("Failed to open insts file: ") + insts_path;
            return nullptr;
        }
        std::streamsize insts_bytes = ifs.tellg();
        ifs.seekg(0, std::ios::beg);
        std::vector<uint8_t> insts_buf(static_cast<size_t>(insts_bytes));
        if (!ifs.read(reinterpret_cast<char*>(insts_buf.data()), insts_bytes)) {
            g_last_err = "Failed to read insts file";
            return nullptr;
        }

        auto* ctx = new PrismNpuCtx();
        ctx->device = xrt::device(0);
        auto xclbin = xrt::xclbin(std::string(xclbin_path));
        auto uuid = ctx->device.register_xclbin(xclbin);
        ctx->hw_ctx = xrt::hw_context(ctx->device, uuid);

        auto kernels = xclbin.get_kernels();
        if (kernels.empty()) {
            g_last_err = "No kernels found in xclbin";
            delete ctx;
            return nullptr;
        }
        ctx->kernel = xrt::kernel(ctx->hw_ctx, kernels[0].get_name());

        ctx->insts_len = insts_buf.size() / 4;
        ctx->bo_insts = xrt::bo(
            ctx->device, insts_buf.size(), XRT_BO_FLAGS_CACHEABLE, ctx->kernel.group_id(1)
        );
        std::memcpy(ctx->bo_insts.map<void*>(), insts_buf.data(), insts_buf.size());
        ctx->bo_insts.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        ctx->a_bytes = a_bytes;
        ctx->b_bytes = b_bytes;
        ctx->c_bytes = c_bytes;

        ctx->bo_a = xrt::bo(ctx->device, a_bytes, XRT_BO_FLAGS_HOST_ONLY, ctx->kernel.group_id(3));
        ctx->bo_b = xrt::bo(ctx->device, b_bytes, XRT_BO_FLAGS_HOST_ONLY, ctx->kernel.group_id(4));
        ctx->bo_c = xrt::bo(ctx->device, c_bytes, XRT_BO_FLAGS_HOST_ONLY, ctx->kernel.group_id(5));

        ctx->a_map = ctx->bo_a.map<uint16_t*>();
        ctx->b_map = ctx->bo_b.map<uint16_t*>();
        ctx->c_map = ctx->bo_c.map<float*>();
        return ctx;
    } catch (const std::exception& e) {
        g_last_err = e.what();
        return nullptr;
    }
}

uint16_t* prism_npu_a_ptr(PrismNpuCtx* ctx) { return ctx->a_map; }
uint16_t* prism_npu_b_ptr(PrismNpuCtx* ctx) { return ctx->b_map; }
const float* prism_npu_c_ptr(PrismNpuCtx* ctx) { return ctx->c_map; }

int prism_npu_run(PrismNpuCtx* ctx, int sync_inputs) {
    try {
        if (sync_inputs) {
            ctx->bo_a.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            ctx->bo_b.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        }
        unsigned int opcode = 3;
        auto run = ctx->kernel(opcode, ctx->bo_insts, ctx->insts_len, ctx->bo_a, ctx->bo_b, ctx->bo_c);
        auto state = run.wait();
        if (state != ERT_CMD_STATE_COMPLETED) {
            g_last_err = "NPU kernel failed with ERT state " + std::to_string(static_cast<int>(state));
            return -1;
        }
        ctx->bo_c.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        return 0;
    } catch (const std::exception& e) {
        g_last_err = e.what();
        return -2;
    }
}

void prism_npu_free(PrismNpuCtx* ctx) {
    delete ctx;
}

}  // extern "C"
