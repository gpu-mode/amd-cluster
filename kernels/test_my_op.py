import os, time, csv, torch, triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)

def _run_once(n=8_388_608, block=1024):
    assert torch.cuda.is_available(), "GPU not available on the CI runner"
    device = "cuda"  # maps to AMD/HIP on ROCm builds
    x = torch.randn(n, device=device, dtype=torch.float32)
    y = torch.randn_like(x)
    out = torch.empty_like(x)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    # one compile/run to ensure kernel works
    add_kernel[grid](x, y, out, n, BLOCK_SIZE=block)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, x + y, atol=1e-5, rtol=0)

def test_benchmark():
    # ensure artifact dir exists (CI uploads ./perf-artifacts/**/*.csv)
    save_dir = "./perf-artifacts/my_op"
    os.makedirs(save_dir, exist_ok=True)

    n = 16_777_216  # 16M elems
    block = 1024
    device = "cuda"

    x = torch.randn(n, device=device, dtype=torch.float32)
    y = torch.randn_like(x)
    out = torch.empty_like(x)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)

    # warmup
    for _ in range(5):
        add_kernel[grid](x, y, out, n, BLOCK_SIZE=block)
    torch.cuda.synchronize()

    # measure
    iters = 50
    t0 = time.time()
    for _ in range(iters):
        add_kernel[grid](x, y, out, n, BLOCK_SIZE=block)
    torch.cuda.synchronize()
    t1 = time.time()

    avg_ms = (t1 - t0) * 1000.0 / iters
    # write CSV artifact
    with open(os.path.join(save_dir, "results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n_elements", "block_size", "avg_ms"])
        w.writerow([n, block, f"{avg_ms:.3f}"])
