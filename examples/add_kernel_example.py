import pathlib

import torch
import triton
import triton.language as tl

from triton_ir_dump import triton_ir_save


@triton_ir_save("./artifacts/add_kernel")
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, block_size: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * block_size + tl.arange(0, block_size)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to run this Triton example.")

    x = torch.randn(1024, device="cuda")
    y = torch.randn(1024, device="cuda")
    out = torch.empty_like(x)

    grid = (triton.cdiv(x.numel(), 1024),)
    add_kernel[grid](x, y, out, x.numel(), block_size=1024)

    if not torch.allclose(out, x + y):
        raise RuntimeError("Kernel result check failed.")

    output_dir = pathlib.Path("./artifacts/add_kernel").resolve()
    print(f"Success. Artifacts written to: {output_dir}")


if __name__ == "__main__":
    main()
