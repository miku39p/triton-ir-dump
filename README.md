# triton-ir-dump

`triton-ir-dump` is a lightweight utility for saving Triton compilation artifacts from JIT kernels.

It provides one decorator, `@triton_ir_save(path)`, that captures and copies generated files such as:

- `*.ttir`
- `*.llir`
- `*.ptx`
- `*.source`
- `*.cubin`
- `*.json`

## Why this exists

When learning or debugging Triton kernels, it is useful to inspect intermediate IR and backend outputs.
This package makes that workflow simple and repeatable.

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

Required packages:

- `triton>=3.6.0`
- `torch>=2.11.0`
- `numpy>=2.4.4`

## Platform Status

This project is currently tested only on Linux with CUDA-enabled NVIDIA GPUs.
Other platforms (such as Windows and macOS) may work but are not officially verified yet.

## Quick Start

```python
import torch
import triton
import triton.language as tl
from triton_ir_dump import triton_ir_save


@triton_ir_save("./artifacts/add_kernel")
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


x = torch.randn(1024, device="cuda")
y = torch.randn(1024, device="cuda")
out = torch.empty_like(x)
add_kernel[(1,)](x, y, out, x.numel(), BLOCK_SIZE=1024)
```

After launch, compiled artifacts are copied into `./artifacts/add_kernel`.

## Example Script

Run the bundled example:

```bash
python examples/add_kernel_example.py
```

The script validates kernel output and prints the artifact output directory.

## API

- `triton_ir_save(path: Optional[str] = None)`
- If `path` is omitted, output defaults to `./triton_ir`.

## Notes

- This tool temporarily changes Triton cache/dump knobs and related environment variables during kernel launch, then restores them.
- First launch triggers compilation and output generation.

## License

MIT. See `LICENSE`.
