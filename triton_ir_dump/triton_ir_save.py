import functools
import os
import pathlib
import shutil
from typing import Any, Callable, Optional

import triton
from triton.runtime.jit import JITFunction


def _copy_artifacts(src_root: str, target_root: str, extensions: tuple[str, ...]) -> None:
    for root, _, files in os.walk(src_root):
        for filename in files:
            if filename.endswith(extensions):
                src_path = os.path.join(root, filename)
                dst_path = os.path.join(target_root, filename)
                shutil.copy2(src_path, dst_path)


class _TritonIRSaveWrapper:
    def __init__(self, jit_fn: JITFunction, cache_dir: str, dump_dir: str, output_root: str):
        self._jit_fn = jit_fn
        self._cache_dir = cache_dir
        self._dump_dir = dump_dir
        self._output_root = output_root

    def _prepare_env(self) -> tuple[str, str, bool, dict[str, Optional[str]]]:
        old_cache_dir = triton.knobs.cache.dir
        old_dump_dir = triton.knobs.cache.dump_dir
        old_dump_ir = triton.knobs.compilation.dump_ir
        old_env = {
            "TRITON_KERNEL_DUMP": os.environ.get("TRITON_KERNEL_DUMP"),
            "TRITON_CACHE_DIR": os.environ.get("TRITON_CACHE_DIR"),
            "TRITON_DUMP_DIR": os.environ.get("TRITON_DUMP_DIR"),
        }

        triton.knobs.cache.dir = self._cache_dir
        triton.knobs.cache.dump_dir = self._dump_dir
        triton.knobs.compilation.dump_ir = True

        os.environ["TRITON_KERNEL_DUMP"] = "1"
        os.environ["TRITON_CACHE_DIR"] = self._cache_dir
        os.environ["TRITON_DUMP_DIR"] = self._dump_dir

        return old_cache_dir, old_dump_dir, old_dump_ir, old_env

    def _restore_env(
        self,
        old_cache_dir: str,
        old_dump_dir: str,
        old_dump_ir: bool,
        old_env: dict[str, Optional[str]],
    ) -> None:
        triton.knobs.cache.dir = old_cache_dir
        triton.knobs.cache.dump_dir = old_dump_dir
        triton.knobs.compilation.dump_ir = old_dump_ir

        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def _copy_outputs(self) -> None:
        _copy_artifacts(self._cache_dir, self._output_root, (".ttir", ".llir", ".ptx", ".source", ".json", ".cubin"))
        _copy_artifacts(self._dump_dir, self._output_root, (".ttir", ".llir", ".ptx", ".source", ".json", ".cubin"))

    def __getitem__(self, grid: Any) -> Callable:
        target = self._jit_fn[grid]

        @functools.wraps(target)
        def launcher(*args: Any, **kwargs: Any) -> Any:
            old_cache_dir, old_dump_dir, old_dump_ir, old_env = self._prepare_env()
            try:
                result = target(*args, **kwargs)
            finally:
                self._restore_env(old_cache_dir, old_dump_dir, old_dump_ir, old_env)
            self._copy_outputs()
            return result

        return launcher

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        old_cache_dir, old_dump_dir, old_dump_ir, old_env = self._prepare_env()
        try:
            result = self._jit_fn(*args, **kwargs)
        finally:
            self._restore_env(old_cache_dir, old_dump_dir, old_dump_ir, old_env)
        self._copy_outputs()
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._jit_fn, name)


def triton_ir_save(path: Optional[str] = None):
    """Decorator to save Triton compiled artifacts to a path.

    Usage:
        @triton_ir_save('out/triton')
        @triton.jit
        def kernel(...):
            ...

    The decorated kernel will compile with Triton cache and dump directories
    redirected into the specified path, and the generated artifacts will be
    copied into that directory after the first launch.
    """

    if callable(path):
        return triton_ir_save()(path)

    output_root = os.path.abspath(path or os.path.join(os.getcwd(), "triton_ir"))
    cache_dir = os.path.join(output_root, "cache")
    dump_dir = os.path.join(output_root, "dump")
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(dump_dir, exist_ok=True)

    def decorator(fn: Callable) -> _TritonIRSaveWrapper:
        if isinstance(fn, JITFunction):
            jit_fn = fn
        else:
            jit_fn = triton.jit(fn)

        return _TritonIRSaveWrapper(jit_fn, cache_dir, dump_dir, output_root)

    return decorator


if __name__ == "__main__":
    import torch
    import triton.language as tl

    @triton_ir_save("./triton_ir_output")
    @triton.jit
    def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(0)
        offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offset < n_elements
        x = tl.load(x_ptr + offset, mask=mask)
        y = tl.load(y_ptr + offset, mask=mask)
        out = x + y
        tl.store(output_ptr + offset, out, mask=mask)

    x = torch.randn(1024, device="cuda")
    y = torch.randn(1024, device="cuda")
    out = torch.empty_like(x)
    add_kernel[(1,)](x, y, out, x.numel(), BLOCK_SIZE=1024)
    print("Saved artifacts to:", pathlib.Path("./triton_ir_output").resolve())
