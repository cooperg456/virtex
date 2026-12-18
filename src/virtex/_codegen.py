################################################################################
##  Copyright (c) 2026 Cooper Gray
##
##  This application is free software, meaning you can redistribute it and/or
##  modify it under the terms of the Apache License Version 2.0. See `LICENSE`
##  for details. You may obtain a copy of the License at
##  http://www.apache.org/licenses/LICENSE-2.0

from collections.abc import Callable
from functools import cache

from numba import NumbaError, cuda, float32, int32, types, void

################################################################################
##  Device code generation and compilation


@cache
def _generate_lto_ir(fns: tuple[Callable[..., float], ...], abi_name: str) -> bytes:
    """
    Packages python functions into a new function. Returns compiled LTO IR for linking to cuda.

    Each function must have a signature equivalent to: float fn(float, const int*, const float*)

    Output has signature: void lto_ir(float*, float, const int*, const float*)

    Functions are evaluated in order and results are placed in first float*
    """
    ns = {f"fn_{i}": cuda.jit(device=True, inline=True)(fn) for i, fn in enumerate(fns)}
    fn = "def _fn(a, t, x, par):\n"
    for i in range(len(fns)):
        fn += f"\ta[{i}] = fn_{i}(t, x, par)\n"
    if not fns:
        fn += "\tpass\n"
    exec(fn, ns)

    sig = void(
        types.CPointer(float32), float32, types.CPointer(int32), types.CPointer(float32)
    )
    try:
        lto_ir, _ = cuda.compile_for_current_device(
            ns["_fn"], sig, abi_info={"abi_name": abi_name}, output="ltoir"
        )
    except NumbaError as e:
        fn_names = ", ".join(f.__name__ for f in fns)
        raise RuntimeError(
            f"could not compile functions {fn_names} to LTO IR:\n{e}"
        ) from e

    return lto_ir
