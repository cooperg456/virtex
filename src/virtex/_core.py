from functools import cache

from numba import float32
from numba import cuda

from . import _virtex

@cache
def _compile_lto_ir(fn):
    lto_ir, _ = cuda.compile_for_current_device(fn, float32(float32, float32),
                    abi_info={"abi_name": "binary_op"}, output="ltoir", forceinline=True)
    return lto_ir

def apply(x, y, fn):
    return _virtex.apply(_compile_lto_ir(fn), x, y)
