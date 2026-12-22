################################################################################
##  Copyright (c) 2026 Cooper Gray
##
##  This application is free software, meaning you can redistribute it and/or
##  modify it under the terms of the Apache License Version 2.0. See `LICENSE`
##  for details. You may obtain a copy of the License at
##  http://www.apache.org/licenses/LICENSE-2.0

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from ._codegen import _generate_lto_ir
from ._rnetwork import Par, ReactionNetwork
from ._virtex import _fsp_solve

################################################################################
##  Finite state projection algorithm frontend


@dataclass
class FspResult:
    p_events: np.typing.NDArray[np.float32]
    p_error: np.float32


def fsp_solve(
        model: ReactionNetwork,
        y0: np.typing.NDArray[np.object_],
        events: Sequence[Callable[..., bool]],
        pre: np.typing.NDArray[np.integer]
) -> FspResult:

    ##  input checking
    y0 = np.asarray(y0, dtype=object)
    if not y0.shape == (model._n_reactants,):
        raise ValueError("Requires y0 to be a 1D Array of length equal to _n_reactants")
    if not all((isinstance(y, Integral) and y >= 0) for y in y0):
        raise ValueError("Requires elements of y0 to be nonnegative Integral")

    pre = np.asarray(pre)
    events = tuple(events)

    if len(pre.shape) != 2:
        raise ValueError("Requires reactants and products are 2D Array")
    if not (pre.shape[1] == len(y0)):
        raise ValueError("Requires reactants.shape[0] == products.shape[0] == len(rates)")
    if not all((isinstance(a, Integral) and a >= 0) for a in pre.flat):
        raise ValueError("Requires reactants to be nonnegative Integral")

    for y in np.concatenate((y0, model._reactants.flat, model._products.flat)):
        if isinstance(y, Par):
            raise ValueError(f"Par() is not supported by this solver")

    pre = pre[np.lexsort(pre.T[::-1])]
    if np.any(np.all(pre[1:] == pre[:-1], axis=1)):
        raise ValueError("Requires rows of pre to be unique")
    if any(any(event(0, p, None) for event in events) for p in pre):
        raise ValueError("Requires rows of pre to be transient")

    y0_idx = np.flatnonzero((pre == y0.astype(np.int32)).all(axis=1))
    if not y0_idx.size == 1:
        raise ValueError("Requires y0 to be a row of pre")
    y0_idx = int(y0_idx[0])
    reactants = model._reactants.astype(np.int32)
    products = model._products.astype(np.int32)


    ##  generate LTO IRs
    rates_lto_ir = _generate_lto_ir(model._rates, "user_rates")
    events_lto_ir = _generate_lto_ir(events, "user_events")


    ##  run solver
    p_events, p_error = _fsp_solve(
        model._reactants.shape[0],
        model._reactants.shape[1],
        y0_idx,
        len(events),
        reactants.ravel().astype(np.int32),
        products.ravel().astype(np.int32),
        pre.ravel().astype(np.int32),
        rates_lto_ir,
        events_lto_ir
    )

    return FspResult(p_events, p_error)