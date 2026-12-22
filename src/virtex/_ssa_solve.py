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
from ._virtex import _ssa_solve

################################################################################
##  Stochastic simulation algorithm frontend


@dataclass
class SsaResult:
    t: np.typing.NDArray[np.float32]
    y: np.typing.NDArray[np.int32]
    t_events: list[np.typing.NDArray[np.float32]] | None
    y_events: list[np.typing.NDArray[np.int32]] | None


def ssa_solve(
        model: ReactionNetwork,
        t_span: tuple[float, float],
        y0: np.typing.NDArray[np.object_],
        method: str = "Gillespie",
        n_runs: int = 32,
        seed: int | None = None,
        t_eval: np.typing.NDArray[np.floating] | None = None,
        events: Sequence[Callable[..., bool]] | None = None,
        params: np.typing.NDArray[np.floating] | None = None
) -> SsaResult:

    ##  holy input checking
    t_span = np.asarray(t_span, dtype=np.float32)
    if not t_span.shape == (2,) or not 0 <= t_span[0] or not t_span[0] < t_span[1]:
        raise ValueError("Requires t_span to satisfy 0 <= t_span[0] < t_span[1]")
    if not np.isfinite(t_span).all():
        raise ValueError("Requires t_span to be finite")

    y0 = np.asarray(y0, dtype=object)
    if not y0.shape == (model._n_reactants,):
        raise ValueError("Requires y0 to be a 1D Array of length equal to _n_reactants")
    if not all((isinstance(y, Integral) and y >= 0) or isinstance(y, Par) for y in y0):
        raise ValueError("Requires elements of y0 to be nonnegative Integral or Par")

    n_runs = int(n_runs)
    if not n_runs % 32 == 0 or not n_runs > 0:
        raise ValueError("Requires n_runs to be positive and a multiple of 32")

    if seed is not None:
        if not seed >= 0 or not isinstance(seed, Integral):
            raise ValueError("Requires seed to be nonnegative Integral")

    if t_eval is not None:
        t_eval = np.asarray(t_eval, dtype=np.float32)
        if not t_eval.ndim == 1 or t_eval.size == 0:
            raise ValueError("Requires t_eval to be a non-empty 1D Array")
        if not np.all(np.diff(t_eval) >= 0):
            raise ValueError("Requires t_eval to be sorted")
        if not t_span[0] <= t_eval[0] or not t_eval[-1] <= t_span[1]:
            raise ValueError(
                "Requires t_eval to satisfy t_span[0] <= t_eval[0] and t_eval[-1] <= t_span[1]"
            )
        t_eval = np.unique(np.concatenate((t_span, t_eval)))
    else:
        t_eval = t_span

    terminals = []
    if events is not None:
        events = tuple(events)
        if len(events) == 0:
            raise ValueError("Requires events to be a non-empty tuple")
        for event in events:
            terminal = getattr(event, "terminal", False)
            if not isinstance(terminal, (bool, np.bool_)):
                raise ValueError(f"{event.__name__}.terminal must be a bool")
            terminals += [int(terminal)]

    ##  resolve parameter references
    if params is not None:
        params = np.asarray(params, dtype=np.float32)
        if not params.ndim == 2 or params.size == 0:
            raise ValueError("Requires params to be a non-empty 2D Array")

        n_params = params.shape[0]
        n_param_sets = params.shape[1]

        for y in np.concatenate((y0, model._reactants.flat, model._products.flat)):
            if isinstance(y, Par) and y.get() >= n_params:
                raise ValueError(f"Par({y.get()}) is out of range for params")

        y0s = np.empty((n_param_sets, y0.size), dtype=np.int32)
        for i, y in enumerate(y0):
            y0s[:, i] = params[y.get()] if isinstance(y, Par) else y

        reactants = np.empty((n_param_sets, model._reactants.size), dtype=np.int32)
        for i, y in enumerate(model._reactants.ravel()):
            reactants[:, i] = params[y.get()] if isinstance(y, Par) else y

        products = np.empty((n_param_sets, model._products.size), dtype=np.int32)
        for i, y in enumerate(model._products.ravel()):
            products[:, i] = params[y.get()] if isinstance(y, Par) else y

        params = params.T
    else:
        for y in np.concatenate((y0, model._reactants.flat, model._products.flat)):
            if isinstance(y, Par):
                raise ValueError(f"Par({y.get()}) is out of range for params")
        params = np.array([], dtype=np.float32)

        y0s = y0.astype(np.int32)
        reactants = model._reactants.astype(np.int32)
        products = model._products.astype(np.int32)

    ##  generate LTO IRs
    rates_lto_ir = _generate_lto_ir(model._rates, "user_rates")
    events_lto_ir = _generate_lto_ir(events or (), "user_events")

    ##  seed run
    if seed is None:
        rng = np.random.default_rng()
        seed = rng.integers(low=0, high=np.iinfo(np.ulonglong).max, dtype=np.ulonglong)

    ##  run solver
    if method == "Gillespie":
        y, t_events, y_events = _ssa_solve(
            n_runs,
            model._reactants.shape[0],
            model._reactants.shape[1],
            t_eval.astype(np.float32),
            y0s.ravel().astype(np.int32),
            reactants.ravel().astype(np.int32),
            products.ravel().astype(np.int32),
            params.ravel().astype(np.float32),
            np.asarray(terminals, dtype=np.int32),
            rates_lto_ir,
            events_lto_ir,
            seed
        )
    else:
        raise ValueError(f"Method '{method}' does not exist")

    ##  shape results
    n_species = model._reactants.shape[1]
    n_sets = y0s.size // n_species

    y = y.reshape(n_sets, n_runs, n_species, t_eval.size)
    if events is None:
        t_events = y_events = None
    else:
        t_events = list(t_events.reshape(len(events), n_sets, n_runs))
        y_events = list(y_events.reshape(len(events), n_sets, n_runs, n_species))

    return SsaResult(t_eval, y, t_events, y_events)
