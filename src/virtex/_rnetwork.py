################################################################################
##  Copyright (c) 2026 Cooper Gray
##
##  This application is free software, meaning you can redistribute it and/or
##  modify it under the terms of the Apache License Version 2.0. See `LICENSE`
##  for details. You may obtain a copy of the License at
##  http://www.apache.org/licenses/LICENSE-2.0

from collections.abc import Callable, Sequence
from numbers import Integral
import numpy as np

################################################################################
##  ReactionNetwork and related definitions


class Par:
    """
    Holds an index, can be resolved to its index using get().

    Used to implement lazy evaluation of parameter sweeps.
    """

    def __init__(
            self,
            index: int
    ) -> None:
        if index < 0:
            raise ValueError("Index cannot be negative")
        self._i = index

    def get(self):
        """returns the stored index"""
        return self._i


class ReactionNetwork:
    """Defines a network of reactions. Used by solvers"""

    def __init__(
            self,
            reactants: np.typing.NDArray[np.object_],
            products: np.typing.NDArray[np.object_],
            rates: Sequence[Callable[..., float]]
    ) -> None:

        self._reactants = np.asarray(reactants, dtype=object)
        self._products = np.asarray(products, dtype=object)
        self._rates = tuple(rates)

        if len(self._reactants.shape) != 2 or len(self._products.shape) != 2:
            raise ValueError("Requires reactants and products are 2D Array")
        if not (self._reactants.shape[0] == self._products.shape[0] == len(self._rates)):
            raise ValueError("Requires: reactants.shape[0] == products.shape[0] == len(rates)")
        if not (self._reactants.shape[1] == self._products.shape[1]):
            raise ValueError("Requires: reactants.shape[1] == products.shape[1]")
        if not all((isinstance(a, Integral) and a >= 0) or isinstance(a, Par) for a in self._reactants.flat):
            raise ValueError("Requires reactants to be nonnegative Integral or Par")
        if not all((isinstance(a, Integral) and a >= 0) or isinstance(a, Par) for a in self._products.flat):
            raise ValueError("Requires products to be nonnegative Integral or Par")

        self._n_reactions = self._reactants.shape[0]
        self._n_reactants = self._reactants.shape[1]


