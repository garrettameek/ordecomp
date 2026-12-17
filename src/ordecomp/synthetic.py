"""Planted-interaction datasets with a known interaction order, and exact
basis-rotation ground truth.

Ground-truth generators for validating the bracket, the depth-1 reading and the
within-family ladder: build a feature matrix and a target whose nonadditive signal
is a *single* interaction term of exactly ``order``, so the bracket can be checked
for coverage and N_1 scored against the truth, and the *same* target can be
re-expressed under a different feature basis to see how the measured
nonadditivity moves with the representation.

Analytic ground truth
---------------------
For a planted bilinear term ``c * x_i * x_j`` with independent standard
normal features ``x ~ N(0, I)`` observed through a Givens rotation of angle
``theta`` in the (i, j) plane,

    x_i x_j = 1/2 sin(2t) (z_i^2 - z_j^2) + cos(2t) z_i z_j

The first term is a sum of univariate functions, i.e. pure *order 1*. So the
order-1 and order-2 shares of the planted interaction's variance are

    D1_share(theta) = sin^2(2 theta),   D2_share(theta) = cos^2(2 theta)

and the nonadditive fraction of the whole response is

    N_true(theta) = c^2 cos^2(2 theta) / (var_main + c^2)

At ``theta = 45 deg`` a planted pairwise interaction is *exactly additive*
(N_true = 0) with the target and its total variance unchanged. That identity --
``xy = 1/4[(x+y)^2 - (x-y)^2]`` -- is the cleanest available statement that
measured nonadditivity is a property of the basis, and it gives a closed-form
curve to validate the bracket and N_1 against. See :func:`givens_basis`,
:func:`analytic_order_shares`, :func:`givens_truth`.

For a general orthogonal ``Q`` the split has a closed form too, given in
:func:`analytic_order_shares`. Averaged over random rotations the order-1 share
is exactly ``2/(p+2)``, so the apparent "order transfer" is a small-dimension
effect that all but vanishes at large descriptor counts.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# planted interactions
# ---------------------------------------------------------------------------
def planted_interaction(
    n_samples: int = 800,
    n_features: int = 8,
    order: int = 2,
    interacting: Optional[Sequence[int]] = None,
    main_coef: float = 1.0,
    interaction_coef: float = 1.5,
    noise: float = 0.3,
    seed: int = 0,
) -> Tuple[pd.DataFrame, pd.Series, Dict]:
    """Return ``(X, y, ground_truth)`` where ``y`` is additive main effects plus
    one interaction term of exactly ``order`` features.

    Each row is built as::

        y = main_coef * sum_m(beta_m * x_m) + interaction_coef * prod_k(x_k) + eps

    with:
        - ``x_m``: feature ``m`` of the row, an independent standard normal
        - ``beta_m``: its main-effect weight, drawn once from a standard normal
        - ``prod_k``: the product over the ``order`` features in ``interacting``
        - ``eps``: normal noise with standard deviation ``noise``

    The interacting features default to ``0..order-1``.

    ``ground_truth`` records the settings:
        - ``order``, ``main_coef``, ``interaction_coef``, ``noise``
        - ``n_features``, ``n_samples``
        - ``interacting``: the interacting column names
        - ``interacting_idx``: their column indices
        - ``beta``: the drawn main-effect weights

    and the analytic variance decomposition of the population response:
        - ``var_main``: main-effect variance, ``main_coef^2 * sum_m(beta_m^2)``
        - ``var_interaction``: interaction variance, ``interaction_coef^2``
        - ``N_true``: nonadditive fraction of the signal,
          ``var_interaction / (var_main + var_interaction)``
        - ``Dk_true_share``: the same value, read as the share of signal at ``order``
        - ``r2_ceiling``: best achievable R^2, ``signal / (signal + noise^2)``
          with ``signal = var_main + var_interaction``

    A recovered reading can therefore be scored against the truth.
    """
    if order < 2:
        raise ValueError("order must be >= 2: one feature is a main effect, not an interaction")
    if interacting is None:
        interacting = list(range(order))
    interacting = list(interacting)
    if len(interacting) != order:
        raise ValueError("len(interacting) must equal order")
    if len(set(interacting)) != order:
        raise ValueError("interacting indices must be distinct")
    if max(interacting) >= n_features:
        raise ValueError("interacting indices exceed n_features")

    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, n_features))
    cols = [f"x{i}" for i in range(n_features)]
    beta = rng.normal(size=n_features)
    y = (X @ beta) * main_coef
    y = y + interaction_coef * np.prod(X[:, interacting], axis=1)
    y = y + rng.normal(0.0, noise, n_samples)

    var_main = float(main_coef ** 2 * np.sum(beta ** 2))
    var_int = float(interaction_coef ** 2)
    signal = var_main + var_int
    truth = dict(order=order, interacting=[cols[i] for i in interacting],
              interacting_idx=interacting,
              main_coef=main_coef, interaction_coef=interaction_coef,
              noise=noise, n_features=n_features, n_samples=n_samples,
              beta=beta,
              var_main=var_main, var_interaction=var_int,
              N_true=var_int / signal if signal > 0 else np.nan,
              Dk_true_share=var_int / signal if signal > 0 else np.nan,
              r2_ceiling=signal / (signal + noise ** 2))
    return pd.DataFrame(X, columns=cols), pd.Series(y, name="y"), truth


def planted_with_target(
    N_true: float = 0.30,
    r2_ceiling: float = 0.60,
    n_samples: int = 1500,
    n_features: int = 20,
    order: int = 2,
    seed: int = 0,
) -> Tuple[pd.DataFrame, pd.Series, Dict]:
    """:func:`planted_interaction` parameterized by the two quantities that
    actually govern recovery: the true nonadditive fraction ``N_true`` and the
    achievable ``r2_ceiling``.

    Solves for ``main_coef`` and ``noise`` so the generated population has
    exactly the requested ``N_true`` and ``R^2`` ceiling, which makes an
    attenuation surface over ``(N_true, r2_ceiling, n, p)`` a two-line loop.
    """
    if not 0.0 <= N_true <= 1.0:
        raise ValueError("N_true must be in [0, 1]")
    if not 0.0 < r2_ceiling < 1.0:
        raise ValueError("r2_ceiling must be in (0, 1)")
    # total signal variance is fixed at 1; N_true splits it between the
    # interaction term and the main effects. N_true = 0 gives a purely additive
    # target (interaction_coef = 0), which is the null the detection floor needs.
    signal = 1.0
    var_int = float(N_true)
    var_main = signal - var_int
    interaction_coef = float(np.sqrt(var_int))
    # replicate planted_interaction's draw order exactly so we solve for
    # main_coef against the *same* beta it will use (X first, then beta)
    rng = np.random.default_rng(seed)
    _ = rng.normal(size=(n_samples, n_features))
    beta = rng.normal(size=n_features)
    main_coef = float(np.sqrt(var_main / np.sum(beta ** 2))) if var_main > 0 else 0.0
    noise = float(np.sqrt(signal * (1.0 - r2_ceiling) / r2_ceiling))
    return planted_interaction(n_samples=n_samples, n_features=n_features, order=order,
                               main_coef=main_coef, interaction_coef=interaction_coef,
                               noise=noise, seed=seed)


# ---------------------------------------------------------------------------
# basis rotations
# ---------------------------------------------------------------------------
def _skew(n_features: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(n_features, n_features))
    matrix = matrix - matrix.T
    norm = np.linalg.norm(matrix)
    return matrix / norm if norm > 0 else matrix


def rotate_basis(X: pd.DataFrame, strength: float = 1.0, seed: int = 0) -> pd.DataFrame:
    """Return ``X`` re-expressed on a rotated set of feature axes.

    Each new column is a weighted sum of the original columns: ``X_rotated = X @ R``, where
    ``@`` is matrix multiplication and ``R`` is a square matrix with one row and one
    column per feature. The new columns are named ``r0, r1, ...``.

    The arguments:
        - ``strength``: how far to rotate. 0 returns ``X`` unchanged, and a larger value
          rotates further.
        - ``seed``: picks the random direction of the rotation.

    ``R`` is a true rotation at every strength:
        - ``R = expm(strength * pi * A)`` for a fixed random matrix ``A``, where ``expm``
          is the matrix exponential (``scipy.linalg.expm``): the power series
          ``I + M + M^2/2! + ...``, not an entry-by-entry ``exp``
        - ``A`` is skew-symmetric (``A.T == -A``) and scaled to a norm of 1
        - the exponential of a skew-symmetric matrix is always a rotation

    A rotation changes only the direction of the axes. The distances between rows, the
    total variance of the features and the conditioning of the matrix all stay the same.

    For a rotation whose effect has a closed form, see :func:`givens_basis`.
    """
    from scipy.linalg import expm
    p = X.shape[1]
    rotation = expm(float(strength) * np.pi * _skew(p, seed))
    X_rotated = X.to_numpy() @ rotation
    return pd.DataFrame(X_rotated, columns=[f"r{i}" for i in range(p)], index=X.index)


def givens_matrix(n_features: int, i: int, j: int, theta: float) -> np.ndarray:
    """Givens rotation of angle ``theta`` (radians) in the ``(i, j)`` plane."""
    rotation = np.eye(n_features)
    cosine, sine = np.cos(theta), np.sin(theta)
    rotation[i, i] = cosine
    rotation[j, j] = cosine
    rotation[i, j] = -sine
    rotation[j, i] = sine
    return rotation


def givens_basis(X: pd.DataFrame, theta_deg: float, i: int = 0, j: int = 1) -> pd.DataFrame:
    """Observe ``X`` through a Givens rotation of ``theta_deg`` in the ``(i, j)``
    plane: returns ``Z = X @ G(theta)``, the coordinates in which the same
    response has the analytic order profile of :func:`givens_truth`.

    If ``y`` was built from ``X`` by :func:`planted_interaction` with an order-2
    term on columns ``(i, j)``, then handing a model ``givens_basis(X, 45)`` and
    the *unchanged* ``y`` presents a target that is exactly additive.
    """
    p = X.shape[1]
    rotation = givens_matrix(p, i, j, np.radians(theta_deg))
    rotated = X.to_numpy() @ rotation          # G orthogonal => X = Z @ G.T
    return pd.DataFrame(rotated, columns=[f"z{k}" for k in range(p)], index=X.index)


def analytic_order_shares(Q: np.ndarray, i: int = 0, j: int = 1) -> Dict[str, float]:
    """Exact order-1 / order-2 split of a planted bilinear term ``x_i x_j`` after
    the orthogonal change of basis ``Q`` (``x = Q z``, ``x ~ N(0, I)``).

    With ``a = Q[i, :]`` and ``b = Q[j, :]``::

        D1_share = 2 * sum_m a_m^2 b_m^2
        D2_share = sum_{m<n} (a_m b_n + a_n b_m)^2      (D1 + D2 = 1)

    For a Givens rotation of angle ``theta`` this reduces to ``sin^2(2 theta)``
    and ``cos^2(2 theta)``. The Haar expectation of ``D1_share`` is ``2/(p+2)``.
    """
    row_i = np.asarray(Q)[i, :]
    row_j = np.asarray(Q)[j, :]
    order1 = float(2.0 * np.sum(row_i ** 2 * row_j ** 2))
    outer = np.outer(row_i, row_j)
    symmetric = outer + outer.T
    order2 = float(np.sum(np.triu(symmetric, 1) ** 2))
    return dict(D1_share=order1, D2_share=order2, total=order1 + order2)


def givens_truth(theta_deg: float, ground_truth: Dict) -> Dict[str, float]:
    """Analytic ground truth for an order-2 :func:`planted_interaction` design
    observed through :func:`givens_basis` at ``theta_deg``.

    Returns ``N_true`` plus the order-1/order-2 shares of the planted term.
    """
    theta = np.radians(theta_deg)
    order1 = float(np.sin(2 * theta) ** 2)
    order2 = float(np.cos(2 * theta) ** 2)
    var_int = ground_truth["var_interaction"]
    signal = ground_truth["var_main"] + var_int
    return dict(theta_deg=float(theta_deg),
                D1_share_of_interaction=order1,
                D2_share_of_interaction=order2,
                N_true=float(var_int * order2 / signal) if signal > 0 else np.nan)
