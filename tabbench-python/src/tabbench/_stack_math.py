"""Convex linear stacking on out-of-fold predictions. No test labels are used here."""
import numpy as np
from scipy.optimize import brentq, linprog, minimize

from .distribution import LEVELS


# A strict inequality on its own defines an open set and need not have a
# minimizer. Give every included member a small, explicit share instead.
MIN_WEIGHT = 1e-6


def _positive_simplex(columns):
    """Reparameterize w = a + (1 - m*a)u for an ordinary simplex vector u.

    Multiplication of the returned matrix by u gives columns @ w. Both
    optimizers can therefore certify the restricted optimum directly,
    without clipping a solution fitted for a different feasible set.
    """
    m = columns.shape[1]
    free = 1. - m * MIN_WEIGHT
    if free <= 0:
        raise ValueError("Too many members for the minimum stacking weight.")
    shared = (MIN_WEIGHT * columns).sum(axis=1, keepdims=True)
    return free * columns + shared, free


def _mix(matrix, weights):
    return np.einsum("ij,j->i", matrix, weights)


def _classification(features):
    # A member assigning zero to the observed class must incur a finite penalty.
    p = np.maximum(features, np.finfo(float).eps)
    n, m = p.shape

    def evaluate(w):
        mixture = _mix(p, w)
        return -np.log(mixture).mean(), -np.einsum("i,ij->j", 1 / mixture, p) / n

    start = np.full(m, 1 / m)
    fitted = minimize(evaluate, start, jac=True, method="SLSQP", bounds=[(0, 1)] * m,
                      constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(m)},
                      options={"ftol": 1e-13, "maxiter": 200})
    w = np.maximum(fitted.x, 0)
    w = w / w.sum() if np.isfinite(w).all() and w.sum() > 0 else start
    # A solver status alone does not certify the fit. The tangent plane gives
    # a bound on the attainable improvement over the whole simplex. Refine
    # sparse/ill-conditioned fits by transferring mass between two members.
    for _ in range(500):
        loss, grad = evaluate(w)
        enter = grad.argmin()
        gap = grad @ w - grad[enter]
        if gap <= 1e-8:
            return w, loss, max(gap, 0)
        leave = np.where(w > 0, grad, -np.inf).argmax()
        base = _mix(p, w)
        delta = (p[:, enter] - p[:, leave]) * w[leave]
        end = w.copy()
        end[enter] += w[leave]
        end[leave] = 0
        right = _mix(p, end)

        def slope(t):
            return -np.mean(delta / ((1 - t) * base + t * right))

        fraction = 1.0 if slope(1) <= 0 else brentq(slope, 0, 1, xtol=1e-15)
        w = (1 - fraction) * w + fraction * end
    raise RuntimeError("The cross-entropy stacking optimizer did not converge.")


def _ranks(n):
    """Linear coefficients of the profiled pinball risk on ordered residuals.

    For a fixed tau, the coefficient at zero-based rank j before averaging
    over rows is tau - clip(n*tau - j, 0, 1). Count the whole and fractional
    contributions on the exact grid 1/200, ..., 199/200 in O(n + 199) space.
    """
    k = len(LEVELS)
    whole, part = np.divmod(n * np.arange(1, k + 1, dtype=np.int64), k + 1)
    counts = np.bincount(whole, minlength=n)
    fractions = np.bincount(whole, weights=part / (k + 1), minlength=n)
    return ((np.cumsum(counts) - fractions) / k - .5) / n


def _quantile_weights(errors, ranks):
    # On the simplex y - Xw = (y[:, None] - X)w. Intercepts absorb any
    # constant per member. Scale the variables separately for ill-conditioned
    # inputs, with w = z * basis and basis @ z = 1.
    centered = errors - errors.mean(axis=0)
    scales = np.abs(centered).mean(axis=0)
    perfect = scales == 0
    if perfect.any():
        return perfect / perfect.sum(), 0.
    scale = scales.min()
    basis = scale / scales
    centered /= scales
    planes = []
    best = np.inf
    optimum = None

    def evaluate(z):
        nonlocal best, optimum
        order = _mix(centered, z).argsort()
        coeff = np.empty_like(ranks)
        coeff[order] = ranks
        # Sorting maximizes the dot product with the increasing rank
        # coefficients. Each permutation therefore supplies a global lower
        # bound, even at a tie where the gradient is not unique.
        plane = np.einsum("i,ij->j", coeff, centered)
        planes.append(plane)
        value = plane @ z
        mass = basis @ z
        if mass > 0 and value / mass < best:
            best, optimum = value / mass, (basis * z) / mass
        return value, plane

    m = len(basis)
    start = np.full(m, 1 / basis.sum())
    # Use SLSQP to find useful supporting planes quickly. The subsequent
    # small LP, not the smooth solver's status, certifies the objective.
    minimize(evaluate, start, jac=True, method="SLSQP", bounds=[(0, None)] * m,
             constraints={"type": "eq", "fun": lambda z: basis @ z - 1, "jac": lambda z: basis},
             options={"ftol": 1e-13, "maxiter": 200})
    for _ in range(200):
        if best <= 1e-9:
            return optimum, max(0., best * scale)
        # Minimize the maximum lower bound with m nonnegative variables
        # and a nonnegative epigraph variable. No n x 199 matrix is needed.
        count = len(planes)
        lower = linprog(np.r_[np.zeros(m), 1], A_ub=np.column_stack((planes, -np.ones(count))),
                        b_ub=np.zeros(count), A_eq=[np.r_[basis, 0]], b_eq=[1.], method="highs",
                        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9})
        if not lower.success:
            raise RuntimeError("Could not verify the quantile stacking fit: " + lower.message)
        gap = best - lower.fun
        if gap <= 1e-8:
            return optimum, max(gap * scale, 0.)
        trial = np.maximum(lower.x[:m], 0)
        value, _ = evaluate(trial)
        if value > best + 16 * gap:
            # When the LP trial overshoots, one more plane closer to the
            # incumbent tightens the bound on near-optimal combinations.
            center = optimum / basis
            step = max(.01, np.sqrt(gap / (value - best)))
            evaluate(center + step * (trial - center))
    raise RuntimeError("The quantile stacking optimizer did not converge.")


def fit_weights(task, y, features):
    """Fit on complete training-only out-of-fold rows with at least two members.

    The n by m columns are true-class probabilities for classification and
    point predictions for regression. Return a portable, JSON-safe layer.
    """
    x = np.asarray(features, dtype=float)
    y = np.asarray(y)
    if x.ndim != 2 or min(x.shape) < 2 or y.shape != (len(x),) or not np.isfinite(x).all():
        raise ValueError("Stacking needs two or more rows and members with finite out-of-fold predictions.")
    if task == "classification":
        if np.any((x < 0) | (x > 1)):
            raise ValueError("True-class probabilities must be between zero and one.")
        restricted, free = _positive_simplex(np.maximum(x, np.finfo(float).eps))
        u, loss, gap = _classification(restricted)
        w = MIN_WEIGHT + free * u
        return dict(weights=w.tolist(), min_weight=MIN_WEIGHT, intercepts=[], objective="cross_entropy",
                    loss=float(loss), gap=float(gap))
    if task != "regression":
        raise ValueError("Stacking requires classification or regression.")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            errors = y.astype(float)[:, None] - x
            if not np.isfinite(errors).all():
                raise ValueError("Stacking requires finite regression targets.")
            ranks = _ranks(len(y))
            restricted, free = _positive_simplex(errors)
            u, gap = _quantile_weights(restricted, ranks)
            w = MIN_WEIGHT + free * u
            ordered = np.sort(_mix(errors, w))
            # At n*tau integral any value in the gap is optimal. Take its
            # midpoint, giving the usual sample median for even-sized data.
            k = len(LEVELS)
            num = len(y) * np.arange(1, k + 1, dtype=np.int64)
            shifts = .5 * ordered[(num - 1) // (k + 1)] + .5 * ordered[num // (k + 1)]
            loss = max(float(ranks @ (ordered - ordered[len(y) // 2])), 0.)
        except FloatingPointError as exc:
            raise ValueError("Rescale the regression values before fitting a stack.") from exc
    return dict(weights=w.tolist(), min_weight=MIN_WEIGHT, intercepts=shifts.tolist(), objective="quantile_risk",
                loss=loss, gap=float(gap))


def combine(task, features, fit, *, distribution=True):
    """Apply a saved layer to refitted members in their original order."""
    if task not in ("classification", "regression") or not isinstance(fit, dict):
        raise ValueError("Invalid stacking task or fitted layer.")
    objective = "cross_entropy" if task == "classification" else "quantile_risk"
    if fit.get("objective", objective) != objective:
        raise ValueError("The stacking objective does not match the prediction task.")
    x = np.asarray(features, dtype=float)
    w = np.asarray(fit.get("weights"), dtype=float)
    b = np.asarray(fit.get("intercepts"), dtype=float)
    if (w.ndim != 1 or len(w) < 2 or not np.isfinite(w).all() or (w < 0).any()
            or not np.isclose(w.sum(), 1, rtol=1e-7, atol=1e-10)):
        raise ValueError("Stacking weights must be nonnegative and sum to one.")
    # Earlier saved recipes did not have a weight floor. Keep their exact
    # coefficients, including zero, when predicting from an old experiment.
    minimum = fit.get("min_weight", 0.)
    if (not isinstance(minimum, (int, float)) or not np.isfinite(minimum)
            or minimum < 0 or (w < minimum).any()):
        raise ValueError("A stacking weight is below the fitted minimum.")
    w = w / w.sum()
    if x.ndim < 2 or x.shape[1] != len(w) or not np.isfinite(x).all():
        raise ValueError("Expected a finite prediction column for each stacking member.")
    if task == "classification":
        if (x.ndim != 3 or x.shape[2] < 2 or (x < 0).any() or (x > 1).any() or b.shape != (0,)
                or not np.allclose(x.sum(axis=2), 1, rtol=1e-5, atol=1e-7)):
            raise ValueError("Expected aligned class probabilities from all stacking members.")
        probs = np.einsum("ijk,j->ik", x, w)
        return probs / probs.sum(axis=1, keepdims=True), None
    if x.ndim != 2 or b.shape != LEVELS.shape or not np.isfinite(b).all() or np.any(b[1:] < b[:-1]):
        raise ValueError("Expected point predictions and ordered regression intercepts.")
    with np.errstate(over="raise", invalid="raise"):
        try:
            location = _mix(x, w)
            if not np.isfinite(location).all():
                raise FloatingPointError
            point = location + b[len(LEVELS) // 2]
            return point, location[:, None] + b if distribution else None
        except FloatingPointError as exc:
            raise ValueError("Rescale the regression values before combining predictions.") from exc
