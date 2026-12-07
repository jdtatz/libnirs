from collections.abc import Callable
from functools import partial
from typing import Any, Concatenate, Literal, SupportsFloat, TypeAlias

from array_api_compat import is_jax_namespace

try:
    from quadax import GaussKronrodRule, TanhSinhRule, LeibnizAdjoint, adaptive_quadrature

    _HAVE_QUADAX = True
except ImportError:
    _HAVE_QUADAX = False


def _get_quadax_rule(rule: str):
    if rule.startswith("gk"):
        order = int(rule.removeprefix("gk"))
        return GaussKronrodRule(order=order)
    elif rule == "genz-malik":
        raise NotImplementedError("quadax doesn't support n-dimensional genz-malik cubature yet")
    elif rule == "tanhsinh":
        return TanhSinhRule()
    else:
        raise ValueError(rule)


def _adaptive_quadrature(rule, f, a, b, args, **kwargs):
    # TODO: make `adjoint` a param
    y, _info = adaptive_quadrature(rule, f, (a, b), args=args, adjoint=LeibnizAdjoint(), **kwargs)
    return y


def _get_quadax_integrator(rule: str, use_custom_quadrature: bool = True, /, **kwargs):
    qrule = _get_quadax_rule(rule)
    _wrapped_quad = partial(_adaptive_quadrature, qrule, **kwargs)
    if use_custom_quadrature:
        from .jax_custom_quadrature import custom_quadrature

        return partial(custom_quadrature, _wrapped_quad)
    else:
        return _wrapped_quad


# FIXME: `scipy.integrate.quad_vec` is missing the ability to pass `nan_policy='omit'`, see https://docs.scipy.org/doc/scipy/dev/api-dev/nan_policy.html
def _fix_nans_f(f, *args, **kwargs):
    from .utilsx import arraylike_namespace

    res = f(*args, **kwargs)
    xp = arraylike_namespace(res)
    return xp.nan_to_num(res)


def _quad_vec(f, a, b, *args, **kwargs):
    from scipy.integrate import quad_vec

    # TODO: remove `float(...)` wrapping once `quad_vec` gains array-api support
    if not isinstance(a, (int, float)):
        a = float(a.flatten()[0])
    if not isinstance(b, (int, float)):
        b = float(b.flatten()[0])

    integral, _err = quad_vec(partial(_fix_nans_f, f), a, b, args=args, **kwargs)
    return integral


def _wrapped_jax_quadvec(rule, f, a, b, args, **kwargs):
    import jax

    out_type = jax.eval_shape(f, (a + b), *args)
    return jax.pure_callback(partial(_quad_vec, f, quadrature=rule, **kwargs), out_type, a, b, *args, vmap_method="broadcast_all")


def _tanhsinh(f, a, b, *args, **kwargs):
    from scipy.integrate import tanhsinh

    res = tanhsinh(f, a, b, args=args, **kwargs)
    return res.integral


def _wrapped_jax_tanhsinh(f, a, b, args, **kwargs):
    import jax

    out_type = jax.eval_shape(f, (a + b), *args)
    return jax.pure_callback(partial(_tanhsinh, f, **kwargs), out_type, a, b, *args, vmap_method="expand_dims")


# FIXME: use the actual Protocol once the array-api typing project is ready
Array: TypeAlias = Any
# TODO: include 0-dim Arrays, and maybe size=1 Arrays?
RealScalar: TypeAlias = int | float | SupportsFloat


def quad(
    # TODO: replace `...` with ParamSpec once it's valid to use `P.args` anywhere
    integrand: Callable[Concatenate[Array, ...], Array],
    a: RealScalar,
    b: RealScalar,
    *,
    # NOTE: this is `P.args`, but it's invalid to use `ParamSpecArgs` outside of annotating `*args`
    args=(),
    rule: Literal["gk21", "gk15", "tanhsinh"] = "gk21",
    _use_quadax: bool = _HAVE_QUADAX,
    _use_custom_quadrature: bool = False,
    xp,
    **kwargs,
) -> Array:
    """Compute a definite integral.

    Integrate `integrand` from `a` to `b` (possibly infinite interval)
    """
    # FIXME: this might be a mistake later if the array-api officaly adds quadrature, but with a diffrent signature
    if hasattr(xp, "quad"):
        integral, _info = xp.quad(integrand, a, b, args=args, rule=rule, **kwargs)
    elif is_jax_namespace(xp) and _use_quadax:
        assert _HAVE_QUADAX
        wrapped_integrator = _get_quadax_integrator(rule, _use_custom_quadrature, **kwargs)
        integral = wrapped_integrator(integrand, a, b, args)
    elif is_jax_namespace(xp) and rule == "tanhsinh":
        from .jax_custom_quadrature import custom_quadrature

        integral = custom_quadrature(partial(_wrapped_jax_tanhsinh, **kwargs), integrand, a, b, args)
    elif is_jax_namespace(xp):
        from .jax_custom_quadrature import custom_quadrature

        integral = custom_quadrature(partial(_wrapped_jax_quadvec, rule, **kwargs), integrand, a, b, args)
    elif rule == "tanhsinh":
        integral = _tanhsinh(integrand, a, b, *args, **kwargs)
    else:
        integral = _quad_vec(integrand, a, b, *args, quadrature=rule, **kwargs)
    return integral


def dblquad(
    # TODO: replace `...` with ParamSpec once it's valid to use `P.args` anywhere
    integrand: Callable[Concatenate[Array, Array, ...], Array],
    a: RealScalar,
    b: RealScalar,
    g: RealScalar,
    h: RealScalar,
    *,
    # NOTE: this is `P.args`, but it's invalid to use `ParamSpecArgs` outside of annotating `*args`
    args=(),
    rule: Literal["gk21", "gk15", "genz-malik"] = "gk21",
    _use_quadax: bool = _HAVE_QUADAX,
    _use_custom_quadrature: bool = True,
    xp,
) -> Array:
    """Compute a double integral.

    Return the double (definite) integral of `integrand(y, x)` from x = a..b and y = g..h.
    """
    # FIXME: this might be a mistake later if the array-api officaly adds quadrature, but with a diffrent signature
    if hasattr(xp, "dblquad"):
        integral, _info = xp.dblquad(integrand, a, b, g, h, args=args, rule=rule)
    elif is_jax_namespace(xp) and _use_quadax:
        assert _HAVE_QUADAX
        wrapped_integrator = _get_quadax_integrator(rule, _use_custom_quadrature)

        def inner_integrand(x: Array, g: RealScalar, h: RealScalar, *args):
            return wrapped_integrator(integrand, g, h, (x, *args))

        integral = wrapped_integrator(inner_integrand, a, b, (g, h, *args))
    else:
        from scipy.integrate import cubature

        def wrapped_integrand(v: Array, *args):
            # FIXME: not strictly correct
            x = v[..., 0][..., xp.newaxis]
            y = v[..., 1][..., xp.newaxis]
            return integrand(y, x, *args)

        res = cubature(wrapped_integrand, xp.stack([a, g]), xp.stack([b, h]), args=args, rule=rule)
        integral = res.estimate
    return integral
