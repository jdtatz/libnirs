from functools import partial

import jax
import jax.numpy as jnp
from jax.custom_derivatives import CustomVJPPrimal, zero_from_primal


@partial(jax.custom_vjp, nondiff_argnums=[0, 1])
def custom_quadrature(integrate, f, a, b, args):
    return integrate(f, a, b, args)


def _custom_quadrature_vjp_fwd(integrate, f, a: CustomVJPPrimal, b: CustomVJPPrimal, args: tuple[CustomVJPPrimal, ...]):
    integral = integrate(f, a.value, b.value, args=tuple(arg.value for arg in args))
    aux = (a.value, a.perturbed), (b.value, b.perturbed), tuple((arg.value, arg.perturbed) for arg in args)
    return integral, aux


def _vjp_from_fwd_bwd(fwd, bwd, x, grad, *args):
    # FIXME: is this actually a good idea (to handle scipy.integrate.tanhsinh?)
    if jnp.size(x) > 1 and jnp.shape(x) != jnp.shape(grad):
        assert x.shape[:-1] == grad.shape[:-1]
        assert grad.shape[-1] == 1
        assert all(a.shape[-1] == 1 for a in args)
        inner = partial(_vjp_from_fwd_bwd, fwd, bwd)
        wrapped = jax.vmap(inner, [grad.ndim - 1] + [None] * (1 + len(args)), out_axes=grad.ndim - 1)
        out = wrapped(x, grad[..., 0], *(a[..., 0] for a in args))
        return out

    _primals_out, residuals = fwd(x, *args)
    return bwd(residuals, grad)


def _custom_quadrature_vjp_bwd(integrate, f, aux, grad):
    (a, a_p), (b, b_p), args_t = aux
    if args_t:
        args, args_p = zip(*args_t)
    else:
        args = args_p = ()

    grad_a = (-grad * f(a, *args)) if a_p else zero_from_primal(a, True)
    grad_b = (grad * f(b, *args)) if b_p else zero_from_primal(b, True)

    grad_args = []
    for i, i_p in enumerate(args_p):
        if i_p:
            fwd, bwd = jax.fwd_and_bwd(f, 1 + i, jitted=False)
            wrapped = partial(_vjp_from_fwd_bwd, fwd, bwd)
            wrapped = jax.jit(wrapped)
            grad_arg = integrate(wrapped, a, b, args=(grad, *args))
        else:
            grad_arg = zero_from_primal(args[i], True)
        grad_args.append(grad_arg)

    return grad_a, grad_b, tuple(grad_args)


custom_quadrature.defvjp(_custom_quadrature_vjp_fwd, _custom_quadrature_vjp_bwd, symbolic_zeros=True)
