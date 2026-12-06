from functools import partial

import jax
from jax.custom_derivatives import CustomVJPPrimal, zero_from_primal


@partial(jax.custom_vjp, nondiff_argnums=[0, 1])
def custom_quadrature(integrate, f, a, b, args):
    return integrate(f, a, b, args)


def _custom_quadrature_vjp_fwd(integrate, f, a: CustomVJPPrimal, b: CustomVJPPrimal, args: tuple[CustomVJPPrimal, ...]):
    integral = integrate(f, a.value, b.value, args=tuple(arg.value for arg in args))
    aux = (a.value, a.perturbed), (b.value, b.perturbed), tuple((arg.value, arg.perturbed) for arg in args)
    return integral, aux


def _vjp_single_inner(f, pre, post, primal):
    return f(*pre, primal, *post)


def vjp_single(f, argnum, *primals):
    pre, post = primals[:argnum], primals[1 + argnum :]

    return jax.vjp(jax.tree_util.Partial(partial(_vjp_single_inner, f), pre, post), primals[argnum])


def _wrapped_vjp_single(f, argnum, x, grad, *args):
    _primals_out, f_vjp = vjp_single(f, argnum, x, *args)
    (g_arg,) = f_vjp(grad)
    return g_arg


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
        grad_arg = (
            (integrate(jax.jit(partial(_wrapped_vjp_single, f, 1 + i)), a, b, args=(grad, *args)))
            if i_p
            else zero_from_primal(args[i], True)
        )
        grad_args.append(grad_arg)

    return grad_a, grad_b, tuple(grad_args)


custom_quadrature.defvjp(_custom_quadrature_vjp_fwd, _custom_quadrature_vjp_bwd, symbolic_zeros=True)
