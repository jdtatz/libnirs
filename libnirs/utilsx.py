import numpy as np
from array_api_compat import array_namespace, is_array_api_obj


def arraylike_namespace(*xs, default=np):
    """Wrapper for `array_api_compat.array_namespace` that returns `default` when none of `xs` are arrays."""
    if not any(map(is_array_api_obj, xs)):
        return default
    return array_namespace(*xs)


def is_static_scalar_obj(x):
    """Return True if `x` is either a python scalar or a numpy scalar object"""
    return isinstance(x, (bool, int, float, complex, type(None), np.generic))


def iscomplexobj(x, *, xp=None):
    """
    Check for a complex type or an array of complex numbers.

    The type of the input is checked, not the value. Even if the input
    has an imaginary part equal to zero, `iscomplexobj` evaluates to True.
    """
    xp = arraylike_namespace(x) if xp is None else xp
    try:
        dtype = x.dtype
    except AttributeError:
        dtype = xp.asarray(x).dtype
    return xp.isdtype(dtype, "complex floating")


def abs_square(x, *, xp=None):
    """Return `xp.square(abs(x))`."""
    xp = arraylike_namespace(x) if xp is None else xp
    if iscomplexobj(x, xp=xp):
        return xp.square(xp.real(x)) + xp.square(xp.imag(x))
    else:
        return xp.square(x)
