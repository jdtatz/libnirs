from functools import partial
from itertools import batched, chain, starmap
from math import inf, pi

import scipy.fft

from .modelx import _impedence
from .quadrature import quad
from .utilsx import arraylike_namespace, iscomplexobj


def gamma(x, *, xp=None):
    from array_api_compat import is_jax_namespace

    xp = arraylike_namespace(x) if xp is None else xp

    if hasattr(xp, "gamma"):
        return xp.gamma(x)
    elif hasattr(xp, "special") and hasattr(xp.special, "gamma"):
        return xp.special.gamma(x)
    elif is_jax_namespace(xp):
        from jax.scipy.special import gamma as _jax_gamma

        return _jax_gamma(x)
    else:
        from scipy.special import gamma as _sc_gamma

        return _sc_gamma(x)


def loggamma(x, *, xp=None):
    from array_api_compat import is_jax_namespace

    xp = arraylike_namespace(x) if xp is None else xp

    if hasattr(xp, "loggamma"):
        return xp.loggamma(x)
    elif hasattr(xp, "special") and hasattr(xp.special, "loggamma"):
        return xp.special.loggamma(x)
    elif is_jax_namespace(xp):
        from jax.scipy.special import loggamma as _jax_loggamma

        return _jax_loggamma(x)
    else:
        from scipy.special import loggamma as _sc_loggamma

        return _sc_loggamma(x)


def j0(x, *, xp=None):
    from array_api_compat import is_jax_namespace

    xp = arraylike_namespace(x) if xp is None else xp

    if hasattr(xp, "j0"):
        return xp.j0(x)
    elif hasattr(xp, "special") and hasattr(xp.special, "j0"):
        return xp.special.j0(x)
    elif is_jax_namespace(xp):
        try:
            from jax.scipy.special import j0 as _jax_j0

            return _jax_j0(x)
        except ImportError:
            from jax.scipy.special import jn as _jax_jn

            return _jax_jn(0, x)
    else:
        from scipy.special import j0 as _sc_j0

        return _sc_j0(x)


def fourier_bessel_j0(omega, *, xp=None):
    return gamma((1 - 1j * omega) / 2, xp=xp) / gamma((1 + 1j * omega) / 2, xp=xp) * 2 ** (-1j * omega)


def _log_fourier_bessel_j0(omega, offset=0, *, xp=None):
    xp = arraylike_namespace(omega) if xp is None else xp
    # LN_2 = log(2)
    LN_2 = 0.693147180559945309417232121458176568

    return loggamma((1 - 1j * omega) / 2, xp=xp) - loggamma((1 + 1j * omega) / 2, xp=xp) - 1j * omega * (LN_2 - offset)


def hankel_integrand(integrand, s, r, /, *args, xp=None):
    # FIXME: scipy.integrate.tanhsinh makes `s` complex if any of the args are complex [TODO: send a fix upstream]
    if iscomplexobj(s, xp=xp):
        s = s.real
    return s * j0(s * r, xp=xp) * integrand(s, *args)


def hankel_transform(integrand, rho, /, *integrand_args, xp, quad_kwargs=None):
    if quad_kwargs is None:
        quad_kwargs = {}
    return quad(partial(hankel_integrand, integrand, xp=xp), 0, inf, args=(rho, *integrand_args), xp=xp, **quad_kwargs)


def _fast_hankel_transform_inner(vals, /, dln, offset=0, xp=None, axis: int = -1, fft=None):
    xp = arraylike_namespace(vals, dln, offset) if xp is None else xp
    if fft is None:
        fft = xp.fft
    is_complex = iscomplexobj(vals, xp=xp)

    npoints = vals.shape[axis]
    wq = 2 * pi * (fft.fftfreq if is_complex else fft.rfftfreq)(npoints, dln)
    log_coefs = _log_fourier_bessel_j0(wq, offset, xp=xp)

    fres = (fft.fft if is_complex else fft.rfft)(vals, axis=axis)
    # FIXME: this will break if `axis != -1`
    fres *= xp.exp(-log_coefs)
    hres = (fft.ifft if is_complex else fft.irfft)(fres, axis=axis)
    return xp.flip(hres, axis=axis)


def _vec_interp(x, xvals, fvals, /, *, xp=None):
    """vectorized version of `xp.interp`"""
    from array_api_compat import is_jax_namespace

    xp = arraylike_namespace(x, xvals, fvals) if xp is None else xp

    if is_jax_namespace(xp):
        # TODO: jit compile and cache the wrapped function
        wrapped = xp.vectorize(xp.interp, signature="(),(n),(n)->()")
        return wrapped(x, xvals, fvals)

    assert xp.ndim(xvals) == 1
    # TODO: handle `x < xvals[0] or x >= xvals[-1]`
    if xp.any(xp.less(x, xvals[0]) | xp.greater_equal(x, xvals[-1])):
        raise ValueError
    (nvals,) = xp.shape(xvals)
    assert xp.shape(fvals)[-1] == nvals
    idx = xp.searchsorted(xvals, x, side="right") - 1
    # NOTE: assuming fvals.size >> x.size, so defer slope calc till after xp.take
    # slopes = xp.diff(fvals, axis=-1) / xp.diff(xvals)
    lx = xp.take(xvals, idx, axis=0)
    rx = xp.take(xvals, 1 + idx, axis=0)
    # NOTE: take_along_axis requires both inputs to have the same number of dims
    batch_shape = xp.broadcast_shapes(idx.shape, fvals.shape[:-1])
    fvals = xp.broadcast_to(fvals, (*batch_shape, fvals.shape[-1]))
    idx = xp.broadcast_to(xp.expand_dims(idx, axis=-1), (*batch_shape, 1))
    ly = xp.squeeze(xp.take_along_axis(fvals, idx, axis=-1), axis=-1)
    ry = xp.squeeze(xp.take_along_axis(fvals, 1 + idx, axis=-1), axis=-1)
    slope = (ry - ly) / (rx - lx)
    res = slope * (x - lx) + ly
    # TODO: handle nans likes numpy does?
    # res = xp.where(xp.isnan(res), slope * (x - rx) + ry, res)
    # res = xp.where(xp.isnan(res) & (ly == ry), ly, res)
    return xp.where(x == lx, ly, res)


def _fast_hankel_transform(integrand, rho, /, *integrand_args, log_limits: float | tuple[float, float], npoints: int, xp=None):
    xp = arraylike_namespace(*integrand_args) if xp is None else xp
    # NOTE: The `retstep` param is not a part of the standard `xp.linspace`
    match log_limits:
        case (start, end):
            log_s = xp.linspace(start, end, npoints)
            dln = (end - start) / (npoints - 1)
        case sym_lim:
            log_s = xp.linspace(-sym_lim, sym_lim, npoints)
            dln = (2 * sym_lim) / (npoints - 1)
    # NOTE: `fhtoffset` is numpy only, so cant use `dln = log_s[1] - log_s[0]`
    # TODO: what shoudl `initial` be?
    offset = scipy.fft.fhtoffset(dln, 0, initial=0)
    # NOTE: `fhtoffset` returns a scalar `numpy.float64`, convert it to a float for array-api compat
    offset = float(offset)
    log_r = xp.flip(offset - log_s)
    r = xp.exp(log_r)
    s = xp.exp(log_s)
    res = s * integrand(s, *(xp.expand_dims(a, axis=-1) if xp.ndim(a) else a for a in integrand_args))
    hres = _fast_hankel_transform_inner(res, dln, offset=offset, xp=xp) / r
    # TODO: `interp(log(rho), log_r, _)` or `interp(rho, exp(log_r), _)`
    return _vec_interp(rho, xp.exp(log_r), hres, xp=xp)


def _n_layer_refl(s, z0, zb, ls, D, k2, *, xp):
    n = len(D)
    s2 = s * s

    d2 = D[n - 1]
    d1 = D[n - 2]
    alpha2 = xp.sqrt(s2 + k2[n - 1])
    alpha1 = xp.sqrt(s2 + k2[n - 2])

    # TODO: raise an error if z0 > ls[0]

    if n == 2:
        l1 = ls[0]
        signal = (xp.cosh((-z0 + l1) * alpha1) * d1 * alpha1 + xp.sinh((-z0 + l1) * alpha1) * d2 * alpha2) / (
            d1 * alpha1 * (xp.cosh(l1 * alpha1) + zb * xp.sinh(l1 * alpha1) * alpha1)
            + d2 * (xp.sinh(l1 * alpha1) + zb * xp.cosh(l1 * alpha1) * alpha1) * alpha2
        )
        # FIXME: overflow
        signal = xp.nan_to_num(signal)
        return signal

    k_num = (alpha1 * d1 - alpha2 * d2) * xp.exp(-ls[-1] * (alpha1 + alpha2))
    k_dem = (alpha1 * d1 + alpha2 * d2) * xp.exp(ls[-1] * (alpha1 - alpha2))

    d1, d2 = D[n - 3], d1
    alpha1, alpha2 = xp.sqrt(s2 + k2[n - 3]), alpha1
    for i in range(n - 3, 0, -1):
        adi = alpha1 * d1
        adn = alpha2 * d2
        kaa = (adi + adn) * xp.exp(-ls[i] * (alpha1 - alpha2))
        kab = (adi - adn) * xp.exp(-ls[i] * (alpha1 + alpha2))
        kba = (adi - adn) * xp.exp(ls[i] * (alpha1 + alpha2))
        kbb = (adi + adn) * xp.exp(ls[i] * (alpha1 - alpha2))
        k_num, k_dem = kaa * k_num + kab * k_dem, kba * k_num + kbb * k_dem

        d1, d2 = D[i - 1], d1
        alpha1, alpha2 = xp.sqrt(s2 + k2[i - 1]), alpha1
    l1 = ls[0]
    signal = (
        xp.cosh((-z0 + l1) * alpha1) * (k_dem + xp.exp(2 * l1 * alpha2) * k_num) * d1 * alpha1
        + (k_dem - xp.exp(2 * l1 * alpha2) * k_num) * xp.sinh((-z0 + l1) * alpha1) * d2 * alpha2
    ) / (
        (k_dem + xp.exp(2 * l1 * alpha2) * k_num) * d1 * alpha1 * (xp.cosh(l1 * alpha1) + zb * xp.sinh(l1 * alpha1) * alpha1)
        + (k_dem - xp.exp(2 * l1 * alpha2) * k_num) * d2 * (xp.sinh(l1 * alpha1) + zb * xp.cosh(l1 * alpha1) * alpha1) * alpha2
    )
    # FIXME: overflow
    signal = xp.nan_to_num(signal)
    return signal


def _log_cosh_lim(x, *, xp=None):
    xp = arraylike_namespace(x) if xp is None else xp

    z = abs(x.real) - xp.log(2)
    if iscomplexobj(x, xp=xp):
        # TODO: replace `arctan2(sin(_), cos(_))` with a `wrap_radians(_)`
        z = z + 1j * xp.sign(x.real) * xp.arctan2(xp.sin(x.imag), xp.cos(x.imag))
    return z


def _log_cosh(x, *, xp=None):
    xp = arraylike_namespace(x) if xp is None else xp
    return xp.log(xp.cosh(x))


def log_cosh(x, *, xp=None):
    import array_api_extra as xpx

    xp = arraylike_namespace(x) if xp is None else xp

    dtype = xp.result_type(x, xp.float32)
    if xp.isdtype(dtype, (xp.float32, xp.complex64)):
        brkpt = 89.4
    elif xp.isdtype(dtype, (xp.float64, xp.complex128)):
        brkpt = 710.4
    else:
        return _log_cosh(x, xp=xp)

    return xpx.apply_where(abs(x.real) > brkpt, x, partial(_log_cosh_lim, xp=xp), partial(_log_cosh, xp=xp), xp=xp)


def _log_sinh_lim(x, *, xp=None):
    xp = arraylike_namespace(x) if xp is None else xp

    z = abs(x.real) - xp.log(2)
    if iscomplexobj(x, xp=xp):
        z = z + 1j * xp.arctan2(xp.sin(x.imag), xp.sign(x.real) * xp.cos(x.imag))
    return z


def _log_sinh(x, *, xp=None):
    xp = arraylike_namespace(x) if xp is None else xp
    return xp.log(xp.sinh(x))


def log_sinh(x, *, xp=None):
    import array_api_extra as xpx

    xp = arraylike_namespace(x) if xp is None else xp

    dtype = xp.result_type(x, xp.float32)
    if xp.isdtype(dtype, (xp.float32, xp.complex64)):
        brkpt = 89.4
    elif xp.isdtype(dtype, (xp.float64, xp.complex128)):
        brkpt = 710.4
    else:
        return _log_sinh(x, xp=xp)

    if iscomplexobj(x, xp=xp):
        abs_x = abs(x.real)
    else:
        # NOTE: lie so if x is real and negative then need to return nan
        abs_x = x
    return xpx.apply_where(abs_x > brkpt, x, partial(_log_sinh_lim, xp=xp), partial(_log_sinh, xp=xp), xp=xp)


def logaddexp(x1, x2, *, xp=None):
    """`log(exp(x1) + exp(x2))`"""
    from array_api_compat import is_jax_namespace

    xp = arraylike_namespace(x1, x2) if xp is None else xp

    # FIXME: only jax supports logaddexp with complex values
    if (iscomplexobj(x1, xp=xp) or iscomplexobj(x2, xp=xp)) and not is_jax_namespace(xp):
        from scipy.special import logsumexp

        x1, x2 = xp.broadcast_arrays(x1, x2)
        return logsumexp([x1, x2], axis=0)
    else:
        return xp.logaddexp(x1, x2)


def log1mexp(x, *, xp=None):
    """`log(1 - exp(x))`"""
    import array_api_extra as xpx

    # LN_2 = log(2)
    LN_2 = 0.693147180559945309417232121458176568

    xp = arraylike_namespace(x) if xp is None else xp
    if iscomplexobj(x, xp=xp):
        raise NotImplementedError
    return xpx.apply_where(x < -LN_2, x, lambda x: xp.log1p(-xp.exp(x)), lambda x: xp.log(-xp.expm1(x)), xp=xp)


def logsubexp(x1, x2, *, xp=None):
    """`log(exp(x1) - exp(x2))`"""
    xp = arraylike_namespace(x1, x2) if xp is None else xp

    # FIXME: there is no `logsubexp` in any standard
    if iscomplexobj(x1, xp=xp) or iscomplexobj(x2, xp=xp):
        # FIXME: actually implement it instead of using this hack
        return xp.log(xp.exp(x1) - xp.exp(x2))
    return x1 + log1mexp(x2 - x1, xp=xp)


def _log_nlayer_refl(s, z0, zb, ls, D, k2, *, xp, log: bool):
    n = len(D)
    s2 = s * s
    log_s2 = 2 * xp.log(s)
    log_zb = xp.log(zb)

    d2 = D[n - 1]
    d1 = D[n - 2]
    alpha2 = xp.sqrt(s2 + k2[n - 1])
    alpha1 = xp.sqrt(s2 + k2[n - 2])

    log_d2 = xp.log(d2)
    log_d1 = xp.log(d1)
    log_alpha2 = logaddexp(log_s2, xp.log(k2[n - 1]), xp=xp) / 2
    log_alpha1 = logaddexp(log_s2, xp.log(k2[n - 2]), xp=xp) / 2

    # TODO: raise an error if z0 > ls[0]

    if n == 2:
        l1 = ls[0]
        log_signal = logaddexp(
            log_cosh((-z0 + l1) * alpha1, xp=xp) + log_d1 + log_alpha1,
            log_sinh((-z0 + l1) * alpha1, xp=xp) + log_d2 + log_alpha2,
            xp=xp,
        ) - logaddexp(
            log_d1 + log_alpha1 + logaddexp(log_cosh(l1 * alpha1, xp=xp), log_zb + log_sinh(l1 * alpha1, xp=xp) + log_alpha1, xp=xp),
            log_d2 + log_alpha2 + logaddexp(log_sinh(l1 * alpha1, xp=xp), log_zb + log_cosh(l1 * alpha1, xp=xp) + log_alpha1, xp=xp),
            xp=xp,
        )
        return log_signal if log else xp.exp(log_signal)

    if not all(map(partial(iscomplexobj, xp=xp), k2)):
        raise NotImplementedError("TODO: only the complex version is implemented for nlayer > 2")

    log_k_num = logsubexp(log_alpha1 + log_d1, log_alpha2 + log_d2, xp=xp) + (-ls[-1] * (alpha1 + alpha2))
    log_k_dem = logaddexp(log_alpha1 + log_d1, log_alpha2 + log_d2, xp=xp) + (ls[-1] * (alpha1 - alpha2))

    d1, d2 = D[n - 3], d1
    alpha1, alpha2 = xp.sqrt(s2 + k2[n - 3]), alpha1
    log_d1, log_d2 = xp.log(D[n - 3]), log_d1
    log_alpha1, log_alpha2 = logaddexp(log_s2, xp.log(k2[n - 3]), xp=xp) / 2, log_alpha1
    for i in range(n - 3, 0, -1):
        log_adi = log_alpha1 + log_d1
        log_adn = log_alpha2 + log_d2
        log_kaa = logaddexp(log_adi, log_adn, xp=xp) - (ls[i] * (alpha1 - alpha2))
        log_kab = logsubexp(log_adi, log_adn, xp=xp) - (ls[i] * (alpha1 + alpha2))
        log_kba = logsubexp(log_adi, log_adn, xp=xp) + (ls[i] * (alpha1 + alpha2))
        log_kbb = logaddexp(log_adi, log_adn, xp=xp) + (ls[i] * (alpha1 - alpha2))
        log_k_num, log_k_dem = (
            logaddexp(log_kaa + log_k_num, log_kab + log_k_dem, xp=xp),
            logaddexp(log_kba + log_k_num, log_kbb + log_k_dem, xp=xp),
        )

        d1, d2 = D[i - 1], d1
        alpha1, alpha2 = xp.sqrt(s2 + k2[i - 1]), alpha1

        log_d1, log_d2 = xp.log(D[i - 1]), log_d1
        log_alpha1, log_alpha2 = logaddexp(log_s2, xp.log(k2[i - 1]), xp=xp) / 2, log_alpha1
    l1 = ls[0]
    log_signal = logaddexp(
        log_cosh((-z0 + l1) * alpha1, xp=xp) + logaddexp(log_k_dem, (2 * l1 * alpha2) + log_k_num, xp=xp) + log_d1 + log_alpha1,
        log_sinh((-z0 + l1) * alpha1, xp=xp) + logsubexp(log_k_dem, (2 * l1 * alpha2) + log_k_num, xp=xp) + log_d2 + log_alpha2,
        xp=xp,
    ) - logaddexp(
        logaddexp(log_k_dem, (2 * l1 * alpha2) + log_k_num, xp=xp)
        + log_d1
        + log_alpha1
        + logaddexp(log_cosh(l1 * alpha1, xp=xp), log_zb + log_sinh(l1 * alpha1, xp=xp) + log_alpha1, xp=xp),
        logsubexp(log_k_dem, (2 * l1 * alpha2) + log_k_num, xp=xp)
        + log_d2
        + log_alpha2
        + logaddexp(log_sinh(l1 * alpha1, xp=xp), log_zb + log_cosh(l1 * alpha1, xp=xp) + log_alpha1, xp=xp),
        xp=xp,
    )
    return log_signal if log else xp.exp(log_signal)


def _unsplat(D_0, k2_0, *args):
    nlayer, r = divmod(len(args), 3)
    if r != 0:
        raise ValueError
    ls, D_rest, k2_rest = zip(*batched(args, 3)) if nlayer else ((), (), ())
    D = (D_0, *D_rest)
    k2 = (k2_0, *k2_rest)
    return ls, D, k2


def _splat_n_layer_refl(s, z0, zb, D_0, k2_0, *args, xp):
    return _n_layer_refl(s, z0, zb, *_unsplat(D_0, k2_0, *args), xp=xp)


def _splat_log_n_layer_refl(s, z0, zb, D_0, k2_0, *args, xp, log: bool):
    return _log_nlayer_refl(s, z0, zb, *_unsplat(D_0, k2_0, *args), xp=xp, log=log)


def _prep_splat(ls, D, k2):
    if len(D) != (1 + len(ls)):
        raise ValueError
    if len(D) != len(k2):
        raise ValueError
    return (D[0], k2[0], *chain.from_iterable(zip(ls, D[1:], k2[1:])))


def _nlayer_reflectance_quad(rho, z0, zb, ls, D, k2, *, xp, quad_kwargs=None):
    return hankel_transform(partial(_splat_n_layer_refl, xp=xp), rho, z0, zb, *_prep_splat(ls, D, k2), xp=xp, quad_kwargs=quad_kwargs)


def _nlayer_reflectance_fht(rho, z0, zb, ls, D, k2, *, xp, fht_kwargs=None):
    if fht_kwargs is None:
        fht_kwargs = {}
    integrand = partial(_splat_log_n_layer_refl, xp=xp, log=False)
    return _fast_hankel_transform(integrand, rho, z0, zb, *_prep_splat(ls, D, k2), xp=xp, **fht_kwargs)


def _D(mua, musp):
    return 1 / (3 * (mua + musp))


def _map_tuples(func, *tuples):
    return tuple(starmap(func, zip(*tuples, strict=True)))


def _ss_k2(mua, D):
    return mua / D


def model_nlayer_ss_quad(rho, mua, musp, depths, n_media, n_ext, *, xp=None, quad_kwargs=None):
    """Model Steady-State Reflectance in N Layers with Partial-Current Boundary Condition.
    Source: "Noninvasive determination of the optical properties of two-layered turbid media"
    parameters:
        rho := Source-Detector Seperation [length]
        mua := N Absorption Coefficients [1/length]
        musp := N Reduced Scattering Coefficients [1/length]
        depths := N-1 Layer Depths
        n_media := Media Index of Refraction []
        n_ext := External Index of Refraction []
    """
    xp = arraylike_namespace(rho, *mua, *musp, *depths, n_media, n_ext) if xp is None else xp
    imp = _impedence(n_media, n_ext, xp=xp)
    D = _map_tuples(_D, mua, musp)
    D1 = D[0]
    z0 = 3 * D1
    # assert depths[0] >= z0
    zb = 2 * D1 * imp
    k2 = _map_tuples(_ss_k2, mua, D)
    return _nlayer_reflectance_quad(rho, z0, zb, depths, D, k2, xp=xp, quad_kwargs=quad_kwargs) / (2 * pi)


# TODO: deprecate
model_nlayer_ss = model_nlayer_ss_quad


def model_nlayer_ss_fht(rho, mua, musp, depths, n_media, n_ext, *, xp=None, fht_kwargs=None):
    """Model Steady-State Reflectance in N Layers with Partial-Current Boundary Condition.
    Source: "Noninvasive determination of the optical properties of two-layered turbid media"
    parameters:
        rho := Source-Detector Seperation [length]
        mua := N Absorption Coefficients [1/length]
        musp := N Reduced Scattering Coefficients [1/length]
        depths := N-1 Layer Depths
        n_media := Media Index of Refraction []
        n_ext := External Index of Refraction []
    """
    xp = arraylike_namespace(rho, *mua, *musp, *depths, n_media, n_ext) if xp is None else xp
    imp = _impedence(n_media, n_ext, xp=xp)
    D = _map_tuples(_D, mua, musp)
    D1 = D[0]
    z0 = 3 * D1
    # assert depths[0] >= z0
    zb = 2 * D1 * imp
    k2 = _map_tuples(_ss_k2, mua, D)
    return _nlayer_reflectance_fht(rho, z0, zb, depths, D, k2, xp=xp, fht_kwargs=fht_kwargs) / (2 * pi)


# TODO: deprecate
model_nlayer_ss_fft = model_nlayer_ss_fht


def _fd_k2(src_k, mua, D):
    return (mua + 1j * src_k) / D


def model_nlayer_fd_quad(rho, mua, musp, depths, spatial_freq, n_media, n_ext, *, xp=None, quad_kwargs=None):
    """Model Frequency-Domain Reflectance in N Layers with Partial-Current Boundary Condition.
    Source: "Noninvasive determination of the optical properties of two-layered turbid media"
    parameters:
        rho := Source-Detector Seperation [length]
        mua := N Absorption Coefficents [1/length]
        musp := N Reduced Scattering Coefficents [1/length]
        depths := N-1 Layer Depths
        freq := Spatial Frequncy of the Source Modulation in vacuum (`ξ = freq / c`) [1/length]
        n := Media Index of Refraction []
        n_ext := External Index of Refraction []
    """
    xp = arraylike_namespace(rho, *mua, *musp, *depths, spatial_freq, n_media, n_ext) if xp is None else xp
    imp = _impedence(n_media, n_ext, xp=xp)
    D = _map_tuples(_D, mua, musp)
    D1 = D[0]
    z0 = 3 * D1
    # assert depths[0] >= z0
    zb = 2 * D1 * imp
    src_k = 2 * pi * n_media * spatial_freq
    k2 = _map_tuples(partial(_fd_k2, src_k), mua, D)
    return _nlayer_reflectance_quad(rho, z0, zb, depths, D, k2, xp=xp, quad_kwargs=quad_kwargs) / (2 * pi)


# TODO: deprecate
model_nlayer_fd = model_nlayer_fd_quad


def model_nlayer_fd_fht(rho, mua, musp, depths, spatial_freq, n_media, n_ext, *, xp=None, fht_kwargs=None):
    """Model Frequency-Domain Reflectance in N Layers with Partial-Current Boundary Condition.
    Source: "Noninvasive determination of the optical properties of two-layered turbid media"
    parameters:
        rho := Source-Detector Seperation [length]
        mua := N Absorption Coefficents [1/length]
        musp := N Reduced Scattering Coefficents [1/length]
        depths := N-1 Layer Depths
        freq := Spatial Frequncy of the Source Modulation in vacuum (`ξ = freq / c`) [1/length]
        n := Media Index of Refraction []
        n_ext := External Index of Refraction []
    """
    xp = arraylike_namespace(rho, *mua, *musp, *depths, spatial_freq, n_media, n_ext) if xp is None else xp
    imp = _impedence(n_media, n_ext, xp=xp)
    D = _map_tuples(_D, mua, musp)
    D1 = D[0]
    z0 = 3 * D1
    # assert depths[0] >= z0
    zb = 2 * D1 * imp
    src_k = 2 * pi * n_media * spatial_freq
    k2 = _map_tuples(partial(_fd_k2, src_k), mua, D)
    return _nlayer_reflectance_fht(rho, z0, zb, depths, D, k2, xp=xp, fht_kwargs=fht_kwargs) / (2 * pi)


# TODO: deprecate
model_nlayer_fd_fft = model_nlayer_fd_fht


def _g1_k2(tau, k0, mua, musp, D, bfi):
    return (mua + 2 * musp * k0**2 * bfi * tau) / D


def model_nlayer_g1_unnorm_quad(rho, mua, musp, depths, bfi, wavelength, tau, n_media, n_ext, *, xp=None, quad_kwargs=None):
    """Model G1 (unnormalized electric field autocorrelation) for Diffuse Correlation Spectroscopy in N Layers with Partial-Current Boundary Condition.
    Source1: "Noninvasive determination of the optical properties of two-layered turbid media"
    Source2: "Diffuse optics for tissue monitoring and tomography"
    parameters:
        rho := Source-Detector Seperation [length]
        mua := N Absorption Coefficents [1/length]
        musp := N Reduced Scattering Coefficents [1/length]
        depths := N-1 Layer Depths
        bfi := N Blood Flow indices []
        wavelength := Measurement Wavelength [length]
        tau := Correlation Time [time]
        n := Media Index of Refraction []
        n_ext := External Index of Refraction []
    """
    xp = arraylike_namespace(rho, *mua, *musp, *depths, *bfi, wavelength, tau, n_media, n_ext) if xp is None else xp
    imp = _impedence(n_media, n_ext, xp=xp)
    D = _map_tuples(_D, mua, musp)
    D1 = D[0]
    z0 = 3 * D1
    assert depths[0] >= z0
    zb = 2 * D1 * imp
    k0 = 2 * pi * n_media / wavelength
    k2 = _map_tuples(partial(_g1_k2, tau, k0), mua, musp, D, bfi)
    return _nlayer_reflectance_quad(rho, z0, zb, depths, D, k2, xp=xp, quad_kwargs=quad_kwargs) / (2 * pi)


# TODO: deprecate
model_nlayer_g1_unnorm = model_nlayer_g1_unnorm_quad


def model_nlayer_g1_unnorm_fht(rho, mua, musp, depths, bfi, wavelength, tau, n_media, n_ext, *, xp=None, fht_kwargs=None):
    """Model G1 (unnormalized electric field autocorrelation) for Diffuse Correlation Spectroscopy in N Layers with Partial-Current Boundary Condition.
    Source1: "Noninvasive determination of the optical properties of two-layered turbid media"
    Source2: "Diffuse optics for tissue monitoring and tomography"
    parameters:
        rho := Source-Detector Seperation [length]
        mua := N Absorption Coefficents [1/length]
        musp := N Reduced Scattering Coefficents [1/length]
        depths := N-1 Layer Depths
        bfi := N Blood Flow indices []
        wavelength := Measurement Wavelength [length]
        tau := Correlation Time [time]
        n := Media Index of Refraction []
        n_ext := External Index of Refraction []
    """
    xp = arraylike_namespace(rho, *mua, *musp, *depths, *bfi, wavelength, tau, n_media, n_ext) if xp is None else xp
    imp = _impedence(n_media, n_ext, xp=xp)
    D = _map_tuples(_D, mua, musp)
    D1 = D[0]
    z0 = 3 * D1
    assert depths[0] >= z0
    zb = 2 * D1 * imp
    k0 = 2 * pi * n_media / wavelength
    k2 = _map_tuples(partial(_g1_k2, tau, k0), mua, musp, D, bfi)
    return _nlayer_reflectance_fht(rho, z0, zb, depths, D, k2, xp=xp, fht_kwargs=fht_kwargs) / (2 * pi)


# TODO: deprecate
model_nlayer_g1_unnorm_fft = model_nlayer_g1_unnorm_fht
