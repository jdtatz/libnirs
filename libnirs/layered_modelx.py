from functools import partial
from itertools import batched, chain, starmap
from math import inf, pi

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


def hankel_integrand(integrand, s, r, /, *args, xp=None):
    # FIXME: scipy.integrate.tanhsinh makes `s` complex if any of the args are complex [TODO: send a fix upstream]
    if iscomplexobj(s, xp=xp):
        s = s.real
    return s * j0(s * r, xp=xp) * integrand(s, *args)


def hankel_transform(integrand, rho, /, *integrand_args, xp, quad_kwargs=None):
    if quad_kwargs is None:
        quad_kwargs = {}
    return quad(partial(hankel_integrand, integrand, xp=xp), 0, inf, args=(rho, *integrand_args), xp=xp, **quad_kwargs)


def _n_layer_refl(s, z0, zb, ls, D, k2, *, xp):
    """alpha = sqrt(s^2 + k^2)"""
    n = len(D)
    s2 = s * s

    d2 = D[n - 1]
    d1 = D[n - 2]
    alpha2 = xp.sqrt(s2 + k2[n - 1])
    alpha1 = xp.sqrt(s2 + k2[n - 2])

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


def _splat_n_layer_refl(s, z0, zb, D_0, k2_0, *args, xp):
    nlayer, r = divmod(len(args), 3)
    if r != 0:
        raise ValueError
    ls, D_rest, k2_rest = zip(*batched(args, 3)) if nlayer else ((), (), ())
    D = (D_0, *D_rest)
    k2 = (k2_0, *k2_rest)
    return _n_layer_refl(s, z0, zb, ls, D, k2, xp=xp)


def _prep_splat(ls, D, k2):
    if len(D) != (1 + len(ls)):
        raise ValueError
    if len(D) != len(k2):
        raise ValueError
    return (D[0], k2[0], *chain.from_iterable(zip(ls, D[1:], k2[1:])))


def hankel_n_layer_reflectance(rho, z0, zb, ls, D, k2, *, xp, quad_kwargs=None):
    return hankel_transform(partial(_splat_n_layer_refl, xp=xp), rho, z0, zb, *_prep_splat(ls, D, k2), xp=xp, quad_kwargs=quad_kwargs)


def _D(mua, musp):
    return 1 / (3 * (mua + musp))


def _map_tuples(func, *tuples):
    return tuple(starmap(func, zip(*tuples, strict=True)))


def _ss_k2(mua, D):
    return mua / D


def model_nlayer_ss(rho, mua, musp, depths, n_media, n_ext, *, xp=None, quad_kwargs=None):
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
    return hankel_n_layer_reflectance(rho, z0, zb, depths, D, k2, xp=xp, quad_kwargs=quad_kwargs) / (2 * pi)


def _fd_k2(src_k, mua, D):
    return (mua + 1j * src_k) / D


def model_nlayer_fd(rho, mua, musp, depths, spatial_freq, n_media, n_ext, *, xp=None, quad_kwargs=None):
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
    return hankel_n_layer_reflectance(rho, z0, zb, depths, D, k2, xp=xp, quad_kwargs=quad_kwargs) / (2 * pi)


def _g1_k2(tau, k0, mua, musp, D, bfi):
    return (mua + 2 * musp * k0**2 * bfi * tau) / D


def model_nlayer_g1_unnorm(rho, mua, musp, depths, bfi, wavelength, tau, n_media, n_ext, *, xp=None, quad_kwargs=None):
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
    return hankel_n_layer_reflectance(rho, z0, zb, depths, D, k2, xp=xp, quad_kwargs=quad_kwargs) / (2 * pi)
