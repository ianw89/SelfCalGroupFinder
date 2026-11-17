import numpy as np
import os
from scipy.optimize import minimize
from matplotlib import pyplot as plt

#######################################################################################
# Integral constraint (IC) correction for wp(rp)
#
# Because the mean density is estimated from the survey itself, the measured xi is biased low by a
# (nearly) scale-independent constant (Peacock & Nicholson 1991; Roche et al. 2002; Beutler et al. 2011,
# arXiv:1106.3366 eqs. 8-9):
#
#     xi_true(s) = xi_est(s) + IC,    IC = sum_ij w_i w_j xi_model(s_ij) / sum_ij w_i w_j
#                                         = sum_s RR(s) xi_model(s) / sum_s RR(s)
#
# with RR the pair counts of the randoms (which encode the survey geometry, incl. radial selection).
# Since wp = sum_pi xi(rp, pi) dpi, the shift is the same for every rp bin:
#
#     wp_true(rp) = wp_est(rp) + IC * (total pi width)     [= 2 * pimax * IC for pi in (-pimax, pimax)]
#
# Typical use:
#     ic = compute_integral_constraint([ngc_ran_files, sgc_ran_files], bias=1.3)
#     rp, wp, cov = get_wp_ic_corrected(estimator, ic['ic'])
# fitsio, pycorr and cosmoprimo are imported lazily so the rest of this module works without them.
#######################################################################################

_trapz = getattr(np, 'trapezoid', None) or np.trapz


def get_linear_pk(z, cosmo=None, kmax=5.0, dk=5e-4):
    """
    Linear matter power spectrum at redshift z from cosmoprimo (DESI fiducial cosmology by default).

    Returns
    -------
    k : array, [h/Mpc], linear grid
    pk : array, [(Mpc/h)^3]
    f : float, linear growth rate at z
    """
    if cosmo is None:
        from cosmoprimo.fiducial import DESI
        cosmo = DESI()
    k = np.arange(dk, kmax, dk)
    pk = cosmo.get_fourier().pk_interpolator(of='delta_m').to_1d(z=z)(k)
    f = float(cosmo.get_background().growth_rate(z))
    return k, pk, f


def xi_from_pk(r, k, pk, smooth=1.0):
    """
    Monopole correlation function xi(r) = 1/(2 pi^2) int dk k^2 P(k) j0(kr), by direct integration on a linear k grid
    (adequate for r >~ 1 Mpc/h; k grid must be fine enough to resolve oscillations, dk << 2pi/r).
    A Gaussian damping exp(-(k*smooth)^2) [smooth in Mpc/h] regulates the high-k integrand.
    """
    r = np.atleast_1d(np.asarray(r, dtype='f8'))
    dk = k[1] - k[0]
    integrand = k**2 * pk * np.exp(-(k * smooth)**2)
    out = np.empty(r.shape)
    for i, ri in enumerate(r):
        out[i] = np.sum(integrand * np.sinc(k * ri / np.pi)) * dk  # np.sinc(x/pi) = sin(x)/x = j0(x)
    return out / (2 * np.pi**2)


def xi_model_linear(s, z, bias, rsd=True, cosmo=None):
    """
    Simple linear-theory model for the redshift-space monopole xi_0(s) at redshift z:

        xi_0(s) = b^2 (1 + 2 beta/3 + beta^2/5) xi_lin(s),   beta = f / b      (Kaiser 1987)

    rsd=False returns the real-space b^2 xi_lin(s). Returns (xi, f).
    """
    k, pk, f = get_linear_pk(z, cosmo=cosmo)
    xi = xi_from_pk(s, k, pk)
    if rsd:
        beta = f / bias
        xi = xi * (1 + 2 * beta / 3 + beta**2 / 5)
    return bias**2 * xi, f


def xi_model_powerlaw(s, r0=5.0, gamma=1.7):
    """
    Power-law xi(s) = (s/r0)^-gamma (Hawkins et al. 2003 values r0~5 Mpc/h, gamma~1.7).
    Overestimates xi on large scales (>~ 30 Mpc/h), so IC will be biased high; prefer xi_model_linear.
    """
    s = np.asarray(s, dtype='f8')
    return (np.maximum(s, 1e-3) / r0)**(-gamma)


def load_random_positions(files, distance=None, nmax=400_000, zcol='Z', zrange=None, seed=42):
    """
    Read RA, DEC, Z from random catalogs and randomly downsample (uniformly over all files) to ~nmax objects.
    Random weights are taken as 1 (as in the LSS clustering pipeline for non-PIP randoms).

    Parameters
    ----------
    files : list of str, FITS random catalogs belonging to ONE region (e.g. all NGC randoms of a sample)
    distance : callable z -> comoving distance [Mpc/h]. Default: cosmoprimo DESI fiducial.
    zrange : optional (zmin, zmax) cut on zcol

    Returns
    -------
    positions : (3, N) array of (RA [deg], DEC [deg], distance [Mpc/h])
    z : (N,) redshifts
    """
    import fitsio
    if isinstance(files, (str, os.PathLike)):
        files = [files]
    if distance is None:
        from LSS.tabulated_cosmo import TabulatedDESI
        cosmo = TabulatedDESI()
        distance = cosmo.comoving_radial_distance
    rng = np.random.default_rng(seed)
    nrows = [fitsio.FITS(fn)[1].get_nrows() for fn in files]
    frac = min(1.0, nmax / float(sum(nrows)))
    ra, dec, z = [], [], []
    for fn, n in zip(files, nrows):
        rows = np.sort(rng.choice(n, size=max(1, int(round(frac * n))), replace=False))
        d = fitsio.read(fn, rows=rows, columns=['RA', 'DEC', zcol])
        if zrange is not None:
            d = d[(d[zcol] >= zrange[0]) & (d[zcol] < zrange[1])]
        ra.append(d['RA']); dec.append(d['DEC']); z.append(d[zcol])
    ra, dec, z = (np.concatenate(x).astype('f8') for x in (ra, dec, z))
    return np.array([ra, dec, np.asarray(distance(z), dtype='f8')]), z


def default_ic_s_edges(smax=300.0):
    """Separation edges [Mpc/h] for the 1D RR(s) counts used in the IC."""
    return np.concatenate([[0., 1., 2., 5., 10.], np.arange(15., smax + 1e-6, 5.)])


def compute_rr_s(positions, edges=None, nthreads=None, engine='corrfunc'):
    """
    Weighted (unit weight) auto pair counts RR(s) of one random sample with pycorr.

    Returns
    -------
    s : mean separation per bin; rr_frac : fraction of all pairs (normalized by the total pair weight) per bin; wnorm : total pair weight.
    The sum of rr_frac is the fraction of pairs closer than edges[-1] (pairs beyond are assumed to have xi_model~0).
    """
    from pycorr import TwoPointCounter
    if edges is None:
        edges = default_ic_s_edges()
    if nthreads is None:
        nthreads = int(os.environ.get('OMP_NUM_THREADS', os.cpu_count() or 1))
    rr = TwoPointCounter('s', edges=edges, positions1=positions, position_type='rdd', engine=engine,
                         nthreads=nthreads, dtype='f8', compute_sepsavg=True)
    s = np.array(rr.sepavg(), dtype='f8')
    bad = ~np.isfinite(s)
    s[bad] = 0.5 * (np.asarray(edges)[1:] + np.asarray(edges)[:-1])[bad]
    return s, rr.normalized_wcounts(), float(np.ravel(rr.wnorm)[0])


def compute_integral_constraint(random_files, bias, z_eff=None, xi_model=None, smax=300.0, nmax=400_000,
                                zrange=None, rsd=True, nthreads=None, distance=None, cosmo=None, seed=42, cache=None):
    """
    Integral constraint IC = sum_s RR(s) xi_model(s) / sum_s RR(s) for the geometry described by the randoms.

    Parameters
    ----------
    random_files : list of lists of str. One list per independently-counted region (e.g. [NGC files, SGC files]);
        pairs are only counted within a region, as in the clustering measurement, and regions are combined with
        their total pair weights. A flat list of str is treated as a single region.
    bias : linear bias b of the sample (amplitude of the model). Must be the absolute bias, not relative to a reference.
    z_eff : redshift of the model; default is the mean redshift of the randoms.
    xi_model : optional callable s -> xi(s) to override the linear model (e.g. lambda s: xi_model_powerlaw(s, 5.0, 1.8)).
    smax : max separation [Mpc/h] for the pair counts (pairs beyond contribute ~0).
    nmax : number of randoms per region after downsampling (pair counts cost ~ nmax^2 within smax).
    cache : optional .npz path. RR depends only on the geometry, so it is saved/reloaded to try several biases/models cheaply.

    Returns
    -------
    dict with 'ic', 'ic_regions', 'z_eff', 'bias', 'f', 's', 'rr_frac' (summed over regions), 'xi', 'frac_within_smax'.
    """
    if len(random_files) and isinstance(random_files[0], (str, os.PathLike)):
        random_files = [random_files]

    if cache is not None and os.path.exists(cache):
        c = np.load(cache)
        s, rr_regions, wnorms, z_eff_cache = c['s'], c['rr_regions'], c['wnorms'], float(c['z_eff'])
        z_eff = z_eff_cache if z_eff is None else z_eff
    else:
        edges = default_ic_s_edges(smax)
        rr_regions, wnorms, zs = [], [], []
        for files in random_files:
            pos, z = load_random_positions(files, distance=distance, nmax=nmax, zrange=zrange, seed=seed)
            s, rr_frac, wnorm = compute_rr_s(pos, edges, nthreads=nthreads)
            rr_regions.append(rr_frac); wnorms.append(wnorm); zs.append(z)
        rr_regions, wnorms = np.array(rr_regions), np.array(wnorms)
        zs = np.concatenate(zs)
        # Region s-bin averages can differ slightly; use the last region's (same bins, negligible difference)
        if z_eff is None:
            z_eff = float(np.mean(zs))
        if cache is not None:
            np.savez(cache, s=s, rr_regions=rr_regions, wnorms=wnorms, z_eff=float(np.mean(zs)))

    f = np.nan
    if xi_model is None:
        xi, f = xi_model_linear(s, z_eff, bias, rsd=rsd, cosmo=cosmo)
    else:
        xi = np.asarray(xi_model(s), dtype='f8')

    ic_regions = rr_regions @ xi  # each region's rr_frac is already normalized to the total pair weight
    weights = wnorms / np.sum(wnorms)
    return dict(ic=float(np.sum(weights * ic_regions)), ic_regions=ic_regions, z_eff=z_eff, bias=bias, f=f,
                s=s, rr_frac=weights @ rr_regions, xi=xi, frac_within_smax=float(weights @ rr_regions.sum(axis=1)))


def get_wp_ic_corrected(estimator, ic, return_cov=True):
    """
    wp(rp) from a pycorr (rp, pi) estimator, corrected for the integral constraint:
        wp_corr = wp_est + IC * sum(dpi)   (= 2 * pimax * IC for symmetric pi edges),
    with sum(dpi) the same pi range that mode='wp' integrates over. The covariance is unchanged.

    Returns rp, wp_corr (, cov).
    """
    pi_width = float(np.sum(np.diff(estimator.edges[1])))
    if return_cov:
        rp, wp, cov = estimator.get_corr(return_sep=True, return_cov=True, mode='wp')
        return rp, wp + ic * pi_width, cov
    rp, wp = estimator.get_corr(return_sep=True, return_cov=False, mode='wp')
    return rp, wp + ic * pi_width


def fit_linear_bias_to_wp(rp, wp, cov, z, pimax=40.0, rp_range=(5.0, 30.0), cosmo=None):
    """
    Closed-form linear bias from wp(rp) in rp_range using a real-space linear model
        wp_model(rp) = b^2 * 2 int_0^pimax xi_lin(sqrt(rp^2 + pi^2)) dpi,
    to provide the amplitude `bias` for compute_integral_constraint. Ignores RSD distortions of the truncated
    integral, so this is approximate. The IC depends on b^2, so use wp without IC correction for a first pass and iterate once.

    Returns best-fit bias and its 1-sigma error.
    """
    rp, wp, cov = np.asarray(rp), np.asarray(wp), np.atleast_2d(cov)
    sel = (rp >= rp_range[0]) & (rp <= rp_range[1])
    k, pk, _ = get_linear_pk(z, cosmo=cosmo)
    pi = np.linspace(0, pimax, 81)
    shape = np.empty(sel.sum())
    for i, r in enumerate(rp[sel]):
        shape[i] = 2 * _trapz(xi_from_pk(np.sqrt(r**2 + pi**2), k, pk), pi)
    inv = np.linalg.inv(cov[np.ix_(sel, sel)])
    a = shape @ inv @ shape
    A = (shape @ inv @ wp[sel]) / a
    return float(np.sqrt(A)), float(0.5 * np.sqrt(1 / a / A))





####################################################

#wp_corr(rp) = wp_est(rp) + IC * (pi range), where IC = sum RR(s) xi_model(s) / sum RR(s) from the survey randoms (Peacock & Nicholson 1991; Beutler+2011 eq. 8-9).


# Test 1: IC for one v0.3 subsample, using its own NGC/SGC randoms. RR is computed once; other biases/models just re-weight it.
import glob
m = filtered_results[2]['params']
def ran_files(base, tag, reg):
    return sorted(glob.glob(f'{base}/BGS_BRIGHT_CEN_{tag}_{reg}_*_clustering.ran.fits'))
tag = f"mag{m['mag_range']}_{m['sample_type']}_{m['third_property']}{m['third_property_range']}"
regions = [ran_files(clustering_base_dir, tag, 'NGC'), ran_files(clustering_base_dir, tag, 'SGC')]
assert all(len(r) > 0 for r in regions), f"No randoms found for {tag}"
print(tag, [len(r) for r in regions], 'random files')

ic_res = compute_integral_constraint(regions, bias=1.2, nmax=200_000, smax=300.0)
print(f"z_eff={ic_res['z_eff']:.3f}  f={ic_res['f']:.3f}  IC(b=1.2)={ic_res['ic']:.4g}  per region={ic_res['ic_regions']}")
print(f"fraction of pairs with s<smax: {ic_res['frac_within_smax']:.4f} (should be ~1 for a compact sample, otherwise raise smax)")

# Re-weight the same RR for other models (no pair counting)
for b in (0.8, 1.0, 1.5, 2.0):
    xi_b, _ = xi_model_linear(ic_res['s'], ic_res['z_eff'], b)
    print(f"b={b}: IC={np.sum(ic_res['rr_frac'] * xi_b):.4g}   (expect ~ b^2 scaling)")
xi_pl = xi_model_powerlaw(ic_res['s'])
print(f"power-law (r0=5, gamma=1.7) IC={np.sum(ic_res['rr_frac'] * xi_pl):.4g} (expected to overestimate)")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].semilogx(ic_res['s'], ic_res['rr_frac'] * ic_res['xi'] / ic_res['rr_frac'].sum())
ax[0].set_xlabel('s [Mpc/h]'); ax[0].set_ylabel('contribution to IC')
ax[1].loglog(ic_res['s'], ic_res['rr_frac'])
ax[1].set_xlabel('s [Mpc/h]'); ax[1].set_ylabel('RR(s) / total pairs')
plt.tight_layout()






# Test 2: apply the correction to the reference wp (5-30 Mpc/h) with a self-consistent bias.
# IC depends on b^2, so: fit b from uncorrected wp -> IC -> corrected wp -> refit b -> IC (a couple of iterations suffices).
ref_regions = [sorted(glob.glob(f'{reference_base_dir}/BGS_BRIGHT_CEN_{reg}_*_clustering.ran.fits')) for reg in ('NGC', 'SGC')]  # untagged BGS_BRIGHT_CEN randoms
assert all(len(r) > 0 for r in ref_regions), "Reference randoms not found; adjust the glob"

pi_width = float(np.sum(np.diff(ref_estimator.edges[1])))
print("total pi width integrated in mode='wp':", pi_width, "(expect 2*pimax)")

z_eff = ic_res['z_eff']  # first pass uses z_eff from Test 1
wp_c = wp_ref.copy()
for it in range(3):
    bias_c, bias_err = fit_linear_bias_to_wp(rp_ref, wp_c, cov_ref, z_eff, pimax=pi_width / 2, rp_range=(5, 30))
    r = compute_integral_constraint(ref_regions, bias=bias_c, nmax=200_000, zrange=(0.005, 0.5))
    z_eff = r['z_eff']
    rp_c, wp_c, cov_c = get_wp_ic_corrected(ref_estimator, r['ic'])
    print(f"iter {it}: b={bias_c:.3f}+-{bias_err:.3f}  z_eff={z_eff:.3f}  IC={r['ic']:.4g}  dwp={r['ic'] * pi_width:.3f} Mpc/h")

plt.figure(figsize=(8, 5))
plt.errorbar(rp_ref, wp_ref, yerr=np.sqrt(np.diag(cov_ref)), fmt='o', label='uncorrected')
plt.errorbar(rp_c, wp_c, yerr=np.sqrt(np.diag(cov_c)), fmt='s', label='IC-corrected')
plt.xscale('log'); plt.yscale('log')
plt.xlabel('$r_p$ [Mpc $h^{-1}$]'); plt.ylabel('$w_p(r_p)$ [Mpc $h^{-1}$]')
plt.legend()

print("fractional change per rp bin:", np.round(wp_c / wp_ref - 1, 3))
# Expectations: IC > 0 and a few 1e-3 to 1e-2; shift is constant in rp (largest fractionally at large rp);
# corrected wp >= uncorrected; bias iterations converge to within the quoted error.