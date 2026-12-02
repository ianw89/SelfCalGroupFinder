import numpy as np
import astropy.units as u
import matplotlib as plt
from astropy.cosmology import FlatLambdaCDM
import time
from enum import Enum
from scipy import special
import matplotlib.pyplot as plt
import math
import pandas as pd
import sys
import joblib
from scipy.special import erf
import os
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
import astropy.coordinates as coord
import pickle
from astropy.table import Table
from emcee.backends import Backend
from numpy.polynomial.polynomial import Polynomial
from astropy.cosmology import z_at_value
#from pykdtree.kdtree import KDTree # Way faster, but not pickleable
from scipy.spatial.kdtree import KDTree
from joblib import Parallel, delayed
from scipy.interpolate import interp1d

if './SelfCalGroupFinder/py/' not in sys.path:
    sys.path.append('./SelfCalGroupFinder/py/')
import k_correction as gamakc
import kcorr.k_corrections as desikc
import k_corr_new.k_corrections as desikc2
from dataloc import *

#sys.path.append("/Users/ianw89/Documents/GitHub/hodpy")
#from hodpy.cosmology import CosmologyMXXL
#from hodpy.k_correction import GAMA_KCorrection

################################
# BINS USED FOR VARIOUS PURPOSES
#
# For the bin count to be right, whether data falls above or below the lowest and highest bin matters
# For plotting, it's better to use midpoints of the bins (or for the edges, a reasonable made up value)
################################

def linlogmixspace(start, end, count, blend=0.5):
    """
    Create values intermediate betwen linear space and logspace, where blend chooses the fraction of logspace (1=fully logspace).
    """
    if blend < 0 or blend > 1:
        raise ValueError("Blend must be between 0 and 1")
    log_vals = np.geomspace(start, end, count)
    lin_vals = np.linspace(start, end, count)
    return lin_vals * (1 - blend) + log_vals * blend


NEIGHBOR_BINS = np.arange(1,11) # 1 to 10 neighbors, inclusive

POBS_BIN_COUNT = 15
POBS_BINS = np.linspace(0.01, 1.01, POBS_BIN_COUNT) # upper bound is higher than any data, lower bound is not

APP_MAG_BIN_COUNT = 12
APP_MAG_BINS = np.linspace(15.5, 20.176, APP_MAG_BIN_COUNT) # upper bound is higher than any data, lower bound is not

ANG_DIST_BIN_COUNT = 15
ANGULAR_BINS = np.append(linlogmixspace(5, 900, ANG_DIST_BIN_COUNT - 1, blend=0.95), 3600) # upper bound is higher than any data, lower bound is not
#ANGULAR_BINS = np.append(np.geomspace(3, 900, ANG_DIST_BIN_COUNT - 1), 3600) # upper bound is higher than any data, lower bound is not

Z_BIN_COUNT = 12
#Z_BINS = np.linspace(0.05, 0.5, Z_BIN_COUNT) # upper bound is higher than any data, lower bound is not
Z_BINS = linlogmixspace(0.04, 0.5, Z_BIN_COUNT, blend=0.2)

DELTA_Z_COUNT = 15
DELTA_Z_BINS = np.linspace(-0.1, 0.1, DELTA_Z_COUNT-1) # upper bound is higher than any data, lower bound is not
DELTA_Z_BINS = np.append(DELTA_Z_BINS, 0.5) # upper bound is higher than any data, lower bound is not

#Z_BINS = np.array([0.094, 0.135, 0.169, 0.199, 0.231, 0.261, 0.291, 0.331, 0.39, 1.0]) # equal gals per bin over 10 bins

Z_BINS_FOR_SIMPLE = np.array([0.08, 0.12, 0.16, 0.2, 0.24, 0.28, 0.36, 1.0]) 
Z_BINS_FOR_SIMPLE_MIDPOINTS = [0.04, 0.10, 0.14, 0.18, 0.22, 0.26, 0.33, 0.4]
#Z_BINS = Z_BINS_FOR_SIMPLE
#Z_BIN_COUNT = len(Z_BINS) 
#Z_BINS_MIDPOINTS = np.append([0.025], 0.5*(Z_BINS[1:] + Z_BINS[:-1]))

ABS_MAG_BIN_COUNT = 15
ABS_MAG_BINS = np.append(np.linspace(-22.5, -15, ABS_MAG_BIN_COUNT - 1), -5) # upper bound is higher than any data, lower bound is not
ABS_MAG_MIDPOINTS = np.append(np.append([-23], 0.5*(ABS_MAG_BINS[1:-1] + ABS_MAG_BINS[:-2])), -14.5)

QUIESCENT_BINS = np.array([0.0, 1.0]) 

L_gal_bins = np.logspace(6, 12.5, 41)
L_gal_labels = L_gal_bins[0:len(L_gal_bins)-1]
LogLgal_bins = np.log10(L_gal_bins)
LogLgal_labels = LogLgal_bins[0:len(LogLgal_bins)-1]

################################

DEGREES_ON_SPHERE = 41253

# See https://www.legacysurvey.org/dr9/bitmasks/
# https://github.com/legacysurvey/legacypipe/blob/master/py/legacypipe/bits.py
MASKBITS = dict(
    NPRIMARY   = 0x1,   # not PRIMARY
    BRIGHT     = 0x2,
    SATUR_G    = 0x4,
    SATUR_R    = 0x8,
    SATUR_Z    = 0x10,
    ALLMASK_G  = 0x20,
    ALLMASK_R  = 0x40,
    ALLMASK_Z  = 0x80,
    WISEM1     = 0x100, # WISE masked
    WISEM2     = 0x200,
    BAILOUT    = 0x400, # bailed out of processing
    MEDIUM     = 0x800, # medium-bright star                  NOTHING has this at this point anyway
    GALAXY     = 0x1000, # In the SGA large galaxy mask
    CLUSTER    = 0x2000, # Cluster catalog source
)

class SuppressPrint:
    def __enter__(self):
        self._original_stdout = sys.stdout
        sys.stdout = open(os.devnull, 'w')

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stdout = self._original_stdout

class Mode(Enum):
    ALL = 1 # include all galaxies
    FIBER_ASSIGNED_ONLY = 2 # include only galaxies that were assigned a fiber for FIBER_ASSIGNED_REALIZATION_BITSTRING
    NEAREST_NEIGHBOR = 3 # include all galaxies by assigned galaxies redshifts from their nearest neighbor
    FANCY = 4 
    SIMPLE = 5
    SIMPLE_v4 = 6
    SIMPLE_v5 = 7
    PHOTOZ_PLUS_v1 = 8
    PHOTOZ_PLUS_v2 = 9
    PHOTOZ_PLUS_v3 = 10
    PHOTOZ_PLUS_v4 = 11

    @classmethod
    def is_simple(cls, mode):
        if isinstance(mode, Mode):
            value = mode.value   
        value = mode
        return value == Mode.SIMPLE.value or value == Mode.SIMPLE_v4.value or value == Mode.SIMPLE_v5.value
    
    @classmethod
    def is_photoz_plus(cls, mode):
        if isinstance(mode, Mode):
            value = mode.value   
        value = mode
        return value == Mode.PHOTOZ_PLUS_v1.value or value == Mode.PHOTOZ_PLUS_v2.value or value == Mode.PHOTOZ_PLUS_v3.value or value == Mode.PHOTOZ_PLUS_v4.value
        
    @classmethod
    def is_all(cls, mode):
        if isinstance(mode, Mode):
            value = mode.value   
        value = mode
        return value == Mode.ALL.value

    @classmethod
    def is_fiber_assigned_only(cls, mode):
        if isinstance(mode, Mode):
            value = mode.value   
        value = mode
        return value == Mode.FIBER_ASSIGNED_ONLY.value

def mode_to_str(mode: Mode):
    if mode.value == Mode.ALL.value:
        return "All"
    elif mode.value == Mode.FIBER_ASSIGNED_ONLY.value:
        return "Observed"
    elif mode.value == Mode.NEAREST_NEIGHBOR.value:
        return "NN"
    elif mode.value == Mode.FANCY.value:
        return "Fancy"
    elif mode.value == Mode.SIMPLE.value:
        return "Simple v2"
    elif mode.value == Mode.SIMPLE_v4.value:
        return "Simple v4"
    elif mode.value == Mode.SIMPLE_v5.value:
        return "Simple v5"
    elif mode.value == Mode.PHOTOZ_PLUS_v1.value:
        return "PZP v1"
    elif mode.value == Mode.PHOTOZ_PLUS_v2.value:
        return "PZP v2"
    elif mode.value == Mode.PHOTOZ_PLUS_v3.value:
        return "PZP v3"
    else:
        return "Unknown"
    

class AssignedRedshiftFlag(Enum):
    PHOTO_Z = -3 # photo-z from legacy catalog; see paper
    PSEUDO_RANDOM = -2 # pseudo-randomly assigned redshift using our methods; see paper
    SDSS_SPEC = -1 # spectroscopic redshfit taken from SDSS
    DESI_SPEC = 0 # spectroscopic redshift from DESI
    NEIGHBOR_ONE = 1 # redshift assigned from nearest neighbor
    NEIGHBOR_TWO = 2 # redshift assigned from second nearest neighbor
    NEIGHBOR_THREE = 3
    NEIGHBOR_FOUR = 4
    NEIGHBOR_FIVE = 5
    NEIGHBOR_SIX = 6
    NEIGHBOR_SEVEN = 7
    NEIGHBOR_EIGHT = 8
    NEIGHBOR_NINE = 9
    NEIGHBOR_TEN = 10
    NEIGHBOR_ELEVEN = 11
    NEIGHBOR_TWELVE = 12
    NEIGHBOR_THIRTEEN = 13
    NEIGHBOR_FOURTEEN = 14
    NEIGHBOR_FIFTEEN = 15

def spectroscopic_complete_percent(flags: np.ndarray):
    return np.logical_or(flags == AssignedRedshiftFlag.SDSS_SPEC.value, flags == AssignedRedshiftFlag.DESI_SPEC.value).sum() / len(flags)

def pseudo_random_redshift_used(flags: np.ndarray):
    return (flags == AssignedRedshiftFlag.PSEUDO_RANDOM.value).sum() / len(flags)

# Common PLT helpers
prop_cycle = plt.rcParams['axes.prop_cycle']
colors = prop_cycle.by_key()['color']
def get_color(i):
    co = colors[i%len(colors)]
    return co

def mode_to_color(mode: Mode):
    if mode == Mode.ALL:
        return get_color(0)
    elif mode == Mode.FIBER_ASSIGNED_ONLY:
        return get_color(1)
    elif mode == Mode.NEAREST_NEIGHBOR:
        return get_color(2)
    elif mode == Mode.FANCY:
        return get_color(3)
    elif mode == Mode.SIMPLE:
        return get_color(6)
    elif mode == Mode.SIMPLE_v4:
        return 'k'

# using _h one makes distances Mpc / h instead
_cosmo_h_old = FlatLambdaCDM(H0=100, Om0=0.25, Ob0=0.045, Tcmb0=2.725, Neff=3.04) 
_cosmo_h = FlatLambdaCDM(H0=100, Om0=0.315192, Ob0=0.045, Tcmb0=2.725, Neff=3.04) 
_cosmo_h_m30 = FlatLambdaCDM(H0=100, Om0=0.30, Ob0=0.045, Tcmb0=2.725, Neff=3.04) 
_cosmo_mxxl = FlatLambdaCDM(H0=73, Om0=0.25, Ob0=0.045, Tcmb0=2.725, Neff=3.04) 

def get_cosmology() -> FlatLambdaCDM:
    return _cosmo_h 

def get_vir_radius_mine(halo_mass):
    """Gets virial radius given halo masses (in solMass/h) in kpc/h."""
    _rho_m = (get_cosmology().critical_density(0) * get_cosmology().Om(0))

    return np.power(((3/(4*math.pi)) * halo_mass / (200*_rho_m)), 1/3).to(u.kpc).value

SIM_Z_THRESH = 0.005
def close_enough(target_z, z_arr, threshold=SIM_Z_THRESH):
    """
    Determine if elements in an array are within a specified threshold of a target value.

    Parameters:
    target_z (float): The target value to compare against.
    z_arr (numpy.ndarray): Array of values to compare to the target value.
    threshold (float, optional): The threshold within which values are considered "close enough". Defaults to SIM_Z_THRESH.

    Returns:
    numpy.ndarray: A boolean array where True indicates the corresponding element in z_arr is within the threshold of target_z.
    """
    return np.abs(z_arr - target_z) < threshold

def rounded_tophat_score(target_z, z_arr):
    """
    Compares two arrays of redshifts and returns a smooth transition from 1.0 to 0.0 around a 0.005 difference.
    This is used by the nnanalysis object to evaluat the similar-z fraction that goes into the bins.

    Parameters:
    target_z (float): The target redshift value.
    z_arr (numpy.ndarray): An array of redshift values to compare against the target.

    Returns:
    numpy.ndarray: An array of values smoothly transitioning from 1.0 to 0.0 based on the difference between target_z and z_arr.
    """
    TUNABLE=6
    TURNING=0.0023
    return np.round(1.0 - erf((np.abs(z_arr-target_z) / (np.pi * TURNING))**TUNABLE), 3)

def powerlaw_score_1(target_z, z_arr):
    """
    Compares two arrays of redshifts. Instead of binary close enough evaluations like close_enough,
    this will give a 1.0 for close enough values and smoothly go to 0.0 for definintely far away targets.
    """
    #G_POW = 3
    #SIGMA = 0.0039 
    # try a gaussian instead, normalized so the peak is 1.0
    #gauss = np.exp(-((np.abs(z_arr-target_z) / SIGMA)**G_POW))

    # try a negative power law to get fatter tails
    POW = 3
    FAT = 0.023 #0.0039 # 0.0023
    power =  1.0 / (1 + (np.abs(z_arr-target_z) / FAT)**POW)

    return power

def soft_clip_floor(x, floor, base=math.e):
    valid = np.isfinite(x)
    results = np.nan * np.ones_like(x)
    results[valid] = floor + np.log(1 + np.power(base, x[valid] - floor)) / np.log(base)
    if not np.isfinite(results[valid]).all():
        print("WARNING: soft_clip_floor produced non-finite values")
    return results

def invert_soft_clip_floor(y, floor, base=math.e):
    valid = np.isfinite(y)
    results = np.nan * np.ones_like(y)
    results[valid] = floor + np.log(np.power(base, y[valid] - floor) - 1) / np.log(base)
    if not np.isfinite(results[valid]).all():
        print("WARNING: invert_soft_clip_floor produced non-finite values")
    return results

def powerlaw_score_2(target_z, z_arr):
    POW = 3
    FAT = 0.01 
    power =  1.0 / (1 + (np.abs(z_arr-target_z) / FAT)**POW)

    return power

def lorentzian(x, amp, mean, gamma, exp):
    return amp * gamma**2 / (np.power(np.abs(x - mean), exp) + gamma**2)

def zdelta_spectrum(target_z, z_arr):
    # From fitting the distribution of zphot vs zspec
    # amp=22.902018525656057, mean=8.151405674056218e-05, gamma=0.009227129158691942, exp=2.2857148452956757
    return lorentzian(np.abs(z_arr - target_z), 1.0, 8.151405674056218e-05, 0.009227129158691942, 2.2857148452956757)

def photoz_plus_metric_1(z_guessed: np.ndarray[float], z_truth: np.ndarray[float], guess_type: np.ndarray[int]):
    assert guess_type.shape == z_guessed.shape
    assert guess_type.shape == z_truth.shape
    score = powerlaw_score_1(z_guessed, z_truth)

    # pseudorandom guesses help preserve luminosity func so give them a little credit
    score = score + np.where(guess_type == AssignedRedshiftFlag.PSEUDO_RANDOM.value, 0.3, 0.0) 
    score = score + np.where(guess_type == AssignedRedshiftFlag.PHOTO_Z.value, 0.3, 0.0) 

    # in case pseduo-random guesses were spot on it can be > 1.0, so cap the score at 1.0
    score = np.where(score > 1.0, 1.0, score)
    
    # The mean of them all is a sufficient statistic
    return - np.mean(score)

def photoz_plus_metric_2(z_guessed: np.ndarray[float], z_truth: np.ndarray[float], guess_type: np.ndarray[int]):
    assert guess_type.shape == z_guessed.shape
    assert guess_type.shape == z_truth.shape
    score = powerlaw_score_1(z_guessed, z_truth)

    # pseudorandom guesses help preserve luminosity func so give them a little credit
    score = score + np.where(guess_type == AssignedRedshiftFlag.PSEUDO_RANDOM.value, 0.4, 0.0) 
    score = score + np.where(guess_type == AssignedRedshiftFlag.PHOTO_Z.value, 0.4, 0.0) 

    # in case pseduo-random guesses were spot on it can be > 1.0, so cap the score at 1.0
    score = np.where(score > 1.0, 1.0, score)
    
    # The mean of them all is a sufficient statistic
    return - np.mean(score)

def photoz_plus_metric_3(z_guessed: np.ndarray[float], z_truth: np.ndarray[float], guess_type: np.ndarray[int]):
    assert guess_type.shape == z_guessed.shape
    assert guess_type.shape == z_truth.shape
    score = powerlaw_score_1(z_guessed, z_truth)

    # pseudorandom guesses help preserve luminosity func so give them a little credit
    score = score + np.where(guess_type == AssignedRedshiftFlag.PSEUDO_RANDOM.value, 0.4, 0.0) 
    score = score + np.where(guess_type == AssignedRedshiftFlag.PHOTO_Z.value, 0.1, 0.0) 

    # in case pseduo-random guesses were spot on it can be > 1.0, so cap the score at 1.0
    score = np.where(score > 1.0, 1.0, score)
    
    # The mean of them all is a sufficient statistic
    return - np.mean(score)

def photoz_plus_metric_4(z_guessed: np.ndarray[float], z_truth: np.ndarray[float], guess_type: np.ndarray[int]):
    assert guess_type.shape == z_guessed.shape
    assert guess_type.shape == z_truth.shape
    score = powerlaw_score_2(z_guessed, z_truth)

    # pseudorandom guesses help preserve luminosity func so give them a little credit
    score = score + np.where(guess_type == AssignedRedshiftFlag.PSEUDO_RANDOM.value, 0.2, 0.0) 

    # in case pseduo-random guesses were spot on it can be > 1.0, so cap the score at 1.0
    score = np.where(score > 1.0, 1.0, score)
    
    # The mean of them all is a sufficient statistic
    return - np.mean(score)




###################################################################
# Common Astronomy Conversions
###################################################################


def get_app_mag(flux):
    """This converts nanomaggies into magnitudes"""
    flux = np.atleast_1d(flux)
    return 22.5 - 2.5*np.log10(flux.clip(1e-16))

    #g = 22.5 - 2.5*np.log10(gflux.clip(1e-16))
    #r = 22.5 - 2.5*np.log10(rflux.clip(1e-16))
    #z = 22.5 - 2.5*np.log10(zflux.clip(1e-16))
    #w1 = 22.5 - 2.5*np.log10(w1flux.clip(1e-16))
    #rfib = 22.5 - 2.5*np.log10(rfiberflux.clip(1e-16))

def get_physical_angular_diameter_distance(arcsec, z):
    """
    Converts an angular separation in arcseconds at redshift z to a physical transverse distance in kpc/h.
    """
    assert len(arcsec) == len(z)
    cosmo = get_cosmology()

    z_clip = np.clip(z, 0.001, 5.0) # clip to avoid errors; we won't use galaxies less than this anyway

    if len(arcsec) > 3000:
        z_grid = np.linspace(0.0, np.max(z_clip[~np.isnan(z_clip)]), 1000)
        d_grid = cosmo.angular_diameter_distance(z_grid).value

        d_interp = interp1d(z_grid, d_grid, kind='cubic')
        ang_diam_dist = d_interp(z_clip) # in Mpc / h
    else:
        ang_diam_dist = cosmo.angular_diameter_distance(z_clip).value # in Mpc / h

    # Convert arcsec to radians: 1 arcsec = (1/3600)*(pi/180) radians
    radians = arcsec * (np.pi / 180) / 3600.0
    physical_dist = ang_diam_dist * radians # in Mpc / h
    return physical_dist * 1000 # convert to kpc / h

def z_to_ldist(zs):
    """
    Gets the luminosity distance of the provided redshifts in Mpc.
    """
    ld_cache = LuminosityDistanceCache()
    return ld_cache.luminosity_distance(zs)
    
def distmod(zs):
    ld_cache = LuminosityDistanceCache()
    return 5 * (np.log10(ld_cache.luminosity_distance(zs) * 1E6) - 1)

def bgs_mag_to_sdsslike_mag(mag, band='r', quiescent=None):
    """
    Converts BGS magnitudes to SDSS-like magnitudes using an emperical relation found from galaxies
    observed in both surveys. Assumes the BGS mag is already k-corrected to z=0.1 using the fastspecfit method.
    """
    if band == 'r':
        if quiescent is None: # combined
            A = -7.6893297
            B = -0.86497407
            C = -0.02406113
            correction = np.where(mag > -17.3, 0.07, Polynomial([A, B, C]).__call__(mag))
            correction = np.where(mag < -23.5, -0.65, correction)
        elif quiescent: 
            A = -7.33729968
            B = -0.83270056
            C = -0.02333421
            correction = np.where(mag > -17.3, 0.1, Polynomial([A, B, C]).__call__(mag))
            correction = np.where(mag < -23.5, -0.65, correction)
        else: # star-forming 
            A = -7.16193192
            B = -0.8029468
            C = -0.02226212
            correction = np.where(mag > -17.3, 0.07, Polynomial([A, B, C]).__call__(mag))
            correction = np.where(mag < -23.5, -0.65, correction)

        return mag - correction
    else:
        raise NotImplementedError(f"Band {band} not implemented")


def sdss_mag_to_bgslike_mag(mag, band='r', quiescent=None):
    if isinstance(mag, list):
        mag = np.array(mag)
    if band == 'r':
        if quiescent is None: # combined
            A = -6.54914288
            B = -0.73979052
            C = -0.02069428
            correction = np.where(mag > -17.3, 0.07, Polynomial([A, B, C]).__call__(mag))
            correction = np.where(mag < -23.5, -0.65, correction)
        elif quiescent:
            A = -4.37179458
            B = -0.5302441
            C = -0.01569134
            correction = np.where(mag > -17.3, 0.1, Polynomial([A, B, C]).__call__(mag))
            correction = np.where(mag < -23.5, -0.65, correction)
        else: # star-forming [-9.38760491 -1.02347078 -0.02771708]
            A = -9.38760491
            B = -1.02347078
            C = -0.02771708
            correction = np.where(mag > -17.3, 0.05, Polynomial([A, B, C]).__call__(mag))
            correction = np.where(mag < -23.5, -0.65, correction)
        return mag + correction
    else:
        raise NotImplementedError(f"Band {band} not implemented")
    
    #return mag - (bgs_mag_to_sdsslike_mag(mag, band=band) - mag) # gives mag + correction

def bgs_mag_to_sdsslike_mag_OLD(mag, band='r'):
    """
    Converts BGS magnitudes to SDSS-like magnitudes using an emperical relation found from galaxies
    observed in both surveys. Assumes the BGS mag is already k-corrected to z=0.1 WITH THE OLD GAMA K-CORRECTION.
    """
    if band == 'r':
        # [-5.09354483 -0.64446931 -0.01922993]
        # Fit in post_plots, see ## BGS and SDSS Target Overlap Analysis
        A = -5.09354483
        B = -0.64446931
        C = -0.01922993
        correction = np.where(mag > -17.0, 0.3, Polynomial([A, B, C]).__call__(mag))
        correction = np.where(mag < -23.75, -0.65, correction)
        return mag + correction
    else:
        raise NotImplementedError(f"Band {band} not implemented")

def app_mag_to_abs_mag(app_mag, zs):
    """
    Converts apparent mags to absolute mags using h=1 cosmology and provided observed redshifts.
    """
    return app_mag - distmod(zs)

def app_mag_to_abs_mag_k(app_mag, z_obs, gmr, band='r'):
    """
    Converts apparent mags to absolute mags using MXXL cosmology and provided observed redshifts,
    with GAMA k-corrections.
    """
    return k_correct_gama(app_mag_to_abs_mag(app_mag, z_obs), z_obs, gmr, band=band)

def k_correct_gama(abs_mag, z_obs, gmr, band='r'):
    corrector = gamakc.GAMA_KCorrection(band=band)
    return abs_mag - corrector.k(z_obs, gmr)

def k_correct_bgs(abs_mag, z_obs, gmr, photsys, band='r'):
    correctorS  = desikc.DESI_KCorrection(band=band, file='jmext', photsys='S')
    correctorN  = desikc.DESI_KCorrection(band=band, file='jmext', photsys='N')
    kS = correctorS.k(z_obs, gmr)
    kN = correctorN.k(z_obs, gmr)
    return abs_mag - np.where(photsys=='S', kS, kN)

def k_correct_bgs_v2(abs_mag, z_obs, gmr, photsys, band='r'):
    corrector  = desikc2.DESI_KCorrection(band=band, file='jmext', photsys='S')
    return abs_mag - corrector.k(z_obs, gmr)

def k_correct_fromlookup(abs_mag_r, abs_mag_g, z_obs):
    lookup = kcorrlookup()
    k_r, k_g = lookup.query(abs_mag_g - abs_mag_r, z_obs, abs_mag_r)
    return abs_mag_r - k_r, abs_mag_g - k_g

SOLAR_L_R_BAND = 4.65
def abs_mag_r_to_log_solar_L(arr):
    return (SOLAR_L_R_BAND - arr) / 2.5

def abs_mag_r_to_solar_L(arr):
    return 10 ** ((SOLAR_L_R_BAND - arr) / 2.5)

def log_solar_L_to_abs_mag_r(arr):
    return SOLAR_L_R_BAND - 2.5 * arr

class LuminosityDistanceCache:
    """
    A singleton class that manages a persisted, interpolated lookup table for
    luminosity distances to accelerate calculations.

    On first instantiation, it generates a lookup table for z -> luminosity_distance
    and its inverse, saves it to a file, and uses fast numpy interpolation for
    all subsequent requests. All subsequent instantiations will return the
    same cached object.

    Args (used only on first creation):
        z_max (float): Maximum redshift for the lookup table.
        num_points (int): Number of points in the lookup table.
    """
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            # Create the new instance
            cls._instance = super(LuminosityDistanceCache, cls).__new__(cls)
            instance = cls._instance

            # --- Initialization logic (runs only once) ---
            instance.cosmology = get_cosmology()
            instance.z_max = 0.51
            instance.num_points = 200000
            instance.cache_file = LUM_DIST_CACHE

            instance.z_table = None
            instance.dist_table = None

            if instance._cache_exists():
                instance._load_cache()
            else:
                instance._generate_cache()
        
        return cls._instance


    def _cache_exists(self):
        """Check if the cache file exists and is valid."""
        return os.path.exists(self.cache_file)

    def _generate_cache(self):
        """Generate the luminosity distance table and save it to a file."""
        print(f"Generating new luminosity distance cache at {self.cache_file}...")
        # Create a high-resolution redshift grid
        self.z_table = np.linspace(0, self.z_max, self.num_points)
        
        # Calculate luminosity distance for each point (this is the slow part)
        self.dist_table = self.cosmology.luminosity_distance(self.z_table).to(u.Mpc).value
        
        # Save to a compressed numpy file for persistence
        np.savez_compressed(self.cache_file, z=self.z_table, dist=self.dist_table)
        print("Cache generation complete.")

    def _load_cache(self):
        """Load the lookup table from the cache file."""
        # print(f"Loading luminosity distance cache from {self.cache_file}")
        with np.load(self.cache_file) as data:
            self.z_table = data['z']
            self.dist_table = data['dist']

        # Ensure it has the expected shape and values
        if self.z_table.shape[0] != self.num_points or self.dist_table.shape[0] != self.num_points:
            print("Cache file has unexpected shape. Regenerating cache.")
            self._generate_cache()  

    def luminosity_distance(self, z):
        """
        Get luminosity distances for given redshifts using fast interpolation.

        Args:
            z (float or np.ndarray): Redshift(s).

        Returns:
            np.ndarray: Luminosity distance(s) in Mpc.
        """
        return np.interp(z, self.z_table, self.dist_table)

    def z_at_value(self, dist):
        """
        Get redshifts for given luminosity distances using inverse interpolation.

        Args:
            dist (float or np.ndarray): Luminosity distance(s) in Mpc.

        Returns:
            np.ndarray: Redshift(s).
        """
        return np.interp(dist, self.dist_table, self.z_table)


def get_max_observable_z(abs_mags, fluxlimit):
    # Use distance modulus
    d_l = (10 ** ((fluxlimit - abs_mags + 5) / 5)) / 1e6 # luminosity distance in Mpc
    #return z_at_value(_cosmo_h.luminosity_distance, d_l*u.Mpc) # TODO what cosmology to use?
    ld_cache = LuminosityDistanceCache()
    return ld_cache.z_at_value(d_l)

def get_max_observable_z_m30(abs_mags, fluxlimit):
    d_l = (10 ** ((fluxlimit - abs_mags + 5) / 5)) / 1e6 # luminosity distance in Mpc
    return z_at_value(_cosmo_h_m30.luminosity_distance, d_l*u.Mpc).value # TODO what cosmology to use?

def get_max_observable_z_mxxlcosmo(abs_mags, fluxlimit):
    d_l = (10 ** ((fluxlimit - abs_mags + 5) / 5)) / 1e6 # luminosity distance in Mpc
    return z_at_value(_cosmo_mxxl.luminosity_distance, d_l*u.Mpc).value # TODO what cosmology to use?

def get_volume_at_z(z, frac_area):
    """
    Calculate the comoving volume out to redshift z.
    """
    ld_cache = LuminosityDistanceCache()
    return (4/3*np.pi) * ld_cache.luminosity_distance(z)**3 / (1 + z)**3 * frac_area

def get_max_observable_volume(abs_mags, z_min, z_max_survey, fluxlimit, frac_area):
    """
    Calculate the Vmax (max volume at which the galaxy could be seen) in comoving coords.
    This is the volume between z_min and min(z_max_survey, z_max_galaxy).
    """
    # 1. Find the maximum redshift at which a galaxy of this absolute magnitude is visible
    z_max_galaxy = get_max_observable_z(abs_mags, fluxlimit)

    # 2. The effective z_max is the smaller of the survey's z limit and the galaxy's visibility limit
    effective_z_max = np.minimum(z_max_survey, z_max_galaxy)
    
    assert np.all(effective_z_max > z_min)

    # 3. Calculate comoving volume out to z_min and effective_z_max
    vol_max = get_volume_at_z(effective_z_max, frac_area)
    vol_min = get_volume_at_z(z_min, frac_area) * 0.9 # Don't want anything with crazy vmax if at the edge

    # 4. The observable volume is the difference
    v_max = vol_max - vol_min
    
    assert np.all(v_max >= 1), "Vmax calculation looks way too small!"
    return v_max



##########################
# Aggregation Helpers
##########################
from collections.abc import Iterable

def count_vmax_weighted(series):
    if isinstance(series, Iterable) and len(series) == 0:
        return np.nan
    else:
        return np.sum(1 / series['VMAX'])
    
def count_unweighted(series):
    if isinstance(series, Iterable) and len(series) == 0:
        return np.nan
    else:
        return len(series)

def fsat_truth_vmax_weighted(series):
    if len(series) == 0:
        return np.nan
    else:
        return np.average(series['IS_SAT_T'], weights=1/series['VMAX'])
    
def fsat_vmax_weighted(series):
    if len(series) <= 99:
        return np.nan
    else:
        return np.average(series['IS_SAT'], weights=1/series['VMAX'])
        return np.average(series['IS_SAT'])

def Mhalo_vmax_weighted(series):
    if len(series) == 0:
        return np.nan
    else:
        return np.average(series['M_HALO'], weights=1/series['VMAX'])
    
def Mhalo_std_vmax_weighted(series):
    if len(series) == 0:
        return np.nan
    else:
        totweight = np.sum(1/series['VMAX'])
        mu = np.log10(Mhalo_vmax_weighted(series))
        values = np.log10(series['M_HALO'])
        return np.sqrt(np.sum((values - mu)**2 * 1/series['VMAX']) / totweight)
    
def Lgal_vmax_weighted(series):
    if len(series) <= 99:
        return np.nan
    else:
        return np.average(series['L_GAL'], weights=1/series['VMAX'])

def LogLgal_vmax_weighted(series):
    if len(series) <= 99:
        return np.nan
    else:
        return np.log10(np.average(series['L_GAL'], weights=1/series['VMAX']))

def LogLgal_sdsslike_vmax_weighted(series):
    if len(series) <= 99:
        return np.nan
    else:
        return np.log10(np.average(series['SDSSLIKE_LGAL'], weights=1/series['VMAX']))


def LogLgal_lognormal_scatter_unweighted(series):
    if len(series) <= 1:
        return np.nan
    else:
        mu = LogLgal_vmax_weighted(series)
        values = np.log10(series['L_GAL'])
        return np.sqrt(np.mean((values - mu)**2))

def LogLgal_lognormal_scatter_vmax_weighted(series):
    if len(series) <= 99:
        return np.nan
    else:
        totweight = np.sum(1/series['VMAX'])
        mu = LogLgal_vmax_weighted(series)
        values = np.log10(series['L_GAL'])
        return np.sqrt(np.sum((values - mu)**2 * 1/series['VMAX']) / totweight)

def mstar_vmax_weighted(series):
    if len(series) <= 99:
        return np.nan
    return np.average(np.power(10, series['LOGMSTAR']), weights=1/series['VMAX'])

def LogMstar_lognormal_scatter_vmax_weighted(series, cut=99):
    if len(series) <= cut:
        return np.nan
    else:
        totweight = np.sum(1/series['VMAX'])
        mu = np.log10(mstar_vmax_weighted(series))
        values = series['LOGMSTAR']
        return np.sqrt(np.sum((values - mu)**2 * 1/series['VMAX']) / totweight)

def qf_vmax_weighted(series):
    if len(series) <= 99:
        return np.nan
    else:
        return np.average(series['QUIESCENT'], weights=1/series['VMAX'])

def qf_vmax_weighted_lowcut(series):
    if len(series) <= 49:
        return np.nan
    else:
        return np.average(series['QUIESCENT'], weights=1/series['VMAX'])

def qf_Dn4000MODEL_smart_eq_vmax_weighted(series):
    if len(series) <= 99:
        return np.nan
    else:
        return np.average(is_quiescent_BGS_dn4000(series['LOGLGAL'], series['DN4000_MODEL'], series['G_R']), weights=1/series['VMAX'])

def qf_Dn4000_smart_eq_vmax_weighted(series):
    if len(series) <= 99:
        return np.nan
    else:
        return np.average(is_quiescent_BGS_dn4000(series['LOGLGAL'], series['DN4000'], series.G_R), weights=1/series['VMAX'])

def qf_BGS_gmr_vmax_weighted(series):
    if len(series) <= 49:
        return np.nan
    else:
        return np.average(is_quiescent_BGS_gmr(series['LOGLGAL'], series['G_R']), weights=1/series['VMAX'])
    
def nsat_vmax_weighted(series):
    if len(series) == 0:
        return np.nan
    else:
        print(series['N_SAT'])
        return np.average(series['N_SAT'], weights=1/series['VMAX'])





##########################
# Lookup tables
##########################

def build_app_mag_to_z_map(app_mag, z_obs):
    _NBINS = 100
    _MIN_GALAXIES_PER_BIN = 100
    app_mag_bins = np.linspace(min(app_mag), max(app_mag), _NBINS)
    #app_mag_bins = np.quantile(app_mag, np.linspace(0, 1, _NBINS + 1)) 

    app_mag_indices = np.digitize(app_mag, app_mag_bins)

    the_map = {}
    for bin_i in range(1,len(app_mag_bins)+1):
        this_bin_redshifts = z_obs[app_mag_indices == bin_i]
        the_map[bin_i] = this_bin_redshifts

    # for app mags smaller than the smallest we have, use the z distribution of the one right above it
    if 0 in the_map:
        print("UNEXPECTED")
    the_map[0] = the_map[1]
    assert len(app_mag_bins) == (len(the_map)-1)

    to_check = list(the_map.keys())
    for k in to_check:
        if len(the_map[k]) < _MIN_GALAXIES_PER_BIN and k < len(the_map)-1:
            #print(f"App Mag Bin {k} has too few galaxies. Adding in galaxies from the next bin to this one.")
            the_map[k] = np.concatenate((the_map[k], the_map[k+1]))
            to_check.append(k) # recheck it to see if it's still too small

    assert len(app_mag_bins) == (len(the_map)-1)
    #print(f"App Mag Building Complete: {the_map}")

    return app_mag_bins, the_map

def build_app_mag_to_z_map_2(app_mag, z_obs):
    nbins = len(app_mag) // 30000
    app_mag_bins = np.quantile(np.array(app_mag), np.linspace(0, 1, nbins + 1)) 
    app_mag_bins_low = np.linspace(min(app_mag), app_mag_bins[3], 30)
    app_mag_bins = np.concatenate((app_mag_bins_low, app_mag_bins[4:]))

    app_mag_indices = np.digitize(app_mag, app_mag_bins)

    the_map = {}
    for bin_i in range(1,len(app_mag_bins)+1):
        this_bin_redshifts = z_obs[app_mag_indices == bin_i]
        the_map[bin_i] = this_bin_redshifts

    # for app mags smaller than the smallest we have, use the z distribution of the one right above it
    if 0 in the_map:
        print("UNEXPECTED")
    the_map[0] = the_map[1]
    assert len(app_mag_bins) == (len(the_map)-1)

    return app_mag_bins, the_map

def build_app_mag_to_z_map_3(app_mag, z_phot, z_obs):
    nbins = len(app_mag) // 250000
    _MIN_GALAXIES_PER_BIN = 100
    app_mag_bins = np.quantile(np.array(app_mag), np.linspace(0, 1, nbins + 1)) 
    app_mag_bins_low = np.linspace(min(app_mag), app_mag_bins[3], 12)
    app_mag_bins = np.concatenate((app_mag_bins_low, app_mag_bins[4:]))

    z_phot_bins = np.linspace(0.0, 0.6, 21)

    app_mag_indices = np.digitize(app_mag, app_mag_bins)
    z_phot_indices = np.digitize(z_phot, z_phot_bins)

    the_map = {}
    for app_bin in range(1, len(app_mag_bins) + 1):
        for z_bin in range(1, len(z_phot_bins) + 1):
            bin_key = (app_bin, z_bin)
            this_bin_redshifts = z_obs[(app_mag_indices == app_bin) & (z_phot_indices == z_bin)]
            the_map[bin_key] = this_bin_redshifts

    fixing = True
    bin_jump = 1
    while(fixing):
        print(f"Padding with bin_jump {bin_jump}")  
        fixing = False
        for bin_key in list(the_map.keys()):
            app_bin, z_bin = bin_key
            if len(the_map[bin_key]) < _MIN_GALAXIES_PER_BIN and app_bin+bin_jump < len(app_mag_bins):
                the_map[bin_key] = np.concatenate((the_map[bin_key], the_map[(app_bin+bin_jump, z_bin)]))
                fixing = True
            elif len(the_map[bin_key]) < _MIN_GALAXIES_PER_BIN and app_bin-bin_jump > 0:
                print("edge case")
                the_map[bin_key] = np.concatenate((the_map[bin_key], the_map[(app_bin-bin_jump, z_bin)]))
        bin_jump += 1

    # Add values for edge in case we see anything to left of bins
    for z_bin in range(1, len(z_phot_bins) + 1):
        the_map[0, z_bin] = the_map[1, z_bin]
    for app_bin in range(1, len(app_mag_bins) + 1):
        the_map[app_bin, 0] = the_map[app_bin, 1]

    return app_mag_bins, z_phot_bins, the_map


def build_app_mag_to_z_map_4(app_mag, z_phot, z_obs):
    nbins = len(app_mag) // 250000
    _MIN_GALAXIES_PER_BIN = 50
    app_mag_bins = np.quantile(np.array(app_mag), np.linspace(0, 1, nbins + 1)) 
    app_mag_bins_low = np.linspace(min(app_mag), app_mag_bins[3], 12)
    app_mag_bins = np.concatenate((app_mag_bins_low, app_mag_bins[4:]))

    z_phot_bins = np.linspace(0.0, 0.6, 21)

    app_mag_indices = np.digitize(app_mag, app_mag_bins)
    z_phot_indices = np.digitize(z_phot, z_phot_bins)

    the_map = {}
    for app_bin in range(1, len(app_mag_bins) + 1):
        for z_bin in range(1, len(z_phot_bins) + 1):
            bin_key = (app_bin, z_bin)
            this_bin_redshifts = z_obs[(app_mag_indices == app_bin) & (z_phot_indices == z_bin)]
            the_map[bin_key] = this_bin_redshifts

    # Remove keys that lead tp < min
    to_remove = []
    for bin_key in list(the_map.keys()):
        if len(the_map[bin_key]) < _MIN_GALAXIES_PER_BIN:
            to_remove.append(bin_key)
    for key in to_remove:
        del the_map[key]

    return app_mag_bins, z_phot_bins, the_map


def get_sga_ellipse_positions():
    if not os.path.isfile(SGA_MINI_FILE):
        # Make the quick mini version with only the columns we need

        if not os.path.exists(SGA_FILE):
            raise ValueError(f"File {SGA_FILE} does not exist. Cannot load SGA ellipse positions.")

        sga_full = Table.read(SGA_FILE, format='fits')
        ra = np.array(sga_full['RA'])
        dec = np.array(sga_full['DEC'])
        pickle.dump((ra, dec), open(SGA_MINI_FILE, 'wb'))
        print(f"Created SGA mini file at {SGA_MINI_FILE}")
        
    ra, dec = pickle.load(open(SGA_MINI_FILE, 'rb'))
    return ra, dec


class kcorrlookup:
    """
    This is a lookup table for k-corrections based on absolute magnitudes 
    """
    # tuned to maximize % correct in abs mag R and g-r
   # METRIC_Z = 4.87 
   # METRIC_GMR = 1 

    def __init__(self, file = BGS_Y3_KCORR_LOOKUP_FILE):
        if file is None or os.path.isfile(file) is False:
            raise ValueError(f"File {file} does not exist. The k-correction lookup table must be built first; see BGS_study.ipynb.")
        stuff = pickle.load(open(file, 'rb'))
        if len(stuff) == 3:
            raise ValueError("Trying to load old version of kcorrlookup!")
        elif len(stuff) == 6:
            lookup_points, self.kcorr_r_values, self.kcorr_g_values, self.metric_z, self.metric_gmr, self.metric_absmag_r = stuff
            self.tree = KDTree(lookup_points)
        print(f"kcorrlookup loaded with metric_z={self.metric_z}, metric_gmr={self.metric_gmr}, metric_absmag_r={self.metric_absmag_r}")

    def query(self, gmr_array, z_array, absmag_r, k=50):
        """
        Docstring for query
        
        :param gmr_array: apparent g - r
        :param z_array: Redshifts.
        :param absmag_r: r-band absolute magnitudes (before k-correction)
        :param k: Number of neighbors to consider.
        """
        # Create mask for valid (non-nan, non-inf) inputs
        valid_mask = np.isfinite(gmr_array) & np.isfinite(z_array)
        
        # Initialize output arrays with nan
        kcorr_r_toreturn = np.full_like(gmr_array, np.nan, dtype=float)
        kcorr_g_toreturn = np.full_like(gmr_array, np.nan, dtype=float)
        
        # If no valid inputs, return nan arrays
        if not np.any(valid_mask):
            return kcorr_r_toreturn, kcorr_g_toreturn
        
        # Only query valid points
        query_points = np.vstack((
            gmr_array[valid_mask] * self.metric_gmr,
            z_array[valid_mask] * self.metric_z,
            absmag_r[valid_mask] * self.metric_absmag_r
            )).T
        distances, indices = self.tree.query(query_points, k=k)

        if k == 1:
            # If k=1, return single nearest neighbor values
            kcorr_r_toreturn[valid_mask] = self.kcorr_r_values[indices]
            kcorr_g_toreturn[valid_mask] = self.kcorr_g_values[indices]
            return kcorr_r_toreturn, kcorr_g_toreturn
        
        # For k > 1, we will take the mean k-correction of the neighbors and then 
        # find the neighbor closest to that mean to return a single k-correction value.
        # Shape: (n_test, k)
        neighbor_kcorr_r = self.kcorr_r_values[indices]
        neighbor_kcorr_g = self.kcorr_g_values[indices]

        # Shape: (n_test,)
        mean_kcorr_r = np.mean(neighbor_kcorr_r, axis=1)
        mean_kcorr_g = np.mean(neighbor_kcorr_g, axis=1)
        
        # Calculate distance from each neighbor's k-corr to the mean
        # Shape: (n_test, k)
        dist_to_mean = np.sqrt((neighbor_kcorr_r - mean_kcorr_r[:, np.newaxis])**2 + 
                            (neighbor_kcorr_g - mean_kcorr_g[:, np.newaxis])**2)
        
        # Shape: (n_test,)
        closest_to_mean_idx = np.argmin(dist_to_mean, axis=1)

        # Get the k-corrections from the neighbor closest to mean
        # Use advanced indexing: for each test point i, get neighbor_kcorr_r[i, closest_to_mean_idx[i]]
        pred_kcorr_r = neighbor_kcorr_r[np.arange(len(closest_to_mean_idx)), closest_to_mean_idx]
        pred_kcorr_g = neighbor_kcorr_g[np.arange(len(closest_to_mean_idx)), closest_to_mean_idx]

        kcorr_r_toreturn[valid_mask] = np.array(pred_kcorr_r)
        kcorr_g_toreturn[valid_mask] = np.array(pred_kcorr_g)
        
        return kcorr_r_toreturn, kcorr_g_toreturn

class dn4000lookup:
    """ 
    This is a lookup table for dn4000 values based on k correctd absolute magnitude and k corrected g-r color.
    It uses a KDTree for fast nearest neighbor search.
    """

    def __init__(self, file = BGS_Y3_DN4000_LOOKUP_FILE):
        if file is None or os.path.isfile(file) is False:
            raise ValueError(f"File {file} does not exist. The Dn4000 lookup table must be built first; see BGS_study.ipynb.")
        stuff = pickle.load(open(file, 'rb'))
        if len(stuff) == 3:
            raise ValueError("Trying to load old version of dn4000lookup!")
        elif len(stuff) == 7:
            self.tree, self.dn4000_values, self.logmstar_values, self.metric_gmr, self.metric_magr, self.inner_metric_dn4000, self.inner_metric_mstar = stuff
        print(f"dn4000lookup loaded with metric_gmr={self.metric_gmr}, metric_magr={self.metric_magr}, inner_metric_dn4000={self.inner_metric_dn4000}, inner_metric_mstar={self.inner_metric_mstar}")



    def query(self, abs_mag_array, gmr_array, k=50):
        """
        Query the Dn4000 and log(M_star) lookup table.
        
        :param abs_mag_array: r-band absolute magnitudes with k corrections
        :param gmr_array: k corrected g - r color
        :param k: Number of neighbors to consider.
        :return: (dn4000_values, logmstar_values) for the input galaxies
        """
        # Create mask for valid (non-nan, non-inf) inputs
        valid_mask = np.isfinite(abs_mag_array) & np.isfinite(gmr_array)
        
        # Initialize output arrays with nan
        dn4000_toreturn = np.full_like(abs_mag_array, np.nan, dtype=float)
        logmstar_toreturn = np.full_like(abs_mag_array, np.nan, dtype=float)
        
        # If no valid inputs, return nan arrays
        if not np.any(valid_mask):
            return dn4000_toreturn, logmstar_toreturn
        
        # Only query valid points
        query_points = np.vstack((
            abs_mag_array[valid_mask] * self.metric_magr,
            gmr_array[valid_mask] * self.metric_gmr,
        )).T
        distances, indices = self.tree.query(query_points, k=k)

        if k == 1:
            # If k=1, return single nearest neighbor values
            dn4000_toreturn[valid_mask] = self.dn4000_values[indices]
            logmstar_toreturn[valid_mask] = self.logmstar_values[indices]
            return dn4000_toreturn, logmstar_toreturn
        
        # For k > 1, we will take the mean value of the neighbors and then 
        # find the neighbor closest to that mean to return single values.
        # Shape: (n, k)
        neighbor_dn4000 = self.dn4000_values[indices]
        neighbor_logmstar = self.logmstar_values[indices]

        # Shape: (n,)
        mean_dn4000 = np.mean(neighbor_dn4000, axis=1)
        mean_logmstar = np.mean(neighbor_logmstar, axis=1)
        
        # Calculate distance from each neighbor's values to the mean
        # Normalize by the inner metrics to weight them appropriately
        # Shape: (n, k)
        dist_to_mean = np.sqrt(
            self.inner_metric_dn4000 * (neighbor_dn4000 - mean_dn4000[:, np.newaxis])**2 + 
            self.inner_metric_mstar * (neighbor_logmstar - mean_logmstar[:, np.newaxis])**2
        )
        
        # Shape: (n,)
        closest_to_mean_idx = np.argmin(dist_to_mean, axis=1)

        # Get the values from the neighbor closest to mean
        # Use advanced indexing: for each test point i, get neighbor_dn4000[i, closest_to_mean_idx[i]]
        pred_dn4000 = neighbor_dn4000[np.arange(len(closest_to_mean_idx)), closest_to_mean_idx]
        pred_logmstar = neighbor_logmstar[np.arange(len(closest_to_mean_idx)), closest_to_mean_idx]

        dn4000_toreturn[valid_mask] = np.array(pred_dn4000)
        logmstar_toreturn[valid_mask] = np.array(pred_logmstar)
        
        return dn4000_toreturn, logmstar_toreturn        



###############################################
# Lost Galaxy Redshift Assignment
###############################################

class RedshiftGuesser():

    def __enter__(self):
        np.set_printoptions(precision=4, suppress=True)
        return self
    
    def __exit__(self, exc_type, exc_value, exc_tb):
        np.set_printoptions(precision=8, suppress=False)


# TODO photo-z instead of (or in addition to) app mag. But cannot do for MXXL, so need a SV3 version of this analysis first.

def get_NN_40_line_v5(z, t_appmag, target_quiescent, nn_quiescent):
    assert len(z) == len(t_appmag)
    if not isinstance(target_quiescent,(list,pd.core.series.Series,np.ndarray)):
        target_quiescent = np.repeat(target_quiescent, len(z))
    if not isinstance(nn_quiescent,(list,pd.core.series.Series,np.ndarray)):
        nn_quiescent = np.repeat(nn_quiescent, len(z))
    assert len(z) == len(target_quiescent)
    assert len(z) == len(nn_quiescent)
    target_quiescent = target_quiescent.astype(bool)
    nn_quiescent = nn_quiescent.astype(bool)

    #zb = np.digitize(z, Z_BINS_FOR_SIMPLE)
    #t_appmag_b = np.digitize(t_appmag, APP_MAG_BINS)
    
    # Treat mags lower than 15.0 as 15.0
    r = t_appmag - 14.0 # so will be between 1 and 6 usually
    r = np.where(r < 1.0, 1.0, r)

    # Treat redshifts higher than 0.4 as 0.4
    z = np.where(z > 0.4, 0.4, z)

    # Sets a app magnitude cutoff via an erf.
    # Inside the erf, the multiplier squeezes it (transitions quicker),
    # and the number before r is the offset in app mag space, and the number
    # before z controls redshift dependence on the offset
    cutoff_dim = np.ones(len(z))
    cutoff_bright = np.ones(len(z))

    # Redshift dependence changes slope. z in 0.0 to 0.4 to slope of -0.3 to 0.3
    # Redshift dependence also lowers distance thrshold
    
    # m controls slope
    m = np.zeros(len(z))

    # increasing b by 1 shifts the line right by 1 order of magnitude in ang dist
    b = np.zeros(len(z))

    # Sets a hard upp limit on the distance threshold
    upper_lim = np.ones(len(z)) * 250
             
    idx = np.flatnonzero(nn_quiescent & target_quiescent)
    m[idx] = 0
    b[idx] = 2.2 - 2.0*z[idx]
    cutoff_dim[idx] = -0.5 * erf(1.5*(-3.5+r[idx] - 12.0*z[idx])) + 0.5
    cutoff_bright[idx] = 0.5 * erf(2*(1.2+r[idx] - 15.0*z[idx])) + 0.5
    #logangdist = 2 - 0.05*zb

    idx = np.flatnonzero(nn_quiescent & ~target_quiescent)
    m[idx] = (1.8*z[idx]) - 0.6
    b[idx] = 3.8 - 5.0*z[idx] - 11.0*z[idx]**2
    upper_lim[idx] = 250 -  380.0*np.sqrt(z[idx]) # that is 10 for z=0.4
    cutoff_bright[idx] = 0.5 * erf(2*(0.5+r[idx] - 14.0*z[idx])) + 0.5
    #logangdist = 2 - 0.2*zb

    idx = np.flatnonzero(~nn_quiescent & target_quiescent)
    m[idx] = (5*z[idx]) - 1.2
    b[idx] = 4.5 - 2.8*z[idx] - 40.0*z[idx]**2
    upper_lim[idx] = 250 - 1250.0*z[idx] + 1450*z[idx]**2 
    upper_lim[idx] = np.where(upper_lim[idx] < 10, 10, upper_lim[idx])
    cutoff_bright[idx] = 0.5 * erf(2*(0.5+r[idx] - 14.0*z[idx])) + 0.5
    #logangdist = 2 - 0.1*zb

    idx = np.flatnonzero(~nn_quiescent & ~target_quiescent)
    m[idx] = (1.9*z[idx]) - 0.5
    b[idx] = 3.3 - 5.5*z[idx] - 13.0*z[idx]**2
    cutoff_bright[idx] = 0.5 * erf(2*(1.0+r[idx] - 22.0*z[idx] + 15*z[idx]**2)) + 0.5
    #logangdist = 2 - 0.2*zb

    d = (m*r + b) * cutoff_dim * cutoff_bright

    results = 10**d
    results = np.where(10**(d) > upper_lim, upper_lim, results)
    results = np.where(10**(d) < 0.0, 0.0, results)
    return results

def get_NN_40_line_v2(z, t_Pobs):
    """
    Gets the angular distance at which, according to MXXL, a target with the given Pobs will be in the same halo
    as a nearest neighbor at reshift z 40% of the time.
    """
    FIT_SHIFT_RIGHT = np.array([25,25,26,27,34,34,53,60])
    FIT_SHIFT_UP = np.array([0.8,0.8,0.8,0.8,0.8,0.8,0.6,0.5])
    FIT_SQUEEZE = np.array([1.4,1.3,1.3,1.3,1.4,1.4,1.5,1.5])
    base = np.array([1.10,1.14,1.14,1.14,1.10,1.10,1.06,1.04])
    zb = np.digitize(z, Z_BINS_FOR_SIMPLE)

    erf_in = FIT_SQUEEZE[zb]*(t_Pobs - FIT_SHIFT_UP[zb])

    exponent = FIT_SHIFT_RIGHT[zb] - 10*special.erfinv(erf_in)

    arcsecs = base[zb]**exponent
    return arcsecs


def get_NN_40_line_v4(z, t_Pobs, target_quiescent, nn_quiescent):
    """
    Gets the angular distance at which, according to MXXL, a target with the given Pobs will be in the same halo
    as a nearest neighbor at reshift z 40% of the time.
    """    
    assert len(z) == len(t_Pobs)
    if not isinstance(target_quiescent,(list,pd.core.series.Series,np.ndarray)):
        target_quiescent = np.repeat(target_quiescent, len(z))
    if not isinstance(nn_quiescent,(list,pd.core.series.Series,np.ndarray)):
        nn_quiescent = np.repeat(nn_quiescent, len(z))
    assert len(z) == len(target_quiescent)
    assert len(z) == len(nn_quiescent)
    target_quiescent = target_quiescent.astype(bool)
    nn_quiescent = nn_quiescent.astype(bool)

    FIT_SHIFT_RIGHT = np.array([[30,32,33,34,43,40,63,75],[15,25,26,26,34,32,50,50],[40,30,26,27,30,30,40,40],[30,20,20,20,25,25,35,40]])
    FIT_SHIFT_UP = np.array([0.7,0.7,0.7,0.7,0.7,0.7,0.6,0.5])
    FIT_SQUEEZE = np.array([1.4,1.3,1.3,1.3,1.4,1.4,1.5,1.5])
    base = np.array([1.10,1.14,1.14,1.14,1.10,1.10,1.06,1.04])
    zb = np.digitize(z, Z_BINS_FOR_SIMPLE)

    erf_in = FIT_SQUEEZE[zb]*(t_Pobs - FIT_SHIFT_UP[zb])

    # The exponent is color-dependent
    exponent = np.ones(len(z))

    idx = np.flatnonzero(nn_quiescent & target_quiescent)
    exponent[idx] = FIT_SHIFT_RIGHT[0][zb[idx]] - 10*special.erfinv(erf_in[idx])

    idx = np.flatnonzero(~nn_quiescent & target_quiescent)
    exponent[idx] = FIT_SHIFT_RIGHT[1][zb[idx]] - 10*special.erfinv(erf_in[idx])

    idx = np.flatnonzero(nn_quiescent & ~target_quiescent)
    exponent[idx] = FIT_SHIFT_RIGHT[2][zb[idx]] - 10*special.erfinv(erf_in[idx])

    idx = np.flatnonzero(~nn_quiescent & ~target_quiescent)
    exponent[idx] = FIT_SHIFT_RIGHT[3][zb[idx]] - 10*special.erfinv(erf_in[idx])

    arcsecs = base[zb]**exponent
    return arcsecs

def write_dat_files(df: pd.DataFrame, outname_base):
    """
    Use np.column_stack with dtype='str' to convert your galprops arrays into an all-string
    array before writing it to disk.
    """
    outname_1 = outname_base + ".dat"

    print(f"Output file will be {outname_1}")

    # Time the optimized approach
    t1 = time.time()

    # These 4 always required in this order. Can give luminosity or log10 luminosity and it will figure it out
    d = (df['RA'].values, df['DEC'].values, df['Z'].values, df['LOGLGAL'].values, )
    f = ['%.14f', '%.14f', '%.14f', '%f',]

    if 'VMAX' in df.columns:
        d += (df['VMAX'].values,)
        f += ['%f']
    if 'QUIESCENT' in df.columns:
        d += (df['QUIESCENT'].values,)
        f += ['%d']
    if 'CHI' in df.columns:
        d += (df['CHI'].values,)
        f += ['%s']

    i = 1
    while (True):
        colname = 'PCA'+str(i)
        if colname in df.columns:
            d += (df[colname].values,)
            f += ['%f']
            i += 1
        else:
            break

    data = np.column_stack(d)
    np.savetxt(outname_1, data, fmt=f)

    t2 = time.time()

    print(f"Time for file writing: {t2-t1:.2f}")

    # Experiment with feather
    #import pyarrow.feather as feather

    #t3 = time.time()
    #df = pd.DataFrame(data, columns=['ra', 'dec', 'z_eff', 'log_L_gal', 'V_max', 'colors', 'chi'])
    #feather.write_feather(df, outname_base + ".feather")
    #t4 = time.time()
    #print(f"Time for feather writing: {t4-t3:.2f}")



######################################
# Color Cuts
######################################

# Function to fit a 2-component Gaussian Mixture Model to a property and plot the results
def fit_gmm_and_plot(values, logLgal_bin_idx, num_bins, min, max, name, means_init=None, manual_thresholds=None):
    from scipy.optimize import fsolve

    midpoints = []

    for i in range(1, num_bins + 1):
        galaxy_idx_for_this_bin = logLgal_bin_idx == i
        binned_values = values[galaxy_idx_for_this_bin]

        if len(binned_values) == 0:
            continue

        # Fit a Gaussian Mixture Model with 2 components
        gmm = GaussianMixture(n_components=2, tol=1e-5, max_iter=1500, means_init=means_init)
        binned_values_reshaped = binned_values.reshape(-1, 1)
        gmm.fit(binned_values_reshaped)

        # Get the parameters of the fitted Gaussians
        means = gmm.means_.flatten()
        covariances = gmm.covariances_.flatten()
        weights = gmm.weights_.flatten()

        # Sort the means, covariances, and weights from smallest to largest mean
        sorted_indices = np.argsort(means)
        means = means[sorted_indices]
        covariances = covariances[sorted_indices]
        weights = weights[sorted_indices]

        x = np.linspace(min, max, 400)
        def model1(_x):
            return weights[0] * np.exp(-0.5 * ((_x - means[0]) ** 2) / covariances[0]) / np.sqrt(2 * np.pi * covariances[0])
        def model2(_x):
            return weights[1] * np.exp(-0.5 * ((_x - means[1]) ** 2) / covariances[1]) / np.sqrt(2 * np.pi * covariances[1])
        #def model3(_x):
        #    return weights[2] * np.exp(-0.5 * ((_x - means[2]) ** 2) / covariances[2]) / np.sqrt(2 * np.pi * covariances[2])
        def equations(_x):
            return model1(_x) - model2(_x)
        intersection = fsolve(equations, (means[0]+means[1])/2)[0]

        # Plot the histogram and the fitted Gaussians
        plt.figure(dpi=300, figsize=(10, 5))
        bins = np.arange(min, max, (max-min)/200)
        plt.hist(binned_values, bins=bins, density=True, alpha=0.6, label=f"Values")
        #plt.plot(x, model1(x) + model2(x), label='Gaussian Mixture Model')
        #plt.plot(x, model1(x), label='Gaussian 1')
        #plt.plot(x, model2(x), label='Gaussian 2')
        ##plt.plot(x, model3(x), label='Gaussian 3')
        buffer = (max-min) * 0.15
        midpoints.append(intersection)
        #if min+buffer <= intersection <= max-buffer:
        #    plt.axvline(intersection, color='r', linestyle='--', label=f'Intersection at {intersection:.2f}')
        if manual_thresholds is not None:
            plt.axvline(manual_thresholds[i-1], color='g', linestyle='--', label=f'Chosen Threshold {manual_thresholds[i-1]:.2f}')
        #plt.legend()
        plt.xlabel('g-r Color')
        plt.ylabel('Relative Abundance')
        plt.title(f'{name} GMM for L {BGS_LOGLGAL_BINS[i-1]} - {BGS_LOGLGAL_BINS[i]}')
        plt.show()

        print(f"Bin {i}:")
        print(f"Means: {means}")
        print(f"Covariances: {covariances}")
        print(f"Weights: {weights}")
        print(f"Intersection: {intersection}")

    if len(midpoints) != num_bins:
        print("WARNING: Not all bins had easily identifiable good intersections.")
    return midpoints

def get_SDSS_Dcrit(logLgal):
    # From Jeremy's Paper based on Sloan MGS
    return 1.42 + (0.35 / 2) * (1 + special.erf((logLgal - 9.9) / 0.8))

def get_Dn4000_crit(logLgal):
    # See BGS_Study.ipynb Dn4000 section
    # This is for DN4000_MODEL! Don't use Dn4000 column, it's noiser.
    # OLD 1: A=1.411 B=0.171 C=9.795 D=0.775
    # OLD 2: A=1.377 B=0.181 C=9.881 D=1.108
    # Old 3: A=1.433 B=0.150 C=9.639 D=1.070
    A=1.452
    B=0.123
    C=9.275
    D=1.186
    return A + B*(1 + special.erf((logLgal - C) / D))

def get_halpha_crit(logLgal):
    # See BGS_Study.ipynb Halpha section
    # This is for LOG10(HALPHA_EW)
    #Fitted parameters: A=0.959, B=-0.228, C=10.254, D=0.791
    # Old: A=0.959, B=-0.228, C=10.254, D=0.791
    #A=0.959
    #B=-0.228
    #C=10.254
    #D=0.791
    #return A + B*(1 + erf((logLgal - C) / D))
    return np.repeat(0.55, len(logLgal)) # ~ 3.5 Angstrom EW

def get_gmr_crit(logLgal):
    # See BGS_Study.ipynb g-r section
    # This is for k-corrected G-R
    # Old: A=0.760 B=0.052 C=9.707 D=0.342
    # Fitted parameters: A=0.718, B=0.066, C=9.461, D=0.628
    if logLgal is None:
        return GLOBAL_RED_COLOR_CUT
    A=0.718
    B=0.066
    C=9.461
    D=0.628
    missing = np.isnan(logLgal)
    return np.where(missing, GLOBAL_RED_COLOR_CUT, A + B*(1 + erf((logLgal - C) / D)))

def is_quiescent_SDSS_Dn4000(logLgal, Dn4000):
    """
    Takes in two arrays of log Lgal and Dn4000 and returns an array 
    indicating if the galaxies are quiescent using 2010.02946 eq 1
    """
    Dcrit = get_SDSS_Dcrit(logLgal)
    return Dn4000 > Dcrit

def is_quiescent_BGS_dn4000(logLgal, Dn4000, gmr):
    """
    Takes in two arrays of log Lgal and Dn4000 and returns an array 
    indicating if the galaxies are quiescent using Dn4000 < Dcrit,
    or using g-r color cut when Dn4000 is not available. Also includes
    a very blue cut.
    """
    if Dn4000 is None:
        raise ValueError("Dn4000 cannot be None for is_quiescent_BGS_dn4000.")
    Dcrit = get_Dn4000_crit(logLgal)
    missing = np.isnan(Dn4000)
    results = np.where(missing, is_quiescent_BGS_gmr(logLgal, gmr), Dn4000 > Dcrit)
    #print(f"Quiescent Fraction for Dn4000: {np.mean(results[~missing]):.2%} (N={np.sum(~missing)})")
    #print(f"Quiescent Fraction for missing: {np.mean(results[missing]):.2%} (N={np.sum(missing)})")
    very_blue = gmr < EXTREMAL_BLUE_COLOR_CUT
    results = np.where(very_blue, False, results)
    #print(f"Overall Quiescent Fraction after very blue cut: {np.mean(results):.2%}")
    return results

def is_quiescent_BGS_kmeans(logLgal, Dn4000, halpha, ssfr, gmr, model=None):

    if halpha is None or ssfr is None:
        print("WARNING: Completely missing Halpha or SSFR; using the Dn4000 or G-R cuts instead of KMeans.")
        return is_quiescent_BGS_dn4000(logLgal, Dn4000, gmr)
    
    results = np.zeros(len(logLgal), dtype=bool)

    # For masked tables, go to inner data so the masked values are nan.
    if np.ma.is_masked(logLgal):
        logLgal = logLgal.data.data
    if np.ma.is_masked(Dn4000):
        Dn4000 = Dn4000.data.data
    if np.ma.is_masked(halpha):
        halpha = halpha.data.data
    if np.ma.is_masked(ssfr):
        ssfr = ssfr.data.data
    if np.ma.is_masked(gmr):
        gmr = gmr.data.data

    # Deal with missing spectroscopic data
    print(f"Missing LOGLGAL data for {np.sum(np.isnan(logLgal))} ({np.mean(np.isnan(logLgal)):.2%})")
    print(f"Missing Dn4000 data for {np.sum(np.isnan(Dn4000))} ({np.mean(np.isnan(Dn4000)):.2%})")
    print(f"Missing Halpha data for {np.sum(np.isnan(halpha))} ({np.mean(np.isnan(halpha)):.2%})")
    print(f"Missing SSFR data for {np.sum(np.isnan(ssfr))} ({np.mean(np.isnan(ssfr)):.2%})")
    missing = np.isnan(logLgal) | np.isnan(Dn4000) | np.isnan(halpha) | np.isnan(ssfr)
    results[missing] = is_quiescent_BGS_gmr(logLgal[missing], gmr[missing])
    print(f"Quiescent Fraction for missing: {np.mean(results[missing]):.2%}")

    # You'd think these extremal ones should be classified as quiescent, but it may just mean the spectra
    # was taken in a location where no Halpha / other SFR indicators were detected. Fall back on Dn4000 method.
    extremal =  (halpha < 1E-10) | (ssfr < 1E-15)
    print(f"Extremal SSFR or Halpha data for {np.mean(extremal):.2%}")
    #results[extremal] = is_quiescent_BGS_gmr(logLgal[extremal], gmr[extremal])
    results[extremal] = is_quiescent_BGS_dn4000(logLgal[extremal], Dn4000[extremal], gmr[extremal])
    print(f"Quiescent Fraction for extremal: {np.mean(results[extremal]):.2%}")

    # Very blue handling. If the g-r color is very blue, call it star-forming regardless of the other properties 
    # which are subject to variance from the location of the fiber.
    if model is not None:
        veryblue = gmr < EXTREMAL_BLUE_COLOR_CUT
        print(f"Very blue data for {np.mean(veryblue):.2%}")
        results[veryblue] = False
        missing  = missing | extremal | veryblue
    else:
        missing  = missing | extremal

    c_halpha = np.log10(halpha[~missing])
    c_halpha = np.where(c_halpha > 3, 3, c_halpha)
    c_halpha = np.where(c_halpha < -3, -3, c_halpha)
    c_halpha = c_halpha - get_halpha_crit(logLgal[~missing])

    c_dn4000 = Dn4000[~missing]
    c_dn4000 = np.where(c_dn4000 < 1.0, 1.0, c_dn4000)
    c_dn4000 = np.where(c_dn4000 > 2.5, 2.5, c_dn4000)
    c_dn4000 = c_dn4000 - get_Dn4000_crit(logLgal[~missing])

    c_ssfr = np.log10(ssfr[~missing])
    c_ssfr = np.where(c_ssfr < -13, -13, c_ssfr)
    c_ssfr = np.where(c_ssfr > -9, -9, c_ssfr)
    c_ssfr = c_ssfr + 11 # -11 is the cut

    c_gmr = gmr[~missing]
    c_gmr = np.where(c_gmr < 0.0, 0.0, c_gmr)
    c_gmr = np.where(c_gmr > 1.3, 1.3, c_gmr)
    c_gmr = c_gmr - get_gmr_crit(logLgal[~missing])

    x = c_dn4000 * 1.0
    y = c_halpha * 0.35 # Trained with 0.27 I believe
    z = c_ssfr * 0.1
    zz = c_gmr * 1.1 # Trained with 1.5 I believe
    data = list(zip(x, y, z, zz))

    # Print off 95% ranges of values, and the difference between the 2.5 and 97.5 percentiles
    print(f"DN4000: {np.percentile(x, 2.5):.3f} to {np.percentile(x, 97.5):.3f} ({np.percentile(x, 97.5) - np.percentile(x, 2.5):.3f})")
    print(f"Halpha: {np.percentile(y, 2.5):.3f} to {np.percentile(y, 97.5):.3f} ({np.percentile(y, 97.5) - np.percentile(y, 2.5):.3f})")
    print(f"SSFR: {np.percentile(z, 2.5):.3f} to {np.percentile(z, 97.5):.3f} ({np.percentile(z, 97.5) - np.percentile(z, 2.5):.3f})")
    print(f"G-R: {np.percentile(zz, 2.5):.3f} to {np.percentile(zz, 97.5):.3f} ({np.percentile(zz, 97.5) - np.percentile(zz, 2.5):.3f})")
    # We want these to all be similar to weight equally in the classification

    kmeans : KMeans = None
    classification : np.ndarray = None

    print(f"Data size: {len(data)}")

    if model is not None:
        # Load the model
        print(f"Loading KMeans model from {model}")
        with open(model, 'rb') as f:
            kmeans = pickle.load(f) 
        # Use the model
        classification = kmeans.predict(data)
    else:
        print(f"Fitting KMeans model")
        kmeans = KMeans(n_clusters=2)
        kmeans.fit(data)
        classification = kmeans.labels_

    # Each run will give 0 or 1 a different meaning. Let's standardize it so 1 means red and 0 is blue
    if kmeans.cluster_centers_[0][0] > kmeans.cluster_centers_[1][0]:
        classification = 1 - classification

    print(f"Classifications: {len(classification)}")
    print(f"results[~missing]: {len(results[~missing])}")
        
    results[~missing] = classification
    print(f"Quiescent Fraction for Kmeans: {np.mean(results[~missing]):.2%}")
    print(f"Quiescent Fraction Overall: {np.mean(results):.2%}")

    # Save off the model
    if model is None:
        with open(QUIESCENT_MODEL, 'wb') as f:
            pickle.dump(kmeans, f)

    return x, y, z, zz, results, missing

def compare_df_quiescence_to_sdss(df: pd.DataFrame, quiescent_col: str):
    sdss = pd.read_csv(SDSS_v1_DAT_FILE, delimiter=' ', names=('RA', 'DEC', 'Z', 'LOGLGAL', 'VMAX', 'QUIESCENT', 'chi'), index_col=False)
    sdss_galprops = pd.read_csv(SDSS_v1_1_GALPROPS_FILE, delimiter=' ', names=('MAG_G', 'MAG_R', 'SIGMA_V', 'DN4000', 'CONCENTRATION', 'LOG_M_STAR', 'Z_ASSIGNED_FLAG'))
    sdss = pd.merge(sdss, sdss_galprops, left_index=True, right_index=True)

    sdss_catalog = coord.SkyCoord(ra=sdss['RA'].to_numpy()*u.degree, dec=sdss['DEC'].to_numpy()*u.degree, frame='icrs')
    BGS_catalog = coord.SkyCoord(ra=df['RA'].to_numpy()*u.degree, dec=df['DEC'].to_numpy()*u.degree, frame='icrs')

    neighbor_indexes, d2d, d3d = coord.match_coordinates_sky(BGS_catalog, sdss_catalog)
    ang_distances = d2d.to(u.arcsec).value

    matched = np.logical_and(ang_distances < 1.0, ~np.isnan(df['DN4000_MODEL']))
    bgs_matches = df.loc[matched,'DN4000_MODEL'].to_numpy()
    sdss_indexes = neighbor_indexes[matched]
    sdss_matches = sdss.iloc[sdss_indexes].DN4000.to_numpy()

    # DN4000 Comparison
    print(f"Dn4000 Value Comparison")
    print(f"{len(bgs_matches)} matches found (with Dn4000 available)")
    print(f"{np.isclose(bgs_matches, sdss_matches, atol=0.05).sum() / len(bgs_matches)} of the matches are within 0.05 of each other.")
    print(f"{np.isclose(bgs_matches, sdss_matches, atol=0.1).sum() / len(bgs_matches)} of the matches are within 0.1 of each other.")
    print(f"{np.isclose(bgs_matches, sdss_matches, atol=0.2).sum() / len(bgs_matches)} of the matches are within 0.2 of each other.")
    print(f"{np.isclose(bgs_matches, sdss_matches, atol=0.3).sum() / len(bgs_matches)} of the matches are within 0.3 of each other.")
    
    difference = np.array(bgs_matches) - np.array(sdss_matches)

    # bin by sdss_matches
    bins = np.linspace(0.8, 2.5, 30)
    digitized = np.digitize(sdss_matches, bins)
    bin_means = [difference[digitized == i].mean() for i in range(1, len(bins))]
    #bin_stds = np.array([difference[digitized == i].std() for i in range(1, len(bins))])
    bin_counts = [np.sum(digitized == i) for i in range(1, len(bins))]

    # Calculate 1 sigma error bars
    bin_intervals1 = [np.percentile(difference[digitized == i], [16, 84]) for i in range(1, len(bins))]
    bin_lows1 = np.array([interval[0] for interval in bin_intervals1])
    bin_highs1 = np.array([interval[1] for interval in bin_intervals1])
    # Calculate 2 sigma error bars
    bin_intervals = [np.percentile(difference[digitized == i], [2.5, 97.5]) for i in range(1, len(bins))]
    bin_lows = np.array([interval[0] for interval in bin_intervals])
    bin_highs = np.array([interval[1] for interval in bin_intervals])
    # Convert yerr to a format that plt.errorbar can handle
    yerr_1sigma = np.array([bin_means - bin_lows1, bin_highs1 - bin_means])
    yerr_2sigma = np.array([bin_means - bin_lows, bin_highs - bin_means])

    plt.errorbar(bins[1:], bin_means, yerr=yerr_1sigma, fmt='o', label='Mean Difference (1 sigma)', color='k')
    plt.errorbar(bins[1:], bin_means, yerr=yerr_2sigma, fmt='o', label='Mean Difference (2 sigma)', alpha=0.5)
    plt.xlabel('SDSS Dn4000')
    plt.ylabel('BGS - SDSS Dn4000')
    plt.legend()
    plt.title("Shared Targets: Dn4000 Comparison")
    #draw horizontal line at 0.0
    plt.axhline(0.0, color='r', linestyle='--')
    

    # Compare quescient evaluation to SDSS for matched ones
    bgs_quiescent_matched = df.loc[matched, quiescent_col].to_numpy()
    print(len(bgs_quiescent_matched))

    sdss_indexes_q = neighbor_indexes[matched]
    sdss_quiescent_matched = sdss.iloc[sdss_indexes_q]['QUIESCENT'].to_numpy()

    # Percent that agree on quiescent classification
    print(f"\nQuiescent Classification Comparison")
    print(f"{np.sum(bgs_quiescent_matched == sdss_quiescent_matched) / len(bgs_quiescent_matched):.1%} of the matched galaxies agree on quiescent classification using {quiescent_col}.")

    # Percent that agree as a function of L


# This is read off of a 0.1^G-R plot I made using GAMA polynomial k-corr
# This also works well for MXXL
# TODO check this value after switching to DESI k-corr
GLOBAL_RED_COLOR_CUT = 0.76 
GLOBAL_RED_COLOR_CUT_NO_KCORR = 1.008
EXTREMAL_BLUE_COLOR_CUT = 0.65

#BGS_LOGLGAL_BINS = [6.9, 9.0, 9.4, 9.7, 9.9, 10.1, 10.3, 10.7, 13.5]
#BGS_LOGLGAL_BINS = [6.9, 8.7, 9.1, 9.4, 9.7, 9.9, 10.1, 10.3, 10.7, 13.5]
BGS_LOGLGAL_BINS = [6.5, 8.4, 8.8, 9.1, 9.4, 9.7, 9.9, 10.1, 10.3, 10.7, 13.5]

def is_quiescent_lost_gal_guess(gmr):
    # This better midpoint for g-r without k-corr. 
    # It recovers the same red/blue fraction in BGS Y1 Observed gals as GLOBAL_RED_COLOR_CUT for k-corrected ones.
    return gmr > GLOBAL_RED_COLOR_CUT_NO_KCORR

def is_quiescent_BGS_gmr(logLgal, G_R_k):
    """
    Takes in two arrays of log Lgal and 0.1^(G-R) and returns an array
    indicating if the galaxies are quiescent using G-R color cut
    from the BGS Y1 data.

    True for quiescent, False for star-forming.
    """
    # g-r: both are in mags, so more negative values of each are greater fluxes in those bands
    # So a more positive g-r means a redder galaxy

    crit = get_gmr_crit(logLgal)
    return G_R_k > crit

    #return G_R_k > GLOBAL_RED_COLOR_CUT




###################################################################
# MCMC Processing
###################################################################

def combine_emcee_backends(backends):
    """
    Combine multiple emcee backends into a single set of chains and log probabilities.

    Parameters
    ----------
    backends : list of emcee.backends.backend.Backend
        List of emcee backends to combine.

    Returns
    -------
    combined_samples : np.ndarray
        Combined chains of shape (nsteps_total, nwalkers, dims)
    combined_log_prob : np.ndarray
        Combined log probabilities of shape (nsteps_total, nwalkers)
    """
    chains = [b.get_chain() for b in backends]
    log_probs = [b.get_log_prob() for b in backends]
    shapes = [c.shape for c in chains]
    print(f"Shapes: {shapes}")
    to_drop = np.full((len(chains),), False)
    walkers = 0
    dims = chains[0].shape[2] 

    longest_steps = max(shape[0] for shape in shapes)
    print(f"Longest chain has {longest_steps} steps.")
    # Pad shorter chains with NaNs to match the longest chain length
    for i in range(len(chains)):
        if shapes[i][0] < longest_steps:
            pad_length = longest_steps - shapes[i][0]
            if pad_length > 0:
                if pad_length > shapes[i][0]:
                    print(f"Chain {i} is too short ({shapes[i][0]} steps), dropping it.")
                    to_drop[i] = True
                else:
                    print(f"Padding chain {i} with {pad_length} NaN steps to match the longest chain length.")
                chains[i] = np.pad(chains[i], ((0, pad_length), (0, 0), (0, 0)), mode='constant', constant_values=np.nan)
                log_probs[i] = np.pad(log_probs[i], ((0, pad_length), (0, 0)), mode='constant', constant_values=np.nan)

    for i in range(len(chains)):
        if not to_drop[i]:
            walkers += shapes[i][1]

    combined = np.full((longest_steps, walkers, dims), np.nan)
    combined_log_prob = np.full((longest_steps, walkers), np.nan)
    print(f"Combined shape will be: {combined.shape}")

    # Fill the combined array with the chains, skipping those marked for dropping
    walker_index = 0
    for i in range(len(chains)):
        if not to_drop[i]:
            nwalkers = chains[i].shape[1]
            combined[:, walker_index:walker_index + nwalkers, :] = chains[i]
            combined_log_prob[:, walker_index:walker_index + nwalkers] = log_probs[i]
            walker_index += nwalkers

    return combined, combined_log_prob


def fsat_variance_from_saved():
    """
    Load the fsat variance from the saved file.
    Returns fsat 68% confidence, fsatr 68% confidence, fsatb 68% confidence, fsat mean, fsatr mean, fsatb mean.
    """
    if os.path.exists(FSAT_VALUES_FROM_LOGS):
        fsat_arr, fsatr_arr, fsatb_arr = np.load(FSAT_VALUES_FROM_LOGS)
        print(f"Data point count: {len(fsat_arr)}")
        fsat_std = (np.percentile(fsat_arr, 16, axis=0), np.percentile(fsat_arr, 84, axis=0))
        fsatr_std = (np.percentile(fsatr_arr, 16, axis=0), np.percentile(fsatr_arr, 84, axis=0))
        fsatb_std = (np.percentile(fsatb_arr, 16, axis=0), np.percentile(fsatb_arr, 84, axis=0))
        fsat_mean = np.mean(fsat_arr, axis=0)
        fsatr_mean = np.mean(fsatr_arr, axis=0)
        fsatb_mean = np.mean(fsatb_arr, axis=0)
        return fsat_std, fsatr_std, fsatb_std, fsat_mean, fsatr_mean, fsatb_mean
    else:
        print(f"WARNING: {FSAT_VALUES_FROM_LOGS} does not exist. Cannot load variance. Call extract_variance_from_log(path) to create it.")
        return None
    
def lhmr_variance_from_saved():
    """
    Load the lhmr variance from the saved file. All values are linear space.
    Returns red mean, red 68% confidence, red scatter mean, red scatter 68% confidence,
           blue mean, blue 68% confidence, blue scatter mean, blue scatter 68% confidence,
           all mean, all 68% confidence, all scatter mean, all scatter 68% confidence.
    """
    if os.path.exists(LHMR_VALUES_FROM_LOGS):
        r_arr, r_scatter_arr, b_arr, b_scatter_arr, all_arr, all_scatter_arr = np.load(LHMR_VALUES_FROM_LOGS)
        r_std =  (np.percentile(r_arr, 16, axis=0), np.percentile(r_arr, 84, axis=0))
        r_scatter_std = (np.percentile(r_scatter_arr, 16, axis=0), np.percentile(r_scatter_arr, 84, axis=0))
        b_std = (np.percentile(b_arr, 16, axis=0), np.percentile(b_arr, 84, axis=0))
        b_scatter_std = (np.percentile(b_scatter_arr, 16, axis=0), np.percentile(b_scatter_arr, 84, axis=0))
        all_std = (np.percentile(all_arr, 16, axis=0), np.percentile(all_arr, 84, axis=0))
        all_scatter_std = (np.percentile(all_scatter_arr, 16, axis=0), np.percentile(all_scatter_arr, 84, axis=0))
        r_mean = np.mean(r_arr, axis=0)
        r_scatter_mean = np.mean(r_scatter_arr, axis=0)
        b_mean = np.mean(b_arr, axis=0)   
        b_scatter_mean = np.mean(b_scatter_arr, axis=0)
        all_mean = np.mean(all_arr, axis=0)
        all_scatter_mean = np.mean(all_scatter_arr, axis=0)

        return (r_mean,r_std,r_scatter_mean,r_scatter_std,b_mean,b_std,b_scatter_mean,b_scatter_std,all_mean,all_std,all_scatter_mean,all_scatter_std)
    else:
        print(f"WARNING: {LHMR_VALUES_FROM_LOGS} does not exist. Cannot load variance. Call extract_variance_from_log(path) to create it.")
        return None
    
def lsat_variance_from_saved():
    """
    Load the lsat variance from the saved file.
    Returns red mean, red 68% confidence, blue mean, blue 68% confidence.
    """
    if os.path.exists(LSAT_VALUES_FROM_LOGS):
        r_arr, b_arr = np.load(LSAT_VALUES_FROM_LOGS)
        r_std = 0.5 * (np.percentile(r_arr, 84, axis=0) - np.percentile(r_arr, 16, axis=0))
        b_std = 0.5 * (np.percentile(b_arr, 84, axis=0) - np.percentile(b_arr, 16, axis=0)) 
        r_mean = np.mean(r_arr, axis=0)
        b_mean = np.mean(b_arr, axis=0)
        return r_mean, r_std, b_mean, b_std
    else:
        print(f"WARNING: {LSAT_VALUES_FROM_LOGS} does not exist. Cannot load variance. Call extract_variance_from_log(path) to create it.")
        return None

def bsat(p0, p1, L):
    return np.maximum(p0 + p1 * (L - 9.5), 0.5)
def log_weight(w0, wl, s, L):
    return - (w0 / 2) * (1 + special.erf((L - wl) / s))
def lin_weight(w0, wl, s, L):
    return 1 / 10**((w0 / 2) * (1 + special.erf((L - wl) / s)))
def wcen_logratio(q_w, sf_w):
    if np.isnan(q_w).any() or np.isnan(sf_w).any() or np.isclose(q_w, 0.0).any() or np.isclose(sf_w, 0.0).any():
        return np.zeros_like(q_w) * np.nan
    return np.log10(q_w / sf_w)


def samples_to_wcen_bsat(samples, x):
    # ω_L_sf, σ_sf, ω_L_q, σ_q, ω_0_sf, ω_0_q, β_0q, β_Lq, β_0sf, β_Lsf
    def process_sample(sample_params):
        w = wcen_logratio(
            lin_weight(sample_params[5], sample_params[2], sample_params[3], x),
            lin_weight(sample_params[4], sample_params[0], sample_params[1], x),
        )
        bsat_q = bsat(sample_params[6], sample_params[7], x)
        bsat_sf = bsat(sample_params[8], sample_params[9], x)
        return w, bsat_q, bsat_sf
    
    # Parallelize the computation for all samples
    results = Parallel(n_jobs=-1)(delayed(process_sample)(sample) for sample in samples)
    w_samples, bsat_q_samples, bsat_sf_samples = zip(*results)

    w_samples = np.array(w_samples)
    bsat_q_samples = np.array(bsat_q_samples)
    bsat_sf_samples = np.array(bsat_sf_samples)
    w_samples = w_samples[~np.isnan(w_samples).any(axis=1)]
    bsat_q_samples = bsat_q_samples[~np.isnan(bsat_q_samples).any(axis=1)]
    bsat_sf_samples = bsat_sf_samples[~np.isnan(bsat_sf_samples).any(axis=1)]

    return w_samples, bsat_q_samples, bsat_sf_samples

def chains_to_wcen_bsat(chains_flat, x, SAMPLES=50000):
    # ω_L_sf, σ_sf, ω_L_q, σ_q, ω_0_sf, ω_0_q, β_0q, β_Lq, β_0sf, β_Lsf

    # Sample posterior and evaluate functions
    n_samples = min(SAMPLES, len(chains_flat))  # Use subset for efficiency
    sample_indices = np.random.choice(len(chains_flat), n_samples, replace=False)
    
    the_samples = chains_flat[sample_indices]

    # Store function evaluations at each x point
    return samples_to_wcen_bsat(the_samples, x)





###################################
# PCA Utils
###################################
GAL_PCA_FEATURES_COLS = ['ABSMAG01_SDSS_R', 'G-R', 'c9050', 'DN4000_MODEL']
HALO_PCA_FEATURES_COLS = ['LOGMHALO', 'c', 'Spin', 'Halfmass_Scale']

def gal_pca_to_orginal(pca_values):
    """
    Convert galaxy PCA coordinates back to original (unscaled) feature values.
    """
    if isinstance(pca_values, pd.DataFrame):
        vals = pca_values[[f'PCA{i+1}' for i in range(pca_values.shape[1])]].values
    else:
        vals = np.atleast_2d(pca_values)

    pca_model, scaler, feature_cols = joblib.load(GAL_PCA_MODEL_FILE)
    scaled = pca_model.inverse_transform(vals)
    original = scaler.inverse_transform(scaled)

    if isinstance(pca_values, pd.DataFrame):
        # Add new columns for original values
        for i, col in enumerate(feature_cols):
            pca_values[col] = original[:, i]
        return pca_values

    return original

def gal_original_to_pca(original_values):
    """
    Convert original (unscaled) feature values to galaxy PCA coordinates.
    """
    if isinstance(original_values, pd.DataFrame):
        vals = original_values[GAL_PCA_FEATURES_COLS].values
    else: 
        vals = np.atleast_2d(original_values)

    pca_model, scaler, feature_cols = joblib.load(GAL_PCA_MODEL_FILE)
    scaled = scaler.transform(vals)
    pca_values = pca_model.transform(scaled)

    if isinstance(original_values, pd.DataFrame):
        # Add new columns for PCA values
        for i in range(pca_values.shape[1]):
            original_values[f'PCA{i+1}'] = pca_values[:, i]
        return original_values
    
    return pca_values

def halo_latent_to_original(latent_values):
    """
    Convert halo latent-space coordinates back to original (unscaled) feature values.
    """
    model, scaler, feature_cols = joblib.load(HALO_ICA_MODEL_FILE)

    if isinstance(latent_values, pd.DataFrame):
        vals = latent_values[[f'ICA{i+1}' for i in range(len(feature_cols))]].values
    else:
        vals = np.atleast_2d(latent_values)

    scaled = model.inverse_transform(vals)
    original = scaler.inverse_transform(scaled)

    if isinstance(latent_values, pd.DataFrame):
        # Add new columns for original values
        for i, col in enumerate(feature_cols):
            latent_values[col] = original[:, i]
        return latent_values

    return original

def halo_original_to_latent(original_values):
    """
    Convert original (unscaled) feature values to halo latent-space coordinates.
    """
    model, scaler, feature_cols = joblib.load(HALO_ICA_MODEL_FILE)

    if isinstance(original_values, pd.DataFrame):
        vals = original_values.loc[:, feature_cols]
    else: 
        vals = np.atleast_2d(original_values)

    scaled = scaler.transform(vals)
    latent_values = model.transform(scaled)

    if isinstance(original_values, pd.DataFrame):
        # Add new columns for latent values
        for i in range(latent_values.shape[1]):
            original_values[f'ICA{i+1}'] = latent_values[:, i]
        return original_values
    
    return latent_values

def display_latent_halo_model():
    model, scaler, feature_cols = joblib.load(HALO_ICA_MODEL_FILE)
    print("Independent Components (latent features) in terms of original features:")
    for i in range(model.components_.shape[0]):
        component = model.components_[i]
        terms = []
        for j in range(len(feature_cols)):
            terms.append(f"{component[j]:.2f} * {feature_cols[j]}")
        print(f"ICA{i+1}: " + " + ".join(terms))


def make_adaptive_density_bins(data, n_bins, n_tail, alpha, limit):
    """
    Widths go as 1/f(x)^alpha (alpha=0.5: sqrt-density spacing).
    Implemented by spacing edges evenly in cumulative(f^alpha) space.
    Tail extensions use the edge bin spacing for a smooth cutoff to zero.
    """
    N = len(data)
    
    # Pilot density over the covered range (exclude extreme outliers)
    p_lo, p_hi = np.quantile(data, [limit, 1 - limit])
    n_pilot = min(2000, N // 50)
    pilot_edges = np.linspace(p_lo, p_hi, n_pilot + 1)
    pilot_counts, _ = np.histogram(data, bins=pilot_edges)
    pilot_density = pilot_counts / np.diff(pilot_edges) / N
    # Floor: avoid pathological zero regions swallowing all the tail budget
    #floor = pilot_density[pilot_density > 0].min() * 0.01
    #pilot_density = np.maximum(pilot_density, floor)
    
    # Cumulative of f^alpha → spacing evenly in this = widths ∝ 1/f^alpha
    dx = np.diff(pilot_edges)
    cumulative = np.concatenate([[0], np.cumsum(pilot_density**alpha * dx)])
    total = cumulative[-1]
    
    target = np.linspace(0, total, n_bins + 1)
    adaptive_edges = np.unique(np.interp(target, cumulative, pilot_edges))
    
    # Extend tails with uniform bins at the edge. Capture some of the rarest halos. Mostly 0's out here.
    dl = np.median(np.diff(adaptive_edges[:10]))
    dr = np.median(np.diff(adaptive_edges[-10:]))
    left  = adaptive_edges[0]  - np.arange(n_tail, 0, -1) * dl
    right = adaptive_edges[-1] + np.arange(1, n_tail + 1)  * dr
    
    return np.concatenate([left, adaptive_edges, right])



# Bit of code from Ashley Ross, for reference
"""
def getnz(datc):
    from cosmoprimo.fiducial import DESI
    distance = DESI(engine='class').comoving_radial_distance
    dz = 0.01
    zmax = 0.5
    z = 0.0
    fullsky = 360*360/np.pi
    area = 8656
    zl = []
    nl = []
    while z < zmax:
        sel = datc['Z'] > z
        sel &= datc['Z'] < z+dz
        ngal = np.sum(datc[sel]['WEIGHT_COMP'])
        fsky = area/fullsky
        disl = distance([z,z+dz])
        vshell = 4/3.*np.pi*(disl[1]**3.-disl[0]**3.)
        vtot = vshell*fsky
        nbar = ngal/vtot
        zl.append(z+dz/2.)
        nl.append(nbar)
        z += dz
    return zl,nl
"""