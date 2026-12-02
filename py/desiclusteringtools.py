from functools import cache
import numpy as np
import os
import re
from matplotlib import pyplot as plt
from pycorr import TwoPointEstimator
from matplotlib.lines import Line2D
from clusteringtools import save_wp_dr2format, get_magbias_forglobal_fromsaved, get_bias_closedform, get_magbias_forlocal_savedlininterp, get_magbias_forlocal_savedline
from plotting import save_plot_data
import fitsio

#######################################################################################
# My helper functions for interacting with pycorr TwoPointEstimator objects and such.
# NERSC only file.
#######################################################################################


def display_cov(measurement: dict):
    """
    Measurement is a dict with params and data. Data is a TwoPointEstimator object. Params is a dict.
    """
    mag_range = measurement['params'].get('mag_range')
    rp, wp, cov = measurement['data'].get_corr(return_sep=True, return_cov=True, mode='wp')
    plt.figure()
    plt.title(f"Mag range: {mag_range}, g-r: {measurement['params'].get('gr_range')}")
    # Use rp as x and y axis
    plt.xticks(ticks=np.arange(len(rp)), labels=[f"{r:.1f}" for r in rp], rotation=45)
    plt.yticks(ticks=np.arange(len(rp)), labels=[f"{r:.1f}" for r in rp])
    plt.imshow(cov, cmap='viridis', aspect='auto')
    plt.colorbar(label='Covariance')
    plt.show()

def display_corr(measurement):
    """
    Measurement is a dict with params and data. Data is a TwoPointEstimator object. Params is a dict.
    """
    mag_range = measurement['params'].get('mag_range')
    region = measurement['params'].get('region')
    rp, wp, cov = measurement['data'].get_corr(return_sep=True, return_cov=True, mode='wp')
    corr = cov / np.outer(np.sqrt(np.diag(cov)), np.sqrt(np.diag(cov)))
    plt.figure()
    if mag_range is not None:
        plt.title(f"Mag range: {mag_range}, g-r: {measurement['params'].get('gr_range')}")
    elif measurement['params'].get('downsample') is not None:
        plt.title(f"Downsampled to 1/{measurement['params'].get('downsample')} of reference")
    elif region != 'GCcomb':
        plt.title(f"Region: {region}")
    else:
        plt.title(f"Full reference sample")
    # Use rp as x and y axis
    plt.xticks(ticks=np.arange(len(rp)), labels=[f"{r:.1f}" for r in rp], rotation=45)
    plt.yticks(ticks=np.arange(len(rp)), labels=[f"{r:.1f}" for r in rp])
    plt.imshow(corr, cmap='viridis', aspect='auto', vmin=-1, vmax=1)
    plt.colorbar(label='Correlation')
    plt.show()

def save_wp_for_maggmr(savedir, results):
    # make savedir if needed
    if not os.path.exists(savedir):
        os.makedirs(savedir)

    for item in results:
        params = item['params']
        estimator = item['data']

        if params['njack'] is not None and int(params['njack']) > 1:
            rp, wp, cov = estimator.get_corr(return_sep=True, return_cov=True, mode='wp')
        else:
            rp, wp = estimator.get_corr(return_sep=True, mode='wp')
            cov = np.eye(len(wp)) * np.nan  # Placeholder for covariance if not available


        fname = f"wp_mag{params['mag_range']}_gmr{params['gr_range']}.dat"

        to_save = (rp, wp, cov)

        save_wp_dr2format(os.path.join(savedir, fname), to_save)

def save_wp_for_3prop(savedir, results):
    # make savedir if needed
    if not os.path.exists(savedir):
        os.makedirs(savedir)

    for item in results:
        params = item['params']
        estimator = item['data']

        if params['njack'] is not None and int(params['njack']) > 1:
            rp, wp, cov = estimator.get_corr(return_sep=True, return_cov=True, mode='wp')
        else:
            raise ValueError("Covariance matrix is required for 3-property results, but njack <= 1. Filter results beforehand.")

        fname = f"wp_mag{params['mag_range']}_{params['sample_type']}_{params['third_property']}{params['third_property_range']}.dat"

        to_save = (rp, wp, cov)

        save_wp_dr2format(os.path.join(savedir, fname), to_save)


def get_v04_references():
    basedir = '/global/cfs/cdirs/desi/users/ianw89/clustering712/DA2/LSS/loa-v1/LSScats/v1.1/v0.4'
    pattern = re.compile(
        r"allcounts_BGS_BRIGHT_CEN"
        rf"_mag(?P<mag_range>[\d\.\-to]+)" 
        rf"_(?P<sample_type>Q|SF)"                      
        r"_(?P<region>GCcomb)"      
        r"(?:_(?P<zmin>[\d\.]+))?"            
        r"(?:_(?P<zmax>[\d\.]+))?"         
        r"_(?P<weights>pip_bitwise)"            
        r"_(?P<bin_type>custom)"                
        r"_njack(?P<njack>128)"             
        r"_nran(?P<nran>2)"             
        r"_split(?P<split>20)"           
        r"\.npy"
    )
    results = load_allcounts_from_disk(basedir, pattern)
    return results

def _with_wp(result: dict) -> dict:
    """Adds 'rp', 'wp', 'cov' to a loaded result dict and drops the heavy estimator."""
    if 'data' in result:
        rp, wp, cov = result['data'].get_corr(return_sep=True, return_cov=True, mode='wp')
        result['rp'] = rp
        result['wp'] = wp
        result['cov'] = cov
        del result['data']
    return result

@cache
def get_reference_info(type: str, magrange = None, sampletype = None):
    """
    Returns the full reference result dict (with 'params', 'rp', 'wp', 'cov'), or None if not found.
    """
    if type == 'GLOBAL 2-10 v0.2':
        basedir = '/global/cfs/cdirs/desi/users/ianw89/clustering712/DA2/LSS/loa-v1/LSScats/v1.1/v0.2'
        pattern = re.compile(
            r"allcounts_BGS_BRIGHT_CEN"
            r"_(?P<region>GCcomb)"      
            r"_(?P<zmin>0.005)"                # optional zmin
            r"_(?P<zmax>0.5)"                # optional zmax 
            r"_(?P<weights>pip_bitwise)"            
            r"_(?P<bin_type>custom)"                
            r"_njack(?P<njack>64)"             
            r"_nran(?P<nran>18)"             
            r"_split(?P<split>20)"           
            r"\.npy"
        )
        results = load_allcounts_from_disk(basedir, pattern)
        if len(results) == 0:
            print(f"WARNING: No reference results found for type '{type}' in {basedir}.")
            return None
        if len(results) > 1:
            raise ValueError(f"Expected exactly one reference result but got {len(results)} for type '{type}' in {basedir}.")

        result = results[0]
        subsamp_file = os.path.join(basedir, f"BGS_BRIGHT_CEN_mag{result['params'].get('mag_range')}_{result['params'].get('sample_type')}_clustering.dat.fits")
        header = fitsio.read_header(subsamp_file, ext='LSS') # There are more statistics I stored here if needed
        if 'MEANABSR' not in header:
            print("WARNING: MEANABSR not found in header, setting sample_mean_mag to NaN")
        result['sample_mean_mag'] =  header['MEANABSR'] if 'MEANABSR' in header else np.nan

        return _with_wp(results[0])

    elif type == 'GLOBAL 5-30 v0.2':
        basedir = '/global/cfs/cdirs/desi/users/ianw89/clustering712/DA2/LSS/loa-v1/LSScats/v1.1/v0.2'
        pattern = re.compile(
            r"allcounts_BGS_BRIGHT_CEN"
            r"_(?P<region>GCcomb)"      
            r"_(?P<zmin>0.005)"                # optional zmin
            r"_(?P<zmax>0.5)"                # optional zmax 
            r"_(?P<weights>pip_bitwise)"            
            r"_(?P<bin_type>custom)"                
            r"_njack(?P<njack>128)"             
            r"_nran(?P<nran>18)"             
            r"_split(?P<split>20)"           
            r"\.npy"
        )
        results = load_allcounts_from_disk(basedir, pattern)
        if len(results) == 0:
            print(f"WARNING: No reference results found for type '{type}' in {basedir}.")
            return None
        if len(results) > 1:
            raise ValueError(f"Expected exactly one reference result but got {len(results)} for type '{type}' in {basedir}.")
        
        result = results[0]
        subsamp_file = os.path.join(basedir, f"BGS_BRIGHT_CEN_clustering.dat.fits")
        header = fitsio.read_header(subsamp_file, ext='LSS') # There are more statistics I stored here if needed
        if 'MEANABSR' not in header:
            print("WARNING: MEANABSR not found in header, setting sample_mean_mag to NaN")
        result['sample_mean_mag'] =  header['MEANABSR'] if 'MEANABSR' in header else np.nan

        return _with_wp(results[0])

    elif type == 'MAG DEPENDENT 5-30 v0.4':
        if magrange is None or sampletype is None:
            raise ValueError("For MAG DEPENDENT reference, you must provide magrange and sampletype.")

        basedir = '/global/cfs/cdirs/desi/users/ianw89/clustering712/DA2/LSS/loa-v1/LSScats/v1.1/v0.4'
        pattern = re.compile(
            r"allcounts_BGS_BRIGHT_CEN"
            rf"_mag(?P<mag_range>{magrange})"            # use the user provided magrange
            rf"_(?P<sample_type>{sampletype})"                           # use the user provided sampletype
            r"_(?P<region>GCcomb)"      
            r"(?:_(?P<zmin>[\d\.]+))?"            
            r"(?:_(?P<zmax>[\d\.]+))?"         
            r"_(?P<weights>pip_bitwise)"            
            r"_(?P<bin_type>custom)"                
            r"_njack(?P<njack>128)"             
            r"_nran(?P<nran>2)"             
            r"_split(?P<split>20)"           
            r"\.npy"
        )
        results = load_allcounts_from_disk(basedir, pattern)
        if len(results) == 0:
            print(f"WARNING: No reference results found for type '{type}' in {basedir}.")
            return None
        if len(results) > 1:
            raise ValueError(f"Expected exactly one reference result but got {len(results)} for type '{type}' in {basedir}.")
        
        result = results[0]
        subsamp_file = os.path.join(basedir, f"BGS_BRIGHT_CEN_mag{result['params'].get('mag_range')}_{result['params'].get('sample_type')}_clustering.dat.fits")
        header = fitsio.read_header(subsamp_file, ext='LSS') # There are more statistics I stored here if needed
        if 'MEANABSR' not in header:
            print("WARNING: MEANABSR not found in header, setting sample_mean_mag to NaN")
        result['sample_mean_mag'] =  header['MEANABSR'] if 'MEANABSR' in header else np.nan

        return _with_wp(results[0])

    else:
        raise ValueError(f"Unknown reference type: {type}")


def process_estimator_2ponly(result: dict, reference_info, base_dir: str,):
    if 'rp' in result and 'wp' in result and 'cov' in result:
        pass
    else:
        rp, wp, cov = result['data'].get_corr(return_sep=True, return_cov=True, mode='wp')
        result['rp'] = rp
        result['wp'] = wp
        result['cov'] = cov
        del result['data'] # done with it, leaving tons of these in memory is problematic on the login node 

    # A diagnostic
    #corr = cov / np.outer(np.sqrt(np.diag(cov)), np.sqrt(np.diag(cov)))
    #off_diag_elements = corr[~np.eye(corr.shape[0], dtype=bool)]
    #mean_off_diag = np.mean(off_diag_elements)
    #result['mean_off_diag'] = mean_off_diag

    if 'sample_mean_mag' in result:
        pass
    else:
        cen = '_CEN' if result['params'].get('centrals', False) else ''
        subsamp_file = os.path.join(base_dir, f"BGS_BRIGHT{cen}_mag{result['params'].get('mag_range')}_{result['params'].get('sample_type')}_clustering.dat.fits")
        header = fitsio.read_header(subsamp_file, ext='LSS') # There are more statistics I stored here if needed
        if 'MEANABSR' not in header:
            print("WARNING: MEANABSR not found in header, setting sample_mean_mag to NaN")
        result['sample_mean_mag'] =  header['MEANABSR'] if 'MEANABSR' in header else np.nan
        
    # Get total best fit bias b
    # Only use the final 8 rp values if its too long
    rp = result['rp']
    wp = result['wp']
    cov = result['cov']
    if len(rp) > 8:
        rp = rp[-8:]
        wp = wp[-8:]
        cov = cov[-8:, -8:]

    ref_wp = (reference_info['rp'], reference_info['wp'], reference_info['cov'])
    bias_info = get_bias_closedform(ref_wp, (rp, wp, cov))
    result['bias'] = bias_info[0] # b
    result['bias_err_up'] = bias_info[1] 
    result['bias_err_down'] = bias_info[2]
    result['chisqr'] = bias_info[3]
    

def process_estimator(result: dict, reference_info, base_dir: str, mag_correction: str):
    if 'rp' in result and 'wp' in result and 'cov' in result:
        pass
    else:
        rp, wp, cov = result['data'].get_corr(return_sep=True, return_cov=True, mode='wp')
        result['rp'] = rp
        result['wp'] = wp
        result['cov'] = cov
        del result['data'] # done with it, leaving tons of these in memory is problematic on the login node 

    # Trim measured rp bins to those matching the reference's rp bins (e.g. Cen+Sat measured from 0.1 Mpc)
    ref_rp = np.asarray(reference_info['rp'])
    if len(result['rp']) != len(ref_rp):
        rp_all = np.asarray(result['rp'])
        keep = np.array([np.any(np.isclose(r, ref_rp, rtol=1e-2)) for r in rp_all])
        if keep.sum() != len(ref_rp):
            raise ValueError(f"Could not match measured rp bins to reference rp bins ({keep.sum()} matched, expected {len(ref_rp)}).")
        result['rp'] = rp_all[keep]
        result['wp'] = np.asarray(result['wp'])[keep]
        result['cov'] = np.asarray(result['cov'])[np.ix_(keep, keep)]

    if 'sample_mean_mag' in result and 'third_property_mean' in result:
        pass
    else:
        cen = '_CEN' if result['params'].get('centrals', True) else ''
        subsamp_file = os.path.join(base_dir, f"BGS_BRIGHT{cen}_mag{result['params'].get('mag_range')}_{result['params'].get('sample_type')}_{result['params'].get('third_property')}{result['params'].get('third_property_range')}_clustering.dat.fits")
        header = fitsio.read_header(subsamp_file, ext='LSS') # There are more statistics I stored here if needed
        result['sample_mean_mag'] =  header['MEANABSR']
        result['third_property_mean'] = header.get('MEANPROP', np.nan)

    q = result['params'].get('sample_type') == 'Q'
    if mag_correction == 'spline':
        b_m = get_magbias_forglobal_fromsaved(result['sample_mean_mag'], q, useSpline=True)
    elif mag_correction == 'linear':
        b_m = get_magbias_forglobal_fromsaved(result['sample_mean_mag'], q, useSpline=False)
    elif mag_correction == 'none':
        b_m = 1.0
    elif mag_correction == 'local_lininterp':
        b_m = get_magbias_forlocal_savedlininterp(result['sample_mean_mag'], result['params'].get('mag_range'), q)
    elif mag_correction == 'local_line':
        b_m = get_magbias_forlocal_savedline(result['sample_mean_mag'], result['params'].get('mag_range'), q)
    elif mag_correction == 'spline_localpin':
        # Need to "move" the spline down so it is pinned to 1.0 at this sample's reference's mean mag.
        # If the sample's mean mag is exactly it's references, then b_m must be 1.0
        # Otherwise, basically use the result from the moved spline
        b_spline_sample = get_magbias_forglobal_fromsaved(result['sample_mean_mag'], q, useSpline=True)
        b_spline_reference = get_magbias_forglobal_fromsaved(reference_info['sample_mean_mag'], q, useSpline=True)
        b_m = b_spline_sample - b_spline_reference + 1.0 # Distance above/below the reference's bias on the spline (plus 1)
        
        #b_m_compare = get_magbias_forlocal_savedline(result['sample_mean_mag'], result['params'].get('mag_range'), q)
        #print(f"b_m (spline_localpin): {b_m}, b_m_compare (local_line): {b_m_compare}")
    elif mag_correction == 'linear_localpin':
        b_linear_sample = get_magbias_forglobal_fromsaved(result['sample_mean_mag'], q, useSpline=False)
        b_linear_reference = get_magbias_forglobal_fromsaved(reference_info['sample_mean_mag'], q, useSpline=False)
        b_m = b_linear_sample - b_linear_reference + 1.0 # Distance above/below the reference's bias on the linear (plus 1)

    result['b_m'] = b_m

    # Get total best fit bias b
    ref_wp = (reference_info['rp'], reference_info['wp'], reference_info['cov'])
    bias_info = get_bias_closedform(ref_wp, (result['rp'], result['wp'], result['cov']))
    result['bias'] = bias_info[0] # b
    result['bias_err_up'] = bias_info[1] 
    result['bias_err_down'] = bias_info[2]
    result['chisqr'] = bias_info[3]

    # b^2 = b_p^2 + b_m^2, divide out the contribution from b_m to get b_p
    result['b_p'] = result['bias'] / b_m
    result['b_p_err_up'] = result['bias_err_up'] / b_m
    result['b_p_err_down'] = result['bias_err_down'] / b_m
    

def process_allcounts_from_disk(base_dir, pattern, reference_type):
    """
    Like load_allcounts_from_disk, but process the loaded data immediately and discards the TwoPointEstimator.

    Args:
        base_dir (str): The top-level directory to start the search from.

    Returns:
        list: A list of dictionaries. Each dictionary has 1 key:
              'params': A dictionary of metadata parsed from the filename.
    """
    processed_results = []

    for root, _, files in os.walk(base_dir):
        for file in files:
            match = pattern.match(file)
            if match:
                full_path = os.path.join(root, file)
                params = match.groupdict()

                # Default sample_type to 'ALL' if not present in filename
                if params.get('sample_type') is None:
                    params['sample_type'] = 'ALL'

                params['centrals'] = '_CEN' in file

                try:
                    # Load the TwoPointEstimator object
                    estimator = TwoPointEstimator.load(full_path)
                    obj = {
                        'params': params,
                        'data' : estimator
                    }
                    if reference_type == 'MAG DEPENDENT 5-30 v0.4':
                        magrange = params.get('mag_range')
                        sample_type = params.get('sample_type')
                        refinfo = get_reference_info(reference_type, magrange, sample_type)
                        if refinfo is None:
                            print(f"  -> No reference info found for magrange={magrange}, sample_type={sample_type}. Skipping {full_path}.")
                            continue
                        process_estimator(obj, refinfo, base_dir, 'none')
                    else:
                        process_estimator(obj, get_reference_info(reference_type), base_dir, 'none')

                    processed_results.append(obj)
                except Exception as e:
                    print(f"  -> Failed to load {full_path}: {e}")

    print(f"\nFinished processing all counts from disk. Processed {len(processed_results)} files.")
    return processed_results
        

def load_allcounts_from_disk(base_dir, pattern):
    """
    Recursively searches for and loads all 'allcounts*.npy' files from a base directory.

    Parses metadata from the filenames and returns a list of dictionaries, 
    each containing the loaded data and its associated parameters.

    Args:
        base_dir (str): The top-level directory to start the search from.

    Returns:
        list: A list of dictionaries. Each dictionary has two keys:
              'params': A dictionary of metadata parsed from the filename.
              'data': The loaded TwoPointEstimator object.
    """

    loaded_results = []
    print(f"Searching for allcounts files in: {base_dir}")

    if not os.path.isdir(base_dir):
        print(f"Error: Base directory not found: {base_dir}")
        return []

    for root, _, files in os.walk(base_dir):
        for file in files:

            match = pattern.match(file)

            if match:
                full_path = os.path.join(root, file)
                params = match.groupdict()

                # Default sample_type to 'ALL' if not present in filename
                if params.get('sample_type') is None:
                    params['sample_type'] = 'ALL'

                if '_CEN' in file:
                    params['centrals'] = True
                else:
                    params['centrals'] = False

                if len(loaded_results) < 5:
                    print(f"Found and loading: {file}")
                try:
                    # Load the TwoPointEstimator object
                    estimator = TwoPointEstimator.load(full_path)
                    loaded_results.append({
                        'params': params,
                        'data': estimator
                    })
                except Exception as e:
                    print(f"  -> Failed to load {full_path}: {e}")

    print(f"\nFinished search. Loaded {len(loaded_results)} files.")
    return loaded_results


def wp_thresholds(loaded_results, weight_type):
    """
    Plots wp(rp) for a list of loaded clustering results for a specific weight type.

    Creates a figure for each unique magnitude threshold.
    Choose ALL, SF, Q or any combination of them.

    Args:
        loaded_results (list): The list of dictionaries produced by
                               load_allcounts_from_disk.
        weight_type (str): The specific weight type to plot (e.g., 'WEIGHT_FKP_V1').
    """

    sdss_magbins = [19.5, 20.5, 21, 21.5, 22]
    colors = ['blue', 'limegreen', 'k', 'r', 'magenta']
    colors2 = ['blue', 'limegreen', 'k', 'r', 'magenta']

    # Filter results by the specified weight type, only mag_thresh entries, only ALL sample type
    filtered_results = [
        res for res in loaded_results
        if res['params']['weights'] == weight_type
        and res['params']['mag_thresh'] is not None
        and res['params']['sample_type'] == 'ALL'
    ]

    if not filtered_results:
        print(f"No threshold results found for weight_type='{weight_type}'.")
        return

    print(f"Plotting threshold results for weight_type='{weight_type}'")

    # Group results by magnitude threshold
    results_by_thresh = {}
    for result in filtered_results:
        thresh = result['params']['mag_thresh']
        if thresh not in results_by_thresh:
            results_by_thresh[thresh] = []
        results_by_thresh[thresh].append(result)

    # Sort thresholds numerically
    sorted_thresholds = sorted(results_by_thresh.keys(), key=float)

    fig, ax = plt.subplots(figsize=(5, 4))
    #fig.suptitle(f'wp(rp) by Mag Threshold', fontsize=16)

    for i, thresh in enumerate(sorted_thresholds):
        results = results_by_thresh[thresh]
        # Sort from low zmax to high zmax
        results.sort(key=lambda x: float(x['params']['zmax']))

        # There should typically be one result per threshold, but we loop just in case there are multiple (e.g., different rp bins, nran, zmax, etc)
        markers = ['o', '.']  # Different markers for multiple entries with the same threshold
        for j, item in enumerate(results):
            params = item['params']
            estimator = item['data']
            c = colors[i % len(colors)]
            marker = markers[j % len(markers)]

            if int(params['njack']) > 0:
                rp, wp, cov = estimator.get_corr(return_sep=True, return_cov=True, mode='wp')
                wp_err = np.sqrt(np.diag(cov))
            else:
                rp, wp = estimator.get_corr(return_sep=True, mode='wp')
                wp_err = None

            label = f"$M_r$ < -{thresh} (z<{params['zmax']})"
           # if marker == '.':
            ax.errorbar(rp, wp, yerr=wp_err, label=label, fmt=marker, markersize=3,capsize=3, alpha=0.8, color=c)

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(0.1, 35)
    ax.set_xlabel(r'$r_p$ [Mpc/h]')
    ax.set_ylabel(r'$w_p(r_p)$')

    # Legend 1: colors = magnitude thresholds
    color_handles = [ ]
    for i, thresh in enumerate(sorted_thresholds):
        color_handles.append(Line2D([0], [0], color=colors[i % len(colors)], lw=2, label=f'$M_r$ < -{thresh}'))
    # Legend 2: symbols = BGS vs SDSS
    symbol_handles = [
        Line2D([0], [0], marker='o', color='gray', lw=0, label='BGS 17.6 fluxlim'),
        Line2D([0], [0], marker='.', color='gray', lw=0, label='BGS 19.5 fluxlim'),
    ]
    leg1 = ax.legend(handles=color_handles, fontsize=11, loc='lower left')
    ax.add_artist(leg1)  # keep first legend when adding second
    ax.legend(handles=symbol_handles, fontsize=11, loc='upper right')

    plt.tight_layout()


def compare_wp_thresholds_to_sdss(loaded_results, weight_type, savedata=False):
    """
    Plots wp(rp) for a list of loaded clustering results for a specific weight type.

    Creates a figure for each unique magnitude threshold.
    Choose ALL, SF, Q or any combination of them.

    Args:
        loaded_results (list): The list of dictionaries produced by
                               load_allcounts_from_disk.
        weight_type (str): The specific weight type to plot (e.g., 'WEIGHT_FKP_V1').
    """

    sdss_magbins = [19.5, 20.5, 21, 21.5, 22]
    colors = ['blue', 'limegreen', 'k', 'r', 'magenta']
    colors2 = ['blue', 'limegreen', 'k', 'r', 'magenta']

    # Filter results by the specified weight type, only mag_thresh entries, only ALL sample type
    filtered_results = [
        res for res in loaded_results
        if res['params']['weights'] == weight_type
        and res['params']['mag_thresh'] is not None
        and res['params']['sample_type'] == 'ALL'
    ]

    if not filtered_results:
        print(f"No threshold results found for weight_type='{weight_type}'.")
        return

    print(f"Plotting threshold results for weight_type='{weight_type}'")

    # Group results by magnitude threshold
    results_by_thresh = {}
    for result in filtered_results:
        thresh = result['params']['mag_thresh']
        if thresh not in results_by_thresh:
            results_by_thresh[thresh] = []
        results_by_thresh[thresh].append(result)

    # Sort thresholds numerically
    sorted_thresholds = sorted(results_by_thresh.keys(), key=float)

    fig, ax = plt.subplots(figsize=(5, 4))
    #fig.suptitle(f'wp(rp) by Mag Threshold', fontsize=16)

    for i, thresh in enumerate(sorted_thresholds):
        results = results_by_thresh[thresh]
        # Sort from low zmax to high zmax
        results.sort(key=lambda x: float(x['params']['zmax']))

        # There should typically be one result per threshold, but we loop just in case there are multiple (e.g., different rp bins, nran, zmax, etc)
        markers = ['v', '.', 'o']  # Different markers for multiple entries with the same threshold
        for j, item in enumerate(results):
            params = item['params']
            estimator = item['data']
            c = colors[i % len(colors)]
            marker = markers[j % len(markers)]

            if int(params['njack']) > 0:
                rp, wp, cov = estimator.get_corr(return_sep=True, return_cov=True, mode='wp')
                wp_err = np.sqrt(np.diag(cov))
            else:
                rp, wp = estimator.get_corr(return_sep=True, mode='wp')
                wp_err = None

            if marker == '.':
                print(params['mag_thresh'] )
                save_plot_data(20, f"bgs_{thresh}", rp, wp, yerr=wp_err) if savedata else None

                if params['mag_thresh'] == "19.52":
                    wp = wp * 0.398  # 0.4 dex shift down
                if params['mag_thresh'] == "20.64":
                    wp = wp * 0.630 # 0.2 dex shift down
                ax.errorbar(rp, wp, yerr=wp_err, fmt='o', markerfacecolor=c, markeredgecolor='k', markersize=4, capsize=5, ecolor='k', color=c)

    # SDSS Data
    from dataloc import PARAMS_SDSS_FOLDER
    #zehavi_bins = np.logspace(np.log10(0.13), np.log10(33), 13)
    zehavi_bins = [0.17, 0.27, 0.42, 0.67, 1.1, 1.7, 2.7, 4.2, 6.7, 10.6, 16.9, 26.8, 42.3]
    
    """
    for m in sdss_magbins:
        savedir = PARAMS_SDSS_FOLDER + f'sdss-thresh-{m:.1f}.csv'
        if not os.path.exists(savedir):
            print(f'File {savedir} not found')
            continue
        data = np.loadtxt(savedir, skiprows=1, dtype='float', delimiter=',')
        x = (zehavi_bins[:-1] + zehavi_bins[1:]) / 2
        print(np.shape(data))
        if np.shape(data)[0] == 11:
            x = x[1:]  # Skip first point for the faintest bin since it's not in the SDSS data I ripped
        plt.plot(x, data[:,1], '-', label=f'SDSS $M_r<-{m}$', color=colors2.pop(0), lw=2)
    """



    """
    0.17 2615  (491)  1028  (68)   586.2 (19.5) 455.7 (11.3) 366.1 (9.3) 307.0 (9.2) 322.5 (17.0) 313.3 (25.9) 294.3 (34.7)
    0.27 1189  (202)  731.7 (34.0) 402.9 (11.7) 296.9 (6.9)  264.3 (7.6) 228.5 (8.3) 231.1 (15.3) 230.2 (24.9) 221.5 (32.1)
    0.42 728.0 (96.3) 392.6 (17.1) 258.7 (6.7)  197.0 (5.1)  184.0 (6.6) 159.3 (7.2) 162.4 (12.8) 165.4 (21.1) 161.4 (27.6)
    0.67 491.4 (55.3) 228.6 (10.9) 163.2 (4.7)  134.1 (4.1)  128.6 (5.5) 110.4 (5.6) 114.6 (10.3) 118.3 (17.5) 114.7 (22.0)
    1.1 272.8  (23.2) 144.6 (6.4)  105.5 (3.0)  89.4  (3.3)  84.7  (4.3) 72.9 (4.2) 75.5 (7.7) 79.7 (13.2) 75.5 (16.5)
    1.7 154.4  (14.5) 94.3  (3.7)  68.9  (2.2)  61.1  (2.6)  59.4  (3.6) 49.8 (3.4) 50.6 (6.0) 53.8 (10.5) 48.6 (11.5)
    2.7 111.5  (10.4) 70.5  (2.7)  50.2  (2.1)  44.0  (2.3)  42.9  (3.3) 34.6 (2.9) 35.0 (4.7) 37.4 (7.8) 32.4 (7.7)
    4.2 94.5   (5.6)  48.6  (2.3)  35.5  (1.8)  31.2  (2.0)  30.9  (3.1) 24.6 (2.5) 24.2 (3.6) 25.9 (5.8) 19.7 (4.4)
    6.7 56.8   (3.8)  33.1  (1.8)  24.5  (1.6)  21.3  (1.8)  21.9  (2.7) 16.7 (2.4) 15.3 (2.9) 17.4 (4.5) 10.8 (2.8)
    10.6 35.1  (3.2)  20.9  (1.5)  15.3  (1.3)  13.7  (1.5)  14.6  (2.1) 10.7 (1.9) 9.20 (1.78) 10.6 (2.6) 6.35 (1.93)
    16.9 22.0  (2.2)  11.6  (1.2)  8.54  (0.94) 7.65  (1.07) 8.24  (1.32) 5.73 (1.28) 4.11 (1.29) 5.31 (1.42) 3.62 (1.34)
    26.8 11.4  (1.6)  6.04  (0.95) 4.11  (0.71) 4.09  (0.88) 4.88  (1.06) 2.82 (1.13) 1.81 (1.39) 3.56 (1.76) 2.14 (1.23)
    42.3 5.89  (1.21) 3.28  (0.64) 2.73  (0.54) 3.21  (0.70) 3.58  (0.85) 1.39 (0.91) 0.72 (1.24) 0.96 (1.02) 0.56 (1.26)
    """
    lw = 1
    zehavi_195 = np.array([307.0, 228.5, 159.3, 110.4, 72.9, 49.8, 34.6, 24.6, 16.7, 10.7, 5.73, 2.82, 1.39]) * 0.398
    zehavi_195_err = [9.2, 8.3, 7.2, 5.6, 4.2, 3.4, 2.9, 2.5, 2.4, 1.9, 1.28, 1.13, 0.91]
    plt.fill_between(zehavi_bins, np.array(zehavi_195) - np.array(zehavi_195_err), np.array(zehavi_195) + np.array(zehavi_195_err), color=colors2[0], alpha=0.2)
    plt.plot(zehavi_bins, zehavi_195, '-', color=colors2.pop(0), lw=lw)  
    save_plot_data(20, f"sdss_19.5", zehavi_bins, zehavi_195, yerr=zehavi_195_err) if savedata else None
    zehavi_20 = [366.1, 264.3, 184.0, 128.6, 84.7, 59.4, 42.9, 30.9, 21.9, 14.6, 8.24, 4.88, 3.58]
    zehavi_20_err = [9.3, 7.6, 6.6, 5.5, 4.3, 3.6, 3.3, 3.1, 2.7, 2.1, 1.32, 1.06, 0.85]
    #plt.plot(zehavi_bins, zehavi_20, '-', color=colors2.pop(0), lw=lw)
    zehavi_205 = np.array([455.7, 296.9, 197.0, 134.1, 89.4, 61.1, 44.0, 31.2, 21.3, 13.7, 7.65, 4.09, 3.21]) * 0.630
    zehavi_205_err = [11.3, 6.9, 5.1, 4.1, 3.3, 2.6, 2.3, 2.0, 1.8, 1.5, 1.07, 0.88, 0.70]
    plt.fill_between(zehavi_bins, np.array(zehavi_205) - np.array(zehavi_205_err), np.array(zehavi_205) + np.array(zehavi_205_err), color=colors2[0], alpha=0.2)
    plt.plot(zehavi_bins, zehavi_205, '-', color=colors2.pop(0), lw=lw)
    save_plot_data(20, f"sdss_20.5", zehavi_bins, zehavi_205, yerr=zehavi_205_err) if savedata else None
    zehavi_21 = [586.2, 402.9, 258.7, 163.2, 105.5, 68.9, 50.2, 35.5, 24.5, 15.3, 8.54, 4.11, 2.73]
    zehavi_21_err = [19.5, 11.7, 6.7, 4.7, 3.0, 2.2, 2.1, 1.8, 1.6, 1.3, 0.94, 0.71, 0.54]
    plt.fill_between(zehavi_bins, np.array(zehavi_21) - np.array(zehavi_21_err), np.array(zehavi_21) + np.array(zehavi_21_err), color=colors2[0], alpha=0.2)
    plt.plot(zehavi_bins, zehavi_21, '-', color=colors2.pop(0), lw=lw)
    save_plot_data(20, f"sdss_21", zehavi_bins, zehavi_21, yerr=zehavi_21_err) if savedata else None
    zehavi_215 = [1028, 731.7, 392.6, 228.6, 144.6, 94.3, 70.5, 48.6, 33.1, 20.9, 11.6, 6.04, 3.28]
    zehavi_215_err = [68, 34.0, 17.1, 10.9, 6.4, 3.7, 2.7, 2.3, 1.8, 1.5, 1.2, 0.95, 0.64]
    plt.fill_between(zehavi_bins, np.array(zehavi_215) - np.array(zehavi_215_err), np.array(zehavi_215) + np.array(zehavi_215_err), color=colors2[0], alpha=0.2)
    plt.plot(zehavi_bins, zehavi_215, '-', color=colors2.pop(0), lw=lw)
    save_plot_data(20, f"sdss_21.5", zehavi_bins, zehavi_215, yerr=zehavi_215_err) if savedata else None
    zehavi_22 = [2615, 1189, 728, 491, 272, 154, 111, 94.5, 56.8, 35.1, 22.0, 11.4, 5.89]
    zehavi_22_err = [491, 202, 96.3, 55.3, 23.2, 14.5, 10.4, 5.6, 3.8, 3.2, 2.2, 1.6, 1.21] 
    plt.fill_between(zehavi_bins, np.array(zehavi_22) - np.array(zehavi_22_err), np.array(zehavi_22) + np.array(zehavi_22_err), color=colors2[0], alpha=0.2)
    plt.plot(zehavi_bins, zehavi_22, '-', color=colors2.pop(0), lw=lw)
    save_plot_data(20, f"sdss_22", zehavi_bins, zehavi_22, yerr=zehavi_22_err) if savedata else None

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(0.1, 30)
    #ax.set_ylim(0.1, 3000)
    ax.set_xlabel(r'$r_p$ [Mpc/h]')
    ax.set_ylabel(r'$w_p(r_p)$')

    # Legend 1: colors = magnitude thresholds
    color_handles = [ ]
    for i, thresh in enumerate(sorted_thresholds):
        color_handles.append(Line2D([0], [0], color=colors[i % len(colors)], lw=2, label=f'$M_r$ < -{thresh} ({sdss_magbins[i]})'))
    # Legend 2: symbols = BGS vs SDSS
    symbol_handles = [
        #Line2D([0], [0], marker='v', color='gray', lw=0, label='BGS 17.6 fluxlim'),
        Line2D([0], [0], marker='o', color='gray', lw=0, label='BGS 19.5 fluxlim'),
        Line2D([0], [0], color='gray', lw=2, label='SDSS Zehavi+11'),
    ]
    leg1 = ax.legend(handles=color_handles, fontsize=10, loc='lower left')
    ax.add_artist(leg1)  # keep first legend when adding second
    ax.legend(handles=symbol_handles, fontsize=11, loc='upper right')

    # Add text above the 1st legend saying BGS and SDSS
    plt.text(0.22, 0.42, 'BGS (SDSS)', transform=ax.transAxes, fontsize=10, verticalalignment='top', horizontalalignment='left')

    plt.tight_layout()


def gmr_to_color(gmr):
    cmin = 0.3
    cmax = 1.0
    cmap = plt.get_cmap("seismic")   # or "RdBu", "turbo", "viridis"
    normalized = np.clip((gmr-cmin)/(cmax-cmin), 0, 1)
    rgb = cmap(normalized)[:3]
    return rgb


def plot_wp_mag_gmr(results_by_mag, reference_result):
    """
    Plots wp(rp) for a list of loaded clustering results for a specific weight type.

    Creates a figure for each unique magnitude ranges and plot everything found for that.
    """
    # Order by magnitude range 
    results_by_mag = dict(sorted(results_by_mag.items(), key=lambda x: float(x[0].split('to')[0])))

    assert len(results_by_mag) == 10
    fig, axes = plt.subplots(2, 5, figsize=(20, 8), sharex=True, sharey=False)
    axes = axes.flatten()
    idx = 0

    # Create one plot for each magnitude range
    for mag_range, results in results_by_mag.items():
        #fig.suptitle(f'$w_p(r_p)$ ({weight_type}) {mag_range.replace("to", " to ")}', fontsize=16)
        ax = axes[idx]
        idx += 1
        ax.set_title(f'{mag_range.replace("to", " to ")}')

        # Now for 'results', reduce it to the ones with 'gr_range' and order by the gr_range
        results = [r for r in results if 'gr_range' in r['params']]
        results.sort(key=lambda x: float(x['params']['gr_range'].split('to')[0]))  # Sort by the lower bound of gr_range

        cmap = plt.get_cmap("seismic")   # or "RdBu", "turbo", "viridis"
        c = 0.2
        for item in results:
            params = item['params']
            estimator = item['data']

            if int(params['njack']) > 0:
                rp, wp, cov = estimator.get_corr(return_sep=True, return_cov=True, mode='wp')
                wp_err = np.sqrt(np.diag(cov))
            else:
                rp, wp = estimator.get_corr(return_sep=True, mode='wp')
                wp_err = None

            gmr_min = float(params['gr_range'].split('to')[0])
            gmr_max = float(params['gr_range'].split('to')[1])

            label = f"g-r: {gmr_min:.2f} to {gmr_max:.2f}"
            ax.errorbar(rp, wp, yerr=wp_err, label=label, fmt='.', capsize=3, color=cmap(c))
            c += 0.16

        # Plot the reference
        if reference_result is not None:
            ref_rp, ref_wp, ref_cov = reference_result['data'].get_corr(return_sep=True, return_cov=True, mode='wp')
            ref_wp_err = np.sqrt(np.diag(ref_cov))
            ax.errorbar(ref_rp, ref_wp, yerr=ref_wp_err, label='Reference', capsize=3, color='black')

        #ax.set_ylim(3, 600)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim([2, 10])
        ax.set_xlabel(r'$r_p$ [Mpc/h]')
        ax.set_ylabel(r'$w_p(r_p)$')
        #ax.legend()

    plt.tight_layout()


def plot_wp_QSF_bins(loaded_results, weight_type):
    """
    Plots wp(rp) for a list of loaded clustering results for a specific weight type.

    Creates a figure for each unique magnitude range, with two subplots:
    one for Star-Forming (SF) samples and one for Quiescent (Q) samples.
    Different SERSIC cuts are shown in shades of blue and red respectively.

    Args:
        loaded_results (list): The list of dictionaries produced by
                               load_allcounts_from_disk.
        weight_type (str): The specific weight type to plot (e.g., 'WEIGHT_FKP_V1').
    """
    # Filter results by the specified weight type
    filtered_results = [res for res in loaded_results if res['params']['weights'] == weight_type]

    if not filtered_results:
        print(f"No results found for weight_type='{weight_type}'.")
        return

    print(f"Plotting results for weight_type='{weight_type}'")

    # Group results by magnitude range
    results_by_mag = {}
    for result in filtered_results:
        # Filter out 'ALL' sample types as requested
        if result['params']['sample_type'] == 'ALL':
            continue
        mag_range = result['params'].get('mag_range', 'all_magnitudes')
        if mag_range not in results_by_mag:
            results_by_mag[mag_range] = []
        results_by_mag[mag_range].append(result)

    # Create one plot for each magnitude range
    for mag_range, results in results_by_mag.items():
        fig, (ax_sf, ax_q) = plt.subplots(1, 2, figsize=(16, 8), sharey=True, sharex=True)
        fig.suptitle(f'Projected Correlation Function (Weights: {weight_type})\nMagnitude Range: {mag_range}', fontsize=18)

        # Separate results into SF and Q
        sf_results = sorted([r for r in results if r['params']['sample_type'] == 'SF'],
                            key=lambda x: x['params']['sersic'] or '')
        q_results = sorted([r for r in results if r['params']['sample_type'] == 'Q'],
                           key=lambda x: x['params']['sersic'] or '')

        # --- Plot SF (Blue) results ---
        if sf_results:
            # Create a colormap for different SERSIC values
            n_sersic_sf = len(sf_results)
            blue_shades = plt.cm.viridis(np.linspace(0.0, 1, n_sersic_sf))

            for i, item in enumerate(sf_results):
                params = item['params']
                estimator = item['data']
                color = blue_shades[i]

                if int(params['njack']) > 0:
                    rp, wp, cov = estimator.get_corr(return_sep=True, return_cov=True, mode='wp')
                    wp_err = np.sqrt(np.diag(cov))
                else:
                    rp, wp = estimator.get_corr(return_sep=True, mode='wp')
                    wp_err = None

                label = f"Sersic: {params['sersic'] or 'None'}"
                ax_sf.errorbar(rp, wp, yerr=wp_err, label=label, fmt='o', color=color, capsize=3, alpha=0.8)

        ax_sf.set_title('Star-Forming (SF)')
        ax_sf.set_xscale('log')
        ax_sf.set_yscale('log')
        ax_sf.set_xlabel(r'$r_p$ [Mpc/h]')
        ax_sf.set_ylabel(r'$w_p(r_p)$')
        ax_sf.grid(True, which="both", ls="--", alpha=0.5)
        ax_sf.legend()

        # --- Plot Q (Red) results ---
        if q_results:
            # Create a colormap for different SERSIC values
            n_sersic_q = len(q_results)
            red_shades = plt.cm.viridis(np.linspace(0.0, 1, n_sersic_q))

            for i, item in enumerate(q_results):
                params = item['params']
                estimator = item['data']
                color = red_shades[i]

                if int(params['njack']) > 0:
                    rp, wp, cov = estimator.get_corr(return_sep=True, return_cov=True, mode='wp')
                    wp_err = np.sqrt(np.diag(cov))
                else:
                    rp, wp = estimator.get_corr(return_sep=True, mode='wp')
                    wp_err = None

                label = f"Sersic: {params['sersic'] or 'None'}"
                ax_q.errorbar(rp, wp, yerr=wp_err, label=label, fmt='s', color=color, capsize=3, alpha=0.8)

        ax_q.set_title('Quiescent (Q)')
        ax_q.set_xscale('log')
        ax_q.set_xlabel(r'$r_p$ [Mpc/h]')
        ax_q.grid(True, which="both", ls="--", alpha=0.5)
        ax_q.legend()

        plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust layout to make room for suptitle
        plt.show()


def plot_weight_comparison(loaded_results, zmatch=True):
    """
    Compares wp(rp) for different weight types, holding all other parameters constant.
    If zmatch is True, only compares results with matching redshift ranges.

    Generates a plot for each combination of parameters (e.g., mag_range, sersic cut,
    sample type) that has been measured with more than one weight type.

    Args:
        loaded_results (list): The list of dictionaries produced by
                               load_allcounts_from_disk.
    """
    # Group results by all parameters except for 'weights'
    results_by_params = {}
    for res in loaded_results:
        p = res['params'].copy()
        # The weight type will be used for labeling, not for grouping
        p.pop('weights', None)
        # Create a stable key from the remaining parameters
        if zmatch:
            key = tuple(sorted(p.items()))
        else:
            # If not matching by redshift, remove zmin and zmax from the key
            p.pop('zmin', None)
            p.pop('zmax', None)
            key = tuple(sorted(p.items()))

        if key not in results_by_params:
            results_by_params[key] = []
        results_by_params[key].append(res)

    print(f"Found {len(results_by_params)} unique parameter combinations.")
    plots_made = 0

    # Iterate through the grouped results and plot comparisons
    for param_key, results_list in results_by_params.items():
        # Only make a plot if there's more than one weight type to compare
        if len(results_list) > 1:
            plots_made += 1
            fig, ax = plt.subplots(figsize=(8, 6))

            # Sort by weight name for consistent plotting
            results_list.sort(key=lambda x: x['params']['weights'])

            for i, item in enumerate(results_list):
                params = item['params']
                estimator = item['data']
                weight_type = params['weights']

                if int(params['njack']) > 0:
                    rp, wp, cov = estimator.get_corr(return_sep=True, return_cov=True, mode='wp')
                    wp_err = np.sqrt(np.diag(cov))
                else:
                    rp, wp = estimator.get_corr(return_sep=True, mode='wp')
                    wp_err = None

                ax.errorbar(rp, wp, yerr=wp_err, label=weight_type, fmt='o', capsize=3, alpha=0.8)

            # Create a descriptive title from the parameters
            param_dict = dict(param_key)
            title_parts = [
                f"Mag: {param_dict.get('mag_range', 'N/A')}",
                f"Type: {param_dict.get('sample_type', 'N/A')}",
            ]
            if 'third_property' in param_dict:
                title_parts.append(f"3rd: {param_dict.get('third_property', 'N/A')} {param_dict.get('third_property_range', 'N/A')}")
            ax.set_title("Weight Comparison: " + ", ".join(title_parts))
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xlabel(r'$r_p$ [Mpc/h]')
            ax.set_ylabel(r'$w_p(r_p)$')
            ax.grid(True, which="both", ls="--", alpha=0.5)
            ax.legend(title="Weight Type")
            plt.tight_layout()
            plt.show()

    if plots_made == 0:
        print("\nNo parameter sets found with more than one weight type. No comparison plots generated.")
    else:
        print(f"\nGenerated {plots_made} comparison plots.")



