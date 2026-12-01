import os

###################################################
# Information on where files are located
###################################################
ON_NERSC = 'NERSC_HOST' in os.environ 

#  /global/cfs/cdirs/desi/ == https://data.desi.lbl.gov/desi/

# This is the root folder of this repository; update it to your own path
BASE_FOLDER = '/mount/sirocco1/imw2293/GROUP_CAT/'
BASE_FOLDER = os.environ["HOME"] + '/' if ON_NERSC else BASE_FOLDER
REPO_FOLDER = BASE_FOLDER + 'SelfCalGroupFinder/'

# Subfolders
BIN_FOLDER = REPO_FOLDER + 'bin/'
PY_SRC_FOLDER = REPO_FOLDER + 'py/'
PARAMS_FOLDER = PY_SRC_FOLDER + 'parameters/'
PARAMS_SDSS_FOLDER = PARAMS_FOLDER + 'sdss/'
PARAMS_BGSY1_FOLDER = PARAMS_FOLDER + 'bgs_y1/'
PARAMS_BGSY3_FOLDER = PARAMS_FOLDER + 'bgs_y3/'
PARAMS_BGSY5_FOLDER = PARAMS_FOLDER + 'bgs_y5/'
OUTPUT_FOLDER = BASE_FOLDER + 'OUTPUT/' if not ON_NERSC else '/global/cfs/cdirs/desi/users/ianw89/private/OUTPUT/'
PAPER_PLOT_FOLDER = OUTPUT_FOLDER + 'A_PAPER_PLOTS/' # DR 1 Paper folder
DATA_FOLDER = BASE_FOLDER + 'DATA/' if not ON_NERSC else '/global/cfs/cdirs/desi/users/ianw89/private/DATA/'
SDSS_FOLDER = DATA_FOLDER + 'SDSS/'
BGS_IMAGES_FOLDER = DATA_FOLDER + 'BGS_IMAGES/'
BGS_Y1_FOLDER = DATA_FOLDER + 'BGS_IRON/'
BGS_FUJI_FOLDER = DATA_FOLDER + 'BGS_FUJI/'
BGS_Y3_FOLDER_KIBO = DATA_FOLDER + 'BGS_KIBO/'
BGS_Y3_FOLDER_LOA = DATA_FOLDER + 'BGS_LOA/'
BGS_Y5_FOLDER_MATTERHORN = DATA_FOLDER + 'BGS_MATTERHORN/'
SGA_FOLDER = DATA_FOLDER + 'SGA/'
LSAT_FOLDER = DATA_FOLDER + 'LSAT/'
#MXXL_DATA_DIR="/export/sirocco2/tinker/DESI/MXXL_MOCKS/"
MXXL_DATA_DIR=DATA_FOLDER + "MXXL/"
UCHUU_FILES_FOLDER="/export/sirocco2/tinker/DESI/UCHUU_MOCKS/"
K_CORR_PARAMETERS = PY_SRC_FOLDER + 'kcorr/parameters'

# Parameter Files
#################
WP_RADIAL_BINS_SDSS_FILE = PARAMS_SDSS_FOLDER + 'wp_rbins.dat'
WP_RADIAL_BINS_DESI_FILE = PARAMS_BGSY1_FOLDER + 'wp_rbins.dat'
WP_RADIAL_EDGE_DESI_FILE = PARAMS_BGSY1_FOLDER + 'wp_redges.dat'
HMF_T08_BOL_FILE = PARAMS_SDSS_FOLDER + 'hmf_t08_bolshoi.dat'
HMF_T08_P18_FILE = PARAMS_BGSY1_FOLDER + 'hmf_t08_p18.dat'
LSAT_LOOKUP_FILE = REPO_FOLDER + 'lsat_lookup.dat'
LSAT_OBSERVATIONS_FILE = 'Lsat_obs_to_use.dat'
LSAT_OBSERVATIONS_SDSS_FILE = PARAMS_SDSS_FOLDER + 'Lsat_SDSS_DnGMM.dat'
LSAT_OBSERVATIONS_SDSS_TRANSFORMED_FILE = PARAMS_BGSY1_FOLDER + 'Lsat_SDSS_DnGMM_MagTransformed.dat'
LSAT_RAW_2020_OBSERVATIONS_FILE = LSAT_FOLDER + 'LsatCat_2020.csv'
MOCK_FILE_FOR_POPMOCK = DATA_FOLDER + 'POPMOCK/' + 'hosthalo_z0.0_M1e10_Lsat.dat'

# write now we also use this for ICA
HALO_PCA1_DENSITY_FUNC_FILE = PARAMS_BGSY3_FOLDER + "halo_pca1_density_func.dat"
HALO_PCA2_DENSITY_FUNC_FILE = PARAMS_BGSY3_FOLDER + "halo_pca2_density_func.dat"
HALO_PCA3_DENSITY_FUNC_FILE = PARAMS_BGSY3_FOLDER + "halo_pca3_density_func.dat"
HALO_PCA4_DENSITY_FUNC_FILE = PARAMS_BGSY3_FOLDER + "halo_pca4_density_func.dat"

def get_gal_prop_density_func_file(sample: str, prop: str):
    base = PARAMS_BGSY3_FOLDER
    return base + f"gal_{sample.lower()}_{prop.lower()}_density_func.dat"
def get_gal_ica_density_func_file(model:str, i: int):
    base = PARAMS_BGSY3_FOLDER
    return base + f"gal_{model.lower()}_ica{i+1}_density_func.dat"
def get_gal_pca_density_func_file(model:str, i: int):
    base = PARAMS_BGSY3_FOLDER
    return base + f"gal_{model.lower()}_pca{i+1}_density_func.dat"


# Contains the pca model and the scaler
HALO_PCA_MODEL_FILE = PARAMS_BGSY3_FOLDER + "halo_pca_model.pkl" # built by pca_halo.ipynb notebook
HALO_PCA_MODEL_TEXT_FILE = PARAMS_BGSY3_FOLDER + "halo_pca_model.txt" # same info as the pkl but in text format for easy reading; built by pca_halo.ipynb notebook
HALO_ICA_MODEL_FILE = PARAMS_BGSY3_FOLDER + "halo_ica_model.pkl"
HALO_ICA_MODEL_TEXT_FILE = PARAMS_BGSY3_FOLDER + "halo_ica_model.txt"
GAL_PCA_MODEL_FILE = PARAMS_BGSY3_FOLDER + "gal_pca_model.pkl" # built by pca_gal.ipynb notebook
GAL_PCA_MODEL_TEXT_FILE = PARAMS_BGSY3_FOLDER + "gal_pca_model.txt" # same info as the pkl but in text format for easy reading; built by pca_gal.ipynb notebook

HALO_2P_MODEL_FILE = PARAMS_BGSY3_FOLDER + "halo_2p_model.pkl" # built by pca_halo.ipynb notebook
HALO_2P_MODEL_TEXT_FILE = PARAMS_BGSY3_FOLDER + "halo_2p_model.txt" # same info as the pkl but in text format for easy reading
GAL_2P_MODEL_FILE = PARAMS_BGSY3_FOLDER + "gal_2p_model.pkl" # built by pca_gal.ipynb notebook
GAL_2P_MODEL_TEXT_FILE = PARAMS_BGSY3_FOLDER + "gal_2p_model.txt" # same info as the pkl but in text format for easy reading; built by pca_gal.ipynb notebook

GAL_PCA_7P_M4_MODEL_TEXT_FILE = PARAMS_BGSY3_FOLDER + "gal_pca_7p_m4_model.txt" 
GAL_PCA_7P_M4_Q_MODEL_TEXT_FILE = PARAMS_BGSY3_FOLDER + "gal_pca_7p_m4_q_model.txt" 
GAL_PCA_7P_M4_SF_MODEL_TEXT_FILE = PARAMS_BGSY3_FOLDER + "gal_pca_7p_m4_sf_model.txt" 



# None of these got used in the end.
QUIESCENT_MODEL = PARAMS_BGSY1_FOLDER + "kmeans_quiescent_model.pkl" # made from Y1
QUIESCENT_MODEL_V1 = PARAMS_BGSY1_FOLDER + "kmeans_quiescent_model-v1.pkl" # made from Y1, but older analysis
QUIESCENT_MODEL_V2 = PARAMS_BGSY1_FOLDER + "kmeans_quiescent_model-v2.pkl" # made from SV3 

# OTHER NERSC PATHS
######################
NERSC_BGS_IRON_FASTSPECFIT_DIR = "/global/cfs/cdirs/desi/public/dr1/vac/dr1/fastspecfit/iron/v3.0/catalogs/"
NERSC_BGS_LOA_FASTSPECFIT_DIR = "/global/cfs/cdirs/desi/vac/dr2/fastspecfit/loa/v1.0/catalogs/"
FUJI_PHOTO_VAC_ROOT = "/global/cfs/cdirs/desi/public/edr/vac/edr/lsdr9-photometry/fuji/v2.1/"
IRON_PHOTO_VAC_ROOT = "/global/cfs/cdirs/desi/public/dr1/vac/dr1/lsdr9-photometry/iron/v1.1/"
LOA_PHOTO_VAC_ROOT = "/global/cfs/cdirs/desi/vac/dr2/lsdr9-photometry/loa/v1.0/"

# SDSS Data Files
#################
# These files were acquried from https://cosmo.nyu.edu/~tinker/GROUP_FINDER/SELFCAL_GROUPS/sdss_fluxlim_v1.0.dat
# They should have been built by Jeremy from the below DR7 NYU VAGC files
SDSS_v1_DAT_FILE = SDSS_FOLDER + 'sdss_fluxlim_v1.0.dat'
SDSS_v2_DAT_FILE = SDSS_FOLDER + 'sdss_fluxlim_v2.0.dat' # Built by me where DESI Y1 redshifts are added to SDSS missing ones
SDSS_v1_GALPROPS_FILE = SDSS_FOLDER + "sdss_galprops_v1.0.dat"
SDSS_v1_1_GALPROPS_FILE = SDSS_FOLDER + "sdss_galprops_v1.1.dat"
SDSS_v2_GALPROPS_FILE = SDSS_FOLDER + "sdss_galprops_v2.0.dat"
# Acquired from http://sdss.physics.nyu.edu/vagc-dr7/vagc2/object_catalog.fits
SDSS_DR7_OBJECT_FILE = SDSS_FOLDER + "object_catalog.fits"
# Acquired from http://sdss.physics.nyu.edu/vagc-dr7/vagc2/collisions/collisions.nearest.fits
SDSS_DR7_COLLISIONS_FILE = SDSS_FOLDER + "collisions.nearest.fits"
# Acquired from http://sdss.physics.nyu.edu/vagc-dr7/vagc2/object_sdss_spectro.fits    
SDSS_DR7_SPECTRO_FILE = SDSS_FOLDER + "object_sdss_spectro.fits"
# Acquired from http://sdss.physics.nyu.edu/vagc/flatfiles/object_sdss_imaging.fits.html
SDSS_DR7_IMAGING_FILE = SDSS_FOLDER + "object_sdss_imaging.fits"

SDSS_DR7B_ID_FILE = SDSS_FOLDER + "id.dr72bright34.dat"
SDSS_DR7B_LSS_FILE = SDSS_FOLDER + "lss.dr72bright34.dat"
SDSS_DR7B_PHOTO_FILE = SDSS_FOLDER + "photoinfo.dr72bright34.dat"

# TEST Data Files
#################
TEST_DAT_FILE = DATA_FOLDER + 'test_mini_fluxlim.dat'
TEST_GALPROPS_FILE = DATA_FOLDER + 'test_mini_galprops.dat'
TEST_VOL_DAT_FILE = DATA_FOLDER + 'test_mini_vol.dat'
TEST_VOL_GALPROPS_FILE = DATA_FOLDER + 'test_mini_vol_galprops.dat'


# Simulation Data Files
#######################
MXXL_FILE = MXXL_DATA_DIR + "weights_3pass.hdf5"
UCHUU_FILE = UCHUU_FILES_FOLDER + "BGS_LC_Uchuu.fits"

# SGA Data Files
################
SGA_FILE = SGA_FOLDER + "SGA-2020.fits"
SGA_MINI_FILE = SGA_FOLDER + "SGA-2020-MINI.fits"

# BGS SV3 DATA FILES
###################
BGS_SV3_ANY_FULL_FILE = '/global/cfs/cdirs/desi/survey/catalogs/SV3/LSS/fuji/LSScats/3.1/BGS_ANY_full.dat.fits' if ON_NERSC else BGS_FUJI_FOLDER + "BGS_ANY_full.dat.fits"
BGS_SV3_RAND_FILE = '/global/cfs/cdirs/desi/survey/catalogs/SV3/LSS/fuji/LSScats/3.1/BGS_ANY_X_full.ran.fits' if ON_NERSC else BGS_FUJI_FOLDER + "BGS_ANY_X_full.ran.fits" # X is 0 to 17
BGS_SV3_FASTSPEC_FILE = '/global/cfs/cdirs/desi/public/edr/vac/edr/fastspecfit/fuji/v3.2/catalogs/fastspec-fuji-sv3-bright.fits' if ON_NERSC else BGS_FUJI_FOLDER + "fastspec-fuji-sv3-bright.fits"
# TODO : NERSC locations
BGS_SV3_CLUSTERING_N_BRIGHT_FILE = BGS_FUJI_FOLDER + "BGS_BRIGHT_N_clustering.dat.fits"
BGS_SV3_CLUSTERING_S_BRIGHT_FILE = BGS_FUJI_FOLDER + "BGS_BRIGHT_S_clustering.dat.fits"
BGS_SV3_CLUSTERING_RAND_FILE = BGS_FUJI_FOLDER + "BGS_BRIGHT_N_X_clustering.ran.fits"
# These files are built
BGS_SV3_COMBINED_PHOTOMETRIC_CATALOG = BGS_FUJI_FOLDER + "targetphot-fuji-combined.fits"
IAN_BGS_SV3_MERGED_FILE = BGS_FUJI_FOLDER + "ian_BGS_SV3_merged.fits"
IAN_BGS_SV3_MERGED_NOY3_FILE = BGS_FUJI_FOLDER + "ian_BGS_SV3_merged_noY3.fits"
IAN_BGS_SV3_MERGED_FULL_FILE = BGS_FUJI_FOLDER + "ian_BGS_SV3_merged_full.fits"

# BGS Y1 DATA FILES (DR1)
###################
BGS_Y1_ANY_FULL_FILE = '/global/cfs/cdirs/desi/survey/catalogs/Y1/LSS/iron/LSScats/v1.5/BGS_ANY_full.dat.fits' if ON_NERSC else BGS_Y1_FOLDER + "BGS_ANY_full.dat.fits"
BGS_Y1_RAND_FILE = '/global/cfs/cdirs/desi/survey/catalogs/Y1/LSS/iron/LSScats/v1.5/BGS_ANY_X_full.ran.fits' if ON_NERSC else BGS_Y1_FOLDER + "BGS_ANY_X_full.ran.fits"
BGS_Y1_TILES_FILE = '/global/cfs/cdirs/desi/spectro/redux/iron/tiles-iron.csv' if ON_NERSC else BGS_Y1_FOLDER + "tiles-iron.csv"
# These files are built
BGS_Y1_FASTSPEC_FILE = BGS_Y1_FOLDER + "fastspec-iron-main-bright.fits"
BGS_Y1_COMBINED_PHOTOMETRIC_CATALOG = BGS_Y1_FOLDER + "targetphot-iron-combined.fits"
IAN_BGS_Y1_MERGED_FILE = BGS_Y1_FOLDER + "ian_BGS_merged.fits"

# BGS Y3 DATA FILES (DR2)
###################  # TODO switch to loa 2.1
BGS_Y3_ANY_FULL_FILE = '/global/cfs/cdirs/desi/survey/catalogs/DA2/LSS/loa-v1/LSScats/v1.1/BGS_ANY_full.dat.fits' if ON_NERSC else BGS_Y3_FOLDER_LOA + "BGS_ANY_full.dat.fits"
BGS_Y3_RAND_FILE = '/global/cfs/cdirs/desi/survey/catalogs/DA2/LSS/loa-v1/LSScats/v1.1/BGS_BRIGHT_X_full.ran.fits' if ON_NERSC else BGS_Y3_FOLDER_LOA + "BGS_BRIGHT_X_full.ran.fits"
BGS_Y3_TILES_FILE = '/global/cfs/cdirs/desi/spectro/redux/loa/tiles-loa.csv' if ON_NERSC else BGS_Y3_FOLDER_LOA + "tiles-loa.csv"
BGS_Y3_CLUSTERING_FILE = BGS_Y3_FOLDER_LOA + "BGS_BRIGHT_clustering.dat.fits"
BGS_Y3_CLUSTERING_RAND_FILE = '/global/cfs/cdirs/desi/survey/catalogs/DA2/LSS/loa-v1/LSScats/v1.1/BGS_BRIGHT_X_clustering.ran.fits' if ON_NERSC else BGS_Y3_FOLDER_LOA + "BGS_BRIGHT_X_clustering.ran.fits"
# These files are built
BGS_Y3_FASTSPEC_FILE = BGS_Y3_FOLDER_LOA + "fastspec-loa-main-bright.fits"
BGS_Y3_COMBINED_PHOTOMETRIC_CATALOG = BGS_Y3_FOLDER_LOA + "targetphot-loa-combined.fits"
IAN_BGS_Y3_MERGED_FILE_KIBO = BGS_Y3_FOLDER_KIBO + "ian_BGS_Y3_merged.fits"
IAN_BGS_Y3_MERGED_FILE_LOA = BGS_Y3_FOLDER_LOA + "ian_BGS_Y3_merged.fits"
IAN_BGS_Y3_MERGED_FILE_LOA_SV3CUT = BGS_Y3_FOLDER_LOA + "ian_BGS_Y3_merged-sv3cut.fits"

# BGS Y5 DATA FILES (DR3)
###########################
BGS_Y5_ANY_FULL_FILE = '/global/cfs/cdirs/desi/survey/catalogs/DA3/LSS/loa-v1/LSScats/v1.1/BGS_ANY_full.dat.fits' if ON_NERSC else BGS_Y5_FOLDER_MATTERHORN + "BGS_ANY_full.dat.fits"

# DESI LEGACY SURVEY PHOTOZ SWEEPS FILES
##################################
# These are constructed from the sweeps because the sweeps are big. Use photoz.py to build them.
IAN_PHOT_Z_FILE = BGS_IMAGES_FOLDER + "IAN_PHOTZ_MATCHES.pkl"
IAN_PHOT_Z_FILE_NOSPEC = BGS_IMAGES_FOLDER + "IAN_PHOTZ_MATCHES_NS_NOSPEC.pkl"
IAN_PHOT_Z_FILE_WSPEC = BGS_IMAGES_FOLDER + "IAN_PHOTZ_MATCHES_NS_WSPEC.pkl"
BRICKS_TO_SKIP_S_FILE = BGS_IMAGES_FOLDER + "BRICKS_TO_SKIP.pkl"
BRICKS_TO_SKIP_N_FILE = BGS_IMAGES_FOLDER + "BRICKS_TO_SKIP_N.pkl"

# SV3 DERIVED AUXILERY FILES
############################
NEIGHBOR_ANALYSIS_SV3_BINS_FILE = OUTPUT_FOLDER + 'BGS_cic_binned_data.pkl'
NEIGHBOR_ANALYSIS_SV3_BINS_SMOOTHED_FILE = OUTPUT_FOLDER + 'BGS_cic_smoothed_binned_data.pkl'
NEIGHBOR_ANALYSIS_SV3_BINS_FILE_V2 = OUTPUT_FOLDER + 'BGS_cic_binned_data_v2.pkl'
NEIGHBOR_ANALYSIS_SV3_BINS_SMOOTHED_FILE_V2 = OUTPUT_FOLDER + 'BGS_cic_smoothed_binned_data_v2.pkl'
NEIGHBOR_ANALYSIS_MXXL_BINS_FILE = OUTPUT_FOLDER + 'MXXL_cic_binned_data.pkl'

# MXXL DERIVED AUXILERY FILES
#############################
# This file is BUILT by running code in the MXXL_study.ipynb notebook
IAN_MXXL_LOST_APP_TO_Z_FILE = BGS_Y1_FOLDER + "mxxl_lost_appmag_to_z_map.dat"
# This file is BUILT by running code in the MXXL_study.ipynb notebook
MXXL_PROB_OBS_FILE = OUTPUT_FOLDER + "prob_obs.npy"
MXXL_ABS_MAG_R_FILE = OUTPUT_FOLDER + "mxxl_abs_mag_r_mine.npy"

# BGS DERIVED AUXILERY FILES
###############################
# needed for python wrapper to work
BGS_Y3_LOST_APP_TO_Z_FILE = BGS_Y1_FOLDER + "bgsy3_lost_appmag_to_z_map.dat"
BGS_Y3_LOST_APP_AND_ZPHOT_TO_Z_FILE = BGS_Y1_FOLDER + "bgsy3_lost_appmag_zphot_to_z_map.dat"
BGS_Y3_DN4000_LOOKUP_FILE = BGS_Y3_FOLDER_LOA + "bgsy3_dn4000_lookup.pkl"
BGS_Y3_KCORR_LOOKUP_FILE = BGS_Y3_FOLDER_LOA + "bgsy3_kcorr_lookup.pkl"

# not required; these are built from emcee chains to give systematic error bar estimates
FSAT_VALUES_FROM_LOGS = OUTPUT_FOLDER + "fsat_values_from_log.npy"
LHMR_VALUES_FROM_LOGS = OUTPUT_FOLDER + "lhmr_values_from_log.npy"
LSAT_VALUES_FROM_LOGS = OUTPUT_FOLDER + "lsat_values_from_log.npy"
# Note: backup versions of these exist for the July Y1 analysis; same name with ~ at end

# OTHER AUXILIARY FILES
###############################
LUM_DIST_CACHE = OUTPUT_FOLDER + "ld_cache.npz" # This is built by the LuminosityDistanceCache class in distances.py

# RANDOMS FILES MATCHING OUR FOOTPRINTS
#######################################
# ##### SV3 (FUJI) Randoms #####
# These versions of randoms are for use with unweighted clustering where the untargeted galaxies have been assigned redshifts somehow
MY_RANDOMS_SV3 = OUTPUT_FOLDER + "randoms_df_sv3.pkl"
MY_RANDOMS_SV3_20 = OUTPUT_FOLDER + "randoms_df_sv3_20.pkl"
MY_RANDOMS_SV3_MINI = OUTPUT_FOLDER + "randoms_df_sv3_mini.pkl"
MY_RANDOMS_SV3_MINI_20 = OUTPUT_FOLDER + "randoms_df_sv3_mini_20.pkl"

# Clustering versions of randoms have weights from the LSS team. Meant for use with PIP weighted clustering
MY_RANDOMS_SV3_CLUSTERING = OUTPUT_FOLDER + "randoms_df_sv3_clustering.pkl"
MY_RANDOMS_SV3_CLUSTERING_20 = OUTPUT_FOLDER + "randoms_df_sv3_clustering_20.pkl"
MY_RANDOMS_SV3_CLUSTERING_MINI = OUTPUT_FOLDER + "randoms_df_sv3_clustering_mini.pkl"
MY_RANDOMS_SV3_CLUSTERING_MINI_20 = OUTPUT_FOLDER + "randoms_df_sv3_clustering_mini_20.pkl"

# ##### Y3 cut to SV3 10p footprint ######
# Clustering versions of randoms have weights from the LSS team. Meant for use with PIP weighted clustering
MY_RANDOMS_Y3_LIKESV3_CLUSTERING = OUTPUT_FOLDER + "randoms_df_y3likesv3_clustering.pkl"
MY_RANDOMS_Y3_LIKESV3_CLUSTERING_20 = OUTPUT_FOLDER + "randoms_df_y3likesv3_clustering_20.pkl"
MY_RANDOMS_Y3_LIKESV3_CLUSTERING_MINI = OUTPUT_FOLDER + "randoms_df_y3likesv3_clustering_mini.pkl"
MY_RANDOMS_Y3_LIKESV3_CLUSTERING_MINI_20 = OUTPUT_FOLDER + "randoms_df_y3likesv3_clustering_mini_20.pkl"

RANDOMS_Y1_0_WITHMYNTILE = OUTPUT_FOLDER + "randoms_df_y1iron_mini.pkl"

RANDOMS_Y3_0_WITHMYNTILE = OUTPUT_FOLDER + "randoms_df_y3loa_mini.pkl"

# CUSTOM CLUSTERING RESULTS DIRECTORY
#######################################################

CUSTOM_CLUSTERING_RESULTS_FOLDER = "/global/cfs/cdirs/desi/users/ianw89/clustering/"
CUSTOM_CLUSTERING_RESULTS_FOLDER_NEW = "/global/cfs/cdirs/desi/users/ianw89/newclustering/"
