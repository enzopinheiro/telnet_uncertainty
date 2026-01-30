from calendar import monthrange
import os
import h5py
import torch
import numpy as np
import random
import inspect
import pandas as pd
import xarray as xr
import cartopy.crs as ccrs
import cartopy.io.shapereader as shpreader
from math import ceil
from itertools import product
from copy import deepcopy
from typing import Dict, List, Union
from cartopy.feature import ShapelyFeature
from shapely import geometry
from scipy.signal import detrend
from torch.utils.data import Dataset

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print (DEVICE)

# Dir paths
currdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
utils_dir = f'{currdir}/utilities'
exp_data_dir = f'{currdir}/data'
if not os.path.exists(exp_data_dir):
    os.mkdir(exp_data_dir)
exp_data_pt_dir = f'{exp_data_dir}/models'
if not os.path.exists(exp_data_pt_dir):
    os.mkdir(exp_data_pt_dir)
exp_results_dir = f'{currdir}/results'
if not os.path.exists(exp_results_dir):
    os.mkdir(exp_results_dir)

## Shapefiles
shp_ce = shpreader.Reader(f'{utils_dir}/shape_ce/UFE250GC_SIR.shp')
shp_ce_feature = ShapelyFeature(shp_ce.geometries(), ccrs.PlateCarree())
for f in shp_ce.records():
    a = (f.geometry)
x_, y_ = a.exterior.coords.xy
points_ce = geometry.Polygon([(a, s) for a, s in zip(x_, y_)])

# Functions
def get_search_matrix():

    # Hyperparameters
    nunits = [1024, 512]  #  
    dropout = [0.1, 0.05]  # 
    latent_units = [256, 128]
    epochs = [20, 100]  # 
    kl_weight = [1e-3, 1e-4]  # 
    learning_rate = [1e-3, 5e-3]  # 
    batch_sizes = [1, 8]
    nfeats = [5, 3]  #  
    time_steps = [3, 2, 1]  #  
    lead = [6]
    nmembs = [20, 40]

    search_matrix = list(product(nunits, dropout, latent_units, epochs, learning_rate, kl_weight, batch_sizes, nfeats, time_steps, lead, nmembs))

    return search_matrix

def get_cmip6_names():

    # Models that forecast the geopotential height for the whole globe
    models = ['CanESM5-CanOE', 'CMCC-CM2-HR4', 'CMCC-ESM2', 'EC-Earth3-AerChem',
              'INM-CM5-0', 'MPI-ESM1-2-HR', 'MPI-ESM1-2-LR', 'ACCESS-CM2',
              'CAMS-CSM1-0', 'CNRM-CM6-1-HR', 'FGOALS-f3-L',
              'GFDL-ESM4', 'HadGEM3-GC31-LL', 'IPSL-CM6A-LR', 'MIROC6',
              'MIROC-ES2L', 'MRI-ESM2-0', 'UKESM1-0-LL']  
    
    return models

def get_indices_names():
    
    idcs_list = ['oni', 'pdo', 'atn-sst', 'ats-sst', 'atl-sst', 'sasdi', 'iobw', 'iod'] # 'ao', 'aao', 'psa1', 'psa2', 'nao', 'pna']
    
    return idcs_list

def read_input_data():

    root_datadir = os.getenv('TELNET_DATADIR')
    if root_datadir is None:
        raise ValueError('Environment variable TELNET_DATADIR is not set.')
    cmip6_dir = f'{root_datadir}/numerical_models_data/cmip6/'
    era5_dir = f'{root_datadir}/era5/'

    idcs_list = get_indices_names()
    indices_cmip6 = read_cmip6_indices_data('1851-01-01', '2013-12-01', cmip6_dir+'/climate_indices')
    indices_era5 = read_indices_data('1941-01-01', '2023-12-01', era5_dir, indices=idcs_list, institute='_1941-2023').to_xarray()
    indices_era5 = indices_era5.to_array("index_name", name="index").assign_coords(index_name=list(indices_era5.keys())).transpose('time', 'index_name').expand_dims({'model': ['ERA5']}).to_dataset()
    indices = xr.concat([indices_cmip6, indices_era5], dim='model')
    # indices = indices_era5.transpose('time', 'model', 'index_name')

    pcp_era5 = read_era5_pcp_data(era5_dir, mask_ocean=True, period=('1940-01-01', '2024-01-01')).expand_dims({'model': ['ERA5']})
    pcp = pcp_era5.transpose('time', 'model', 'lat', 'lon')
    pcp_cmip6 = read_cmip6_pcp_data(cmip6_dir, mask_ocean=True, period=('1850-01-01', '2014-12-01'))
    pcp = xr.concat([pcp_cmip6, pcp_era5], dim='model').transpose('time', 'model', 'lat', 'lon')

    cov_date_s = ('1941-01-01', '2023-12-01')
    auto_date_s = ('1940-12-01', '2024-01-01')
    pred_date_s = ('1940-12-01', '2024-01-01')
    sa_bounds = ((13, -56.75), (-83, -33.25))
    # ce_bounds = ((-1.75, -8.5), (-42.75, -36.))  # ERA5
    
    X = {'auto': deepcopy(pcp['pr']), 'cov': deepcopy(indices['index'])}
    Y = deepcopy(pcp['pr'])

    Xdm = prepare_X_data(X, auto_date_s, cov_date_s, 
                         cov_bounds=((None, None), (None, None)), 
                         auto_bounds=sa_bounds)

    Ydm = prepare_Y_data(Y, pred_date_s, region_bounds=sa_bounds)

    return Xdm, Ydm

def read_dl_models_data(init_month, Ylat, Ylon):

    months_str = {1: 'jan', 2: 'feb', 3: 'mar', 4: 'apr', 5: 'may', 6: 'jun', 
                  7: 'jul', 8: 'aug', 9: 'sep', 10: 'oct', 11: 'nov', 12: 'dec'}
    
    root_datadir = os.getenv('TELNET_DATADIR')
    if root_datadir is None:
        raise ValueError('Environment variable TELNET_DATADIR is not set.')
    dynmodel_dir = f'{root_datadir}/deeplearning_models_data/{months_str[init_month]}/'
    
    models = ['climax']
    models_totals = []
    for model in models:
        model_name = [i for i in os.listdir(dynmodel_dir) if i.startswith(f'pr_seasonal_{model}')][0]
        ds = xr.open_dataset(f'{dynmodel_dir}/{model_name}')
        ds.coords['lon'] = (ds.coords['lon'] + 180) % 360 - 180
        ds = ds.sortby(ds.lon)
        pcp = ds['Ypred'].reindex(lat=ds.lat[::-1])
        pcp = pcp.interp(lat=Ylat, lon=Ylon, method='linear')
        models_totals.append(pcp)
    return models_totals, models

def read_num_models_data(init_month, Ylat, Ylon):

    months_str = {1: 'jan', 2: 'feb', 3: 'mar', 4: 'apr', 5: 'may', 6: 'jun', 
                  7: 'jul', 8: 'aug', 9: 'sep', 10: 'oct', 11: 'nov', 12: 'dec'}
    
    root_datadir = os.getenv('TELNET_DATADIR')
    if root_datadir is None:
        raise ValueError('Environment variable TELNET_DATADIR is not set.')
    dynmodel_dir = f'{root_datadir}/numerical_models_data/{months_str[init_month]}/'
    
    models = ['cola-rsmas-ccsm4', 'cancm4i-ic3', 'gem5-nemo', 'gfdl-spear', 'seas5']
    models_totals = []
    for model in models:
        model_name = [i for i in os.listdir(dynmodel_dir) if i.startswith(f'pr_seasonal_{model}')][0]
        ds = xr.open_dataset(f'{dynmodel_dir}/{model_name}')
        pcp = ds['Ypred'].reindex(lat=ds.lat[::-1])
        pcp = pcp.interp(lat=Ylat, lon=Ylon, method='linear')
        models_totals.append(pcp)
    return models_totals, models

def preprocess_num_models(models_totals, test_yrs, init_month, Ymn_obs, Ystd_obs):

    models_totals_preprocessed = []
    for pcp in models_totals:
        pcp = compute_num_models_std_anom(pcp, test_yrs)
        pcp = flatten_lead_dim(pcp, init_month)
        pcp = compute_num_models_totals(pcp, Ymn_obs, Ystd_obs)
        models_totals_preprocessed.append(pcp)
    return models_totals_preprocessed

def flatten_lead_dim(darr, init_month):

    # +1 to center the seasonal window
    time_axis = [np.datetime64(f'{i}-{((init_month+ceil(j))%12)+1:02d}-01') 
                 for i in darr.time.values for j in darr.leads.values]

    darr = darr.stack({'time_flatten': ['time', 'leads']}).transpose('time_flatten', 'nmembs', 'lat', 'lon').drop(['time', 'leads'])
    darr = darr.rename({'time_flatten': 'time'})
    
    darr['time'] = time_axis
    
    return darr

def compute_num_models_std_anom(darr, test_yrs):
    """
    Computing statistics and anomalies through leave-one-out
    """
    yrs = darr.time.values
    # clim_yrs = np.array([i for i in stat_yrs if i not in test_yrs])
    Ypred_anom = []
    for i in yrs:
        clim_yrs = np.array([j for j in yrs if j != i])
        mn = darr.sel(time=clim_yrs).mean('nmembs').mean('time')
        std = darr.sel(time=clim_yrs).mean('nmembs').std('time')
        Ypred_anom.append(((darr.sel(time=i) - mn)/std))
        # Ypred_anom = ((darr - mn)/std)
    Ypred_anom = xr.concat(Ypred_anom, dim='time')

    return Ypred_anom

def compute_num_models_totals(darr, mn_obs, std_obs):

    darr*=std_obs.sel(time=darr.time.values)
    darr+=mn_obs.sel(time=darr.time.values)
    return darr

def read_indices_data(init_date, final_date, datadir, indices='all', institute='_noaa'):

    """
    Reads indices file, selects the indices given as input and slices it to the given period 
    """

    df = pd.read_csv(f'{datadir}/seasonal_climate_indices{institute}.txt', sep=' ', index_col=0, parse_dates=True)
    if indices == 'all':
        df = df.loc[(df.index >= init_date) & (df.index <= final_date)]
    else:
        df = df[indices].loc[(df.index >= init_date) & (df.index <= final_date)]

    return df

def read_cmip6_indices_data(init_date, final_date, datadir, indices='all', models='all'):

    """
    Reads indices file, selects the indices given as input and slices it to the given period 
    """

    if models == 'all':
        models = get_cmip6_names()
    if indices == 'all':
        indices = get_indices_names()
    ds = xr.open_dataset(f'{datadir}/cmip6_climate_indices.nc').sel(time=slice(init_date, final_date), index_name=indices, model=models)

    return ds

def read_cmip6_pcp_data(datadir, region_mask=None, mask_ocean=False, period=('1850-01-01', '2014-12-01')):

    cmip6_names = get_cmip6_names()
    data = []
    for name in cmip6_names:
        df = xr.open_dataset(f'{datadir}/{name}_monthly_pr_south-ameirca_1850-2014_1dg.nc').sel(time=slice(period[0], period[1]))
        data.append(df.expand_dims({'model': [name]}))
    data = xr.concat(data, dim='model')
    if region_mask is not None:
        mask = shape2mask(region_mask, data['lon'].values, data['lat'].values, 1.)
        data['pr'].values[:, ~mask] = np.nan
    if mask_ocean:
        lat = data['lat'].values
        lon = data['lon'].values
        mask = xr.open_dataset(f'{datadir}/cmip6_land_sea_mask_south_america.nc').sel(lat=lat, lon=lon)
        data = data.where(np.tile(mask['lsm'].values, (data.time.size, 1, 1)) > 0.5, np.nan)

    return data

def read_era5_pcp_data(datadir, region_mask=None, mask_ocean=False, period=('1940-01-01', '2024-12-01')):

    df_var = xr.open_dataset(f'{datadir}/e5_monthly_pr_south-america_1940-2024_1dg.nc').sel(time=slice(period[0], period[1]))
    if region_mask is not None:
        mask = shape2mask(region_mask, df_var['lon'].values, df_var['lat'].values, 1.)
        df_var['pr'].values[:, ~mask] = np.nan
    if mask_ocean:
        lat = df_var['lat'].values
        lon = df_var['lon'].values
        mask = xr.open_dataset(f'{datadir}/e5_land_sea_mask_south_america.nc').sel(lat=lat, lon=lon)
        df_var = df_var.where(np.tile(mask['lsm'].values, (df_var.time.size, 1, 1)) > 0.5, np.nan)

    ndays = np.tile(np.array([monthrange(i.year, i.month)[1] for i in pd.to_datetime(df_var['pr'].time.values)])[:, None, None], ((1, df_var['pr'].shape[1], df_var['pr'].shape[2])))
    df_var['pr'] = df_var['pr']*1000*ndays
    df_var['pr']['units'] = 'mm'

    return df_var

def shape2mask(poly_limis, x, y, buffer):

    s = geometry.Polygon(poly_limis).buffer(buffer)
    gridx, gridy = np.meshgrid(x, y)        
    gridx, gridy = gridx.flatten(), gridy.flatten()
    points = list(map(geometry.Point, np.vstack((gridx,gridy)).T))
    mask = np.array([True if s.contains(point) else False for point in points])
    mask = mask.reshape((y.shape[0], x.shape[0]))

    return mask

def prepare_X_data(X, auto_date_slice, cov_date_slice, 
                   cov_bounds=((90, -90), (-180, 180)),
                   auto_bounds=((90, -90), (-180, 180)),
                   auto_coarsen=None):

    Xcov_dm = DataManager(X['cov'], cov_date_slice[0], cov_date_slice[1], cov_bounds, 'cov')

    Xauto_dm = DataManager(X['auto'], auto_date_slice[0], auto_date_slice[1], auto_bounds, 'auto', coarsen=auto_coarsen)

    Xdm = {'auto': Xauto_dm, 'cov': Xcov_dm}

    return Xdm

def prepare_Y_data(Y, date_slice, region_bounds=((90, -90), (-180, 180)), coarsen=None):

    Ydm = DataManager(Y, date_slice[0], date_slice[1], region_bounds, 'pred', coarsen=coarsen)

    return Ydm

def detrend_darray(darr):

    mask_nans = np.isnan(darr.values)
    darr.values[mask_nans] = 0
    mn = darr.values - detrend(darr.values, axis=0, type='constant')
    darr.values = detrend(darr.values, axis=0) + mn
    darr.values[mask_nans] = np.nan

    return darr

def make_dir(dir_name):

    if not os.path.exists(dir_name):
        os.makedirs(dir_name, exist_ok=True)

def month2onehot(months):

    one_hot = np.zeros((len(months), 12))
    one_hot[np.arange(len(months)), months-1] = 1

    return one_hot

def compute_anomalies(arr, mn, std, reverse=False):

    if not reverse:
        arr = (arr - mn)/std
    else:
        arr = arr*std + mn

    return arr

def scalar2categ(data, ncategs, matrix_type='one-hot', q33=None, q66=None, count=False):

    """
    data: ndarray of shape [B, lat, lon] or [B, N, lat, lon]
    q33 and q66: float or ndarray of shape [B, lat, lon]
    """

    B = data.shape[0]
    nlat = data.shape[-2]
    nlon = data.shape[-1]
    if len(data.shape) == 3:
        data_flattened = data.reshape((-1, nlat*nlon))
    else:
        nsampl = data.shape[1]
        data_flattened = data.reshape((-1, nsampl, nlat*nlon))

    categs = np.full((B, ncategs, nlat*nlon), np.nan)

    if q33 is None:
        q33_arr = np.full((B, data_flattened.shape[-1]), np.nan)
        q66_arr = np.full((B, data_flattened.shape[-1]), np.nan)
    else:
        if isinstance(q33, float):
            q33_arr = np.full((B, data_flattened.shape[-1]), q33)
            q66_arr = np.full((B, data_flattened.shape[-1]), q66)
        else: 
            q33_arr = q33.reshape((B, data_flattened.shape[-1]))
            q66_arr = q66.reshape((B, data_flattened.shape[-1]))
    
    for p in np.arange(data_flattened.shape[-1]):
        data_point = data_flattened[..., p]
        if not np.all(np.isnan(data_point)):
            if q33 is None and q66 is None:
                q33_ = np.quantile(data_point, 1/3)
                q66_ = np.quantile(data_point, 2/3)
                q33_arr[:, p] = q33_
                q66_arr[:, p] = q66_
            else:
                q33_ = q33_arr[:, p]
                q66_ = q66_arr[:, p]
            if not count:
                categs[:, 0, p] = np.where(data_point<=q33_, 1, 0)
                categs[:, 1, p] = np.where((data_point<=q66_) & (data_point>q33_), 1, 0)
                categs[:, 2, p] = np.where(data_point>q66_, 1, 0)
            else:
                categs[:, 0, p] = np.where(data_point<=q33_[:, None], 1, 0).mean(1)
                categs[:, 1, p] = np.where((data_point<=q66_[:, None]) & (data_point>q33_[:, None]), 1, 0).mean(1)
                categs[:, 2, p] = np.where(data_point>q66_[:, None], 1, 0).mean(1)

    categs = categs.reshape((B, ncategs, nlat, nlon))
    q33_arr = q33_arr.reshape((B, nlat, nlon))
    q66_arr = q66_arr.reshape((B, nlat, nlon))

    if matrix_type == 'sparse':
        nan_mask = np.isnan(categs[0, 0])
        categs = np.argmax(categs, 1)  # index starting from 0
        categs[:, nan_mask] = -999

    return categs, q33_arr, q66_arr

def load_metric_array(seed_n, metric, result_dir):
 
    checkpoint_file = f'{result_dir}/{metric}_{seed_n}.h5'
    if os.path.exists(checkpoint_file):
        # print ('Restarting the search from the last checkpoint ...', end = "\r")
        with h5py.File(checkpoint_file, 'r') as hf:
            arr = hf['dataset'][()]
    else:
        arr = None
   
    return arr

def save_metric_array(arr, seed_n, metric, result_dir):
    
    checkpoint_file = f'{result_dir}/{metric}_{seed_n}.h5'
    with h5py.File(checkpoint_file, 'w') as hf:
        hf.create_dataset('dataset', data=arr)

def compute_num_valid_patches(Ydm, patch_size: tuple):
    
    px, py = patch_size[1], patch_size[0]

    Ydm.patchify('train', px, py)
    Np = Ydm['train'].shape[-3]
    Np_valid = np.argwhere(~np.all(np.equal(Ydm['train'].values[0, 0], -999.), axis=(-2, -1))).squeeze()
    Ydm.unpatchify('train')
    return Np, Np_valid

def set_seed(seed: int = 53) -> None:
    """
    Function taken from https://wandb.ai/sauravmaheshkar/RSNA-MICCAI/reports/How-to-Set-Random-Seeds-in-PyTorch-and-Tensorflow--VmlldzoxMDA2MDQy
    This article shows the high variability of validation scores when using different seeds.
    """
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    # When running on the CuDNN backend, two further options must be set
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Set a fixed value for the hash seed
    os.environ["PYTHONHASHSEED"] = str(seed)
    # print(f"Random seed set as {seed}")

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def printProgressBar(iteration, total, text, prefix = '', suffix = '', decimals = 1, length = 100, fill = '█', printEnd = "\r"):
    """
    Call in a loop to create terminal progress bar
    @params:
        iteration   - Required  : current iteration (Int)
        total       - Required  : total iterations (Int)
        prefix      - Optional  : prefix string (Str)
        suffix      - Optional  : suffix string (Str)
        decimals    - Optional  : positive number of decimals in percent complete (Int)
        length      - Optional  : character length of bar (Int)
        fill        - Optional  : bar fill character (Str)
        printEnd    - Optional  : end character (e.g. "\r", "\r\n") (Str)
    """
    percent = ("{0:." + str(decimals) + "f}").format(100 * (iteration / float(total)))
    filledLength = int(length * iteration // total)
    bar = fill * filledLength + '-' * (length - filledLength)
    print(f'\r{prefix} |{bar}| {percent}% {suffix}{text}', end = printEnd)
    # Print New Line on Complete
    if iteration == total: 
        print()


# Classes
class LinearRegression:

    def __init__(self, X, y, theta=[]):

        self.X = X
        self.y = y
        self.n = y.shape[0]
        if len(theta) == 0:
            self.theta = np.zeros((X.shape[1]))
        else:
            self.theta = theta
        self.H = self.X.T@self.X
        self.H_inv = np.linalg.inv(self.H)

    def predict(self, X=[], verbose=0):

        if len(X) == 0:
            return self.X@self.theta
        else:
            return X@self.theta

    def unconstrained_fit(self):

        self.theta = self.H_inv@self.X.T@self.y
    
    def residual_variance(self):

        return np.sum((self.y - self.predict())**2)/(self.n-2)

    def constrained_fit(self, A, b):

        """
        Solve least square fit subject to linear constraint in the form of A@theta = b
        """

        self.unconstrained_fit()
        
        t = self.H_inv@A.T@np.linalg.inv(A@self.H_inv@A.T)

        return self.theta + b*t - t@A@self.theta

class MCA:

    def __init__(self, X, Y):
        
        self.X = X
        self.Y = Y
        self.N = self.X.shape[0]
        self.I = self.X.shape[1]
        self.J = self.Y.shape[1]
        self.M = min(self.I, self.J)
    
    def joint_matrix(self):

        self.Z = np.concatenate((self.X, self.Y), 1)

    def joint_cov(self):

        N = self.N
        I = self.I

        S = (1/(N-1)) * (self.Z.T @ self.Z)
        self.S = S
        self.Sxx = S[:I, :I]
        self.Sxy = S[:I, I:]
        self.Syx = S[I:, :I]
        self.Syy = S[I:, I:]

    def MCA_vectors(self):
        
        M = self.M
        Sxy = self.Sxy

        LSV, max_cov, RSV_T = np.linalg.svd(Sxy)   # Left singular vectors (LSV), maxiximized covariance (max_cov) and right singular vectors transposed (RSV_T)

        self.L = (LSV[:, :M])
        self.R = (RSV_T.T[:, :M])
        self.cov = np.diag(max_cov[:M])

    def MCA_variables(self, Xn=[], Yn=[]):

        if len(Xn) != 0:
            V = Xn@self.L
            W = Yn@self.R
            return V, W
        else:
            self.V = self.X@self.L
            self.W = self.Y@self.R

class DataManager:
    """
    A class for managing data and performing various operations on it.

    Parameters:
    - X (xr.DataArray): The input data array.
    - idate (str): The start date of the time window.
    - fdate (str): The end date of the time window.
    - boundaries (tuple): The boundaries for latitude and longitude selection.
    - var_type (str): The type of variable.
    - coarsen (int): The coarsening factor for the latitude and longitudes. Default is None.  # HERE

    Attributes:
    - years (np.ndarray): The array of years within the specified time window.
    - boundaries (tuple): The boundaries for latitude and longitude selection.
    - vtype (str): The type of variable.
    - lat (np.ndarray): The latitude values of the selected data.
    - lon (np.ndarray): The longitude values of the selected data.
    - mn (xr.DataArray): The mean values computed based on the specified base period.
    - std (xr.DataArray): The standard deviation values computed based on the specified base period.
    - q33 (xr.DataArray): The 33rd percentile values computed based on the specified base period.
    - q66 (xr.DataArray): The 66th percentile values computed based on the specified base period.
    - min (xr.DataArray): The minimum values computed based on the specified base period.
    - max (xr.DataArray): The maximum values computed based on the specified base period.

    Methods:
    - create_subsamples(names: List[str], samples: List[list], name: str='var'): Creates subsamples based on the specified names and samples.
    - apply_detrend(): Applies detrending to the data.
    - compute_statistics(base_period: Union[list, Dict[int, list]], statistics: List[str], name: str='var'): Computes statistics based on the specified base period and statistics.
    - to_categs(name): Converts the data to categorical values.
    - to_anomalies(name, stdized: bool=False): Converts the data to anomalies.
    - to_range(name, a=-1, b=1): Converts the data to a specified range.
    - monthly2seasonal(name, statistic: str='mean', overlapping: bool=False): Converts the data from monthly to seasonal values.
    - add_season_dim(name): Adds a season dimension to the data.
    - add_seq_dim(name, time_steps, lag_lead='lag'): Adds a sequence dimension to the data.
    """

    def __init__(
            self, 
            X: xr.DataArray, 
            idate: str, 
            fdate: str, 
            boundaries: tuple,
            var_type: str,
            coarsen: int=None):

        self['var'] = X
        iyear = int(idate[0:4])
        fyear = int(fdate[0:4])
        self.years = np.arange(iyear, fyear+1)
        self.boundaries = boundaries
        self.vtype = var_type
        self.coarsen = coarsen

        # Transform DataFrame into DataArray
        if isinstance(self['var'], pd.DataFrame):
            self['var'] = self['var'].to_xarray()
            self['var'] = self['var'].to_array("indices", name="all_indices").assign_coords(
                indices=list(self['var'].keys())
            ).transpose('time', 'indices')

        # Selects time window
        self['var'] = self['var'].sel(time=slice(idate, fdate))

        if 'lat' in self['var'].coords and 'lon' in self['var'].coords:
            # Reverts lat if lat goes from small to high values
            if self['var'].coords['lat'][0] < self['var'].coords['lat'][-1]:
                self['var'] = self['var'].reindex(lat=self['var'].lat[::-1])
            
            self['var'] = self['var'].sel(
                lat=slice(boundaries[0][0], boundaries[0][1]), 
                lon=slice(boundaries[1][0], boundaries[1][1])
            )
            if coarsen is not None:
                self['var'] = self['var'].coarsen(lat=coarsen, lon=coarsen, boundary='exact').mean()

            self.lat = self['var'].lat.values
            self.lon = self['var'].lon.values

    def __setitem__(self, key, value):
        setattr(self, key, value)
    
    def __getitem__(self, key):
        return getattr(self, key)

    def create_subsamples(self, names: List[str], samples: List[list], name: str='var'):
        """
        Creates subsamples based on the specified names and samples.

        Parameters:
        - names (List[str]): The names of the subsamples.
        - samples (List[list]): The samples to be used for creating the subsamples.
        - name (str): The name of the variable to create subsamples from (default: 'var').
        """
        # for new_name, sample in zip(names, samples):
        #     self[new_name] = deepcopy(self[name][np.isin(self[name]['time.year'], sample)])
        for new_name, sample in zip(names, samples):
            self[new_name] = deepcopy(self[name].sel(time=sample))

    def apply_detrend(self):
        """
        Applies detrending to the data.
        """
        mask_nans = np.isnan(self['var'].values)
        self['var'].values[mask_nans] = 0
        mn = self['var'].values - detrend(self['var'].values, axis=0, type='constant')
        self['var'].values = detrend(self['var'].values, axis=0) + mn
        self['var'].values[mask_nans] = np.nan

    def compute_statistics(self, base_period:Union[list, Dict[int, list]], statistics:List[str], name:str='var'):
        """
        Computes statistics based on the specified base period and statistics.

        If base_period is a dictionary, it computes the statistics sample-wise, i.e, {1951: range(1920, 1950), 1952: range(1921, 1951), ...},
        means that the statistics for the year 1951 are computed on the period between 1920 - 1950, for 1952 they are computed on the
        period between 1920 - 1950, etc.
        If base_period is a list, the statistics are computed on a fixed base period for all samples.

        Parameters:
        - base_period (Union[list, Dict[int, list]]): The base period for computing the statistics.
        - statistics (List[str]): The statistics to be computed.
        - name (str): The name of the variable to compute statistics on (default: 'var').
        """
        if isinstance(base_period, dict):
            if 'mean' in statistics:
                self.mn = xr.concat([self[name][np.isin(self[name]['time.year'], cyrs)].groupby('time.month').mean('time')
                for cyrs in list(base_period.values())], dim=pd.Index(list(base_period.keys()), name='year'))
                self.mn = self.mn.stack({'time': ['year', 'month']}, create_index=False).transpose('time', ...)[0:len(self[name].time)].assign_coords(time=self[name].time)
            if 'std' in statistics:
                self.std = xr.concat([self[name][np.isin(self[name]['time.year'], cyrs)].groupby('time.month').std('time')
                for cyrs in list(base_period.values())], dim=pd.Index(list(base_period.keys()), name='year'))
                self.std = self.std.stack({'time': ['year', 'month']}, create_index=False).transpose('time', ...)[0:len(self[name].time)].assign_coords(time=self[name].time)
            if 'terciles' in statistics:
                terciles = xr.concat([self[name][np.isin(self[name]['time.year'], cyrs)].groupby('time.month').quantile([1/3, 2/3], 'time')
                for cyrs in list(base_period.values())], dim=pd.Index(list(base_period.keys()), name='year'))
                terciles = terciles.stack({'time': ['year', 'month']}, create_index=False).transpose('time', ...)[0:len(self[name].time)].assign_coords(time=self[name].time)
                self.q33 = terciles.isel(quantile=0).drop('quantile')
                self.q66 = terciles.isel(quantile=1).drop('quantile')
            if 'min' in statistics:
                self.min = xr.concat([self[name][np.isin(self[name]['time.year'], cyrs)].groupby('time.month').min('time')
                for cyrs in list(base_period.values())], dim=pd.Index(list(base_period.keys()), name='year'))
                self.min = self.min.stack({'time': ['year', 'month']}, create_index=False).transpose('time', ...)[0:len(self[name].time)].assign_coords(time=self[name].time)
            if 'max' in statistics:
                self.max = xr.concat([self[name][np.isin(self[name]['time.year'], cyrs)].groupby('time.month').max('time')
                for cyrs in list(base_period.values())], dim=pd.Index(list(base_period.keys()), name='year'))
                self.max = self.max.stack({'time': ['year', 'month']}, create_index=False).transpose('time', ...)[0:len(self[name].time)].assign_coords(time=self[name].time)
        else:
            if 'mean' in statistics:
                self.mn = self[name][np.isin(self[name]['time.year'], base_period)].groupby('time.month').mean('time')
                self.mn = xr.concat([self.mn.sel(month=i) for i in self[name]['time.month'].values], dim=self[name].time).drop('month')
            if 'std' in statistics:
                self.std = self[name][np.isin(self[name]['time.year'], base_period)].groupby('time.month').std('time')
                self.std = xr.concat([self.std.sel(month=i) for i in self[name]['time.month'].values], dim=self[name].time).drop('month')
            if 'terciles' in statistics:
                terciles = self[name][np.isin(self[name]['time.year'], base_period)].groupby('time.month').quantile([1/3, 2/3])
                terciles = xr.concat([terciles.sel(month=i) for i in self[name]['time.month'].values], dim=self[name].time).drop('month')
                self.q33 = terciles.isel(quantile=0).drop('quantile')
                self.q66 = terciles.isel(quantile=1).drop('quantile')
            if 'min' in statistics:
                self.min = self[name][np.isin(self[name]['time.year'], base_period)].groupby('time.month').min('time')
                self.min = xr.concat([self.min.sel(month=i) for i in self[name]['time.month'].values], dim=self[name].time).drop('month')
            if 'max' in statistics:
                self.max = self[name][np.isin(self[name]['time.year'], base_period)].groupby('time.month').max('time')
                self.max = xr.concat([self.max.sel(month=i) for i in self[name]['time.month'].values], dim=self[name].time).drop('month')

    def to_categs(self, name):
        """
        Converts the data to categorical values.

        Parameters:
        - name (str): The name of the variable to convert to categorical values.
        """
        mask = np.isnan(self[name][0, :, :])
        one_hot = np.full((self[name].shape[0], 3, self[name].shape[1], self[name].shape[2]), np.nan)
        one_hot[:, 0, :, :] = np.where(self[name]<=self.q33, 1, 0)
        one_hot[:, 1, :, :] = np.where((self[name]<=self.q66)&(self[name]>self.q33), 1, 0)
        one_hot[:, 2, :, :] = np.where(self[name]>self.q66, 1, 0)
        self[name][:] = np.argmax(one_hot, 1)
        self[name].values[..., mask] = np.nan
            
    def to_anomalies(self, name, stdized: bool=False, reverse_operation: bool=False):
        """
        Converts the data to anomalies.

        Parameters:
        - name (str): The name of the variable to convert to anomalies.
        - stdized (bool): Whether to standardize the anomalies (default: False).
        - reverse_operation (bool): Whether to reverse the operation (default: False).
        """
        if not reverse_operation:
            if stdized:
                self[name][:] = ((self[name] - self.mn.sel(time=self[name].time))/self.std.sel(time=self[name].time)).values
            else:
                self[name][:] = (self[name] - self.mn.sel(time=self[name].time)).values
        else:
            if stdized:
                self[name][:] = (self[name]*self.std.sel(time=self[name].time) + self.mn.sel(time=self[name].time)).values
            else:
                self[name][:] = (self[name] + self.mn.sel(time=self[name].time)).values
    
    def to_range(self, name, a=-1, b=1, reverse_operation=False):
        """
        Converts the data to a specified range.

        Parameters:
        - name (str): The name of the variable to convert to a specified range.
        - a (float): The lower bound of the range (default: -1).
        - b (float): The upper bound of the range (default: 1).
        - reverse_operation (bool): Whether to reverse the operation (default: False).
        """
        if not reverse_operation:
            self[name][:] = (((b-a)*(self[name] - self.min.sel(time=self[name].time))/(self.max.sel(time=self[name].time) - self.min.sel(time=self[name].time))) + a).values
        else:
            self[name][:] = (((self[name] - a)/(b - a))*(self.max.sel(time=self[name].time) - self.min.sel(time=self[name].time)) + self.min.sel(time=self[name].time)).values
            
    def monthly2seasonal(self, name, statistic: str='mean', overlapping: bool=False):
        """
        Converts the data from monthly to seasonal values.

        Parameters:
        - name (str): The name of the variable to convert from monthly to seasonal values.
        - statistic (str): The statistic to be computed for the seasonal values (default: 'mean').
        - overlapping (bool): Whether the seasonal values should overlap (default: False).
        """
        if statistic == 'mean':
            self[name] = self[name].rolling(time=3, center=True).mean('time')[1:-1]
        elif statistic == 'sum':
            self[name] = self[name].rolling(time=3, center=True).sum('time')[1:-1]
        if not overlapping:
            self[name] = self[name][1::3]
    
    def add_season_dim(self, name):
        """
        Adds a season dimension to the data.

        Parameters:
        - name (str): The name of the variable to add a season dimension to.
        """
        int2seas = {1: 'DJF', 2: 'JFM', 3:'FMA', 4: 'MAM', 5: 'AMJ', 6: 'MJJ', 
                    7: 'JJA', 8: 'JAS', 9: 'ASO', 10: 'SON', 11: 'OND', 12: 'NDJ'}
        seas = [int2seas[i] for i in np.unique(self[name].time.dt.month.values)]
        self[name] = xr.concat([i[1].assign_coords(time=seas)
                                for i in list(self[name].groupby('time.year'))], 
                                dim=pd.Index(np.unique(self[name].time.dt.year.values), name='samples'))
    
    def add_time_seq_dim(self, name, time_steps, lag_lead='lag'):
        """
        Adds a sequence dimension to a given variable in the dataset.

        Parameters:
            name (str): The name of the variable to add the sequence dimension to.
            time_steps (int): The number of time steps to include in each sequence.
            lag_lead (str): The type of sequence to create (default: 'lag').
        """

        if lag_lead == 'lag':
            seq_dim = range(-time_steps+1, 1)
            self[name] = xr.concat(
            [self[name].fillna(-999.).shift(time=i) for i in range(time_steps)[::-1]], 
             dim=pd.Index(seq_dim, name='time_seq')).transpose('time', ...).dropna(dim='time', how='any')
        elif lag_lead == 'lead':
            seq_dim = range(time_steps)
            seqs = [self[name].fillna(-999.).shift(time=-i) for i in range(time_steps)]
            self[name] = xr.concat(
            seqs, 
             dim=pd.Index(seq_dim, name='time_seq')).transpose('time', ...).dropna(dim='time', how='any')
        self[name] = xr.where(self[name]==-999., np.nan, self[name])

    def add_patch_seq_dim(self, name, Np):
        """
        Adds a patch sequence dimension to a given variable in the dataset.
        """
        self[name] = self[name].expand_dims(dim={'patch_seq': Np}, axis=-1).assign_coords(patch_seq=np.arange(Np))

    def patchify(self, name:str, px:int, py:int):
        """
        Transforms a [..., lat, lon] array into [..., (lat//p)*(lon//p), patches]
        """
        assert len(self.lon)%px==0, "The longitude dimension must be divisible by the patch size."
        assert len(self.lat)%py==0, "The latitude dimension must be divisible by the patch size."
        dx = self.lon[1] - self.lon[0]
        dy = self.lat[1] - self.lat[0]
        self[name] = self[name].rolling(lon=px, lat=py).construct(window_dim={'lat': 'lat_delta', 'lon': 'lon_delta'}, stride=1).isel(lat=slice(py-1, None, py), lon=slice(px-1, None, px))
        self[name]['lon_delta'] = [-(i*dx) for i in range(px)][::-1]
        self[name]['lat_delta'] = [-(i*dy) for i in range(py)][::-1]
        # self[name] = self[name].stack(patch_seq=('lat', 'lon'), patch_delta=('lat_delta', 'lon_delta'))
        self[name] = self[name].stack(patch_seq=('lat', 'lon')).transpose(..., 'patch_seq', 'lat_delta', 'lon_delta')

    def unpatchify(self, name:str):

        """
        Transforms a [..., (lat//p)*(lon//p), patches] array back into [..., lat, lon] array
        """
        
        self[name] = self[name].unstack(dim='patch_seq')
        lats = [i+j for i in self[name]['lat'].values for j in self[name]['lat_delta'].values]
        lons = [i+j for i in self[name]['lon'].values for j in self[name]['lon_delta'].values]
        self[name] = self[name].stack(lat1=('lat', 'lat_delta'), lon1=('lon', 'lon_delta'), create_index=False)
        self[name] = self[name].assign_coords(lat1=lats, lon1=lons)
        self[name] = self[name].drop(('lat', 'lon', 'lat_delta', 'lon_delta')).rename(lat1='lat', lon1='lon')

    def replace_nan(self, name, replace_value):
        """
        Replaces NaN values in the data.

        Parameters:
            name (str): The name of the variable to replace NaN values in.
            replace_value: The value to replace NaN values with.
        """

        self.spatial_mask = np.isnan(self[name])
        self[name].values[self.spatial_mask] = replace_value
   
    def spatio_flatten(self, name, drop_nan=False):
        """
        Flattens the specified variable along the spatial dimensions.

        Parameters:
        - name (str): The name of the variable to flatten.
        - drop_nan (bool): Whether to drop NaN values after flattening. Default is False.
        """

        self[name] = self[name].stack(point=('lat', 'lon'))
        if drop_nan:
            self[name] = self[name].dropna(dim='point')

class CreateDataset(Dataset):

    def __init__(self, X, Y, lat_wgts, DEVICE, precision=np.float32):

        self.DEVICE = DEVICE
        self.X = [torch.as_tensor(x.astype(precision), device=DEVICE)
                  for x in X]
        self.Y = torch.as_tensor(Y.astype(precision), device=DEVICE)
        self.lat_wgts = torch.as_tensor(lat_wgts.astype(precision), device=DEVICE)

    def __len__(self):

        return self.Y.shape[0]
    
    def __getitem__(self, idx):
        
        X = [x[idx] for x in self.X]
        Xmask = torch.where(X[0]==-999., 0., 1.).to(self.DEVICE)
        Y = self.Y[idx]
        lat_wgts = self.lat_wgts[idx]

        return X, Xmask, Y, lat_wgts
    
# class CreateDataset(Dataset):

#     def __init__(self, X, Y):
#         self.len = Y.shape[0]
#         self.X = torch.as_tensor(X.astype(np.float32))
#         self.Y = torch.as_tensor(Y.astype(np.float32))

#     def __len__(self):

#         return self.len
    
#     def __getitem__(self, idx):
        
#         X = self.X[idx]
#         Y = self.Y[idx]

#         return X, Y

class EvalMetrics:

    def RPS(ytrue, ypred, ax=0):

        RPS = np.nanmean(((np.cumsum(ypred, 0) - np.cumsum(ytrue, 0))**2).sum(0), axis=ax)
        
        return RPS

    def Bias(y_true, y_pred, ax=0):

        return np.nanmean((y_true.squeeze() - y_pred.squeeze()), axis=ax)


    def MSE(y_true, y_pred, ax=0):

        return np.nanmean((y_true.squeeze() - y_pred.squeeze())**2, axis=ax)

    def RMSE(y_true, y_pred, ax=0):

        return np.sqrt(np.nanmean((y_true.squeeze() - y_pred.squeeze())**2, axis=ax))

    def RMEV(y_true, y_pred, ax=0):
        "root mean ensemble variance"

        return np.sqrt(np.nanmean(np.nansum((y_true[:, None] - y_pred)**2, 1)/(y_pred.shape[1]-1), axis=ax))
    
    def SSR(y_true, y_pred, ax=0):

        return np.sqrt((y_pred.shape[0]+1)/y_pred.shape[0])*EvalMetrics.RMEV(y_true, y_pred, ax)/EvalMetrics.RMSE(y_true, y_pred.mean(1), ax)

    def obs_rank(y_true, y_pred, extreme_threshold=None):
        """
        observation rank for rank histogram
        y_true: ndarray of shape [nobs, nlat, nlon]
        y_pred: ndarray of shape [nobs, nmembs, nlat, nlon]
        """

        nobs = y_pred.shape[0]
        nmembs = y_pred.shape[1]
        mask = ~np.isnan(y_true[0].reshape(-1))

        data_c = np.concatenate((y_pred, y_true[:, np.newaxis]), 1)
        data_c = data_c.reshape(nobs, nmembs+1, -1)[:, :, mask]  # selects only valid grid points
        data_c = data_c.transpose((1, 0, 2)).reshape((nmembs+1, -1))  # (nmembs+1, nobs*nvalid)
        if extreme_threshold is not None:
            ev_mask = np.where(np.abs(data_c[-1]) >= extreme_threshold, True, False)
        else:
            ev_mask = np.ones(data_c.shape[1], dtype=bool)
        ranks = np.argsort(data_c, 0)
        obsrank = np.array([np.nonzero(ranks[:, j] == nmembs)[0][0] for j in range(ranks.shape[1])])
        # obsrank = np.nonzero((ranks == nmembs))
        ranknorm = (obsrank+1)/(nmembs+1)
        ranknorm[~ev_mask] = np.nan

        return ranknorm
    
    def calibration_refinement_functions(y_true, y_pred, bins):
        """
        compute calibration and refinement functions for 
        reliability and sharpness diagrams
        y_true: ndarray of shape [ncategs, nobs, nlat, nlon]
        y_pred: ndarray of shape [ncategs, nobs, nlat, nlon]
        """

        y_true = y_true.reshape(y_true.shape[0], -1)
        y_pred = y_pred.reshape(y_pred.shape[0], -1)
        mask = ~np.isnan(y_true[0])

        ncategs = y_pred.shape[0]
        nbins = len(bins)-1

        pred_marginal = np.full((ncategs, nbins), np.nan)
        obs_freqs = np.full((ncategs, nbins), np.nan)
        avg_probs = np.full((ncategs, nbins), np.nan)
        rel = np.full((ncategs), np.nan)
        res = np.full((ncategs), np.nan)

        for i in range(ncategs):
            yt = y_true[i][mask]
            yp = y_pred[i][mask]
            n = []
            for j in range(1, nbins+1):
                if j < nbins-1:
                    idx = np.argwhere((yp >= bins[j-1]) & (yp < bins[j]))
                else:
                    idx = np.argwhere((yp >= bins[j-1]) & (yp <= bins[j]))
                yp_ = yp[idx]
                yt_ = yt[idx]
                pred_marginal[i, j-1] = len(yp_)/len(yp)
                obs_freqs[i, j-1] = np.mean(yt_)
                avg_probs[i, j-1] = np.mean(yp_)
                n.append(len(idx))

            n = np.array(n)
            rel[i] = np.sum(n*((avg_probs[i, :] - obs_freqs[i, :])**2))/np.sum(n)
            res[i] = np.sum(n*((obs_freqs[i, :] - (np.sum(n*obs_freqs[i, :])/np.sum(n)))**2))/np.sum(n)
        
        return obs_freqs, avg_probs, pred_marginal, rel, res
