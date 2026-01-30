import os
import torch
import h5py
import xarray as xr
import numpy as np
import pandas as pd
import torch.nn as nn
from datetime import datetime
from random import sample
from typing import Dict, List
from copy import deepcopy
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader
from models.model import TelNet_Var, TelNet_v2, TelNet_wrapper, Trainer
from utils import DataManager, CreateDataset, EvalMetrics, compute_anomalies
from utils import exp_data_dir
from utils import month2onehot, scalar2categ, set_seed, compute_num_valid_patches, get_cmip6_names


def save_varsel_wgts(Ydm, VSweights, patch_size, index_list, feat_order_dict, nfeats, outdir, fname):

    nsamples = int(fname.split('_')[-1])
    px, py = patch_size[1], patch_size[0]
    if len(VSweights.shape) == 4:   # Only one patch
        dims_vs = ['samples', 'time', 'lead', 'index']
        dvars = {'VSweights': (dims_vs, VSweights)}
        coords = {'samples': (['samples'], np.arange(nsamples)),
                  'time': (['time'], Ydm['val']['time'].values),
                  'lead': (['lead'], Ydm['val']['time_seq'].values),
                  'index': (['index'], np.append(['ylag'], feat_order_dict[0][:nfeats]))}
    else:  # Multiple patches
        npatches = VSweights.shape[3]
        lat_patch = Ydm['val'].lat.values[::py]
        nlat_patch = len(lat_patch)
        lon_patch = Ydm['val'].lon.values[::px]
        nlon_patch = len(lon_patch)
        Wgts_full = np.zeros((Ydm['val'].shape[0], Ydm['val'].shape[1], 1+len(index_list), npatches))  # B, L, 1+Ktotal, Np
        for p in range(npatches):
            feat_idx = np.append([0], np.argwhere(np.isin(np.array(index_list), np.array(feat_order_dict[p]))).flatten()+1)
            Wgts_full[:, :, feat_idx, p] = VSweights[:, :, :, p]
        Wgts_full = Wgts_full.reshape(Ydm['val'].shape[0], Ydm['val'].shape[1], 1+len(index_list), nlat_patch, nlon_patch)
        dims_vs = ['samples', 'time', 'lead', 'index', 'lat', 'lon']
        dvars = {'VSweights': (dims_vs, Wgts_full)}
        coords = {'samples': (['samples'], np.arange(nsamples)),
                  'time': (['time'], Ydm['val']['time'].values),
                  'lead': (['lead'], Ydm['val']['time_seq'].values),
                  'index': (['index'], np.append(['ylag'], index_list)),
                  'lat': (['lat'], lat_patch),
                  'lon': (['lon'], lon_patch)}
    ds = xr.Dataset(data_vars=dvars, coords=coords)
    ds.to_netcdf(f'{outdir}/{fname}.nc')

    return ds

def save_ypred(Ydm, ypreds, outdir, fname):

    """
    Saves the ypreds predictions to a netCDF file.
    """

    nsamples = int(fname.split('_')[-1])
    dims_ypred = ['samples', 'time', 'lead', 'nmembs', 'lat', 'lon']
    dvars = {'ypred': (dims_ypred, ypreds)}
    coords = {'samples': (['samples'], np.arange(nsamples)),
                'time': (['time'], Ydm['val']['time'].values),
                'lead': (['lead'], Ydm['val']['time_seq'].values),
                'nmembs': (['nmembs'], np.arange(ypreds.shape[3])),
                'lat': (['lat'], Ydm['val'].lat.values),
                'lon': (['lon'], Ydm['val'].lon.values)}
    ds = xr.Dataset(data_vars=dvars, coords=coords)
    ds.to_netcdf(f'{outdir}/{fname}.nc')

    return ds

def identify_checkpoint(arr, metric_name, seed_n, result_dir):
    """
    arr is a list of arrays, each containing the results for a specific configuration
    """
 
    n = 0
    checkpoint_file = [i for i in os.listdir(result_dir) if i.startswith(f'checkpoint_{metric_name}_{seed_n}_')]
    if len(checkpoint_file) != 0:
        # print ('Restarting the search from the last checkpoint ...', end = "\r")
        checkpoint_file = checkpoint_file[-1]
        n = int(checkpoint_file.split('_')[-1].split('.')[0])
        with h5py.File(f'{result_dir}/checkpoint_{metric_name}_{seed_n}_{n}.h5', 'r') as hf:
            data = hf['dataset'][:]
            arr[:] = data
        arr = [arr[j] for j in range(n+1)]
        n+=1
   
    return arr, n
 
def update_checkpoint(arr, metric_name, n, seed_n, result_dir):

    """
    arr is a list of arrays, each containing the results for a specific configuration
    """
    if len(arr) > 1:
        arr = np.stack(arr, axis=0)  # Convert list of arrays to a single array
    else: 
        arr = arr[0][None]
    with h5py.File(f'{result_dir}/checkpoint_{metric_name}_{seed_n}_{n}.h5', 'w') as hf:
        hf.create_dataset('dataset', data=arr)
   
    if os.path.exists(f'{result_dir}/checkpoint_{metric_name}_{seed_n}_{n-1}.h5'):
        os.remove(os.path.join(result_dir, f'checkpoint_{metric_name}_{seed_n}_{n-1}.h5'))

def preprocess_data(
        Xdm: Dict[str, DataManager], 
        Ydm: DataManager, 
        models_lists: Dict[str, List],
        cmip6_ensmn: bool=False,
    ):
    stat_yrs = np.arange(1952, 1981)
    sel_models = np.unique(np.append(models_lists['train'], models_lists['val']))
    Xdm['auto']['var'] = Xdm['auto']['var'].sel(model=sel_models)
    Xdm['auto'].monthly2seasonal('var', 'sum', True)
    if cmip6_ensmn:
        cmip6_ensmn_auto = Xdm['auto']['var'].sel(model=models_lists['train']).mean('model', skipna=True).expand_dims({'model': ['ENSMN']})
        Xdm['auto']['var'] = xr.concat([cmip6_ensmn_auto, Xdm['auto']['var'].sel(model=models_lists['val'])], dim='model').transpose('time', 'model', 'lat', 'lon')
    Xdm['auto'].compute_statistics(stat_yrs, ['mean', 'std'], 'var')
    Xdm['auto'].to_anomalies('var', stdized=True)
    Xdm['auto'].apply_detrend()
        
    Xdm['cov']['var'] = Xdm['cov']['var'].sel(model=sel_models)
    if cmip6_ensmn:
        cmip6_ensmn_cov = Xdm['cov']['var'].sel(model=models_lists['train']).mean('model', skipna=True).expand_dims({'model': ['ENSMN']})
        Xdm['cov']['var'] = xr.concat([cmip6_ensmn_cov, Xdm['cov']['var'].sel(model=models_lists['val'])], dim='model').transpose('time', 'model', 'index_name')
    Xdm['cov'].apply_detrend()
    
    Ydm['var'] = Ydm['var'].sel(model=sel_models)
    Ydm.monthly2seasonal('var', 'sum', True)
    if cmip6_ensmn:
        cmip6_ensmn_Y = Ydm['var'].sel(model=models_lists['train']).mean('model', skipna=True).expand_dims({'model': ['ENSMN']})
        Ydm['var'] = xr.concat([cmip6_ensmn_Y, Ydm['var'].sel(model=models_lists['val'])], dim='model').transpose('time', 'model', 'lat', 'lon')
    Ydm.compute_statistics(stat_yrs, ['mean', 'std'], 'var')
    Ydm.to_anomalies('var', stdized=True)
    Ydm.apply_detrend()
    Ydm.compute_statistics(stat_yrs, ['terciles'], 'var')

    return Xdm, Ydm, models_lists

def split_dataset(
        Xdm: DataManager, 
        Ydm: DataManager, 
        train_yrs: np.ndarray, 
        val_yrs: np.ndarray, 
        nfeats: int,
        time_steps: int, 
        lead: int,
        models_lists: Dict[str, List],
    ):

    Xdm['auto'].add_time_seq_dim('var', time_steps)
    Xdm['auto'].replace_nan('var', -999.)

    Xdm['cov'].add_time_seq_dim('var', time_steps)
    Xdm['cov'].replace_nan('var', -999.)

    Ydm.add_time_seq_dim('var', lead, 'lead')
    Ydm.replace_nan('var', -999.)

    time_range = pd.date_range(Xdm['auto']['var'].time.values[0], 
                               Ydm['var'].time.values[-2], freq='MS')
    X_train_samples = [i.to_datetime64() for i in time_range if i.year in train_yrs]
    Y_train_samples = [(i+pd.DateOffset(months=1)).to_datetime64() for i in time_range if i.year in train_yrs]
    X_val_samples = [i.to_datetime64() for i in time_range if i.year in val_yrs]
    Y_val_samples = [(i+pd.DateOffset(months=1)).to_datetime64() for i in time_range if i.year in val_yrs]
    
    # Making sure no season is in both train and val
    X_train_samples = [i for i in X_train_samples 
                       if not np.isin(pd.date_range(start=i, periods=lead, freq='MS'), X_val_samples).any()
                          and
                          not np.isin(pd.date_range(end=i, periods=lead, freq='MS'), X_val_samples).any()]
    Y_train_samples = [i for i in Y_train_samples 
                       if not np.isin(pd.date_range(start=i, periods=lead, freq='MS'), Y_val_samples).any()
                          and
                          not np.isin(pd.date_range(end=i, periods=lead, freq='MS'), Y_val_samples).any()]

    Xdm['auto'].create_subsamples(['train', 'val'], [X_train_samples, X_val_samples], 'var')
    Xdm['cov'].create_subsamples(['train', 'val'], [X_train_samples, X_val_samples], 'var')
    Ydm.create_subsamples(['train', 'val'], [Y_train_samples, Y_val_samples], 'var')
    if 'ENSMN' in Ydm['var'].model.values:
        Xdm['auto']['train'] = Xdm['auto']['train'].sel(model=['ENSMN'])
        Xdm['cov']['train'] = Xdm['cov']['train'].sel(model=['ENSMN'])
        Ydm['train'] = Ydm['train'].sel(model=['ENSMN'])
    else:
        Xdm['auto']['train'] = Xdm['auto']['train'].sel(model=models_lists['train'])
        Xdm['cov']['train'] = Xdm['cov']['train'].sel(model=models_lists['train'])
        Ydm['train'] = Ydm['train'].sel(model=models_lists['train'])
    Xdm['auto']['val'] = Xdm['auto']['val'].sel(model=models_lists['val'])
    Xdm['cov']['val'] = Xdm['cov']['val'].sel(model=models_lists['val'])
    Ydm['val'] = Ydm['val'].sel(model=models_lists['val'])

    Xdm = {'auto': Xdm['auto'], 'cov': Xdm['cov']}

    return Xdm, Ydm

def split_sample():

    train_samples = np.arange(1851, 1993)  # Fixed
    val_samples = np.arange(1993, 2003)
    test_samples = np.arange(2003, 2023)
        
    return train_samples, val_samples, test_samples

def exec_patch_training(Xtrain, Ytrain, Xval, Yval, lat_wgts, B, N, H, W, I, D, T, L, drop, latent_dim, epochs, kl_weight, lr, telnet_version, DEVICE):

    if np.all(Ytrain==-999.):
        return None

    lat_wgts_train = np.tile(lat_wgts[None, None], ((Ytrain.shape[0], L, 1, 1)))
    train_dataset = CreateDataset(Xtrain, Ytrain, lat_wgts_train, DEVICE)
    train_dataloader = DataLoader(train_dataset, batch_size=B, shuffle=True)

    lat_wgts_val = np.tile(lat_wgts[None, None], ((Yval.shape[0], L, 1, 1)))
    val_dataset = CreateDataset(Xval, Yval, lat_wgts_val, DEVICE)
    val_dataloader = DataLoader(val_dataset, batch_size=B, shuffle=False)
    
    if telnet_version == 1:
        telnet = TelNet_Var(N, H, W, I, D, T, L, drop, latent_dim=latent_dim)
        loss_func = 'crps'
    elif telnet_version == 2:
        telnet = TelNet_v2(N, H, W, I, D, T, L, drop)
        loss_func = 'afcrps'
    else:
        raise ValueError(f'Unknown TelNet version: {telnet_version}. Use 1 or 2.')
    telnet.to(DEVICE)
    telnet_trainer = Trainer(telnet)
    telnet_trainer.train_model(train_dataloader, epochs, 0., lr, kl_weight, val_dataloader, loss_func)

    return deepcopy(telnet)

def patch_training(
        X: Dict[str, DataManager], 
        Y: DataManager,
        feat_order: Dict[int, List],
        patch_size: tuple,
        model_config:list,
        telnet_version: int,
        DEVICE):
    
    nunits, drop, latent_units, epochs, lr, kl_weight, batch_size, nfeats, time_steps, lead, nmembs = model_config
    H = Y['train'].shape[-2]
    W = Y['train'].shape[-1]
    I = nfeats
    D = nunits
    T = time_steps
    L = lead
    px, py = patch_size[1], patch_size[0]

    lats2d = Y.lat[:, None].repeat(W, 1)
    lat_wgts = np.cos(np.deg2rad(lats2d))
    lat_wgts = lat_wgts / lat_wgts.mean()
    lat_wgts_patches = [
        lat_wgts[i:i+py, j:j+px]
        for i in range(0, lat_wgts.shape[0], py)
        for j in range(0, lat_wgts.shape[1], px)
    ]

    X['auto'].patchify('train', px, py)
    X['auto'].patchify('val', px, py)
    Y.patchify('train', px, py)
    Y.patchify('val', px, py)
    Np = X['auto']['train'].shape[-3]

    Xstatic = month2onehot(Y['train']['time.month'].values)
    Xtrain = [[X['auto']['train'].isel(patch_seq=i).values,
               X['cov']['train'].sel(index_name=feat_order[i][0:I]).values, 
               Xstatic] 
               for i in range(Np)]
    Ytrain = [Y['train'].isel(patch_seq=i).values for i in range(Np)]

    Xstatic_val = month2onehot(Y['val']['time.month'].values)
    Xval = [[X['auto']['val'].isel(patch_seq=i).values,
             X['cov']['val'].sel(index_name=feat_order[i][0:I]).values, 
             Xstatic_val] 
             for i in range(Np)]
    Yval = [Y['val'].isel(patch_seq=i).values for i in range(Np)]
    
    if Np > 1:
        telnet_patches = nn.ModuleDict()
        for i in range(Np):
            telnet_i = exec_patch_training(Xtrain[i], Ytrain[i], Xval[i], Yval[i], lat_wgts_patches[i], batch_size, 
                                           1, py, px, I, D, T, L, drop, latent_units, epochs, kl_weight, lr, telnet_version, DEVICE)
            if telnet_i is not None:
                with torch.no_grad():
                    telnet_i.head = nn.Identity()
                telnet_patches[str(i)] = deepcopy(telnet_i)

    else:
        telnet_patches = exec_patch_training(Xtrain[0], Ytrain[0], Xval[0], Yval[0], lat_wgts_patches[0], batch_size, 
                                             nmembs, py, px, I, D, T, L, drop, latent_units, epochs, kl_weight, lr, telnet_version, DEVICE)

    return telnet_patches

def head_training(X: Dict[str, DataManager], 
                  Y: DataManager, 
                  telnet_patches: nn.ModuleDict, 
                  feat_order: Dict[int, List],
                  patch_size: tuple,
                  model_config:list,
                  DEVICE):
    
    nunits, drop, latent_units, epochs, lr, kl_weight, batch_size, nfeats, time_steps, lead, nmembs = model_config
    H = Y['train'].shape[-2]
    W = Y['train'].shape[-1]
    I = nfeats
    D = nunits
    T = time_steps
    L = lead
    px, py = patch_size[1], patch_size[0]
    lats2d = Y.lat[:, None].repeat(W, 1)
    lat_wgts = np.cos(np.deg2rad(lats2d))
    lat_wgts = lat_wgts / lat_wgts.mean()

    X['auto'].patchify('train', px, py)
    X['auto'].patchify('val', px, py)
    Np = X['auto']['train'].shape[-3]

    Xstatic = month2onehot(Y['train']['time.month'].values)
    Xtrain = [X['auto']['train'].values,
              np.stack([X['cov']['train'].sel(index_name=feat_order[i][0:I]).values for i in range(Np)], axis=3),
              Xstatic]
    Ytrain = Y['train'].values

    Xstatic_val = month2onehot(Y['val']['time.month'].values)
    Xval = [X['auto']['val'].values,
            np.stack([X['cov']['val'].sel(index_name=feat_order[i][0:I]).values for i in range(Np)], axis=3),
            Xstatic_val]
    Yval = Y['val'].values

    lat_wgts_train = np.tile(lat_wgts[None, None], ((Ytrain.shape[0], L, 1, 1)))
    train_dataset = CreateDataset(Xtrain, Ytrain, lat_wgts_train, DEVICE)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    lat_wgts_val = np.tile(lat_wgts[None, None], ((Yval.shape[0], L, 1, 1)))
    val_dataset = CreateDataset(Xval, Yval, lat_wgts_val, DEVICE)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    Np, Np_valid = compute_num_valid_patches(Y, patch_size)
    # if torch.cuda.device_count() > 1:
    #     print (f'Training model with data parallelized into {torch.cuda.device_count()} GPUs ...')
    #     telnet = TelNet_wrapper(nmembs, Np_valid, patch_size, H, W, I, D, T, L, drop, weight_scale)
    #     telnet.patches = telnet_patches.to(DEVICE)
    #     telnet = nn.DataParallel(telnet, device_ids=[i for i in range(torch.cuda.device_count())], dim=0)
    # else:
    telnet = TelNet_wrapper(nmembs, Np_valid, px, py, H, W, I, D, T, L, drop, weight_scale=0., device=DEVICE)
    telnet.patches = telnet_patches.to(DEVICE)
    telnet.to(DEVICE)

    telnet_trainer = Trainer(telnet)
    telnet_trainer.train_model(train_dataloader, epochs, 0., lr, kl_weight, val_dataloader)    

    return telnet

def training(X: Dict[str, DataManager], 
             Y: DataManager, 
             feat_order: Dict[int, List],
             patch_size: tuple,
             model_config: list,
             telnet_version: int,
             config_n: int,
             checkpoints_dir: str,
             DEVICE):

    X['auto']['train'] = X['auto']['train'].stack(samples=('time', 'model')).transpose('samples', ...)
    X['cov']['train'] = X['cov']['train'].stack(samples=('time', 'model')).transpose('samples', ...)
    Y['train'] = Y['train'].stack(samples=('time', 'model')).transpose('samples', ...)

    Np, Np_valid = compute_num_valid_patches(Y, patch_size)

    if not os.path.exists(f'{checkpoints_dir}/telnet_{config_n:04d}.pt'):
        if Np > 1:
            telnet_patches = patch_training(deepcopy(X), deepcopy(Y), feat_order, patch_size, model_config, telnet_version, DEVICE)
            telnet = head_training(deepcopy(X), deepcopy(Y), telnet_patches, feat_order, patch_size, model_config, DEVICE)
        else:
            telnet = patch_training(deepcopy(X), deepcopy(Y), feat_order, patch_size, model_config, telnet_version, DEVICE)

        torch.save(telnet.state_dict(), f'{checkpoints_dir}/telnet_{config_n:04d}.pt')  
    else:
        if Np > 1:
            telnet_patches = TelNet_wrapper(nmembs=model_config[-1], Np_valid=Np_valid, 
                                            px=patch_size, py=patch_size, 
                                            H=Y['train'].shape[-2], W=Y['train'].shape[-1], 
                                            I=model_config[7], D=model_config[0], T=model_config[8], 
                                            L=model_config[9], drop=model_config[1], 
                                            DEVICE=DEVICE)
            telnet_patches.load_state_dict(torch.load(f'{checkpoints_dir}/telnet_{config_n:04d}.pt'))
        else:
            if telnet_version == 1:
                telnet = TelNet_Var(model_config[-1], Y['train'].shape[-2], Y['train'].shape[-1],
                                   I=model_config[7], D=model_config[0], T=model_config[8],
                                   L=model_config[9], drop=model_config[1], latent_dim=model_config[2])
            elif telnet_version == 2:
                telnet = TelNet_v2(model_config[-1], Y['train'].shape[-2], Y['train'].shape[-1],
                                   I=model_config[7], D=model_config[0], T=model_config[8],
                                   L=model_config[9], drop=model_config[1])
            telnet.load_state_dict(torch.load(f'{checkpoints_dir}/telnet_{config_n:04d}.pt'))
            telnet.to(DEVICE)

    return telnet

def inference(X: Dict[str, DataManager], 
              Y: DataManager,
              feat_order: Dict[int, List],
              patch_size: tuple,
              nfeats: int,
              telnet: nn.ModuleList,
              DEVICE: str):
    
    px, py = patch_size[1], patch_size[0]

    X['auto'].patchify('val', px, py)
    Np = X['auto']['val'].shape[-3]
    
    Xstatic_val = month2onehot(Y['val']['time.month'].values)
    if Np != 1:
        Xval = [torch.as_tensor(X['auto']['val'].values.astype(np.float32), device=DEVICE),
                torch.as_tensor(np.stack([X['cov']['val'].sel(index_name=feat_order[i][0:nfeats]).values for i in range(Np)], axis=3).astype(np.float32), device=DEVICE),
                torch.as_tensor(Xstatic_val.astype(np.float32), device=DEVICE)]
    else:
        Xval = [torch.as_tensor(X['auto']['val'].values[:, :, 0].astype(np.float32), device=DEVICE),
                torch.as_tensor(X['cov']['val'].sel(index_name=feat_order[0][0:nfeats]).values.astype(np.float32), device=DEVICE),
                torch.as_tensor(Xstatic_val.astype(np.float32), device=DEVICE)]
    xmask = torch.where(Xval[0] == -999., 0., 1.).to(DEVICE)
    telnet.eval()
    with torch.no_grad():
        ypred, wgts, _, _ = telnet(Xval, xmask, perturb=True)  # B, L, N, H, W
    Ypred = ypred.detach().cpu().numpy()
    Wgts = wgts.detach().cpu().numpy()

    return Ypred, Wgts

def evaluate(Y: DataManager, 
             Ypred: np.ndarray,
             init_months: list=[1, 4, 7, 10],
             lead: int=6):

    lats = Y['val'].lat.values
    lons = Y['val'].lon.values

    nyrs = Y['val'].shape[0]//12
    nvalid_points = np.where(Y['val'].sel(lat=lats, lon=lons).values[0, 0].reshape(-1)!=-999.)[0].shape[0]
    nmembs = Ypred.shape[2]
    x, y = np.meshgrid(lons, lats)
    
    RMSE = np.full((4, 6, len(lats), len(lons)), np.nan)
    RPS = np.full((4, 6, len(lats), len(lons)), np.nan)
    SSR = np.full((4, 6, len(lats), len(lons)), np.nan)
    # Rank histogram
    ranks = np.full((4, 6, nyrs*nvalid_points), np.nan)
    ranks_ext = np.full((4, 6, nyrs*nvalid_points), np.nan)
    # Reliability and sharpness diagrams
    ncategs = 3
    # PCA
    npcs = 2
    # bins = np.linspace(0., 1., 11)
    bins = np.linspace(0., 1., 6)
    obs_freq = np.full((4, 6, ncategs, len(bins)-1), np.nan)
    prob_avg = np.full((4, 6, ncategs, len(bins)-1), np.nan)
    pred_marginal = np.full((4, 6, ncategs, len(bins)-1), np.nan)
    rel = np.full((4, 6, ncategs), np.nan)
    res = np.full((4, 6, ncategs), np.nan)
    pc_coefs = np.full((2, 4, 6, npcs), np.nan)
    pc_loadings = np.full((2, 4, 6, npcs, len(lats), len(lons)), np.nan)
    
    for n, i in enumerate(init_months):
        idcs = np.where((Y['val']['time.month'].values == i))[0]
        Yval_i = Y['val'].sel(lat=lats, lon=lons)[idcs]
        time_axis = np.concatenate([pd.date_range(j, periods=lead, freq='MS') for j in Yval_i.time.values])
        Yval_i = Yval_i.stack(time_stacked=('time', 'time_seq'), create_index=False).drop(('time', 'time_seq')).squeeze().rename(time_stacked='time').assign_coords({'time': time_axis}).transpose('time', 'lat', 'lon')
        Yval_i = xr.where(Yval_i==-999., np.nan, Yval_i)
        years = Yval_i[0::lead]['time.year'].values

        Ypred_i = Ypred[idcs].reshape(-1, nmembs, len(lats), len(lons))
        Yq33 = Y.q33.sel(time=time_axis, lat=lats, lon=lons, model='ERA5').values
        Yq66 = Y.q66.sel(time=time_axis, lat=lats, lon=lons, model='ERA5').values
        Ymn = Y.mn.sel(time=time_axis, lat=lats, lon=lons, model='ERA5').values
        Ystd = Y.std.sel(time=time_axis, lat=lats, lon=lons, model='ERA5').values
        
        Yval_i_categ, _, _ = scalar2categ(Yval_i.values, ncategs, 'one-hot', Yq33, Yq66)
        Ypred_i_probs, _, _ = scalar2categ(Ypred_i, ncategs, 'one-hot', Yq33, Yq66, count=True)
        Yval_i_total = compute_anomalies(Yval_i.values, Ymn, Ystd, reverse=True)
        Ypred_i_total = compute_anomalies(Ypred_i, np.tile(Ymn[:, None], (1, nmembs, 1, 1)), np.tile(Ystd[:, None], (1, nmembs, 1, 1)), reverse=True)
        for l in range(lead):
            rmse_i_l = EvalMetrics.RMSE(Yval_i.values[l::lead], Ypred_i.mean(1)[l::lead])  # H, W
            RMSE[n, l] = rmse_i_l
            # PCA applit to observations
            pca = PCA(npcs)
            nan_mask = np.isnan(Yval_i.values[l::lead])
            pca_data_in = np.where(nan_mask, -999, Yval_i.values[l::lead]).reshape(-1, Yval_i.values.shape[-2]*Yval_i.values.shape[-1])
            pca.fit(pca_data_in)
            pc_coefs[0, n, l] = pca.explained_variance_ratio_
            pc_loadings[0, n, l] = pca.components_.reshape(2, Yval_i.values.shape[-2], Yval_i.values.shape[-1])
            # PCA applit to TelNet predictions
            pca = PCA(npcs)
            nan_mask = np.isnan(Ypred_i.mean(1)[l::lead])
            pca_data_in = np.where(nan_mask, -999, Ypred_i.mean(1)[l::lead]).reshape(-1, Ypred_i.shape[-2]*Ypred_i.shape[-1])
            pca.fit(pca_data_in)
            pc_coefs[1, n, l] = pca.explained_variance_ratio_
            pc_loadings[1, n, l] = pca.components_.reshape(2, Ypred_i.mean(1).shape[-2], Ypred_i.shape[-1])
            rps_i_l = EvalMetrics.RPS(Yval_i_categ[l::lead].transpose(1, 0, 2, 3), Ypred_i_probs[l::lead].transpose(1, 0, 2, 3))  # H, W
            RPS[n, l] = rps_i_l
            ssr_i_l = EvalMetrics.SSR(Yval_i_total[l::lead], Ypred_i_total[l::lead])
            SSR[n, l] = ssr_i_l
            ranks_i_l = EvalMetrics.obs_rank(Yval_i.values[l::lead], Ypred_i[l::lead])
            ranks[n, l] = ranks_i_l
            ranks_ext_i_l = EvalMetrics.obs_rank(Yval_i.values[l::lead], Ypred_i[l::lead], 1)
            ranks_ext[n, l] = ranks_ext_i_l
            obs_freq_i_l, prob_avg_i_l, pred_marginal_i_l, rel_i_l, res_i_l = EvalMetrics.calibration_refinement_functions(Yval_i_categ[l::lead].transpose(1, 0, 2, 3), 
                                                                                                                           Ypred_i_probs[l::lead].transpose(1, 0, 2, 3), 
                                                                                                                           bins)
            obs_freq[n, l] = obs_freq_i_l
            prob_avg[n, l] = prob_avg_i_l
            pred_marginal[n, l] = pred_marginal_i_l
            rel[n, l] = rel_i_l
            res[n, l] = res_i_l

    return RMSE, RPS, SSR, ranks, ranks_ext, obs_freq, prob_avg, pred_marginal, rel, res, pc_coefs, pc_loadings

def split_validation(
        X: Dict[str, DataManager], 
        Y: DataManager, 
        train_samples, 
        val_samples,
        feat_order: Dict[int, List],
        patch_size: tuple,
        model_config: pd.DataFrame,
        models_lists: Dict[str, List],
        telnet_version: int,
        seeds: np.ndarray,
        checkpoints_dir: str,
        DEVICE: bool
    ):
    
    config_n = int(model_config.name)
    config = model_config.values
    config = [int(x) if x % 1 == 0 else float(x) for x in config]
    nfeats = config[-4]
    time_steps = config[-3]
    lead = config[-2]
    
    Xdm, Ydm = split_dataset(X, Y, train_samples, val_samples, nfeats, time_steps, lead, models_lists)
    metrics = [[], [], [], [], [], [], [], [], [], [], [], []]  # RMSE, RPS, SSR, ranks, ranks_ext, obs_freq, prob_avg, pred_marginal, rel, res, PCA_coefs, PCA_loadings
    final_wgts = []
    ypreds = []
    init_time = datetime.now()
    print (f'Training config {config_n} ...')
    telnet = training(deepcopy(Xdm), deepcopy(Ydm), feat_order, patch_size, config, telnet_version, config_n, checkpoints_dir, DEVICE)
    print (f'Training config {config_n} completed in {datetime.now() - init_time}.')
    for seed_n in seeds:
        init_time = datetime.now()
        print (f'Running inference for seed {seed_n} ...')
        # set_seed(seed_n)
        Ypred, Wgts = inference(deepcopy(Xdm), deepcopy(Ydm), feat_order, patch_size, nfeats, telnet, DEVICE)
        RMSE_, RPS_, SSR_, ranks_, ranks_ext_, obs_freq_, prob_avg_, pred_marginal_, rel_, res_, pc_coefs_, pc_loadings_ = evaluate(deepcopy(Ydm), Ypred, lead=lead)
        metrics[0].append(RMSE_)
        metrics[1].append(RPS_)
        metrics[2].append(SSR_)
        metrics[3].append(ranks_)
        metrics[4].append(ranks_ext_)
        metrics[5].append(obs_freq_)
        metrics[6].append(prob_avg_)
        metrics[7].append(pred_marginal_)
        metrics[8].append(rel_)
        metrics[9].append(res_)
        metrics[10].append(pc_coefs_)
        metrics[11].append(pc_loadings_)
        final_wgts.append(Wgts)
        ypreds.append(Ypred)
        print (f'Inference for seed {seed_n} completed in {datetime.now() - init_time}.')

    for i, metric in enumerate(metrics):
        metrics[i] = np.stack(metric, axis=0)
    final_wgts = np.stack(final_wgts, axis=0)  # (nseeds, B, L, I) or (nseeds, B, L, I, Np)
    ypreds = np.stack(ypreds, axis=0)  # nseeds, B, L, N, H, W
 
    del telnet
    torch.cuda.empty_cache()

    return Ydm, metrics, final_wgts, ypreds

def main(X, Y, feat_order, config_row, seeds, nmodels, cmip6_ensmn, use_era5, telnet_version, DEVICE):

    """
    seed_n: int, 
    X: Dict[str, DataManager], 
    Y: DataManager, 
    feat_order: Dict[int, List],
    search_arr: np.ndarray,
    seeds: np.ndarray, 
    nmodels: int
    cmip6_ensmn: bool,
    use_era5: bool,
    telnet_version: int,
    DEVICE: str
    This function performs the model selection process for the TelNet model.
    """

    init_time = datetime.now()
    
    patch_size = Y['var'].shape[-2:]  # (py, px)
    index_list = X['cov']['var'].index_name.values
    config_n = int(config_row.name)
    config = config_row.values
    config = [int(x) if x % 1 == 0 else float(x) for x in config]
    nfeats = config[-4]
    nseeds = len(seeds)
    
    train_yrs, val_yrs, test_yrs = split_sample()
    if use_era5:
        train_yrs = train_yrs[train_yrs >= 1941]
        models_list = {'train': ['ERA5'], 'val': 'ERA5'}
    else:
        models_list = {'train': sample(get_cmip6_names(), nmodels), 'val': 'ERA5'}
    if cmip6_ensmn:
        sulfix = 'ensmn'
    else:
        if not use_era5:
            sulfix = 'models'
        else:
            nmodels = 1
            sulfix = 'era5'
    sulfix += f'-v{telnet_version}'
    checkpoints_dir = f'{exp_data_dir}/checkpoints_sel/{nmodels}_{sulfix}'
    
    metric_names = ['RMSE', 'RPS', 'SSR', 'ranks', 'ranks_ext', 'obs_freq', 'prob_avg', 'pred_marginal', 'rel', 'res', 'PCA_coefs', 'PCA_loadings']
    metrics = [None]*len(metric_names)
    for i, metric in enumerate(metric_names):
        if os.path.exists(os.path.join(checkpoints_dir, f'{metric}_{nmodels}_{sulfix}_{config_n:04d}_{nseeds:04d}.npy')):
            metrics[i] = np.load(os.path.join(checkpoints_dir, f'{metric}_{nmodels}_{sulfix}_{config_n:04d}_{nseeds:04d}.npy'), allow_pickle=True)
    if all([True if metric is not None else False for metric in metrics]):
        print (f'All metrics already computed for config {config_n}')
        return

    print (f'Preprocessing data ...')
    X, Y, models_list = preprocess_data(X, Y, models_list, cmip6_ensmn)

    print (f'Training config {config_n}')
    Ydm, metrics_config, VS_wgts, ypreds = split_validation(deepcopy(X), deepcopy(Y), train_yrs, val_yrs, feat_order, patch_size, config_row, models_list, telnet_version, seeds, checkpoints_dir, DEVICE)

    save_varsel_wgts(Ydm, VS_wgts, patch_size, index_list, feat_order, nfeats, checkpoints_dir, f'varsel_{config_n:04d}_{nseeds:04d}')
    # save_ypred(Ydm, ypreds, checkpoints_dir, f'ypred_{config_n:04d}_{nseeds:04d}')

    for i, metric in enumerate(metric_names):
        np.save(os.path.join(checkpoints_dir, f'{metric}_{nmodels}_{sulfix}_{config_n:04d}_{nseeds:04d}.npy'), np.stack(metrics_config[i], axis=0))
    np.save(os.path.join(checkpoints_dir, f'models_list_{nmodels}_{sulfix}_{config_n:04d}_{nseeds:04d}.npy'), np.array(models_list['train']))


if __name__ == '__main__':

    main()
