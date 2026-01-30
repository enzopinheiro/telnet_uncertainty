from calendar import monthrange
from copy import deepcopy
import os
from sklearn.decomposition import PCA
import torch
import xarray as xr
import numpy as np
import pandas as pd
import torch.nn as nn
from typing import Dict, List
from random import choices, sample
from torch.utils.data import DataLoader
from models.model import TelNet_Var, TelNet_v2, TelNet_wrapper, Trainer
from utilities.plots import plot_obs_ypred_maps
from utils import CreateDataset, DataManager, EvalMetrics, make_dir, preprocess_num_models
from utils import DEVICE, exp_data_dir, exp_results_dir
from utils import month2onehot, set_seed, compute_anomalies, scalar2categ, compute_num_valid_patches, load_metric_array, save_metric_array


def save_varsel_wgts(Ydm, VSweights, patch_size, index_list, feat_order_dict, nfeats, outdir, fname):

    nsamples = VSweights.shape[0]
    px, py = patch_size[1], patch_size[0]
    if len(VSweights.shape) == 4:   # Only one patch
        dims_vs = ['samples', 'time', 'lead', 'index']
        dvars = {'VSweights': (dims_vs, VSweights)}
        coords = {'samples': (['samples'], np.arange(nsamples)),
                  'time': (['time'], Ydm['test']['time'].values),
                  'lead': (['lead'], Ydm['test']['time_seq'].values),
                  'index': (['index'], np.append(['ylag'], feat_order_dict[0][:nfeats]))}
    else:  # Multiple patches
        npatches = VSweights.shape[3]
        lat_patch = Ydm['test'].lat.values[::py]
        nlat_patch = len(lat_patch)
        lon_patch = Ydm['test'].lon.values[::px]
        nlon_patch = len(lon_patch)
        Wgts_full = np.zeros((Ydm['test'].shape[0], Ydm['test'].shape[1], 1+len(index_list), npatches))  # B, L, 1+Ktotal, Np
        for p in range(npatches):
            feat_idx = np.append([0], np.argwhere(np.isin(np.array(index_list), np.array(feat_order_dict[p]))).flatten()+1)
            Wgts_full[:, :, feat_idx, p] = VSweights[:, :, :, p]
        Wgts_full = Wgts_full.reshape(Ydm['test'].shape[0], Ydm['test'].shape[1], 1+len(index_list), nlat_patch, nlon_patch)
        dims_vs = ['samples', 'time', 'lead', 'index', 'lat', 'lon']
        dvars = {'VSweights': (dims_vs, Wgts_full)}
        coords = {'samples': (['samples'], np.arange(nsamples)),
                  'time': (['time'], Ydm['test']['time'].values),
                  'lead': (['lead'], Ydm['test']['time_seq'].values),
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

    nsamples = ypreds.shape[0]
    dims_ypred = ['samples', 'time', 'lead', 'nmembs', 'lat', 'lon']
    dvars = {'ypred': (dims_ypred, ypreds)}
    coords = {'samples': (['samples'], np.arange(nsamples)),
                'time': (['time'], Ydm['test']['time'].values),
                'lead': (['lead'], Ydm['test']['time_seq'].values),
                'nmembs': (['nmembs'], np.arange(ypreds.shape[3])),
                'lat': (['lat'], Ydm['test'].lat.values),
                'lon': (['lon'], Ydm['test'].lon.values)}
    ds = xr.Dataset(data_vars=dvars, coords=coords)
    ds.to_netcdf(f'{outdir}/{fname}.nc')

    return ds

def save_var(Ydm, var, outdir, fname):

    """
    Saves variance arrays to a netCDF file.
    """

    dims_var = ['time', 'lead', 'ncategs', 'lat', 'lon']
    dvars = {'var': (dims_var, var)}
    coords = {'time': (['time'], Ydm['test']['time'].values),
              'lead': (['lead'], Ydm['test']['time_seq'].values),
              'ncategs': (['ncategs'], np.arange(var.shape[2])),
              'lat': (['lat'], Ydm['test'].lat.values),
              'lon': (['lon'], Ydm['test'].lon.values)}
    ds = xr.Dataset(data_vars=dvars, coords=coords)
    ds.to_netcdf(f'{outdir}/{fname}.nc')

    return ds

def preprocess_data(
        Xdm: Dict[str, DataManager], 
        Ydm: DataManager, 
        train_yrs: np.ndarray, 
        val_yrs: np.ndarray, 
        test_yrs: np.ndarray,
        time_steps: int = 2,
        lead: int = 6,
        use_era5: bool = False,
        cmip6_ensmn: bool=False,
    ):
    
    print ('Preprocessing data ...')
    if not use_era5:
        models_train = [i for i in Ydm['var'].model.values if i != 'ERA5']
    else:
        models_train = ['ERA5']

    stat_yrs = np.arange(1952, 1981)
    Xdm['auto'].monthly2seasonal('var', 'sum', True)
    if cmip6_ensmn:
        cmip6_ensmn_auto = Xdm['auto']['var'].sel(model=models_train).mean('model', skipna=True).expand_dims({'model': ['ENSMN']})
        Xdm['auto']['var'] = xr.concat([cmip6_ensmn_auto, Xdm['auto']['var'].sel(model=['ERA5'])], dim='model').transpose('time', 'model', 'lat', 'lon')
    Xdm['auto'].compute_statistics(stat_yrs, ['mean', 'std'], 'var')
    Xdm['auto'].to_anomalies('var', stdized=True)
    Xdm['auto'].apply_detrend()
    Xdm['auto'].add_time_seq_dim('var', time_steps)
    Xdm['auto'].replace_nan('var', -999.)

    if cmip6_ensmn:
        cmip6_ensmn_cov = Xdm['cov']['var'].sel(model=models_train).mean('model', skipna=True).expand_dims({'model': ['ENSMN']})
        Xdm['cov']['var'] = xr.concat([cmip6_ensmn_cov, Xdm['cov']['var'].sel(model=['ERA5'])], dim='model').transpose('time', 'model', 'index_name')
    Xdm['cov'].apply_detrend()
    Xdm['cov'].add_time_seq_dim('var', time_steps)
    Xdm['cov'].replace_nan('var', -999.)
    
    Ydm.monthly2seasonal('var', 'sum', True)
    if cmip6_ensmn:
        cmip6_ensmn_Y = Ydm['var'].sel(model=models_train).mean('model', skipna=True).expand_dims({'model': ['ENSMN']})
        Ydm['var'] = xr.concat([cmip6_ensmn_Y, Ydm['var'].sel(model=['ERA5'])], dim='model').transpose('time', 'model', 'lat', 'lon')
        models_train = ['ENSMN']
    Ydm.compute_statistics(stat_yrs, ['mean', 'std'], 'var') 
    Ydm.to_anomalies('var', stdized=True)
    Ydm.apply_detrend()
    Ydm.compute_statistics(stat_yrs, ['terciles'], 'var')
    Ydm.add_time_seq_dim('var', lead, 'lead')
    Ydm.replace_nan('var', -999.)

    time_range = pd.date_range(Xdm['auto']['var'].time.values[0], 
                               Ydm['var'].time.values[-2], freq='MS')
    X_train_samples = [j.to_datetime64() for i in train_yrs for j in time_range if j.year == i]
    Y_train_samples = [(j+pd.DateOffset(months=1)).to_datetime64() for i in train_yrs for j in time_range if j.year == i]
    X_val_samples = [j.to_datetime64() for i in val_yrs for j in time_range if j.year == i]
    Y_val_samples = [(j+pd.DateOffset(months=1)).to_datetime64() for i in val_yrs for j in time_range if j.year == i]
    X_test_samples = [j.to_datetime64() for i in test_yrs for j in time_range if j.year == i]
    Y_test_samples = [(j+pd.DateOffset(months=1)).to_datetime64() for i in test_yrs for j in time_range if j.year == i]
    
    # Making sure no season is in both train and val
    X_train_samples = [i for i in X_train_samples 
                       if not np.isin(pd.date_range(start=i, periods=lead, freq='MS'), X_val_samples).any()
                          and
                          not np.isin(pd.date_range(end=i, periods=lead, freq='MS'), X_val_samples).any()]
    Y_train_samples = [i for i in Y_train_samples 
                       if not np.isin(pd.date_range(start=i, periods=lead, freq='MS'), Y_val_samples).any()
                          and
                          not np.isin(pd.date_range(end=i, periods=lead, freq='MS'), Y_val_samples).any()]

    Xdm['auto'].create_subsamples(['train', 'val', 'test'], [X_train_samples, X_val_samples, X_test_samples], 'var')
    Xdm['cov'].create_subsamples(['train', 'val', 'test'], [X_train_samples, X_val_samples, X_test_samples], 'var')
    Ydm.create_subsamples(['train', 'val', 'test'], [Y_train_samples, Y_val_samples, Y_test_samples], 'var')
    
    if 'ENSMN' in Ydm['var'].model.values:
        Xdm['auto']['train'] = Xdm['auto']['train'].sel(model=['ENSMN'])
        Xdm['cov']['train'] = Xdm['cov']['train'].sel(model=['ENSMN'])
        Ydm['train'] = Ydm['train'].sel(model=['ENSMN'])
    else:
        Xdm['auto']['train'] = Xdm['auto']['train'].sel(model=models_train)
        Xdm['cov']['train'] = Xdm['cov']['train'].sel(model=models_train)
        Ydm['train'] = Ydm['train'].sel(model=models_train)
    Xdm['auto']['val'] = Xdm['auto']['val'].sel(model='ERA5')
    Xdm['cov']['val'] = Xdm['cov']['val'].sel(model='ERA5')
    Ydm['val'] = Ydm['val'].sel(model='ERA5')

    Xdm['auto']['test'] = Xdm['auto']['test'].sel(model='ERA5')
    Xdm['cov']['test'] = Xdm['cov']['test'].sel(model='ERA5')
    Ydm['test'] = Ydm['test'].sel(model='ERA5')

    Xdm = {'auto': Xdm['auto'], 'cov': Xdm['cov']}

    return Xdm, Ydm

def read_sample_files(seed_n, train_yrs=None, val_yrs=None, test_yrs=None):

    if os.path.exists(f'{exp_data_dir}/test_years_{seed_n}.txt'):
        test_yrs = np.sort(np.loadtxt(f'{exp_data_dir}/test_years_{seed_n}.txt', dtype=int))
    else:
        np.savetxt(f'{exp_data_dir}/test_years_{seed_n}.txt', test_yrs, fmt='%i')
    if os.path.exists(f'{exp_data_dir}/val_years_{seed_n}.txt'):
        val_yrs = np.sort(np.loadtxt(f'{exp_data_dir}/val_years_{seed_n}.txt', dtype=int))
    else:
        np.savetxt(f'{exp_data_dir}/val_years_{seed_n}.txt', val_yrs, fmt='%i')
    if os.path.exists(f'{exp_data_dir}/train_years_{seed_n}.txt'):
        train_yrs = np.sort(np.loadtxt(f'{exp_data_dir}/train_years_{seed_n}.txt', dtype=int))
    else:
        np.savetxt(f'{exp_data_dir}/train_years_{seed_n}.txt', train_yrs, fmt='%i')
    return train_yrs, val_yrs, test_yrs

def split_sample():

    train_samples = np.arange(1851, 1993)  # Fixed
    val_samples = np.arange(1993, 2003)
    test_samples = np.arange(2003, 2023)
    test_samples = choices(test_samples, k=len(test_samples))  # Bootstrapping test set
        
    return train_samples, val_samples, test_samples

def exec_patch_training(Xtrain, Ytrain, Xval, Yval, lat_wgts, B, N, H, W, I, D, T, L, drop, latent_dim, epochs, kl_weight, lr, telnet_version):

    if np.all(Ytrain==-999.):
        return None

    lat_wgts_train = np.tile(lat_wgts[None, None], ((Ytrain.shape[0], L, 1, 1)))
    train_dataset = CreateDataset(Xtrain, Ytrain, lat_wgts_train, DEVICE)
    train_dataloader = DataLoader(train_dataset, batch_size=B, shuffle=True)

    lat_wgts_val = np.tile(lat_wgts[None, None], ((Yval.shape[0], L, 1, 1)))
    val_dataset = CreateDataset(Xval, Yval, lat_wgts_val, DEVICE)
    val_dataloader = DataLoader(val_dataset, batch_size=B, shuffle=False)
    
    if torch.cuda.device_count() > 1:
        print (f'Training model with data parallelized into {torch.cuda.device_count()} GPUs ...')
        if telnet_version == 1:    
            telnet = TelNet_Var(N, H, W, I, D, T, L, drop, latent_dim=latent_dim)
            loss_func = 'crps'
        elif telnet_version == 2:
            telnet = TelNet_v2(N, H, W, I, D, T, L, drop)
            loss_func = 'afcrps'
        telnet = nn.DataParallel(telnet, device_ids=[i for i in range(torch.cuda.device_count())], dim=0)
    else:
        if telnet_version == 1:    
            telnet = TelNet_Var(N, H, W, I, D, T, L, drop, latent_dim=latent_dim)
            loss_func = 'crps'
        elif telnet_version == 2:
            telnet = TelNet_v2(N, H, W, I, D, T, L, drop)
            loss_func = 'afcrps'
    
    telnet.to(DEVICE)
    telnet_trainer = Trainer(telnet)
    telnet_trainer.train_model(train_dataloader, epochs, 0., lr, kl_weight, val_dataloader, loss_func)

    return deepcopy(telnet)

def patch_training(
        X: Dict[str, DataManager], 
        Y: DataManager,
        feat_order: Dict[int, List],
        patch_size: int,
        model_config:list,
        telnet_version: int):
    
    nunits, drop, latent_dim, epochs, lr, kl_weight, batch_size, nfeats, time_steps, lead, nmembs = model_config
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
                                        1, py, px, I, D, T, L, drop, latent_dim, epochs, kl_weight, lr, telnet_version)
            if telnet_i is not None:
                with torch.no_grad():
                    telnet_i.head = nn.Identity()
                telnet_patches[str(i)] = deepcopy(telnet_i)
    else:
        telnet_patches = exec_patch_training(Xtrain[0], Ytrain[0], Xval[0], Yval[0], lat_wgts_patches[0], batch_size, 
                                             nmembs, py, px, I, D, T, L, drop, latent_dim, epochs, kl_weight, lr, telnet_version)

    return telnet_patches

def head_training(X: Dict[str, DataManager], 
                  Y: DataManager, 
                  telnet_patches: nn.ModuleDict, 
                  feat_order: Dict[int, List],
                  patch_size: int,
                  model_config:list):
    
    nunits, drop, latent_dim, epochs, lr, kl_weight, batch_size, nfeats, time_steps, lead, nmembs = model_config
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

    Np_valid = compute_num_valid_patches(Y, patch_size)
    if torch.cuda.device_count() > 1:
        print (f'Training model with data parallelized into {torch.cuda.device_count()} GPUs ...')
        telnet = TelNet_wrapper(nmembs, Np_valid, patch_size, H, W, I, D, T, L, drop, 0., DEVICE)
        telnet.patches = telnet_patches
        telnet = nn.DataParallel(telnet, device_ids=[i for i in range(torch.cuda.device_count())], dim=0)
    else:
        telnet = TelNet_wrapper(nmembs, Np_valid, patch_size, H, W, I, D, T, L, drop, 0., DEVICE)
        telnet.patches = telnet_patches
    telnet.to(DEVICE)

    telnet_trainer = Trainer(telnet)
    telnet_trainer.train_model(train_dataloader, epochs, 0., lr, kl_weight, val_dataloader)    

    return telnet

def read_telnet(height: int,
                width: int,
                Np: int,
                Np_valid: list,
                patch_size: int,
                model_config: list,
                telnet_version: int,
                config_n: int,
                checkpoints_dir: str):
    
    if Np > 1:
        telnet_patches = TelNet_wrapper(nmembs=model_config[-1], Np_valid=Np_valid, 
                                        px=patch_size, py=patch_size, 
                                        H=height, W=width, 
                                        I=model_config[7], D=model_config[0], T=model_config[8], 
                                        L=model_config[9], drop=model_config[1], 
                                        DEVICE=DEVICE)
        telnet_patches.load_state_dict(torch.load(f'{checkpoints_dir}/telnet_{config_n:04d}.pt'))
    else:
        if telnet_version == 1:
            telnet = TelNet_Var(model_config[-1], height, width,
                                I=model_config[7], D=model_config[0], T=model_config[8],
                                L=model_config[9], drop=model_config[1], latent_dim=model_config[2])
        elif telnet_version == 2:
            telnet = TelNet_v2(model_config[-1], height, width,
                                I=model_config[7], D=model_config[0], T=model_config[8],
                                L=model_config[9], drop=model_config[1])
        telnet.load_state_dict(torch.load(f'{checkpoints_dir}/telnet_{config_n:04d}.pt'))
        telnet.to(DEVICE)

    return telnet

def inference(X: Dict[str, DataManager], 
              Y: DataManager,
              feat_order: Dict[int, List],
              patch_size: int,
              nfeats: int,
              telnet: nn.ModuleList,
              dset='val'):
    
    px, py = patch_size[1], patch_size[0]

    X['auto'].patchify(dset, px, py)
    Np = X['auto'][dset].shape[-3]
    
    Xstatic_val = month2onehot(Y[dset]['time.month'].values)
    if Np != 1:
        Xval = [torch.as_tensor(X['auto'][dset].values.astype(np.float32), device=DEVICE),
                torch.as_tensor(np.stack([X['cov'][dset].sel(index_name=feat_order[i][0:nfeats]).values for i in range(Np)], axis=3).astype(np.float32), device=DEVICE),
                torch.as_tensor(Xstatic_val.astype(np.float32), device=DEVICE)]
    else:
        Xval = [torch.as_tensor(X['auto'][dset].values[:, :, 0].astype(np.float32), device=DEVICE),
                torch.as_tensor(X['cov'][dset].sel(index_name=feat_order[0][0:nfeats]).values.astype(np.float32), device=DEVICE),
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
             baseline_models: dict,
             init_months: list=[1, 4, 7, 10],
             lead: int=6):

    lats = Y['test'].lat.values
    lons = Y['test'].lon.values

    nyrs = Y['test'].shape[0]//12
    nvalid_points = np.where(Y['test'].sel(lat=lats, lon=lons).values[0, 0].reshape(-1)!=-999.)[0].shape[0]
    nmembs = Ypred.shape[2]
    
    RMSE = np.full((len(baseline_models[11])+1, 4, 6, len(lats), len(lons)), np.nan)
    RPS = np.full((len(baseline_models[11])+1, 4, 6, len(lats), len(lons)), np.nan)
    # Rank histogram
    ranks = np.full((len(baseline_models[11])+1, 4, 6, nyrs*nvalid_points), np.nan)
    ranks_ext = np.full((len(baseline_models[11])+1, 4, 6, nyrs*nvalid_points), np.nan)
    # Reliability and sharpness diagrams
    ncategs = 3
    # PCA
    npcs = 2
    # bins = np.linspace(0., 1., 11)
    bins = np.linspace(0., 1., 6)
    obs_freq = np.full((len(baseline_models[11])+1, 4, 6, ncategs, len(bins)-1), np.nan)
    prob_avg = np.full((len(baseline_models[11])+1, 4, 6, ncategs, len(bins)-1), np.nan)
    pred_marginal = np.full((len(baseline_models[11])+1, 4, 6, ncategs, len(bins)-1), np.nan)
    rel = np.full((len(baseline_models[11])+1, 4, 6, ncategs), np.nan)
    res = np.full((len(baseline_models[11])+1, 4, 6, ncategs), np.nan)
    pc_coefs = np.full((len(baseline_models[11])+2, 4, 6, npcs), np.nan)
    pc_loadings = np.full((len(baseline_models[11])+2, 4, 6, npcs, len(lats), len(lons)), np.nan)
    
    for n, i in enumerate(init_months):
        baseline_models_i = baseline_models[i+1]
        idcs = np.where((Y['test']['time.month'].values == i))[0]
        Yval_i = Y['test'].sel(lat=lats, lon=lons)[idcs]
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
        for l in range(lead):
            rmse_i_l = EvalMetrics.RMSE(Yval_i.values[l::lead], Ypred_i.mean(1)[l::lead])  # H, W
            RMSE[0, n, l] = rmse_i_l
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
            RPS[0, n, l] = rps_i_l
            ranks_i_l = EvalMetrics.obs_rank(Yval_i.values[l::lead], Ypred_i[l::lead])
            ranks[0, n, l] = ranks_i_l
            ranks_ext_i_l = EvalMetrics.obs_rank(Yval_i.values[l::lead], Ypred_i[l::lead], 1)
            ranks_ext[0, n, l] = ranks_ext_i_l
            obs_freq_i_l, prob_avg_i_l, pred_marginal_i_l, rel_i_l, res_i_l = EvalMetrics.calibration_refinement_functions(Yval_i_categ[l::lead].transpose(1, 0, 2, 3), 
                                                                                                                           Ypred_i_probs[l::lead].transpose(1, 0, 2, 3), 
                                                                                                                           bins)
            obs_freq[0, n, l] = obs_freq_i_l
            prob_avg[0, n, l] = prob_avg_i_l
            pred_marginal[0, n, l] = pred_marginal_i_l
            rel[0, n, l] = rel_i_l
            res[0, n, l] = res_i_l           

        for m, model in enumerate(baseline_models_i):
            model_time = [i for i in time_axis if i in model.time.values]
            Ypred_num_i = model.sel(time=model_time, lat=lats, lon=lons) #.values

            nmembs_num = Ypred_num_i.shape[1]
            Ymn = Y.mn.sel(time=model_time, lat=lats, lon=lons, model='ERA5').values
            Ystd = Y.std.sel(time=model_time, lat=lats, lon=lons, model='ERA5').values
            Ypred_num_anom_i = (Ypred_num_i.values - np.tile(Ymn[:, None], (1, nmembs_num, 1, 1)))/np.tile(Ystd[:, None], (1, nmembs_num, 1, 1))
            
            if nmembs_num > 1:
                Yq33 = Y.q33.sel(time=model_time, lat=lats, lon=lons, model='ERA5').values
                Yq66 = Y.q66.sel(time=model_time, lat=lats, lon=lons, model='ERA5').values
                Ypred_num_i_probs, _, _ = scalar2categ(Ypred_num_anom_i, 3, 'one-hot', Yq33, Yq66, count=True)
            for l in range(3, lead):
                rmse_i_l = EvalMetrics.RMSE(Yval_i.values[l::lead], Ypred_num_anom_i.mean(1)[l-3::(lead-3)])
                RMSE[m+1, n, l] = rmse_i_l
                pca = PCA(npcs)
                nan_mask = np.isnan(Ypred_num_anom_i.mean(1)[l-3::(lead-3)])
                pca_data_in = np.where(nan_mask, -999, Ypred_num_anom_i.mean(1)[l-3::(lead-3)]).reshape(-1, Ypred_num_anom_i.shape[-2]*Ypred_num_anom_i.shape[-1])
                pca.fit(pca_data_in)
                pc_coefs[m+2, n, l] = pca.explained_variance_ratio_
                pc_loadings[m+2, n, l] = pca.components_.reshape(2, Ypred_num_anom_i.shape[-2], Ypred_num_anom_i.shape[-1])
                if nmembs_num > 1:
                    rps_i_l = EvalMetrics.RPS(Yval_i_categ[l::lead].transpose(1, 0, 2, 3), Ypred_num_i_probs[l-3::(lead-3)].transpose(1, 0, 2, 3))
                    RPS[m+1, n, l] = rps_i_l
                    ranks_i_l = EvalMetrics.obs_rank(Yval_i.values[l::lead], Ypred_num_anom_i[l-3::(lead-3)])
                    ranks[m+1, n, l] = ranks_i_l
                    ranks_ext_i_l = EvalMetrics.obs_rank(Yval_i.values[l::lead], Ypred_num_anom_i[l-3::(lead-3)], 1)
                    ranks_ext[m+1, n, l] = ranks_ext_i_l
                    obs_freq_i_l, prob_avg_i_l, pred_marginal_i_l, rel_i_l, res_i_l = EvalMetrics.calibration_refinement_functions(Yval_i_categ[l::lead].transpose(1, 0, 2, 3), 
                                                                                                                                   Ypred_num_i_probs[l-3::(lead-3)].transpose(1, 0, 2, 3), 
                                                                                                                                   bins)
                    obs_freq[m+1, n, l] = obs_freq_i_l
                    prob_avg[m+1, n, l] = prob_avg_i_l
                    pred_marginal[m+1, n, l] = pred_marginal_i_l
                    rel[m+1, n, l] = rel_i_l
                    res[m+1, n, l] = res_i_l
        
    RMSESS = np.concatenate([((1-(np.nanmean(RMSE[0], axis=np.s_[2, 3])/np.nanmean(RMSE[i], axis=np.s_[2, 3])))*100)[None] for i in range(1, RMSE.shape[0])], 0)  # nmodels, ninits, nleads
    RPSS = np.concatenate([((1-(np.nanmean(RPS[0], axis=np.s_[2, 3])/np.nanmean(RPS[i], axis=np.s_[2, 3])))*100)[None] for i in range(1, RPS.shape[0])], 0)  # nmodels, ninits, nleads

    return RMSE, RPS, ranks, ranks_ext, obs_freq, prob_avg, pred_marginal, rel, res, RMSESS, RPSS, pc_coefs, pc_loadings

def decompose_variance(Y, Ypred, lead):

    """ Decomposes the variance of the predictions into aleatoric and epistemic components.
    T = number of model samples, L = number of lead times, N = ensemble size, H = height, W = width.
    Args:
        Y (DataManager): DataManager object containing the test dataset.
        Ypred (np.ndarray): Predictions from the model, shape (T, L, N, H, W).
        lead (int): Forecast lead time. 
    Returns:
        Var_aleatoric (np.ndarray): Aleatoric variance, shape (ntime, lead, nlat, nlon).
        Var_epistemic (np.ndarray): Epistemic variance, shape (ntime, lead, nlat, nlon).
    """


    lats = Y['test'].lat.values
    lons = Y['test'].lon.values  
    nlat = len(lats)
    nlon = len(lons)
    ncategs = 3
    time = Y['test'].time.values
    ntime = len(time)
    T = Ypred.shape[0]  # total number of model samples
    nmembs = Ypred.shape[3]
    mask = (Y['test'].values[0, 0, :, :] == -999.)
    Ypred = np.where(mask, np.nan, Ypred)  # Mask out invalid values

    Var_aleatoric = np.full((ntime, lead, ncategs,  nlat, nlon), np.nan)
    Var_epistemic = np.full((ntime, lead, ncategs, nlat, nlon), np.nan)

    for n, i in enumerate(time):
        time_axis = pd.date_range(i, periods=lead, freq='MS')

        Ypred_i = Ypred[:, n].reshape(-1, nmembs, nlat, nlon)  # T*L, N, H, W
        Yq33 = Y.q33.sel(time=time_axis, lat=lats, lon=lons, model='ERA5').values  # L, H, W
        Yq33 = np.tile(Yq33, (T, 1, 1))  # T*L, H, W
        Yq66 = Y.q66.sel(time=time_axis, lat=lats, lon=lons, model='ERA5').values
        Yq66 = np.tile(Yq66, (T, 1, 1))  # T*L, H, W
        
        Ypred_i_probs, _, _ = scalar2categ(Ypred_i, ncategs, 'one-hot', Yq33, Yq66, count=True)  # T*L, C, H, W
        Ypred_i_probs = Ypred_i_probs.reshape(T, -1, ncategs, nlat, nlon)  # T, L, C, H, W
        for l in range(lead):
            for lat in range(nlat):
                for lon in range(nlon):
                    # Compute aleatoric variance
                    data = Ypred_i_probs[:, l, :, lat, lon]  # T, C
                    if np.isnan(data).all():
                        Var_aleatoric[n, l, :, lat, lon] = [np.nan]*ncategs
                        Var_epistemic[n, l, :, lat, lon] = [np.nan]*ncategs
                        continue
                    # Both aleatoric and epistemic computations result in a 
                    # C, C matrix with diagonal elements equal as the variance of each category. 
                    # Off diagonal elements equal to the covariance between categories.
                    # https://github.com/ykwon0407/UQ_BNN/issues/1#issuecomment-437563763
                    mean_pred = np.mean(data, axis=0)  # C
                    aleatoric = np.diag(mean_pred) - (data.T@data)/T  # C, C
                    epi_term = data - mean_pred[None, :]  # T, C
                    epistemic = (epi_term.T@epi_term)/T  # C, C
                    Var_aleatoric[n, l, :, lat, lon] = np.diag(aleatoric)  # the aleatoric uncertainty for each of the C categories
                    Var_epistemic[n, l, :, lat, lon] = np.diag(epistemic)  # the epistemic uncertainty for each of the C categories

    return Var_aleatoric, Var_epistemic

def main(arguments):

    seed_n, X, Y, model_config, model_predictors, seeds, baseline_models, init_months, cmip6_ensmn, use_era5, telnet_version = arguments
    config_n = int(model_config.name)
    model_config = model_config.values
    model_config = [int(x) if x % 1 == 0 else float(x) for x in model_config]
    seed_pos = np.argwhere(seeds == seed_n).flatten()[0]
    print (f'Running sample {seed_pos+1}/{len(seeds)} ...')
    set_seed(seed_n)

    index_list = X['cov']['var'].index_name.values

    patch_size = Y['var'].shape[-2:]  # (py, px)
    
    if not use_era5:
        nmodels = Y['var'].model.size - 1  # Minus ERA5
    else:
        nmodels = 1
    if cmip6_ensmn:
        sulfix = 'ensmn'
    else:
        if not use_era5:
            sulfix = 'models'
        else:
            sulfix = 'era5'
    sulfix += f'-v{telnet_version}'
    
    checkpoints_dir = f'{exp_data_dir}/checkpoints_model/{nmodels}_{sulfix}'
    telnet_dir = f'{exp_data_dir}/checkpoints_sel/{nmodels}_{sulfix}'
    metric_names = ['RMSE', 'RPS', 'ranks', 'ranks_ext', 'obs_freq', 'prob_avg', 'pred_marginal', 'rel', 'res', 
                    'RMSESS', 'RPSS', 'PCA_coefs', 'PCA_loadings']
    metrics = [None]*len(metric_names)
    if os.path.exists(f'{checkpoints_dir}/varsel_{seed_n}.nc'):
        vs_ds = xr.open_dataset(f'{checkpoints_dir}/varsel_{seed_n}.nc')
    else:
        vs_ds = None
    if os.path.exists(f'{checkpoints_dir}/var_aleatoric_{seed_n}.nc'):
        var_aleatoric = xr.open_dataset(f'{checkpoints_dir}/var_aleatoric_{seed_n}.nc')
    else:
        var_aleatoric = None
    if os.path.exists(f'{checkpoints_dir}/var_epistemic_{seed_n}.nc'):
        var_epistemic = xr.open_dataset(f'{checkpoints_dir}/var_epistemic_{seed_n}.nc')
    else:
        var_epistemic = None
    for i, metric in enumerate(metric_names):
        metrics[i] = load_metric_array(seed_n, metric, checkpoints_dir)
    if all([True if metric is not None else False for metric in metrics]):
        print (f'All metrics already computed for seed {seed_n}')
        return metrics, vs_ds['VSweights'], var_aleatoric['var'], var_epistemic['var']
    
    print ('Sampling years ...')
    train_yrs, val_yrs, test_yrs = split_sample()
    if use_era5:
        train_yrs = train_yrs[train_yrs >= 1941]
    time_steps = model_config[-3]
    lead = model_config[-2]
    nmembs = model_config[-1]
    nfeats = model_config[7]
    Xdm, Ydm = preprocess_data(X, Y, train_yrs, val_yrs, test_yrs, time_steps, lead, use_era5, cmip6_ensmn)
    H, W = Ydm['train'].shape[-2], Ydm['train'].shape[-1]
    Np, Np_valid = compute_num_valid_patches(Ydm, patch_size)
    telnet = read_telnet(H, W, Np, Np_valid, patch_size, model_config, telnet_version, config_n, telnet_dir)

    final_wgts = []
    ypreds = []
    for t in range(nmembs):  # T = N
        print (f'Running inference for model sample {t+1}/{nmembs} ...')
        Ypred_test, Wgts = inference(deepcopy(Xdm), deepcopy(Ydm), model_predictors, patch_size, nfeats, telnet, 'test')
        final_wgts.append(Wgts)
        ypreds.append(Ypred_test)
    Ypred_test = np.stack(ypreds, axis=0)  # T, B, L, N, H, W
    Wgts = np.stack(final_wgts, axis=0)  # T, B, T, K

    print ('Decomposing variance ...')
    var_aleatoric, var_epistemic = decompose_variance(Ydm, Ypred_test, lead)

    vs_ds = save_varsel_wgts(Ydm, Wgts, patch_size, index_list, model_predictors, nfeats, checkpoints_dir, f'varsel_{seed_n}')
    # ypred_ds = save_ypred(Ydm, Ypred_test, checkpoints_dir, f'ypred_test')
    var_aleatoric = save_var(Ydm, var_aleatoric, checkpoints_dir, f'var_aleatoric_{seed_n}')
    var_epistemic = save_var(Ydm, var_epistemic, checkpoints_dir, f'var_epistemic_{seed_n}')

    print ('Evaluating forecasts ...')
    for i in init_months:
        dyn_totals = preprocess_num_models(baseline_models[i+1]['dyn'], test_yrs, i+1, Ydm['mn'].sel(model='ERA5'), Ydm['std'].sel(model='ERA5'))
        # dl_totals = preprocess_num_models(baseline_models[i+1]['dl'], test_yrs, i+1, Ydm['mn'].sel(model='ERA5'), Ydm['std'].sel(model='ERA5'))
        dyn_dl_totals = dyn_totals # + dl_totals
        baseline_models[i+1] = dyn_dl_totals
    
    Ypred_test = Ypred_test.transpose(1, 2, 0, 3, 4, 5).reshape(-1, lead, nmembs*nmembs, H, W)  # B, L, T*N, H, W
    RMSE, RPS, ranks, ranks_ext, obs_freq, prob_avg, pred_marginal, rel, res, RMSESS, RPSS, pc_coefs, pc_loadings = evaluate(Ydm, Ypred_test, baseline_models, init_months, lead)
    metrics = [RMSE, RPS, ranks, ranks_ext, obs_freq, prob_avg, pred_marginal, rel, res, RMSESS, RPSS, pc_coefs, pc_loadings]
    for i, metric in enumerate(metrics):
        save_metric_array(metric, seed_n, metric_names[i], checkpoints_dir)
    
    del telnet
    torch.cuda.empty_cache()

    return metrics, vs_ds['VSweights'], var_aleatoric['var'], var_epistemic['var']

if __name__ == '__main__':

    main()
