import argparse
from copy import deepcopy
import os
from typing import Dict, List
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
import torch
import torch.nn as nn
from models.model import TelNet_MC_ENS, TelNet_KL_ENS, TelNet_KL_Categ, TelNet_MC_Categ
from utilities.plotting_utils import MakePlot
from utils import DEVICE, exp_data_dir, exp_results_dir, DataManager, month2onehot, read_input_data, scalar2categ
from utilities.plots import plot_ypred_uncertainty_panels


def compute_num_valid_patches(Ydm, patch_size: tuple):
    
    px, py = patch_size[1], patch_size[0]

    Ydm.patchify('train', px, py)
    Np = Ydm['train'].shape[-3]
    Np_valid = np.argwhere(~np.all(np.equal(Ydm['train'].values[0, 0], -999.), axis=(-2, -1))).squeeze()
    Ydm.unpatchify('train')
    return Np, Np_valid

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
        init_date: str=None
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

    if init_date is not None:
        init_date_Y = np.datetime64(init_date)
        init_date_X = init_date_Y - pd.DateOffset(months=1)
        Xdm['auto']['test'] = Xdm['auto']['test'].sel(model='ERA5', time=[init_date_X])
        Xdm['cov']['test'] = Xdm['cov']['test'].sel(model='ERA5', time=[init_date_X])
        Ydm['test'] = Ydm['test'].sel(model='ERA5', time=[init_date_Y])

    Xdm = {'auto': Xdm['auto'], 'cov': Xdm['cov']}

    return Xdm, Ydm

def read_telnet(height: int,
                width: int,
                model_config: list,
                version: int,
                checkpoints_dir: str):
    
    if 'kl-ens' in version:
        telnet = TelNet_KL_ENS(model_config[-1], height, width,
                              I=model_config[7], D=model_config[0], T=model_config[8],
                              L=model_config[9], drop=model_config[1], latent_dim=model_config[2])
    elif 'mc-ens' in version:
        telnet = TelNet_MC_ENS(model_config[-1], height, width,
                              I=model_config[7], D=model_config[0], T=model_config[8],
                              L=model_config[9], drop=model_config[1])
    elif 'kl-categ' in version:
        telnet = TelNet_KL_Categ(model_config[-1], height, width,
                                I=model_config[7], D=model_config[0], T=model_config[8],
                                L=model_config[9], drop=model_config[1], latent_dim=model_config[2])
    elif 'mc-categ' in version:
        telnet = TelNet_MC_Categ(model_config[-1], height, width,
                                I=model_config[7], D=model_config[0], T=model_config[8],
                                L=model_config[9], drop=model_config[1], latent_dim=model_config[2])

    telnet.load_state_dict(torch.load(f'{checkpoints_dir}/telnet_{version}.pt'))
    telnet.to(DEVICE)

    return telnet

def inference(X: Dict[str, DataManager], 
              Y: DataManager,
              feat_order: Dict[int, List],
              patch_size: int,
              nfeats: int,
              telnet: nn.ModuleList,
              version: str,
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
    
    if 'kl' in version:
        telnet.eval()
        with torch.no_grad():
            ypred, wgts, _, _ = telnet(Xval, xmask)  # B, L, N, H, W
    elif 'mc' in version:
        telnet.eval()
        telnet.dropout.train()
        with torch.no_grad():
            ypred, wgts = telnet(Xval, xmask)  # B, L, N, H, W
    Ypred = ypred.detach().cpu().numpy()
    Wgts = wgts.detach().cpu().numpy()

    return Ypred, Wgts

def forecast2probs(Y: DataManager,
                   Ypred: np.ndarray,
                   lead):

    lats = Y['test'].lat.values
    lons = Y['test'].lon.values  
    nlat = len(lats)
    nlon = len(lons)
    ncategs = 3
    time = Y['test'].time.values
    ntime = len(time)
    mask = (Y['test'].values[0, 0, :, :] == -999.)
    Ycateg = np.full((ntime, lead, ncategs, nlat, nlon), np.nan)
    Ypred = np.where(mask, np.nan, Ypred)  # Mask out invalid values
    for n, i in enumerate(time):
        time_axis = pd.date_range(i, periods=lead, freq='MS')
        Ypred_i = Ypred[n]  # L, N, H, W
        Yq33 = Y.q33.sel(time=time_axis, lat=lats, lon=lons, model='ERA5').values  # L, H, W
        Yq66 = Y.q66.sel(time=time_axis, lat=lats, lon=lons, model='ERA5').values  # L, H, W
        Ypred_i_probs, _, _ = scalar2categ(Ypred_i, ncategs, 'one-hot', Yq33, Yq66, count=True)  # L, C, H, W
        Ycateg[n, :, :, :, :] = Ypred_i_probs

    return Ycateg

def decompose_variance(Y, Ypred, lead, version):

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
        
        Ypred_i = Ypred[:, n].reshape(-1, nmembs, nlat, nlon)  # T*L, N, H, W
        if 'ens' in version:
            time_axis = pd.date_range(i, periods=lead, freq='MS')
            Yq33 = Y.q33.sel(time=time_axis, lat=lats, lon=lons, model='ERA5').values  # L, H, W
            Yq33 = np.tile(Yq33, (T, 1, 1))  # T*L, H, W
            Yq66 = Y.q66.sel(time=time_axis, lat=lats, lon=lons, model='ERA5').values
            Yq66 = np.tile(Yq66, (T, 1, 1))  # T*L, H, W
            Ypred_i_probs, _, _ = scalar2categ(Ypred_i, ncategs, 'one-hot', Yq33, Yq66, count=True)  # T*L, C, H, W
            Ypred_i_probs = Ypred_i_probs.reshape(T, -1, ncategs, nlat, nlon)  # T, L, C, H, W
        elif 'categ' in version:
            Ypred_i_probs = Ypred_i.reshape(T, -1, ncategs, nlat, nlon)  # T, L, C, H, W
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
                    # mean_pred = np.mean(data, axis=0)  # C
                    aleatoric = np.mean(data*(1-data), axis=0)
                    # epi_term = data - mean_pred[None, :]  # T, C
                    # epistemic = (epi_term.T@epi_term)/T  # C, C
                    epistemic = np.mean(data**2, axis=0) - np.mean(data, axis=0)**2
                    Var_aleatoric[n, l, :, lat, lon] = aleatoric  # the aleatoric uncertainty for each of the C categories
                    Var_epistemic[n, l, :, lat, lon] = epistemic  # the epistemic uncertainty for each of the C categories

    return Var_aleatoric, Var_epistemic

def main(init_date, versions, configs_n):
    
    telnet_dir = f'{exp_data_dir}/models/'
    result_dir = f'{exp_results_dir}/forecasts/panels/'
    os.makedirs(result_dir, exist_ok=True)
    
    fig = MakePlot((30, 20))
    fig.create_fig_instance(len(versions)//2, 2)
    n = 0
    for v, config_n in zip(versions, configs_n):

        use_era5 = True if 'era5' in v else False
        cmip6_ensmn = False
        train_strategy = v.split('-')[-1]
        if v == '1_era5-mc-ens':
            v_title = 'ERA5-MC-ENS'
        elif v == '1_era5-kl-ens':
            v_title = 'ERA5-KL-ENS'
        elif v == '1_era5-mc-categ':
            v_title = 'ERA5-MC-Categ'
        elif v == '1_era5-kl-categ':
            v_title = 'ERA5-KL-Categ'
        elif v == '18_models-mc-ens':
            v_title = 'CMIP6-MC-ENS'
        elif v == '18_models-kl-ens':
            v_title = 'CMIP6-KL-ENS'
        elif v == '18_models-mc-categ':
            v_title = 'CMIP6-MC-Categ'
        elif v == '18_models-kl-categ':
            v_title = 'CMIP6-KL-Categ'
        print (f'Reading search matrix from {exp_data_dir}/search_matrix_{v}.csv')
        df_search = pd.read_csv(os.path.join(exp_data_dir, f'search_matrix_{v}.csv'), index_col=0)
        model_config = df_search.iloc[config_n]
        config_n = int(model_config.name)
        model_config = model_config.values
        model_config = [int(x) if x % 1 == 0 else float(x) for x in model_config]
        model_predictors = np.load(os.path.join(f'{exp_data_dir}/models/', f'final_feats_{v}.npy'), allow_pickle=True).item()
        print ('Reading data ...')
        X, Y = read_input_data()
        patch_size = Y['var'].shape[-2:]  # (py, px)
        train_yrs = np.arange(1851, 1993)  # Fixed
        val_yrs = np.arange(1993, 2003)
        test_yrs = np.arange(2003, 2023)
        if use_era5:
            train_yrs = train_yrs[train_yrs >= 1941]
        time_steps = model_config[-3]
        lead = model_config[-2]
        nmembs = model_config[-1]
        nfeats = model_config[7]
        Xdm, Ydm = preprocess_data(X, Y, train_yrs, val_yrs, test_yrs, time_steps, lead, use_era5, cmip6_ensmn, init_date)
        H, W = Ydm['train'].shape[-2], Ydm['train'].shape[-1]
        telnet = read_telnet(H, W, model_config, v, telnet_dir)

        final_wgts = []
        ypreds = []
        nruns = 20
        for t in range(nruns):
            print (f'Running inference for model sample {t+1}/{nruns} ...')
            Ypred_test, Wgts = inference(deepcopy(Xdm), deepcopy(Ydm), model_predictors, patch_size, nfeats, telnet, v, 'test')
            final_wgts.append(Wgts)
            ypreds.append(Ypred_test)
        Ypred_test = np.stack(ypreds, axis=0)  # T, B, L, N, H, W
        Wgts = np.stack(final_wgts, axis=0)  # T, B, T, K
        if train_strategy == 'ens':
            Ypred_probs = forecast2probs(Ydm, Ypred_test.transpose(1, 2, 0, 3, 4, 5).reshape(-1, lead, nmembs*nruns, H, W), lead)  # B, L, C, H, W
        else:
            Ypred_probs = Ypred_test.mean(0)  # B, L, C, H, W

        print ('Decomposing variance ...')
        var_aleatoric, var_epistemic = decompose_variance(Ydm, Ypred_test, lead, v)  # B, L, C, H, W
        x, y = np.meshgrid(Ydm['test'].lon.values, Ydm['test'].lat.values)
        print ('Plotting uncertainty maps ...')
        plot_ypred_uncertainty_panels(x, y, Ypred_probs[0, 3], var_aleatoric[0, 3].sum(0), var_epistemic[0, 3].sum(0), v_title, fig, n, len(versions))
        n += 1

    plt.savefig(f'{result_dir}/forecast_uncertainty_panels_{init_date}.png', dpi=300, bbox_inches='tight')

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description='Model test sampling')
    parser.add_argument('-d', '--init_date', help='Initialization date in the format YYYY-MM-01', required=True, default='2016-11-01')
    parser.add_argument('-v','--versions', nargs='+', help='List of versions. Ex: -v 1_models 2_models 2_ensmn', required=True)
    parser.add_argument('-c','--configs', nargs='+', help='List of configs. Ex: 12, 15, 8, 7', required=True)
    args = vars(parser.parse_args())
    init_date = str(args['init_date'])
    v = list(args['versions'])
    c = [int(cfg) for cfg in list(args['configs'])]

    main(init_date, v, c)