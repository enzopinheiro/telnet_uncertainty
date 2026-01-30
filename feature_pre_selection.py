from collections import Counter
from copy import deepcopy
from datetime import datetime
import os
from random import sample
import numpy as np
import torch
import xarray as xr
from modules.submodules import PMI
from typing import Dict, List
from utilities.plots import plot_feat_freq
from utils import DataManager, get_cmip6_names, get_indices_names, get_search_matrix, make_dir, read_input_data, set_seed
from utils import exp_data_dir, exp_results_dir
from itertools import combinations, repeat
import pandas as pd
from multiprocessing import Pool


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

def split_sample():

    train_samples = np.arange(1851, 1982)  # Fixed
    val_samples = np.arange(1982, 2003)
    test_samples = np.arange(2003, 2023)
        
    return train_samples, val_samples, test_samples

def exec_pmi(arguments):
    """
    Run the PMI variable selection process.
    """
    Xsel, Ysel, index_names, Xval, Yval, DEVICE = arguments
    
    if np.isnan(Ysel).all():
        return list(index_names)

    pmi_selection = PMI(DEVICE=DEVICE)
    pmi_selection.fit(Xsel, Ysel, index_names, Xval, Yval)
    feat_order = list(pmi_selection.scores.keys())

    return feat_order

def variable_selection(Xdm: Dict[str, DataManager],
                       Ydm: DataManager,
                       train_yrs: np.ndarray,
                       val_yrs: np.ndarray,
                       models_lists: Dict[str, List],
                       patch_size: tuple,
                       DEVICE: int):

    px, py = patch_size[1], patch_size[0]
    # Feature selection
    time_range = pd.date_range(Xdm['auto']['var'].time.values[0], 
                                Ydm['var'].time.values[-2], freq='MS')
    X_train_samples = [i.to_datetime64() for i in time_range if i.year in train_yrs
                        if (i+pd.DateOffset(months=4)).to_datetime64() in Ydm['var']['time'].values]
    Y_train_samples = [(i+pd.DateOffset(months=4)).to_datetime64() for i in time_range if i.year in train_yrs
                        if (i+pd.DateOffset(months=4)).to_datetime64() in Ydm['var']['time'].values]

    X_val_samples = [i.to_datetime64() for i in time_range if i.year in val_yrs
                        if (i+pd.DateOffset(months=4)).to_datetime64() in Ydm['var']['time'].values]
    Y_val_samples = [(i+pd.DateOffset(months=4)).to_datetime64() for i in time_range if i.year in val_yrs
                        if (i+pd.DateOffset(months=4)).to_datetime64() in Ydm['var']['time'].values]
    
    Ydm.patchify('var', px, py)

    if 'ENSMN' in Ydm['var'].model.values:
        Xsel = Xdm['cov']['var'].sel(time=X_train_samples, model=['ENSMN']).mean('model').values  # time, indices
        Ysel = Ydm['var'].sel(time=Y_train_samples, model=['ENSMN']).mean(('model', 'lat_delta', 'lon_delta')).values  # time, Np
    else:
        Xsel = Xdm['cov']['var'].sel(time=X_train_samples, model=models_lists['train']).mean('model').values  # time, indices
        Ysel = Ydm['var'].sel(time=Y_train_samples, model=models_lists['train']).mean(('model', 'lat_delta', 'lon_delta')).values  # time, Np
    
    Xval = Xdm['cov']['var'].sel(time=X_val_samples, model=models_lists['val']).values  # time, indices
    Yval = Ydm['var'].sel(time=Y_val_samples, model=models_lists['val']).mean(('lat_delta', 'lon_delta')).values  # time, Np
    
    Np = Ysel.shape[1]
    Xsel = [Xsel for _ in range(Np)]
    Ysel = [Ysel[:, i] for i in range(Np)]
    Xval = [Xval for _ in range(Np)]
    Yval = [Yval[:, i] for i in range(Np)]

    index_names = Xdm['cov']['var']['index_name'].values

    nprocs = 1
    with Pool(nprocs) as p:
        out = p.map(exec_pmi,
                    zip(
                        Xsel,
                        Ysel,
                        repeat(index_names),
                        Xval,
                        Yval,
                        repeat(DEVICE)
                    )
                )
    feat_order = np.stack([out[i] for i in range(Np)], axis=1)  # indices, patches
    
    return feat_order


def main(nsamples, nmodels, ensmn, iseed, fseed, which_gpu, telnet_version, train_val_era5=False, reproduce_paper=True):


    """
    seed_n: int, 
    X: Dict[str, DataManager], 
    Y: DataManager, 
    search_arr: np.ndarray,
    seeds: np.ndarray, 
    nmodels: int
    """

    torch.multiprocessing.set_start_method('spawn')
    init_time = datetime.now()
    if ensmn:
        sulfix = 'ensmn'
    else:
        if not train_val_era5:
            sulfix = 'models'
        else:
            sulfix = 'era5'
    sulfix += f'-v{telnet_version}'
    result_dir = f'{exp_results_dir}/selection/{nmodels}_{sulfix}'
    make_dir(result_dir)
    checkpoints_dir = f'{exp_data_dir}/checkpoints_sel/{nmodels}_{sulfix}'
    make_dir(checkpoints_dir)
    print ('Reading data ...')
    X, Y = read_input_data()
    idcs_list = get_indices_names()
    models_names = get_cmip6_names()
    models_combs = list(combinations(models_names, nmodels))
    patch_size = Y['var'].shape[-2:]  # (py, px)  

    if os.path.exists(os.path.join(exp_data_dir, 'seeds_pmi.txt')):
        # Read the existing seeds file
        seeds = np.loadtxt(os.path.join(exp_data_dir, 'seeds_pmi.txt'), delimiter=',', dtype=int)
    else:
        if reproduce_paper:
            seeds = np.arange(nsamples)
        else:
            seeds = sample(range(100000), nsamples)
        # Save seeds as a text file
        np.savetxt(os.path.join(exp_data_dir, 'seeds_pmi.txt'), seeds, delimiter=',', fmt='%i')

    if fseed == -1:
        fseed = len(seeds)
    
    
    seeds_slice = seeds[iseed:fseed+1]
    DEVICE = torch.device(f"cuda:{which_gpu}" if torch.cuda.is_available() else "cpu")
    torch.cuda.set_device(DEVICE)
    print (f'Using GPU: {which_gpu}')

    full_feat_order = []

    for seed_n in seeds_slice:

        seed_pos = np.argwhere(seeds == seed_n).flatten()[0]
        set_seed(seed_n)

        print ('Sampling years ...')
        train_yrs, val_yrs, test_yrs = split_sample()
        if train_val_era5:
            train_yrs = train_yrs[train_yrs >= 1941]
            models_list = {'train': ['ERA5'], 'val': 'ERA5'}
        else:
            models_list = {'train': sample(get_cmip6_names(), nmodels), 'val': 'ERA5'}
        print (f'Preprocessing data n={seed_pos} ...')
        Xin, Yin, models_list = preprocess_data(deepcopy(X), deepcopy(Y), models_list, ensmn)
        print (f'Ranking variables n={seed_pos} ...')
        feat_order = variable_selection(Xin, Yin, train_yrs, val_yrs, models_list, patch_size, DEVICE)

        full_feat_order.append(feat_order)
    
    full_feat_order = np.stack(full_feat_order, axis=0)  # (nsamples, indices, patches)
    plot_feat_freq(full_feat_order, result_dir)
    
    final_feats = {}
    for j in range(full_feat_order.shape[2]):
        patch_feats = []
        for l in range(full_feat_order.shape[1]):
            feat_freq = Counter(full_feat_order[:, l, j]).most_common(full_feat_order.shape[1])
            print (feat_freq)
            # feat_freq = {k: v/nsamples for k, v in feat_freq.items()}
            # print (feat_freq)
            # print (list(feat_freq.keys()))
            cond = True
            kk = 0
            while cond:
                if feat_freq[kk][0] not in patch_feats:
                    patch_feats.append(feat_freq[kk][0])
                    cond = False
                else:
                    kk += 1
        final_feats[j] = patch_feats
            
    print (final_feats)

    np.save(os.path.join(f'{exp_data_dir}/models/', f'final_feats_{nmodels}_{sulfix}.npy'), final_feats, allow_pickle=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Feature pre-selection script.')
    parser.add_argument('-n','--number', help='Sample size', required=True, default=1000)
    parser.add_argument('-m','--nmodels', help='Number of models to select per sample', required=False, default=7)
    parser.add_argument('-t','--telnet_version', help='Telnet version', required=False, default=1)
    parser.add_argument('-i','--init_seed', help='Initial seed', required=False, default=0)
    parser.add_argument('-f','--final_seed', help='Final seed', required=False, default=-1)
    parser.add_argument('-gpu','--which_gpu', help='Run on a specific GPU', required=False, default=0)
    parser.add_argument('--ensmn', help='CMIP6 Ensemble mean. Default=True, use no-ensmn for False', required=False, action=argparse.BooleanOptionalAction)
    parser.add_argument('--train_era5', help='Use ERA5 as training and validation dataset. Default=False', required=False, action=argparse.BooleanOptionalAction)

    args = parser.parse_args()

    main(
        nsamples=int(args.number),
        nmodels=int(args.nmodels),
        ensmn=args.ensmn,
        iseed=int(args.init_seed),
        fseed=int(args.final_seed),
        which_gpu=int(args.which_gpu),
        telnet_version=int(args.telnet_version),
        train_val_era5=args.train_era5,
        reproduce_paper=True
    )