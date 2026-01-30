import os
import pandas as pd
import torch
import numpy as np
import argparse
import xarray as xr
from copy import deepcopy
from datetime import datetime
from random import sample
from utils import exp_data_dir, exp_results_dir, make_dir, read_input_data, read_num_models_data, read_dl_models_data, load_metric_array, get_cmip6_names
from test import main as test_main
from utilities.plots import plot_error_maps, plot_mean_varsel_maps, plot_mn_varsel_wgts, plot_pca_maps, plot_rank_histogram, plot_prob_diags, scorebars


def main(nsamples, config_n, nmodels, ensmn, telnet_version, which_gpu, train_val_era5=False, reproduce_paper=True):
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
    result_dir = f'{exp_results_dir}/test/{nmodels}_{sulfix}'
    make_dir(result_dir)
    results_vs_dir = f'{exp_results_dir}/test/{nmodels}_{sulfix}/varsel/'
    make_dir(results_vs_dir)
    checkpoints_dir = f'{exp_data_dir}/checkpoints_model/{nmodels}_{sulfix}'
    make_dir(checkpoints_dir)
    print ('Reading data ...')
    X, Y = read_input_data()
    print (f'Reading search matrix from {exp_data_dir}/search_matrix.csv')
    df_search = pd.read_csv(os.path.join(exp_data_dir, 'search_matrix.csv'), index_col=0)
    print (f'Retrieving configurration {config_n}:\n', df_search.iloc[config_n])
    cmip6_names = get_cmip6_names()
    model_config = df_search.iloc[config_n]
    leads = int(model_config['lead'])
    model_predictors = np.load(os.path.join(f'{exp_data_dir}/models/', f'final_feats_{nmodels}_{sulfix}.npy'), allow_pickle=True).item()
    if nmodels == len(cmip6_names):
        cmip6_sel = cmip6_names
    else:
        cmip6_sel = cmip6_names[:nmodels]
    if not train_val_era5:
        cmip6_sel = np.append(cmip6_sel, ['ERA5'])
    else:
        cmip6_sel = ['ERA5']
    
    init_months = [1, 4, 7, 10]
    baseline_models = {}
    for i in init_months:
        dyn_models, _ = read_num_models_data(i+1, Y.lat, Y.lon)
        dl_models, _ = read_dl_models_data(i+1, Y.lat, Y.lon)
        # baseline_models[i+1] = {'dyn': dyn_models, 'dl': dl_models}
        baseline_models[i+1] = {'dyn': dyn_models}

    models_names = ['TelNet', 'CCSM4', 'CanCM4i', 'GEM-NEMO', 'GDFL-SPEAR', 'SEAS5']
    lats = Y['var'].lat.values
    lons = Y['var'].lon.values
    x, y = np.meshgrid(lons, lats)
    coords = [(x, y) for i in range(len(models_names))]
   
    X['cov']['var'] = X['cov']['var'].sel(model=cmip6_sel)
    X['auto']['var'] = X['auto']['var'].sel(model=cmip6_sel)
    Y['var'] = Y['var'].sel(model=cmip6_sel)

    if os.path.exists(os.path.join(exp_data_dir, 'seeds_model.txt')):
        # Read the existing seeds file
        seeds = np.loadtxt(os.path.join(exp_data_dir, 'seeds_model.txt'), delimiter=',', dtype=int)
    else:
        if reproduce_paper:
            seeds = np.arange(nsamples)
        else:
            seeds = sample(range(100000), nsamples)
        # Save seeds as a text file
        np.savetxt(os.path.join(exp_data_dir, 'seeds_model.txt'), seeds, delimiter=',', fmt='%i')   

    varsel_dict = {1:[], 4:[], 7:[], 10:[]}
    var_epistemic = {1:[], 4:[], 7:[], 10:[]}
    var_aleatoric = {1:[], 4:[], 7:[], 10:[]}

    DEVICE = torch.device(f"cuda:{which_gpu}" if torch.cuda.is_available() else "cpu")
    torch.cuda.set_device(DEVICE)
    print (f'Using GPU: {which_gpu}')

    for seed_n, seed in enumerate(seeds):
        test_main((seed_n, deepcopy(X), deepcopy(Y), deepcopy(model_config), deepcopy(model_predictors), seeds, deepcopy(baseline_models), init_months, ensmn, train_val_era5, telnet_version))

    if len([i for i in os.listdir(checkpoints_dir) if i.startswith('var_epistemic_') and i.endswith('.nc')]) == len(seeds):
        RMSE = np.stack([load_metric_array(seed, 'RMSE', checkpoints_dir) for seed in seeds], 0)[:, :, :, 3:leads]  # (nsamples, nmodel, ninit, nlead, nlat, nlon)
        RPS = np.stack([load_metric_array(seed, 'RPS', checkpoints_dir) for seed in seeds], 0)[:, :, :, 3:leads]  # (nsamples, nmodel, ninit, nlead, nlat, nlon)
        ranks = np.stack([load_metric_array(seed, 'ranks', checkpoints_dir) for seed in seeds], 0)[:, :, :, 3:leads]  # (nsample, nmodel, ninit, nlead, nvalidpoints*nyrs)
        ranks_ext = np.stack([load_metric_array(seed, 'ranks_ext', checkpoints_dir) for seed in seeds], 0)[:, :, :, 3:leads]  # (nsample, nmodel, ninit, nlead, nvalidpoints*nyrs)
        obs_freq = np.stack([load_metric_array(seed, 'obs_freq', checkpoints_dir) for seed in seeds], 0)[:, :, :, 3:leads]  # (nsample, nmodel, ninit, nlead, ncategs, nbins)
        prob_avg = np.stack([load_metric_array(seed, 'prob_avg', checkpoints_dir) for seed in seeds], 0)[:, :, :, 3:leads]  # (nsample, nmodel, ninit, nlead, ncategs, nbins)
        pred_marginal = np.stack([load_metric_array(seed, 'pred_marginal', checkpoints_dir) for seed in seeds], 0)[:, :, :, 3:leads]  # (nsample, nmodel-1, ninit, nlead,, ncategs, nbins)
        rel = np.stack([load_metric_array(seed, 'rel', checkpoints_dir) for seed in seeds], 0)[:, :, :, 3:leads]  # (nsample, nmodel, ninit, nlead, ncategs)
        res = np.stack([load_metric_array(seed, 'res', checkpoints_dir) for seed in seeds], 0)[:, :, :, 3:leads]  # (nsample, nmodel, ninit, nlead, ncategs)
        RMSESS = np.stack([load_metric_array(seed, 'RMSESS', checkpoints_dir) for seed in seeds], 0)[:, :, :, 3:leads]  # (nsample, nmodel, ninits, nleads)
        RPSS = np.stack([load_metric_array(seed, 'RPSS', checkpoints_dir) for seed in seeds], 0)[:, :, :, 3:leads]  # (nsample, nmodel, ninits, nleads)
        pc_coefs = np.stack([load_metric_array(seed, 'PCA_coefs', checkpoints_dir) for seed in seeds], 0)[:, :, :, 3:leads]  # (nsample, nmodel+1, ninits, nleads, npcs)
        pc_loadings = np.stack([load_metric_array(seed, 'PCA_loadings', checkpoints_dir) for seed in seeds], 0)[:, :, :, 3:leads]  # (nsample, nmodel+1, ninits, nleads, npcs)

        for seed in seeds:
            vs_wgts = xr.open_dataset(f'{checkpoints_dir}/varsel_{seed}.nc')['VSweights']
            var_alea = xr.open_dataset(f'{checkpoints_dir}/var_aleatoric_{seed}.nc')['var']  # (ntime, nlead, ncategs, nlat, nlon)
            var_epis = xr.open_dataset(f'{checkpoints_dir}/var_epistemic_{seed}.nc')['var']  # (ntime, nlead, ncategs, nlat, nlon)
            for k in init_months:
                varsel_dict[k].append(vs_wgts.sel(time=vs_wgts['time.month']==k).values[:, :, 3:leads].mean(np.s_[0, 1]))
                var_aleatoric[k].append(np.nanmean(var_alea.sel(time=var_alea['time.month']==k).values[:, 3:leads].sum(2), axis=np.s_[0, 2, 3]))  # (nleads)
                var_epistemic[k].append(np.nanmean(var_epis.sel(time=var_epis['time.month']==k).values[:, 3:leads].sum(2), axis=np.s_[0, 2, 3]))  # (nleads)
        
        var_aleatoric = {j:np.stack(var_aleatoric[j], axis=0) for j in init_months}  # dict values have shape (nsamples, nleads)
        var_aleatoric = np.stack([var_aleatoric[j] for j in init_months], axis=1)  # (nsamples, ninit, nleads)
        var_epistemic = {j:np.stack(var_epistemic[j], axis=0) for j in init_months}  # dict values have shape (nsamples, nleads)
        var_epistemic = np.stack([var_epistemic[j] for j in init_months], axis=1)  # (nsamples, ninit, nleads)
        var = np.stack([var_aleatoric, var_epistemic], axis=1)  # (nsamples, 2, ninit, nleads)
        varsel_dict = {j:np.stack(varsel_dict[j], axis=0) for j in init_months}  # dict values have shape (nsamples, nleads, nfeats)

        gs_rmse = {'plot_specs': [2, 1, 0.2, 0.2], 'subplot_specs': [[1, 3, None, None], [1, 3, None, None]], 'fig_size': (12, 8)}
        gs_rps = {'plot_specs': [2, 1, 0.2, 0.2], 'subplot_specs': [[1, 3, None, None], [1, 3, None, None]], 'fig_size': (12, 8)}
        gs_pca = {'plot_specs': [2, 1, 0.2, 0.2], 'subplot_specs': [[1, 3, None, None], [1, 4, None, None]], 'fig_size': (15, 8)}

        # Plots
        for ii, i in enumerate(init_months):
            for jj, j in enumerate(np.arange(3, leads)):
                RMSE_ = np.nanmean(RMSE[:, :, ii, jj], axis=0)  # (nmodel, nlat, nlon)
                plot_error_maps(coords, RMSE_, models_names, f'{result_dir}/RMSE_{i}_{j}', '', gs_rmse, 'RMSE', True, cbar_orientation='vertical')
                RPS_ = np.nanmean(RPS[:, :, ii, jj], axis=0)  # (nmodel-1, nlat, nlon)
                plot_error_maps(coords, RPS_, models_names, f'{result_dir}/RPS_{i}_{j}', '', gs_rps, 'RPS', True, cbar_orientation='vertical')
                ranks_ = ranks[:, :, ii, jj]  # (nsample, nmodel-1, nvalidpoints*nyrs)
                plot_rank_histogram(ranks_, models_names, f'{result_dir}/rank_histogram_{i}_{j}', 2, 3, (15, 10))
                ranks_ext_ = ranks_ext[:, :, ii, jj]  # (nsample, nmodel-1, nvalidpoints*nyrs)
                plot_rank_histogram(ranks_ext_, models_names, f'{result_dir}/rank_histogram_ev_{i}_{j}', 2, 3, (15, 10))
                obs_freq_ = obs_freq[:, :, ii, jj]  # (nsample, nmodel-1, ncategs, nbins)
                prob_avg_ = prob_avg[:, :, ii, jj]  # (nsample, nmodel-1, ncategs, nbins)
                pred_marginal_ = pred_marginal[:, :, ii, jj]  # (nsample, nmodel-1, ncategs, nbins)
                rel_ = rel[:, :, ii, jj]  # (nsample, nmodel-1, ncategs)
                res_ = res[:, :, ii, jj]  # (nsample, nmodel-1, ncategs)
                plot_prob_diags(prob_avg_, obs_freq_, pred_marginal_, rel_, res_, models_names, f'{result_dir}/prob_diags_{i}_{j}', 2, 3, (22, 10))
                pca_coefs_ = np.median(pc_coefs[:, :, ii, jj], 0)  # (nmodel+1, npcs)
                pca_loadings_ = np.median(pc_loadings[:, :, ii, jj], 0)  # (nmodel+1, npcs, nlat, nlon)
                plot_pca_maps(pca_loadings_, pca_coefs_, [coords[0]]+coords, ['Observation']+models_names, result_dir, f'pca_{i}_{j}', gs_pca, True, cbar_orientation='vertical')

        init_months_str = ['Feb', 'May', 'Aug', 'Nov']
        xlabels = {'Feb': ['MAM', 'AMJ', 'MJJ', 'JJA', 'JAS', 'ASO'][0:leads-3],
                       'May': ['JJA', 'JAS', 'ASO', 'SON', 'OND', 'DJF'][0:leads-3],
                       'Aug': ['SON', 'OND', 'NDJ', 'DJF', 'JFM', 'FMA'][0:leads-3],
                       'Nov': ['DJF', 'JFM', 'FMA', 'MAM', 'AMJ', 'MJJ'][0:leads-3]}
        
        scorebars(RMSESS, xlabels, models_names[1:], init_months_str, f'RMSESS', f'{result_dir}')
        scorebars(RPSS, xlabels, models_names[1:], init_months_str, f'RPSS', f'{result_dir}')
        scorebars(var[:, 0:1], xlabels, ['Aleatoric'], init_months_str, f'aleatoric_var', f'{result_dir}', figsize=(13, 9), ylim=(0.25, 0.75))
        scorebars(var[:, 1:2], xlabels, ['Epistemic'], init_months_str, f'epistemic_var', f'{result_dir}', figsize=(13, 9), ylim=(0.001, 0.01))

        if len(vs_wgts.shape) == 4:
            idcs_list = vs_wgts.index.values
            plot_mn_varsel_wgts(varsel_dict, idcs_list, xlabels, init_months, init_months_str, 'varsel_weights_mn', f'{result_dir}')
        else:
            gs_vs = {'plot_specs': [1, 1, None, None], 'subplot_specs': [3, 3, None, None], 'fig_size': (10, 12)}
            lat_varsel = vs_wgts.lat.values
            lon_varsel = vs_wgts.lon.values
            idcs_list = vs_wgts.index.values
            for n, i in enumerate(init_months):
                plot_mean_varsel_maps(varsel_dict[i], np.append(lat_varsel, Y.lat[-1]), np.append(lon_varsel, Y.lon[-1]), xlabels[init_months_str[n]], idcs_list, results_vs_dir, f'varsel_{init_months_str[n]}', gs_vs, cbar_orientation='vertical')

        print (f'Time elapsed: {datetime.now()-init_time}')

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Model test sampling')
    parser.add_argument('-n','--number', help='Sample size', required=True, default=1000)
    parser.add_argument('-c', '--config', help='Configuration number', required=True, default=0)
    parser.add_argument('-m','--nmodels', help='Number of models used in the selection phase', required=False, default=7)
    parser.add_argument('-t', '--telnet', help='TelNet version', required=False, default=2)
    parser.add_argument('-gpu','--which_gpu', help='GPU to use for training', required=False, default=0, type=int)
    parser.add_argument('--ensmn', help='CMIP6 Ensemble mean. Default=True, use no-ensmn for False', required=False, action=argparse.BooleanOptionalAction)
    parser.add_argument('--train_era5', help='Use ERA5 as training and validation dataset. Default=False', required=False, action=argparse.BooleanOptionalAction)
    args = vars(parser.parse_args())
    n = int(args['number'])
    config_n = int(args['config'])
    m = int(args['nmodels'])
    t = int(args['telnet'])
    which_gpu = int(args['which_gpu'])
    ensmn = bool(args['ensmn'])
    train_val_era5 = bool(args['train_era5'])
    main(n, config_n, m, ensmn, t, which_gpu, train_val_era5=train_val_era5, reproduce_paper=True)
