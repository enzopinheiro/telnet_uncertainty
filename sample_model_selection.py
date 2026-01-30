import argparse
from collections import Counter
import os
import shutil
import pandas as pd
import torch
import numpy as np
import xarray as xr
from copy import deepcopy
from itertools import repeat, combinations
from random import sample
from datetime import datetime
from multiprocessing import Pool
from model_selection import main as selection_main
from utils import exp_data_dir, exp_results_dir, load_metric_array, make_dir, read_input_data, get_search_matrix, get_indices_names, get_cmip6_names
from utilities.plots import plot_boxplot, plot_error_maps, plot_mean_varsel_maps, plot_mn_varsel_wgts, plot_model_freq, plot_feat_freq, plot_pca_maps, plot_prob_diags, plot_rank_histogram


def main(ntelnet, nrandom, nmodels, ensmn, telnet_version, iconfig, fconfig, which_gpu, train_val_era5=False, reproduce_paper=True):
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
    model_predictors = np.load(os.path.join(f'{exp_data_dir}/models/', f'final_feats_{nmodels}_{sulfix}.npy'), allow_pickle=True).item()
    models_combs = list(combinations(models_names, nmodels))    
    init_months = [1, 4, 7, 10]
    
    if not os.path.exists(os.path.join(exp_data_dir, 'search_matrix.csv')):
        search_arr = get_search_matrix()
        cols = ['nunits', 'dropout', 'weight_scale', 'epochs', 'learning_rate', 'clip', 'batch_size', 'nfeats', 'time_steps', 'lead', 'nmembs']
        df_search = pd.DataFrame(search_arr, columns=cols)
        if nrandom != -1:
            rs_samples = sample(range(len(df_search)), nrandom)
            df_search = df_search.iloc[rs_samples].reset_index(drop=True)
        df_search.to_csv(f'{exp_data_dir}/search_matrix.csv', index=True)
        print (f'Search matrix saved to {exp_data_dir}/search_matrix.csv')
    else:
        print (f'Reading search matrix from {exp_data_dir}/search_matrix.csv')
        df_search = pd.read_csv(os.path.join(exp_data_dir, 'search_matrix.csv'), index_col=0)
    
    if os.path.exists(os.path.join(exp_data_dir, 'seeds_sel.txt')):
        # Read the existing seeds file
        seeds = np.loadtxt(os.path.join(exp_data_dir, 'seeds_sel.txt'), delimiter=',', dtype=int)
    else:
        if reproduce_paper:
            seeds = np.arange(ntelnet)
        else:
            seeds = sample(range(100000), ntelnet)
        # Save seeds as a text file
        np.savetxt(os.path.join(exp_data_dir, 'seeds_sel.txt'), seeds, delimiter=',', fmt='%i')

    if fconfig == -1:
        fconfig = nrandom
    
    config_slice = df_search[iconfig:fconfig+1]
    DEVICE = torch.device(f"cuda:{which_gpu}" if torch.cuda.is_available() else "cpu")
    torch.cuda.set_device(DEVICE)
    print (f'Using GPU: {which_gpu}')
    for i in range(len(config_slice.index)):
        selection_main(deepcopy(X), deepcopy(Y), deepcopy(model_predictors), config_slice.iloc[i], seeds, nmodels, ensmn, train_val_era5, telnet_version, DEVICE)

    if len([i for i in os.listdir(checkpoints_dir) if i.startswith('telnet') and i.endswith('.pt')]) == nrandom:
        
        models_list = [np.load(os.path.join(checkpoints_dir, i), allow_pickle=True) for i in os.listdir(checkpoints_dir) if i.startswith('models_list')]
        models_list = np.stack(models_list, axis=0)

        lats = Y['var'].lat.values
        lons = Y['var'].lon.values
        x, y = np.meshgrid(lons, lats)
        coords = [(x, y)]
        # Plot validation results for each of the top_confgs
        avg_rps = []
        avg_ssr = []
        for i in range(len(df_search)):
            varsel_dict = {1:[], 4:[], 7:[], 10:[]}
            leads = int(df_search.iloc[i]['lead'])
            result_dir_config = f'{exp_results_dir}/selection/{nmodels}_{sulfix}/config_{i:03d}'
            make_dir(result_dir_config)
            # RMSE = [np.load(os.path.join(checkpoints_dir, j)) for j in os.listdir(checkpoints_dir) if j.startswith('RMSE') and j.endswith(f'{i:04d}_{ntelnet:04d}.npy')][0]
            RMSE = np.load(os.path.join(checkpoints_dir, f'RMSE_{nmodels}_{sulfix}_{i:04d}_{ntelnet:04d}.npy'))
            RPS = np.load(os.path.join(checkpoints_dir, f'RPS_{nmodels}_{sulfix}_{i:04d}_{ntelnet:04d}.npy'))
            SSR = np.load(os.path.join(checkpoints_dir, f'SSR_{nmodels}_{sulfix}_{i:04d}_{ntelnet:04d}.npy'))
            ranks = np.load(os.path.join(checkpoints_dir, f'ranks_{nmodels}_{sulfix}_{i:04d}_{ntelnet:04d}.npy'))
            ranks_ext = np.load(os.path.join(checkpoints_dir, f'ranks_ext_{nmodels}_{sulfix}_{i:04d}_{ntelnet:04d}.npy'))
            obs_freq = np.load(os.path.join(checkpoints_dir, f'obs_freq_{nmodels}_{sulfix}_{i:04d}_{ntelnet:04d}.npy'))
            prob_avg = np.load(os.path.join(checkpoints_dir, f'prob_avg_{nmodels}_{sulfix}_{i:04d}_{ntelnet:04d}.npy'))
            pred_marginal = np.load(os.path.join(checkpoints_dir, f'pred_marginal_{nmodels}_{sulfix}_{i:04d}_{ntelnet:04d}.npy'))
            rel = np.load(os.path.join(checkpoints_dir, f'rel_{nmodels}_{sulfix}_{i:04d}_{ntelnet:04d}.npy'))
            res = np.load(os.path.join(checkpoints_dir, f'res_{nmodels}_{sulfix}_{i:04d}_{ntelnet:04d}.npy'))
            pc_coefs = np.load(os.path.join(checkpoints_dir, f'PCA_coefs_{nmodels}_{sulfix}_{i:04d}_{ntelnet:04d}.npy'))
            pc_loadings = np.load(os.path.join(checkpoints_dir, f'PCA_loadings_{nmodels}_{sulfix}_{i:04d}_{ntelnet:04d}.npy'))
            vs_wgts = xr.open_dataset(f'{checkpoints_dir}/varsel_{i:04d}_{ntelnet:04d}.nc')['VSweights']
            for k in init_months:
                varsel_dict[k] = vs_wgts.sel(time=vs_wgts['time.month']==k).values[:, :, 3:].mean(1)  # dict values have shape (nsamples, nleads, nfeats)
            avg_rps.append(np.nanmean(RPS, axis=np.s_[1, 2, 3, 4]))  # average RPS over all init months, leads, lats and lons
            avg_ssr.append(np.nanmean(SSR, axis=np.s_[1, 2, 3, 4]))  # average SSR over all init months, leads, lats and lons
            gs_rmse = {'plot_specs': [1, 1, 0.2, 0.2], 'subplot_specs': [[1, 1, None, None]], 'fig_size': (10, 10)}
            gs_rps = {'plot_specs': [1, 1, 0.2, 0.2], 'subplot_specs': [[1, 1, None, None]], 'fig_size': (10, 10)}
            gs_pca = {'plot_specs': [1, 1, 0.2, 0.2], 'subplot_specs': [[1, 2, None, None]], 'fig_size': (15, 8)}

            # Plots
            for ii, init in enumerate(init_months):
                for jj, lead in enumerate(np.arange(3, leads)):
                    RMSE_ = np.nanmean(RMSE[:, ii, jj], axis=0)[None]  # (nmodel, nlat, nlon)
                    plot_error_maps(coords, RMSE_, ['TelNet'], f'{result_dir_config}/RMSE_{init}_{lead}', '', gs_rmse, 'RMSE', True, cbar_orientation='vertical')
                    RPS_ = np.nanmean(RPS[:, ii, jj], axis=0)[None]  # (nmodel, nlat, nlon)
                    plot_error_maps(coords, RPS_, ['TelNet'], f'{result_dir_config}/RPS_{init}_{lead}', '', gs_rps, 'RPS', True, cbar_orientation='vertical')
                    ranks_ = ranks[:, ii, jj][:, None]  # (nsample, nmodel, nvalidpoints*nyrs)
                    plot_rank_histogram(ranks_, ['TelNet'], f'{result_dir_config}/rank_histogram_{init}_{lead}', 2, 3, (15, 10))
                    ranks_ext_ = ranks_ext[:, ii, jj][:, None]  # (nsample, nmodel, nvalidpoints*nyrs)
                    plot_rank_histogram(ranks_ext_, ['TelNet'], f'{result_dir_config}/rank_histogram_ev_{init}_{lead}', 2, 3, (15, 10))
                    obs_freq_ = obs_freq[:, ii, jj][:, None]  # (nsample, nmodel, ncategs, nbins)
                    prob_avg_ = prob_avg[:, ii, jj][:, None]  # (nsample, nmodel, ncategs, nbins)
                    pred_marginal_ = pred_marginal[:, ii, jj][:, None]  # (nsample, nmodel, ncategs, nbins)
                    rel_ = rel[:, ii, jj][:, None]  # (nsample, nmodel, ncategs)
                    res_ = res[:, ii, jj][:, None]  # (nsample, nmodel, ncategs)
                    plot_prob_diags(prob_avg_, obs_freq_, pred_marginal_, rel_, res_, ['TelNet'], f'{result_dir_config}/prob_diags_{init}_{lead}', 2, 3, (22, 10))
                    pca_coefs_ = np.median(pc_coefs[:, :, ii, jj], 0)  # (nmodel+1, npcs)
                    pca_loadings_ = np.median(pc_loadings[:, :, ii, jj], 0)  # (nmodel+1, npcs, nlat, nlon)
                    plot_pca_maps(pca_loadings_, pca_coefs_, [coords[0]]+coords, ['Observation']+['TelNet'], result_dir_config, f'pca_{init}_{lead}', gs_pca, True, cbar_orientation='vertical')

            init_months_str = ['Feb', 'May', 'Aug', 'Nov']
            xlabels = {'Feb': ['MAM', 'AMJ', 'MJJ', 'JJA', 'JAS', 'ASO'][0:leads-3],
                       'May': ['JJA', 'JAS', 'ASO', 'SON', 'OND', 'DJF'][0:leads-3],
                       'Aug': ['SON', 'OND', 'NDJ', 'DJF', 'JFM', 'FMA'][0:leads-3],
                       'Nov': ['DJF', 'JFM', 'FMA', 'MAM', 'AMJ', 'MJJ'][0:leads-3]}
            if len(vs_wgts.shape) == 4:
                plot_mn_varsel_wgts(varsel_dict, vs_wgts.index.values, xlabels, init_months, init_months_str, 'varsel_weights_mn', f'{result_dir_config}')
            else:
                gs_vs = {'plot_specs': [1, 1, None, None], 'subplot_specs': [3, 3, None, None], 'fig_size': (10, 12)}
                for n, i in enumerate(init_months):
                    plot_mean_varsel_maps(varsel_dict[i], np.append(vs_wgts.lat.values, Y.lat[-1]), np.append(vs_wgts.lon.values, Y.lon[-1]), xlabels[init_months_str[n]], vs_wgts.index.values, result_dir_config, f'varsel_{init_months_str[n]}', gs_vs, cbar_orientation='vertical')
        
        plot_boxplot(avg_rps, f'{exp_results_dir}/selection/{nmodels}_{sulfix}/', 'RPS')
        plot_boxplot(avg_ssr, f'{exp_results_dir}/selection/{nmodels}_{sulfix}/', 'SSR')
        exit()
        if not train_val_era5:
            combs_RPS = []
            combs_models = []
            for comb in models_combs:
                idx = np.unique([i for i, x in enumerate(models_list) if np.all(np.isin(np.array(x), np.array(comb)))])
                if len(idx) > 0:
                    combs_RPS.append(np.mean(top_RPS[idx]))
                    combs_models.append(comb)
            top_model_comb = combs_models[np.argmin(combs_RPS)]
        else:
            top_model_comb = ['ERA5']
        print(f'Top model combination: {top_model_comb}')

        # Plot frequency of top 1 models conditioned on the most frequent model combination
        top_idcs = np.stack([top_idcs[i] for i, x in enumerate(models_list) if np.all(np.isin(np.array(x), np.array(top_model_comb)))], 0)
        top_RPS = np.stack([top_RPS[i] for i, x in enumerate(models_list) if np.all(np.isin(np.array(x), np.array(top_model_comb)))], 0)
        # feat_order = np.stack([feat_order[i] for i, x in enumerate(models_list) if np.all(np.isin(np.array(x), np.array(top_model_comb)))], 0)
        model_freq = Counter(top_idcs)
        model_freq = {k: v for k, v in model_freq.items()}
        model_freq = dict(sorted(model_freq.items()))

        max_freq = max(model_freq.values())
        top_freq_idx = [k for k, v in model_freq.items() if v == max_freq]
        if len(top_freq_idx) > 1:  # If two models have the same frequency, select the one with the lowest RPS
            top_RPSs = []
            for j in top_freq_idx:
                dummy_idcs = np.array([i for i in top_idcs if i == j])
                top_RPSs.append(top_RPS[dummy_idcs].mean())
            top_idx = top_freq_idx[np.argmin(top_RPSs)]
        else:
            top_idx = top_freq_idx[0]
        plot_model_freq(model_freq, top_idx, result_dir)

        # Plot features frequency conditioned on the most frequent model architecture
        model_config = search_df.iloc[top_idx]
        print(f'Most frequent model {top_idx}:\n {model_config}')
        # nfeats = int(model_config['nfeats'])
        # feat_pos = np.where(top_idcs == top_idx)[0]
        # feat_order = feat_order[feat_pos, :nfeats, :]  # samples, nfeats, npatches
        # plot_feat_freq(feat_order, result_dir)
        # final_feats = {}
        # for j in range(feat_order.shape[2]):
        #     feat_order_list = [tuple(np.sort(row)) for row in feat_order[:, :, j]]
        #     print (feat_order_list)
        #     most_common_feats = Counter(feat_order_list).most_common(1)[0][0]
        #     final_feats[j] = [i for i in idcs_list if i in most_common_feats]
        # model_config = [int(x) if x % 1 == 0 else float(x) for x in model_config.values]
        # print (f'Most frequent features: {final_feats}')

        # np.savetxt(os.path.join(f'{exp_data_dir}/models/', f'final_feats_{nmodels}_{sulfix}.txt'), final_feats, delimiter=',', fmt='%s')
        # np.save(os.path.join(f'{exp_data_dir}/models/', f'final_feats_{nmodels}_{sulfix}.npy'), final_feats, allow_pickle=True)
        np.savetxt(os.path.join(f'{exp_data_dir}/models/', f'top_models_comb_{nmodels}_{sulfix}.txt'), top_model_comb, delimiter=',', fmt='%s')
        np.savetxt(os.path.join(f'{exp_data_dir}/models/', f'model_config_{nmodels}_{sulfix}.txt'), model_config, delimiter=',', fmt='%.5f')
    
    print (f'Time elapsed: {datetime.now()-init_time}')

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Model selection sampling')
    parser.add_argument('-n','--number', help='TelNet sample size', required=True, default=1000)
    parser.add_argument('-r','--random_search', help='Random search size. Set to -1 to perform complete grid search', required=False, default=-1)
    parser.add_argument('-m','--nmodels', help='Number of models to select per sample', required=False, default=7)
    parser.add_argument('-t', '--telnet', help='TelNet version', required=False, default=2)
    parser.add_argument('-i','--init_seed', help='Initial config', required=False, default=0)
    parser.add_argument('-f','--final_seed', help='Final config', required=False, default=-1)
    parser.add_argument('-gpu','--which_gpu', help='Run on a specific GPU', required=False, default=0)
    parser.add_argument('--ensmn', help='CMIP6 Ensemble mean. Default=True, use no-ensmn for False', required=False, action=argparse.BooleanOptionalAction)
    parser.add_argument('--train_era5', help='Use ERA5 as training and validation dataset. Default=False', required=False, action=argparse.BooleanOptionalAction)
    args = vars(parser.parse_args())
    n = int(args['number'])
    r = int(args['random_search'])
    m = int(args['nmodels'])
    t = int(args['telnet'])
    init_seed = int(args['init_seed'])
    final_seed = int(args['final_seed'])
    which_gpu = int(args['which_gpu'])
    ensmn = bool(args['ensmn'])
    train_val_era5 = bool(args['train_era5'])
    
    main(n, r, m, ensmn, t, init_seed, final_seed, which_gpu, train_val_era5, reproduce_paper=True)
