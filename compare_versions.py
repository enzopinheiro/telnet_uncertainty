import argparse
from datetime import datetime
import math
import os
import h5py
import numpy as np
import xarray as xr
from utilities.plots import plot_error_maps, plot_mn_varsel_wgts, plot_rank_histogram, plot_prob_diags, plot_rps_global_avg, scorebars
from utils import exp_data_dir, exp_results_dir, make_dir
from utils import read_input_data

def load_metric_array(seed_n, metric, result_dir):
 
    checkpoint_file = f'{result_dir}/{metric}_{seed_n}.h5'
    if os.path.exists(checkpoint_file):
        # print ('Restarting the search from the last checkpoint ...', end = "\r")
        with h5py.File(checkpoint_file, 'r') as hf:
            arr = hf['dataset'][()]
    else:
        arr = None
   
    return arr

def read_test_metric_files(seed_n, region, metrics_dir, lat_wgts):

    metric_names = ['RMSE', 'RPS', 'ranks', 'ranks_ext', 'obs_freq', 'prob_avg', 'pred_marginal', 'rel', 'res'] #, 'RPSS']
    metrics_names = [f'{i}{region}' for i in metric_names]
    metrics = [None]*len(metric_names)
    for i, metric in enumerate(metrics_names):
        if metric != 'RPSS':
            metrics[i] = load_metric_array(seed_n, metric, metrics_dir)[0, :, 3:]  # Reads first model only and from the third lead onwards
        else:
            metrics[i] = load_metric_array(seed_n, metric, metrics_dir)[-1, :, 3:]  # For RPSS, reads last model only (clim as reference) and from the third lead onwards

    RMSE_avg = np.nanmean(metrics[0]*lat_wgts[None, None], axis=np.s_[-2, -1])  # ninits, nleads
    RPS_avg = np.nanmean(metrics[1]*lat_wgts[None, None], axis=np.s_[-2, -1])  # ninits, nleads

    RMSE, RPS, ranks, ranks_ext, obs_freq, prob_avg, pred_marginal, rel, res = metrics
    return RMSE, RPS, ranks, ranks_ext, obs_freq, prob_avg, pred_marginal, rel, res, RMSE_avg, RPS_avg

def read_val_metric_files(seed_n, metrics_dir):

    ncombs = [i.split('/')[-1].split('_')[-1].split('.')[0] for i in os.listdir(metrics_dir)][0]
    RPS_avg = load_metric_array(f'{seed_n}_{ncombs}', 'checkpoint', metrics_dir)[1].mean()

    return RPS_avg

def stack_samples(seeds, region, metrics_dir, lat_wgts):
    
    RMSE, RPS, ranks, ranks_ext, obs_freq, prob_avg, pred_marginal, rel, res, RMSE_avg, RPS_avg = [], [], [], [], [], [], [], [], [], [], []
    
    for seed in seeds:
        RMSE_, RPS_, ranks_, ranks_ext_, obs_freq_, prob_avg_, pred_marginal_, rel_, res_, RMSE_avg_, RPS_avg_ = read_test_metric_files(seed, region, metrics_dir, lat_wgts)
        RMSE.append(RMSE_)
        RPS.append(RPS_)
        ranks.append(ranks_)
        ranks_ext.append(ranks_ext_)
        obs_freq.append(obs_freq_)
        prob_avg.append(prob_avg_)
        pred_marginal.append(pred_marginal_)
        rel.append(rel_)
        res.append(res_)
        RMSE_avg.append(RMSE_avg_)
        RPS_avg.append(RPS_avg_)
    
    RMSE = np.stack(RMSE, axis=0)  # nsamples, ninits, nleads, nlat, nlon
    RPS = np.stack(RPS, axis=0)  # nsamples, ninits, nleads, nlat, nlon
    ranks = np.stack(ranks, axis=0)  # nsample, ninit, nlead, nvalidpoints*nyrs
    ranks_ext = np.stack(ranks_ext, axis=0)  # nsample, ninit, nlead, nvalidpoints*nyrs
    obs_freq = np.stack(obs_freq, axis=0)  # nsample, ninit, nlead, ncategs, nbins
    prob_avg = np.stack(prob_avg, axis=0)  # nsample, ninit, nlead, ncategs, nbins
    pred_marginal = np.stack(pred_marginal, axis=0)  # nsample, ninit, nlead, ncategs, nbins
    rel = np.stack(rel, axis=0)  # nsample, ninit, nlead, ncategs
    res = np.stack(res, axis=0)  # nsample, ninit, nlead, ncategs
    RMSE_avg = np.stack(RMSE_avg, axis=0)  # nsample, ninit, nlead
    RPS_avg = np.stack(RPS_avg, axis=0)  # nsample, ninit, nlead

    return RMSE, RPS, ranks, ranks_ext, obs_freq, prob_avg, pred_marginal, rel, res, RMSE_avg, RPS_avg

def stack_versions(seeds, models_versions, region, metrics_dir, lat_wgts):

    RMSE, RPS, ranks, ranks_ext, obs_freq, prob_avg, pred_marginal, rel, res, RMSE_avg, RPS_avg = [], [], [], [], [], [], [], [], [], [], []

    for model_version in models_versions:
        metrics_dir_version = f'{metrics_dir}/{model_version}'
        RMSE_, RPS_, ranks_, ranks_ext_, obs_freq_, prob_avg_, pred_marginal_, rel_, res_, RMSE_avg_, RPS_avg_ = stack_samples(seeds, region, metrics_dir_version, lat_wgts)
        RMSE.append(RMSE_)
        RPS.append(RPS_)
        ranks.append(ranks_)
        ranks_ext.append(ranks_ext_)
        obs_freq.append(obs_freq_)
        prob_avg.append(prob_avg_)
        pred_marginal.append(pred_marginal_)
        rel.append(rel_)
        res.append(res_)
        RMSE_avg.append(RMSE_avg_)
        RPS_avg.append(RPS_avg_)
    
    RMSE = np.stack(RMSE, axis=1)  # nsamples, nmodels, ninits, nleads, nlat, nlon
    RPS = np.stack(RPS, axis=1)  # nsamples, nmodels, ninits, nleads, nlat, nlon
    ranks = np.stack(ranks, axis=1)  # nsample, nmodel, ninit, nlead, nvalidpoints*nyrs
    ranks_ext = np.stack(ranks_ext, axis=1)  # nsample, nmodel, ninit, nlead, nvalidpoints*nyrs
    obs_freq = np.stack(obs_freq, axis=1)  # nsample, nmodel, ninit, nlead, ncategs, nbins
    prob_avg = np.stack(prob_avg, axis=1)  # nsample, nmodel, ninit, nlead, ncategs, nbins
    pred_marginal = np.stack(pred_marginal, axis=1)  # nsample, nmodel, ninit, nlead, ncategs, nbins
    rel = np.stack(rel, axis=1)  # nsample, nmodel, ninit, nlead, ncategs
    res = np.stack(res, axis=1)  # nsample, nmodel, ninit, nlead, ncategs
    RMSE_avg = np.stack(RMSE_avg, axis=1)  # nsample, nmodel, ninit, nlead
    RPS_avg = np.stack(RPS_avg, axis=1)  # nsample, nmodel, ninit, nlead

    # Reference is the first model
    RMSESS = np.stack([((1-(RMSE_avg[:, i]/RMSE_avg[:, 0]))*100) for i in range(1, RMSE.shape[1])], 1)  # nsamples, nmodels-1, ninits, nleads
    RPSS = np.stack([((1-(RPS_avg[:, i]/RPS_avg[:, 0]))*100) for i in range(1, RPS.shape[1])], 1)  # nmodels, nmodels-1, ninits, nleads

    return RMSE, RPS, ranks, ranks_ext, obs_freq, prob_avg, pred_marginal, rel, res, RMSE_avg, RPS_avg, RMSESS, RPSS

def read_varsel_weights(seeds, models_versions, metrics_dir):

    varsel_dict = {1: {ver: [] for ver in models_versions}, 
                   4: {ver: [] for ver in models_versions}, 
                   7: {ver: [] for ver in models_versions}, 
                   10: {ver: [] for ver in models_versions}}
    for version in models_versions:
        metrics_dir_version = f'{metrics_dir}/{version}'
        varsel_dict_version = {1:[], 4:[], 7:[], 10:[]}
        for seed in seeds:
            vs_ds = xr.open_dataset(f'{metrics_dir_version}/varsel_{seed}.nc')  # (time, lead, indices)
            for i in [1, 4, 7, 10]:
                varsel_dict_version[i].append(vs_ds['VSweights'].sel(time=vs_ds['time.month']==i).values[:, :, 3:].mean(np.s_[0, 1]))  # (nleads, nfeats)
                # varsel_dict_version[i].append(vs_ds['VSweights'].sel(time=vs_ds['time.month']==i).values[:].mean(0))  # (nleads, nfeats)
        for i in [1, 4, 7, 10]:
            varsel_dict[i][version] = np.stack(varsel_dict_version[i], axis=0)  # (nsamples, nleads, nfeats)  per init month and version
    
    return varsel_dict

def read_uncertainty_metrics(seeds, models_versions, init_months, nleads, metrics_dir):
    """
    Reads uncertainty data for the specified seeds and model versions.
    Returns a dictionary with uncertainty data for each model version.
    """

    uncertainty_metrics = np.full((len(seeds), len(models_versions), 2, len(init_months), nleads), np.nan)  # (nsamples, nmodels, 2, ninits, nleads)

    for n, version in enumerate(models_versions):
        metrics_dir_version = f'{metrics_dir}/{version}'
        for m, seed in enumerate(seeds):
            var_alea = xr.open_dataset(f'{metrics_dir_version}/var_aleatoric_{seed}.nc')['var']
            var_epis = xr.open_dataset(f'{metrics_dir_version}/var_epistemic_{seed}.nc')['var']
            for l, k in enumerate(init_months):
                uncertainty_metrics[m, n, 0, l, :] = np.nanmean(var_alea.sel(time=var_alea['time.month']==k).values[:, 3:3+nleads].sum(2), axis=np.s_[0, 2, 3])  # (nleads)
                uncertainty_metrics[m, n, 1, l, :] = np.nanmean(var_epis.sel(time=var_epis['time.month']==k).values[:, 3:3+nleads].sum(2), axis=np.s_[0, 2, 3])  # (nleads)

    return uncertainty_metrics

def main(n, models_versions, leads):

    seeds = np.arange(n)
    init_months = [1, 4, 7, 10]
    leads = np.arange(3, leads)
    result_dir = f'{exp_results_dir}/test/versions_comparison'
    make_dir(result_dir)
    val_metrics_dir = f'{exp_data_dir}/checkpoints_sel/'
    test_metrics_dir = f'{exp_data_dir}/checkpoints_model/'
    target_regions = ['SA']

    X, Y = read_input_data()

    models_titles = []
    for i in models_versions:
        nmodels = i.split('_')[0]
        if 'lead' in i:
            nleads = i.split('_')[-1][0]
            lead_str = 'lead' if nleads == '1' else 'leads'
            nleads = '- '+nleads
        else:
            nleads = ' '
            lead_str = ' '
        if 'kl' in i:
            model_type = 'KL'
        elif 'mc' in i:
            model_type = 'MC'
        else:
            model_type = ' '
        if 'ens' in i:
            train_type = 'ENS'
        elif 'categ' in i:
            train_type = 'Categ'
        else:
            train_type = ' '
        model_str = 'model' if nmodels == '1' else 'models'
        if 'ensmn' in i:
            models_titles.append(f'{nmodels} CMIP6 EnsMN')
        else:
            if 'era5' in i:
                models_titles.append(f'ERA5 {model_type} {train_type} {nleads} {lead_str}')
            else:
                models_titles.append(f'CMIP6 {model_type} {train_type} {nleads} {lead_str}')

    # # Plot of RPS_avg from validation set with 95% confidence intervals
    # RPS_avg_samples_versions = []
    # for version in models_versions:
    #     RPS_avg_samples = []
    #     for seed in seeds:
    #         RPS_avg = read_val_metric_files(seed, val_metrics_dir+'/'+version)
    #         RPS_avg_samples.append(RPS_avg)
    #     RPS_avg_samples = np.stack(RPS_avg_samples, axis=0)
    #     RPS_avg_samples_versions.append(RPS_avg_samples)
    # RPS_avg_samples_versions = np.stack(RPS_avg_samples_versions, axis=1)  # samples, models

    # # Calculate mean and confidence intervals
    # mean_RPS_avg = np.mean(RPS_avg_samples_versions, axis=0)  # Mean over samples
    # std_RPS_avg = np.std(RPS_avg_samples_versions, axis=0)  # Standard deviation over samples
    # conf_interval = 1.96 * std_RPS_avg / np.sqrt(RPS_avg_samples_versions.shape[0])  # 95% confidence interval

    # # Plotting
    # plot_rps_global_avg(mean_RPS_avg, models_titles, conf_interval, result_dir, 'RPS_val_global_avg')

    nrows = 2 if len(models_versions) > 3 else 1
    ncols = math.ceil(len(models_versions) / 2) if len(models_versions) > 3 else 3
    for region in target_regions:
        if region == 'N':
            lat = (9.5, -5.5)
            lon = (-70.5, -49.5)
            if nrows > 1:
                fig_size = (18, 7)
            else:
                fig_size = (18, 10)
            hspace = 0.2
            draw_rects = False
        elif region == 'SE':
            lat = (-25.5, -34.5)
            lon = (-60.5, -49.5)
            if nrows > 1:
                fig_size = (18, 7)
            else:
                fig_size = (18, 10)
            hspace = 0.2
            draw_rects = False
        else:
            lat = (12.5, -56.5)
            lon = (-82.5, -33.5)
            if nrows > 1:
                fig_size = (16, 10)
            else:
                fig_size = (25, 10)
            hspace = 0.2
            draw_rects = True
        lat_idx = (np.where(Y['var'].lat.values == lat[0])[0][0], np.where(Y['var'].lat.values == lat[1])[0][0])
        lon_idx = (np.where(Y['var'].lon.values == lon[0])[0][0], np.where(Y['var'].lon.values == lon[1])[0][0])
        lats = Y['var'].lat.values[lat_idx[0]:lat_idx[1]+1]
        lons = Y['var'].lon.values[lon_idx[0]:lon_idx[1]+1]
        x, y = np.meshgrid(lons, lats)
        coords = [(x, y) for i in range(len(models_versions))]
        lat_wgts = np.cos(np.deg2rad(y))
        lat_wgts = lat_wgts / lat_wgts.mean()
        file_region_name = '' if region == 'SA' else f'_{region}'
        if nrows == 1:
            fig_size_diags = (21, 5)
        else:
            fig_size_diags = (30, 10)
        RMSE, RPS, ranks, ranks_ext, obs_freq, prob_avg, pred_marginal, rel, res, RMSE_avg, RPS_avg, RMSESS, RPSS = stack_versions(seeds, models_versions, file_region_name, test_metrics_dir, lat_wgts)
        gs = {'plot_specs': [nrows, ncols, None, hspace], 'subplot_specs': [[1, 1, None, None] for _ in range(len(models_versions))], 'fig_size': fig_size}
        print ('Plotting ...')
        # Plotting
        # Calculate mean and confidence intervals
        mean_RPS_avg = np.mean(RPS_avg.mean(np.s_[-1, -2]), axis=0)  # Mean over samples
        std_RPS_avg = np.std(RPS_avg.mean(np.s_[-1, -2]), axis=0)  # Standard deviation over samples
        conf_interval = 1.96 * std_RPS_avg / np.sqrt(RPS_avg.shape[0])  # 95% confidence interval
        plot_rps_global_avg(mean_RPS_avg, models_titles, conf_interval, result_dir, f'RPS_test_global_avg_{region}')

        # Plots
        for ii, i in enumerate(init_months):
            for jj, j in enumerate(leads):
                RMSE_ = np.nanmean(RMSE[:, :, ii, jj], axis=0)  # (nmodel, nlat, nlon)
                plot_error_maps(coords, RMSE_, models_titles, f'{result_dir}/RMSE_{i}_{j}_{region}', '', gs, 'RMSE', True, cbar_orientation='vertical', draw_rects=draw_rects)
                RPS_ = np.nanmedian(RPS[:, :, ii, jj], axis=0)  # (nmodel, nlat, nlon)
                RPS_ = np.nanmean(RPS[:, :, ii, jj], axis=0)  # (nmodel, nlat, nlon)
                plot_error_maps(coords, RPS_, models_titles, f'{result_dir}/RPS_{i}_{j}_{region}', '', gs, 'RPS', True, cbar_orientation='vertical', draw_rects=draw_rects)
                ranks_ = ranks[:, :, ii, jj]  # (nsample, nmodel, nvalidpoints*nyrs)
                plot_rank_histogram(ranks_, models_titles, f'{result_dir}/rank_histogram_{i}_{j}_{region}', nrows, ncols, fig_size_diags)
                ranks_ext_ = ranks_ext[:, :, ii, jj]  # (nsample, nmodel, nvalidpoints*nyrs)
                plot_rank_histogram(ranks_ext_, models_titles, f'{result_dir}/rank_histogram_ev_{i}_{j}_{region}', nrows, ncols, fig_size_diags)
                obs_freq_ = obs_freq[:, :, ii, jj]  # (nsample, nmodel, ncategs, nbins)
                prob_avg_ = prob_avg[:, :, ii, jj]  # (nsample, nmodel, ncategs, nbins)
                pred_marginal_ = pred_marginal[:, :, ii, jj]  # (nsample, nmodel, ncategs, nbins)
                rel_ = rel[:, :, ii, jj]  # (nsample, nmodel, ncategs)
                res_ = res[:, :, ii, jj]  # (nsample, nmodel, ncategs)
                plot_prob_diags(prob_avg_, obs_freq_, pred_marginal_, rel_, res_, models_titles, f'{result_dir}/prob_diags_{i}_{j}_{region}', nrows, ncols, fig_size_diags)

        init_months_str = ['Feb', 'May', 'Aug', 'Nov']
        xlabels = {'Feb': ['MAM', 'AMJ', 'MJJ', 'JJA', 'JAS', 'ASO'][0:len(leads)],
                       'May': ['JJA', 'JAS', 'ASO', 'SON', 'OND', 'DJF'][0:len(leads)],
                       'Aug': ['SON', 'OND', 'NDJ', 'DJF', 'JFM', 'FMA'][0:len(leads)],
                       'Nov': ['DJF', 'JFM', 'FMA', 'MAM', 'AMJ', 'MJJ'][0:len(leads)]}
        scorebars(RMSE_avg[:, :, :, :len(leads)], xlabels, models_titles, init_months_str, f'Avg_RMSE_{region}', f'{result_dir}', ylim=(0.5, 1.6))
        scorebars(RPS_avg[:, :, :, :len(leads)], xlabels, models_titles, init_months_str, f'Avg_RPS_{region}', f'{result_dir}', ylim=(0.1, 0.6))

        scorebars(RMSESS[:, :, :, :len(leads)], xlabels, models_titles[1:], init_months_str, f'RMSESS_{region}', f'{result_dir}', ylim=(-20, 20))
        scorebars(RPSS[:, :, :, :len(leads)], xlabels, models_titles[1:], init_months_str, f'RPSS_{region}', f'{result_dir}', ylim=(-20, 20))
        # scorebars(RPSS_clim[:, :, :, :len(leads)], xlabels, models_titles, init_months_str, f'RPSS_clim_{region}', f'{result_dir}', ylim=(-15, 15))

    # Uncertainty metrics
    uncertainty_metrics = read_uncertainty_metrics(seeds, models_versions, init_months, len(leads), test_metrics_dir)  # (nsamples, nmodels, 2, ninits, nleads)
    # avg_var_p_str = r'$\overline{\mathrm{Var(p)_{a}}}$'
    avg_var_p_str = r''
    models_titles2 = ['\n'.join([title.split(' ')[0], ' '.join(title.split(' ')[1:5])]) for title in models_titles]
    xlabels = {avg_var_p_str: models_titles2}
    # xlabels = {avg_var_p_str: models_titles}
    scorebars(uncertainty_metrics.mean(np.s_[-1, -2])[:, :, 0:1, None].transpose(0, 2, 3, 1), xlabels, ['Aleatoric'], [avg_var_p_str], f'avg_aleatoric_var', f'{result_dir}', figsize=(20, 9), ylim=(0.57, 0.67))
    # avg_var_p_str = r'$\overline{\mathrm{Var(p)_{e}}}$'
    xlabels = {avg_var_p_str: models_titles2}
    # xlabels = {avg_var_p_str: models_titles}
    scorebars(uncertainty_metrics.mean(np.s_[-1, -2])[:, :, 1:2, None].transpose(0, 2, 3, 1), xlabels, ['Epistemic'], [avg_var_p_str], f'avg_epistemic_var', f'{result_dir}', figsize=(20, 9), ylim=(0.0009, 0.009))
    # avg_var_p_str = r'$\overline{\mathrm{Var(p)}}$'
    xlabels = {avg_var_p_str: models_titles2}
    # xlabels = {avg_var_p_str: models_titles}
    scorebars(uncertainty_metrics.sum(2).mean(np.s_[-1, -2])[:, :, None, None].transpose(0, 2, 3, 1), xlabels, ['Total'], [avg_var_p_str], f'avg_total_var', f'{result_dir}', figsize=(20, 9), ylim=(0.58, 0.68))
    
    subtitles = ['Feb > MAM', 'May > JJA', 'Aug > SON', 'Nov > DJF']
    xlabels = {st: models_titles2 for st in subtitles}
    scorebars(uncertainty_metrics[:, :, 0:1, :, 0].transpose(0, 2, 3, 1), xlabels, ['Aleatoric'], subtitles, f'aleatoric_var_lead1', f'{result_dir}', figsize=(20, 9), ylim=(0.25, 0.75))
    scorebars(uncertainty_metrics[:, :, 1:2, :, 0].transpose(0, 2, 3, 1), xlabels, ['Epistemic'], subtitles, f'epistemic_var_lead1', f'{result_dir}', figsize=(20, 9), ylim=(0.001, 0.01))

    model_predictors = []
    for version in models_versions:
        preds = np.load(os.path.join(f'{exp_data_dir}/models/', f'final_feats_{version}.npy'), allow_pickle=True).item()
        model_predictors.append(np.append(['ypred'], preds[0]))
    varsel_dict = read_varsel_weights(seeds, models_versions, test_metrics_dir)
    for i in init_months:
        if i == 1:
            leads_str = ['MAM', 'AMJ', 'MJJ']
        elif i == 4:
            leads_str = ['JJA', 'JAS', 'ASO']
        elif i == 7:
            leads_str = ['SON', 'OND', 'NDJ']
        else:
            leads_str = ['DJF', 'JFM', 'FMA']
        xlabels = {version:leads_str for version in models_titles}
        plot_mn_varsel_wgts(varsel_dict[i], model_predictors, xlabels, models_versions, models_titles, f'varsel_weights_mn_{i}', f'{result_dir}', figsize=(10, 15), individual_legends=False)

if __name__ == '__main__':
    
    parser = argparse.ArgumentParser(description='Model test sampling')
    parser.add_argument('-n','--number', help='Sample size', required=True, default=1000)
    parser.add_argument('-l','--leads', help='Number of telnet leads to evaluate', required=False, default=6)
    parser.add_argument('-v','--versions', nargs='+', help='List of versions. Ex: -v 1_models 2_models 2_ensmn', required=True)
    args = vars(parser.parse_args())
    n = int(args['number'])
    l = int(args['leads'])
    v = list(args['versions'])
    
    init_time = datetime.now()
    main(n, v, l)
    print (f'Time elapsed: {datetime.now()-init_time}')
