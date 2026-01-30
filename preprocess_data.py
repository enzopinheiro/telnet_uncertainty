import os
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import xarray as xr
from utils import get_cmip6_names, exp_results_dir, shape2mask
import xesmf as xe

def preprocess_data(darr):

    new_time = pd.date_range('1850-01-01', '2014-12-01', freq='MS')
    darr['time'] = new_time
    variable = darr.name

    if variable == 'pr':
        ndays = darr.time.dt.days_in_month
        darr = darr * 86400 * ndays  # convert from kg/m2/s to mm/month

    return darr    

def read_era5_data(var, datadir, region_mask=None, mask_ocean=False, level=None, period=('1940-01-01', '2024-12-01')):

    if var != 'geopotential':
        df_var = xr.open_dataset(f'{datadir}/e5_monthly_{var}_1940-2024.nc').sel(time=slice(period[0], period[1]))
    else:
        df_var = xr.open_dataset(f'{datadir}/e5_monthly_{var}_1940-2024.nc', chunks=20).sel(expver=1, level=level, time=slice(period[0], period[1]))
    
    if region_mask is not None:
        mask = shape2mask(region_mask, df_var['lon'].values, df_var['lat'].values, 1.)
        df_var['pr'].values[:, ~mask] = np.nan
    if mask_ocean:
        mask = xr.open_dataset(f'{datadir}/e5_land_sea_mask_south_america.nc')
        df_var = df_var.where(np.tile(mask['lsm'].values, (df_var.time.size, 1, 1)) > 0.5, np.nan)

    if var == 'pr' and df_var['pr'].units != 'mm':
        print ('aqui')
        ndays = df_var['pr'].time.dt.days_in_month
        # ndays = np.tile(np.array([monthrange(i.year, i.month)[1] for i in pd.to_datetime(df_var['pr'].time.values)])[:, None, None], ((1, df_var['pr'].shape[1], df_var['pr'].shape[2])))
        df_var['pr'] = df_var['pr']*1000*ndays
        df_var['pr']['units'] = 'mm'
    elif var == 'geopotential' and df_var['z'].units != 'm':
        df_var['z'] = df_var['z']/9.80665
        df_var['z']['units'] = 'm'

    return df_var

if __name__ == '__main__':

    models = get_cmip6_names()

    root_datadir = os.getenv('DATADIR')
    telnet_datadir = os.getenv('TELNET_DATADIR')
    cmip_raw_dir = f'{root_datadir}/cmip6'
    ersst_datadir = f'{root_datadir}/ersst_v5'
    era5_datadir = f'{root_datadir}/era5'

    cmip_outdir = f'{telnet_datadir}/numerical_models_data/cmip6'
    os.makedirs(cmip_outdir, exist_ok=True)
    era5_outdir = f'{telnet_datadir}/era5'
    os.makedirs(era5_outdir, exist_ok=True)
    img_dir = f'{exp_results_dir}/regrid_output/'
    os.makedirs(img_dir, exist_ok=True)

    ds_tar_1dg = xr.open_mfdataset(f'{cmip_raw_dir}/pr_*E3SM-1-1-ECA*.nc', concat_dim='time', combine='nested')
    ds_tar_2dg = xr.open_dataset(f'{ersst_datadir}/sst.mnmean.v5.nc')

    # ERA 5
    if not os.path.exists(f'{era5_outdir}/e5_monthly_pr_south-america_1940-2024_1dg.nc'):
        ds = xr.open_mfdataset(f'{era5_datadir}/single/e5_monthly_pcp_*.nc', concat_dim='time', combine='nested')
        regridder = xe.Regridder(ds, ds_tar_1dg, 'bilinear', ignore_degenerate=True, periodic=True)
        ds_out = regridder(ds)
        ds_out.coords['lon'] = (ds_out.coords['lon'] + 180) % 360 - 180
        ds_out = ds_out.sortby(ds_out.lon)
        ds_out = ds_out.sel(lat=slice(-60, 15), lon=slice(-85, -30))  # South America
        ds_out = ds_out.rename({'tp': 'pr'})
        ndays = ds_out['pr'].time.dt.days_in_month
        ds_out['pr'] = ds_out['pr']*1000*ndays
        ds_out['pr']['units'] = 'mm'
        ds_out.to_netcdf(f'{era5_outdir}/e5_monthly_pr_south-america_1940-2024_1dg.nc')

    # era5_vars = ['u10', 'v10', 'geopotential']

    # periods = [('1940-01-01', '1970-12-01'), ('1971-01-01', '2000-12-01'), ('2001-01-01', '2024-12-01')]
    # levels = [1000, 700, 500]
    # for var in era5_vars:
    #     if os.path.exists(f'{era5_outdir}/e5_monthly_{var}_1940-2024_2dg.nc'):
    #             print (f'{era5_outdir}/e5_monthly_{var}_1940-2024_2dg.nc')
    #             continue
    #     if var in ['u10', 'v10']:
    #         ds_all = []
    #         for period in periods:
    #             print (var, period)
    #             ds_in = read_era5_data(var, era5_datadir+f'/single', period=period)
    #             print (ds_in)
    #             regridder = xe.Regridder(ds_in, ds_tar_2dg, 'bilinear', ignore_degenerate=True, periodic=True)
    #             ds_out = regridder(ds_in)
    #             ds_out.to_netcdf(f'{era5_outdir}/e5_monthly_{var}_{period[0][0:4]}-{period[1][0:4]}_2dg.nc')
    #             # ds_all.append(ds_out)
    #         # ds_out = xr.concat(ds_all, dim='time')
    #         # ds_out.to_netcdf(f'{era5_outdir}/e5_monthly_{var}_1940-2024_2dg.nc')
    #     else:
    #         ds_all = []
    #         for level in levels[2:]:
    #             ds_periods = []
    #             for period in periods[1:]:
    #                 print (level, period)     
    #                 ds_in = read_era5_data(var, era5_datadir+f'/levels', level=level, period=period)
    #                 print (ds_in)
    #                 regridder = xe.Regridder(ds_in, ds_tar_2dg, 'bilinear', ignore_degenerate=True, periodic=True)
    #                 ds_out = regridder(ds_in)
    #                 ds_out.to_netcdf(f'{era5_outdir}/e5_monthly_hgt{level}_{period[0][0:4]}-{period[1][0:4]}_2dg.nc')
    #                 # ds_periods.append(ds_out)
    #             # ds_out = xr.concat(ds_periods, dim='time')
    #             # ds_all.append(ds_out)
                
    #         # ds_out = xr.concat(ds_all, dim='level')
    #         # ds_out = ds_out.rename({'z': 'hgt'})
    #         # ds_out.to_netcdf(f'{era5_outdir}/e5_monthly_hgt_1940-2024_2dg.nc')
    #     print ('Done')




    vars = ['pr', 'tos', 'uas', 'vas', 'zg']  #'tos', 'uas', 'vas', 'zg'
    for model in models[16:]:
        for variable in vars:
            print (model, variable)
            if os.path.exists(f'{cmip_outdir}/{variable}_{model}_1850-2014.nc'):
                print (f'{cmip_outdir}/{variable}_{model}_1850-2014.nc already exists')
                continue
            ds_in = xr.open_mfdataset(f'{cmip_raw_dir}/{variable}_*{model}*.nc', concat_dim='time', combine='nested')
            plt.figure()
            if variable == 'zg':
                ds_in[variable].isel(plev=0, time=100).plot.contourf()
            else:
                ds_in[variable].isel(time=100).plot.contourf()
            plt.savefig(f'{img_dir}/{model}_{variable}_original.png')
            
            if variable == 'pr':
                regridder = xe.Regridder(ds_in, ds_tar_1dg, 'bilinear', ignore_degenerate=True, periodic=True)
                ds_out = regridder(ds_in)
                ds_out.coords['lon'] = (ds_out.coords['lon'] + 180) % 360 - 180
                ds_out = ds_out.sortby(ds_out.lon)
                ds_out = ds_out.sel(lat=slice(-60, 15), lon=slice(-85, -30))  # South America
            else:
                regridder = xe.Regridder(ds_in, ds_tar_2dg, 'bilinear', ignore_degenerate=True, periodic=True)
                ds_out = regridder(ds_in)
            darr_out = preprocess_data(ds_out[variable])

            plt.figure()
            if variable == 'zg':
                darr_out.isel(plev=0, time=100).plot.contourf()
            else:
                darr_out.isel(time=100).plot.contourf()
            plt.savefig(f'{img_dir}/{model}_{variable}_regridded.png')

            ds = darr_out.to_dataset(name=variable)
            if variable == 'pr':
                ds.to_netcdf(f'{cmip_outdir}/{model}_monthly_{variable}_south-ameirca_1850-2014_1dg.nc')
            else:
                ds.to_netcdf(f'{cmip_outdir}/{variable}_{model}_1850-2014_2dg.nc')
            del regridder
