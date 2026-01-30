from copy import deepcopy
import xarray as xr
from matplotlib import pyplot as plt
from utils import read_input_data, DataManager, get_cmip6_names
from utilities.plotting_utils import MakePlot
from typing import Dict, List
import numpy as np
import cartopy.crs as ccrs
from matplotlib.colors import BoundaryNorm
from matplotlib import colors as clr


def preprocess_data(
        Ydm: DataManager, 
        train_yrs: np.ndarray,
        model_name: str,
    ):
    
    stat_yrs = np.arange(1952, 1981)
    Ydm['var'] = Ydm['var'].sel(model=model_name)
    Ydm.monthly2seasonal('var', 'sum', True)
    Ydm.compute_statistics(stat_yrs, ['mean', 'std'], 'var')
    Ydm.to_anomalies('var', stdized=False)
    Ydm.apply_detrend()

    levels = np.arange(-0.5, 0.55, 0.05)
    colors = ('#FFDEB2', '#FFA028', '#E08020', '#C15E1C', '#9F5127', '#764232', '#9C7462', '#BC9F8C', '#D6C2B0', '#EDDFCD', '#FCFCFC',
            '#FCFCFC', '#D6E3F7', '#B4C3E5', '#879BD1', '#5267BC', '#1830B0', '#116E84', '#0DA561', '#08D230', '#00FF00', '#B8FFB8')
    cmap = clr.ListedColormap(colors)

    x, y = np.meshgrid(Ydm.lon, Ydm.lat)
    norm = BoundaryNorm(levels, cmap.N, extend='both')
    fig = MakePlot((15, 15))
    fig.create_fig_instance(10, 18)
    for n, i in enumerate(train_yrs):
        fig.create_subplot_instance(1, 1, n)
        fig.create_axis_instance(0, 1, 0, 1, ccrs.PlateCarree())
        c = fig.ax.pcolormesh(x, y, Ydm['var'].sel(time=f'{i+1}-01-01').values/1000, cmap=cmap, norm=norm)
        fig.ax.set_title(i+1)
    fig.add_colorbar(c, levels, 'both', 'vertical')
    plt.savefig(f'results/anomaly_maps/{model_name}.png', dpi=300, bbox_inches='tight')
    
    return Ydm


X, Y = read_input_data()
test_yrs = np.arange(1851, 2023)
cmip6_names = get_cmip6_names()
for i in np.append(cmip6_names, ['ERA5']):
    preprocess_data(deepcopy(Y), test_yrs, i)


