#!/bin/bash

#SBATCH --account=def-tahao
#SBATCH --mem=200G
#SBATCH --cpus-per-task=1
#SBATCH --ntasks=1

export TELNET_DATADIR=/home/enzopin/projects/def-tahao/enzopin/data
source /home/enzopin/projects/def-tahao/enzopin/envs/TelNet/bin/activate
cd ..
python -W ignore compare_versions.py -n 100 -v 1_era5-mc-ens 1_era5-mc-categ 1_era5-kl-ens 1_era5-kl-categ 18_models-mc-ens 18_models-mc-categ 18_models-kl-ens 18_models-kl-categ
