
# Prepare data

## Prepare dataset paths

mkdir .data
mkdir .data/cache
ln -s /fs/scratch/projects/rng_cr_aas_gpucluster_datasets/nuscenes .data/nuscenes_dataset

## Create cache

 PYTHONPATH=$PYTHONPATH:tools python tools/create_data_bevdet.py

