#!/bin/bash

####

# Define slurm job parameters

####

#SBATCH --job-name=FeatureExtractionJob
#SBATCH --cpus-per-task=4
#SBATCH --partition=student
#SBATCH --gpus=1
#SBATCH --time 7-0
#SBATCH --nodelist=node-gpu-01
#SBATCH --error=job.%J.%x.err
#SBATCH --output=job.%J.%x.out

/home/students/studpradh1/.conda/envs/VENV_V3/bin/python feature_extraction.py --nako_enabled --ukbb_enabled --save_flo --calc_strain --plot --features strain shape --totalsub 10