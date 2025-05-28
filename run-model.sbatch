#!/bin/bash

####

# Define slurm job parameters

####

#SBATCH --job-name=MOPNetFlowTest
#SBATCH --cpus-per-task=4
#SBATCH --partition=student
#SBATCH --gpus=1
#SBATCH --time 7-0
#SBATCH --nodelist=node-gpu-01
#SBATCH --error=job.%J.%x.err
#SBATCH --output=job.%J.%x.out


module load cuda/11.8

/home/students/studpradh1/.conda/envs/VENV_V3/bin/python scripts/predict_flow_new.py