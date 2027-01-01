#!/bin/bash
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 01:00:00
#SBATCH -o %x-%j.log
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH=$PWD/Main/Fig02/code PYTHONDONTWRITEBYTECODE=1
date -Is
hostname
uname -sr
lscpu | grep -i 'model name' || true
echo "${SLURM_JOB_ID:-local} ${SLURM_JOB_PARTITION:-local} $*"
python -c 'import sys,numpy,scipy,qutip; print(sys.executable,sys.version,numpy.__version__,scipy.__version__,qutip.__version__)'
python -u "$@"
date -Is
