#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --job-name=TODMACE_train
#SBATCH --output=train_%j.out
#SBATCH --nodes=2
#SBATCH --ntasks=20
#SBATCH --ntasks-per-node=10
#SBATCH --gpus-per-node=10
#SBATCH --cpus-per-task=8
#SBATCH --exclusive
#SBATCH --time=24:00:00

srun python todmace/cli/run_train.py \
    --name="TODMACE_Distributed" \
    --train_file="train2.xyz" \
    --valid_file="test2.xyz" \
    --energy_key="REP" \
    --energy_weight=1.0 \
    --E0s="{1:0.0, 6:0.0, 7:0.0, 8:0.0}" \
    --model="TODMACE" \
    --hidden_irreps="16x0e + 16x1o" \
    --r_max_intra=4.0 \
    --r_max_inter=6.0 \
    --interaction_type="REP" \
    --batch_size=32 \
    --valid_batch_size=32 \
    --max_num_epochs=100 \
    --swa \
    --ema \
    --loss="energy" \
    --error_table="EnergyRMSE" \
    --device="cuda" \
    --distributed \
    --seed=42