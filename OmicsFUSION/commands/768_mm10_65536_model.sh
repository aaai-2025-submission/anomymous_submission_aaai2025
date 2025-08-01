#!/bin/bash

module purge
module load Python

source activate myenv

# Arrays of parameters
seq_len_arr=(65536)
latent_dims_arr=(768)
org_arr=("mm10")

# Loop through each combination of parameters
for seq_len in "${seq_len_arr[@]}"; do
    for latent_dim in "${latent_dims_arr[@]}"; do
        for org in "${org_arr[@]}"; do

            # Determine batch size based on conditions

            if [[ "$latent_dim" == "768" ]]; then
                batch_size=1
            elif [[ "$latent_dim" == "512" ]]; then
                batch_size=16
            elif [[ "$latent_dim" == "384" ]]; then
                batch_size=368
            fi

            # Submit the job
            srun --time=10-00:00:00 \
                 -p "h100" \
                 -A "proj_1583"\
                 --job-name=${latent_dim}_${org}_${seq_len} \
                 --ntasks-per-node=2 \
                 --cpus-per-task=10 \
                 --gpus-per-node=2 \
                 --nodes=1 \
                 python3 model_train.py --num_nodes 1 \
                                     --checkpoint_load checkpoints/768_mm10_65536_epoch=1-v1.ckpt \
                                      --gpu_count 2 \
                                      --loader_njobs 10 \
                                      --project_name CharismaCluster \
                                      --att_layer_num 12 \
                                      --latent_dims $latent_dim \
                                      --batch_size $batch_size \
                                      --omics_model_depth 12 \
                                      --token_model_depth 12 \
                                      --seq_len $seq_len \
                                      --precision bf16-mixed \
                                      --tokens_weight 4 \
                                      --max_epoch 2 \
                                      --model_name ${latent_dim}_${org}_${seq_len} \
                                      --org $org > output/regular_output_${latent_dim}_${org}_${seq_len}.txt 2> output/error_output_${latent_dim}_${org}_${seq_len}.txt &
        done
    done
done
