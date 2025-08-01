#!/bin/bash

module purge
module load Python
cd ..
source activate myenv

# Arrays of parameters
seq_len_arr=(65536)
latent_dims_arr=(384)
org_arr=("mm10")

# Loop through each combination of parameters
for seq_len in "${seq_len_arr[@]}"; do
    for latent_dim in "${latent_dims_arr[@]}"; do
        for org in "${org_arr[@]}"; do

            # Determine batch size based on conditions

            if [[ "$latent_dim" == "768" ]]; then
                batch_size=56
            elif [[ "$latent_dim" == "512" ]]; then
                batch_size=72
            elif [[ "$latent_dim" == "384" ]]; then
                batch_size=2
            fi

            # Submit the job
            srun --time=10-00:00:00 \
                 --job-name=${latent_dim}_${org}_${seq_len} \
                 --ntasks-per-node=8 \
                 --cpus-per-task=10 \
                 --gpus-per-node=8 \
                 --nodes=1 -A "proj_1578"\
                 --constraint="type_e" \
                 python3 full_model_train.py --num_nodes 1 --full_token_model_depth 3 --full_omics_model_depth 3\
                                      --checkpoint_load checkpoints/384_mm10_65536_epoch=0-v1.ckpt\
                                      --gpu_count 8 \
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
                                      --model_name full_${latent_dim}_${org}_${seq_len} \
                                      --org $org > output/regular_output_full_${latent_dim}_${org}_${seq_len}.txt 2> output/error_output_full_${latent_dim}_${org}_${seq_len}.txt &
        done
    done
done

