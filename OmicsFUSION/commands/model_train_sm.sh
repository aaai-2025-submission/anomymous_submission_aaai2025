#!/bin/bash

module purge
module load Python

source activate myenv

# Arrays of parameters
seq_len_arr=(8192)
latent_dims_arr=(128 256)
org_arr=("mm10" "hg38")

# Loop through each combination of parameters
for seq_len in "${seq_len_arr[@]}"; do
    for latent_dim in "${latent_dims_arr[@]}"; do
        for org in "${org_arr[@]}"; do

            # Determine batch size based on conditions
            batch_size=4
            if [[ "$seq_len" == "65536" ]]; then
                batch_size=$((batch_size / 2))
            fi

            if [[ "$latent_dim" == "256" ]]; then
                batch_size=$((batch_size * 1))
            elif [[ "$latent_dim" == "128" ]]; then
                batch_size=$((batch_size * 2))
            fi

            # Submit the job
            srun --time=20-00:00:00 \
                 --job-name=${latent_dim}_${org}_${seq_len} \
                 --ntasks-per-node=1 \
                 --cpus-per-task=6 \
                 --gpus-per-node=1 \
                 --nodes=8 \
                 python3 model_train.py --num_nodes 8 \
                                      --sentence_weight 0.01 \
                                      --gpu_count 1 \
                                      --loader_njobs 6 \
                                      --project_name CharismaCluster \
                                      --att_layer_num 10 \
                                      --latent_dims $latent_dim \
                                      --batch_size $batch_size \
                                      --omics_model_depth 12 \
                                      --token_model_depth 12 \
                                      --seq_len $seq_len \
                                      --org $org > output/regular_output_${latent_dim}_${org}_${seq_len}.txt 2> output/error_output_${latent_dim}_${org}_${seq_len}.txt &
        done
    done
done
