#!/bin/bash

module purge
module load Python

source activate myenv

# Arrays of parameters
seq_len_arr=(65536)
latent_dims_arr=(768)
org_arr=("hg38")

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

             # Launch 5 commands, one for each chunk_idx
            for chunk_idx in {0..4}; do
                srun --time=10-00:00:00 \
                     -A "proj_1578" \
                     --job-name=${latent_dim}_${org}_${seq_len}_chunk${chunk_idx} \
                     --ntasks-per-node=1 \
                     --cpus-per-task=24 \
                     --nodes=1 \
                     python3 model_predict_omics.py --chunks_total 5 \
                                          --chunk_idx $chunk_idx \
                                          --num_nodes 1 \
                                          --checkpoint_load checkpoints/768_hg38_65536_epoch=1.ckpt \
                                          --cpu_count 1 \
                                          --loader_njobs 8 \
                                          --att_layer_num 12 \
                                          --latent_dims $latent_dim \
                                          --batch_size $batch_size \
                                          --omics_model_depth 12 \
                                          --token_model_depth 12 \
                                          --seq_len $seq_len \
                                          --precision bf16-mixed \
                                          --tokens_weight 4 \
                                          --model_name ${latent_dim}_${org}_${seq_len} \
                                          --org $org \
                     > output/pred_output_${chunk_idx}_${latent_dim}_${org}_${seq_len}.txt \
                     2> output/pred_error_output_${chunk_idx}_${latent_dim}_${org}_${seq_len}.txt &
            done
        done
    done
done
