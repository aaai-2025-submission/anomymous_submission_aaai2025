#!/bin/bash

# --- Static Parameters ---
# These were previously in loops but are now fixed.
SEQ_LEN=65536
LATENT_DIMS=768
ORG="hg38"
BATCH_SIZE=48 # Corresponds to LATENT_DIMS=768 in the original script

# --- SLURM & Python Script Configuration ---
# Function to print usage information
usage() {
    echo "Usage: $0 -t <type> [-n <nodes>] [-g <gpus_per_node>]"
    echo "  -t: Node type ('e', 'f', or 'h')."
    echo "  -n: Number of nodes. Required for type 'e'."
    echo "  -g: GPUs per node. Required for type 'e'."
    exit 1
}

# Default values for srun options
NODE_TYPE=""
NUM_NODES=""
GPUS_PER_NODE=""
SRUN_PARTITION=""

# Parse command-line options
while getopts ":t:n:g:" opt; do
  case ${opt} in
    t) NODE_TYPE="${OPTARG}";;
    n) NUM_NODES="${OPTARG}";;
    g) GPUS_PER_NODE="${OPTARG}";;
    \?) echo "Invalid option: -$OPTARG" >&2; usage;;
    :) echo "Option -$OPTARG requires an argument." >&2; usage;;
  esac
done

# --- Configure srun based on node type ---
if [[ "$NODE_TYPE" == "e" ]]; then
    if [[ -z "$NUM_NODES" || -z "$GPUS_PER_NODE" ]]; then
        echo "Error: For node type 'e', you must specify number of nodes (-n) and GPUs per node (-g)."
        usage
    fi
    SRUN_CONSTRAINT="type_e"
    SRUN_NODES=$NUM_NODES
    SRUN_GPUS_PER_NODE=$GPUS_PER_NODE
    SRUN_NTASKS_PER_NODE=$GPUS_PER_NODE # Assuming one task per GPU
    PYTHON_NODES=$NUM_NODES
    PYTHON_GPUS=$GPUS_PER_NODE

elif [[ "$NODE_TYPE" == "f" ]]; then
    SRUN_CONSTRAINT="type_f"
    SRUN_NODES=1
    SRUN_GPUS_PER_NODE=2
    SRUN_NTASKS_PER_NODE=2 # One task per GPU
    PYTHON_NODES=1
    PYTHON_GPUS=2
elif [[ "$NODE_TYPE" == "h" ]]; then
    SRUN_CONSTRAINT="type_f"
    SRUN_NODES=1
    SRUN_GPUS_PER_NODE=2
    SRUN_NTASKS_PER_NODE=2 # One task per GPU
    PYTHON_NODES=1
    PYTHON_GPUS=2
    SRUN_PARTITION="h100"
else
    echo "Error: Invalid or missing node type."
    usage
fi

# --- Environment Setup ---
module purge
module load Python
source activate myenv

# --- Job Submission ---
# Unique job name and log files
JOB_NAME="${LATENT_DIMS}_${ORG}_${SEQ_LEN}_${NODE_TYPE}"
OUTPUT_LOG="outputs/logs/regular_output_${JOB_NAME}.txt"
ERROR_LOG="outputs/logs/error_output_${JOB_NAME}.txt"

SRUN_PARTITION_ARG=""
if [[ -n "$SRUN_PARTITION" ]]; then
    SRUN_PARTITION_ARG="-p $SRUN_PARTITION"
fi

srun --time=10-00:00:00 \
     -A "proj_1583" \
     --job-name=${JOB_NAME} \
     $SRUN_PARTITION_ARG \
     --constraint="$SRUN_CONSTRAINT" \
     --nodes=$SRUN_NODES \
     --gpus-per-node=$SRUN_GPUS_PER_NODE \
     --ntasks-per-node=$SRUN_NTASKS_PER_NODE \
     --cpus-per-task=6 \
     python src/train_model/embedding_train.py \
        --tissues ALL Bld Bon Brs CDV Dig Epd Gon Kid Liv Lng Myo Neu Oth Pan Prs PSC Unc Utr\
        --num_nodes $PYTHON_NODES \
        --gpu_count $PYTHON_GPUS \
        --model_weights_path models/golden_model/768_hg38_65536.pth \
        --to_mask \
        --use_conv_next \
        --blacklist data/hg38/DNA/hg38-blacklist.v2.bed \
        --embedding_window 1024 \
        --emb_dims 128 \
        --loader_njobs 6 \
        --freeze_loaded_weights \
        --project_name CharismaClusterEmbedding \
        --att_layer_num 12 \
        --latent_dims $LATENT_DIMS \
        --batch_size $BATCH_SIZE \
        --seq_len $SEQ_LEN \
        --precision bf16-mixed \
        --max_epoch 2 \
        --train_size 10000000 \
        --test_size 1000000 \
        --val_size 1000000 \
        --model_name "${LATENT_DIMS}_${ORG}_${SEQ_LEN}" \
        --org $ORG > "$OUTPUT_LOG" 2> "$ERROR_LOG" &
