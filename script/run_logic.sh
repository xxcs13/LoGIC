#!/bin/bash
# One evaluation run of logic_rag for one (host, benchmark) pair.
# Edit the settings block below, then: bash script/run_logic.sh
# Runs take hours, so launch inside tmux.
set -e

# --- environment ------------------------------------------------------------------------------
# Override CONDA_ENV to run in a differently named environment.
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-pe}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
cd "$(dirname "$(readlink -f "$0")")/.."

# --- host: uncomment one --------------------------------------------------------------------
MODEL=qwenvl25_7b
# MODEL=qwenvl2_7b
# MODEL=llava_video

# --- benchmark: the task and its data root move together; uncomment one -----------------------
TASK=videomme ; DATA_PATH=./data/VideoMME
# TASK=mlvu   ; DATA_PATH=./data/MLVU/MLVU
# TASK=lvb    ; DATA_PATH=./data/LongVideoBench

# --- where checkpoints, predictions and the accuracy summary are written ----------------------
EXP_DIR=eval/exp/my_run

# --- method flags -----------------------------------------------------------------------------
# --logic turns on the deployed stack for $TASK. An empty string gives the uniform-frame
# baseline; individual module flags compose with either and are how the ablations are run.
FLAGS="--logic"

mkdir -p "$EXP_DIR" graphs logs

# --- single GPU -------------------------------------------------------------------------------
stdbuf -oL -eL torchrun --standalone --nnodes=1 --nproc_per_node=1 -m logic_rag \
    --model_name "$MODEL" --task "$TASK" --data_path "$DATA_PATH" \
    --output_path "$EXP_DIR" --fps 1.0 --checkpoint_every 10 $FLAGS \
    2>&1 | tee -a "$EXP_DIR/run.log"

# --- multiple GPUs, one rank per GPU, results merged at the end --------------------------------
# Uncomment the block below, set --nproc_per_node to the GPU count, and comment out the
# single-GPU block above.
# stdbuf -oL -eL torchrun --standalone --nnodes=1 --nproc_per_node=4 -m logic_rag \
#     --model_name "$MODEL" --task "$TASK" --data_path "$DATA_PATH" \
#     --output_path "$EXP_DIR" --fps 1.0 --checkpoint_every 10 $FLAGS \
#     2>&1 | tee -a "$EXP_DIR/run.log"
