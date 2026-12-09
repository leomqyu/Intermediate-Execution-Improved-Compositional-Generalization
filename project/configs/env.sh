# Shared environment for this project. Source before running anything.
export HF_HOME=${HF_HOME:-"$HOME/.cache/huggingface"}
export HF_HUB_CACHE=$HF_HOME/hub
export HF_XET_CACHE=$HF_HOME/xet
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_NO_ADVISORY_WARNINGS=1
export WANDB_DISABLED=true
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
