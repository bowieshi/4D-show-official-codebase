#!/bin/bash

set -e

workdir='.'
model_name='human3r'
ckpt_name='human3r'
# model_weights="${workdir}/src/${ckpt_name}.pth"
model_weights="/vast/projects/lingjie6/egocentric-video-model/boaoshi/baseline/Human3R/src/human3r_896L.pth"
datasets=('emdb1')
# '3dpw'
for data in "${datasets[@]}"; do
    output_dir="${workdir}/eval_results/global_human/${data}_${model_name}"
    echo "$output_dir"
    accelerate launch --num_processes 1 --main_process_port 29550 eval/global_human/launch.py \
        --weights "$model_weights" \
        --output_dir "$output_dir" \
        --eval_dataset "$data" \
        --size 512 \
        --reset_interval 100 \
        --use_ttt3r
        # --save
        # --vis
done


