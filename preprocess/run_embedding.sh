#!/bin/bash
#SBATCH -p bme_a10080g
#SBATCH -N 1
#SBATCH -n 10
#SBATCH -t 5-00:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=50G

python preprocess/get_embedding.py \
    --dataset bindingdb \
    --data_path datasets/bindingdb/processed_full.csv \
    --save_path embeddings/bindingdb \
    --device cuda:0 \
    --seed 42

python preprocess/get_embedding.py \
    --dataset biosnap \
    --data_path datasets/biosnap/processed_full.csv \
    --save_path embeddings/biosnap \
    --device cuda:0 \
    --seed 42

python preprocess/get_embedding.py \
    --dataset human \
    --data_path datasets/human/processed_full.csv \
    --save_path embeddings/human \
    --device cuda:0 \
    --seed 42
