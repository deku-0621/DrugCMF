#!/bin/bash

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
