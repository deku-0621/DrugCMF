#!/bin/sh

for seed in 42 3407 123 2023 777 888 999 1024 314 17 73
do
    echo "The seed is $seed"
    python main.py \
        --lr 0.0001 \
        --batch_size 64 \
        --seed $seed
done
