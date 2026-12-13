#!/bin/bash


# Define the list of parameter sets

PARAMETERS=(

    "-d ./datasets/ --cuda --metric "mse" --seed 527 --lambda 0.003 --epochs 60 --save --data_type 3 --shift 8"

    "-d ./datasets/ --cuda --metric "mse" --seed 527 --lambda 0.002 --epochs 60 --save --data_type 3 --shift 8"

    "-d ./datasets/ --cuda --metric "mse" --seed 527 --lambda 0.001 --epochs 60 --save --data_type 3 --shift 8"

)


# Loop through the parameter sets and run the training script for each

for param_set in "${PARAMETERS[@]}"; do

    echo "Training with parameter set: $param_set"

    # Replace 'train_script.py' with the name of your training script

    CUDA_VISIBLE_DEVICES=1 python train.py $param_set

done


echo "All training jobs completed."
