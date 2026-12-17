#!/bin/bash
# Train and then measure every experiment.  Usage:  bash run_all.sh
# GPU 0: the four CIFAR-10 runs        GPU 1: the two AG News runs        (all run at the same time)
cd "$(dirname "$0")"
run () {   # run <gpu> <folder>
  CUDA_VISIBLE_DEVICES=$1 python -u train.py   -p runs/$2 >  runs/$2/log.txt 2>&1 && \
  CUDA_VISIBLE_DEVICES=$1 python -u measure.py -p runs/$2 >> runs/$2/log.txt 2>&1
  echo "finished $2"
}
run 0 vit_cifar10 &
run 0 vit_cifar10_wd0 &
run 0 vit_cifar10_mse &
run 0 cnn_cifar10 &
run 1 text_agnews &
run 1 text_agnews_wd0 &
wait
echo "ALL RUNS FINISHED"
