#!/bin/bash

# 激活虚拟环境（可选）
# source ~/envs/pytorch/bin/activate

# 设置默认参数
DATA_PATH="./data"
EPOCHS=10
BATCH_SIZE=64
LR=0.001
SAVE_PATH="./output/model.pt"
DEVICE="cuda"

# 运行 Python 程序
python main.py \
  --data_path $DATA_PATH \
  --epochs $EPOCHS \
  --batch_size $BATCH_SIZE \
  --lr $LR \
  --save_path $SAVE_PATH \
  --device $DEVICE