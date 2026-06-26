#!/usr/bin/env python3
# -*- coding: UTF-8 -*-

class Config:
    # 空间特征（视觉图）: 4通道 x 21 x 21
    SPATIAL_CHANNELS = 4
    MAP_SIZE = 21
    SPATIAL_LEN = SPATIAL_CHANNELS * MAP_SIZE * MAP_SIZE  # 1764

    # 全局向量特征: 英雄坐标(2), 冷却(1), buff时间(1), 进度(2) = 6维
    VECTOR_LEN = 6 

    # 摊平后的总输入维度
    DIM_OF_OBSERVATION = SPATIAL_LEN + VECTOR_LEN

    # 动作空间扩展至 16 (8个移动 + 8个闪现)
    ACTION_NUM = 16
    VALUE_NUM = 1

    # PPO 超参数
    GAMMA = 0.99
    LAMDA = 0.95
    INIT_LEARNING_RATE_START = 0.0003
    BETA_START = 0.001
    CLIP_PARAM = 0.2
    VF_COEF = 1.0
    GRAD_CLIP_RANGE = 0.5