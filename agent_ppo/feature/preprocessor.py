#!/usr/bin/env python3
# -*- coding: UTF-8 -*-

import numpy as np
from collections import deque

MAP_SIZE = 128.0
MAX_FLASH_CD = 2000.0
MAX_BUFF_DURATION = 50.0

def _norm(v, v_max, v_min=0.0):
    v = float(np.clip(v, v_min, v_max))
    return (v - v_min) / (v_max - v_min) if (v_max - v_min) > 1e-6 else 0.0

def _ensure_list(data):
    if not data: return []
    if isinstance(data, list): return data
    if isinstance(data, dict):
        if "pos" in data or "hero_id" in data or "sub_type" in data or "monster_id" in data:
            return [data]
        return list(data.values())
    return [data]

class Preprocessor:
    def __init__(self):
        self.reset()

    def reset(self):
        self.step_no = 0
        self.max_step = 1000
        self.last_min_monster_dist_norm = 0.5
        self.last_treasure_count = 0 
        self.last_buff_time = 0
        
        # 【核心修改】记忆容量扩大到25步，用来铺设“烫脚岩浆”
        self.pos_history = deque(maxlen=25) 
        
        self.last_nearest_t_dist = MAP_SIZE * 1.41
        self.last_nearest_b_dist = MAP_SIZE * 1.41

    def feature_process(self, env_obs, last_action):
        observation = env_obs.get("observation", {})
        frame_state = observation.get("frame_state", {})
        env_info = observation.get("env_info", {})
        legal_act_raw = observation.get("legal_action", [])
        
        self.step_no = observation.get("step_no", 0)
        self.max_step = env_info.get("max_step", 1000)

        heroes_list = _ensure_list(frame_state.get("heroes"))
        hero = heroes_list[0] if heroes_list else {}
        hero_pos = hero.get("pos", {"x": 0, "z": 0})
        hx, hz = hero_pos.get("x", 0), hero_pos.get("z", 0)

        # ==========================================
        # 1. 向量特征 (6维)
        # ==========================================
        hero_x_norm = _norm(hx, MAP_SIZE)
        hero_z_norm = _norm(hz, MAP_SIZE)
        flash_cd_norm = _norm(hero.get("flash_cooldown", 0), MAX_FLASH_CD)
        buff_remain_norm = _norm(hero.get("buff_remaining_time", 0), MAX_BUFF_DURATION)
        step_norm = _norm(self.step_no, self.max_step)
        survival_ratio = step_norm
        
        vector_feat = np.array([
            hero_x_norm, hero_z_norm, flash_cd_norm, 
            buff_remain_norm, step_norm, survival_ratio
        ], dtype=np.float32)

        # ==========================================
        # 2. 视觉矩阵 (4, 21, 21) 与 雷达距离
        # ==========================================
        spatial_tensor = np.zeros((4, 21, 21), dtype=np.float32)
        nearest_t_dist = MAP_SIZE * 1.41
        nearest_b_dist = MAP_SIZE * 1.41
        
        map_info = observation.get("map_info", [])
        if map_info and len(map_info) == 21:
            spatial_tensor[0] = np.array(map_info, dtype=np.float32)
            
        organs_list = _ensure_list(frame_state.get("organs"))
        for organ in organs_list:
            if organ.get("status") == 1:
                ox = organ.get("pos", {}).get("x", 0)
                oz = organ.get("pos", {}).get("z", 0)
                gx = 10 + (ox - hx)
                gz = 10 + (oz - hz)
                dist = np.sqrt((hx - ox)**2 + (hz - oz)**2)
                
                if 0 <= gx < 21 and 0 <= gz < 21:
                    if organ.get("sub_type") == 1:
                        spatial_tensor[1, int(gx), int(gz)] = 1.0
                        nearest_t_dist = min(nearest_t_dist, dist)
                    elif organ.get("sub_type") == 2:
                        spatial_tensor[2, int(gx), int(gz)] = 1.0
                        nearest_b_dist = min(nearest_b_dist, dist)
                else:
                    if organ.get("sub_type") == 1:
                        nearest_t_dist = min(nearest_t_dist, dist)
                    elif organ.get("sub_type") == 2:
                        nearest_b_dist = min(nearest_b_dist, dist)
                        
        cur_min_dist = MAP_SIZE * 1.41
        monsters_list = _ensure_list(frame_state.get("monsters"))
        for m in monsters_list:
            mx, mz = m.get("pos", {}).get("x", 0), m.get("pos", {}).get("z", 0)
            if m.get("is_in_view", 0):
                gx, gz = np.clip(10+(mx-hx), 0, 20), np.clip(10+(mz-hz), 0, 20)
                spatial_tensor[3, int(gx), int(gz)] = 1.0
            dist = np.sqrt((hx - mx)**2 + (hz - mz)**2)
            cur_min_dist = min(cur_min_dist, dist)

        feature = np.concatenate([spatial_tensor.flatten(), vector_feat])

        # ==========================================
        # 3. 动作掩码
        # ==========================================
        legal_action = [1] * 16
        if isinstance(legal_act_raw, list) and len(legal_act_raw) >= 8:
            legal_action = [int(x) for x in legal_act_raw][:16]
            if len(legal_action) == 8:
                legal_action += [1] * 8
            if hero.get("flash_cooldown", 0) > 0:
                legal_action[8:16] = [0] * 8

        # ==========================================
        # 4. 奖励函数
        # ==========================================
        reward = 0.015  
        
        # 【核心猛药：踩雷烫脚惩罚！】
        # 检查当前坐标是否在过去25步内被踩过
        is_repeat = False
        for p in self.pos_history:
            if abs(hx - p[0]) < 0.1 and abs(hz - p[1]) < 0.1:
                is_repeat = True
                break
        
        if is_repeat:
            reward -= 0.15 # 走回头路或原地横跳，重罚！逼着去没去过的地方！
            
        # 记录当前坐标到历史中
        self.pos_history.append((hx, hz))

        # 【逃跑奖励】
        cur_min_dist_norm = _norm(cur_min_dist, MAP_SIZE * 1.41)
        reward += 0.1 * (cur_min_dist_norm - self.last_min_monster_dist_norm)
        self.last_min_monster_dist_norm = cur_min_dist_norm
        
        # 贴脸必死惩罚
        if cur_min_dist <= 2.0:
            reward -= 1.0

        # 【宝箱：巨额引诱】
        cur_treasure = hero.get("treasure_collected_count", 0)
        if cur_treasure > self.last_treasure_count:
            reward += 6.0  # 再加码！让它爱上吃宝箱
            self.last_treasure_count = cur_treasure
        else:
            # 怪物在5格以外时，引力加大
            if nearest_t_dist != MAP_SIZE * 1.41 and cur_min_dist > 5.0:
                if nearest_t_dist < self.last_nearest_t_dist:
                    reward += 0.05  

        # 【Buff：终极保命符】
        cur_buff_time = hero.get("buff_remaining_time", 0)
        if cur_buff_time > 0 and self.last_buff_time == 0:
            reward += 6.0  
        elif cur_buff_time == 0:
            if nearest_b_dist != MAP_SIZE * 1.41:
                if nearest_b_dist < self.last_nearest_b_dist:
                    reward += 0.06  

        self.last_buff_time = cur_buff_time
        self.last_nearest_t_dist = nearest_t_dist
        self.last_nearest_b_dist = nearest_b_dist

        return feature, legal_action, [reward]