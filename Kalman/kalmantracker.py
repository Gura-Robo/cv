import cv2
import numpy as np
import time
from typing import Optional, Tuple, Dict, List
from filterpy.kalman import KalmanFilter
from filterpy.common import Q_discrete_white_noise
import matplotlib.pyplot as plt
from collections import deque


class MultiDimensionalKalmanTracker:
    """
    多维卡尔曼滤波器，追踪绿色目标的完整状态
    
    状态向量 (12维):
    [x, y, width, height, vx, vy, vw, vh, ax, ay, aw, ah]
    
    其中:
    - x, y: 中心点坐标
    - width, height: 目标尺寸
    - vx, vy, vw, vh: 位置和尺寸的速度
    - ax, ay, aw, ah: 位置和尺寸的加速度
    """
    
    def __init__(self, dt: float = 0.033):
        """
        初始化多维卡尔曼滤波器
        
        Args:
            dt: 时间步长（秒），默认30fps
        """
        self.dt = dt
        
        # 创建12维状态空间的卡尔曼滤波器
        # 状态: [x, y, w, h, vx, vy, vw, vh, ax, ay, aw, ah]
        self.kf = KalmanFilter(dim_x=12, dim_z=4)
        
        # 参数配置
        self.config = {
            'measurement_noise': {
                'position': 5.0,      # 位置测量噪声
                'size': 3.0,          # 尺寸测量噪声
            },
            'process_noise': {
                'position': 1.0,      # 位置过程噪声
                'velocity': 5.0,      # 速度过程噪声
                'acceleration': 10.0, # 加速度过程噪声
                'size': 0.5,          # 尺寸过程噪声
                'size_velocity': 2.0, # 尺寸速度过程噪声
                'size_acceleration': 5.0, # 尺寸加速度过程噪声
            },
            'confidence_threshold': 0.2,
            'association_threshold': 50.0,  # 数据关联阈值
            'occlusion_threshold': 100.0,   # 遮挡判断阈值
        }
        
        # 初始化状态转移矩阵F (12x12)
        self._setup_state_transition_matrix()
        
        # 初始化观测矩阵H (4x12) - 只能观测位置和尺寸
        self._setup_observation_matrix()
        
        # 初始化噪声矩阵
        self._setup_noise_matrices()
        
        # 初始化状态协方差矩阵
        self._setup_initial_covariance()
        
        # 跟踪状态和历史
        self.is_initialized = False
        self.last_update_time = None
        self.confidence = 0.0
        self.lost_frames = 0
        self.max_lost_frames = 30  # 增加到30帧，约1秒
        self.occlusion_mode = False  # 遮挡模式标记
        
        # 历史数据存储（用于可视化和分析）
        self.history = {
            'time': deque(maxlen=100),
            'x': deque(maxlen=100),
            'y': deque(maxlen=100),
            'width': deque(maxlen=100),
            'height': deque(maxlen=100),
            'vx': deque(maxlen=100),
            'vy': deque(maxlen=100),
            'vw': deque(maxlen=100),
            'vh': deque(maxlen=100),
            'ax': deque(maxlen=100),
            'ay': deque(maxlen=100),
            'aw': deque(maxlen=100),
            'ah': deque(maxlen=100),
            'confidence': deque(maxlen=100),
            'measurement_x': deque(maxlen=100),
            'measurement_y': deque(maxlen=100),
            'measurement_w': deque(maxlen=100),
            'measurement_h': deque(maxlen=100),
            'mode': deque(maxlen=100),  # 'tracking'/'predicting'/'occluded'
        }
        
        print("多维卡尔曼滤波器初始化完成")
        print("状态维度: 12 (x,y,w,h,vx,vy,vw,vh,ax,ay,aw,ah)")
        print("观测维度: 4 (x,y,w,h)")
    
    def _setup_state_transition_matrix(self):
        """设置状态转移矩阵F - 匀加速度运动模型"""
        dt = self.dt
        dt2 = dt * dt / 2
        
        # 12x12 状态转移矩阵
        # [x, y, w, h, vx, vy, vw, vh, ax, ay, aw, ah]
        self.kf.F = np.array([
            # x    y    w    h   vx   vy   vw   vh   ax   ay   aw   ah
            [1,   0,   0,   0,  dt,   0,   0,   0,  dt2,  0,   0,   0 ],  # x  = x + vx*dt + ax*dt²/2
            [0,   1,   0,   0,   0,  dt,   0,   0,   0,  dt2,  0,   0 ],  # y  = y + vy*dt + ay*dt²/2
            [0,   0,   1,   0,   0,   0,  dt,   0,   0,   0,  dt2,  0 ],  # w  = w + vw*dt + aw*dt²/2
            [0,   0,   0,   1,   0,   0,   0,  dt,   0,   0,   0,  dt2],  # h  = h + vh*dt + ah*dt²/2
            [0,   0,   0,   0,   1,   0,   0,   0,  dt,   0,   0,   0 ],  # vx = vx + ax*dt
            [0,   0,   0,   0,   0,   1,   0,   0,   0,  dt,   0,   0 ],  # vy = vy + ay*dt
            [0,   0,   0,   0,   0,   0,   1,   0,   0,   0,  dt,   0 ],  # vw = vw + aw*dt
            [0,   0,   0,   0,   0,   0,   0,   1,   0,   0,   0,  dt ],  # vh = vh + ah*dt
            [0,   0,   0,   0,   0,   0,   0,   0,   1,   0,   0,   0 ],  # ax = ax
            [0,   0,   0,   0,   0,   0,   0,   0,   0,   1,   0,   0 ],  # ay = ay
            [0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   1,   0 ],  # aw = aw
            [0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   1 ],  # ah = ah
        ], dtype=np.float64)
    
    def _setup_observation_matrix(self):
        """设置观测矩阵H - 只能观测位置和尺寸"""
        # 4x12 观测矩阵 - 观测 [x, y, width, height]
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # 观测 x
            [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # 观测 y
            [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # 观测 width
            [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],  # 观测 height
        ], dtype=np.float64)
    
    def _setup_noise_matrices(self):
        """设置噪声矩阵"""
        # 测量噪声协方差矩阵 R (4x4)
        pos_noise = self.config['measurement_noise']['position']
        size_noise = self.config['measurement_noise']['size']
        
        self.kf.R = np.diag([
            pos_noise**2,   # x 测量噪声
            pos_noise**2,   # y 测量噪声
            size_noise**2,  # width 测量噪声
            size_noise**2,  # height 测量噪声
        ])
        
        # 过程噪声协方差矩阵 Q (12x12)
        self._update_process_noise()
    
    def _update_process_noise(self):
        """更新过程噪声矩阵"""
        dt = self.dt
        dt2 = dt * dt
        dt3 = dt2 * dt / 3
        dt4 = dt2 * dt2 / 4
        
        # 获取噪声参数
        pos_noise = self.config['process_noise']['position']
        vel_noise = self.config['process_noise']['velocity']
        acc_noise = self.config['process_noise']['acceleration']
        size_noise = self.config['process_noise']['size']
        size_vel_noise = self.config['process_noise']['size_velocity']
        size_acc_noise = self.config['process_noise']['size_acceleration']
        
        # 构建分块过程噪声矩阵
        # 位置-速度-加速度耦合噪声 (x维度)
        Q_pos_x = np.array([
            [dt4/4 * pos_noise**2, dt3/2 * pos_noise**2, dt2/2 * pos_noise**2],
            [dt3/2 * pos_noise**2, dt2 * vel_noise**2,   dt * vel_noise**2],
            [dt2/2 * pos_noise**2, dt * vel_noise**2,    acc_noise**2]
        ])
        
        # 位置-速度-加速度耦合噪声 (y维度)
        Q_pos_y = Q_pos_x.copy()
        
        # 尺寸-速度-加速度耦合噪声 (width维度)
        Q_size_w = np.array([
            [dt4/4 * size_noise**2, dt3/2 * size_noise**2, dt2/2 * size_noise**2],
            [dt3/2 * size_noise**2, dt2 * size_vel_noise**2, dt * size_vel_noise**2],
            [dt2/2 * size_noise**2, dt * size_vel_noise**2, size_acc_noise**2]
        ])
        
        # 尺寸-速度-加速度耦合噪声 (height维度)
        Q_size_h = Q_size_w.copy()
        
        # 组装完整的12x12过程噪声矩阵
        self.kf.Q = np.zeros((12, 12))
        
        # x, vx, ax (索引 0, 4, 8)
        indices_x = [0, 4, 8]
        for i, idx_i in enumerate(indices_x):
            for j, idx_j in enumerate(indices_x):
                self.kf.Q[idx_i, idx_j] = Q_pos_x[i, j]
        
        # y, vy, ay (索引 1, 5, 9)
        indices_y = [1, 5, 9]
        for i, idx_i in enumerate(indices_y):
            for j, idx_j in enumerate(indices_y):
                self.kf.Q[idx_i, idx_j] = Q_pos_y[i, j]
        
        # w, vw, aw (索引 2, 6, 10)
        indices_w = [2, 6, 10]
        for i, idx_i in enumerate(indices_w):
            for j, idx_j in enumerate(indices_w):
                self.kf.Q[idx_i, idx_j] = Q_size_w[i, j]
        
        # h, vh, ah (索引 3, 7, 11)
        indices_h = [3, 7, 11]
        for i, idx_i in enumerate(indices_h):
            for j, idx_j in enumerate(indices_h):
                self.kf.Q[idx_i, idx_j] = Q_size_h[i, j]
    
    def _setup_initial_covariance(self):
        """设置初始状态协方差矩阵"""
        # 初始不确定性较大
        self.kf.P = np.eye(12) * 100
        
        # 对速度和加速度的初始不确定性设置更大的值
        self.kf.P[4:8, 4:8] *= 10   # 速度不确定性
        self.kf.P[8:12, 8:12] *= 50 # 加速度不确定性
    
    def initialize(self, x: float, y: float, width: float, height: float):
        """
        初始化滤波器状态
        
        Args:
            x, y: 中心点坐标
            width, height: 目标尺寸
        """
        # 初始状态: [x, y, w, h, vx, vy, vw, vh, ax, ay, aw, ah]
        self.kf.x = np.array([
            x, y, width, height,     # 位置和尺寸
            0, 0, 0, 0,              # 初始速度为0
            0, 0, 0, 0               # 初始加速度为0
        ], dtype=np.float64)
        
        self.is_initialized = True
        self.last_update_time = time.time()
        self.lost_frames = 0
        self.confidence = 1.0
        self.occlusion_mode = False
        
        # 记录初始状态
        self._record_state(x, y, width, height, mode='initialized')
        
        print(f"多维卡尔曼滤波器初始化:")
        print(f"  位置: ({x:.1f}, {y:.1f})")
        print(f"  尺寸: {width:.1f} x {height:.1f}")
    
    def predict(self) -> Dict[str, float]:
        """
        预测下一时刻的状态
        
        Returns:
            预测状态字典
        """
        if not self.is_initialized:
            return self._empty_state()
        
        # 更新时间步长
        current_time = time.time()
        if self.last_update_time is not None:
            actual_dt = current_time - self.last_update_time
            if 0.001 < actual_dt < 1.0:  # 合理的时间间隔
                self._update_transition_matrix(actual_dt)
        
        # 执行预测
        self.kf.predict()
        
        # 计算置信度（基于位置不确定性和丢失帧数）
        position_uncertainty = np.trace(self.kf.P[:2, :2])
        time_decay = max(0, 1 - self.lost_frames / self.max_lost_frames)
        uncertainty_factor = max(0, 1 - position_uncertainty / 10000)
        self.confidence = time_decay * uncertainty_factor
        
        return self._get_current_state()
    
    def calculate_distance(self, measurement: Tuple[float, float, float, float]) -> float:
        """
        计算测量值与预测值的距离
        
        Args:
            measurement: (x, y, width, height)
            
        Returns:
            马氏距离
        """
        if not self.is_initialized:
            return float('inf')
        
        # 获取当前预测状态
        pred_state = self._get_current_state()
        predicted_measurement = np.array([
            pred_state['x'], pred_state['y'], 
            pred_state['width'], pred_state['height']
        ])
        
        measured = np.array(measurement)
        diff = measured - predicted_measurement
        
        # 计算马氏距离
        try:
            # S = H * P * H^T + R (创新协方差矩阵)
            S = self.kf.H @ self.kf.P @ self.kf.H.T + self.kf.R
            # 计算马氏距离
            mahalanobis_dist = np.sqrt(diff.T @ np.linalg.inv(S) @ diff)
            return float(mahalanobis_dist)
        except:
            # 如果协方差矩阵不可逆，使用欧氏距离
            return float(np.linalg.norm(diff[:2]))  # 只考虑位置差异
    
    def should_associate(self, measurement: Tuple[float, float, float, float]) -> bool:
        """
        判断测量值是否应该与当前跟踪关联
        
        Args:
            measurement: (x, y, width, height)
            
        Returns:
            是否应该关联
        """
        if not self.is_initialized:
            return True  # 如果没有初始化，接受任何测量
        
        distance = self.calculate_distance(measurement)
        
        # 如果距离小于阈值，认为是同一目标
        if distance < self.config['association_threshold']:
            return True
        
        # 如果距离很大，可能是遮挡后重新出现或新目标
        if distance > self.config['occlusion_threshold']:
            # 如果已经丢失很多帧，可能是重新出现
            if self.lost_frames > 10:
                print(f"目标可能重新出现，距离: {distance:.1f}")
                return True
            else:
                print(f"拒绝关联，距离过大: {distance:.1f}")
                return False
        
        # 中等距离，根据置信度决定
        confidence_threshold = 0.3 + (distance / self.config['occlusion_threshold']) * 0.4
        return self.confidence > confidence_threshold
    
    def update(self, x: float, y: float, width: float, height: float):
        """
        用观测值更新滤波器
        
        Args:
            x, y: 观测到的中心点坐标
            width, height: 观测到的目标尺寸
        """
        measurement = (x, y, width, height)
        
        if not self.is_initialized:
            self.initialize(x, y, width, height)
            return
        
        # 执行预测步骤
        self.predict()
        
        # 检查数据关联
        if not self.should_associate(measurement):
            # 不关联，只进行预测
            self.update_no_measurement()
            return
        
        # 构建测量向量
        measurement_vector = np.array([x, y, width, height], dtype=np.float64)
        
        # 执行更新步骤
        self.kf.update(measurement_vector)
        
        # 更新状态
        self.last_update_time = time.time()
        self.lost_frames = 0
        self.occlusion_mode = False
        
        # 记录状态和测量
        self._record_state(x, y, width, height, is_measurement=True, mode='tracking')
        
        # 输出调试信息
        state = self._get_current_state()
        distance = self.calculate_distance(measurement)
        print(f"卡尔曼更新 (距离: {distance:.1f}):")
        print(f"  观测: ({x:.1f}, {y:.1f}) {width:.1f}x{height:.1f}")
        print(f"  估计: ({state['x']:.1f}, {state['y']:.1f}) {state['width']:.1f}x{state['height']:.1f}")
        print(f"  速度: ({state['vx']:+.1f}, {state['vy']:+.1f})")
        print(f"  置信度: {self.confidence:.3f}")
    
    def update_no_measurement(self):
        """没有观测值时只进行预测"""
        if not self.is_initialized:
            return
        
        # 只进行预测，不更新
        state_before = self._get_current_state()
        self.predict()
        self.lost_frames += 1
        
        # 判断是否进入遮挡模式
        if self.lost_frames > 3:
            self.occlusion_mode = True
        
        # 记录预测状态
        state = self._get_current_state()
        mode = 'occluded' if self.occlusion_mode else 'predicting'
        self._record_state(state['x'], state['y'], state['width'], state['height'], 
                          is_measurement=False, mode=mode)
        
        if self.lost_frames % 10 == 0:  # 每10帧输出一次
            print(f"预测模式 - 丢失 {self.lost_frames} 帧:")
            print(f"  预测位置: ({state['x']:.1f}, {state['y']:.1f})")
            print(f"  预测速度: ({state['vx']:+.1f}, {state['vy']:+.1f})")
            print(f"  置信度: {self.confidence:.3f}")
            
        if self.lost_frames > self.max_lost_frames:
            if self.confidence < 0.05:
                print("置信度过低，建议重置滤波器")
    
    def _update_transition_matrix(self, dt: float):
        """根据实际时间间隔更新状态转移矩阵"""
        if abs(dt - self.dt) > 0.001:  # 时间间隔变化超过1ms才更新
            self.dt = dt
            self._setup_state_transition_matrix()
            self._update_process_noise()
    
    def _get_current_state(self) -> Dict[str, float]:
        """获取当前状态"""
        if not self.is_initialized:
            return self._empty_state()
        
        return {
            'x': float(self.kf.x[0]),
            'y': float(self.kf.x[1]),
            'width': float(max(1, self.kf.x[2])),  # 确保尺寸为正
            'height': float(max(1, self.kf.x[3])),
            'vx': float(self.kf.x[4]),
            'vy': float(self.kf.x[5]),
            'vw': float(self.kf.x[6]),
            'vh': float(self.kf.x[7]),
            'ax': float(self.kf.x[8]),
            'ay': float(self.kf.x[9]),
            'aw': float(self.kf.x[10]),
            'ah': float(self.kf.x[11]),
            'confidence': self.confidence,
            'lost_frames': self.lost_frames,
            'occlusion_mode': self.occlusion_mode
        }
    
    def _empty_state(self) -> Dict[str, float]:
        """返回空状态"""
        return {
            'x': 0.0, 'y': 0.0, 'width': 0.0, 'height': 0.0,
            'vx': 0.0, 'vy': 0.0, 'vw': 0.0, 'vh': 0.0,
            'ax': 0.0, 'ay': 0.0, 'aw': 0.0, 'ah': 0.0,
            'confidence': 0.0, 'lost_frames': 0, 'occlusion_mode': False
        }
    
    def get_predicted_state(self, steps_ahead: int = 1) -> Dict[str, float]:
        """
        获取未来几步的预测状态
        
        Args:
            steps_ahead: 预测步数
            
        Returns:
            预测状态字典
        """
        if not self.is_initialized:
            return self._empty_state()
        
        dt = self.dt * steps_ahead
        dt2 = dt * dt / 2
        
        # 基于当前状态和运动模型预测
        current = self._get_current_state()
        
        predicted = {
            'x': current['x'] + current['vx'] * dt + current['ax'] * dt2,
            'y': current['y'] + current['vy'] * dt + current['ay'] * dt2,
            'width': max(1, current['width'] + current['vw'] * dt + current['aw'] * dt2),
            'height': max(1, current['height'] + current['vh'] * dt + current['ah'] * dt2),
            'vx': current['vx'] + current['ax'] * dt,
            'vy': current['vy'] + current['ay'] * dt,
            'vw': current['vw'] + current['aw'] * dt,
            'vh': current['vh'] + current['ah'] * dt,
            'ax': current['ax'],
            'ay': current['ay'],
            'aw': current['aw'],
            'ah': current['ah'],
            'confidence': max(0, current['confidence'] - 0.1 * steps_ahead),
            'lost_frames': current['lost_frames'],
            'occlusion_mode': current['occlusion_mode']
        }
        
        return predicted
    
    def _record_state(self, x: float, y: float, width: float, height: float, 
                     is_measurement: bool = False, mode: str = 'unknown'):
        """记录状态历史"""
        current_time = time.time()
        state = self._get_current_state()
        
        self.history['time'].append(current_time)
        self.history['x'].append(state['x'])
        self.history['y'].append(state['y'])
        self.history['width'].append(state['width'])
        self.history['height'].append(state['height'])
        self.history['vx'].append(state['vx'])
        self.history['vy'].append(state['vy'])
        self.history['vw'].append(state['vw'])
        self.history['vh'].append(state['vh'])
        self.history['ax'].append(state['ax'])
        self.history['ay'].append(state['ay'])
        self.history['aw'].append(state['aw'])
        self.history['ah'].append(state['ah'])
        self.history['confidence'].append(state['confidence'])
        self.history['mode'].append(mode)
        
        if is_measurement:
            self.history['measurement_x'].append(x)
            self.history['measurement_y'].append(y)
            self.history['measurement_w'].append(width)
            self.history['measurement_h'].append(height)
        else:
            # 没有测量时用None填充
            self.history['measurement_x'].append(None)
            self.history['measurement_y'].append(None)
            self.history['measurement_w'].append(None)
            self.history['measurement_h'].append(None)
    
    def tune_parameters(self, **kwargs):
        """
        调整滤波器参数
        """
        updated = False
        
        if 'measurement_position_noise' in kwargs:
            self.config['measurement_noise']['position'] = kwargs['measurement_position_noise']
            updated = True
        
        if 'measurement_size_noise' in kwargs:
            self.config['measurement_noise']['size'] = kwargs['measurement_size_noise']
            updated = True
        
        if 'process_position_noise' in kwargs:
            self.config['process_noise']['position'] = kwargs['process_position_noise']
            updated = True
        
        if 'process_velocity_noise' in kwargs:
            self.config['process_noise']['velocity'] = kwargs['process_velocity_noise']
            updated = True
        
        if 'process_acceleration_noise' in kwargs:
            self.config['process_noise']['acceleration'] = kwargs['process_acceleration_noise']
            updated = True
        
        if 'association_threshold' in kwargs:
            self.config['association_threshold'] = kwargs['association_threshold']
            updated = True
        
        if 'occlusion_threshold' in kwargs:
            self.config['occlusion_threshold'] = kwargs['occlusion_threshold']
            updated = True
        
        if updated:
            self._setup_noise_matrices()
            print(f"参数已更新: {kwargs}")
    
    def get_covariance_info(self) -> Dict[str, float]:
        """获取协方差信息"""
        if not self.is_initialized:
            return {}
        
        return {
            'position_uncertainty': np.trace(self.kf.P[:2, :2]),
            'size_uncertainty': np.trace(self.kf.P[2:4, 2:4]),
            'velocity_uncertainty': np.trace(self.kf.P[4:8, 4:8]),
            'acceleration_uncertainty': np.trace(self.kf.P[8:12, 8:12]),
            'total_uncertainty': np.trace(self.kf.P)
        }
    
    def reset(self):
        """重置滤波器"""
        self.is_initialized = False
        self.last_update_time = None
        self.confidence = 0.0
        self.lost_frames = 0
        self.occlusion_mode = False
        
        # 清空历史记录
        for key in self.history:
            self.history[key].clear()
        
        print("多维卡尔曼滤波器已重置")


class GreenObjectDetector:
    """绿色物体检测器"""
    
    def __init__(self):
        # HSV颜色范围
        self.lower_green = np.array([35, 40, 40])
        self.upper_green = np.array([85, 255, 255])
        
        # 形态学核
        self.kernel = np.ones((5, 5), np.uint8)
        
        # 最小轮廓面积
        self.min_area = 500
    
    def detect(self, frame: np.ndarray) -> List[Tuple[float, float, float, float]]:
        """
        检测绿色目标，返回所有检测到的目标
        
        Args:
            frame: 输入图像
            
        Returns:
            List of (center_x, center_y, width, height)
        """
        # 转换颜色空间
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # 创建掩膜
        mask = cv2.inRange(hsv, self.lower_green, self.upper_green)
        
        # 形态学操作
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        
        # 查找轮廓
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detections = []
        for contour in contours:
            if cv2.contourArea(contour) >= self.min_area:
                # 计算边界矩形
                x, y, w, h = cv2.boundingRect(contour)
                center_x = x + w / 2
                center_y = y + h / 2
                detections.append((center_x, center_y, float(w), float(h)))
        
        # 按面积排序，返回最大的几个
        detections.sort(key=lambda d: d[2] * d[3], reverse=True)
        return detections[:3]  # 最多返回3个检测


class KalmanGreenTracker:
    """
    基于多维卡尔曼滤波的绿色目标追踪器
    """
    
    def __init__(self, camera_index: int = 0):
        self.camera_index = camera_index
        self.cap = None
        
        # 初始化组件
        self.detector = GreenObjectDetector()
        self.kalman = MultiDimensionalKalmanTracker(dt=0.033)  # 30fps
        
        # 显示参数
        self.show_trails = True
        self.show_predictions = True
        self.prediction_steps = 10  # 增加预测步数
        self.show_all_detections = True
        
        # 历史轨迹
        self.trail_points = deque(maxlen=100)  # 增加轨迹长度
        self.prediction_points = deque(maxlen=20)
        
        print("多维卡尔曼绿色目标追踪器初始化完成")
        print("新功能: 智能数据关联，遮挡处理，预测跟踪")
    
    def initialize_camera(self) -> bool:
        """初始化摄像头"""
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            print(f"无法打开摄像头 {self.camera_index}")
            return False
        
        # 设置摄像头参数
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("摄像头初始化成功")
        return True
    
    def draw_state_info(self, frame: np.ndarray, state: Dict[str, float]):
        """在画面上绘制状态信息"""
        if state['confidence'] == 0:
            return
        
        x, y = int(state['x']), int(state['y'])
        w, h = int(state['width']), int(state['height'])
        
        # 根据模式选择颜色
        if state['occlusion_mode']:
            color = (0, 0, 255)  # 红色 - 遮挡模式
            thickness = 3
        elif self.kalman.lost_frames == 0:
            color = (0, 255, 255)  # 黄色 - 正常跟踪
            thickness = 2
        else:
            color = (0, 165, 255)  # 橙色 - 预测模式
            thickness = 2
        
        # 绘制边界矩形
        cv2.rectangle(frame, (x - w//2, y - h//2), (x + w//2, y + h//2), color, thickness)
        
        # 绘制中心点
        cv2.circle(frame, (x, y), 5, color, -1)
        
        # 绘制速度向量
        vel_scale = 3
        vel_end_x = int(x + state['vx'] * vel_scale)
        vel_end_y = int(y + state['vy'] * vel_scale)
        if abs(state['vx']) > 1 or abs(state['vy']) > 1:
            cv2.arrowedLine(frame, (x, y), (vel_end_x, vel_end_y), (255, 0, 0), 2)
        
        # 绘制加速度向量
        acc_scale = 5
        acc_end_x = int(x + state['ax'] * acc_scale)
        acc_end_y = int(y + state['ay'] * acc_scale)
        if abs(state['ax']) > 0.5 or abs(state['ay']) > 0.5:
            cv2.arrowedLine(frame, (x, y), (acc_end_x, acc_end_y), (0, 0, 255), 2)
        
        # 状态文本
        mode_text = "OCCLUDED" if state['occlusion_mode'] else ("TRACKING" if self.kalman.lost_frames == 0 else "PREDICTING")
        status_text = [
            f"Mode: {mode_text}",
            f"Pos: ({state['x']:.1f}, {state['y']:.1f})",
            f"Size: {state['width']:.1f}x{state['height']:.1f}",
            f"Vel: ({state['vx']:+.1f}, {state['vy']:+.1f})",
            f"Conf: {state['confidence']:.3f}",
            f"Lost: {state['lost_frames']}"
        ]
        
        for i, text in enumerate(status_text):
            cv2.putText(frame, text, (10, 25 + i * 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    def draw_predictions(self, frame: np.ndarray):
        """绘制预测轨迹"""
        if not self.show_predictions or not self.kalman.is_initialized:
            return
        
        # 绘制多步预测
        pred_points = []
        for step in range(1, self.prediction_steps + 1):
            pred_state = self.kalman.get_predicted_state(step)
            pred_x = int(pred_state['x'])
            pred_y = int(pred_state['y'])
            
            # 检查预测点是否在画面内
            if 0 <= pred_x < frame.shape[1] and 0 <= pred_y < frame.shape[0]:
                pred_points.append((pred_x, pred_y))
                
                # 预测置信度影响颜色透明度
                alpha = max(0.1, pred_state['confidence'])
                
                # 绘制预测位置
                radius = max(1, 4 - step // 3)
                cv2.circle(frame, (pred_x, pred_y), radius, (255, 255, 0), -1)
                
                # 绘制预测边界框（只绘制前5步）
                if step <= 5:
                    pred_w = int(pred_state['width'])
                    pred_h = int(pred_state['height'])
                    cv2.rectangle(frame, 
                                (pred_x - pred_w//2, pred_y - pred_h//2),
                                (pred_x + pred_w//2, pred_y + pred_h//2),
                                (255, 255, 0), 1)
        
        # 绘制预测轨迹线
        if len(pred_points) > 1:
            points = np.array(pred_points, dtype=np.int32)
            cv2.polylines(frame, [points], False, (255, 255, 0), 1)
    
    def draw_trails(self, frame: np.ndarray):
        """绘制历史轨迹"""
        if not self.show_trails or len(self.trail_points) < 2:
            return
        
        # 绘制轨迹线
        points = np.array(self.trail_points, dtype=np.int32)
        cv2.polylines(frame, [points], False, (0, 255, 255), 2)
        
        # 绘制轨迹点，近期的点更亮
        for i, point in enumerate(self.trail_points):
            alpha = i / len(self.trail_points)
            radius = max(1, int(3 * alpha))
            intensity = int(255 * alpha)
            cv2.circle(frame, tuple(point), radius, (0, intensity, intensity), -1)
    
    def update_trails(self, state: Dict[str, float]):
        """更新轨迹点"""
        if state['confidence'] > 0.1:  # 只有高置信度的状态才记录轨迹
            self.trail_points.append([int(state['x']), int(state['y'])])
    
    def draw_all_detections(self, frame: np.ndarray, detections: List[Tuple[float, float, float, float]]):
        """绘制所有检测结果"""
        if not self.show_all_detections:
            return
        
        for i, detection in enumerate(detections):
            x, y, w, h = detection
            x, y, w, h = int(x), int(y), int(w), int(h)
            
            # 计算与当前跟踪的距离
            if self.kalman.is_initialized:
                distance = self.kalman.calculate_distance(detection)
                should_associate = self.kalman.should_associate(detection)
                
                # 根据关联结果选择颜色
                if should_associate:
                    color = (0, 255, 0)  # 绿色 - 可关联
                    text = f"GOOD-{i} (d={distance:.1f})"
                else:
                    color = (128, 128, 128)  # 灰色 - 不关联
                    text = f"REJECT-{i} (d={distance:.1f})"
            else:
                color = (0, 255, 0)  # 绿色 - 第一个检测
                text = f"DET-{i}"
            
            # 绘制检测边界框
            cv2.rectangle(frame, (x - w//2, y - h//2), (x + w//2, y + h//2), color, 1)
            cv2.circle(frame, (x, y), 3, color, -1)
            cv2.putText(frame, text, (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    
    def run(self):
        """运行追踪器"""
        if not self.initialize_camera():
            return
        
        print("开始多维卡尔曼滤波追踪...")
        print("新功能说明:")
        print("  - 智能数据关联: 自动判断检测是否属于同一目标")
        print("  - 遮挡处理: 目标被遮挡时继续预测位置")
        print("  - 预测跟踪: 基于运动模型预测目标轨迹")
        print("\n控制说明:")
        print("  'q' - 退出")
        print("  'r' - 重置卡尔曼滤波器")
        print("  't' - 切换轨迹显示")
        print("  'p' - 切换预测显示")
        print("  'd' - 切换所有检测显示")
        print("  '1'-'8' - 调整噪声参数")
        print("  '9'/'0' - 调整关联阈值")
        print("  'h' - 显示帮助")
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                # 检测绿色目标
                detections = self.detector.detect(frame)
                
                # 数据关联和更新卡尔曼滤波器
                if detections:
                    if not self.kalman.is_initialized:
                        # 用第一个检测初始化
                        cx, cy, w, h = detections[0]
                        self.kalman.update(cx, cy, w, h)
                    else:
                        # 找到最佳关联检测
                        best_detection = None
                        best_distance = float('inf')
                        
                        for detection in detections:
                            if self.kalman.should_associate(detection):
                                distance = self.kalman.calculate_distance(detection)
                                if distance < best_distance:
                                    best_distance = distance
                                    best_detection = detection
                        
                        if best_detection:
                            cx, cy, w, h = best_detection
                            self.kalman.update(cx, cy, w, h)
                        else:
                            # 没有可关联的检测，只进行预测
                            self.kalman.update_no_measurement()
                else:
                    # 没有检测到目标，只进行预测
                    self.kalman.update_no_measurement()
                
                # 获取当前状态
                state = self.kalman._get_current_state()
                
                # 更新轨迹
                self.update_trails(state)
                
                # 绘制所有元素
                self.draw_all_detections(frame, detections)  # 所有检测
                self.draw_trails(frame)                      # 历史轨迹
                self.draw_predictions(frame)                 # 预测轨迹
                self.draw_state_info(frame, state)           # 状态信息
                
                # 绘制协方差信息
                if self.kalman.is_initialized:
                    cov_info = self.kalman.get_covariance_info()
                    cov_text = f"Pos_Unc: {cov_info.get('position_uncertainty', 0):.1f}"
                    cv2.putText(frame, cov_text, (10, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
                # 显示画面
                cv2.imshow('Advanced Kalman Green Tracker', frame)
                
                # 处理按键
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('r'):
                    self.kalman.reset()
                    self.trail_points.clear()
                    print("卡尔曼滤波器已重置")
                elif key == ord('t'):
                    self.show_trails = not self.show_trails
                    print(f"轨迹显示: {'开' if self.show_trails else '关'}")
                elif key == ord('p'):
                    self.show_predictions = not self.show_predictions
                    print(f"预测显示: {'开' if self.show_predictions else '关'}")
                elif key == ord('d'):
                    self.show_all_detections = not self.show_all_detections
                    print(f"所有检测显示: {'开' if self.show_all_detections else '关'}")
                elif key == ord('h'):
                    self._print_help()
                elif key in [ord('1'), ord('2'), ord('3'), ord('4'), ord('5'), ord('6'), ord('7'), ord('8'), ord('9'), ord('0')]:
                    self._handle_parameter_adjustment(key)
                    
        except KeyboardInterrupt:
            print("用户中断")
        finally:
            self.cleanup()
    
    def _handle_parameter_adjustment(self, key: int):
        """处理参数调整按键"""
        current_params = self.kalman.config
        
        if key == ord('1'):  # 增加位置测量噪声
            new_val = current_params['measurement_noise']['position'] + 1.0
            self.kalman.tune_parameters(measurement_position_noise=new_val)
        elif key == ord('2'):  # 减少位置测量噪声
            new_val = max(0.5, current_params['measurement_noise']['position'] - 1.0)
            self.kalman.tune_parameters(measurement_position_noise=new_val)
        elif key == ord('3'):  # 增加过程位置噪声
            new_val = current_params['process_noise']['position'] + 0.5
            self.kalman.tune_parameters(process_position_noise=new_val)
        elif key == ord('4'):  # 减少过程位置噪声
            new_val = max(0.1, current_params['process_noise']['position'] - 0.5)
            self.kalman.tune_parameters(process_position_noise=new_val)
        elif key == ord('5'):  # 增加速度噪声
            new_val = current_params['process_noise']['velocity'] + 1.0
            self.kalman.tune_parameters(process_velocity_noise=new_val)
        elif key == ord('6'):  # 减少速度噪声
            new_val = max(0.5, current_params['process_noise']['velocity'] - 1.0)
            self.kalman.tune_parameters(process_velocity_noise=new_val)
        elif key == ord('7'):  # 增加加速度噪声
            new_val = current_params['process_noise']['acceleration'] + 2.0
            self.kalman.tune_parameters(process_acceleration_noise=new_val)
        elif key == ord('8'):  # 减少加速度噪声
            new_val = max(1.0, current_params['process_noise']['acceleration'] - 2.0)
            self.kalman.tune_parameters(process_acceleration_noise=new_val)
        elif key == ord('9'):  # 增加关联阈值
            new_val = current_params['association_threshold'] + 10.0
            self.kalman.tune_parameters(association_threshold=new_val)
        elif key == ord('0'):  # 减少关联阈值
            new_val = max(10.0, current_params['association_threshold'] - 10.0)
            self.kalman.tune_parameters(association_threshold=new_val)
    
    def _print_help(self):
        """打印帮助信息"""
        print("\n=== 高级多维卡尔曼滤波追踪器帮助 ===")
        print("基本控制:")
        print("  q - 退出程序")
        print("  r - 重置卡尔曼滤波器")
        print("  t - 切换轨迹显示")
        print("  p - 切换预测显示")
        print("  d - 切换所有检测显示")
        print("参数调节:")
        print("  1/2 - 位置测量噪声 (+/-)")
        print("  3/4 - 位置过程噪声 (+/-)")
        print("  5/6 - 速度过程噪声 (+/-)")
        print("  7/8 - 加速度过程噪声 (+/-)")
        print("  9/0 - 数据关联阈值 (+/-)")
        print("显示说明:")
        print("  绿色框 - 可关联检测")
        print("  灰色框 - 被拒绝的检测")
        print("  黄色框 - 卡尔曼估计 (正常跟踪)")
        print("  橙色框 - 卡尔曼估计 (预测模式)")
        print("  红色框 - 卡尔曼估计 (遮挡模式)")
        print("  黄色点 - 预测位置")
        print("  蓝色箭头 - 速度向量")
        print("  红色箭头 - 加速度向量")
        print("  青色线 - 历史轨迹")
        print("工作模式:")
        print("  TRACKING - 正常跟踪模式")
        print("  PREDICTING - 预测模式 (短期丢失)")
        print("  OCCLUDED - 遮挡模式 (长期丢失)")
        print("=====================================\n")
    
    def cleanup(self):
        """清理资源"""
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()
        print("资源清理完成")


# 使用示例
if __name__ == "__main__":
    print("启动高级多维卡尔曼滤波绿色目标追踪器...")
    print("请确保已安装依赖: pip install opencv-python filterpy numpy matplotlib")
    
    # 创建追踪器实例
    tracker = KalmanGreenTracker(camera_index=1)
    
    # 运行追踪
    tracker.run()