import cv2
import numpy as np
import time

class OpticalFlowTracker:
    def __init__(self, method='lucas_kanade'):
        """
        光流法目标追踪器
        method: 'lucas_kanade' 或 'farneback'
        """
        self.method = method
        self.prev_gray = None
        self.tracks = []
        self.track_id = 0
        self.max_tracks = 100
        
        # Lucas-Kanade 光流参数
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        
        # 特征点检测参数
        self.feature_params = dict(
            maxCorners=100,
            qualityLevel=0.01,
            minDistance=10,
            blockSize=7
        )
        
        # Farneback 稠密光流参数
        self.farneback_params = dict(
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0
        )
        
        # 追踪参数
        self.colors = np.random.randint(0, 255, (100, 3))
        self.track_len = 10
        self.detect_interval = 5
        self.frame_idx = 0
        
    def detect_features(self, gray):
        """检测新的特征点"""
        mask = np.zeros_like(gray)
        mask[:] = 255
        
        # 在现有轨迹周围创建掩膜，避免重复检测
        for x, y in [np.int32(tr[-1]) for tr in self.tracks]:
            cv2.circle(mask, (x, y), 5, 0, -1)
        
        # 检测新特征点
        p = cv2.goodFeaturesToTrack(gray, mask=mask, **self.feature_params)
        
        if p is not None:
            for x, y in np.float32(p).reshape(-1, 2):
                self.tracks.append([(x, y)])
    
    def lucas_kanade_tracking(self, frame):
        """Lucas-Kanade 光流追踪"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        img = frame.copy()
        
        if len(self.tracks) > 0:
            img0, img1 = self.prev_gray, gray
            p0 = np.float32([tr[-1] for tr in self.tracks]).reshape(-1, 1, 2)
            
            # 前向光流
            p1, _st, _err = cv2.calcOpticalFlowPyrLK(img0, img1, p0, None, **self.lk_params)
            
            # 后向光流验证
            p0r, _st, _err = cv2.calcOpticalFlowPyrLK(img1, img0, p1, None, **self.lk_params)
            
            # 计算前向后向误差
            d = abs(p0 - p0r).reshape(-1, 2).max(-1)
            good = d < 1
            new_tracks = []
            
            # 更新轨迹
            for tr, (x, y), good_flag in zip(self.tracks, p1.reshape(-1, 2), good):
                if not good_flag:
                    continue
                tr.append((x, y))
                if len(tr) > self.track_len:
                    del tr[0]
                new_tracks.append(tr)
                cv2.circle(img, (int(x), int(y)), 2, (0, 255, 0), -1)
            
            self.tracks = new_tracks
            
            # 绘制轨迹
            for tr in self.tracks:
                cv2.polylines(img, [np.int32(tr)], False, (0, 255, 0))
        
        # 定期检测新特征点
        if self.frame_idx % self.detect_interval == 0:
            self.detect_features(gray)
        
        self.frame_idx += 1
        self.prev_gray = gray
        
        return img
    
    def farneback_tracking(self, frame):
        """Farneback 稠密光流追踪"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        if self.prev_gray is None:
            self.prev_gray = gray
            return frame
        
        # 计算稠密光流
        flow = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, None, None, **self.farneback_params)
        
        # 将笛卡尔坐标转换为极坐标
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        
        # 创建HSV图像显示光流
        hsv = np.zeros((gray.shape[0], gray.shape[1], 3), dtype=np.uint8)
        hsv[..., 1] = 255
        hsv[..., 0] = ang * 180 / np.pi / 2
        hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
        
        # 转换为BGR显示
        flow_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        
        # 在原图上绘制光流向量（稀疏显示）
        img = frame.copy()
        step = 16
        h, w = gray.shape[:2]
        y, x = np.mgrid[step/2:h:step, step/2:w:step].reshape(2, -1).astype(int)
        fx, fy = flow[y, x].T
        
        # 绘制光流向量
        lines = np.vstack([x, y, x+fx, y+fy]).T.reshape(-1, 2, 2)
        lines = np.int32(lines + 0.5)
        
        for (x1, y1), (x2, y2) in lines:
            # 只绘制运动幅度较大的向量
            if np.sqrt((x2-x1)**2 + (y2-y1)**2) > 1:
                cv2.arrowedLine(img, (x1, y1), (x2, y2), (0, 255, 0), 1, tipLength=0.3)
        
        self.prev_gray = gray
        
        return img, flow_bgr
    
    def track(self, frame):
        """主追踪函数"""
        if self.method == 'lucas_kanade':
            return self.lucas_kanade_tracking(frame)
        elif self.method == 'farneback':
            return self.farneback_tracking(frame)
        else:
            raise ValueError("不支持的光流方法")

class GreenTargetOpticalFlow:
    """结合颜色检测和光流法的绿色目标追踪器"""
    
    def __init__(self):
        # 绿色检测参数
        self.lower_green = np.array([40, 50, 50])
        self.upper_green = np.array([80, 255, 255])
        
        # 光流参数
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        
        # 目标状态
        self.prev_gray = None
        self.target_points = None
        self.target_center = None
        self.tracking = False
        
    def detect_green_target(self, frame):
        """检测绿色目标并获取特征点"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower_green, self.upper_green)
        
        # 形态学操作
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # 查找轮廓
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # 找到最大轮廓
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)
            
            if area > 500:  # 面积阈值
                # 计算边界框
                x, y, w, h = cv2.boundingRect(largest_contour)
                
                # 在目标区域内检测角点
                roi_mask = np.zeros_like(mask)
                cv2.rectangle(roi_mask, (x, y), (x+w, y+h), 255, -1)
                
                # 检测角点
                corners = cv2.goodFeaturesToTrack(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                    maxCorners=20,
                    qualityLevel=0.01,
                    minDistance=10,
                    mask=roi_mask
                )
                
                if corners is not None:
                    # 计算目标中心
                    M = cv2.moments(largest_contour)
                    if M["m00"] != 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
                        self.target_center = (cx, cy)
                    
                    return corners, (x, y, w, h)
        
        return None, None
    
    def track_target(self, frame):
        """追踪绿色目标"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        if not self.tracking:
            # 初始化追踪
            points, bbox = self.detect_green_target(frame)
            if points is not None:
                self.target_points = points
                self.prev_gray = gray
                self.tracking = True
                return frame, True
            else:
                return frame, False
        
        else:
            # 使用光流追踪
            if self.target_points is not None and len(self.target_points) > 0:
                # 计算光流
                new_points, status, error = cv2.calcOpticalFlowPyrLK(
                    self.prev_gray, gray, self.target_points, None, **self.lk_params
                )
                
                # 筛选好的追踪点
                good_new = new_points[status == 1]
                good_old = self.target_points[status == 1]
                
                if len(good_new) > 5:  # 至少保持5个追踪点
                    self.target_points = good_new.reshape(-1, 1, 2)
                    
                    # 计算新的目标中心
                    if len(good_new) > 0:
                        center_x = np.mean(good_new[:, 0])
                        center_y = np.mean(good_new[:, 1])
                        self.target_center = (int(center_x), int(center_y))
                    
                    # 绘制追踪点和轨迹
                    for i, (new, old) in enumerate(zip(good_new, good_old)):
                        a, b = new.ravel().astype(int)
                        c, d = old.ravel().astype(int)
                        cv2.line(frame, (a, b), (c, d), (0, 255, 0), 2)
                        cv2.circle(frame, (a, b), 3, (0, 0, 255), -1)
                    
                    # 绘制目标中心
                    if self.target_center:
                        cv2.circle(frame, self.target_center, 10, (255, 0, 0), 2)
                        cv2.putText(frame, f"Target: {self.target_center}", 
                                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    
                    self.prev_gray = gray
                    return frame, True
                
                else:
                    # 追踪点太少，重新检测
                    self.tracking = False
                    return frame, False
            
            else:
                self.tracking = False
                return frame, False

def main():
    print("光流法目标追踪演示")
    print("1 - Lucas-Kanade 光流")
    print("2 - Farneback 稠密光流")  
    print("3 - 绿色目标光流追踪")
    
    choice = input("请选择追踪方法 (1/2/3): ")
    
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("无法打开摄像头")
        return
    
    if choice == '1':
        tracker = OpticalFlowTracker('lucas_kanade')
        print("Lucas-Kanade 光流追踪 - 按 'q' 退出")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.resize(frame, (640, 480))
            result = tracker.track(frame)
            
            cv2.imshow('Lucas-Kanade Optical Flow', result)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    elif choice == '2':
        tracker = OpticalFlowTracker('farneback')
        print("Farneback 稠密光流追踪 - 按 'q' 退出")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.resize(frame, (640, 480))
            result = tracker.track(frame)
            
            if isinstance(result, tuple):
                frame_result, flow_viz = result
                cv2.imshow('Original with Flow Vectors', frame_result)
                cv2.imshow('Dense Optical Flow', flow_viz)
            else:
                cv2.imshow('Farneback Optical Flow', result)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    elif choice == '3':
        tracker = GreenTargetOpticalFlow()
        print("绿色目标光流追踪 - 按 'q' 退出, 'r' 重置追踪")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.resize(frame, (640, 480))
            result, tracking_status = tracker.track_target(frame)
            
            # 显示追踪状态
            status_text = "Tracking: ON" if tracking_status else "Tracking: OFF"
            color = (0, 255, 0) if tracking_status else (0, 0, 255)
            cv2.putText(result, status_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            cv2.imshow('Green Target Optical Flow Tracking', result)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                tracker.tracking = False
                tracker.target_points = None
                print("追踪已重置")
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
