import cv2
import numpy as np
import time

class AutoColorTracker:
    def __init__(self):
        self.threshold = None
        self.cap = None
        self.calibration_frames = 60
        # 调整ROI为更合理的中心区域
        self.roi = (280, 280, 80, 80)  # x, y, w, h - 在640x640图像中心的80x80区域
        
    def initialize_camera(self):
        """初始化摄像头"""
        self.cap = cv2.VideoCapture(1)
        if not self.cap.isOpened():
            print("无法打开摄像头")
            return False
            
        # 设置摄像头参数
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)   
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 640)  
        
        print("摄像头初始化完成")
        return True
    
    def bgr_to_lab(self, img):
        """BGR转LAB色彩空间"""
        return cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    
    def calculate_histogram_percentiles(self, img, roi, percentile_low=1, percentile_high=99):
        """计算ROI区域的直方图百分位数"""
        x, y, w, h = roi
        roi_img = img[y:y+h, x:x+w]
        
        # 分别计算L, A, B通道的百分位数
        lab_img = self.bgr_to_lab(roi_img)
        
        l_channel = lab_img[:, :, 0]
        a_channel = lab_img[:, :, 1]
        b_channel = lab_img[:, :, 2]
        
        # 计算百分位数
        l_low = np.percentile(l_channel, percentile_low)
        l_high = np.percentile(l_channel, percentile_high)
        a_low = np.percentile(a_channel, percentile_low)
        a_high = np.percentile(a_channel, percentile_high)
        b_low = np.percentile(b_channel, percentile_low)
        b_high = np.percentile(b_channel, percentile_high)
        
        return [l_low, l_high, a_low, a_high, b_low, b_high]
    
    def draw_cross_in_roi(self, frame, roi):
        """在ROI中心画十字线"""
        x, y, w, h = roi
        center_x = x + w // 2
        center_y = y + h // 2
        
        # 画十字线
        cv2.line(frame, (center_x - 20, center_y), (center_x + 20, center_y), (255, 0, 0), 2)
        cv2.line(frame, (center_x, center_y - 20), (center_x, center_y + 20), (255, 0, 0), 2)
        cv2.circle(frame, (center_x, center_y), 3, (255, 0, 0), -1)
    
    def calibrate_color_threshold(self):
        """标定颜色阈值"""
        print("开始颜色阈值标定...")
        print("请将目标物体放置在绿色框内的十字中心")
        
        # 初始阈值
        threshold = [50, 50, 0, 0, 0, 0]  # [L_min, L_max, A_min, A_max, B_min, B_max]
        
        # 第一阶段：显示ROI区域，让用户准备
        for i in range(60):
            ret, frame = self.cap.read()
            if not ret:
                continue
                
            # 水平镜像翻转（模拟set_hmirror和set_vflip）
            frame = cv2.flip(frame, 1)
            frame = cv2.flip(frame, 0)
            
            # 画出感兴趣区域
            x, y, w, h = self.roi
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 3)
            
            # 在ROI中心画十字线
            self.draw_cross_in_roi(frame, self.roi)
            
            # 显示倒计时
            cv2.putText(frame, f"Prepare: {60-i}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
            
            # 显示ROI信息
            cv2.putText(frame, f"ROI: {w}x{h} at center", (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            
            cv2.imshow('Color Calibration', frame)
            if cv2.waitKey(50) & 0xFF == ord('q'):
                return None
        
        print("开始采集颜色数据...")
        
        # 第二阶段：采集颜色阈值
        for i in range(60):
            ret, frame = self.cap.read()
            if not ret:
                continue
                
            # 水平镜像翻转
            frame = cv2.flip(frame, 1)
            frame = cv2.flip(frame, 0)
            
            # 计算当前帧的直方图百分位数
            percentiles = self.calculate_histogram_percentiles(frame, self.roi)
            
            # 更新阈值（模拟原代码的平均计算）
            threshold[0] = (threshold[0] + int(percentiles[0]/2)) // 2  # L_min
            threshold[1] = (threshold[1] + int(percentiles[1]/2)) // 2  # L_max
            threshold[2] = (threshold[2] + int(percentiles[2]*1.2)) // 2  # A_min
            threshold[3] = (threshold[3] + int(percentiles[3]*1.2)) // 2  # A_max
            threshold[4] = (threshold[4] + int(percentiles[4]*1.2)) // 2  # B_min
            threshold[5] = (threshold[5] + int(percentiles[5]*1.2)) // 2  # B_max
            
            # 使用当前阈值进行blob检测
            lab_img = self.bgr_to_lab(frame)
            mask = cv2.inRange(lab_img, 
                             (threshold[0], threshold[2], threshold[4]), 
                             (threshold[1], threshold[3], threshold[5]))
            
            # 形态学操作
            kernel = np.ones((5, 5), np.uint8)  # 增大kernel尺寸
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            
            # 查找轮廓
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # 绘制检测结果
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > 500:  # 增大面积阈值
                    x, y, w, h = cv2.boundingRect(contour)
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
                    
                    # 计算中心点
                    cx = x + w//2
                    cy = y + h//2
                    cv2.drawMarker(frame, (cx, cy), (0, 0, 255), 
                                 cv2.MARKER_CROSS, 15, 3)
            
            # 画出ROI区域和十字线
            x, y, w, h = self.roi
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            self.draw_cross_in_roi(frame, self.roi)
            
            # 显示当前阈值信息
            cv2.putText(frame, f"Calibrating: {60-i}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(frame, f"L:{threshold[0]}-{threshold[1]}", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"A:{threshold[2]}-{threshold[3]}", (10, 85), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"B:{threshold[4]}-{threshold[5]}", (10, 110), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            cv2.imshow('Color Calibration', frame)
            if cv2.waitKey(30) & 0xFF == ord('q'):
                return None
        
        print(f"标定完成！颜色阈值: {threshold}")
        return threshold
    
    def detect_objects(self):
        """使用标定的阈值进行目标检测"""
        if self.threshold is None:
            print("请先进行颜色标定")
            return
        
        print("开始目标检测，按'q'退出")
        fps_counter = time.time()
        fps_count = 0
        current_fps = 0
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            # 水平镜像翻转
            frame = cv2.flip(frame, 1)
            frame = cv2.flip(frame, 0)
            
            # 转换到LAB色彩空间
            lab_img = self.bgr_to_lab(frame)
            
            # 使用阈值创建掩码
            mask = cv2.inRange(lab_img,
                             (self.threshold[0], self.threshold[2], self.threshold[4]),
                             (self.threshold[1], self.threshold[3], self.threshold[5]))
            
            # 形态学操作
            kernel = np.ones((5, 5), np.uint8)  # 增大kernel尺寸
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            
            # 查找轮廓
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # 绘制检测结果
            detected_objects = 0
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > 500:  # 面积阈值
                    x, y, w, h = cv2.boundingRect(contour)
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 3)
                    
                    # 计算中心点
                    cx = x + w//2
                    cy = y + h//2
                    cv2.drawMarker(frame, (cx, cy), (0, 255, 0), 
                                 cv2.MARKER_CROSS, 15, 3)
                    
                    # 显示面积信息
                    cv2.putText(frame, f"Area: {int(area)}", (x, y-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    detected_objects += 1
            
            # 计算FPS
            fps_count += 1
            if time.time() - fps_counter >= 1.0:
                current_fps = fps_count
                fps_count = 0
                fps_counter = time.time()
            
            # 显示信息
            cv2.putText(frame, f"FPS: {current_fps}", (10, frame.shape[0]-60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(frame, f"Objects: {detected_objects}", (10, frame.shape[0]-30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            
            # 显示阈值信息
            cv2.putText(frame, f"Threshold: L{self.threshold[0]}-{self.threshold[1]}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            cv2.imshow('Object Detection', frame)
            cv2.imshow('Mask', mask)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    def run(self):
        """运行主程序"""
        if not self.initialize_camera():
            return
        
        print("自动颜色跟踪程序")
        print("按 'c' 开始颜色标定")
        print("按 'q' 退出程序")
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                continue
            
            frame = cv2.flip(frame, 1)
            frame = cv2.flip(frame, 0)
            
            # 显示ROI预览
            x, y, w, h = self.roi
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            self.draw_cross_in_roi(frame, self.roi)
            
            cv2.putText(frame, "Press 'c' to calibrate color", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(frame, f"ROI: {w}x{h} at center", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imshow('Auto Color Tracker', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('c'):
                self.threshold = self.calibrate_color_threshold()
                if self.threshold:
                    self.detect_objects()
                break
            elif key == ord('q'):
                break
        
        self.cap.release()
        cv2.destroyAllWindows()

# 运行程序
if __name__ == "__main__":
    tracker = AutoColorTracker()
    tracker.run()
