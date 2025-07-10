import cv2
import numpy as np
from filterpy.kalman import KalmanFilter

# 创建卡尔曼滤波器
kalman = KalmanFilter(dim_x=4, dim_z=2)

# 初始化卡尔曼滤波器的状态矩阵
kalman.x = np.array([0, 0, 0, 0], dtype=np.float32)  # [x, y, dx, dy] 物体的位置和速度
kalman.P = np.eye(4) * 1000  # 初始协方差矩阵
kalman.F = np.array([[1, 0, 1, 0],  # 状态转移矩阵
                     [0, 1, 0, 1],
                     [0, 0, 1, 0],
                     [0, 0, 0, 1]], dtype=np.float32)
kalman.H = np.array([[1, 0, 0, 0],  # 测量矩阵
                     [0, 1, 0, 0]], dtype=np.float32)
kalman.R = np.array([[10, 0],  # 测量噪声协方差
                     [0, 10]], dtype=np.float32)
kalman.Q = np.array([[1, 0, 0, 0],  # 过程噪声协方差
                     [0, 1, 0, 0],
                     [0, 0, 1, 0],
                     [0, 0, 0, 1]], dtype=np.float32)

# 视频捕捉
cap = cv2.VideoCapture(2)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 转换为 HSV 色彩空间
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # 红色范围的 HSV 值
    lower_red1 = np.array([0, 120, 70])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 120, 70])
    upper_red2 = np.array([180, 255, 255])

    # 创建红色的掩膜
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = cv2.bitwise_or(mask1, mask2)

    # 查找红色区域的轮廓
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        # 获取每个轮廓的质心
        object_centroids = []
        for contour in contours:
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                object_centroids.append((cx, cy))

        # 计算每个目标到卡尔曼预测位置的距离
        distances = []
        for centroid in object_centroids:
            dist = np.linalg.norm(np.array(centroid) - np.array([kalman.x[0], kalman.x[1]]))
            distances.append(dist)

        # 选择距离预测位置最近的物体
        if distances:
            min_distance_index = np.argmin(distances)
            selected_centroid = object_centroids[min_distance_index]

            # 使用卡尔曼滤波器进行更新
            kalman.update(np.array([selected_centroid[0], selected_centroid[1]]))

        # 获取卡尔曼滤波器的预测位置
        kalman.predict()
        predicted_x = int(kalman.x[0])
        predicted_y = int(kalman.x[1])

        # 在视频帧上绘制红色物体的轮廓和卡尔曼预测位置
        cv2.drawContours(frame, [contours[min_distance_index]], -1, (0, 255, 0), 3)  # 画出选中的物体
        cv2.circle(frame, (selected_centroid[0], selected_centroid[1]), 5, (255, 0, 0), -1)  # 实际位置
        cv2.circle(frame, (predicted_x, predicted_y), 5, (0, 0, 255), -1)  # 预测位置

    # 显示结果
    cv2.imshow("Frame", frame)

    # 按 'q' 键退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 释放资源
cap.release()
cv2.destroyAllWindows()
