import cv2
import numpy as np
import math
import collections
import time
# Constants
WHITE_PIXEL = 255
BLACK_PIXEL = 0
# Neighbor search patterns
SEEDS_L = ((0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1))
SEEDS_R = ((0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1))

class BoundaryFollower:
    def __init__(self,
                cap,
                 roi_height_ratio=1.0,
                 roi_width_ratio=1.0,
                 turning_gain=1.0,
                 lateral_gain=0.8,
                 lookahead_rows=22,
                 max_trace_steps=300,
                 stuck_threshold=3,
                 collision_distance=10):
        self.cap = cap
        self.roi_height_ratio = roi_height_ratio
        self.roi_width_ratio = roi_width_ratio
        self.turning_gain = turning_gain
        self.lateral_gain = lateral_gain
        self.lookahead_rows = lookahead_rows
        self.max_trace_steps = max_trace_steps
        self.stuck_threshold = stuck_threshold
        self.collision_distance = collision_distance
        self.last_width = None

    def find_start_points(self, binary_roi):
        """
        在二值图里，从图像底部中间向左右两侧，分别寻找两条白线的“内侧”边界点。
        内侧边界定义为：从中心区域（黑色）进入白线（白色）的第一个像素。
        如果左右起点距离过近（例如小于 min_width），则认为无效。
        """
        h, w = binary_roi.shape
        strip_h = 10
        y = h - strip_h            # 在底部往上 strip_h 高度处取一条水平扫描线
        cx = w // 2                # 中心 x 坐标
        start_l = start_r = None

        # 左线内侧：从 cx 向左扫描，找 黑→白 跳变
        for x in range(cx, 0, -1):
            if binary_roi[y, x] == BLACK_PIXEL and binary_roi[y, x-1] == WHITE_PIXEL:
                start_l = (x-1, y)
                break

        # 右线内侧：从 cx 向右扫描，找 黑→白 跳变
        for x in range(cx, w-1):
            if binary_roi[y, x] == BLACK_PIXEL and binary_roi[y, x+1] == WHITE_PIXEL:
                start_r = (x+1, y)
                break

        # 防止两点过于接近（比如噪点或一条线被误分成两段时）
        min_width = 3
        if start_l and start_r and (start_r[0] - start_l[0] < min_width):
            return None, None

        return start_l, start_r

    def trace_boundaries(self, binary_roi, start_l, start_r):
        """Traces left and right boundaries upwards using 8-neighbor logic, with improved robustness.
        支持单边界追踪: start_l 或 start_r 可以是 None"""
        h, w = binary_roi.shape
        points_l = collections.deque(maxlen=self.max_trace_steps * 2)
        points_r = collections.deque(maxlen=self.max_trace_steps * 2)
        all_points_l = []
        all_points_r = []

        trace_left = start_l is not None
        trace_right = start_r is not None
        current_l = list(start_l) if trace_left else None
        current_r = list(start_r) if trace_right else None
        stuck_l_count = 0
        stuck_r_count = 0

        for step in range(self.max_trace_steps):
            if trace_left:
                points_l.append(tuple(current_l))
                all_points_l.append(tuple(current_l))
            if trace_right:
                points_r.append(tuple(current_r))
                all_points_r.append(tuple(current_r))

            # Stop at top
            if (trace_left and current_l[1] <= 5) or (trace_right and current_r[1] <= 5):
                return all_points_l, all_points_r, "Top Reached"
            # Collision
            if trace_left and trace_right and abs(current_l[0] - current_r[0]) < self.collision_distance:
                return all_points_l, all_points_r, "Boundaries Too Close"

            # Next left
            if trace_left:
                next_l = None
                candidates_l = []
                # Compute search start index
                if step == 0:
                    start_idx_l = SEEDS_L.index((-1, 0))
                elif len(all_points_l) > 1:
                    dx0 = all_points_l[-1][0] - all_points_l[-2][0]
                    dy0 = all_points_l[-1][1] - all_points_l[-2][1]
                    try:
                        start_idx_l = SEEDS_L.index((dx0, dy0))
                    except ValueError:
                        start_idx_l = min(range(8), key=lambda i: (SEEDS_L[i][0]-dx0)**2 + (SEEDS_L[i][1]-dy0)**2)
                else:
                    start_idx_l = 0

                for i in range(8):
                    idx = (start_idx_l + i) % 8
                    dx, dy = SEEDS_L[idx]
                    nx, ny = current_l[0] + dx, current_l[1] + dy
                    dnx, dny = current_l[0] + SEEDS_L[(idx+1)%8][0], current_l[1] + SEEDS_L[(idx+1)%8][1]
                    if not (0 <= nx < w and 0 <= ny < h and 0 <= dnx < w and 0 <= dny < h):
                        continue
                    if binary_roi[ny, nx] == WHITE_PIXEL and binary_roi[dny, dnx] == BLACK_PIXEL:
                        candidates_l.append((nx, ny))
                if candidates_l:
                    next_l = list(min(candidates_l, key=lambda p: p[1]))
                    stuck_l_count = 0
                else:
                    stuck_l_count += 1
                    if stuck_l_count <= self.stuck_threshold:
                        for dy in range(-3, 0):
                            for dx in range(-3, 4):
                                nx, ny = current_l[0]+dx, current_l[1]+dy
                                if 0 <= nx < w and 0 <= ny < h and binary_roi[ny, nx] == BLACK_PIXEL:
                                    # check boundary
                                    if any(binary_roi[ny+sy, nx+sx]==WHITE_PIXEL for sx,sy in SEEDS_L if 0<=nx+sx<w and 0<=ny+sy<h):
                                        candidates_l.append((nx, ny))
                        if candidates_l:
                            next_l = list(min(candidates_l, key=lambda p: p[1]))
                        elif len(all_points_l) >= 3:
                            p1, p2, p3 = all_points_l[-3:]
                            avg_dx = ((p2[0]-p1[0])+(p3[0]-p2[0]))/2
                            avg_dy = ((p2[1]-p1[1])+(p3[1]-p2[1]))/2
                            next_l = [int(p3[0]+avg_dx), int(p3[1]+avg_dy)]
                            next_l[0] = max(0, min(w-1, next_l[0]))
                            next_l[1] = max(0, min(h-1, next_l[1]))
                    if next_l is None and stuck_l_count>self.stuck_threshold:
                        trace_left = False
                        return all_points_l, all_points_r, "Left Lost"
                    if next_l is None:
                        next_l = current_l
                current_l = next_l

            # Next right (mirror of left)
            if trace_right:
                next_r = None
                candidates_r = []
                if step == 0:
                    start_idx_r = SEEDS_R.index((1, 0))
                elif len(all_points_r) > 1:
                    dx0 = all_points_r[-1][0] - all_points_r[-2][0]
                    dy0 = all_points_r[-1][1] - all_points_r[-2][1]
                    try:
                        start_idx_r = SEEDS_R.index((dx0, dy0))
                    except ValueError:
                        start_idx_r = min(range(8), key=lambda i: (SEEDS_R[i][0]-dx0)**2 + (SEEDS_R[i][1]-dy0)**2)
                else:
                    start_idx_r = 0
                for i in range(8):
                    idx = (start_idx_r + i) % 8
                    dx, dy = SEEDS_R[idx]
                    nx, ny = current_r[0] + dx, current_r[1] + dy
                    dnx, dny = current_r[0] + SEEDS_R[(idx+1)%8][0], current_r[1] + SEEDS_R[(idx+1)%8][1]
                    if not (0 <= nx < w and 0 <= ny < h and 0 <= dnx < w and 0 <= dny < h): continue
                    if binary_roi[ny, nx] == WHITE_PIXEL and binary_roi[dny, dnx] == BLACK_PIXEL:
                        candidates_r.append((dnx, dny))
                if candidates_r:
                    next_r = list(min(candidates_r, key=lambda p: p[1]))
                    stuck_r_count = 0
                else:
                    stuck_r_count += 1
                    if stuck_r_count <= self.stuck_threshold:
                        for dy in range(-3, 0):
                            for dx in range(-3, 4):
                                nx, ny = current_r[0]+dx, current_r[1]+dy
                                if 0 <= nx < w and 0 <= ny < h and binary_roi[ny, nx] == WHITE_PIXEL:
                                    if any(binary_roi[ny+sy, nx+sx]==BLACK_PIXEL for sx,sy in SEEDS_R if 0<=nx+sx<w and 0<=ny+sy<h):
                                        candidates_r.append((nx, ny))
                        if candidates_r:
                            next_r = list(min(candidates_r, key=lambda p: p[1]))
                        elif len(all_points_r) >=3:
                            p1, p2, p3 = all_points_r[-3:]
                            avg_dx = ((p2[0]-p1[0])+(p3[0]-p2[0]))/2
                            avg_dy = ((p2[1]-p1[1])+(p3[1]-p2[1]))/2
                            next_r = [int(p3[0]+avg_dx), int(p3[1]+avg_dy)]
                            next_r[0] = max(0, min(w-1, next_r[0]))
                            next_r[1] = max(0, min(h-1, next_r[1]))
                    if next_r is None and stuck_r_count>self.stuck_threshold:
                        trace_right = False
                        return all_points_l, all_points_r, "Right Lost"
                    if next_r is None:
                        next_r = current_r
                current_r = next_r

            if not trace_left and not trace_right:
                break

        return all_points_l, all_points_r, "Max Steps Reached"

    def _step(self, cur, binary, seeds, stuck_count):
        h, w = binary.shape
        candidates = []
        # initial direction at step 0 defaults to north
        for dx, dy in seeds:
            nx, ny = cur[0] + dx, cur[1] + dy
            if not (0 <= nx < w and 0 <= ny < h): continue
            # boundary: white->black
            if binary[ny, nx] == WHITE_PIXEL:
                # check next
                # find next in sequence
                idx = seeds.index((dx, dy))
                dx2, dy2 = seeds[(idx+1)%8]
                nx2, ny2 = cur[0] + dx2, cur[1] + dy2
                if 0 <= nx2 < w and 0 <= ny2 < h and binary[ny2, nx2] == BLACK_PIXEL:
                    candidates.append((nx2, ny2))
        if not candidates:
            return None
        # choose topmost
        return list(min(candidates, key=lambda p: p[1]))

    def extract_borders(self, points_l, points_r, roi_height):
        """Extracts left and right border arrays from traced points."""
        # 初始化：-1 表示该行无边界
        l_border = np.full(roi_height, -1, dtype=int)
        r_border = np.full(roi_height, -1, dtype=int)

        # 处理左边界：每行取最大的 x，然后 +1 得到内部边缘
        rows_l = {}
        for x, y in points_l:
            if 0 <= y < roi_height:
                # 只保留该行最右的那一点
                if y not in rows_l or x > rows_l[y]:
                    rows_l[y] = x
        for y, x in rows_l.items():
            l_border[y] = x + 1

        # 处理右边界：每行取最小的 x，然后 -1 得到内部边缘
        rows_r = {}
        for x, y in points_r:
            if 0 <= y < roi_height:
                # 只保留该行最左的那一点
                if y not in rows_r or x < rows_r[y]:
                    rows_r[y] = x
        for y, x in rows_r.items():
            r_border[y] = x - 1

        # 向下填充空缺（从底部往顶部）
        last_l = -1
        for y in range(roi_height - 1, -1, -1):
            if l_border[y] != -1:
                last_l = l_border[y]
            elif last_l != -1:
                l_border[y] = last_l

        last_r = -1
        for y in range(roi_height - 1, -1, -1):
            if r_border[y] != -1:
                last_r = r_border[y]
            elif last_r != -1:
                r_border[y] = last_r

        return l_border, r_border


    def compute_control(self, l_border, r_border):
        h = len(l_border)
        center = np.full(h, -1, int)
        valid = (l_border!=-1)&(r_border!=-1)
        if np.any(valid):
            center[valid] = (l_border[valid]+r_border[valid])//2
        # estimate width
        widths = r_border[valid]-l_border[valid]
        w_est = int(np.mean(widths)) if widths.size else (self.last_width or 100)
        self.last_width = w_est
        # fill single side
        left_only = (l_border!=-1)&~valid
        right_only = (r_border!=-1)&~valid
        center[left_only] = l_border[left_only] + w_est//2
        center[right_only] = r_border[right_only] - w_est//2
        # find steering & lateral
        inds = np.where(center!=-1)[0]
        if inds.size==0: return 0.0, 0.0
        y0 = inds.max()
        look_y = max(0, y0 - self.lookahead_rows)
        dx = center[look_y] - center[y0]
        dy = y0 - look_y
        lateral_err = (center[y0] - (l_border.shape[0]/2))/ (l_border.shape[0]/2)
        lateral = np.clip(lateral_err*self.lateral_gain, -1, 1)
        if dy>0: angle = math.atan2(dx, dy)
        else: angle = lateral_err*0.5
        steering = np.clip(angle*self.turning_gain, -1, 1)
        return steering, lateral

    def process(self, frame):
        """
        对输入帧进行处理：
        - 从 BGR 转到 HSV 并分割颜色
        - 形态学去噪
        - 寻找左右边界起点
        - 追踪边界并提取边界数组
        - 计算中线
        - 生成可视化结果与控制量
        """
        h, w = frame.shape[:2]

        # 1. 转HSV并分离V通道
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        lower_yellow = np.array([8, 43, 46])
        upper_yellow = np.array([47, 255, 255])
        # 绿色的 HSV 范围
        # 红色低段
        lower1 = np.array([  34,  37,  86])
        upper1 = np.array([ 112, 129, 181])

        mask_red = cv2.inRange(hsv, lower1, upper1)

        mask = cv2.inRange(hsv, lower_yellow, upper_yellow)

        # mask_green = cv2.GaussianBlur(mask_green, (5,5), 0)
        # mask = cv2.GaussianBlur(mask, (5,5), 0)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_CLOSE, kernel)

        start_l, start_r = self.find_start_points(mask)

        pts_l, pts_r, _ = self.trace_boundaries(mask, start_l, start_r)
        l_border, r_border = self.extract_borders(pts_l, pts_r, h)

        # --- 5. 计算中线 ---
        center_line = np.full(h, -1, dtype=int)
        processing_ok = False
        # 同时可见左右边界
        valid = (l_border != -1) & (r_border != -1)
        if np.any(valid):
            center_line[valid] = (l_border[valid] + r_border[valid]) // 2
            widths = r_border[valid] - l_border[valid]
            # 平均宽度用于单侧时的估计
            est_width = int(np.mean(widths)) if widths.size > 0 else int(w * 0.4)
            processing_ok = True
        else:
            est_width = int(w * 0.4)

        # 只有左边界时
        left_only = (l_border != -1) & (r_border == -1)
        if np.any(left_only):
            center_line[left_only] = l_border[left_only] + est_width // 2
            processing_ok = True

        # 只有右边界时
        right_only = (l_border == -1) & (r_border != -1)
        if np.any(right_only):
            center_line[right_only] = r_border[right_only] - est_width // 2
            processing_ok = True

        # 如果都没有边界，不做任何操作
        if not processing_ok:
            pass

        # --- 6. 生成控制量 ---
        steer, lat = self.compute_control(l_border, r_border)


        # --- 7. 可视化输出 ---
        mask_combined = cv2.max(mask, mask_red)
        vis = cv2.cvtColor(mask_combined, cv2.COLOR_GRAY2BGR)
        M = cv2.moments(mask_red)
        contours, _ = cv2.findContours(mask_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        red_center_x = None

        if contours:
            # 取最大轮廓
            c = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(c)
            if area > 5000:  # 面积阈值，过滤小噪点
                # 计算质心
                M = cv2.moments(c)
                if M['m00'] != 0:
                    cx = int(M['m10'] / M['m00'])
                    cy = int(M['m01'] / M['m00'])
                    red_center_x = cx
                    # 在 vis 图上画出来
                    cv2.circle(vis, (cx, cy), 6, (0,255,0), -1)
                    cv2.putText(vis, f"Red X: {cx}", (10,90),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7,(0,255,0),2)
        # 画边界点
        for x, y in pts_l:
            cv2.circle(vis, (x, y), 1, (255, 0, 0), -1)
        for x, y in pts_r:
            cv2.circle(vis, (x, y), 1, (0, 0, 255), -1)
        # 画边界线
        for y in range(h):
            if l_border[y] >= 0:
                cv2.circle(vis, (l_border[y], y), 1, (255, 255, 0), -1)
            if r_border[y] >= 0:
                cv2.circle(vis, (r_border[y], y), 1, (0, 255, 255), -1)
            if center_line[y] >= 0:
                cv2.circle(vis, (center_line[y], y), 1, (0, 255, 0), -1)

        return vis, steer, lat  ,red_center_x
    def Open_Follow_Window(self):
        cv2.namedWindow('track', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('track', 800, 600)

        # cv2.namedWindow('origin', cv2.WINDOW_NORMAL)
        # cv2.resizeWindow('origin', 800, 600)

    def close(self):
        cv2.destroyAllWindows()

    def Start_Follow(self):
        ret, frame = self.cap.read()
        if not ret:
            return None
        frame = cv2.flip(frame,-1)

        cv2.imshow('origin',frame)
        vis, steer, lat , red_center_x = self.process(frame)
        steer = round(steer, 3)
        lat = round(lat,   3)
        # steer = steer * 100
        # lat = lat * 100
        # if red_center_x != None:
        #     steer = lat + steer * 0.2
        # else:
        steer = lat * 0.5 
        cv2.putText(vis, f"Steer: {steer}", (10,30), cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
        cv2.putText(vis, f"Lateral: {lat}", (10,60), cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
        cv2.imshow('track', vis)
        cv2.waitKey(1)
    
        return steer, red_center_x



if __name__ == '__main__':
    cap = cv2.VideoCapture(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    follower = BoundaryFollower(cap)
    cv2.namedWindow('track', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('track', 800, 600)
    cv2.namedWindow('origin', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('origin', 800, 600)

    # 用来统计 FPS
    fps = 0
    frame_count = 0
    t_start = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        t_now = time.time()
        # 每秒更新一次 FPS
        if t_now - t_start >= 1.0:
            fps = frame_count / (t_now - t_start)
            frame_count = 0
            t_start = t_now

        # 原始画面
        cv2.imshow('origin', frame)

        # 处理画面
        vis, steer, lat, red_center_x = follower.process(frame)

        # 在画面上叠加文字
        cv2.putText(vis, f"FPS: {fps:.1f}",        (10,  20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
        cv2.putText(vis, f"Steer: {steer:.2f}",    (10,  50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        cv2.putText(vis, f"Lateral: {lat:.2f}",   (10,  80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        cv2.imshow('track', vis)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()