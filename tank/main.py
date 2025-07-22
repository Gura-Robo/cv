import cv2
import numpy as np
import time
import argparse
from pathlib import Path
from typing import Tuple, List, Optional, Union
import serial
import struct
from threading import Thread
from M0DataParser import M0DataParser  # 导入单独的 M0DataParser 类
from stream import StreamServer
from tracker import StepperPIDTracker ,STS3032Controller
# Try importing RKNNLite and PyTorch, handle potential errors
try:
    from rknnlite.api import RKNNLite
except ImportError:
    print("[ERROR] rknnlite.api not found. Please ensure the RKNN Toolkit 2 environment is correctly set up.")
    exit(1)

try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    print("[Warning] PyTorch not found. DFL function will use the NumPy implementation.")
    _TORCH_AVAILABLE = False

# --- Default Configuration Parameters ---
# These can be overridden by command-line arguments

# DEFAULT_MODEL_PATH = 'model/tank_2/yolov8s/fp/best.rknn'
DEFAULT_MODEL_PATH = 'model/tank_2/yolov8n/i8/best.rknn'

MODEL1_PATH = 'model/tank_1_2/i8/best.rknn'
MODEL2_PATH = 'model/tank_2/yolov8n/i8/best.rknn'
DEFAULT_IMG_SIZE = (640, 640)
DEFAULT_CLASSES = ('1','2','3','4')
DEFAULT_INPUT_FORMAT_IS_CHW = False
DEFAULT_INPUT_NEEDS_NORM = False
DEFAULT_OBJ_THRESH = 0.10
DEFAULT_NMS_THRESH = 0.45
DEFAULT_VIDEO_SOURCE = '0'  # Use string '0' for webcam default
DEFAULT_SERIAL_PORT = '/dev/ttyS3'
DEFAULT_BAUD_RATE = 115200


class YOLORKNNApp:
    """YOLOv8 RKNN Inference Application with Serial Communication"""
    def __init__(self, cap=None, serial_port=DEFAULT_SERIAL_PORT, baud_rate=DEFAULT_BAUD_RATE):
        self.current_target_class = 0
        self.current_title = 0
        # --- Initialize Serial Communication ---
        self.serial_port = serial_port
        self.baud_rate = baud_rate
        self.ser = None
        self.m0_parser = M0DataParser()  # 使用单独的 M0DataParser
        self.receive_thread = None
        self.initialize_serial()
        self.dx = 0
        self.dy = 0
        self.total_num = 0
        self.detect_num = 0
        # --- Initialize Camera ---
        if cap is None:
            self.cap = cv2.VideoCapture(1)
            if not self.cap.isOpened():
                print("无法打开默认摄像头，尝试摄像头0...")
                self.cap = cv2.VideoCapture(0)
        else:
            self.cap = cap
            
        if not self.cap.isOpened():
            print("无法打开摄像头")
            exit(1)
            
        self.output_window_name = "YoloScan"
        self.args = self.parse_args()  # Call the static method to get args
        self.OBJ_CLASS_NUM = len(self.args.classes)  # Calculate once
        
        # 模型配置 - 支持多个模型
        self.models = {
            1: self.args.model1,  # 信号1对应的模型
            2: self.args.model2,  # 信号2对应的模型
            3: self.args.model3   # 信号3对应的模型
        }
        self.current_model_id = 1  # 当前使用的模型ID
        self.current_model_path = self.models[self.current_model_id]  # 当前模型路径

        # --- Print Configuration ---
        print("-" * 30)
        print("运行配置:")
        print(f"  当前模型: {self.current_model_path}")
        print(f"  输入尺寸 (W, H): {self.args.imgsz}")
        print(f"  类别数量: {self.OBJ_CLASS_NUM}")
        print(f"  类别名称: {self.args.classes}")
        print(f"  串口: {self.serial_port} @ {self.baud_rate} baud")
        print("-" * 30)

        # --- Initialize RKNN ---
        self.initialize_rknn()

        # --- Processing Loop Variables (Initialize here, use in run) ---
        self.frame_count = 0
        self.total_inference_time = 0
        self.total_postprocess_time = 0
        self.total_preprocess_time = 0
        self.display_fps_info = "FPS: N/A"
        self.loop_start_time = time.time()  # Initialize timer

        print("\n--> 初始化完成, 准备开始处理...\n")
        
    def initialize_serial(self):
        """Initialize serial communication"""
        try:
            self.ser = serial.Serial(
                port=self.serial_port,
                baudrate=self.baud_rate,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=1
            )
            if self.ser.is_open:
                print(f"成功打开串口 {self.serial_port}")
                
                # Start serial receive thread
                self.receive_thread = Thread(target=self.serial_receive_thread, daemon=True)
                self.receive_thread.start()
            else:
                print(f"无法打开串口 {self.serial_port}")
                self.ser = None
        except Exception as e:
            print(f"串口初始化错误: {e}")
            self.ser = None
    
    def serial_receive_thread(self):
        """Asynchronous serial receive thread"""
        print("串口接收线程已启动")
        while self.ser and self.ser.is_open:
            try:
                # Read one byte at a time
                byte = self.ser.read(1)
                if byte:
                    # Parse the byte
                    self.m0_parser.parse(byte[0])
                    
                    # 检查是否有模型切换信号
                    signals = self.m0_parser.get_signals()
                    if signals:
                        self.current_target_class = signals[0]  # 取第一个信号作为模型切换信号
                        if(self.current_model_id != signals[1]):
                            self.current_model_id = signals[1]
                            if self.current_model_id in self.models:
                                self.switch_model(self.current_model_id)
                        self.current_title = signals[2]
                        # print(f"signal[2]{signals[2]}")
            except Exception as e:
                print(f"接收线程错误: {e}")
                break
        print("串口接收线程已停止")
    
    def send_delta_data(self, dx, dy):
        """Send delta coordinates to M0 via serial"""
        if self.ser is None or not self.ser.is_open:
            return False
        
        try:
            # 打包数据为小端格式的2个16位整数 (dx, dy)
            data_bytes = struct.pack('<hh', int(dx), int(dy))
            
            # 创建数据包 (帧头 + 数据 + 帧尾)
            header = bytearray([0xAA])
            footer = bytearray([0x0D, 0x0A])
            data_packet = header + data_bytes + footer
            
            # 发送数据
            self.ser.write(data_packet)
            return True
        except Exception as e:
            print(f"发送数据错误: {e}")
            return False
            
    def initialize_rknn(self):
        """Initialize RKNN runtime with the current model"""
        print('--> 初始化 RKNNLite...')
        self.rknn = RKNNLite(verbose=self.args.verbose_rknn)
        
        print(f'--> 加载 RKNN 模型: {self.current_model_path}')
        ret = self.rknn.load_rknn(self.current_model_path)
        if ret != 0:
            print(f'[错误] 加载 RKNN 模型失败: {self.current_model_path}. 错误码: {ret}')
            self.rknn.release()
            exit(ret)
        print('    模型加载成功。')

        print('--> 初始化 RKNN 运行环境...')
        ret = self.rknn.init_runtime(async_mode=False)
        if ret != 0:
            print(f'[错误] 初始化 RKNN 运行环境失败. 错误码: {ret}')
            self.rknn.release()
            exit(ret)
        print('    运行环境初始化成功。')
        
    def switch_model(self, model_id: int):
        """Switch to a new RKNN model at runtime based on signal ID"""
        if model_id not in self.models:
            print(f"[警告] 无效的模型ID: {model_id}")
            return
            
        new_model_path = self.models[model_id]
        print(f"\n--> 收到切换模型信号 {model_id}, 正在切换到: {new_model_path}")
        
        # Release current RKNN instance
        if hasattr(self, 'rknn') and self.rknn is not None:
            self.rknn.release()
        
        # Update model path and ID
        self.current_model_id = model_id
        self.current_model_path = new_model_path
        
        # Reinitialize RKNN with new model
        self.initialize_rknn()
        print("模型切换成功!")

    @staticmethod
    def parse_args():
        """Parses command-line arguments."""
        parser = argparse.ArgumentParser(description="YOLOv8 RKNN Inference Script")

        # 支持多个模型路径
        parser.add_argument('--model1', type=str, default=MODEL1_PATH,
                            help=f"Path to the first RKNN model file (default: {MODEL1_PATH})")
        parser.add_argument('--model2', type=str, default=MODEL2_PATH,
                            help=f"Path to the second RKNN model file (default: {MODEL2_PATH})")
        parser.add_argument('--model3', type=str, default=DEFAULT_MODEL_PATH,
                            help=f"Path to the third RKNN model file (default: {DEFAULT_MODEL_PATH})")
        
        parser.add_argument('--imgsz', type=str, default=f"{DEFAULT_IMG_SIZE[0]},{DEFAULT_IMG_SIZE[1]}",
                            help=f"Model input size as W,H (e.g., '640,640', default: '{DEFAULT_IMG_SIZE[0]},{DEFAULT_IMG_SIZE[1]}')")
        parser.add_argument('--classes', type=str, default=','.join(DEFAULT_CLASSES),
                            help="Comma-separated list of class names (MUST match training order). "
                                 f"Default: '{','.join(DEFAULT_CLASSES[:3])},...'")
        parser.add_argument('--obj-thresh', type=float, default=DEFAULT_OBJ_THRESH,
                            help=f"Object confidence threshold (default: {DEFAULT_OBJ_THRESH})")
        parser.add_argument('--nms-thresh', type=float, default=DEFAULT_NMS_THRESH,
                            help=f"Non-Maximum Suppression (NMS) threshold (default: {DEFAULT_NMS_THRESH})")
        parser.add_argument('--input', type=str, default=DEFAULT_VIDEO_SOURCE,
                            help="Video source: '0' for webcam, video file path, or image file path.")
        parser.add_argument('--output', type=str, default=None,
                            help="Optional: Path to save the output video or image. If None, displays only.")
        parser.add_argument('--chw', action='store_true', default=DEFAULT_INPUT_FORMAT_IS_CHW,
                            help=f"Set if model expects CHW input format (default: {DEFAULT_INPUT_FORMAT_IS_CHW} - expects HWC)")
        parser.add_argument('--norm', action='store_true', default=DEFAULT_INPUT_NEEDS_NORM,
                            help=f"Set if model expects normalized input [0, 1] (default: {DEFAULT_INPUT_NEEDS_NORM} - expects uint8 [0, 255])")
        parser.add_argument('--verbose-rknn', action='store_true',
                            help="Enable verbose logging for RKNN initialization and inference.")
        parser.add_argument('--no-display', action='store_true',
                            help="Do not display the output window (useful when saving or running headless).")
        parser.add_argument('--use-numpy-dfl', action='store_true',
                            help="Force using the NumPy implementation for DFL, even if PyTorch is available.")
        parser.add_argument('--serial-port', type=str, default=DEFAULT_SERIAL_PORT,
                            help=f"Serial port for communication with M0 (default: {DEFAULT_SERIAL_PORT})")
        parser.add_argument('--baud-rate', type=int, default=DEFAULT_BAUD_RATE,
                            help=f"Baud rate for serial communication (default: {DEFAULT_BAUD_RATE})")

        args = parser.parse_args()

        # Post-process args
        try:
            img_size_parts = list(map(int, args.imgsz.split(',')))
            if len(img_size_parts) != 2:
                raise ValueError("Image size must be W,H")
            args.imgsz = tuple(img_size_parts)  # Store as (W, H) tuple
        except ValueError as e:
            parser.error(f"Invalid --imgsz format: {args.imgsz}. Error: {e}")

        args.classes = tuple(c.strip() for c in args.classes.split(',') if c.strip())
        if not args.classes:
             parser.error("No class names provided in --classes.")

        args.use_numpy_dfl = args.use_numpy_dfl or not _TORCH_AVAILABLE

        return args

    # --- Official Post-processing Functions (Adapted) ---
    @staticmethod
    def filter_boxes(boxes: np.ndarray, box_confidences: np.ndarray, box_class_probs: np.ndarray, obj_thresh: float) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """Filter boxes with object threshold."""
        if boxes.size == 0:
            return None, None, None
        box_confidences = box_confidences.reshape(-1)
        class_max_scores = np.max(box_class_probs, axis=-1)
        classes = np.argmax(box_class_probs, axis=-1)
        combined_scores = class_max_scores * box_confidences
        _mask = combined_scores >= obj_thresh
        if not np.any(_mask):
            return None, None, None
        return boxes[_mask], classes[_mask], class_max_scores[_mask]

    @staticmethod
    def nms_boxes(boxes: np.ndarray, scores: np.ndarray, nms_thresh: float) -> np.ndarray:
        """Standard Non-Maximum Suppression."""
        if boxes.size == 0:
            return np.array([], dtype=int)
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-5)
            inds = np.where(ovr <= nms_thresh)[0]
            order = order[inds + 1]
        return np.array(keep)

    @staticmethod
    def dfl(position: np.ndarray, use_numpy_impl: bool = False) -> np.ndarray:
        """Decodes Distribution Focal Loss (DFL) outputs."""
        n, c, h, w = position.shape
        p_num = 4
        mc = c // p_num
        if mc * p_num != c: raise ValueError(f"DFL channels ({c}) not divisible by p_num ({p_num})")

        if _TORCH_AVAILABLE and not use_numpy_impl:
            try:
                x = torch.from_numpy(position)
                y = x.view(n, p_num, mc, h, w).softmax(2)
                acc_metrix = torch.arange(mc, dtype=y.dtype, device=y.device).view(1, 1, mc, 1, 1)
                y = (y * acc_metrix).sum(2)
                return y.numpy()
            except Exception as e:
                print(f"[Error] PyTorch DFL failed: {e}. Falling back to NumPy.")

        x = np.array(position)
        y = x.reshape(n, p_num, mc, h, w)
        exp_y = np.exp(y - np.max(y, axis=2, keepdims=True))
        softmax_y = exp_y / np.sum(exp_y, axis=2, keepdims=True)
        acc_metrix = np.arange(mc, dtype=softmax_y.dtype).reshape(1, 1, mc, 1, 1)
        return np.sum(softmax_y * acc_metrix, axis=2)

    @staticmethod
    def box_process(position: np.ndarray, grid_h: int, grid_w: int, stride_h: float, stride_w: float, use_numpy_dfl: bool) -> np.ndarray:
        """Decodes box coordinates from a single detection head's DFL output."""
        col, row = np.meshgrid(np.arange(grid_w), np.arange(grid_h))
        grid = np.stack((col, row), axis=0)[np.newaxis, ...]
        decoded_dist = YOLORKNNApp.dfl(position, use_numpy_dfl)
        center_x = grid[:, 0:1, ...] + 0.5
        center_y = grid[:, 1:2, ...] + 0.5
        dist_l, dist_t, dist_r, dist_b = np.split(decoded_dist, 4, axis=1)
        x1 = (center_x - dist_l) * stride_w
        y1 = (center_y - dist_t) * stride_h
        x2 = (center_x + dist_r) * stride_w
        y2 = (center_y + dist_b) * stride_h
        return np.concatenate((x1, y1, x2, y2), axis=1)

    def post_process(self, rknn_outputs: List[np.ndarray]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """Performs post-processing on YOLOv8 RKNN outputs."""
        if not rknn_outputs or len(rknn_outputs) % 3 != 0:
            return None, None, None

        num_heads = len(rknn_outputs) // 3
        all_boxes, all_classes_conf, all_obj_conf = [], [], []
        input_w, input_h = self.args.imgsz

        for i in range(num_heads):
            box_tensor, class_tensor, obj_tensor = rknn_outputs[i*3 : (i+1)*3]

            if not (box_tensor.ndim == 4 and class_tensor.ndim == 4 and obj_tensor.ndim == 4 and
                    box_tensor.shape[0] == 1 and class_tensor.shape[0] == 1 and obj_tensor.shape[0] == 1):
                return None, None, None

            if class_tensor.shape[1] != self.OBJ_CLASS_NUM:
                 return None, None, None

            _, _, grid_h, grid_w = box_tensor.shape
            if grid_h <= 0 or grid_w <= 0:
                 return None, None, None

            stride_h, stride_w = input_h / grid_h, input_w / grid_w

            decoded_boxes = self.box_process(box_tensor, grid_h, grid_w, stride_h, stride_w, self.args.use_numpy_dfl)
            all_boxes.append(decoded_boxes)
            all_classes_conf.append(class_tensor)
            all_obj_conf.append(obj_tensor)

        def flatten_tensor(tensor: np.ndarray) -> np.ndarray:
            return tensor.transpose(0, 2, 3, 1).reshape(-1, tensor.shape[1])

        try:
            flattened_boxes = np.concatenate([b.transpose(0, 2, 3, 1).reshape(-1, 4) for b in all_boxes], axis=0)
            flattened_classes_conf = np.concatenate([flatten_tensor(c) for c in all_classes_conf], axis=0)
            flattened_objectness = np.concatenate([o.transpose(0, 2, 3, 1).reshape(-1) for o in all_obj_conf], axis=0)
        except ValueError:
            return None, None, None

        boxes_filtered, classes_filtered, scores_filtered = self.filter_boxes(
            flattened_boxes, flattened_objectness, flattened_classes_conf, self.args.obj_thresh
        )

        if boxes_filtered is None:
            return None, None, None

        final_boxes, final_classes, final_scores = [], [], []
        unique_classes = np.unique(classes_filtered)

        for cls_idx in unique_classes:
            class_mask = (classes_filtered == cls_idx)
            class_boxes = boxes_filtered[class_mask]
            class_scores = scores_filtered[class_mask]

            keep_indices = self.nms_boxes(class_boxes, class_scores, self.args.nms_thresh)

            if len(keep_indices) > 0:
                final_boxes.append(class_boxes[keep_indices])
                final_classes.append(np.full(len(keep_indices), cls_idx, dtype=np.int32))
                final_scores.append(class_scores[keep_indices])

        if not final_boxes:
            return None, None, None

        final_boxes = np.concatenate(final_boxes)
        final_classes = np.concatenate(final_classes)
        final_scores = np.concatenate(final_scores)

        # 按置信度排序 (最高置信度在前)
        sorted_indices = np.argsort(-final_scores)
        final_boxes = final_boxes[sorted_indices]
        final_classes = final_classes[sorted_indices]
        final_scores = final_scores[sorted_indices]

        return final_boxes, final_classes, final_scores

    def draw_results(self, image: np.ndarray, boxes: Optional[np.ndarray], scores: Optional[np.ndarray], classes: Optional[np.ndarray], centers: Optional[list] = None, delta: Optional[tuple] = None, fps: Optional[float] = None):
        """Draws bounding boxes, class names, scores, centers, delta and FPS on the image."""
        num_boxes = len(boxes) if boxes is not None else 0
        if num_boxes == 0:
            return image

        frame_height, frame_width = image.shape[:2]
        model_w, model_h = self.args.imgsz

        scale_w = frame_width / model_w
        scale_h = frame_height / model_h

        np.random.seed(0)
        colors = [(np.random.randint(0, 256), np.random.randint(0, 256), np.random.randint(0, 256))
                for _ in range(len(self.args.classes))]

        # 绘制图像中心点
        center_img_x, center_img_y = frame_width // 2, frame_height // 2 + 50
        cv2.circle(image, (center_img_x, center_img_y), 8, (0, 0, 255), -1)  # 红色中心点
        
        # 绘制目标中心点和差值线
        if centers:
            for center in centers:
                cx, cy = center
                # 目标中心点 (绿色)
                cv2.circle(image, (int(cx), int(cy)), 5, (0, 255, 0), -1)
                
                # 连接线 (蓝色)
                cv2.line(image, (center_img_x, center_img_y), (int(cx), int(cy)), (255, 0, 0), 2)

        # 绘制坐标差值信息
        if delta:
            dx, dy = delta
            delta_text = f"dX: {dx}, dY: {dy}"
            cv2.putText(image, delta_text, (20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

        # 绘制帧率信息
        if fps is not None:
            fps_text = f"FPS: {fps:.1f}"
            cv2.putText(image, fps_text, (20, 80), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
            
            # 绘制处理时间信息
            if fps > 0:
                time_ms = 1000.0 / fps
                time_text = f"Time: {time_ms:.1f}ms"
                cv2.putText(image, time_text, (20, 120), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

        # 绘制当前模型信息
        model_text = f"Model: {self.current_target_class+1}"
        cv2.putText(image, model_text, (frame_width - 200, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

        # 绘制边界框和标签
        for i in range(num_boxes):
            box, score, cls_idx = boxes[i], scores[i], classes[i]
            x1, y1, x2, y2 = box
            left, top, right, bottom = int(x1 * scale_w), int(y1 * scale_h), int(x2 * scale_w), int(y2 * scale_h)

            left, top = max(0, min(left, frame_width - 1)), max(0, min(top, frame_height - 1))
            right, bottom = max(0, min(right, frame_width - 1)), max(0, min(bottom, frame_height - 1))

            if right <= left or bottom <= top: continue

            class_names = self.args.classes
            if 0 <= cls_idx < len(class_names):
                class_name, color = class_names[cls_idx], colors[cls_idx]
            else:
                class_name, color = f"CLS_ERR:{cls_idx}", (0, 0, 255)

            cv2.rectangle(image, (left, top), (right, bottom), color, 2)
            label = f'{class_name}: {score:.2f}'
            (lw, lh), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            l_top = max(top, lh + 10)
            l_left = left
            l_right = left + lw
            l_bottom = l_top - lh - 10
            if l_right > frame_width: l_left = frame_width - lw
            cv2.rectangle(image, (l_left, l_bottom), (l_right, l_top), color, cv2.FILLED)
            text_color = (0, 0, 0) if sum(color) > 384 else (255, 255, 255)
            cv2.putText(image, label, (l_left, l_top - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)

        return image


    def open_yolo_window(self):
        """Open full-screen display window"""
        cv2.namedWindow(self.output_window_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(
            self.output_window_name,
            cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN
        )
        print("已打开全屏显示窗口")

    def scan(self, display_wait_ms: int = 1) -> list:
        """
        Processes a single frame from the camera, performs YOLO detection,
        calculates delta coordinates, sends them via serial, and displays the result.
        
        Returns:
            List of tuples: (class_name, center_x, center_y, score)
        """
        actual_arrive = False
        # 帧率计算 - 记录开始时间
        start_time = time.time()
        
        # 1. Read Frame
        ret, frame_original = self.cap.read()
        if not ret:
            return []

        # Store a copy for drawing
        frame_to_draw_on = frame_original.copy()

        # 2. Preprocessing
        img_resized = cv2.resize(frame_original, self.args.imgsz, interpolation=cv2.INTER_LINEAR)
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

        if self.args.norm:
            img_input_typed = img_rgb.astype(np.float32) / 255.0
        else:
            img_input_typed = img_rgb.astype(np.uint8)

        if self.args.chw:
            img_input_layout = img_input_typed.transpose(2, 0, 1)
        else:
            img_input_layout = img_input_typed

        img_input = np.expand_dims(img_input_layout, axis=0)

        # 3. RKNN Inference
        try:
            outputs = self.rknn.inference(inputs=[img_input])
        except Exception as e:
            print(f"RKNN推理错误: {e}")
            return []

        # 4. Post-processing
        final_boxes, final_classes, final_scores = self.post_process(outputs)

        # 5. Calculate centers and delta coordinates
        detection_results = []
        centers = []
        frame_height, frame_width = frame_original.shape[:2]
        model_w, model_h = self.args.imgsz
        scale_w = frame_width / model_w
        scale_h = frame_height / model_h
        
        # 计算图像中心点
        center_img_x, center_img_y = frame_width // 2 , frame_height // 2 + 50 
        delta = (0, 0)  # 默认差值

        if final_boxes is not None and final_classes is not None and final_scores is not None:
            target_class_index = self.current_target_class
            target_indices = np.where(final_classes == target_class_index)[0]
            
            if len(target_indices) > 0:
                # 只处理标签为1的目标中置信度最高的一个
                target_scores = final_scores[target_indices]
                max_idx = target_indices[np.argmax(target_scores)]
                
                box = final_boxes[max_idx]
                cls_idx = final_classes[max_idx]
                score = final_scores[max_idx]
                
                # 计算目标中心在原始图像中的坐标
                x1, y1, x2, y2 = box
                center_x = (x1 + x2) / 2.0 * scale_w
                center_y = (y1 + y2) / 2.0 * scale_h
                
                # 计算坐标差值 (dx, dy)
                self.dx = center_x - center_img_x
                self.dy = center_img_y - center_y
                # 存储当前差值
                delta = (int(self.dx), int(self.dy))
                
                # 存储中心点用于绘制
                centers.append((center_x, center_y))
                actual_arrive = pid_tracker.update_tracking(self.dx, self.dy)
                
                # 获取类别名称
                if 0 <= cls_idx < len(self.args.classes):
                    class_name = self.args.classes[cls_idx]
                else:
                    class_name = f"Unknown:{cls_idx}"
                self.detect_num = self.detect_num + 1
                # 添加到结果
                detection_results.append((class_name, center_x, center_y, score))
        # 帧率计算 - 记录结束时间并计算FPS
        end_time = time.time()
        self.total_num = self.total_num + 1
        if self.total_num >= 10:
            print(f"num:{self.detect_num/self.total_num}")
            self.detect_num = 0
            self.total_num = 0
        processing_time = end_time - start_time
        fps = 1.0 / processing_time if processing_time > 0 else 0
        
        # 更新帧率历史记录（可选，用于平滑显示）
        if not hasattr(self, 'fps_history'):
            self.fps_history = []
        
        self.fps_history.append(fps)
        if len(self.fps_history) > 30:  # 保留最近30帧的数据
            self.fps_history.pop(0)
        
        # 计算平均帧率
        avg_fps = sum(self.fps_history) / len(self.fps_history)

        # 6. 绘制结果 (包括中心点、连接线、差值信息和帧率)
        frame_drawn = self.draw_results(frame_to_draw_on, final_boxes, final_scores, final_classes, centers, delta, avg_fps)
        server.send_frame(frame_drawn)
        # 7. 显示结果
        # if not self.args.no_display:
        #     cv2.imshow(self.output_window_name, frame_drawn)
        #     cv2.waitKey(display_wait_ms)

        return detection_results,actual_arrive
    def tank_1_2(self):
        actual_arrive = False
        results = None
        self.current_target_class = 0
        while not actual_arrive:
            results,actual_arrive = self.scan(display_wait_ms=1)
        time.sleep(5)
        self.current_target_class = 1
        actual_arrive = False
        while not actual_arrive:
            results,actual_arrive = self.scan(display_wait_ms=1)
        time.sleep(5)
        self.current_target_class = 2
        actual_arrive = False
        while not actual_arrive:
            results,actual_arrive = self.scan(display_wait_ms=1)
        time.sleep(5)
        self.current_target_class = 3
        actual_arrive = False
        while not actual_arrive:
            results,actual_arrive = self.scan(display_wait_ms=1)
        time.sleep(5)
        self.current_title = 0
        servo_controller.init_servo(1, 0, 2950)
        servo_controller.init_servo(2, 0, 2700)
        pid_tracker.x_current_position = 2950 
        pid_tracker.y_current_position = 2700    

    def tank_1_3(self):
        while self.current_title == 3:
            # print(f"move_state:{servo_controller.read_move_state(1)}")
            # print(f"self.current_target_class:{self.current_target_class}")
            self.scan()
        servo_controller.init_servo(1, 0, 2950)
        servo_controller.init_servo(2, 0, 2700)
        pid_tracker.x_current_position = 2950 
        pid_tracker.y_current_position = 2700        
    def tank_2_1(self):
        actual_arrive = False
        results = None
        self.current_target_class = 1
        while not actual_arrive:
            results,actual_arrive = self.scan(display_wait_ms=1)
        time.sleep(5)
        self.current_target_class = 0
        actual_arrive = False
        while not actual_arrive:
            results,actual_arrive = self.scan(display_wait_ms=1)
        time.sleep(5)
        self.current_target_class = 3
        actual_arrive = False
        while not actual_arrive:
            results,actual_arrive = self.scan(display_wait_ms=1)
        time.sleep(5)
        self.current_target_class = 2
        actual_arrive = False
        while not actual_arrive:
            results,actual_arrive = self.scan(display_wait_ms=1)
        time.sleep(5)
        self.current_title = 0
        servo_controller.init_servo(1, 0, 2950)
        servo_controller.init_servo(2, 0, 2700)   
        pid_tracker.x_current_position = 2950 
        pid_tracker.y_current_position = 2700     
    def tank_2_2(self):
        while self.current_title == 5:
            # print(f"move_state:{servo_controller.read_move_state(1)}")
            # print(f"self.current_target_class:{self.current_target_class}")
            self.scan()
        servo_controller.init_servo(1, 0, 2950)
        servo_controller.init_servo(2, 0, 2700)    
        pid_tracker.x_current_position = 2950 
        pid_tracker.y_current_position = 2700    

    def close(self):
        """Releases resources."""
        # Release camera
        if self.cap and self.cap.isOpened():
            self.cap.release()
            print("摄像头已释放")
            
        # Release RKNN
        if hasattr(self, 'rknn') and self.rknn is not None:
            self.rknn.release()
            print("RKNN已释放")
            
        # Close serial port
        if self.ser and self.ser.is_open:
            self.ser.close()
            print("串口已关闭")
            
        # Close OpenCV windows
        cv2.destroyAllWindows()
        print("OpenCV窗口已关闭")

# Main execution
if __name__ == '__main__':
    servo_controller = None
    # Initialize YOLO scanner with serial communication
    yolo_scanner = YOLORKNNApp()
    servo_controller = STS3032Controller(port='/dev/ttyS4', baudrate=1000000,mode=0)
    pid_tracker = StepperPIDTracker(servo_controller)

    pid_tracker.set_tracking_parameters(
            target_threshold=5,     # 目标锁定阈值
            max_step_size=200,      # 最大步进大小
            min_step_size=1,        # 最小步进大小
            lock_threshold=20,        # 连续锁定阈值
            min_speed=5,
            max_speed=150
        )
    pid_tracker.set_x_position_pid_parameters(kp=2, ki=0.0, kd=0.5)
    pid_tracker.set_x_speed_pid_parameters(kp=50.0,ki=0.2,kd=0.05)

    pid_tracker.set_y_position_pid_parameters(kp=0.18, ki=0.01, kd=0.05)
    pid_tracker.set_y_speed_pid_parameters(kp=50.0,ki=0.2,kd=0.05)


    pid_tracker.set_servo_parameters(speed=0, acc=0)

    # yolo_scanner.open_yolo_window()
    server = StreamServer(port=8080)
    server.run_async()
    try:
        while True:

            # while True:
            #     yolo_scanner.current_target_class = 3
            #     yolo_scanner.scan()
            # Perform detection and send delta coordinates via serial
            # yolo_scanner.tank_1_2()
            # Print results to console
            # if results:
            #     class_name, cx, cy, score = results[0]
            #     dx = cx - (yolo_scanner.cap.get(3) // 2)
            #     dy = (yolo_scanner.cap.get(4) // 2) - cy  # 图像坐标系中y轴向下为正
                # print(f"检测到目标: {class_name} - 置信度: {score:.2f} - 中心坐标: ({cx:.1f}, {cy:.1f}) - 差值: (ΔX={dx:.1f}, ΔY={dy:.1f})"
            while yolo_scanner.current_title == 0:
                time.sleep(0.01)  # 避免CPU占用过高
            if(yolo_scanner.current_title == 2):
                yolo_scanner.tank_1_2()    
            if(yolo_scanner.current_title == 3):
                yolo_scanner.tank_1_3()      
            if(yolo_scanner.current_title == 4):
                yolo_scanner.tank_2_1()
            if(yolo_scanner.current_title == 5):
                yolo_scanner.tank_2_2()   
            # yolo_scanner.scan()
            # Exit on ESC key
            if cv2.waitKey(1) & 0xFF == 27:
                break
                
    except KeyboardInterrupt:
        print("\n程序已停止")
    finally:
        yolo_scanner.close()