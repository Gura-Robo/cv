import cv2
import numpy as np
import time
import argparse
from pathlib import Path
from typing import Tuple, List, Optional, Union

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
DEFAULT_MODEL_PATH = 'model/best.rknn'
DEFAULT_IMG_SIZE = (640, 640)
DEFAULT_CLASSES = ('Cleanser', 'Battery', 'ExplosiveSalt', 'OvenRoll', 'RedBull', 'Cola')
DEFAULT_INPUT_FORMAT_IS_CHW = False
DEFAULT_INPUT_NEEDS_NORM = False
DEFAULT_OBJ_THRESH = 0.17
DEFAULT_NMS_THRESH = 0.45
DEFAULT_VIDEO_SOURCE = '0' # Use string '0' for webcam default

class YOLORKNNApp:
    """YOLOv8 RKNN Inference Application Encapsulated in a Class"""
    def __init__(self,cap = cv2.VideoCapture(1)):
        # --- Parse Arguments ---
        self.cap = cap
        self.output_window_name = "YoloScan"
        self.args = self.parse_args() # Call the static method to get args
        self.OBJ_CLASS_NUM = len(self.args.classes) # Calculate once

        # --- Print Configuration ---
        print("-" * 30)
        print("运行配置:")
        print(f"  模型路径: {self.args.model}")
        print(f"  输入尺寸 (W, H): {self.args.imgsz}")
        print(f"  类别数量: {self.OBJ_CLASS_NUM}")
        print(f"  类别名称: {self.args.classes}")
        print(f"  输入格式 CHW: {self.args.chw}")
        print(f"  输入需要归一化 [0,1]: {self.args.norm}")
        print(f"  目标置信度阈值: {self.args.obj_thresh}")
        print(f"  NMS 阈值: {self.args.nms_thresh}")
        print(f"  视频/图像输入: {self.args.input}")
        print(f"  输出路径: {self.args.output if self.args.output else '仅显示'}")
        print(f"  RKNN 详细日志: {self.args.verbose_rknn}")
        print(f"  强制使用 NumPy DFL: {self.args.use_numpy_dfl}")
        print(f"  禁用显示窗口: {self.args.no_display}")
        print("-" * 30)

        # --- Initialize RKNN ---
        print('--> 初始化 RKNNLite...')
        self.rknn = RKNNLite(verbose=self.args.verbose_rknn) # Use self.args

        print(f'--> 加载 RKNN 模型: {self.args.model}') # Use self.args
        ret = self.rknn.load_rknn(self.args.model) # Use self.args
        if ret != 0:
            print(f'[错误] 加载 RKNN 模型失败: {self.args.model}. 错误码: {ret}') # Use self.args
            self.rknn.release()
            exit(ret)
        print('    模型加载成功。')

        print('--> 初始化 RKNN 运行环境...')
        # Consider target NPU core if needed: core_mask=RKNNLite.NPU_CORE_0
        ret = self.rknn.init_runtime(async_mode=False) # Keep async_mode=False for simplicity
        if ret != 0:
            print(f'[错误] 初始化 RKNN 运行环境失败. 错误码: {ret}')
            self.rknn.release()
            exit(ret)
        print('    运行环境初始化成功。')

        # --- Determine Input Type ---
        input_path = self.args.input # Use self.args
        self.is_video = False
        self.is_webcam = False
        self.is_image = False
        self.input_source = None # Initialize attribute

        if input_path.isdigit(): # Check if it's a number (likely webcam index)
            self.is_webcam = True
            self.input_source = int(input_path)
            print(f"--> 输入类型: Webcam ({self.input_source})")
        else:
            input_path_obj = Path(input_path)
            if not input_path_obj.exists():
                print(f"[错误] 输入路径不存在: {input_path}")
                self.rknn.release()
                exit(1)
            if input_path_obj.is_file():
                # Basic check for common image/video extensions
                img_ext = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
                vid_ext = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']
                if input_path_obj.suffix.lower() in img_ext:
                    self.is_image = True
                    self.input_source = str(input_path_obj)
                    print(f"--> 输入类型: Image ({self.input_source})")
                elif input_path_obj.suffix.lower() in vid_ext:
                    self.is_video = True
                    self.input_source = str(input_path_obj)
                    print(f"--> 输入类型: Video File ({self.input_source})")
                else:
                    print(f"[错误] 不支持的文件类型: {input_path_obj.suffix}. 请提供图像或视频文件，或摄像头索引。")
                    self.rknn.release()
                    exit(1)
            else:
                 print(f"[错误] 输入路径不是有效的文件或摄像头索引: {input_path}")
                 self.rknn.release()
                 exit(1)

        # --- Processing Loop Variables (Initialize here, use in run) ---
        self.frame_count = 0
        self.total_inference_time = 0
        self.total_postprocess_time = 0
        self.total_preprocess_time = 0
        self.display_fps_info = "FPS: N/A"
        self.loop_start_time = time.time() # Initialize timer

        print("\n--> 初始化完成, 准备开始处理...\n")

    @staticmethod # Keep parse_args static as it's called before instance exists
    def parse_args():
        """Parses command-line arguments."""
        parser = argparse.ArgumentParser(description="YOLOv8 RKNN Inference Script")

        parser.add_argument('--model', type=str, default=DEFAULT_MODEL_PATH,
                            help=f"Path to the RKNN model file (default: {DEFAULT_MODEL_PATH})")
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
                            help="Enable verbose logging for RKNNLite initialization and inference.")
        parser.add_argument('--no-display', action='store_true',
                            help="Do not display the output window (useful when saving or running headless).")
        parser.add_argument('--use-numpy-dfl', action='store_true',
                            help="Force using the NumPy implementation for DFL, even if PyTorch is available.")

        args = parser.parse_args()

        # Post-process args
        try:
            img_size_parts = list(map(int, args.imgsz.split(',')))
            if len(img_size_parts) != 2:
                raise ValueError("Image size must be W,H")
            args.imgsz = tuple(img_size_parts) # Store as (W, H) tuple
        except ValueError as e:
            parser.error(f"Invalid --imgsz format: {args.imgsz}. Error: {e}")

        args.classes = tuple(c.strip() for c in args.classes.split(',') if c.strip())
        if not args.classes:
             parser.error("No class names provided in --classes.")

        args.use_numpy_dfl = args.use_numpy_dfl or not _TORCH_AVAILABLE

        return args

    # --- Methods converted from Helper Functions ---
    # IMPORTANT: Add 'self' as the first argument to these methods
    # unless they don't need access to instance attributes (use @staticmethod)

    # --- Official Post-processing Functions (Adapted) ---
    # These functions often don't need 'self', so @staticmethod is suitable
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
        return boxes[_mask], classes[_mask], class_max_scores[_mask] # Return class score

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

    @staticmethod # Doesn't need self, but needs global _TORCH_AVAILABLE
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

    # box_process uses dfl, which is static, so it can be static too
    @staticmethod
    def box_process(position: np.ndarray, grid_h: int, grid_w: int, stride_h: float, stride_w: float, use_numpy_dfl: bool) -> np.ndarray:
        """Decodes box coordinates from a single detection head's DFL output."""
        col, row = np.meshgrid(np.arange(grid_w), np.arange(grid_h))
        grid = np.stack((col, row), axis=0)[np.newaxis, ...]
        decoded_dist = YOLORKNNApp.dfl(position, use_numpy_dfl) # Call static method explicitly
        center_x = grid[:, 0:1, ...] + 0.5
        center_y = grid[:, 1:2, ...] + 0.5
        dist_l, dist_t, dist_r, dist_b = np.split(decoded_dist, 4, axis=1)
        x1 = (center_x - dist_l) * stride_w
        y1 = (center_y - dist_t) * stride_h
        x2 = (center_x + dist_r) * stride_w
        y2 = (center_y + dist_b) * stride_h
        return np.concatenate((x1, y1, x2, y2), axis=1)

    # post_process needs instance attributes like imgsz, obj_thresh, etc.
    # It also calls static methods filter_boxes, box_process, nms_boxes
    def post_process(self, rknn_outputs: List[np.ndarray]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """Performs post-processing on YOLOv8 RKNN outputs."""
        print(f"--- [Debug] Entering Post-processing ---") # Keep debug prints
        print(f"  [Debug] Received {len(rknn_outputs)} RKNN output tensors.")

        if not rknn_outputs or len(rknn_outputs) % 3 != 0:
            print(f"[Error] Invalid number of RKNN outputs ({len(rknn_outputs)}). Expected multiple of 3.")
            print(f"--- [Debug] Exiting Post-processing (Invalid input) ---")
            return None, None, None

        num_heads = len(rknn_outputs) // 3
        print(f"  [Debug] Detected {num_heads} detection heads.")

        all_boxes, all_classes_conf, all_obj_conf = [], [], []
        input_w, input_h = self.args.imgsz # Use instance attribute

        for i in range(num_heads):
            box_tensor, class_tensor, obj_tensor = rknn_outputs[i*3 : (i+1)*3]

            print(f"  [Debug] Processing head {i}:")
            print(f"    Box shape {box_tensor.shape}, Class shape {class_tensor.shape}, Obj shape {obj_tensor.shape}")

            if not (box_tensor.ndim == 4 and class_tensor.ndim == 4 and obj_tensor.ndim == 4 and
                    box_tensor.shape[0] == 1 and class_tensor.shape[0] == 1 and obj_tensor.shape[0] == 1):
                print(f"[Error] Head {i}: Invalid tensor dimensions.")
                print(f"--- [Debug] Exiting Post-processing (Invalid tensor dims) ---")
                return None, None, None

            if class_tensor.shape[1] != self.OBJ_CLASS_NUM: # Use instance attribute
                 print(f"[Error] Head {i}: Class tensor channels mismatch! Model ({class_tensor.shape[1]}) != Config ({self.OBJ_CLASS_NUM}). Check --classes.")
                 print(f"--- [Debug] Exiting Post-processing (Class mismatch) ---")
                 return None, None, None

            _, _, grid_h, grid_w = box_tensor.shape
            if grid_h <= 0 or grid_w <= 0:
                 print(f"[Error] Head {i}: Invalid grid size ({grid_h}x{grid_w}).")
                 print(f"--- [Debug] Exiting Post-processing (Invalid grid size) ---")
                 return None, None, None

            stride_h, stride_w = input_h / grid_h, input_w / grid_w

            # Call static method box_process
            decoded_boxes = self.box_process(box_tensor, grid_h, grid_w, stride_h, stride_w, self.args.use_numpy_dfl) # Use instance attribute
            all_boxes.append(decoded_boxes)
            all_classes_conf.append(class_tensor)
            all_obj_conf.append(obj_tensor)

        print(f"  [Debug] Flattening and concatenating tensors...")
        def flatten_tensor(tensor: np.ndarray) -> np.ndarray:
            return tensor.transpose(0, 2, 3, 1).reshape(-1, tensor.shape[1])

        try:
            # Use list comprehension and reshape for boxes
            flattened_boxes = np.concatenate([b.transpose(0, 2, 3, 1).reshape(-1, 4) for b in all_boxes], axis=0)
            flattened_classes_conf = np.concatenate([flatten_tensor(c) for c in all_classes_conf], axis=0)
            # Objectness needs careful handling (1, 1, H, W) -> (H*W,)
            flattened_objectness = np.concatenate([o.transpose(0, 2, 3, 1).reshape(-1) for o in all_obj_conf], axis=0) # Reshape to (N,)
        except ValueError as e:
            print(f"[Error] Failed to concatenate tensors across heads: {e}")
            print("  Check if all heads produced valid outputs and compatible flattened dimensions.")
            print(f"--- [Debug] Exiting Post-processing (Concatenation error) ---")
            return None, None, None

        print(f"--- [Debug] After Flattening ---")
        print(f"  Flattened Boxes shape: {flattened_boxes.shape}")
        print(f"  Flattened Class Conf shape: {flattened_classes_conf.shape}")
        print(f"  Flattened Objectness shape: {flattened_objectness.shape}") # Should be (N,)

        print(f"--- [Debug] Applying Confidence Filter (Thresh = {self.args.obj_thresh}) ---") # Use instance attribute
        # Call static method filter_boxes
        boxes_filtered, classes_filtered, scores_filtered = self.filter_boxes(
            flattened_boxes, flattened_objectness, flattened_classes_conf, self.args.obj_thresh # Use instance attribute
        )

        if boxes_filtered is None:
            print("  [Debug] No boxes passed confidence threshold.")
            print(f"--- [Debug] Exiting Post-processing (No results after filter) ---")
            return None, None, None

        print(f"  [Debug] Boxes remaining after confidence filter: {len(boxes_filtered)}")

        final_boxes, final_classes, final_scores = [], [], []
        unique_classes = np.unique(classes_filtered)

        print(f"--- [Debug] Applying NMS (Thresh = {self.args.nms_thresh}) ---") # Use instance attribute
        print(f"  [Debug] Processing {len(unique_classes)} unique classes for NMS.")

        for cls_idx in unique_classes:
            class_mask = (classes_filtered == cls_idx)
            class_boxes = boxes_filtered[class_mask]
            class_scores = scores_filtered[class_mask]

            # Call static method nms_boxes
            keep_indices = self.nms_boxes(class_boxes, class_scores, self.args.nms_thresh) # Use instance attribute

            if len(keep_indices) > 0:
                final_boxes.append(class_boxes[keep_indices])
                final_classes.append(np.full(len(keep_indices), cls_idx, dtype=np.int32))
                final_scores.append(class_scores[keep_indices])
                print(f"    [Debug] NMS Class {cls_idx}: Kept {len(keep_indices)} / {len(class_boxes)}")

        if not final_boxes:
            print("  [Debug] No boxes remaining after NMS.")
            print(f"--- [Debug] Exiting Post-processing (No results after NMS) ---")
            return None, None, None

        print("  [Debug] Concatenating final results after NMS...")
        final_boxes = np.concatenate(final_boxes)
        final_classes = np.concatenate(final_classes)
        final_scores = np.concatenate(final_scores)

        print("--- [Debug] Post-processing Final Results ---")
        print(f"  Found {len(final_boxes)} final detections.")
        print(f"--- [Debug] Exiting Post-processing ---")

        return final_boxes, final_classes, final_scores


    # draw_results needs instance attributes like classes, imgsz
    def draw_results(self, image: np.ndarray, boxes: Optional[np.ndarray], scores: Optional[np.ndarray], classes: Optional[np.ndarray]):
        """Draws bounding boxes, class names, and scores on the image."""
        num_boxes = len(boxes) if boxes is not None else 0
        if num_boxes == 0:
            return image# Return image unmodified if nothing to draw

        frame_height, frame_width = image.shape[:2]
        model_w, model_h = self.args.imgsz # Use instance attribute

        scale_w = frame_width / model_w
        scale_h = frame_height / model_h

        np.random.seed(0)
        colors = [(np.random.randint(0, 256), np.random.randint(0, 256), np.random.randint(0, 256))
                  for _ in range(len(self.args.classes))] # Use instance attribute

        for i in range(num_boxes):
            box, score, cls_idx = boxes[i], scores[i], classes[i]
            x1, y1, x2, y2 = box
            left, top, right, bottom = int(x1 * scale_w), int(y1 * scale_h), int(x2 * scale_w), int(y2 * scale_h)

            left, top = max(0, min(left, frame_width - 1)), max(0, min(top, frame_height - 1))
            right, bottom = max(0, min(right, frame_width - 1)), max(0, min(bottom, frame_height - 1))

            if right <= left or bottom <= top: continue

            class_names = self.args.classes # Use instance attribute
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

        # Return the modified image (important!)
        return image
    def open_yolo_window(self):
        # 1. 创建一个可调整大小的窗口
        cv2.namedWindow(self.output_window_name, cv2.WINDOW_NORMAL)
        # 2. 再设置它为全屏
        cv2.setWindowProperty(
            self.output_window_name,
            cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN
        )

    # --- Main Execution Logic ---
    def scan(self, display_wait_ms: int = 1) -> Optional[List[str]]:
        """
        Processes a single frame from the camera, performs YOLO detection,
        displays the result, and returns a list of detected class names.

        Args:
            display_wait_ms: Milliseconds to wait for cv2.waitKey() after display.

        Returns:
            A list of strings containing the names of detected classes,
            or an empty list if no objects are detected or an error occurs.
            Returns None if the camera cannot be read.
        """
        # 1. Check Camera
        if not self.cap or not self.cap.isOpened():
            print("[Error] Camera not initialized or opened in scan().")
            return None # Indicate camera failure

        # 2. Read Frame
        ret, frame_original = self.cap.read()
        if not ret:
            print("[Warning] Failed to read frame from camera.")
            return None # Indicate read failure
        # frame_original = cv2.flip(frame_original,-1)
        # Optional flip (if needed for your camera)
        # frame_original = cv2.flip(frame_original, -1)

        # --- Store a copy for drawing later ---
        frame_to_draw_on = frame_original.copy()

        # 3. Preprocessing
        prep_start = time.time()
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
        prep_time = time.time() - prep_start

        # 4. RKNN Inference
        inf_start = time.time()
        try:
            outputs = self.rknn.inference(inputs=[img_input])
        except Exception as e:
            print(f"[Error] RKNN Inference failed: {e}")
            # Display the original frame even on error
            if not self.args.no_display:
                cv2.putText(frame_to_draw_on, "Inference Error", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.imshow(self.output_window_name, frame_to_draw_on)
                cv2.waitKey(display_wait_ms)
            return [] # Return empty list on inference error
        inf_time = time.time() - inf_start

        # 5. Post-processing
        post_start = time.time()
        final_boxes, final_classes, final_scores = self.post_process(outputs)
        post_time = time.time() - post_start

        # 6. Draw Results
        frame_drawn = self.draw_results(frame_to_draw_on, final_boxes, final_scores, final_classes)

        # --- Optional: Add simple timing info ---
        total_time_ms = prep_time + inf_time + post_time
        fps = 1.0 / total_time_ms
        timing_info = f"Scan: {fps:.1f}ms"
        cv2.putText(frame_drawn, timing_info, (10, frame_drawn.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)


        cv2.imshow(self.output_window_name, frame_drawn)
        key = cv2.waitKey(display_wait_ms)
        # You could return the key if the external loop needs it: return detected_names, key
        # For now, just handle display refresh

        # 8. Prepare and Return Detected Class Names
        detected_class_names = []
        if final_classes is not None:
            for cls_idx in final_classes:
                if 0 <= cls_idx < len(self.args.classes):
                    detected_class_names.append(self.args.classes[cls_idx])
                else:
                    detected_class_names.append(f"Unknown:{cls_idx}") # Handle potential errors
            for _ in range(20):
                self.cap.grab()        
        return detected_class_names 

    def close(self):
        """Releases resources."""
        print("\n" + "-" * 30)
        print("Releasing resources...")
        cv2.destroyAllWindows()
        print("  OpenCV windows closed.")
        print("Done.")
    
    def release(self):
        self.rknn.release() 

if __name__ == '__main__':
    # --- Initialize Serial (Example) ---
    # try:
    #     ser = serial.Serial('/dev/ttyACM0', 9600, timeout=0.1) # Adjust port and baudrate
    #     print("Serial port opened.")
    # except Exception as e:
    #     print(f"Error opening serial port: {e}")
    #     ser = None
    #     exit(1) # Exit if serial is required

    # --- Initialize YOLO Scanner ---
    yolo_scanner = None # Initialize to None
    try:
        yolo_scanner = YOLORKNNApp()
    except SystemExit: # Catch exit() calls from init if errors occur
        print("Failed to initialize YOLORKNNApp.")
        # if ser and ser.is_open: ser.close()
        exit(1)
    except Exception as e:
        print(f"An unexpected error occurred during YOLORKNNApp initialization: {e}")
        # if ser and ser.is_open: ser.close()
        exit(1)


    # --- Main Control Loop (Example) ---
    print("\nStarting main control loop (Example - no serial). Press Ctrl+C to exit.")
    cmd = "StartYoloScan" # Start immediately for testing
    running = True

    try:
        while running:
            # --- Mock Serial Read (replace with actual ser.readline()) ---
            # if ser and ser.in_waiting:
            #     line = ser.readline().decode().strip()
            #     if line:
            #         cmd = line
            #         print(f"Received command: {cmd}")
            # else:
            #     # Keep previous command if nothing new received
            #     pass

            # --- Command Handling ---
            if cmd == "StartYoloScan":
                if yolo_scanner:
                    detected_objects = yolo_scanner.scan(display_wait_ms=10) # Call scan

                    if detected_objects is None:
                        print("Camera read error, stopping.")
                        cmd = "StopScan" # Stop on camera error
                        continue

                    if detected_objects: # Check if the list is not empty
                        # Decide how to format the reply. Join with comma? Take first?
                        reply = ",".join(detected_objects) # Example: "Cola,RedBull"
                        print(f"  Detected: {reply}")
                        # --- Mock Serial Write ---
                        # if ser:
                        #     ser.write(f"{reply}\n".encode())
                    else:
                        # Optional: Send "NONE" or nothing if no detection
                        reply = "NONE"
                        print(f"  Detected: {reply}")
                        # if ser:
                        #     ser.write(f"{reply}\n".encode())
                else:
                    print("YOLO scanner not initialized.")
                    cmd = "StopScan" # Stop if scanner failed to init


            elif cmd == "StopScan":
                print("Stopping scan...")
                running = False # Exit the while loop

            # Add other command handling here if needed (e.g., StartCoderScan)

            # Small delay to prevent high CPU usage if no serial input
            time.sleep(0.01)

    except KeyboardInterrupt:
        print("\nCtrl+C pressed. Exiting.")
    finally:
        # --- Cleanup ---
        if yolo_scanner:
            yolo_scanner.cleanup()
        # if ser and ser.is_open:
        #     ser.close()
        #     print("Serial port closed.")
        print("Application finished.")
