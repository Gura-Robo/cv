import cv2
import numpy as np
from pyzbar.pyzbar import decode

class BarcodeScanner:
    def __init__(self, cap, width=1280, height=720, window_name="扫码"):
        self.cap = cap
        self.width = width
        self.height = height
        self.window_name = window_name

        cv2.namedWindow(self.window_name, cv2.WINDOW_FULLSCREEN)
    def close(self):
        """
        销毁所有扫码相关的窗口，供外部在退出扫码模式时调用
        """
        cv2.destroyWindow(self.window_name)
    def scan(self, timeout_ms=1000, quit_key='q', flush_frames=5):
        # 丢帧
        result = None

        ret, frame = self.cap.read()
        if not ret:
            return None
        frame = cv2.flip(frame,-1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        codes = decode(gray)
        if codes:
            code = codes[0]
            pts = np.array([(p.x, p.y) for p in code.polygon], np.int32)
            cv2.polylines(frame, [pts], True, (0, 255, 0), 2)
            result = code.data.decode('utf-8')
            cv2.putText(frame, result, tuple(pts[0]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow(self.window_name, frame)
            cv2.waitKey(timeout_ms)
            for _ in range(flush_frames):
                self.cap.grab()
            return result

        cv2.imshow(self.window_name, frame)
        cv2.waitKey(1)

        return None

if __name__ == '__main__':
    # 外部打开摄像头
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        raise RuntimeError("无法打开摄像头 (ID=0)")

    scanner = BarcodeScanner(cap, width=1280, height=720, window_name="扫码")
    try:
        data = scanner.scan()
        if data:
            print(f"扫描结果: {data}")
        else:
            print("未扫描到任何条码／二维码。")
    finally:
        cap.release()
