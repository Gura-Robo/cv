import serial
import time
import cv2

from module.decode import BarcodeScanner
from module.yolo  import YOLORKNNApp
from module.follower import BoundaryFollower

# 打开摄像头（设备索引 0，可根据需要调整）
cap = cv2.VideoCapture(1)

# 设置较高分辨率（前提是摄像头支持该分辨率）
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 640)

# 新增白平衡和增益设置（具体参数需要根据实际设备调试）
cap.set(cv2.CAP_PROP_AUTO_WB, 0)          # 关闭自动白平衡
cap.set(cv2.CAP_PROP_WB_TEMPERATURE, 6500) # 设置色温（6500为日光白平衡）
cap.set(cv2.CAP_PROP_GAIN, 80)            # 增加增益提升亮度

# 调整后的参数设置
cap.set(cv2.CAP_PROP_BRIGHTNESS, 130)     # 适当降低亮度参数
cap.set(cv2.CAP_PROP_CONTRAST, 70)        # 增加对比度
cap.set(cv2.CAP_PROP_SATURATION, 90)      # 增加饱和度
cap.set(cv2.CAP_PROP_EXPOSURE, -2)        # 降低曝光值

# 串口初始化（根据你的设备改端口和波特率）
ser = serial.Serial("/dev/ttyS7", baudrate=115200, timeout=1)
yolo_scanner = YOLORKNNApp(cap)
follower = BoundaryFollower(cap)
cmd = ""
try:
    print("等待串口命令… 示例命令：SCAN, DETECT, TRACK, QUIT")
    while True:
        time.sleep(0.5)
        if ser.in_waiting:
            cmd = ser.readline().decode().strip()
        if not cmd:
            continue

        if cmd == "StartCoderScan":
            decoder = BarcodeScanner(cap)
            while cmd != "StopScan":
                code = decoder.scan()
                reply = code or "NONE"
                if reply != "NONE":
                    ser.write(f"{reply}\n".encode())
                if ser.in_waiting:
                    cmd = ser.readline().decode().strip()
            decoder.close()
            del decoder


        elif cmd == "StartYoloScan":
            # 1. 打开（并立即切换到）全屏窗口
            yolo_scanner.open_yolo_window()
            while cmd != "StopScan":
                detected_objects = yolo_scanner.scan(display_wait_ms=1)
                reply = ",".join(detected_objects) or "NONE"
                if reply != "NONE":
                    ser.write(f"{reply}\n".encode())
                if ser.in_waiting:
                    cmd = ser.readline().decode().strip()
            yolo_scanner.close()


        elif cmd == "StartFollower":
            follower.Open_Follow_Window()
            while cmd != "StopFollower":
                steer , red_center_x = follower.Start_Follow()
                reply = steer or "NONE"
                if reply != "NONE":
                    ser.write(f"{reply}\n".encode())
                reply = red_center_x or "NONE"
                if reply != "NONE":
                    ser.write(f"DetectGreen\n".encode())
                if ser.in_waiting:
                    cmd = ser.readline().decode().strip()
            follower.close()
    #     elif cmd == "TRACK":
    #         # 连续追踪一段时间
    #         cap = cv2.VideoCapture(0)
    #         start = time.time()
    #         while time.time() - start < 5:  # track 5 秒
    #             ret, frame = cap.read()
    #             if not ret:
    #                 break
    #             vis, steer, lat = follower.process(frame)
    #             # 这里你可以把 steer/lat 发送回去
    #             ser.write(f"TRACK:{steer:.2f},{lat:.2f}\n".encode())
    #         cap.release()

    #     elif cmd == "QUIT":
    #         ser.write(b"BYE\n")
    #         break

    #     else:
    #         ser.write(b"UNKNOWN_CMD\n")

except KeyboardInterrupt:
    print("检测到Ctrl+C,准备退出...")
finally:
    ser.close()
    cap.release()
    yolo_scanner.release()
    print("退出。")
