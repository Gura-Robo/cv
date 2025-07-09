import cv2
import os

# 打开摄像头
cap = cv2.VideoCapture(1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 640)

if not cap.isOpened():
    print("无法打开摄像头")
    exit()

cv2.namedWindow("capture", cv2.WINDOW_NORMAL)
cv2.resizeWindow("capture", 800, 600)

# 输出目录
output_dir = "frames"
os.makedirs(output_dir, exist_ok=True)

frame_idx = 0
# 用于闪烁提示保存成功
save_flash_counter = 0  # 计数器，大于0时显示“Saved!”

while True:
    ret, frame = cap.read()
    if not ret:
        print("无法获取视频帧")
        break

    # 强制 resize 到 640×640
    frame = cv2.resize(frame, (640, 640), interpolation=cv2.INTER_LINEAR)

    # 水平翻转（去镜像）
    display_frame = cv2.flip(frame, 1)
    display_frame = cv2.flip(display_frame, 1)


    # 等待键盘输入
    key = cv2.waitKey(1) & 0xFF

    if key == ord(' '):  # 按下空格键时保存当前帧
        fname = os.path.join(output_dir, f"frame_{frame_idx:05d}.jpg")
        cv2.imwrite(fname, display_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        print(f"Saved: {fname}")
        frame_idx += 1
        save_flash_counter = 30  # 大约闪烁30帧

    elif key == ord('q'):  # 按 q 键退出
        print("退出程序")
        break
    shape = display_frame.shape
    cv2.line(display_frame, (0,0),shape[:2], color=[0, 0, 250], thickness=2)
    cv2.line(display_frame, (shape[1], 0), (0, shape[0]), color=[0, 0, 250], thickness=2)
    # 在画面上叠加提示文字
    font = cv2.FONT_HERSHEY_SIMPLEX
    if save_flash_counter > 0:
        cv2.putText(display_frame, "Saved!",
                    (10, 30), font, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
        save_flash_counter -= 1
    else:
        cv2.putText(display_frame, "Press SPACE to save | Q to quit",
                    (10, 30), font, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            # 显示画面
    cv2.imshow("capture", display_frame)
# 清理
cap.release()
cv2.destroyAllWindows()
