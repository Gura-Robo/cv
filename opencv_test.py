import cv2

def main():
    # 打开默认摄像头（0 为第一个摄像头）
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("无法打开摄像头")
        return

    print("按 'q' 键退出")
    while True:
        # 读取一帧
        ret, frame = cap.read()
        if not ret:
            print("无法接收帧，退出中...")
            break

        # 显示帧
        cv2.imshow('Camera Test', frame)

        # 按 q 键退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 释放摄像头并关闭窗口
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()

