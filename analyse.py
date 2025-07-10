import cv2
import numpy as np

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT,640)
# … 其他相机参数
cv2.namedWindow('image',   cv2.WINDOW_NORMAL)
cv2.resizeWindow('image', 400,400)
# 创建调参窗口与滑
cv2.createTrackbar('H low',  'image', 35, 255, lambda v: None)
cv2.createTrackbar('H high', 'image', 90, 255, lambda v: None)
cv2.createTrackbar('S low',  'image', 43, 255, lambda v: None)
cv2.createTrackbar('S high', 'image',255, 255,lambda v: None)
cv2.createTrackbar('V low',  'image', 35, 255, lambda v: None)
cv2.createTrackbar('V high', 'image',255, 255,lambda v: None)


cv2.namedWindow('mask',    cv2.WINDOW_NORMAL)
cv2.resizeWindow('mask', 600,600)
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, -1)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # 通过滑块实时获取阈值
    h_low = cv2.getTrackbarPos('H low',  'image')
    h_high= cv2.getTrackbarPos('H high', 'image')
    s_low = cv2.getTrackbarPos('S low',  'image')
    s_high= cv2.getTrackbarPos('S high', 'image')
    v_low = cv2.getTrackbarPos('V low',  'image')
    v_high= cv2.getTrackbarPos('V high', 'image')

    hsv_low  = np.array([h_low,  s_low,  v_low])
    hsv_high = np.array([h_high, s_high, v_high])

    mask = cv2.inRange(hsv, hsv_low, hsv_high)

    # 同时显示原图和掩膜
    cv2.imshow('image', frame)
    cv2.imshow('mask',  mask)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
