#!/usr/bin/python3
import cv2
import os

def read_and_print_image_info(filename, flag, flag_name):
    """读取图像并打印信息"""
    if not os.path.exists(filename):
        print(f"Error: File '{filename}' not found!")
        return
    
    im = cv2.imread(filename, flag)
    if im is None:
        print(f"Error: Could not read image with flag {flag_name}")
        return
    
    print(f"flags: {flag_name}")
    print(f"Size {im.shape}, type {im.dtype}\n")

# 图像文件名
filename = "earth-16-bit-per-channel.png"

# 测试不同的读取标志
flags_to_test = [
    (cv2.IMREAD_GRAYSCALE, "cv2.IMREAD_GRAYSCALE"),
    (cv2.IMREAD_COLOR, "cv2.IMREAD_COLOR"),
    (cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH, "cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH"),
    (cv2.IMREAD_UNCHANGED, "cv2.IMREAD_UNCHANGED")
]

for flag, flag_name in flags_to_test:
    read_and_print_image_info(filename, flag, flag_name)
