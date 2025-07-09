import cv2
import numpy as np
import os
from typing import Dict, List, Tuple, Optional

class LetterRecognizer:
    def __init__(self, template_path: str = "templates"):
        """
        初始化字母识别器
        :param template_path: 模板图片存放路径
        """
        self.templates = {}
        self.template_path = template_path
        self.load_templates()
        
    def load_templates(self):
        """加载字母模板"""
        letters = ['A', 'B', 'C', 'D']
        
        # 如果有现成的模板图片git
        if os.path.exists(self.template_path):
            for letter in letters:
                template_file = os.path.join(self.template_path, f"{letter}.png")
                if os.path.exists(template_file):
                    template = cv2.imread(template_file, cv2.IMREAD_GRAYSCALE)
                    self.templates[letter] = template
        
        # 如果没有模板，创建简单的模板（实际使用时建议用真实拍摄的模板）
        if not self.templates:
            self.create_default_templates()
    
    def create_default_templates(self):
        """创建默认模板（示例用，实际使用时建议用真实模板）"""
        # 这里只是示例，实际使用时应该用真实拍摄的字母图片作为模板
        template_size = (50, 50)
        
        # 创建简单的字母模板（实际应用中替换为真实模板）
        for letter in ['A', 'B', 'C', 'D']:
            template = np.zeros(template_size, dtype=np.uint8)
            # 在实际应用中，这里应该是加载真实的字母图片
            cv2.putText(template, letter, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, 255, 2)
            self.templates[letter] = template
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        图像预处理
        :param image: 输入图像
        :return: 预处理后的二值图像
        """
        # 转换为灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # 高斯滤波降噪
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        
        # 自适应阈值二值化（针对白色背景）
        binary = cv2.adaptiveThreshold(
            blurred, 255, 
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY_INV, 
            11, 2
        )
        
        # 形态学处理，连接断开的部分
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        return binary
    
    def find_letter_contours(self, binary_image: np.ndarray) -> List[Tuple]:
        """
        寻找字母轮廓
        :param binary_image: 二值图像
        :return: 字母轮廓列表
        """
        # 寻找轮廓
        cv2.imshow('binary', binary_image)
        contours, _ = cv2.findContours(
            binary_image, 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        letter_contours = []
        
        for contour in contours:
            # 计算轮廓面积
            area = cv2.contourArea(contour)
            
            # 过滤太小或太大的轮廓
            if 100 < area < 5000:
                # 获取边界矩形
                x, y, w, h = cv2.boundingRect(contour)
                
                # 计算长宽比
                aspect_ratio = w / h
                
                # 过滤不合理的长宽比
                if 0.2 < aspect_ratio < 3.0:
                    letter_contours.append((x, y, w, h, contour))
        
        # 按x坐标排序（从左到右）
        letter_contours.sort(key=lambda x: x[0])
        
        return letter_contours
    
    def template_matching(self, roi: np.ndarray, threshold: float = 0.6) -> Optional[str]:
        """
        模板匹配识别字母
        :param roi: 感兴趣区域
        :param threshold: 匹配阈值
        :return: 识别出的字母
        """
        best_match = None
        best_score = 0
        
        # 对ROI进行预处理
        if len(roi.shape) == 3:
            roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        else:
            roi_gray = roi
        
        # 二值化ROI
        _, roi_binary = cv2.threshold(roi_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        for letter, template in self.templates.items():
            # 多尺度匹配
            scales = [0.6, 0.8, 1.0, 1.2, 1.4]
            
            for scale in scales:
                # 缩放模板
                template_height, template_width = template.shape
                new_width = int(template_width * scale)
                new_height = int(template_height * scale)
                
                if new_width > 0 and new_height > 0:
                    scaled_template = cv2.resize(template, (new_width, new_height))
                    
                    # 如果模板比ROI大，跳过
                    if scaled_template.shape[0] > roi_binary.shape[0] or scaled_template.shape[1] > roi_binary.shape[1]:
                        continue
                    
                    # 模板匹配
                    result = cv2.matchTemplate(roi_binary, scaled_template, cv2.TM_CCOEFF_NORMED)
                    _, max_val, _, _ = cv2.minMaxLoc(result)
                    
                    if max_val > best_score:
                        best_score = max_val
                        best_match = letter
        
        return best_match if best_score > threshold else None
    
    def recognize_letters(self, image: np.ndarray) -> List[Dict]:
        """
        识别图像中的所有字母
        :param image: 输入图像
        :return: 识别结果列表
        """
        # 预处理
        binary = self.preprocess_image(image)
        
        # 寻找字母轮廓
        letter_contours = self.find_letter_contours(binary)
        
        results = []
        
        for i, (x, y, w, h, contour) in enumerate(letter_contours):
            # 提取ROI
            roi = image[y:y+h, x:x+w]
            
            # 模板匹配识别
            letter = self.template_matching(roi)
            
            if letter:
                # 计算中心点
                center_x = x + w // 2
                center_y = y + h // 2
                
                result = {
                    'letter': letter,
                    'bbox': (x, y, w, h),
                    'center': (center_x, center_y),
                    'confidence': 'high'  # 实际应用中可以返回匹配分数
                }
                results.append(result)
        
        return results
    
    def visualize_results(self, image: np.ndarray, results: List[Dict]) -> np.ndarray:
        """
        可视化识别结果
        :param image: 原始图像
        :param results: 识别结果
        :return: 标注后的图像
        """
        output_image = image.copy()
        
        for result in results:
            letter = result['letter']
            x, y, w, h = result['bbox']
            center_x, center_y = result['center']
            
            # 绘制边界框
            cv2.rectangle(output_image, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # 绘制中心点
            cv2.circle(output_image, (center_x, center_y), 5, (0, 0, 255), -1)
            
            # 标注字母
            cv2.putText(output_image, letter, (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        
        return output_image

def main():
    """主函数示例"""
    # 初始化识别器
    recognizer = LetterRecognizer()
    
    # 打开摄像头或读取图像
    cap = cv2.VideoCapture(1)  # 使用摄像头
    # 或者读取图像文件
    # image = cv2.imread("test_image.jpg")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # 识别字母
        results = recognizer.recognize_letters(frame)
        
        # 可视化结果
        output_image = recognizer.visualize_results(frame, results)
        
        # 显示结果
        cv2.imshow('Letter Recognition', output_image)
        
        # 打印识别结果
        if results:
            print("识别到的字母:")
            for result in results:
                print(f"字母: {result['letter']}, 中心位置: {result['center']}")
        
        # 按q退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
