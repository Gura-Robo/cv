#!/usr/bin/env python3
import cv2
import socket
import threading
import time
import queue
import numpy as np
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Union

class SimpleStreamServer:
    """简化版图像流服务器"""
    
    def __init__(self, port: int = 8080):
        self.port = port
        self.server = None
        self.is_running = False
        self.image_queue = queue.Queue(maxsize=5)  # 存储要发送的图像
        self.frame_count = 0
        
        # 设置处理器类的引用
        self._setup_handler_class()
    
    def _setup_handler_class(self):
        """设置HTTP处理器类"""
        server_instance = self
        
        class StreamHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                """记录访问日志"""
                print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {format % args}")
            
            def do_GET(self):
                client_ip = self.client_address[0]
                print(f"🔗 收到连接请求来自: {client_ip} -> {self.path}")
                
                if self.path == '/stream':
                    self._handle_stream(client_ip)
                elif self.path == '/' or self.path == '/index.html':
                    self._handle_index(client_ip)
                else:
                    self.send_error(404)
            
            def _handle_stream(self, client_ip):
                """处理视频流请求"""
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control', 'no-cache')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                
                print(f"📸 开始为 {client_ip} 提供视频流")
                
                try:
                    while server_instance.is_running:
                        try:
                            # 从队列获取图像
                            frame = server_instance.image_queue.get(timeout=0.1)
                        except queue.Empty:
                            continue
                        
                        if frame is not None:
                            # 压缩图像
                            _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 50])
                            
                            self.wfile.write(b'--frame\r\n')
                            self.send_header('Content-Type', 'image/jpeg')
                            self.send_header('Content-Length', str(len(buffer)))
                            self.end_headers()
                            self.wfile.write(buffer.tobytes())
                            self.wfile.write(b'\r\n')
                            
                            server_instance.frame_count += 1
                            if server_instance.frame_count % 50 == 0:
                                print(f"📊 已发送 {server_instance.frame_count} 帧到 {client_ip}")
                        
                except Exception as e:
                    print(f"❌ 流传输错误 ({client_ip}): {e}")
                finally:
                    print(f"🔌 客户端 {client_ip} 断开连接")
            
            def _handle_index(self, client_ip):
                """处理主页请求"""
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.end_headers()
                
                local_ip = server_instance.get_local_ip()
                
                html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>图像流服务器</title>
    <meta charset="utf-8">
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }}
        .container {{ max-width: 800px; margin: 0 auto; background: white; padding: 20px; border-radius: 10px; }}
        .status {{ padding: 10px; margin: 10px 0; border-radius: 5px; }}
        .success {{ background: #d4edda; color: #155724; border: 1px solid #c3e6cb; }}
        .info {{ background: #cce7ff; color: #004085; border: 1px solid #99d6ff; }}
        img {{ max-width: 100%; border: 2px solid #ddd; border-radius: 5px; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>📸 图像流服务器</h1>
        
        <div class="status success">
            ✅ HTTP服务器正常运行
        </div>
        
        <div class="status info">
            📡 服务器IP: {local_ip}<br>
            🔗 访问地址: http://{local_ip}:{server_instance.port}<br>
            🎥 流地址: http://{local_ip}:{server_instance.port}/stream<br>
            👤 您的IP: {client_ip}
        </div>
        
        <div>
            <h3>📸 实时视频流</h3>
            <img src="/stream" alt="图像流" id="videoStream" onload="showSuccess()" onerror="showError()">
            
            <div id="streamStatus" class="status info">
                🔄 正在加载视频流...
            </div>
        </div>
    </div>
    
    <script>
        function showSuccess() {{
            document.getElementById('streamStatus').innerHTML = '✅ 视频流连接成功！';
            document.getElementById('streamStatus').className = 'status success';
        }}
        
        function showError() {{
            document.getElementById('streamStatus').innerHTML = '❌ 视频流连接失败，正在重试...';
            document.getElementById('streamStatus').className = 'status error';
            
            setTimeout(() => {{
                document.getElementById('videoStream').src = '/stream?' + new Date().getTime();
            }}, 2000);
        }}
    </script>
</body>
</html>
                """
                self.wfile.write(html.encode('utf-8'))
        
        self.handler_class = StreamHandler
    
    def get_local_ip(self) -> str:
        """获取本机IP地址"""
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            return ip
        except:
            return "127.0.0.1"
    
    def send_frame(self, frame: Union[str, np.ndarray]) -> bool:
        """
        发送帧到流中
        
        Args:
            frame: 图像数据，可以是文件路径(str)或numpy数组(np.ndarray)
        """
        if isinstance(frame, str):
            # 如果是文件路径，读取图像
            img = cv2.imread(frame)
            if img is None:
                print(f"❌ 无法读取图像文件: {frame}")
                return False
        elif isinstance(frame, np.ndarray):
            img = frame
        else:
            print("❌ 不支持的图像格式")
            return False
        
        try:
            # 将图像放入队列
            if not self.image_queue.full():
                self.image_queue.put(img, block=False)
                return True
            else:
                # 队列满了，丢弃旧帧，添加新帧
                try:
                    self.image_queue.get_nowait()
                    self.image_queue.put(img, block=False)
                    return True
                except queue.Empty:
                    return False
        except Exception as e:
            print(f"❌ 发送帧失败: {e}")
            return False
    
    def start_server(self):
        """启动服务器"""
        print("🚀 启动图像流服务器")
        print("=" * 40)
        
        local_ip = self.get_local_ip()
        print(f"📡 服务器IP: {local_ip}")
        print(f"🔗 访问地址: http://{local_ip}:{self.port}")
        
        try:
            self.server = HTTPServer(('0.0.0.0', self.port), self.handler_class)
            self.is_running = True
            
            print("\n✅ 服务器启动成功！")
            print("💡 在浏览器中访问上述地址查看图像流")
            print("=" * 40)
            
            return True
            
        except OSError as e:
            if "Address already in use" in str(e):
                print(f"❌ 端口{self.port}已被占用")
            else:
                print(f"❌ 服务器启动失败: {e}")
            return False
    
    def run_async(self):
        """异步启动服务器（非阻塞模式）"""
        if self.start_server():
            def server_thread():
                try:
                    self.server.serve_forever()
                except Exception as e:
                    print(f"❌ 服务器运行错误: {e}")
            
            thread = threading.Thread(target=server_thread, daemon=True)
            thread.start()
            print("🚀 服务器已在后台启动")
            return True
        return False
    
    def stop(self):
        """停止服务器"""
        if self.server and self.is_running:
            self.is_running = False
            self.server.shutdown()
            self.server.server_close()
            print("🛑 服务器已停止")


# 使用示例
if __name__ == "__main__":
    # 创建服务器
    server = SimpleStreamServer(port=8080)
    
    # 启动服务器
    if server.run_async():
        # 打开摄像头
        cap = cv2.VideoCapture(1)  # 0是默认摄像头
        
        if not cap.isOpened():
            print("❌ 无法打开摄像头")
            exit()
        
        # 设置摄像头参数
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 640)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("📸 开始获取摄像头画面...")
        print("🌐 浏览器访问 http://localhost:8080 查看")
        print("按 'q' 键或 Ctrl+C 退出")
        
        try:
            while True:
                # 读取摄像头帧
                ret, frame = cap.read()
                
                if ret:
                    # 可以在这里对frame进行处理
                    # 例如：添加文字、滤镜、人脸检测等
                    
                    # 添加时间戳示例
                    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
                    cv2.putText(frame, timestamp, (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    # 发送帧到服务器
                    server.send_frame(frame)
                    
                    # 本地显示（可选）
                    cv2.imshow('Camera', frame)
                    
                    # 按 'q' 退出
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                else:
                    print("❌ 无法读取摄像头")
                    break
                
                time.sleep(0.03)  # 约30fps
                
        except KeyboardInterrupt:
            print("\n🛑 收到停止信号")
        
        finally:
            # 清理资源
            cap.release()
            cv2.destroyAllWindows()
            server.stop()
            print("✅ 程序结束")
    
    else:
        print("❌ 服务器启动失败")