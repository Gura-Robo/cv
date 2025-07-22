class M0DataParser:
    def __init__(self):
        # 协议常量（与M0对应）
        self.FRAME_HEADER = 0xAA
        self.FRAME_FOOTER_1 = 0x0D
        self.FRAME_FOOTER_2 = 0x0A
        self.MAX_FRAME_LEN = 32  # 最大帧长度（与M0一致）
        
        # 解析状态变量
        self.rx_state = 0  # 0:等待帧头, 1:接收数据, 2:等待帧尾第二字节
        self.rx_buffer = bytearray()  # 接收缓冲区
        self.data_ready = False  # 数据解析完成标志
        self.signals = [0, 0, 0, 0]  # 存储解析后的4个信号量

    def parse(self, byte):
        """解析单字节数据，状态机实现"""
        if self.rx_state == 0:
            # 状态0：等待帧头0xAA
            if byte == self.FRAME_HEADER:
                self.rx_buffer.clear()
                self.rx_buffer.append(byte)  # 存入帧头
                self.rx_state = 1  # 切换到接收数据状态
        
        elif self.rx_state == 1:
            # 状态1：接收数据段（4个信号量）
            self.rx_buffer.append(byte)
            # 若收到帧尾第一字节0x0D，切换到等待第二字节状态
            if byte == self.FRAME_FOOTER_1:
                self.rx_state = 2
        
        elif self.rx_state == 2:
            # 状态2：等待帧尾第二字节0x0A
            if byte == self.FRAME_FOOTER_2:
                # 完整帧接收完成，解析数据
                self._parse_frame()
            # 无论是否成功，重置状态机
            self.rx_state = 0

    def _parse_frame(self):
        """解析完整帧数据，提取4个信号量"""
        # 有效帧长度应为：帧头(1) + 4个信号量(4) + 帧尾第一字节(1) = 6字节
        if len(self.rx_buffer) == 6:
            if self.rx_buffer[1] is not None:
                self.signals[0] = self.rx_buffer[1]
            if self.rx_buffer[2] is not None:
                self.signals[1] = self.rx_buffer[2]
            if self.rx_buffer[3] is not None:
                self.signals[2] = self.rx_buffer[3]
            if self.rx_buffer[4] is not None:
                self.signals[3] = self.rx_buffer[4]
            self.data_ready = True  # 标记数据可用
        else:
            print(f"无效帧长度: {len(self.rx_buffer)}，丢弃数据")

    def get_signals(self):
        """获取解析后的信号量（需先判断data_ready）"""
        if self.data_ready:
            self.data_ready = False  # 重置标志
            return self.signals.copy()
        return None
