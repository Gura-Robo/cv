import serial
import time
import sys

class STS3032Controller:
    # 舵机工作模式常量
    MODE_POSITION = 0  # 位置模式
    MODE_SPEED = 1     # 恒速模式
    MODE_PWM = 2       # PWM模式
    MODE_STEP = 3      # 步进模式
    
    # 指令常量
    INST_WRITE = 0x03
    
    # 寄存器地址常量
    SMS_STS_ACC = 0x29          # 加速度寄存器地址 (41)
    SMS_STS_GOAL_POSITION_L = 0x2A  # 目标位置低字节
    SMS_STS_GOAL_SPEED_L = 0x2E     # 目标速度低字节
    SMS_STS_MODE = 0x21             # 工作模式寄存器地址 (77)
    
    def __init__(self, port='/dev/ttyS4', baudrate=1000000, mode=MODE_POSITION):
        """
        初始化舵机控制器
        
        Args:
            port: 串口设备路径 (香橙派通常是 /dev/ttyS4)
            baudrate: 波特率，根据舵机设置调整
            mode: 舵机工作模式 (0-位置, 1-恒速, 2-PWM, 3-步进)
        """
        try:
            self.serial = serial.Serial(port, baudrate, timeout=1)
            self.current_mode = mode
            self.init_servo(1, mode, 2950)
            self.init_servo(2, mode, 2700)
            time.sleep(0.1)  # 等待串口初始化
            print(f"串口 {port} 初始化成功，波特率: {baudrate}")
        except Exception as e:
            print(f"串口初始化失败: {e}")
            raise
    
    def host2scs(self, location):
        """
        将位置值转换为低字节和高字节
        
        Args:
            location: 位置值 (uint16_t)
            
        Returns:
            tuple: (低字节, 高字节)
        """
        loca_l = location & 0xFF          # 低字节
        loca_h = (location >> 8) & 0xFF   # 高字节
        return loca_l, loca_h
    
    def calculate_checksum(self, data):
        """
        计算校验和
        
        Args:
            data: 需要校验的数据列表
            
        Returns:
            int: 校验和
        """
        checksum = 0
        for byte in data:
            checksum += byte
        return (~checksum) & 0xFF  # 取反并保留低8位
    
    def write_buf(self, servo_id, mem_addr, data, data_len, instruction):
        """
        底层写入缓冲区函数，基于C代码中的writeBuf函数
        
        Args:
            servo_id: 舵机ID
            mem_addr: 内存地址
            data: 数据数组
            data_len: 数据长度
            instruction: 指令
        """
        msg_len = 2
        buf = [0] * 6
        
        # 帧头
        buf[0] = 0xFF
        buf[1] = 0xFF
        buf[2] = servo_id
        buf[4] = instruction
        
        if data is not None:
            msg_len += data_len + 1
            buf[3] = msg_len
            buf[5] = mem_addr
            
            # 发送前6个字节
            self.serial.write(bytearray(buf))
            
            # 计算校验和
            checksum = servo_id + msg_len + instruction + mem_addr
            for i in range(data_len):
                checksum += data[i]
            
            # 发送数据
            self.serial.write(bytearray(data))
            
            # 发送校验和
            checksum = (~checksum) & 0xFF
            self.serial.write(bytearray([checksum]))
        else:
            buf[3] = msg_len
            # 发送前5个字节
            self.serial.write(bytearray(buf[:5]))
            
            # 计算并发送校验和
            checksum = servo_id + msg_len + instruction
            checksum = (~checksum) & 0xFF
            self.serial.write(bytearray([checksum]))
    
    def gen_write(self, servo_id, mem_addr, data, data_len):
        """
        通用写入函数，基于C代码中的genWrite函数
        
        Args:
            servo_id: 舵机ID
            mem_addr: 内存地址
            data: 数据数组
            data_len: 数据长度
        """
        self.write_buf(servo_id, mem_addr, data, data_len, self.INST_WRITE)
        # 这里省略了Ack确认，如果需要可以添加
    
    def unlock_eprom(self, servo_id):
        """
        解锁EPROM，允许修改舵机参数
        协议格式: ff ff ID 02 03 check
        
        Args:
            servo_id: 舵机ID (1-254)
        """
        # 解锁指令：没有数据部分，只有指令
        self.write_buf(servo_id, 0x00, None, 0, 0x03)  # 指令0x03为解锁指令
        print(f"舵机 {servo_id} EPROM已解锁")
        time.sleep(0.01)  # 短暂延时确保解锁生效

    def lock_eprom(self, servo_id):
        """
        锁定EPROM，保存舵机参数设置
        协议格式: ff ff ID 04 03 55 01 check
        
        Args:
            servo_id: 舵机ID (1-254)
        """
        # 锁定指令：需要发送地址0x55和数据0x01
        lock_data = [0x01]
        self.write_buf(servo_id, 0x55, lock_data, 1, 0x03)  # 地址0x55，数据0x01
        print(f"舵机 {servo_id} EPROM已锁定")
        time.sleep(0.01)  # 短暂延时确保锁定生效

    def set_servo_mode(self, servo_id, mode):
        """
        设置舵机工作模式
        
        Args:
            servo_id: 舵机ID (1-254)
            mode: 工作模式 (0-位置, 1-恒速, 2-PWM, 3-步进)
        """
        # 1. 解锁EPROM（允许修改模式）
        self.unlock_eprom(servo_id)
        
        # 2. 设置工作模式
        data = [mode]
        self.gen_write(servo_id, self.SMS_STS_MODE, data, 1)
        
        self.current_mode = mode
        mode_names = {0: "位置模式", 1: "恒速模式", 2: "PWM模式", 3: "步进模式"}
        print(f"设置舵机 {servo_id} 工作模式为: {mode_names.get(mode, '未知模式')}")
        
        # 等待舵机处理模式切换
        time.sleep(0.1)
        
        # 3. 锁定EPROM（保存模式设置）
        self.lock_eprom(servo_id)
    
    def move_servo_position(self, servo_id, location):
        """
        位置模式下控制舵机移动到指定位置
        
        Args:
            servo_id: 舵机ID (uint8_t)
            location: 目标位置 (uint16_t, 0-4095)
        """
        # 创建数据包
        buf = [0] * 14
        
        # 帧头
        buf[0] = 0xFF
        buf[1] = 0xFF
        
        # 舵机ID
        buf[2] = servo_id
        
        # 数据长度
        buf[3] = 0x0A
        
        # 指令
        buf[4] = 0x03
        buf[5] = 0x29
        
        # 加速度 (0x00表示默认)
        buf[6] = 0x00
        
        # 位置值转换
        loca_l, loca_h = self.host2scs(location)
        buf[7] = loca_l
        buf[8] = loca_h
        
        # 其他参数 (速度等，设为0使用默认值)
        buf[9] = 0x00
        buf[10] = 0x00
        buf[11] = 0x00
        buf[12] = 0x00
        
        # 计算校验和
        buf[13] = self.calculate_checksum(buf[2:13])
        
        try:
            # 发送数据
            self.serial.write(bytearray(buf))
            # 调试输出 (可选)
            print(f"位置模式 - 发送数据: {' '.join([hex(b) for b in buf])}")
        except Exception as e:
            print(f"位置模式发送数据失败: {e}")
    
    def move_servo_speed(self, servo_id, speed):
        """
        恒速模式下控制舵机旋转
        
        Args:
            servo_id: 舵机ID (uint8_t)
            speed: 速度值 (int16_t, 负值反转)
        """
        # 创建数据包
        buf = [0] * 10
        
        # 帧头
        buf[0] = 0xFF
        buf[1] = 0xFF
        
        # 舵机ID
        buf[2] = servo_id
        
        # 数据长度
        buf[3] = 0x06
        
        # 指令
        buf[4] = 0x03
        buf[5] = 0x2E  # 恒速模式寄存器地址
        
        # 速度值转换
        speed_l, speed_h = self.host2scs(speed & 0xFFFF)
        buf[6] = speed_l
        buf[7] = speed_h
        
        # 加速度 (0x00表示默认)
        buf[8] = 0x00
        
        # 计算校验和
        buf[9] = self.calculate_checksum(buf[2:9])
        
        try:
            # 发送数据
            self.serial.write(bytearray(buf))
            
            # 调试输出 (可选)
            print(f"恒速模式 - 发送数据: {' '.join([hex(b) for b in buf])}")
        except Exception as e:
            print(f"恒速模式发送数据失败: {e}")
    
    def move_servo_position(self, servo_id, location, speed=3400, acc=0):
        """
        位置模式下控制舵机移动到指定位置
        
        Args:
            servo_id: 舵机ID (uint8_t)
            location: 目标位置 (uint16_t, 0-4095)
            speed: 目标速度 (uint16_t, 0表示使用默认值)
            acc: 加速度 (uint8_t, 0表示使用默认值)
        """
        # 创建数据包
        buf = [0] * 14
        
        # 帧头
        buf[0] = 0xFF
        buf[1] = 0xFF
        
        # 舵机ID
        buf[2] = servo_id
        
        # 数据长度
        buf[3] = 0x0A
        
        # 指令
        buf[4] = 0x03
        buf[5] = 0x29  # 从加速度寄存器开始写入
        
        # 加速度
        buf[6] = acc & 0xFF
        
        # 位置值转换
        loca_l, loca_h = self.host2scs(location)
        buf[7] = loca_l
        buf[8] = loca_h
        
        # 速度值转换
        speed_l, speed_h = self.host2scs(speed)
        buf[9] = 0x00
        buf[10] = 0x00
        
        # 保留字节（根据协议可能需要填充其他参数）
        buf[11] = speed_l
        buf[12] = speed_h
        
        # 计算校验和
        buf[13] = self.calculate_checksum(buf[2:13])
        
        try:
            # 发送数据
            self.serial.write(bytearray(buf))
            # 调试输出
            print(f"位置模式 - 舵机ID: {servo_id}, 位置: {location}, 速度: {speed}, 加速度: {acc}")
            # print(f"发送数据: {' '.join([hex(b) for b in buf])}")
        except Exception as e:
            print(f"位置模式发送数据失败: {e}")

    
    def write_step_speed(self, servo_id, speed):
        """
        步进模式下设置转动速度
        
        Args:
            servo_id: 舵机ID (uint8_t)
            speed: 目标速度 (uint16_t, 0-3400，单位50=0.732rpm)
        """
        # 速度值转换
        speed_l, speed_h = self.host2scs(speed)
        data = [speed_l, speed_h]
        
        self.gen_write(servo_id, self.SMS_STS_GOAL_SPEED_L, data, 2)
        
        # 调试输出
        print(f"步进模式速度设置 - 舵机ID: {servo_id}, 速度: {speed}")
    
    def write_step_acceleration(self, servo_id, acc):
        """
        步进模式下设置加速度
        
        Args:
            servo_id: 舵机ID (uint8_t)
            acc: 加速度 (uint8_t, 0-255，单位8.878度/s²)
        """
        data = [acc]
        self.gen_write(servo_id, self.SMS_STS_ACC, data, 1)
        
        # 调试输出
        print(f"步进模式加速度设置 - 舵机ID: {servo_id}, 加速度: {acc}")
    
    def write_step_all(self, servo_id, position, speed, acc):
        """
        步进模式下一次性设置位置、速度和加速度
        基于C代码中的WriteStepAll函数
        
        Args:
            servo_id: 舵机ID (uint8_t)
            position: 目标位置 (int16_t, -30719~+30719，单位0.088度)
            speed: 目标速度 (uint16_t, 0-3400，单位50=0.732rpm)
            acc: 加速度 (uint8_t, 0-255，单位8.878度/s²)
        """
        # 创建5字节数据缓冲区
        buf = [0] * 5
        
        # 处理负数位置
        if position < 0:
            position = -position
            position |= (1 << 15)  # 设置符号位
        
        # 按照C代码的格式填充数据
        buf[0] = acc  # 加速度
        
        # 位置值转换 (低字节、高字节)
        pos_l, pos_h = self.host2scs(position)
        buf[1] = pos_l
        buf[2] = pos_h
        
        # 速度值转换 (低字节、高字节)
        speed_l, speed_h = self.host2scs(speed)
        buf[3] = speed_l
        buf[4] = speed_h
        
        # 使用genWrite函数发送数据，从SMS_STS_ACC地址开始写入5个字节
        self.gen_write(servo_id, self.SMS_STS_ACC, buf, 5)
        
        # 调试输出
        print(f"步进模式全参数设置 - 舵机ID: {servo_id}, 位置: {position}, 速度: {speed}, 加速度: {acc}")
        print(f"发送数据: {' '.join([hex(b) for b in buf])}")
    
    def move_servo(self, servo_id, value,speed = 0):
        """
        根据当前模式控制舵机
        
        Args:
            servo_id: 舵机ID (uint8_t)
            value: 控制值 (位置模式为位置，恒速模式为速度，步进模式为位置)
        """
        if self.current_mode == self.MODE_POSITION:
            self.move_servo_position(servo_id, value,speed)
        elif self.current_mode == self.MODE_SPEED:
            self.move_servo_speed(servo_id, value,speed)
        elif self.current_mode == self.MODE_STEP:
            # 步进模式使用步进位置控制
            self.write_step_position(servo_id, value,speed)
        else:
            print(f"暂不支持模式 {self.current_mode} 的控制")
    def read_position(self, servo_id):
        """
        读取舵机当前位置
        
        Args:
            servo_id: 舵机ID (1-254)
            
        Returns:
            int: 当前位置值 (0-4095)，如果读取失败返回None
        """
        try:
            # 创建读取位置指令数据包
            buf = [0] * 8
            
            # 帧头
            buf[0] = 0xFF
            buf[1] = 0xFF
            
            # 舵机ID
            buf[2] = servo_id
            
            # 数据长度
            buf[3] = 0x04
            
            # 读指令
            buf[4] = 0x02
            
            # 当前位置首地址 (56 = 0x38)
            buf[5] = 0x38
            
            # 字节数 (读取2个字节)
            buf[6] = 0x02
            
            # 计算校验和
            buf[7] = self.calculate_checksum(buf[2:7])
            
            # 清空接收缓冲区
            self.serial.reset_input_buffer()
            
            # 发送读取指令
            self.serial.write(bytearray(buf))
            
            # 调试输出
            print(f"读取位置指令 - 发送数据: {' '.join([hex(b) for b in buf])}")
            
            # 等待响应
            time.sleep(0.01)
            
            # 读取响应数据
            response = self.serial.read(8)  # 预期响应长度为8字节
            
            if len(response) >= 7:
                # 验证响应格式
                if response[0] == 0xFF and response[1] == 0xFF and response[2] == servo_id:
                    # 提取位置数据 (低字节在前，高字节在后)
                    position_l = response[5]
                    position_h = response[6]
                    position = position_l | (position_h << 8)
                    
                    print(f"舵机 {servo_id} 当前位置: {position}")
                    return position
                else:
                    print(f"读取位置响应格式错误: {' '.join([hex(b) for b in response])}")
                    return None
            else:
                print(f"读取位置响应数据不足: {len(response)} 字节")
                return None
                
        except Exception as e:
            print(f"读取位置失败: {e}")
            return None            
    def read_move_state(self, servo_id):
        """
        读取舵机移动标志
        
        Args:
            servo_id: 舵机ID (1-254)
            
        Returns:
            int: 移动标志值 (0-舵机停止, 1-舵机运动中)，如果读取失败返回None
        """
        try:
            # 创建读取移动标志指令数据包
            buf = [0] * 8
            
            # 帧头
            buf[0] = 0xFF
            buf[1] = 0xFF
            
            # 舵机ID
            buf[2] = servo_id
            
            # 数据长度
            buf[3] = 0x04
            
            # 读指令
            buf[4] = 0x02
            
            # 移动标志地址 (66 = 0x42)
            buf[5] = 0x42
            
            # 字节数 (读取1个字节)
            buf[6] = 0x01
            
            # 计算校验和
            buf[7] = self.calculate_checksum(buf[2:7])
            
            # 清空接收缓冲区
            self.serial.reset_input_buffer()
            
            # 发送读取指令
            self.serial.write(bytearray(buf))
            
            # 调试输出
            print(f"读取移动标志指令 - 发送数据: {' '.join([hex(b) for b in buf])}")
            
            # 等待响应
            time.sleep(0.001)
            
            # 读取响应数据 (移动标志只有1字节，所以响应长度为7字节)
            response = self.serial.read(7)  # 预期响应长度为7字节
            
            if len(response) >= 6:
                # 验证响应格式
                if response[0] == 0xFF and response[1] == 0xFF and response[2] == servo_id:
                    # 提取移动标志数据 (只有1个字节)
                    move_flag = response[5]
                    
                    status_text = "运动中" if move_flag == 1 else "停止"
                    print(f"舵机 {servo_id} 移动标志: {move_flag} ({status_text})")
                    return move_flag
                else:
                    print(f"读取移动标志响应格式错误: {' '.join([hex(b) for b in response])}")
                    return None
            else:
                print(f"读取移动标志响应数据不足: {len(response)} 字节")
                return None
                
        except Exception as e:
            print(f"读取移动标志失败: {e}")
            return None

    def read_move_state_with_retry(self, servo_id, max_retries=3):
        """
        带重试机制的读取移动标志函数
        
        Args:
            servo_id: 舵机ID (1-254)
            max_retries: 最大重试次数
            
        Returns:
            int: 移动标志值 (0-舵机停止, 1-舵机运动中)，如果读取失败返回None
        """
        for attempt in range(max_retries):
            move_state = self.read_move_state(servo_id)
            if move_state is not None:
                return move_state
            
            if attempt < max_retries - 1:
                print(f"读取移动标志失败，第 {attempt + 1} 次重试...")
                time.sleep(0.05)  # 等待50ms后重试
        
        print(f"读取舵机 {servo_id} 移动标志失败，已重试 {max_retries} 次")
        return None
    def read_position_with_retry(self, servo_id, max_retries=3):
        """
        带重试机制的读取位置函数
        
        Args:
            servo_id: 舵机ID (1-254)
            max_retries: 最大重试次数
            
        Returns:
            int: 当前位置值 (0-4095)，如果读取失败返回None
        """
        for attempt in range(max_retries):
            position = self.read_position(servo_id)
            if position is not None:
                return position
            
            if attempt < max_retries - 1:
                print(f"读取位置失败，第 {attempt + 1} 次重试...")
                time.sleep(0.05)  # 等待50ms后重试
        
        print(f"读取舵机 {servo_id} 位置失败，已重试 {max_retries} 次")
        return None
    def init_servo(self, servo_id, mode=0, position=0):
        """
        初始化舵机到指定模式
        
        Args:
            servo_id: 舵机ID
            mode: 工作模式，如果为None则使用构造函数中的模式
            position: 初始位置
        """
        if mode is None:
            mode = self.current_mode
        
        print(f"初始化舵机 {servo_id} 到模式 {mode}")
        self.set_servo_mode(servo_id, mode)
        
        if mode == self.MODE_STEP:
            # 步进模式初始化：使用write_step_all一次性设置所有参数
            self.write_step_all(servo_id, position, 100, 50)  # 位置, 速度100, 加速度50
        else:
            self.move_servo(servo_id, position)
        
        # 等待舵机模式切换完成
        time.sleep(0.2)
    
    def close(self):
        """关闭串口连接"""
        try:
            if hasattr(self, 'serial') and self.serial.is_open:
                self.serial.close()
                print("串口已关闭")
        except Exception as e:
            print(f"关闭串口时出错: {e}")

class PIDController:
    """
    PID控制器类
    """
    def __init__(self, kp=1.0, ki=0.0, kd=0.0, setpoint=0.0, output_limits=None):
        """
        初始化PID控制器
        
        Args:
            kp: 比例系数
            ki: 积分系数
            kd: 微分系数
            setpoint: 设定值（目标值）
            output_limits: 输出限制 (min, max)
        """
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.setpoint = setpoint
        
        # 内部状态变量
        self.previous_error = 0.0
        self.integral = 0.0
        self.derivative = 0.0
        
        # 输出限制
        self.output_limits = output_limits
        
        # 时间相关
        self.last_time = time.time()
        
        # 积分饱和限制
        self.integral_limit = 50.0
        
        # 历史记录（用于调试）
        self.error_history = []
        self.output_history = []
    
    def update(self, measured_value, dt=None):
        """
        更新PID控制器并返回控制输出
        
        Args:
            measured_value: 当前测量值
            dt: 时间间隔，如果为None则自动计算
            
        Returns:
            float: 控制输出
        """
        # 计算时间间隔
        if dt is None:
            current_time = time.time()
            dt = current_time - self.last_time
            self.last_time = current_time
        
        # 防止dt为0
        if dt <= 0:
            dt = 0.01
        
        # 计算误差
        error = self.setpoint - measured_value
        
        # 比例项
        proportional = self.kp * error
        
        # 积分项
        self.integral += error
        
        # 积分饱和限制
        if self.integral > self.integral_limit:
            self.integral = self.integral_limit
        elif self.integral < -self.integral_limit:
            self.integral = -self.integral_limit
        
        integral_term = self.ki * self.integral
        
        # 微分项
        self.derivative = error - self.previous_error
        derivative_term = self.kd * self.derivative
        
        # 计算总输出
        output = proportional + integral_term + derivative_term
        
        # 输出限制
        if self.output_limits is not None:
            min_output, max_output = self.output_limits
            if output > max_output:
                output = max_output
            elif output < min_output:
                output = min_output
        
        # 更新历史记录
        self.previous_error = error
        self.error_history.append(error)
        self.output_history.append(output)
        
        # 保持历史记录长度
        if len(self.error_history) > 100:
            self.error_history.pop(0)
        if len(self.output_history) > 100:
            self.output_history.pop(0)
        
        return output
    
    def set_tunings(self, kp=None, ki=None, kd=None):
        """
        设置PID参数
        
        Args:
            kp: 比例系数
            ki: 积分系数
            kd: 微分系数
        """
        if kp is not None:
            self.kp = kp
        if ki is not None:
            self.ki = ki
        if kd is not None:
            self.kd = kd
        
        print(f"PID参数更新 - Kp: {self.kp}, Ki: {self.ki}, Kd: {self.kd}")
    
    def set_setpoint(self, setpoint):
        """
        设置目标值
        
        Args:
            setpoint: 目标值
        """
        self.setpoint = setpoint
    
    def reset(self):
        """
        重置PID控制器状态
        """
        self.previous_error = 0.0
        self.integral = 0.0
        self.derivative = 0.0
        self.last_time = time.time()
        self.error_history.clear()
        self.output_history.clear()
    
    def get_status(self):
        """
        获取PID控制器状态信息
        
        Returns:
            dict: 状态信息
        """
        return {
            'kp': self.kp,
            'ki': self.ki,
            'kd': self.kd,
            'setpoint': self.setpoint,
            'previous_error': self.previous_error,
            'integral': self.integral,
            'derivative': self.derivative,
            'error_history': self.error_history[-10:],  # 最近10个误差值
            'output_history': self.output_history[-10:]  # 最近10个输出值
        }

class StepperPIDTracker:
    """
    带双PID控制的步进跟踪器（位置PID + 速度PID）
    """
    def __init__(self, servo_controller):
        self.servo = servo_controller
        self.x_current_position = 2950  # 当前位置
        self.y_current_position = 2700
        self.default_speed = 0  # 默认速度
        self.default_acc = 0     # 默认加速度
        
        # 位置PID控制器
        self.x_position_pid = PIDController(
            kp=2.0,        # 比例系数
            ki=0.1,        # 积分系数
            kd=0.05,       # 微分系数
            setpoint=0.0,  # 目标值（dx=0表示目标居中）
            output_limits=(-500, 500)  # 输出限制
        )
        
        # 速度PID控制器（根据dx调整速度）
        self.x_speed_pid = PIDController(
            kp=1.0,        # 速度比例系数
            ki=0.05,       # 速度积分系数
            kd=0.02,       # 速度微分系数
            setpoint=0.0,  # 目标值（dx=0时速度最小）
            output_limits=(10, 500)  # 速度输出限制
        )

        # 位置PID控制器
        self.y_position_pid = PIDController(
            kp=2.0,        # 比例系数
            ki=0.1,        # 积分系数
            kd=0.05,       # 微分系数
            setpoint=0.0,  # 目标值（dx=0表示目标居中）
            output_limits=(-500, 500)  # 输出限制
        )
        
        # 速度PID控制器（根据dx调整速度）
        self.y_speed_pid = PIDController(
            kp=1.0,        # 速度比例系数
            ki=0.05,       # 速度积分系数
            kd=0.02,       # 速度微分系数
            setpoint=0.0,  # 目标值（dx=0时速度最小）
            output_limits=(10, 500)  # 速度输出限制
        )

        
        # 跟踪参数
        self.target_threshold = 1  # 目标锁定阈值
        self.max_step_size = 2    # 最大步进大小
        self.min_step_size = 1      # 最小步进大小
        self.min_speed = 10         # 最小速度
        self.max_speed = 500        # 最大速度
        
        # 状态记录
        self.tracking_active = False
        self.lock_count = 0         # 连续锁定计数
        self.lock_threshold = 3     # 连续锁定阈值
        self.last_position = 0      # 上一次位置
        self.x_current_speed = 0      # 当前速度
        self.y_current_speed = 0 

    def update_tracking(self, dx, dy):
        """
        更新跟踪状态（双PID控制）
        
        Args:
            dx: 目标偏移量
            
        Returns:
            bool: True表示目标已锁定，False表示仍在追踪中
        """
        # 使用位置PID控制器计算步进大小
        x_position_output = self.x_position_pid.update(dx)
        y_position_output = self.y_position_pid.update(dy)
        # 使用速度PID控制器根据dx计算速度
        # 将dx的绝对值作为速度PID的输入，让偏移量大时速度快，偏移量小时速度慢
        x_speed_output = self.x_speed_pid.update(abs(dx))
        y_speed_output = self.y_speed_pid.update(abs(dy))

        # 检查是否在目标锁定范围内
        if abs(dx) <= self.target_threshold and abs(dy) <= self.target_threshold:
            self.lock_count += 1
            if self.lock_count >= self.lock_threshold:
                print(f"目标锁定 (dx={dx:.2f},dy={dy:.2f})，连续锁定 {self.lock_count} 次")
                self.tracking_active = False
                return True
        else:
            self.lock_count = 0
            self.tracking_active = True
            # 计算x轴执行次数（线性关系）

        x_step_size = int(abs(x_position_output))
        y_step_size = int(abs(y_position_output))

        # 限制步进大小
        x_step_size = max(self.min_step_size, min(x_step_size, self.max_step_size))
        y_step_size = max(self.min_step_size, min(y_step_size, self.max_step_size))

        # 计算实际使用的速度（基于速度PID输出）
        x_actual_speed = int(abs(x_speed_output))
        y_actual_speed = int(abs(y_speed_output))

        x_actual_speed = max(self.min_speed, min(x_actual_speed, self.max_speed))
        y_actual_speed = max(self.min_speed, min(y_actual_speed, self.max_speed))
        
        # 根据位置PID输出的符号确定方向
        if x_position_output > 0:
            # 正方向步进
            x_step_position = -x_step_size
            direction = "右"
        else:
            # 负方向步进
            x_step_position = x_step_size
            direction = "左"
        if y_position_output > 0:
            # 正方向步进
            y_step_position = y_step_size
            direction = "上"
        else:
            # 负方向步进
            y_step_position = -y_step_size
            direction = "下"

    # 定义阈值范围，当dx小于此值时开始增加执行次数
        x_precision_threshold = 10.0  # 可根据需要调整
        max_repeat_times = 30  # 最大重复次数
    
        if abs(dx) <= x_precision_threshold:
        # 线性关系：差值越小，执行次数越多
        # 当dx=0时执行max_repeat_times次，当dx=threshold时执行1次
            x_repeat_times = int(max_repeat_times - (abs(dx) / x_step_size) * (max_repeat_times - 1)) + 1
        else:
            x_repeat_times = 1
            # 计算步进大小（基于位置PID输出）
        # 更新当前速度记录
        self.x_current_speed = x_actual_speed
        
        # 执行步进
        # print(f"目标偏移: {dx:.2f}, 位置输出: {position_output:.2f}, "
        #       f"速度输出: {speed_output:.2f}, 实际速度: {actual_speed}, "
        #       f"向{direction}步进: {step_position}")
        
        # 使用步进模式的write_step_all函数，使用计算出的速度
        print(f"x_step_position:{x_step_position}")
        if self.servo.current_mode == self.servo.MODE_STEP:
            for i in range(x_repeat_times):
                self.servo.write_step_all(1, x_step_position, self.x_current_speed, self.default_acc)
            self.servo.write_step_all(2, y_step_position, self.y_current_speed, self.default_acc)
        else:
            if not self.servo.read_move_state(1) and not self.servo.read_move_state(2):
                self.x_current_position += x_step_position
                self.y_current_position += y_step_position

                self.servo.move_servo(1, self.x_current_position,0)
                self.servo.move_servo(2, self.y_current_position,0)
                time.sleep(0.01)
            
        return False

    def reset_tracking(self):
        """重置跟踪状态"""
        self.current_position = 0
        self.tracking_active = False
        self.lock_count = 0
        self.current_speed = 0
        self.last_position = 0
        self.position_pid.reset()
        self.speed_pid.reset()
        
        if self.servo.current_mode == self.servo.MODE_STEP:
            self.servo.write_step_all(1, 0, self.default_speed, self.default_acc)
        else:
            self.servo.move_servo(1, 0)
        
        print("跟踪状态已重置")

    def set_x_position_pid_parameters(self, kp=None, ki=None, kd=None):
        """
        设置位置PID参数
        
        Args:
            kp: 位置比例系数
            ki: 位置积分系数
            kd: 位置微分系数
        """
        self.x_position_pid.set_tunings(kp, ki, kd)
        print(f"位置PID参数更新 - Kp={kp}, Ki={ki}, Kd={kd}")


    def set_x_speed_pid_parameters(self, kp=None, ki=None, kd=None):
        """
        设置速度PID参数
        
        Args:
            kp: 速度比例系数
            ki: 速度积分系数
            kd: 速度微分系数
        """
        self.x_speed_pid.set_tunings(kp, ki, kd)
        print(f"速度PID参数更新 - Kp={kp}, Ki={ki}, Kd={kd}")


    def set_y_position_pid_parameters(self, kp=None, ki=None, kd=None):
        """
        设置位置PID参数
        
        Args:
            kp: 位置比例系数
            ki: 位置积分系数
            kd: 位置微分系数
        """
        self.y_position_pid.set_tunings(kp, ki, kd)
        print(f"位置PID参数更新 - Kp={kp}, Ki={ki}, Kd={kd}")


    def set_y_speed_pid_parameters(self, kp=None, ki=None, kd=None):
        """
        设置速度PID参数
        
        Args:
            kp: 速度比例系数
            ki: 速度积分系数
            kd: 速度微分系数
        """
        self.y_speed_pid.set_tunings(kp, ki, kd)
        print(f"速度PID参数更新 - Kp={kp}, Ki={ki}, Kd={kd}")

    def set_tracking_parameters(self, target_threshold=None, max_step_size=None, 
                              min_step_size=None, lock_threshold=None,
                              min_speed=None, max_speed=None):
        """
        设置跟踪参数
        
        Args:
            target_threshold: 目标锁定阈值
            max_step_size: 最大步进大小
            min_step_size: 最小步进大小
            lock_threshold: 连续锁定阈值
            min_speed: 最小速度
            max_speed: 最大速度
        """
        if target_threshold is not None:
            self.target_threshold = target_threshold
        if max_step_size is not None:
            self.max_step_size = max_step_size
        if min_step_size is not None:
            self.min_step_size = min_step_size
        if lock_threshold is not None:
            self.lock_threshold = lock_threshold
        if min_speed is not None:
            self.min_speed = min_speed
        if max_speed is not None:
            self.max_speed = max_speed
        
        print(f"跟踪参数更新 - 目标阈值: {self.target_threshold}, "
              f"最大步进: {self.max_step_size}, 最小步进: {self.min_step_size}, "
              f"锁定阈值: {self.lock_threshold}, 速度范围: {self.min_speed}-{self.max_speed}")

    def set_servo_parameters(self, speed=None, acc=None):
        """
        设置舵机参数
        
        Args:
            speed: 默认速度
            acc: 加速度
        """
        if speed is not None:
            self.default_speed = speed
        if acc is not None:
            self.default_acc = acc
        
        print(f"舵机参数更新 - 默认速度: {self.default_speed}, 加速度: {self.default_acc}")

    def get_status(self):
        """
        获取跟踪器状态
        
        Returns:
            dict: 状态信息
        """
        return {
            'current_position': self.current_position,
            'current_speed': self.current_speed,
            'tracking_active': self.tracking_active,
            'lock_count': self.lock_count,
            'target_threshold': self.target_threshold,
            'position_pid_status': self.position_pid.get_status(),
            'speed_pid_status': self.speed_pid.get_status(),
            'servo_speed': self.default_speed,
            'servo_acc': self.default_acc
        }
# 使用示例
def main():
    servo_controller = None
    try:
        # 创建舵机控制器实例 - 使用步进模式
        servo_controller = STS3032Controller(
            port='/dev/ttyS4', 
            baudrate=1000000, 
            mode=STS3032Controller.MODE_STEP
        )
        
        # 创建PID步进跟踪器
        pid_tracker = StepperPIDTracker(servo_controller)
        
        # 设置PID参数
        pid_tracker.set_pid_parameters(kp=2.0, ki=0.1, kd=0.05)
        
        # 设置跟踪参数
        pid_tracker.set_tracking_parameters(
            target_threshold=8,     # 目标锁定阈值
            max_step_size=150,      # 最大步进大小
            min_step_size=3,        # 最小步进大小
            lock_threshold=3        # 连续锁定阈值
        )
        
        # 设置舵机参数
        pid_tracker.set_servo_parameters(speed=120, acc=60)
        
        print("开始PID步进模式跟踪...")
        
        # 模拟跟踪过程
        test_dx_values = [45, 35, 25, 15, 8, 3, -5, -15, -25, -35, -20, -10, -2, 0, 2, -1, 0]
        
        # 可选：进行PID自动调优
        # pid_tracker.auto_tune_pid(test_dx_values[:10])
        
        for i, dx in enumerate(test_dx_values):
            print(f"\n=== 步骤 {i+1} ===")
            
            # 执行PID跟踪
            if pid_tracker.update_tracking(dx):
                print("目标锁定，跟踪完成！")
                break
                
            # 显示状态信息
            status = pid_tracker.get_status()
            print(f"跟踪状态: {status['tracking_active']}, "
                  f"锁定计数: {status['lock_count']}/{status['target_threshold']}")
            
            time.sleep(1.0)  # 等待一段时间再进行下一步
        
        # 显示最终状态
        print("\n=== 最终状态 ===")
        final_status = pid_tracker.get_status()
        print(f"PID状态: {final_status['pid_status']}")
        
        # 重置位置
        print("\n重置舵机位置...")
        pid_tracker.reset_tracking()
        
        # 持续跟踪示例（注释掉，需要时启用）
        # print("\n开始持续跟踪模式...")
        # while True:
        #     # 这里需要从实际传感器获取dx值
        #     # dx = get_dx_from_sensor()
        #     # 
        #     # if pid_tracker.update_tracking(dx):
        #     #     print("目标锁定，跟踪完成！")
        #     #     break
        #     # 
        #     # time.sleep(0.1)  # 控制跟踪频率
        #     pass
        
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if servo_controller is not None:
            servo_controller.close()

if __name__ == "__main__":
    main()
