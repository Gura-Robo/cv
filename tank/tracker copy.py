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
    SMS_STS_MODE = 0x4D             # 工作模式寄存器地址 (77)
    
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
            self.init_servo(1, mode, 0)
            self.init_servo(2, mode, 0)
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
    
    def set_servo_mode(self, servo_id, mode):
        """
        设置舵机工作模式
        
        Args:
            servo_id: 舵机ID (1-254)
            mode: 工作模式 (0-位置, 1-恒速, 2-PWM, 3-步进)
        """
        data = [mode]
        self.gen_write(servo_id, self.SMS_STS_MODE, data, 1)
        
        self.current_mode = mode
        mode_names = {0: "位置模式", 1: "恒速模式", 2: "PWM模式", 3: "步进模式"}
        print(f"设置舵机 {servo_id} 工作模式为: {mode_names.get(mode, '未知模式')}")
        
        # 等待舵机处理模式切换
        time.sleep(0.1)
    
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
    
    def write_step_position(self, servo_id, position):
        """
        步进模式下设置目标位置
        
        Args:
            servo_id: 舵机ID (uint8_t)
            position: 目标位置 (int16_t, -30719~+30719，单位0.088度)
        """
        # 处理负数位置
        if position < 0:
            position = -position
            position |= (1 << 15)  # 设置符号位
        
        # 位置值转换
        pos_l, pos_h = self.host2scs(position)
        data = [pos_l, pos_h]
        
        self.gen_write(servo_id, self.SMS_STS_GOAL_POSITION_L, data, 2)
        
        # 调试输出
        print(f"步进模式位置设置 - 舵机ID: {servo_id}, 位置: {position}")
    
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
    
    def move_servo(self, servo_id, value):
        """
        根据当前模式控制舵机
        
        Args:
            servo_id: 舵机ID (uint8_t)
            value: 控制值 (位置模式为位置，恒速模式为速度，步进模式为位置)
        """
        if self.current_mode == self.MODE_POSITION:
            self.move_servo_position(servo_id, value)
        elif self.current_mode == self.MODE_SPEED:
            self.move_servo_speed(servo_id, value)
        elif self.current_mode == self.MODE_STEP:
            # 步进模式使用步进位置控制
            self.write_step_position(servo_id, value)
        else:
            print(f"暂不支持模式 {self.current_mode} 的控制")
    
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

class StepperTracker:
    def __init__(self, servo_controller):
        self.servo = servo_controller
        self.add = 0  # 累积偏移量
        self.dx = 0   # 当前偏移量
        self.current_position = 0  # 当前位置
        self.step_size = 5  # 步进大小 (可调整)
        self.default_speed = 100  # 默认速度
        self.default_acc = 0     # 默认加速度

    def update_dx(self, new_dx):
        """更新当前偏移量"""
        self.dx = new_dx

    def target2(self, dx):
        """
        步进模式目标跟踪
        
        Args:
            dx: 目标偏移量
            
        Returns:
            bool: True表示目标已锁定，False表示仍在追踪中
        """
        self.dx = dx
        
        if self.dx > 25:
            print(f"目标在右侧 (dx={self.dx})，向右步进到位置: {self.current_position}")
            # 使用步进模式的write_step_all函数
            if self.servo.current_mode == self.servo.MODE_STEP:
                self.servo.write_step_all(1, self.step_size, self.default_speed, self.default_acc)
            else:
                self.servo.move_servo(1, self.current_position)
                
        elif self.dx < -25:
            # 目标在左侧，向左步进
            print(f"目标在左侧 (dx={self.dx})，向左步进到位置: {self.current_position}")
            
            # 使用步进模式的write_step_all函数
            if self.servo.current_mode == self.servo.MODE_STEP:
                self.servo.write_step_all(1, -self.step_size, self.default_speed, self.default_acc)
            else:
                self.servo.move_servo(1, self.current_position)
        else:
            # 目标已锁定，停止追踪
            print(f"目标锁定 (dx={self.dx})，停止追踪")
            return True  # 返回True表示目标已锁定
        
        return False  # 返回False表示仍在追踪中

    def reset_position(self):
        """重置当前位置"""
        self.current_position = 0
        if self.servo.current_mode == self.servo.MODE_STEP:
            self.servo.write_step_all(1, self.current_position, self.default_speed, self.default_acc)
        else:
            self.servo.move_servo(1, self.current_position)

    def set_step_parameters(self, step_size=None, speed=None, acc=None):
        """
        设置步进参数
        
        Args:
            step_size: 步进大小
            speed: 速度
            acc: 加速度
        """
        if step_size is not None:
            self.step_size = step_size
        if speed is not None:
            self.default_speed = speed
        if acc is not None:
            self.default_acc = acc
        
        print(f"步进参数设置 - 步进大小: {self.step_size}, 速度: {self.default_speed}, 加速度: {self.default_acc}")

# 使用示例
def main():
    servo_controller = None
    try:
        # 创建舵机控制器实例 - 使用步进模式
        servo_controller = STS3032Controller(
            port='/dev/ttyS4', 
            baudrate=1000000, 
            mode=STS3032Controller.MODE_STEP  # 设置为步进模式
        )
        
        # 创建步进跟踪器
        tracker = StepperTracker(servo_controller)
        
        # 设置步进参数
        tracker.set_step_parameters(step_size=50, speed=150, acc=80)
        
        print("开始步进模式跟踪...")
        
        # 模拟跟踪过程
        test_dx_values = [40, 30, 40, -45, -30, -50, -30, 5, 0]  # 模拟的偏移量序列
        
        for i, dx in enumerate(test_dx_values):
            print(f"\n=== 步骤 {i+1} ===")
            # 执行目标跟踪
            if tracker.target2(dx):
                print("目标锁定，跟踪完成！")
                break
                
            time.sleep(1.5)  # 等待一段时间再进行下一步
        
        # 重置位置
        print("\n重置舵机位置...")
        tracker.reset_position()
        
    except Exception as e:
        print(f"错误: {e}")
    finally:
        if servo_controller is not None:
            servo_controller.close()

if __name__ == "__main__":
    main()
