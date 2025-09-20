# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
无人机仿真框架 - 用于接入外部规划器
Drone Simulation Framework for External Planner Integration
"""

import numpy as np
import time
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum
import threading
import queue

from isaacsim import SimulationApp
from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid, VisualCuboid
from isaacsim.core.prims import RigidPrim, GeometryPrim
from isaacsim.sensors.camera import Camera
from isaacsim.sensors.lidar import Lidar
from isaacsim.sensors.imu import Imu
from isaacsim.robot.wheeled_robots.controllers import BaseController


class DroneState(Enum):
    """无人机状态枚举"""
    IDLE = "idle"
    TAKEOFF = "takeoff"
    HOVER = "hover"
    FLYING = "flying"
    LANDING = "landing"
    EMERGENCY = "emergency"


@dataclass
class DroneConfig:
    """无人机配置参数"""
    # 物理参数
    mass: float = 1.0  # kg
    arm_length: float = 0.25  # m
    max_thrust: float = 20.0  # N
    max_angular_velocity: float = 10.0  # rad/s
    
    # 传感器配置
    camera_resolution: Tuple[int, int] = (640, 480)
    camera_fov: float = 90.0  # degrees
    lidar_range: float = 50.0  # m
    imu_frequency: float = 100.0  # Hz
    
    # 控制参数
    control_frequency: float = 50.0  # Hz
    position_tolerance: float = 0.1  # m
    orientation_tolerance: float = 0.1  # rad


@dataclass
class DroneStateData:
    """无人机状态数据"""
    timestamp: float
    position: np.ndarray  # [x, y, z]
    orientation: np.ndarray  # [roll, pitch, yaw]
    linear_velocity: np.ndarray  # [vx, vy, vz]
    angular_velocity: np.ndarray  # [wx, wy, wz]
    acceleration: np.ndarray  # [ax, ay, az]
    battery_level: float
    state: DroneState


@dataclass
class ControlCommand:
    """控制指令"""
    timestamp: float
    target_position: np.ndarray
    target_orientation: np.ndarray
    target_velocity: np.ndarray
    target_angular_velocity: np.ndarray
    thrust: float
    emergency_stop: bool = False


class DroneController:
    """无人机控制器"""
    
    def __init__(self, config: DroneConfig):
        self.config = config
        self.current_state = DroneState.IDLE
        self.current_pose = np.zeros(6)  # [x, y, z, roll, pitch, yaw]
        self.current_velocity = np.zeros(6)
        self.target_pose = np.zeros(6)
        self.control_thread = None
        self.control_queue = queue.Queue()
        self.state_publisher = None
        
    def set_target_pose(self, position: np.ndarray, orientation: np.ndarray):
        """设置目标位姿"""
        self.target_pose[:3] = position
        self.target_pose[3:] = orientation
        
    def set_target_velocity(self, linear_vel: np.ndarray, angular_vel: np.ndarray):
        """设置目标速度"""
        self.target_velocity[:3] = linear_vel
        self.target_velocity[3:] = angular_vel
        
    def compute_control_output(self) -> np.ndarray:
        """计算控制输出"""
        # 简化的PID控制器
        position_error = self.target_pose[:3] - self.current_pose[:3]
        orientation_error = self.target_pose[3:] - self.current_pose[3:]
        
        # 位置控制
        position_control = self._pid_control(
            position_error, 
            self.current_velocity[:3],
            kp=2.0, ki=0.1, kd=0.5
        )
        
        # 姿态控制
        orientation_control = self._pid_control(
            orientation_error,
            self.current_velocity[3:],
            kp=1.0, ki=0.05, kd=0.2
        )
        
        # 转换为电机推力指令
        thrust_commands = self._convert_to_thrust_commands(
            position_control, orientation_control
        )
        
        return thrust_commands
    
    def _pid_control(self, error: np.ndarray, derivative: np.ndarray, 
                    kp: float, ki: float, kd: float) -> np.ndarray:
        """PID控制器"""
        # 简化的PID实现
        proportional = kp * error
        derivative_term = kd * derivative
        # 积分项需要积分器状态，这里简化处理
        integral = np.zeros_like(error)
        
        return proportional + integral + derivative_term
    
    def _convert_to_thrust_commands(self, position_control: np.ndarray, 
                                  orientation_control: np.ndarray) -> np.ndarray:
        """将控制输出转换为电机推力指令"""
        # 四旋翼推力分配
        base_thrust = position_control[2] + self.config.mass * 9.81
        
        # 姿态控制力矩
        roll_moment = orientation_control[0] * self.config.arm_length
        pitch_moment = orientation_control[1] * self.config.arm_length
        yaw_moment = orientation_control[2]
        
        # 电机推力分配 (前-右-后-左)
        motor_thrusts = np.array([
            base_thrust - roll_moment + pitch_moment + yaw_moment,  # 前
            base_thrust + roll_moment + pitch_moment - yaw_moment,  # 右
            base_thrust + roll_moment - pitch_moment + yaw_moment,  # 后
            base_thrust - roll_moment - pitch_moment - yaw_moment   # 左
        ])
        
        # 限制推力范围
        motor_thrusts = np.clip(motor_thrusts, 0, self.config.max_thrust)
        
        return motor_thrusts


class DroneSimulation:
    """无人机仿真主类"""
    
    def __init__(self, config: DroneConfig):
        self.config = config
        self.world = None
        self.drone_prim = None
        self.controller = DroneController(config)
        self.sensors = {}
        self.state_data = None
        self.running = False
        
        # 外部规划器接口
        self.external_planner_interface = None
        
    def initialize_simulation(self, headless: bool = False):
        """初始化仿真环境"""
        # 启动Isaac Sim
        self.simulation_app = SimulationApp({
            "headless": headless,
            "width": 1280,
            "height": 720
        })
        
        # 创建仿真世界
        self.world = World(stage_units_in_meters=1.0)
        
        # 添加地面
        self.world.scene.add_default_ground_plane()
        
        # 创建无人机
        self._create_drone()
        
        # 初始化传感器
        self._setup_sensors()
        
        # 初始化外部规划器接口
        self._setup_external_planner_interface()
        
        self.world.reset()
        self.running = True
        
    def _create_drone(self):
        """创建无人机模型"""
        # 创建无人机主体
        self.drone_prim = self.world.scene.add(
            DynamicCuboid(
                prim_path="/World/Drone/Body",
                name="drone_body",
                position=np.array([0, 0, 1.0]),
                size=np.array([0.3, 0.3, 0.1]),
                mass=self.config.mass
            )
        )
        
        # 添加旋翼
        for i, (x, y) in enumerate([(0.2, 0), (0, 0.2), (-0.2, 0), (0, -0.2)]):
            rotor_prim = self.world.scene.add(
                VisualCuboid(
                    prim_path=f"/World/Drone/Rotor_{i}",
                    name=f"rotor_{i}",
                    position=np.array([x, y, 0.05]),
                    size=np.array([0.1, 0.1, 0.02]),
                    color=np.array([100, 100, 100])
                )
            )
        
        # 添加物理属性
        rigid_prim = RigidPrim("/World/Drone/Body")
        geometry_prim = GeometryPrim("/World/Drone/Body")
        geometry_prim.apply_collision_apis()
        
    def _setup_sensors(self):
        """设置传感器"""
        # IMU传感器
        self.sensors['imu'] = Imu(
            prim_path="/World/Drone/Body/IMU",
            name="drone_imu",
            frequency=self.config.imu_frequency
        )
        
        # 相机传感器
        self.sensors['camera'] = Camera(
            prim_path="/World/Drone/Body/Camera",
            name="drone_camera",
            resolution=self.config.camera_resolution,
            fov=self.config.camera_fov
        )
        
        # 激光雷达传感器
        self.sensors['lidar'] = Lidar(
            prim_path="/World/Drone/Body/Lidar",
            name="drone_lidar",
            range_max=self.config.lidar_range
        )
        
    def _setup_external_planner_interface(self):
        """设置外部规划器接口"""
        self.external_planner_interface = ExternalPlannerInterface(
            drone_sim=self,
            config=self.config
        )
        
    def get_drone_state(self) -> DroneStateData:
        """获取无人机当前状态"""
        if self.drone_prim is None:
            return None
            
        # 获取位置和姿态
        position = self.drone_prim.get_world_pose()[:3]
        orientation = self.drone_prim.get_world_pose()[3:]
        
        # 获取速度
        linear_velocity = self.drone_prim.get_linear_velocity()
        angular_velocity = self.drone_prim.get_angular_velocity()
        
        # 获取加速度（从IMU）
        acceleration = np.zeros(3)
        if 'imu' in self.sensors:
            imu_data = self.sensors['imu'].get_data()
            if imu_data is not None:
                acceleration = imu_data['linear_acceleration']
        
        return DroneStateData(
            timestamp=time.time(),
            position=position,
            orientation=orientation,
            linear_velocity=linear_velocity,
            angular_velocity=angular_velocity,
            acceleration=acceleration,
            battery_level=1.0,  # 简化处理
            state=self.controller.current_state
        )
        
    def apply_control_command(self, command: ControlCommand):
        """应用控制指令"""
        if command.emergency_stop:
            self.controller.current_state = DroneState.EMERGENCY
            return
            
        # 设置目标位姿
        self.controller.set_target_pose(
            command.target_position,
            command.target_orientation
        )
        
        # 设置目标速度
        self.controller.set_target_velocity(
            command.target_velocity,
            command.target_angular_velocity
        )
        
        # 计算控制输出
        thrust_commands = self.controller.compute_control_output()
        
        # 应用推力到无人机
        self._apply_thrust_commands(thrust_commands)
        
    def _apply_thrust_commands(self, thrust_commands: np.ndarray):
        """应用推力指令到无人机"""
        # 这里需要根据具体的物理引擎API来实现
        # 简化实现：直接设置位置和姿态
        if self.drone_prim is not None:
            # 获取当前状态
            current_pose = self.drone_prim.get_world_pose()
            
            # 根据推力计算新的位姿
            # 这里需要更复杂的物理计算
            new_position = current_pose[:3] + np.array([0, 0, 0.01])  # 简化
            new_orientation = current_pose[3:]
            
            # 设置新位姿
            self.drone_prim.set_world_pose(
                position=new_position,
                orientation=new_orientation
            )
            
    def run_simulation(self):
        """运行仿真主循环"""
        while self.simulation_app.is_running() and self.running:
            # 更新仿真
            self.world.step(render=True)
            
            # 获取当前状态
            self.state_data = self.get_drone_state()
            
            # 更新外部规划器接口
            if self.external_planner_interface:
                self.external_planner_interface.update()
            
            # 处理控制指令
            self._process_control_commands()
            
    def _process_control_commands(self):
        """处理控制指令队列"""
        try:
            while not self.controller.control_queue.empty():
                command = self.controller.control_queue.get_nowait()
                self.apply_control_command(command)
        except queue.Empty:
            pass
            
    def stop_simulation(self):
        """停止仿真"""
        self.running = False
        if self.external_planner_interface:
            self.external_planner_interface.cleanup()
        self.simulation_app.close()


class ExternalPlannerInterface:
    """外部规划器接口"""
    
    def __init__(self, drone_sim: DroneSimulation, config: DroneConfig):
        self.drone_sim = drone_sim
        self.config = config
        self.interface_type = "ros2"  # 默认使用ROS2
        
        # 根据接口类型初始化
        if self.interface_type == "ros2":
            self._setup_ros2_interface()
        elif self.interface_type == "tcp":
            self._setup_tcp_interface()
        elif self.interface_type == "http":
            self._setup_http_interface()
            
    def _setup_ros2_interface(self):
        """设置ROS2接口"""
        try:
            import rclpy
            from rclpy.node import Node
            from geometry_msgs.msg import PoseStamped, Twist
            from sensor_msgs.msg import Imu, Image, LaserScan
            from std_msgs.msg import Bool
            
            if not rclpy.ok():
                rclpy.init()
                
            self.ros_node = Node('drone_sim_interface')
            
            # 发布者
            self.state_pub = self.ros_node.create_publisher(
                PoseStamped, '/drone/state', 10
            )
            self.imu_pub = self.ros_node.create_publisher(
                Imu, '/drone/imu', 10
            )
            self.camera_pub = self.ros_node.create_publisher(
                Image, '/drone/camera', 10
            )
            self.lidar_pub = self.ros_node.create_publisher(
                LaserScan, '/drone/lidar', 10
            )
            
            # 订阅者
            self.control_sub = self.ros_node.create_subscription(
                PoseStamped, '/planner/target_pose', 
                self._control_callback, 10
            )
            self.emergency_sub = self.ros_node.create_subscription(
                Bool, '/planner/emergency_stop',
                self._emergency_callback, 10
            )
            
        except ImportError:
            print("ROS2 not available, falling back to TCP interface")
            self.interface_type = "tcp"
            self._setup_tcp_interface()
            
    def _setup_tcp_interface(self):
        """设置TCP接口"""
        import socket
        import json
        
        self.tcp_server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.tcp_server.bind(('localhost', 8888))
        self.tcp_server.listen(1)
        
        # 启动TCP服务器线程
        self.tcp_thread = threading.Thread(target=self._tcp_server_loop)
        self.tcp_thread.daemon = True
        self.tcp_thread.start()
        
    def _setup_http_interface(self):
        """设置HTTP接口"""
        from flask import Flask, request, jsonify
        
        self.http_app = Flask(__name__)
        
        @self.http_app.route('/drone/state', methods=['GET'])
        def get_state():
            state = self.drone_sim.get_drone_state()
            return jsonify({
                'position': state.position.tolist(),
                'orientation': state.orientation.tolist(),
                'velocity': state.linear_velocity.tolist(),
                'angular_velocity': state.angular_velocity.tolist()
            })
            
        @self.http_app.route('/drone/control', methods=['POST'])
        def set_control():
            data = request.json
            command = ControlCommand(
                timestamp=time.time(),
                target_position=np.array(data['position']),
                target_orientation=np.array(data['orientation']),
                target_velocity=np.array(data.get('velocity', [0, 0, 0])),
                target_angular_velocity=np.array(data.get('angular_velocity', [0, 0, 0])),
                thrust=data.get('thrust', 0.0)
            )
            self.drone_sim.controller.control_queue.put(command)
            return jsonify({'status': 'success'})
            
    def update(self):
        """更新接口"""
        if self.interface_type == "ros2":
            self._update_ros2()
        elif self.interface_type == "tcp":
            self._update_tcp()
        elif self.interface_type == "http":
            pass  # HTTP是事件驱动的
            
    def _update_ros2(self):
        """更新ROS2接口"""
        if hasattr(self, 'ros_node'):
            rclpy.spin_once(self.ros_node, timeout_sec=0.0)
            
            # 发布状态数据
            state = self.drone_sim.get_drone_state()
            if state:
                self._publish_ros2_state(state)
                
    def _update_tcp(self):
        """更新TCP接口"""
        # TCP更新在独立线程中处理
        pass
        
    def _publish_ros2_state(self, state: DroneStateData):
        """发布ROS2状态消息"""
        if hasattr(self, 'state_pub'):
            from geometry_msgs.msg import PoseStamped
            from std_msgs.msg import Header
            
            msg = PoseStamped()
            msg.header = Header()
            msg.header.stamp = self.ros_node.get_clock().now().to_msg()
            msg.header.frame_id = "world"
            
            msg.pose.position.x = float(state.position[0])
            msg.pose.position.y = float(state.position[1])
            msg.pose.position.z = float(state.position[2])
            
            # 将欧拉角转换为四元数
            from scipy.spatial.transform import Rotation
            r = Rotation.from_euler('xyz', state.orientation)
            quat = r.as_quat()
            
            msg.pose.orientation.x = float(quat[0])
            msg.pose.orientation.y = float(quat[1])
            msg.pose.orientation.z = float(quat[2])
            msg.pose.orientation.w = float(quat[3])
            
            self.state_pub.publish(msg)
            
    def _control_callback(self, msg):
        """ROS2控制回调"""
        from geometry_msgs.msg import PoseStamped
        
        if isinstance(msg, PoseStamped):
            command = ControlCommand(
                timestamp=time.time(),
                target_position=np.array([
                    msg.pose.position.x,
                    msg.pose.position.y,
                    msg.pose.position.z
                ]),
                target_orientation=np.array([0, 0, 0]),  # 简化处理
                target_velocity=np.zeros(3),
                target_angular_velocity=np.zeros(3),
                thrust=0.0
            )
            self.drone_sim.controller.control_queue.put(command)
            
    def _emergency_callback(self, msg):
        """ROS2紧急停止回调"""
        from std_msgs.msg import Bool
        
        if isinstance(msg, Bool) and msg.data:
            command = ControlCommand(
                timestamp=time.time(),
                target_position=np.zeros(3),
                target_orientation=np.zeros(3),
                target_velocity=np.zeros(3),
                target_angular_velocity=np.zeros(3),
                thrust=0.0,
                emergency_stop=True
            )
            self.drone_sim.controller.control_queue.put(command)
            
    def _tcp_server_loop(self):
        """TCP服务器循环"""
        while self.drone_sim.running:
            try:
                client_socket, address = self.tcp_server.accept()
                print(f"TCP connection from {address}")
                
                while True:
                    data = client_socket.recv(1024)
                    if not data:
                        break
                        
                    try:
                        command_data = json.loads(data.decode())
                        command = ControlCommand(
                            timestamp=time.time(),
                            target_position=np.array(command_data['position']),
                            target_orientation=np.array(command_data['orientation']),
                            target_velocity=np.array(command_data.get('velocity', [0, 0, 0])),
                            target_angular_velocity=np.array(command_data.get('angular_velocity', [0, 0, 0])),
                            thrust=command_data.get('thrust', 0.0)
                        )
                        self.drone_sim.controller.control_queue.put(command)
                        
                        # 发送状态响应
                        state = self.drone_sim.get_drone_state()
                        response = {
                            'position': state.position.tolist(),
                            'orientation': state.orientation.tolist(),
                            'velocity': state.linear_velocity.tolist()
                        }
                        client_socket.send(json.dumps(response).encode())
                        
                    except json.JSONDecodeError:
                        print("Invalid JSON received")
                        
                client_socket.close()
                
            except Exception as e:
                print(f"TCP server error: {e}")
                
    def cleanup(self):
        """清理资源"""
        if self.interface_type == "ros2" and hasattr(self, 'ros_node'):
            self.ros_node.destroy_node()
        elif self.interface_type == "tcp" and hasattr(self, 'tcp_server'):
            self.tcp_server.close()


def main():
    """主函数示例"""
    # 创建无人机配置
    config = DroneConfig(
        mass=1.0,
        arm_length=0.25,
        max_thrust=20.0,
        camera_resolution=(640, 480),
        lidar_range=50.0
    )
    
    # 创建仿真实例
    drone_sim = DroneSimulation(config)
    
    try:
        # 初始化仿真
        drone_sim.initialize_simulation(headless=False)
        
        # 运行仿真
        drone_sim.run_simulation()
        
    except KeyboardInterrupt:
        print("Simulation interrupted by user")
    finally:
        # 清理资源
        drone_sim.stop_simulation()


if __name__ == "__main__":
    main()