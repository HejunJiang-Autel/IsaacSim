# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
外部规划器接口模块
External Planner Interface Module
"""

import json
import socket
import threading
import time
from typing import Dict, List, Optional, Callable, Any
from dataclasses import dataclass, asdict
import numpy as np

try:
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import PoseStamped, Twist, Point
    from sensor_msgs.msg import Imu, Image, LaserScan, PointCloud2
    from std_msgs.msg import Bool, Float32MultiArray, Header
    from nav_msgs.msg import Path, Odometry
    ROS2_AVAILABLE = True
except ImportError:
    ROS2_AVAILABLE = False

try:
    from flask import Flask, request, jsonify
    from flask_cors import CORS
    HTTP_AVAILABLE = True
except ImportError:
    HTTP_AVAILABLE = False


@dataclass
class PlannerCommand:
    """规划器指令"""
    timestamp: float
    command_type: str  # "pose", "velocity", "trajectory", "emergency"
    target_pose: Optional[np.ndarray] = None
    target_velocity: Optional[np.ndarray] = None
    trajectory: Optional[List[np.ndarray]] = None
    emergency_stop: bool = False
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class DroneState:
    """无人机状态"""
    timestamp: float
    position: np.ndarray
    orientation: np.ndarray
    linear_velocity: np.ndarray
    angular_velocity: np.ndarray
    acceleration: np.ndarray
    battery_level: float
    status: str
    sensor_data: Optional[Dict[str, Any]] = None


class BasePlannerInterface:
    """规划器接口基类"""
    
    def __init__(self, drone_sim_callback: Callable[[DroneState], None]):
        self.drone_sim_callback = drone_sim_callback
        self.command_callbacks = []
        self.running = False
        
    def add_command_callback(self, callback: Callable[[PlannerCommand], None]):
        """添加指令回调函数"""
        self.command_callbacks.append(callback)
        
    def send_drone_state(self, state: DroneState):
        """发送无人机状态"""
        self.drone_sim_callback(state)
        
    def process_command(self, command: PlannerCommand):
        """处理规划器指令"""
        for callback in self.command_callbacks:
            callback(command)
            
    def start(self):
        """启动接口"""
        self.running = True
        
    def stop(self):
        """停止接口"""
        self.running = False


class ROS2PlannerInterface(BasePlannerInterface):
    """ROS2规划器接口"""
    
    def __init__(self, drone_sim_callback: Callable[[DroneState], None], 
                 node_name: str = "drone_sim_interface"):
        super().__init__(drone_sim_callback)
        
        if not ROS2_AVAILABLE:
            raise ImportError("ROS2 not available. Please install rclpy.")
            
        if not rclpy.ok():
            rclpy.init()
            
        self.node = Node(node_name)
        self.setup_publishers()
        self.setup_subscribers()
        
    def setup_publishers(self):
        """设置发布者"""
        # 状态发布
        self.state_pub = self.node.create_publisher(
            PoseStamped, '/drone/state/pose', 10
        )
        self.odom_pub = self.node.create_publisher(
            Odometry, '/drone/state/odometry', 10
        )
        self.imu_pub = self.node.create_publisher(
            Imu, '/drone/sensors/imu', 10
        )
        self.camera_pub = self.node.create_publisher(
            Image, '/drone/sensors/camera', 10
        )
        self.lidar_pub = self.node.create_publisher(
            LaserScan, '/drone/sensors/lidar', 10
        )
        self.battery_pub = self.node.create_publisher(
            Float32MultiArray, '/drone/state/battery', 10
        )
        
    def setup_subscribers(self):
        """设置订阅者"""
        # 控制指令订阅
        self.pose_cmd_sub = self.node.create_subscription(
            PoseStamped, '/planner/target_pose',
            self._pose_command_callback, 10
        )
        self.velocity_cmd_sub = self.node.create_subscription(
            Twist, '/planner/target_velocity',
            self._velocity_command_callback, 10
        )
        self.trajectory_cmd_sub = self.node.create_subscription(
            Path, '/planner/trajectory',
            self._trajectory_command_callback, 10
        )
        self.emergency_sub = self.node.create_subscription(
            Bool, '/planner/emergency_stop',
            self._emergency_callback, 10
        )
        
    def _pose_command_callback(self, msg: PoseStamped):
        """位姿指令回调"""
        command = PlannerCommand(
            timestamp=time.time(),
            command_type="pose",
            target_pose=np.array([
                msg.pose.position.x,
                msg.pose.position.y,
                msg.pose.position.z
            ]),
            metadata={
                "frame_id": msg.header.frame_id,
                "stamp": msg.header.stamp
            }
        )
        self.process_command(command)
        
    def _velocity_command_callback(self, msg: Twist):
        """速度指令回调"""
        command = PlannerCommand(
            timestamp=time.time(),
            command_type="velocity",
            target_velocity=np.array([
                msg.linear.x,
                msg.linear.y,
                msg.linear.z,
                msg.angular.x,
                msg.angular.y,
                msg.angular.z
            ])
        )
        self.process_command(command)
        
    def _trajectory_command_callback(self, msg: Path):
        """轨迹指令回调"""
        trajectory = []
        for pose_stamped in msg.poses:
            trajectory.append(np.array([
                pose_stamped.pose.position.x,
                pose_stamped.pose.position.y,
                pose_stamped.pose.position.z
            ]))
            
        command = PlannerCommand(
            timestamp=time.time(),
            command_type="trajectory",
            trajectory=trajectory,
            metadata={
                "frame_id": msg.header.frame_id,
                "stamp": msg.header.stamp
            }
        )
        self.process_command(command)
        
    def _emergency_callback(self, msg: Bool):
        """紧急停止回调"""
        if msg.data:
            command = PlannerCommand(
                timestamp=time.time(),
                command_type="emergency",
                emergency_stop=True
            )
            self.process_command(command)
            
    def publish_drone_state(self, state: DroneState):
        """发布无人机状态"""
        # 发布位姿状态
        pose_msg = PoseStamped()
        pose_msg.header = Header()
        pose_msg.header.stamp = self.node.get_clock().now().to_msg()
        pose_msg.header.frame_id = "world"
        
        pose_msg.pose.position.x = float(state.position[0])
        pose_msg.pose.position.y = float(state.position[1])
        pose_msg.pose.position.z = float(state.position[2])
        
        # 欧拉角转四元数
        from scipy.spatial.transform import Rotation
        r = Rotation.from_euler('xyz', state.orientation)
        quat = r.as_quat()
        
        pose_msg.pose.orientation.x = float(quat[0])
        pose_msg.pose.orientation.y = float(quat[1])
        pose_msg.pose.orientation.z = float(quat[2])
        pose_msg.pose.orientation.w = float(quat[3])
        
        self.state_pub.publish(pose_msg)
        
        # 发布里程计信息
        odom_msg = Odometry()
        odom_msg.header = pose_msg.header
        odom_msg.child_frame_id = "drone"
        
        odom_msg.pose.pose = pose_msg.pose
        
        odom_msg.twist.twist.linear.x = float(state.linear_velocity[0])
        odom_msg.twist.twist.linear.y = float(state.linear_velocity[1])
        odom_msg.twist.twist.linear.z = float(state.linear_velocity[2])
        odom_msg.twist.twist.angular.x = float(state.angular_velocity[0])
        odom_msg.twist.twist.angular.y = float(state.angular_velocity[1])
        odom_msg.twist.twist.angular.z = float(state.angular_velocity[2])
        
        self.odom_pub.publish(odom_msg)
        
        # 发布IMU数据
        if state.sensor_data and 'imu' in state.sensor_data:
            imu_msg = Imu()
            imu_msg.header = pose_msg.header
            
            imu_data = state.sensor_data['imu']
            imu_msg.linear_acceleration.x = float(imu_data['linear_acceleration'][0])
            imu_msg.linear_acceleration.y = float(imu_data['linear_acceleration'][1])
            imu_msg.linear_acceleration.z = float(imu_data['linear_acceleration'][2])
            
            imu_msg.angular_velocity.x = float(imu_data['angular_velocity'][0])
            imu_msg.angular_velocity.y = float(imu_data['angular_velocity'][1])
            imu_msg.angular_velocity.z = float(imu_data['angular_velocity'][2])
            
            self.imu_pub.publish(imu_msg)
            
        # 发布电池状态
        battery_msg = Float32MultiArray()
        battery_msg.data = [float(state.battery_level)]
        self.battery_pub.publish(battery_msg)
        
    def start(self):
        """启动ROS2接口"""
        super().start()
        self.spin_thread = threading.Thread(target=self._spin_loop)
        self.spin_thread.daemon = True
        self.spin_thread.start()
        
    def _spin_loop(self):
        """ROS2自旋循环"""
        while self.running and rclpy.ok():
            rclpy.spin_once(self.node, timeout_sec=0.01)
            
    def stop(self):
        """停止ROS2接口"""
        super().stop()
        if hasattr(self, 'node'):
            self.node.destroy_node()


class TCPPlannerInterface(BasePlannerInterface):
    """TCP规划器接口"""
    
    def __init__(self, drone_sim_callback: Callable[[DroneState], None],
                 host: str = 'localhost', port: int = 8888):
        super().__init__(drone_sim_callback)
        self.host = host
        self.port = port
        self.server_socket = None
        self.client_socket = None
        self.server_thread = None
        
    def start(self):
        """启动TCP服务器"""
        super().start()
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((self.host, self.port))
        self.server_socket.listen(1)
        
        print(f"TCP server listening on {self.host}:{self.port}")
        
        self.server_thread = threading.Thread(target=self._server_loop)
        self.server_thread.daemon = True
        self.server_thread.start()
        
    def _server_loop(self):
        """TCP服务器循环"""
        while self.running:
            try:
                self.client_socket, address = self.server_socket.accept()
                print(f"TCP client connected from {address}")
                
                while self.running:
                    try:
                        data = self.client_socket.recv(4096)
                        if not data:
                            break
                            
                        # 解析JSON指令
                        command_data = json.loads(data.decode('utf-8'))
                        command = self._parse_command(command_data)
                        
                        if command:
                            self.process_command(command)
                            
                        # 发送状态响应
                        response = self._create_state_response()
                        self.client_socket.send(json.dumps(response).encode('utf-8'))
                        
                    except json.JSONDecodeError as e:
                        print(f"Invalid JSON received: {e}")
                    except ConnectionResetError:
                        break
                        
                self.client_socket.close()
                print("TCP client disconnected")
                
            except Exception as e:
                print(f"TCP server error: {e}")
                
    def _parse_command(self, data: Dict) -> Optional[PlannerCommand]:
        """解析指令数据"""
        try:
            command_type = data.get('type', 'pose')
            
            if command_type == 'pose':
                return PlannerCommand(
                    timestamp=time.time(),
                    command_type='pose',
                    target_pose=np.array(data['position']),
                    metadata=data.get('metadata', {})
                )
            elif command_type == 'velocity':
                return PlannerCommand(
                    timestamp=time.time(),
                    command_type='velocity',
                    target_velocity=np.array(data['velocity']),
                    metadata=data.get('metadata', {})
                )
            elif command_type == 'trajectory':
                return PlannerCommand(
                    timestamp=time.time(),
                    command_type='trajectory',
                    trajectory=[np.array(point) for point in data['trajectory']],
                    metadata=data.get('metadata', {})
                )
            elif command_type == 'emergency':
                return PlannerCommand(
                    timestamp=time.time(),
                    command_type='emergency',
                    emergency_stop=True,
                    metadata=data.get('metadata', {})
                )
                
        except Exception as e:
            print(f"Error parsing command: {e}")
            return None
            
    def _create_state_response(self) -> Dict:
        """创建状态响应"""
        # 这里需要从无人机仿真获取实际状态
        # 简化实现
        return {
            'timestamp': time.time(),
            'status': 'running',
            'message': 'State data will be provided by drone simulation'
        }
        
    def send_drone_state(self, state: DroneState):
        """发送无人机状态"""
        if self.client_socket:
            try:
                state_data = {
                    'timestamp': state.timestamp,
                    'position': state.position.tolist(),
                    'orientation': state.orientation.tolist(),
                    'linear_velocity': state.linear_velocity.tolist(),
                    'angular_velocity': state.angular_velocity.tolist(),
                    'acceleration': state.acceleration.tolist(),
                    'battery_level': state.battery_level,
                    'status': state.status
                }
                
                if state.sensor_data:
                    state_data['sensor_data'] = state.sensor_data
                    
                self.client_socket.send(json.dumps(state_data).encode('utf-8'))
                
            except Exception as e:
                print(f"Error sending state: {e}")
                
    def stop(self):
        """停止TCP接口"""
        super().stop()
        if self.client_socket:
            self.client_socket.close()
        if self.server_socket:
            self.server_socket.close()


class HTTPPlannerInterface(BasePlannerInterface):
    """HTTP规划器接口"""
    
    def __init__(self, drone_sim_callback: Callable[[DroneState], None],
                 host: str = 'localhost', port: int = 5000):
        super().__init__(drone_sim_callback)
        
        if not HTTP_AVAILABLE:
            raise ImportError("Flask not available. Please install flask.")
            
        self.host = host
        self.port = port
        self.app = Flask(__name__)
        CORS(self.app)
        self.current_state = None
        self.setup_routes()
        
    def setup_routes(self):
        """设置HTTP路由"""
        
        @self.app.route('/drone/state', methods=['GET'])
        def get_state():
            """获取无人机状态"""
            if self.current_state:
                return jsonify({
                    'timestamp': self.current_state.timestamp,
                    'position': self.current_state.position.tolist(),
                    'orientation': self.current_state.orientation.tolist(),
                    'linear_velocity': self.current_state.linear_velocity.tolist(),
                    'angular_velocity': self.current_state.angular_velocity.tolist(),
                    'acceleration': self.current_state.acceleration.tolist(),
                    'battery_level': self.current_state.battery_level,
                    'status': self.current_state.status
                })
            else:
                return jsonify({'error': 'No state available'}), 404
                
        @self.app.route('/drone/control/pose', methods=['POST'])
        def set_pose():
            """设置目标位姿"""
            data = request.json
            command = PlannerCommand(
                timestamp=time.time(),
                command_type='pose',
                target_pose=np.array(data['position']),
                metadata=data.get('metadata', {})
            )
            self.process_command(command)
            return jsonify({'status': 'success'})
            
        @self.app.route('/drone/control/velocity', methods=['POST'])
        def set_velocity():
            """设置目标速度"""
            data = request.json
            command = PlannerCommand(
                timestamp=time.time(),
                command_type='velocity',
                target_velocity=np.array(data['velocity']),
                metadata=data.get('metadata', {})
            )
            self.process_command(command)
            return jsonify({'status': 'success'})
            
        @self.app.route('/drone/control/trajectory', methods=['POST'])
        def set_trajectory():
            """设置轨迹"""
            data = request.json
            command = PlannerCommand(
                timestamp=time.time(),
                command_type='trajectory',
                trajectory=[np.array(point) for point in data['trajectory']],
                metadata=data.get('metadata', {})
            )
            self.process_command(command)
            return jsonify({'status': 'success'})
            
        @self.app.route('/drone/control/emergency', methods=['POST'])
        def emergency_stop():
            """紧急停止"""
            command = PlannerCommand(
                timestamp=time.time(),
                command_type='emergency',
                emergency_stop=True
            )
            self.process_command(command)
            return jsonify({'status': 'emergency_stop_activated'})
            
        @self.app.route('/drone/sensors/<sensor_type>', methods=['GET'])
        def get_sensor_data(sensor_type):
            """获取传感器数据"""
            if self.current_state and self.current_state.sensor_data:
                sensor_data = self.current_state.sensor_data.get(sensor_type)
                if sensor_data:
                    return jsonify(sensor_data)
            return jsonify({'error': f'No {sensor_type} data available'}), 404
            
    def start(self):
        """启动HTTP服务器"""
        super().start()
        self.server_thread = threading.Thread(
            target=lambda: self.app.run(host=self.host, port=self.port, debug=False)
        )
        self.server_thread.daemon = True
        self.server_thread.start()
        print(f"HTTP server running on http://{self.host}:{self.port}")
        
    def send_drone_state(self, state: DroneState):
        """更新无人机状态"""
        self.current_state = state
        
    def stop(self):
        """停止HTTP接口"""
        super().stop()


class PlannerInterfaceFactory:
    """规划器接口工厂"""
    
    @staticmethod
    def create_interface(interface_type: str, 
                        drone_sim_callback: Callable[[DroneState], None],
                        **kwargs) -> BasePlannerInterface:
        """创建规划器接口"""
        
        if interface_type.lower() == 'ros2':
            return ROS2PlannerInterface(drone_sim_callback, **kwargs)
        elif interface_type.lower() == 'tcp':
            return TCPPlannerInterface(drone_sim_callback, **kwargs)
        elif interface_type.lower() == 'http':
            return HTTPPlannerInterface(drone_sim_callback, **kwargs)
        else:
            raise ValueError(f"Unsupported interface type: {interface_type}")


# 示例使用
if __name__ == "__main__":
    def dummy_drone_callback(state: DroneState):
        print(f"Received drone state: {state.position}")
        
    def command_callback(command: PlannerCommand):
        print(f"Received command: {command.command_type}")
        
    # 创建接口
    interface = PlannerInterfaceFactory.create_interface(
        'tcp', dummy_drone_callback, port=8888
    )
    
    # 添加指令回调
    interface.add_command_callback(command_callback)
    
    # 启动接口
    interface.start()
    
    try:
        # 模拟运行
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Stopping interface...")
        interface.stop()