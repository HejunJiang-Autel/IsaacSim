# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
外部规划器客户端示例
External Planner Client Example
"""

import json
import socket
import time
import threading
import numpy as np
from typing import List, Dict, Any, Optional
import argparse

try:
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import PoseStamped, Twist, Point
    from sensor_msgs.msg import Imu, Image, LaserScan
    from std_msgs.msg import Bool, Float32MultiArray
    from nav_msgs.msg import Path, Odometry
    ROS2_AVAILABLE = True
except ImportError:
    ROS2_AVAILABLE = False

try:
    import requests
    HTTP_AVAILABLE = True
except ImportError:
    HTTP_AVAILABLE = False


class BasePlannerClient:
    """规划器客户端基类"""
    
    def __init__(self):
        self.running = False
        self.drone_state = None
        self.state_callbacks = []
        
    def add_state_callback(self, callback):
        """添加状态回调"""
        self.state_callbacks.append(callback)
        
    def notify_state_change(self, state):
        """通知状态变化"""
        self.drone_state = state
        for callback in self.state_callbacks:
            callback(state)
            
    def send_pose_command(self, position: np.ndarray, orientation: np.ndarray = None):
        """发送位姿指令"""
        raise NotImplementedError
        
    def send_velocity_command(self, linear_vel: np.ndarray, angular_vel: np.ndarray = None):
        """发送速度指令"""
        raise NotImplementedError
        
    def send_trajectory_command(self, trajectory: List[np.ndarray]):
        """发送轨迹指令"""
        raise NotImplementedError
        
    def send_emergency_stop(self):
        """发送紧急停止指令"""
        raise NotImplementedError
        
    def start(self):
        """启动客户端"""
        self.running = True
        
    def stop(self):
        """停止客户端"""
        self.running = False


class TCPPlannerClient(BasePlannerClient):
    """TCP规划器客户端"""
    
    def __init__(self, host: str = 'localhost', port: int = 8888):
        super().__init__()
        self.host = host
        self.port = port
        self.socket = None
        self.receive_thread = None
        
    def start(self):
        """启动TCP客户端"""
        super().start()
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        
        try:
            self.socket.connect((self.host, self.port))
            print(f"Connected to TCP server at {self.host}:{self.port}")
            
            # 启动接收线程
            self.receive_thread = threading.Thread(target=self._receive_loop)
            self.receive_thread.daemon = True
            self.receive_thread.start()
            
        except ConnectionRefusedError:
            print(f"Failed to connect to {self.host}:{self.port}")
            raise
            
    def _receive_loop(self):
        """接收循环"""
        while self.running:
            try:
                data = self.socket.recv(4096)
                if not data:
                    break
                    
                state_data = json.loads(data.decode('utf-8'))
                self._parse_state(state_data)
                
            except json.JSONDecodeError as e:
                print(f"Invalid JSON received: {e}")
            except Exception as e:
                print(f"Receive error: {e}")
                break
                
    def _parse_state(self, data: Dict):
        """解析状态数据"""
        state = {
            'timestamp': data.get('timestamp', time.time()),
            'position': np.array(data.get('position', [0, 0, 0])),
            'orientation': np.array(data.get('orientation', [0, 0, 0])),
            'linear_velocity': np.array(data.get('linear_velocity', [0, 0, 0])),
            'angular_velocity': np.array(data.get('angular_velocity', [0, 0, 0])),
            'acceleration': np.array(data.get('acceleration', [0, 0, 0])),
            'battery_level': data.get('battery_level', 1.0),
            'status': data.get('status', 'unknown')
        }
        
        self.notify_state_change(state)
        
    def _send_command(self, command_data: Dict):
        """发送指令"""
        if self.socket:
            try:
                self.socket.send(json.dumps(command_data).encode('utf-8'))
            except Exception as e:
                print(f"Send error: {e}")
                
    def send_pose_command(self, position: np.ndarray, orientation: np.ndarray = None):
        """发送位姿指令"""
        command = {
            'type': 'pose',
            'position': position.tolist(),
            'orientation': orientation.tolist() if orientation is not None else [0, 0, 0],
            'timestamp': time.time()
        }
        self._send_command(command)
        
    def send_velocity_command(self, linear_vel: np.ndarray, angular_vel: np.ndarray = None):
        """发送速度指令"""
        command = {
            'type': 'velocity',
            'velocity': np.concatenate([linear_vel, angular_vel or np.zeros(3)]).tolist(),
            'timestamp': time.time()
        }
        self._send_command(command)
        
    def send_trajectory_command(self, trajectory: List[np.ndarray]):
        """发送轨迹指令"""
        command = {
            'type': 'trajectory',
            'trajectory': [point.tolist() for point in trajectory],
            'timestamp': time.time()
        }
        self._send_command(command)
        
    def send_emergency_stop(self):
        """发送紧急停止指令"""
        command = {
            'type': 'emergency',
            'timestamp': time.time()
        }
        self._send_command(command)
        
    def stop(self):
        """停止TCP客户端"""
        super().stop()
        if self.socket:
            self.socket.close()


class HTTPPlannerClient(BasePlannerClient):
    """HTTP规划器客户端"""
    
    def __init__(self, host: str = 'localhost', port: int = 5000):
        super().__init__()
        self.base_url = f"http://{host}:{port}"
        self.state_thread = None
        
    def start(self):
        """启动HTTP客户端"""
        super().start()
        
        # 启动状态轮询线程
        self.state_thread = threading.Thread(target=self._state_polling_loop)
        self.state_thread.daemon = True
        self.state_thread.start()
        
    def _state_polling_loop(self):
        """状态轮询循环"""
        while self.running:
            try:
                response = requests.get(f"{self.base_url}/drone/state", timeout=1.0)
                if response.status_code == 200:
                    state_data = response.json()
                    self._parse_state(state_data)
                else:
                    print(f"Failed to get state: {response.status_code}")
                    
            except Exception as e:
                print(f"State polling error: {e}")
                
            time.sleep(0.1)  # 10Hz polling
            
    def _parse_state(self, data: Dict):
        """解析状态数据"""
        state = {
            'timestamp': data.get('timestamp', time.time()),
            'position': np.array(data.get('position', [0, 0, 0])),
            'orientation': np.array(data.get('orientation', [0, 0, 0])),
            'linear_velocity': np.array(data.get('linear_velocity', [0, 0, 0])),
            'angular_velocity': np.array(data.get('angular_velocity', [0, 0, 0])),
            'acceleration': np.array(data.get('acceleration', [0, 0, 0])),
            'battery_level': data.get('battery_level', 1.0),
            'status': data.get('status', 'unknown')
        }
        
        self.notify_state_change(state)
        
    def send_pose_command(self, position: np.ndarray, orientation: np.ndarray = None):
        """发送位姿指令"""
        data = {
            'position': position.tolist(),
            'orientation': orientation.tolist() if orientation is not None else [0, 0, 0]
        }
        try:
            response = requests.post(f"{self.base_url}/drone/control/pose", 
                                   json=data, timeout=1.0)
            return response.status_code == 200
        except Exception as e:
            print(f"Pose command error: {e}")
            return False
            
    def send_velocity_command(self, linear_vel: np.ndarray, angular_vel: np.ndarray = None):
        """发送速度指令"""
        data = {
            'velocity': np.concatenate([linear_vel, angular_vel or np.zeros(3)]).tolist()
        }
        try:
            response = requests.post(f"{self.base_url}/drone/control/velocity", 
                                   json=data, timeout=1.0)
            return response.status_code == 200
        except Exception as e:
            print(f"Velocity command error: {e}")
            return False
            
    def send_trajectory_command(self, trajectory: List[np.ndarray]):
        """发送轨迹指令"""
        data = {
            'trajectory': [point.tolist() for point in trajectory]
        }
        try:
            response = requests.post(f"{self.base_url}/drone/control/trajectory", 
                                   json=data, timeout=1.0)
            return response.status_code == 200
        except Exception as e:
            print(f"Trajectory command error: {e}")
            return False
            
    def send_emergency_stop(self):
        """发送紧急停止指令"""
        try:
            response = requests.post(f"{self.base_url}/drone/control/emergency", 
                                   timeout=1.0)
            return response.status_code == 200
        except Exception as e:
            print(f"Emergency stop error: {e}")
            return False


class ROS2PlannerClient(BasePlannerClient):
    """ROS2规划器客户端"""
    
    def __init__(self, node_name: str = "planner_client"):
        super().__init__()
        
        if not ROS2_AVAILABLE:
            raise ImportError("ROS2 not available. Please install rclpy.")
            
        if not rclpy.ok():
            rclpy.init()
            
        self.node = Node(node_name)
        self.setup_subscribers()
        self.setup_publishers()
        
    def setup_subscribers(self):
        """设置订阅者"""
        self.state_sub = self.node.create_subscription(
            PoseStamped, '/drone/state/pose',
            self._state_callback, 10
        )
        self.odom_sub = self.node.create_subscription(
            Odometry, '/drone/state/odometry',
            self._odom_callback, 10
        )
        
    def setup_publishers(self):
        """设置发布者"""
        self.pose_pub = self.node.create_publisher(
            PoseStamped, '/planner/target_pose', 10
        )
        self.velocity_pub = self.node.create_publisher(
            Twist, '/planner/target_velocity', 10
        )
        self.trajectory_pub = self.node.create_publisher(
            Path, '/planner/trajectory', 10
        )
        self.emergency_pub = self.node.create_publisher(
            Bool, '/planner/emergency_stop', 10
        )
        
    def _state_callback(self, msg: PoseStamped):
        """状态回调"""
        state = {
            'timestamp': time.time(),
            'position': np.array([
                msg.pose.position.x,
                msg.pose.position.y,
                msg.pose.position.z
            ]),
            'orientation': np.array([0, 0, 0]),  # 简化处理
            'linear_velocity': np.zeros(3),
            'angular_velocity': np.zeros(3),
            'acceleration': np.zeros(3),
            'battery_level': 1.0,
            'status': 'flying'
        }
        self.notify_state_change(state)
        
    def _odom_callback(self, msg: Odometry):
        """里程计回调"""
        # 更新速度信息
        if self.drone_state:
            self.drone_state['linear_velocity'] = np.array([
                msg.twist.twist.linear.x,
                msg.twist.twist.linear.y,
                msg.twist.twist.linear.z
            ])
            self.drone_state['angular_velocity'] = np.array([
                msg.twist.twist.angular.x,
                msg.twist.twist.angular.y,
                msg.twist.twist.angular.z
            ])
            
    def start(self):
        """启动ROS2客户端"""
        super().start()
        self.spin_thread = threading.Thread(target=self._spin_loop)
        self.spin_thread.daemon = True
        self.spin_thread.start()
        
    def _spin_loop(self):
        """ROS2自旋循环"""
        while self.running and rclpy.ok():
            rclpy.spin_once(self.node, timeout_sec=0.01)
            
    def send_pose_command(self, position: np.ndarray, orientation: np.ndarray = None):
        """发送位姿指令"""
        msg = PoseStamped()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = "world"
        
        msg.pose.position.x = float(position[0])
        msg.pose.position.y = float(position[1])
        msg.pose.position.z = float(position[2])
        
        if orientation is not None:
            # 将欧拉角转换为四元数
            from scipy.spatial.transform import Rotation
            r = Rotation.from_euler('xyz', orientation)
            quat = r.as_quat()
            
            msg.pose.orientation.x = float(quat[0])
            msg.pose.orientation.y = float(quat[1])
            msg.pose.orientation.z = float(quat[2])
            msg.pose.orientation.w = float(quat[3])
        else:
            msg.pose.orientation.w = 1.0
            
        self.pose_pub.publish(msg)
        
    def send_velocity_command(self, linear_vel: np.ndarray, angular_vel: np.ndarray = None):
        """发送速度指令"""
        msg = Twist()
        msg.linear.x = float(linear_vel[0])
        msg.linear.y = float(linear_vel[1])
        msg.linear.z = float(linear_vel[2])
        
        if angular_vel is not None:
            msg.angular.x = float(angular_vel[0])
            msg.angular.y = float(angular_vel[1])
            msg.angular.z = float(angular_vel[2])
            
        self.velocity_pub.publish(msg)
        
    def send_trajectory_command(self, trajectory: List[np.ndarray]):
        """发送轨迹指令"""
        msg = Path()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = "world"
        
        for point in trajectory:
            pose_stamped = PoseStamped()
            pose_stamped.header = msg.header
            pose_stamped.pose.position.x = float(point[0])
            pose_stamped.pose.position.y = float(point[1])
            pose_stamped.pose.position.z = float(point[2])
            pose_stamped.pose.orientation.w = 1.0
            msg.poses.append(pose_stamped)
            
        self.trajectory_pub.publish(msg)
        
    def send_emergency_stop(self):
        """发送紧急停止指令"""
        msg = Bool()
        msg.data = True
        self.emergency_pub.publish(msg)
        
    def stop(self):
        """停止ROS2客户端"""
        super().stop()
        if hasattr(self, 'node'):
            self.node.destroy_node()


class SimplePlanner:
    """简单规划器示例"""
    
    def __init__(self, client: BasePlannerClient):
        self.client = client
        self.target_points = [
            np.array([2, 2, 2]),
            np.array([-2, 2, 2]),
            np.array([-2, -2, 2]),
            np.array([2, -2, 2]),
            np.array([0, 0, 3])
        ]
        self.current_target_index = 0
        self.planning_mode = "pose"  # "pose", "velocity", "trajectory"
        
        # 添加状态回调
        self.client.add_state_callback(self._state_callback)
        
    def _state_callback(self, state: Dict):
        """状态回调"""
        print(f"Drone state: pos={state['position']}, vel={state['linear_velocity']}")
        
        # 检查是否到达目标点
        if self.planning_mode == "pose":
            current_pos = state['position']
            target_pos = self.target_points[self.current_target_index]
            distance = np.linalg.norm(current_pos - target_pos)
            
            if distance < 0.5:  # 到达目标点
                print(f"Reached target {self.current_target_index}")
                self._next_target()
                
    def _next_target(self):
        """切换到下一个目标点"""
        self.current_target_index = (self.current_target_index + 1) % len(self.target_points)
        print(f"Moving to target {self.current_target_index}: {self.target_points[self.current_target_index]}")
        
    def start_planning(self):
        """开始规划"""
        print("Starting simple planner...")
        
        if self.planning_mode == "pose":
            self._pose_planning()
        elif self.planning_mode == "velocity":
            self._velocity_planning()
        elif self.planning_mode == "trajectory":
            self._trajectory_planning()
            
    def _pose_planning(self):
        """位姿规划"""
        print("Using pose-based planning")
        
        # 发送第一个目标点
        target = self.target_points[self.current_target_index]
        self.client.send_pose_command(target)
        
    def _velocity_planning(self):
        """速度规划"""
        print("Using velocity-based planning")
        
        # 发送速度指令
        velocity = np.array([0.5, 0.5, 0.2])  # 向前、向右、向上
        self.client.send_velocity_command(velocity)
        
    def _trajectory_planning(self):
        """轨迹规划"""
        print("Using trajectory-based planning")
        
        # 创建轨迹
        trajectory = [
            np.array([0, 0, 1]),
            np.array([1, 1, 2]),
            np.array([2, 2, 3]),
            np.array([3, 3, 2]),
            np.array([4, 4, 1])
        ]
        
        self.client.send_trajectory_command(trajectory)
        
    def emergency_stop(self):
        """紧急停止"""
        print("Emergency stop activated!")
        self.client.send_emergency_stop()


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="External Planner Client")
    parser.add_argument("--interface", choices=["tcp", "http", "ros2"], 
                       default="tcp", help="Interface type")
    parser.add_argument("--host", default="localhost", help="Host address")
    parser.add_argument("--port", type=int, default=8888, help="Port number")
    parser.add_argument("--mode", choices=["pose", "velocity", "trajectory"], 
                       default="pose", help="Planning mode")
    
    args = parser.parse_args()
    
    try:
        # 创建客户端
        if args.interface == "tcp":
            client = TCPPlannerClient(args.host, args.port)
        elif args.interface == "http":
            client = HTTPPlannerClient(args.host, args.port)
        elif args.interface == "ros2":
            client = ROS2PlannerClient()
        else:
            raise ValueError(f"Unsupported interface: {args.interface}")
            
        # 创建规划器
        planner = SimplePlanner(client)
        planner.planning_mode = args.mode
        
        # 启动客户端
        client.start()
        
        # 等待连接建立
        time.sleep(2)
        
        # 开始规划
        planner.start_planning()
        
        # 运行
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("Stopping planner...")
            planner.emergency_stop()
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if 'client' in locals():
            client.stop()


if __name__ == "__main__":
    main()