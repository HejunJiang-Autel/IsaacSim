# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
无人机仿真示例 - 接入外部规划器
Drone Simulation Example with External Planner Integration
"""

import numpy as np
import time
import argparse
from typing import List, Dict, Any

from isaacsim import SimulationApp
from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid, VisualCuboid
from isaacsim.core.prims import RigidPrim, GeometryPrim
from isaacsim.core.utils.extensions import enable_extension

# 导入我们的模块
from drone_simulation_framework import (
    DroneSimulation, DroneConfig, DroneStateData, ControlCommand, DroneState
)
from external_planner_interface import (
    PlannerInterfaceFactory, PlannerCommand, DroneState as InterfaceDroneState
)


class DroneSimulationExample:
    """无人机仿真示例类"""
    
    def __init__(self, config: DroneConfig, interface_type: str = "tcp"):
        self.config = config
        self.interface_type = interface_type
        
        # 创建仿真实例
        self.drone_sim = DroneSimulation(config)
        
        # 创建规划器接口
        self.planner_interface = PlannerInterfaceFactory.create_interface(
            interface_type,
            self._drone_state_callback
        )
        
        # 添加指令回调
        self.planner_interface.add_command_callback(self._command_callback)
        
        # 运行状态
        self.running = False
        
    def _drone_state_callback(self, state: InterfaceDroneState):
        """无人机状态回调"""
        # 将内部状态转换为接口状态
        interface_state = InterfaceDroneState(
            timestamp=state.timestamp,
            position=state.position,
            orientation=state.orientation,
            linear_velocity=state.linear_velocity,
            angular_velocity=state.angular_velocity,
            acceleration=state.acceleration,
            battery_level=state.battery_level,
            status=state.state.value,
            sensor_data=state.sensor_data
        )
        
        # 发送状态到规划器接口
        self.planner_interface.send_drone_state(interface_state)
        
    def _command_callback(self, command: PlannerCommand):
        """规划器指令回调"""
        print(f"Received command: {command.command_type}")
        
        if command.command_type == "pose":
            # 位姿控制
            control_cmd = ControlCommand(
                timestamp=command.timestamp,
                target_position=command.target_pose,
                target_orientation=np.zeros(3),  # 简化处理
                target_velocity=np.zeros(3),
                target_angular_velocity=np.zeros(3),
                thrust=0.0
            )
            self.drone_sim.controller.control_queue.put(control_cmd)
            
        elif command.command_type == "velocity":
            # 速度控制
            control_cmd = ControlCommand(
                timestamp=command.timestamp,
                target_position=np.zeros(3),
                target_orientation=np.zeros(3),
                target_velocity=command.target_velocity[:3],
                target_angular_velocity=command.target_velocity[3:],
                thrust=0.0
            )
            self.drone_sim.controller.control_queue.put(control_cmd)
            
        elif command.command_type == "trajectory":
            # 轨迹跟踪
            self._execute_trajectory(command.trajectory)
            
        elif command.command_type == "emergency":
            # 紧急停止
            control_cmd = ControlCommand(
                timestamp=command.timestamp,
                target_position=np.zeros(3),
                target_orientation=np.zeros(3),
                target_velocity=np.zeros(3),
                target_angular_velocity=np.zeros(3),
                thrust=0.0,
                emergency_stop=True
            )
            self.drone_sim.controller.control_queue.put(control_cmd)
            
    def _execute_trajectory(self, trajectory: List[np.ndarray]):
        """执行轨迹跟踪"""
        print(f"Executing trajectory with {len(trajectory)} points")
        
        for i, point in enumerate(trajectory):
            control_cmd = ControlCommand(
                timestamp=time.time(),
                target_position=point,
                target_orientation=np.zeros(3),
                target_velocity=np.zeros(3),
                target_angular_velocity=np.zeros(3),
                thrust=0.0
            )
            self.drone_sim.controller.control_queue.put(control_cmd)
            
            # 添加延迟以模拟轨迹执行
            time.sleep(0.1)
            
    def initialize(self, headless: bool = False):
        """初始化仿真"""
        # 初始化无人机仿真
        self.drone_sim.initialize_simulation(headless=headless)
        
        # 启动规划器接口
        self.planner_interface.start()
        
        self.running = True
        print("Drone simulation initialized successfully")
        
    def run(self):
        """运行仿真主循环"""
        print("Starting drone simulation...")
        
        try:
            while self.drone_sim.simulation_app.is_running() and self.running:
                # 更新仿真
                self.drone_sim.world.step(render=True)
                
                # 获取当前状态
                state_data = self.drone_sim.get_drone_state()
                if state_data:
                    # 转换为接口状态并发送
                    interface_state = InterfaceDroneState(
                        timestamp=state_data.timestamp,
                        position=state_data.position,
                        orientation=state_data.orientation,
                        linear_velocity=state_data.linear_velocity,
                        angular_velocity=state_data.angular_velocity,
                        acceleration=state_data.acceleration,
                        battery_level=state_data.battery_level,
                        status=state_data.state.value
                    )
                    self.planner_interface.send_drone_state(interface_state)
                
                # 处理控制指令
                self.drone_sim._process_control_commands()
                
        except KeyboardInterrupt:
            print("Simulation interrupted by user")
        finally:
            self.cleanup()
            
    def cleanup(self):
        """清理资源"""
        print("Cleaning up resources...")
        self.running = False
        self.planner_interface.stop()
        self.drone_sim.stop_simulation()


def create_test_environment(world: World):
    """创建测试环境"""
    # 添加一些障碍物
    obstacles = [
        {"position": [2, 0, 0.5], "size": [0.5, 0.5, 1.0], "color": [255, 0, 0]},
        {"position": [-2, 1, 0.5], "size": [0.3, 0.3, 1.0], "color": [0, 255, 0]},
        {"position": [0, -2, 0.5], "size": [0.4, 0.4, 1.0], "color": [0, 0, 255]},
    ]
    
    for i, obs in enumerate(obstacles):
        world.scene.add(
            VisualCuboid(
                prim_path=f"/World/Obstacle_{i}",
                name=f"obstacle_{i}",
                position=np.array(obs["position"]),
                size=np.array(obs["size"]),
                color=np.array(obs["color"])
            )
        )
        
    # 添加目标点
    target_points = [
        [3, 3, 2],
        [-3, 3, 2],
        [3, -3, 2],
        [-3, -3, 2],
        [0, 0, 3]
    ]
    
    for i, target in enumerate(target_points):
        world.scene.add(
            VisualCuboid(
                prim_path=f"/World/Target_{i}",
                name=f"target_{i}",
                position=np.array(target),
                size=np.array([0.2, 0.2, 0.2]),
                color=np.array([255, 255, 0])
            )
        )


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="Drone Simulation with External Planner")
    parser.add_argument("--interface", choices=["ros2", "tcp", "http"], 
                       default="tcp", help="Interface type for external planner")
    parser.add_argument("--headless", action="store_true", 
                       help="Run in headless mode")
    parser.add_argument("--port", type=int, default=8888, 
                       help="Port for TCP/HTTP interface")
    parser.add_argument("--host", default="localhost", 
                       help="Host for TCP/HTTP interface")
    
    args = parser.parse_args()
    
    # 创建无人机配置
    config = DroneConfig(
        mass=1.0,
        arm_length=0.25,
        max_thrust=20.0,
        camera_resolution=(640, 480),
        lidar_range=50.0,
        control_frequency=50.0
    )
    
    # 创建仿真实例
    drone_example = DroneSimulationExample(config, args.interface)
    
    try:
        # 初始化仿真
        drone_example.initialize(headless=args.headless)
        
        # 创建测试环境
        create_test_environment(drone_example.drone_sim.world)
        
        # 运行仿真
        drone_example.run()
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        drone_example.cleanup()


if __name__ == "__main__":
    main()