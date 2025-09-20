# 基于 Isaac Sim 的无人机仿真方案

## 项目概述

本项目提供了一个完整的无人机仿真解决方案，专门用于接入外部规划器。基于 NVIDIA Isaac Sim 平台，提供高保真的物理仿真、传感器数据生成和多种通信接口。

## 主要特性

- **高保真物理仿真**: 基于 Isaac Sim 的 GPU 加速物理引擎
- **多传感器支持**: IMU、相机、激光雷达等传感器仿真
- **多种通信接口**: 支持 ROS2、TCP、HTTP 三种接口方式
- **模块化设计**: 易于扩展和定制
- **实时控制**: 支持实时状态反馈和控制指令执行

## 系统架构

```
外部规划器 ←→ 通信接口层 ←→ 无人机仿真环境
    ↓              ↓              ↓
路径规划器      ROS2/TCP/HTTP    Isaac Sim
避障算法        消息队列        物理引擎
任务规划器      状态同步        传感器系统
```

## 文件结构

```
/workspace/
├── drone_simulation_framework.py      # 核心仿真框架
├── external_planner_interface.py      # 外部规划器接口
├── external_planner_client.py         # 规划器客户端示例
├── drone_simulation_example.py        # 完整示例
├── drone_simulation_config.yaml       # 配置文件
├── run_drone_simulation.sh            # 启动脚本
└── README_drone_simulation.md         # 本文档
```

## 快速开始

### 1. 环境要求

- NVIDIA Isaac Sim 5.0+
- Python 3.11
- CUDA 支持的 GPU
- Ubuntu 22.04 或 Windows 10/11

### 2. 安装依赖

```bash
# 安装 Python 依赖
pip install numpy scipy flask flask-cors requests

# 如果使用 ROS2 接口
pip install rclpy geometry_msgs sensor_msgs nav_msgs
```

### 3. 运行仿真

#### 使用启动脚本（推荐）

```bash
# 基本运行
./run_drone_simulation.sh

# 指定接口类型
./run_drone_simulation.sh --interface tcp --mode pose

# 无头模式运行
./run_drone_simulation.sh --headless

# 查看帮助
./run_drone_simulation.sh --help
```

#### 手动运行

```bash
# 启动仿真服务器
python3 drone_simulation_example.py --interface tcp --headless false

# 在另一个终端启动规划器客户端
python3 external_planner_client.py --interface tcp --mode pose
```

## 接口说明

### 1. TCP 接口

#### 服务器端（仿真环境）
- 监听端口: 8888
- 协议: JSON over TCP
- 双向通信: 接收控制指令，发送状态数据

#### 客户端（规划器）
- 连接地址: localhost:8888
- 支持指令类型: pose, velocity, trajectory, emergency

### 2. HTTP 接口

#### REST API 端点
- `GET /drone/state` - 获取无人机状态
- `POST /drone/control/pose` - 设置目标位姿
- `POST /drone/control/velocity` - 设置目标速度
- `POST /drone/control/trajectory` - 设置飞行轨迹
- `POST /drone/control/emergency` - 紧急停止

### 3. ROS2 接口

#### 话题
- 发布: `/drone/state/pose`, `/drone/state/odometry`, `/drone/sensors/imu`
- 订阅: `/planner/target_pose`, `/planner/target_velocity`, `/planner/trajectory`

## 配置说明

### 无人机参数配置

```yaml
drone:
  mass: 1.0                    # 质量 (kg)
  arm_length: 0.25            # 臂长 (m)
  max_thrust: 20.0            # 最大推力 (N)
  max_angular_velocity: 10.0  # 最大角速度 (rad/s)
```

### 传感器配置

```yaml
sensors:
  camera:
    resolution: [640, 480]     # 相机分辨率
    fov: 90.0                  # 视场角 (度)
    frequency: 30.0            # 频率 (Hz)
  lidar:
    range_max: 50.0            # 最大距离 (m)
    frequency: 10.0            # 频率 (Hz)
  imu:
    frequency: 100.0           # 频率 (Hz)
```

## 使用示例

### 1. 基本位姿控制

```python
from external_planner_client import TCPPlannerClient
import numpy as np

# 创建客户端
client = TCPPlannerClient('localhost', 8888)
client.start()

# 发送位姿指令
target_position = np.array([2.0, 2.0, 2.0])
target_orientation = np.array([0, 0, 0])
client.send_pose_command(target_position, target_orientation)
```

### 2. 速度控制

```python
# 发送速度指令
linear_velocity = np.array([0.5, 0.5, 0.2])
angular_velocity = np.array([0, 0, 0.1])
client.send_velocity_command(linear_velocity, angular_velocity)
```

### 3. 轨迹跟踪

```python
# 创建轨迹
trajectory = [
    np.array([0, 0, 1]),
    np.array([1, 1, 2]),
    np.array([2, 2, 3]),
    np.array([3, 3, 2])
]

# 发送轨迹指令
client.send_trajectory_command(trajectory)
```

### 4. 状态监控

```python
def state_callback(state):
    print(f"Position: {state['position']}")
    print(f"Velocity: {state['linear_velocity']}")
    print(f"Battery: {state['battery_level']}")

# 添加状态回调
client.add_state_callback(state_callback)
```

## 自定义规划器

### 1. 继承基类

```python
from external_planner_client import BasePlannerClient

class MyPlanner(BasePlannerClient):
    def __init__(self):
        super().__init__()
        # 初始化规划器
        
    def plan(self):
        # 实现规划逻辑
        pass
```

### 2. 实现规划算法

```python
class AStarPlanner(MyPlanner):
    def __init__(self, start, goal, obstacles):
        super().__init__()
        self.start = start
        self.goal = goal
        self.obstacles = obstacles
        
    def plan(self):
        # A* 算法实现
        path = self.astar_algorithm()
        
        # 发送轨迹
        self.send_trajectory_command(path)
```

## 故障排除

### 1. 常见问题

**Q: 仿真无法启动**
A: 检查 Isaac Sim 是否正确安装，确保 GPU 驱动正常

**Q: 连接被拒绝**
A: 检查端口是否被占用，确保防火墙设置正确

**Q: 传感器数据异常**
A: 检查传感器配置，确保频率设置合理

### 2. 调试模式

```bash
# 启用详细日志
export ISAAC_LOG_LEVEL=DEBUG
./run_drone_simulation.sh --interface tcp
```

### 3. 性能优化

- 调整传感器频率以平衡性能和精度
- 使用无头模式提高仿真速度
- 优化场景复杂度

## 扩展开发

### 1. 添加新传感器

```python
# 在 DroneSimulation 类中添加
def _setup_custom_sensor(self):
    self.sensors['custom'] = CustomSensor(
        prim_path="/World/Drone/Body/CustomSensor",
        name="custom_sensor"
    )
```

### 2. 实现新控制算法

```python
class CustomController(DroneController):
    def compute_control_output(self):
        # 实现自定义控制算法
        return control_commands
```

### 3. 添加新通信协议

```python
class CustomPlannerInterface(BasePlannerInterface):
    def __init__(self, drone_sim_callback):
        super().__init__(drone_sim_callback)
        # 实现自定义协议
```

## 许可证

本项目基于 Apache 2.0 许可证开源。

## 贡献

欢迎提交 Issue 和 Pull Request 来改进项目。

## 联系方式

如有问题，请通过以下方式联系：
- 创建 GitHub Issue
- 发送邮件至项目维护者

---

**注意**: 本方案基于 Isaac Sim 平台，需要相应的硬件和软件环境支持。请确保满足最低系统要求后再进行部署。