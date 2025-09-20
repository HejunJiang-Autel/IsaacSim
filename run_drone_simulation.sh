#!/bin/bash
# 无人机仿真启动脚本
# Drone Simulation Launch Script

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 打印带颜色的消息
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# 检查依赖
check_dependencies() {
    print_info "Checking dependencies..."
    
    # 检查Python
    if ! command -v python3 &> /dev/null; then
        print_error "Python3 is not installed"
        exit 1
    fi
    
    # 检查Isaac Sim
    if [ ! -d "/workspace" ]; then
        print_error "Isaac Sim workspace not found"
        exit 1
    fi
    
    print_success "Dependencies check passed"
}

# 设置环境变量
setup_environment() {
    print_info "Setting up environment..."
    
    export PYTHONPATH="/workspace:$PYTHONPATH"
    export ISAAC_PATH="/workspace"
    
    print_success "Environment setup complete"
}

# 启动仿真服务器
start_simulation_server() {
    local interface_type=${1:-"tcp"}
    local headless=${2:-false}
    
    print_info "Starting drone simulation server (interface: $interface_type, headless: $headless)..."
    
    python3 /workspace/drone_simulation_example.py \
        --interface "$interface_type" \
        --headless "$headless" \
        --port 8888 &
    
    SIMULATION_PID=$!
    print_success "Simulation server started (PID: $SIMULATION_PID)"
    
    # 等待服务器启动
    sleep 5
}

# 启动规划器客户端
start_planner_client() {
    local interface_type=${1:-"tcp"}
    local planning_mode=${2:-"pose"}
    
    print_info "Starting planner client (interface: $interface_type, mode: $planning_mode)..."
    
    python3 /workspace/external_planner_client.py \
        --interface "$interface_type" \
        --mode "$planning_mode" \
        --port 8888 &
    
    CLIENT_PID=$!
    print_success "Planner client started (PID: $CLIENT_PID)"
}

# 清理函数
cleanup() {
    print_info "Cleaning up..."
    
    if [ ! -z "$SIMULATION_PID" ]; then
        kill $SIMULATION_PID 2>/dev/null || true
        print_info "Simulation server stopped"
    fi
    
    if [ ! -z "$CLIENT_PID" ]; then
        kill $CLIENT_PID 2>/dev/null || true
        print_info "Planner client stopped"
    fi
    
    print_success "Cleanup complete"
}

# 信号处理
trap cleanup EXIT INT TERM

# 主函数
main() {
    local interface_type="tcp"
    local planning_mode="pose"
    local headless=false
    local start_client=true
    
    # 解析命令行参数
    while [[ $# -gt 0 ]]; do
        case $1 in
            --interface)
                interface_type="$2"
                shift 2
                ;;
            --mode)
                planning_mode="$2"
                shift 2
                ;;
            --headless)
                headless=true
                shift
                ;;
            --no-client)
                start_client=false
                shift
                ;;
            --help)
                echo "Usage: $0 [OPTIONS]"
                echo "Options:"
                echo "  --interface TYPE    Interface type (tcp, http, ros2) [default: tcp]"
                echo "  --mode MODE         Planning mode (pose, velocity, trajectory) [default: pose]"
                echo "  --headless          Run in headless mode"
                echo "  --no-client         Don't start planner client"
                echo "  --help              Show this help message"
                exit 0
                ;;
            *)
                print_error "Unknown option: $1"
                exit 1
                ;;
        esac
    done
    
    print_info "Starting drone simulation system..."
    print_info "Interface: $interface_type"
    print_info "Planning mode: $planning_mode"
    print_info "Headless: $headless"
    
    # 检查依赖
    check_dependencies
    
    # 设置环境
    setup_environment
    
    # 启动仿真服务器
    start_simulation_server "$interface_type" "$headless"
    
    # 启动规划器客户端
    if [ "$start_client" = true ]; then
        start_planner_client "$interface_type" "$planning_mode"
    fi
    
    print_success "Drone simulation system is running!"
    print_info "Press Ctrl+C to stop"
    
    # 等待用户中断
    wait
}

# 运行主函数
main "$@"