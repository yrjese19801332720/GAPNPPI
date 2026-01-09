import os
import re
import time
import sys
import numpy as np
from datetime import datetime

# 颜色代码
GREEN = "\033[1;32m"
BLUE = "\033[1;34m"
YELLOW = "\033[1;33m"
CYAN = "\033[1;36m"
RED = "\033[1;31m"
MAGENTA = "\033[1;35m"
WHITE = "\033[1;37m"
RESET = "\033[0m"
CLEAR = "\033[2J\033[H"

# Unicode 块字符用于绘制平滑曲线
BLOCKS = [" ", " ", "▂", "▃", "▄", "▅", "▆", "▇", "█"]

def get_latest_log():
    log_dir = "/mnt/data/GAPNPPI/logs"
    if not os.path.exists(log_dir): return None
    # 匹配 root_ 开头的文件，包括 .log 和 .log.1, .log.2 等
    logs = [os.path.join(log_dir, f) for f in os.listdir(log_dir) if f.startswith("root_")]
    if not logs: return None
    # 返回修改时间最近的文件
    return max(logs, key=os.path.getmtime)

class ProfessionalMonitor:
    def __init__(self):
        self.losses = []
        self.rewards = []
        self.smoothed_rewards = []
        self.current_epoch = "1"
        self.current_percent = "0"
        self.current_step = "0/143"
        self.last_path = []
        self.last_prediction = ""
        self.log_path = None
        self.in_path_block = False
        self.start_time = time.time()
        self.last_pos = 0

    def moving_average(self, data, window=5):
        if len(data) < window: return data[-1] if data else 0
        return sum(data[-window:]) / window

    def parse_line(self, line):
        # 1. 匹配进度
        tqdm_match = re.search(r"Epoch\s+(\d+)\s+Train:\s+(\d+)%\|.*\|\s+(\d+/\d+)", line)
        if tqdm_match:
            self.current_epoch, self.current_percent, self.current_step = tqdm_match.groups()

        # 2. 匹配指标 (兼容多种格式)
        metric_match = re.search(r"loss=([\d\.]+),\s+reward=([\d\.]+)", line)
        ppo_match = re.search(r"PPO策略更新完成，总损失：([\d\.]+)", line)
        
        if metric_match:
            l_val, r_val = float(metric_match.group(1)), float(metric_match.group(2))
            # 只有当 loss > 0 时才记录，避免采样阶段的 0.0 干扰曲线
            if l_val > 0:
                if len(self.losses) == 0 or abs(l_val - self.losses[-1]) > 1e-6:
                    self.losses.append(l_val)
            
            # Reward 每一采样步都有意义，正常记录
            if len(self.rewards) == 0 or abs(r_val - self.rewards[-1]) > 1e-6 or r_val > 0:
                self.rewards.append(r_val)
                self.smoothed_rewards.append(self.moving_average(self.rewards))
        elif ppo_match:
            # 捕获 PPO 策略更新时的真实损失
            l_val = float(ppo_match.group(1))
            if l_val > 0:
                self.losses.append(l_val)
            # PPO 更新时不产生新 Reward，沿用上一个
            if self.rewards:
                self.rewards.append(self.rewards[-1])
                self.smoothed_rewards.append(self.moving_average(self.rewards))

        # 3. 抓取推理路径
        if "Exploration Path:" in line:
            self.last_path = []
            self.in_path_block = True
        elif self.in_path_block and re.match(r"^\d+\.", line.strip()):
            self.last_path.append(line.strip())
        elif "Based on the protein" in line or "Predicted Output" in line:
            self.in_path_block = False

        # 4. 抓取预测输出
        pred_match = re.search(r"Predicted Output:\s*(.*)", line)
        if pred_match:
            self.last_prediction = pred_match.group(1)

    def draw_sparkline(self, data, height=3):
        if not data: return "等待数据..."
        width = 60
        plot_data = data[-width:]
        if not plot_data: return ""
        
        v_min, v_max = min(plot_data), max(plot_data)
        if v_min == v_max:
            # 如果数值全相等（如全为0），画一条基准线
            v_range = 1.0
            is_flat = True
        else:
            v_range = v_max - v_min
            is_flat = False
        
        result = ""
        for h in range(height, 0, -1):
            row = ""
            for v in plot_data:
                if is_flat:
                    # 全相等时，在最底层画线
                    level = 1 if h == 1 else 0
                else:
                    # 计算归一化高度 (0 到 height*8)
                    normalized = int((v - v_min) / v_range * (height * 8 - 1))
                    level = normalized - (h - 1) * 8
                
                if level >= 8: row += BLOCKS[8]
                elif level <= 0: row += BLOCKS[0]
                else: row += BLOCKS[level]
            result += row + "\n"
        return result

    def get_trend_icon(self, data):
        if len(data) < 2: return "  "
        delta = data[-1] - data[-2]
        if delta > 0: return RED + "↑" + RESET if "Loss" in str(data) else GREEN + "↑" + RESET
        if delta < 0: return GREEN + "↓" + RESET if "Loss" in str(data) else RED + "↓" + RESET
        return "→ "

    def get_health_status(self):
        if len(self.rewards) < 10: return YELLOW + "正在收集初始数据..." + RESET
        
        recent_loss = self.moving_average(self.losses, 5)
        prev_loss = self.moving_average(self.losses[:-5], 5) if len(self.losses) > 10 else self.losses[0]
        
        recent_reward = self.moving_average(self.rewards, 10)
        
        status = []
        if recent_loss < prev_loss:
            status.append(GREEN + "● 损失函数正在下降 (良好)" + RESET)
        else:
            status.append(YELLOW + "● 损失函数波动中 (正常)" + RESET)
            
        if recent_reward > 1.5:
            status.append(GREEN + "● 模型推理奖励较高 (优秀)" + RESET)
        elif recent_reward > 0.5:
            status.append(CYAN + "● 模型正在学习基础路径 (正常)" + RESET)
        else:
            status.append(RED + "● 初始探索中 (等待突破)" + RESET)
            
        return " | ".join(status)

    def display(self):
        sys.stdout.write(CLEAR)
        now = datetime.now().strftime('%H:%M:%S')
        elapsed = int(time.time() - self.start_time)
        
        print(f"{MAGENTA}╔════════════════════════════════════════════════════════════════════╗{RESET}")
        print(f"{MAGENTA}║{RESET}  {WHITE}GAP-NPPI 深度强化学习训练指挥中心{RESET}          {CYAN}耗时: {elapsed//60}分{elapsed%60}秒{RESET}  {MAGENTA}║{RESET}")
        print(f"{MAGENTA}╚════════════════════════════════════════════════════════════════════╝{RESET}")
        
        # 1. 核心指标概览
        curr_loss = self.losses[-1] if self.losses else 0
        curr_reward = self.rewards[-1] if self.rewards else 0
        avg_reward = self.smoothed_rewards[-1] if self.smoothed_rewards else 0
        
        print(f" {WHITE}核心指标:{RESET}")
        print(f"  Loss:   {RED}{curr_loss:8.4f}{RESET} {self.get_trend_icon(self.losses)}  |  当前奖励: {GREEN}{curr_reward:8.4f}{RESET} {self.get_trend_icon(self.rewards)}")
        print(f"  平滑Reward: {CYAN}{avg_reward:8.4f}{RESET} (过去5步平均)")
        print("-" * 70)

        # 2. 进度条
        p = int(self.current_percent) if self.current_percent.isdigit() else 0
        bar_len = 40
        filled = int(p / 100 * bar_len)
        bar = GREEN + "█" * filled + RESET + "░" * (bar_len - filled)
        print(f" {WHITE}训练进度:{RESET} Epoch {self.current_epoch} [{bar}] {p}% ({self.current_step})")
        print(f" {WHITE}健康诊断:{RESET} {self.get_health_status()}")
        print("-" * 70)

        # 3. 可视化曲线
        print(f" {RED}Loss 变化曲线 (越低越好):{RESET}")
        print(self.draw_sparkline(self.losses, height=4))
        
        print(f" {GREEN}Reward 变化曲线 (越高越好):{RESET}")
        print(self.draw_sparkline(self.rewards, height=4))
        print("-" * 70)

        # 4. 推理细节
        print(f" {CYAN}最新推理链路 (Chain-of-Thought):{RESET}")
        if self.last_path:
            for step in self.last_path[:3]: # 只显示前3步
                print(f"  {step}")
            if len(self.last_path) > 3: print(f"  ... (共 {len(self.last_path)} 步)")
        else:
            print("  正在图中寻找潜在相互作用路径...")
            
        print(f"\n {YELLOW}模型预测结论:{RESET} {self.last_prediction or '思考中...'}")
        print(f"{MAGENTA}═" * 70 + f"{RESET}")

    def run(self):
        # 启动时，先扫描最近的 2 个日志文件以获取历史数据
        log_dir = "/mnt/data/GAPNPPI/logs"
        if os.path.exists(log_dir):
            all_logs = sorted(
                [os.path.join(log_dir, f) for f in os.listdir(log_dir) if f.startswith("root_")],
                key=os.path.getmtime
            )
            # 取最近的 50 个文件进行预填充
            for hist_log in all_logs[-50:]:
                with open(hist_log, 'r') as f:
                    for line in f:
                        self.parse_line(line)

        while True:
            new_log = get_latest_log()
            if new_log != self.log_path:
                self.log_path = new_log
                self.last_pos = 0
            
            if self.log_path and os.path.exists(self.log_path):
                with open(self.log_path, 'r') as f:
                    f.seek(self.last_pos)
                    lines = f.readlines()
                    self.last_pos = f.tell()
                    for line in lines:
                        self.parse_line(line)
            
            self.display()
            time.sleep(2)

if __name__ == "__main__":
    try:
        monitor = ProfessionalMonitor()
        monitor.run()
    except KeyboardInterrupt:
        print("\n监控已停止。")
