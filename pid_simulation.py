import numpy as np
import matplotlib.pyplot as plt
import time


class PIDController:
    """位置式 + 增量式 PID 控制器"""

    def __init__(self, Kp=1.0, Ki=0.0, Kd=0.0, setpoint=1.0,
                 output_limits=(-np.inf, np.inf), mode='positional'):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.setpoint = setpoint
        self.output_limits = output_limits
        self.mode = mode

        # 历史值
        self.prev_error = 0.0
        self.integral = 0.0
        self.last_output = 0.0

    def reset(self):
        self.prev_error = 0.0
        self.integral = 0.0
        self.last_output = 0.0

    def update(self, feedback, dt=0.01):
        error = self.setpoint - feedback

        # 增量式 PID
        if self.mode == 'incremental':
            P = self.Kp * (error - self.prev_error)
            I = self.Ki * error * dt
            D = self.Kd * (error - 2 * self.prev_error + getattr(self, 'prev_prev_error', 0)) / dt
            output = self.last_output + P + I + D
            self.prev_prev_error = self.prev_error
        else:  # 位置式
            self.integral += error * dt
            derivative = (error - self.prev_error) / dt if dt > 0 else 0
            output = self.Kp * error + self.Ki * self.integral + self.Kd * derivative

        # 输出限幅
        output = np.clip(output, self.output_limits[0], self.output_limits[1])

        self.prev_error = error
        self.last_output = output
        return output


def system_model(input_signal, dt=0.01):
    """
    二阶惯性系统：G(s) = 1 / (s^2 + 2*s + 1)
    离散化采用欧拉法
    """
    # 使用状态空间（简单积分器链）
    if not hasattr(system_model, 'x1'):
        system_model.x1 = 0.0  # 位置
        system_model.x2 = 0.0  # 速度

    # 微分方程: x1_dot = x2, x2_dot = -x1 - 2*x2 + u
    x2_dot = -system_model.x1 - 2 * system_model.x2 + input_signal
    system_model.x2 += x2_dot * dt
    system_model.x1 += system_model.x2 * dt

    return system_model.x1


def run_simulation(pid, duration=10.0, dt=0.01):
    """运行一次仿真"""
    pid.reset()
    # 重置系统状态
    system_model.x1 = 0.0
    system_model.x2 = 0.0

    time_arr = np.arange(0, duration, dt)
    setpoint_arr = np.ones_like(time_arr)  # 单位阶跃

    outputs = []
    feedbacks = []

    for i, t in enumerate(time_arr):
        feedback = system_model.x1
        control = pid.update(feedback, dt)
        # 施加控制并更新系统
        system_model(control, dt)

        outputs.append(control)
        feedbacks.append(feedback)

    return time_arr, feedbacks, outputs


def ziegler_nichols_tuning():
    """Ziegler-Nichols 临界比例度法整定（演示用）"""
    # 先让系统振荡，找到临界增益 Ku 和周期 Tu
    # 这里简化：对于二阶系统 G(s)=1/(s^2+2s+1)，临界增益约 2.0，周期约 3.6s
    Ku = 2.0
    Tu = 3.6
    Kp = 0.6 * Ku
    Ki = 2 * Kp / Tu
    Kd = Kp * Tu / 8
    return Kp, Ki, Kd


if __name__ == "__main__":
    print("=" * 60)
    print("PID 控制器设计与系统仿真")
    print("=" * 60)

    # 1. 手工调参对比
    Kp_values = [1.0, 3.0, 5.0]
    plt.figure(figsize=(12, 10))

    for i, Kp in enumerate(Kp_values):
        pid = PIDController(Kp=Kp, Ki=0.0, Kd=0.0, mode='positional')
        t, y, u = run_simulation(pid, duration=15)

        plt.subplot(3, 2, 2 * i + 1)
        plt.plot(t, y, label=f'Kp={Kp}')
        plt.plot(t, np.ones_like(t), 'r--', label='Setpoint')
        plt.ylabel('Output')
        plt.title(f'Step Response (Kp={Kp})')
        plt.legend()
        plt.grid(True)

        plt.subplot(3, 2, 2 * i + 2)
        plt.plot(t, u, label=f'Control Signal')
        plt.ylabel('Control Input')
        plt.title(f'Control Input (Kp={Kp})')
        plt.grid(True)

    plt.tight_layout()
    plt.savefig('outputs/pid_manual_tuning.png', dpi=150)
    plt.show()

    # 2. 手动 vs 自动整定对比
    print("\n使用 Ziegler-Nichols 法自动整定参数...")
    Kp_zn, Ki_zn, Kd_zn = ziegler_nichols_tuning()
    print(f"自动整定结果: Kp={Kp_zn:.3f}, Ki={Ki_zn:.3f}, Kd={Kd_zn:.3f}")

    # 手动较好的参数（观察上一个实验，取 Kp=3 再加一点微分）
    pid_manual = PIDController(Kp=3.0, Ki=0.0, Kd=0.5)
    pid_zn = PIDController(Kp=Kp_zn, Ki=Ki_zn, Kd=Kd_zn)

    t1, y1, _ = run_simulation(pid_manual, duration=20)
    t2, y2, _ = run_simulation(pid_zn, duration=20)

    plt.figure(figsize=(10, 5))
    plt.plot(t1, y1, label='Manual (Kp=3.0, Kd=0.5)')
    plt.plot(t2, y2, label=f'Z-N (Kp={Kp_zn:.2f}, Ki={Ki_zn:.2f}, Kd={Kd_zn:.2f})')
    plt.plot(t1, np.ones_like(t1), 'r--', label='Setpoint')
    plt.xlabel('Time (s)')
    plt.ylabel('Output')
    plt.title('Comparison: Manual vs Ziegler-Nichols Tuning')
    plt.legend()
    plt.grid(True)
    plt.savefig('outputs/pid_comparison.png', dpi=150)
    plt.show()

    # 3. 性能指标计算
    # 计算上升时间、超调量、稳态误差
    # ...（此处简化，可在简历中展示思路）

    print("\n仿真完成！结果图片已保存至 outputs/")