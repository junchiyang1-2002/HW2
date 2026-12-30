import numpy as np
import matplotlib.pyplot as plt

# 固定随机种子，保证结果可复现
rng = np.random.default_rng(42)
N_SIM = 100_000  # 模拟 10 万局


# ==========================================
# 第 7 题：硬币游戏（掷 5 次公平硬币）
# ==========================================
def simulate_coin_game():
    # 用二项分布一次性模拟 10 万局，每局掷 5 次硬币(p=0.5)，得到每局的正面次数
    heads = rng.binomial(n=5, p=0.5, size=N_SIM)

    # 规则 (a): 5 次都是正面拿 $28，否则 $0
    payoff_a = np.where(heads == 5, 28, 0)

    # 规则 (b): 4 次或 5 次正面拿 $28，否则 $0
    payoff_b = np.where(heads >= 4, 28, 0)

    print("--- Problem 7: Coin Game Simulation (100,000 games) ---")
    print(f"Rule (a) Avg Payoff: ${payoff_a.mean():.4f}  (Theoretical: $0.8750)")
    print(f"Rule (b) Avg Payoff: ${payoff_b.mean():.4f}  (Theoretical: $5.2500)")


# ==========================================
# 第 8 题：五扇门（一定要开门）
# ==========================================
def simulate_five_doors():
    # 5 扇门编号为 0, 1, 2, 3, 4，假设 0 号门赢 $5000，其余输 $5000

    # 1. 没有玻璃门：随机选 1 扇门
    choice_no_glass = rng.integers(0, 5, size=N_SIM)
    pnl_no_glass = np.where(choice_no_glass == 0, 5000, -5000)

    # 2. 有玻璃门：先看随机 1 扇门
    # 如果是 0 号门就直接开它(必赢)；否则从剩下 4 扇门里随机开 1 扇(赢的概率 1/4)
    glass_door = rng.integers(0, 5, size=N_SIM)
    switch_choice = rng.integers(0, 4, size=N_SIM)
    win_with_glass = (glass_door == 0) | (switch_choice == 0)
    pnl_with_glass = np.where(win_with_glass, 5000, -5000)

    print("\n--- Problem 8: Five Doors Simulation (100,000 games) ---")
    print(f"No Glass Door Avg PnL:   ${pnl_no_glass.mean():.2f}  (Theoretical: -$3000.00)")
    print(f"With Glass Door Avg PnL: ${pnl_with_glass.mean():.2f}  (Theoretical: -$1000.00)")
    print(f"Value of Glass Door:     ${pnl_with_glass.mean() - pnl_no_glass.mean():.2f}  (Theoretical: $2000.00)")

    return pnl_no_glass, pnl_with_glass


# ==========================================
# 比较只玩 1 局 vs 连玩 5,000 局的平均每局损益分布
# ==========================================
def plot_1_vs_5000_games(pnl_1_game):
    # 以“有玻璃门”为例（每局赢的概率 p = 0.4）
    p_win = 0.4
    n_games = 5000

    # 一次性模拟 10 万次“连玩 5,000 局”中赢了多少局
    wins_5000 = rng.binomial(n=n_games, p=p_win, size=N_SIM)
    # 算平均每局损益
    avg_pnl_5000 = (wins_5000 * 5000 + (n_games - wins_5000) * (-5000)) / n_games

    # 画两张并排的直方图
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 左图：只玩 1 局
    axes[0].hist(pnl_1_game, bins=20, color="steelblue", edgecolor="black")
    axes[0].set_title("Playing 1 Game (With Glass Door)")
    axes[0].set_xlabel("PnL per Game ($)")
    axes[0].set_ylabel("Frequency")
    axes[0].grid(True, alpha=0.3)

    # 右图：连玩 5,000 局的平均每局损益
    axes[1].hist(avg_pnl_5000, bins=50, color="coral", edgecolor="black")
    axes[1].set_title("Playing 5,000 Games (Average PnL per Game)")
    axes[1].set_xlabel("Average PnL per Game ($)")
    axes[1].set_ylabel("Frequency")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    simulate_coin_game()
    pnl_no_glass, pnl_with_glass = simulate_five_doors()
    plot_1_vs_5000_games(pnl_with_glass)