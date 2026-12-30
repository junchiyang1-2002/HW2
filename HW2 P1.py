import yfinance as yf
import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt

def download_data(tickers,start_date = "2010-01-01"):
    print ("Downloading data,please wait...")
    data = yf.download(tickers,start=start_date,auto_adjust=True)["Close"]
    return data


def clean_data(prices):
    print("\n--- (a)Data Inspection ---")
    print(f"Date range: {prices.index.min().date()} to {prices.index.max().date()}")
    print("Missing values per ETF:")
    print(prices.isnull().sum())
    cleaned_prices = prices.ffill().dropna()
    print(f"Cleaning complete. Remaining trading days: {len(cleaned_prices)}")
    return cleaned_prices

def calc_annual_metrics(prices):
    daily_returns = prices.pct_change().dropna()
    annual_return = daily_returns.mean() * 252
    annual_volatility = daily_returns.std() * np.sqrt(252)
    summary = pd.DataFrame({
        "Annualized Return": annual_return,
        "Annualized Volatility": annual_volatility
    })
    return daily_returns, summary

def plot_cumulative_returns(daily_returns, save_path="cumulative_returns.png"):
    """画累积报酬曲线并保存图片"""
    # (1 + 每天收益率) 累乘，再减 1，就是累积收益率
    cum_returns = (1 + daily_returns).cumprod() - 1

    plt.figure(figsize=(12, 6))
    for col in cum_returns.columns:
        plt.plot(cum_returns.index, cum_returns[col], label=col)

    plt.title("ETF Cumulative Returns (Since 2010)")
    plt.xlabel("Date")
    plt.ylabel("Cumulative Return")
    plt.legend(loc="upper left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    #plt.savefig(save_path)  # 保存图片到当前文件夹
    plt.show()              # 弹窗显示图片



def calc_monthly_returns(prices):
    """计算月报酬"""
    # resample('ME').last() 表示按每个月最后一天采样，再算涨跌幅
    monthly_returns = prices.resample("ME").last().pct_change().dropna()
    return monthly_returns


def calc_max_drawdown(daily_returns):
    """计算每只 ETF 的最大回撤"""
    # 1. 算净值曲线（假设一开始投入 1 块钱）
    wealth_index = (1 + daily_returns).cumprod()
    # 2. 算截止到每一天的历史最高净值
    previous_peaks = wealth_index.cummax()
    # 3. 算每天相对于历史最高点的回撤幅度
    drawdowns = (wealth_index - previous_peaks) / previous_peaks
    # 4. 找出最小的那个数（跌幅最大，是个负数）
    max_drawdown = drawdowns.min()
    return max_drawdown


def calc_correlation_matrix(daily_returns):
    """计算相关系数矩阵"""
    return daily_returns.corr()


# ==========================================
# 主程序入口：把上面的函数串起来运行
# ==========================================
def main():
    tickers = ["SPY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]

    # 1. 下载并清理
    raw_prices = download_data(tickers, start_date="2010-01-01")
    prices = clean_data(raw_prices)

    # 2. (b) 年化指标 + 画图
    daily_returns, summary = calc_annual_metrics(prices)
    print("\n--- (b) Annualized Return & Volatility ---")
    print(summary.round(4))  # 保留4位小数打印
    plot_cumulative_returns(daily_returns)

    # 3. (c) 月报酬、最大回撤、相关性
    monthly_returns = calc_monthly_returns(prices)
    print("\n--- (c) Monthly Returns (Last 5 Months) ---")
    print(monthly_returns.tail().round(4))

    max_dd = calc_max_drawdown(daily_returns)
    print("\n--- (c) Maximum Drawdown ---")
    print(max_dd.round(4))

    corr_matrix = calc_correlation_matrix(daily_returns)
    print("\n--- (c) Correlation Matrix ---")
    print(corr_matrix.round(2))


if __name__ == "__main__":
    main()