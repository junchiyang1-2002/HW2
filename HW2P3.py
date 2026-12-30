import os
from datetime import date, datetime
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import brentq


# ==========================================
# 1. 必做：抓取并保存所有到期日的 Option Chain
# ==========================================
def save_option_chain():
    ticker_symbol = "^SPX"
    tk = yf.Ticker(ticker_symbol)
    expirations = tk.options

    if not expirations:
        print("^SPX option chain not available. Switching to SPY...")
        ticker_symbol = "SPY"
        tk = yf.Ticker(ticker_symbol)
        expirations = tk.options

    spot_price = tk.history(period="1d")["Close"].iloc[-1]
    today_str = date.today().strftime("%Y-%m-%d")
    print(f"Downloading {ticker_symbol} option chains for {len(expirations)} expirations (Spot: {spot_price:.2f})...")

    all_chains = []
    for exp in expirations:
        try:
            chain = tk.option_chain(exp)

            calls = chain.calls.copy()
            calls["optionType"] = "call"

            puts = chain.puts.copy()
            puts["optionType"] = "put"

            combined = pd.concat([calls, puts], ignore_index=True)
            combined["expiration"] = exp
            combined["quoteDate"] = today_str
            combined["underlyingPrice"] = spot_price

            all_chains.append(combined)
        except Exception as e:
            print(f"Skipped {exp} due to error: {e}")

    full_df = pd.concat(all_chains, ignore_index=True)

    clean_symbol = ticker_symbol.replace("^", "")
    filename = f"{clean_symbol}_option_chain_{today_str}.csv"
    save_dir = os.path.dirname(os.path.abspath(__file__))
    filepath = os.path.join(save_dir, filename)

    full_df.to_csv(filepath, index=False)
    print(f"Done! Saved {len(full_df)} rows to:\n{filepath}")

    return full_df, clean_symbol


# ==========================================
# 2. 选做：Black-Scholes 定价与反推 IV
# ==========================================
def bs_price(S, K, T, r, sigma, option_type="call"):
    """Black-Scholes 期权定价公式"""
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def implied_volatility(mid_price, S, K, T, r, option_type="call"):
    """用 brentq 数值求解，从 mid 价反推隐含波动率 (IV)"""
    try:
        # 在 0.01% 到 500% 的波动率区间里找解，让 BS 理论价 == 市场 mid 价
        return brentq(
            lambda sigma: bs_price(S, K, T, r, sigma, option_type) - mid_price,
            1e-4, 5.0
        )
    except ValueError:
        return np.nan


def plot_volatility_smile(df, symbol, r=0.04):
    """挑一个大约 30 天后到期的日期，计算 IV 并画出 Volatility Smile"""
    today = date.today()
    expirations = sorted(df["expiration"].unique())

    # 挑一个最接近 30 天后到期的日期（流动性最好，Smile 最平滑）
    target_exp = min(
        expirations,
        key=lambda x: abs((datetime.strptime(x, "%Y-%m-%d").date() - today).days - 30)
    )
    T = (datetime.strptime(target_exp, "%Y-%m-%d").date() - today).days / 365.0
    sub = df[df["expiration"] == target_exp].copy()
    S = sub["underlyingPrice"].iloc[0]

    # 计算 mid 价，过滤掉没有报价(bid=0)的合约
    sub = sub[(sub["bid"] > 0) & (sub["ask"] > 0)].copy()
    sub["mid"] = (sub["bid"] + sub["ask"]) / 2

    # 标准做法：只留现价附近 ±15% 的虚值期权（K < S 用 Put，K >= S 用 Call）
    otm = sub[
        ((sub["optionType"] == "put") & (sub["strike"] < S)) |
        ((sub["optionType"] == "call") & (sub["strike"] >= S))
    ].copy()
    otm = otm[(otm["strike"] >= 0.85 * S) & (otm["strike"] <= 1.15 * S)].sort_values("strike")

    # 逐行反推 IV
    otm["iv"] = otm.apply(
        lambda row: implied_volatility(row["mid"], S, row["strike"], T, r, row["optionType"]),
        axis=1
    )
    otm = otm.dropna(subset=["iv"])

    print(f"\n--- Volatility Smile ({symbol}, Expiration: {target_exp}, T={T:.3f}y) ---")
    print(f"Computed IV for {len(otm)} strikes.")

    # 画图
    plt.figure(figsize=(10, 5))
    plt.plot(otm["strike"], otm["iv"] * 100, marker="o", markersize=4, label="Implied Volatility")
    plt.axvline(S, color="red", linestyle="--", alpha=0.6, label=f"Spot Price ({S:.2f})")
    plt.title(f"{symbol} Volatility Smile (Exp: {target_exp})")
    plt.xlabel("Strike Price")
    plt.ylabel("Implied Volatility (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    option_df, symbol = save_option_chain()
    plot_volatility_smile(option_df, symbol)