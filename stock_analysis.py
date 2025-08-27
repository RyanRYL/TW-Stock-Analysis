# stock_analysis.py - 台股分析工具
# 專注於技術面、基本面、籌碼面的綜合分析摘要
#
# 資料來源：Yahoo Finance, twstock
# 
# 免責聲明：
# 本程式僅供教育與研究用途，資料來源為 Yahoo Finance 與公開 API，
# 不保證數據正確性與即時性。程式所輸出的分析內容僅為自動化資訊整理，
# 不構成任何投資建議或保證獲利。使用者需自行承擔投資風險。
#
# 資料僅供研究，不保證正確性，若需商業使用請自行確認資料授權。

import math
import time
import os
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import yfinance as yf
from tqdm import tqdm
import talib
import requests
from io import StringIO

# ========= 設定參數 =========
DEFAULT_LOOKBACK_DAYS = 400  # 預設歷史數據回看天數

def get_stock_name(ticker: str) -> str:
    """獲取股票中文名稱"""
    clean_code = ticker.replace('.TW', '').replace('.TWO', '')
    
    try:
        import twstock
        if clean_code in twstock.codes:
            return twstock.codes[clean_code].name
    except:
        pass
    
    return clean_code

def safe_div(a, b):
    """安全除法，避免除零錯誤"""
    try:
        if b is None or b == 0:
            return np.nan
        return a / b
    except Exception:
        return np.nan

def try_best_suffix(base_code: str) -> str | None:
    """嘗試添加.TW或.TWO後綴找到有效的股票代碼"""
    if "." in base_code:
        return base_code  # 已帶後綴
    
    for suf in (".TW", ".TWO"):
        t = f"{base_code}{suf}"
        try:
            df = yf.download(t, period="5d", interval="1d", progress=False, auto_adjust=True, threads=False)
            if not df.empty:
                return t
        except Exception:
            pass
        time.sleep(0.2)
    return None

def normalize_tw_tickers(base_list: list[str]) -> list[str]:
    """標準化台股代碼格式"""
    norm = []
    for b in base_list:
        t = try_best_suffix(b)
        if t:
            norm.append(t)
    return sorted(set(norm))

def calculate_technical_indicators(hist_data: pd.DataFrame, ticker: str) -> dict:
    """計算技術指標"""
    try:
        if hist_data.empty or len(hist_data) < 50:
            return {"ticker": ticker, "error": "數據不足"}
        
        # 檢查必要欄位是否存在
        required_columns = ['High', 'Low', 'Close', 'Volume']
        missing_columns = [col for col in required_columns if col not in hist_data.columns]
        if missing_columns:
            return {"ticker": ticker, "error": f"缺少必要欄位: {missing_columns}"}
        
        # 使用復權後價格，並確保數據清理
        hist_clean = hist_data.dropna().copy()
        if len(hist_clean) < 50:
            return {"ticker": ticker, "error": "清理後數據不足"}
        
        high = hist_clean['High'].values.astype(np.float64)
        low = hist_clean['Low'].values.astype(np.float64)
        close = hist_clean['Close'].values.astype(np.float64)
        volume = hist_clean['Volume'].values.astype(np.float64)
        
        # 檢查數據維度
        if len(high) != len(low) or len(low) != len(close) or len(close) != len(volume):
            return {"ticker": ticker, "error": "數據維度不一致"}
        
        # 檢查是否有異常值
        if np.any(np.isinf(high)) or np.any(np.isinf(low)) or np.any(np.isinf(close)) or np.any(np.isinf(volume)):
            return {"ticker": ticker, "error": "數據包含無效值"}
        
        # 移動平均線
        ma5 = talib.SMA(close, timeperiod=5)
        ma10 = talib.SMA(close, timeperiod=10)
        ma20 = talib.SMA(close, timeperiod=20)
        ma60 = talib.SMA(close, timeperiod=60)
        ma200 = talib.SMA(close, timeperiod=200)
        
        # MACD
        macd, macd_signal, macd_hist = talib.MACD(close, fastperiod=12, slowperiod=26, signalperiod=9)
        
        # RSI
        rsi = talib.RSI(close, timeperiod=14)
        
        # KD指標
        k_percent, d_percent = talib.STOCH(high, low, close, fastk_period=9, slowk_period=3, slowd_period=3)
        
        # 布林通道
        bb_upper, bb_middle, bb_lower = talib.BBANDS(close, timeperiod=20, nbdevup=2, nbdevdn=2)
        
        # ATR和波動率
        atr = talib.ATR(high, low, close, timeperiod=14)
        natr = talib.NATR(high, low, close, timeperiod=14)
        
        # 動能指標
        momentum_5d = (close[-1] - close[-6]) / close[-6] if len(close) >= 6 else np.nan
        momentum_20d = (close[-1] - close[-21]) / close[-21] if len(close) >= 21 else np.nan
        
        # 成交量分析
        volume_ma20 = np.mean(volume[-20:]) if len(volume) >= 20 else np.mean(volume)
        volume_ratio = volume[-1] / volume_ma20 if volume_ma20 > 0 else 1
        
        # 52週高低點
        price_52w_high = np.max(close[-252:]) if len(close) >= 252 else np.max(close)
        price_52w_low = np.min(close[-252:]) if len(close) >= 252 else np.min(close)
        
        # 當前值
        current = {
            'ticker': ticker,  # 添加股票代碼
            'close': close[-1],
            'ma5': ma5[-1] if not np.isnan(ma5[-1]) else 0,
            'ma10': ma10[-1] if not np.isnan(ma10[-1]) else 0,
            'ma20': ma20[-1] if not np.isnan(ma20[-1]) else 0,
            'ma60': ma60[-1] if not np.isnan(ma60[-1]) else 0,
            'ma200': ma200[-1] if len(ma200) > 0 and not np.isnan(ma200[-1]) else 0,
            'macd': macd[-1] if not np.isnan(macd[-1]) else 0,
            'macd_signal': macd_signal[-1] if not np.isnan(macd_signal[-1]) else 0,
            'macd_hist': macd_hist[-1] if not np.isnan(macd_hist[-1]) else 0,
            'rsi': rsi[-1] if not np.isnan(rsi[-1]) else 50,
            'k': k_percent[-1] if not np.isnan(k_percent[-1]) else 50,
            'd': d_percent[-1] if not np.isnan(d_percent[-1]) else 50,
            'bb_upper': bb_upper[-1] if not np.isnan(bb_upper[-1]) else 0,
            'bb_middle': bb_middle[-1] if not np.isnan(bb_middle[-1]) else 0,
            'bb_lower': bb_lower[-1] if not np.isnan(bb_lower[-1]) else 0,
            'atr': atr[-1] if len(atr) > 0 and not np.isnan(atr[-1]) else 0,
            'natr': natr[-1] if len(natr) > 0 and not np.isnan(natr[-1]) else 0,
            'momentum_5d': momentum_5d,
            'momentum_20d': momentum_20d,
            'volume_ratio': volume_ratio,
            'price_52w_high': price_52w_high,
            'price_52w_low': price_52w_low,
            'volume_current': volume[-1],
            'volume_ma20': volume_ma20
        }
        
        # 計算衍生指標
        current['bb_position'] = (current['close'] - current['bb_lower']) / (current['bb_upper'] - current['bb_lower']) if current['bb_upper'] != current['bb_lower'] else 0.5
        current['dist_to_52w_high'] = (current['price_52w_high'] - current['close']) / current['price_52w_high'] * 100
        current['dist_to_52w_low'] = (current['close'] - current['price_52w_low']) / current['price_52w_low'] * 100
        current['atr_percent'] = current['atr'] / current['close'] * 100 if current['close'] > 0 else 0
        
        return current
        
    except Exception as e:
        return {"ticker": ticker, "error": f"計算錯誤: {str(e)}"}

def fetch_fundamentals_yf(ticker: str) -> dict:
    """獲取基本面數據"""
    try:
        t = yf.Ticker(ticker)
        
        def latest_or_none(df: pd.DataFrame):
            if df is None or df.empty:
                return None
            return df.iloc[:, 0]
        
        # 取得財務報表
        income = getattr(t, "financials", None)
        bal = getattr(t, "balance_sheet", None)
        cf = getattr(t, "cashflow", None)
        
        # 如果年度數據不足，嘗試季度數據
        if (income is None or income.empty) and hasattr(t, "quarterly_financials"):
            income = t.quarterly_financials
        if (bal is None or bal.empty) and hasattr(t, "quarterly_balance_sheet"):
            bal = t.quarterly_balance_sheet
        if (cf is None or cf.empty) and hasattr(t, "quarterly_cashflow"):
            cf = t.quarterly_cashflow
        
        income_latest = latest_or_none(income)
        bal_latest = latest_or_none(bal)
        cf_latest = latest_or_none(cf)
        
        # 計算財務比率
        # 負債比率
        total_liab = bal_latest.get("Total Liabilities Net Minority Interest") if isinstance(bal_latest, pd.Series) else np.nan
        total_assets = bal_latest.get("Total Assets") if isinstance(bal_latest, pd.Series) else np.nan
        debt_to_asset = safe_div(total_liab, total_assets)
        
        # 流動比率
        cur_assets = bal_latest.get("Current Assets") if isinstance(bal_latest, pd.Series) else np.nan
        cur_liab = bal_latest.get("Current Liabilities") if isinstance(bal_latest, pd.Series) else np.nan
        current_ratio = safe_div(cur_assets, cur_liab)
        
        # ROE & ROA
        net_income = income_latest.get("Net Income") if isinstance(income_latest, pd.Series) else np.nan
        equity = bal_latest.get("Stockholders Equity") if isinstance(bal_latest, pd.Series) else np.nan
        roe = safe_div(net_income, equity)
        roa = safe_div(net_income, total_assets)
        
        # 毛利率、營業利益率、淨利率
        total_revenue = income_latest.get("Total Revenue") if isinstance(income_latest, pd.Series) else np.nan
        gross_profit = income_latest.get("Gross Profit") if isinstance(income_latest, pd.Series) else np.nan
        operating_income = income_latest.get("Operating Income") if isinstance(income_latest, pd.Series) else np.nan
        
        gross_margin = safe_div(gross_profit, total_revenue)
        operating_margin = safe_div(operating_income, total_revenue)
        net_margin = safe_div(net_income, total_revenue)
        
        # 現金流
        ocf = cf_latest.get("Operating Cash Flow") if isinstance(cf_latest, pd.Series) else np.nan
        
        # 從info獲取市場數據
        try:
            info = t.info
            pe_ratio = info.get('trailingPE', np.nan)
            pb_ratio = info.get('priceToBook', np.nan)
            eps = info.get('trailingEps', np.nan)
            dividend_yield = info.get('dividendYield', np.nan)
            market_cap = info.get('marketCap', np.nan)
            
            # 調整股息殖利率格式
            if pd.notna(dividend_yield) and dividend_yield <= 1.0:
                dividend_yield = dividend_yield * 100
        except:
            pe_ratio = pb_ratio = eps = dividend_yield = market_cap = np.nan
        
        return {
            "ticker": ticker,
            "debt_to_asset": debt_to_asset,
            "current_ratio": current_ratio,
            "roe": roe,
            "roa": roa,
            "gross_margin": gross_margin,
            "operating_margin": operating_margin,
            "net_margin": net_margin,
            "operating_cf": ocf,
            "net_income": net_income,
            "pe_ratio": pe_ratio,
            "pb_ratio": pb_ratio,
            "eps": eps,
            "dividend_yield": dividend_yield,
            "market_cap": market_cap,
            "total_revenue": total_revenue
        }
        
    except Exception as e:
        return {
            "ticker": ticker,
            "error": f"基本面數據獲取失敗: {str(e)}"
        }

def fetch_insider_activity(ticker: str) -> dict:
    """獲取大股東/內部人交易活動"""
    try:
        t = yf.Ticker(ticker)
        insider_score = 0
        insider_activity = "中性"
        
        # 獲取內部人購買數據
        try:
            insider_purchases = t.insider_purchases
            if not insider_purchases.empty:
                net_shares_row = insider_purchases[
                    insider_purchases['Insider Purchases Last 6m'].str.contains('Net Shares Purchased', na=False)
                ]
                
                if not net_shares_row.empty:
                    net_shares = net_shares_row['Shares'].iloc[0]
                    if pd.notna(net_shares) and net_shares > 0:
                        insider_score += 1
                        insider_activity = "內部人買入"
                    elif pd.notna(net_shares) and net_shares < 0:
                        insider_score -= 1
                        insider_activity = "內部人賣出"
        except Exception:
            pass
        
        # 獲取機構投資人變化
        try:
            institutional = t.institutional_holders
            if not institutional.empty:
                avg_change = institutional['pctChange'].mean()
                if pd.notna(avg_change) and avg_change > 5:
                    insider_score += 1
                    if insider_activity == "中性":
                        insider_activity = "機構增持"
                    else:
                        insider_activity += "+機構增持"
                elif pd.notna(avg_change) and avg_change < -5:
                    insider_score -= 1
                    if insider_activity == "中性":
                        insider_activity = "機構減持"
                    else:
                        insider_activity += "+機構減持"
        except Exception:
            pass
        
        return {
            "ticker": ticker,
            "insider_score": insider_score,
            "insider_activity": insider_activity
        }
        
    except Exception:
        return {
            "ticker": ticker,
            "insider_score": 0,
            "insider_activity": "數據不足"
        }

def generate_analysis_summary(tech_data: dict, fund_data: dict, insider_data: dict, stock_name: str) -> dict:
    """生成股票分析摘要"""
    summary = {
        "股票代碼": tech_data.get('ticker', ''),
        "股票名稱": stock_name,
        "當前股價": tech_data.get('close', 0),
        "技術面摘要": [],
        "基本面摘要": [],
        "籌碼面摘要": [],
        "風險提醒": []
    }
    
    # ========= 技術面分析 =========
    tech_summary = []
    
    # 價格位置
    current_price = tech_data.get('close', 0)
    dist_high = tech_data.get('dist_to_52w_high', 0)
    dist_low = tech_data.get('dist_to_52w_low', 0)
    
    if dist_high < 10:
        tech_summary.append(f"📍 接近52週高點 (距高點{dist_high:.1f}%)")
    elif dist_low < 15:
        tech_summary.append(f"📍 接近52週低點 (距低點{dist_low:.1f}%)")
    else:
        tech_summary.append(f"📍 股價中位 (距高點{dist_high:.1f}%, 距低點{dist_low:.1f}%)")
    
    # 均線趨勢
    ma5 = tech_data.get('ma5', 0)
    ma20 = tech_data.get('ma20', 0)
    ma60 = tech_data.get('ma60', 0)
    
    if current_price > ma5 > ma20 > ma60:
        tech_summary.append("📈 多頭排列，趨勢向上")
    elif current_price < ma5 < ma20 < ma60:
        tech_summary.append("📉 空頭排列，趨勢向下")
    elif current_price > ma20:
        tech_summary.append("📊 價格站上月線")
    else:
        tech_summary.append("📊 價格跌破月線")
    
    # RSI狀態
    rsi = tech_data.get('rsi', 50)
    if rsi > 70:
        tech_summary.append(f"⚠️ RSI超買狀態 ({rsi:.1f})")
        summary["風險提醒"].append("RSI顯示超買狀態")
    elif rsi < 30:
        tech_summary.append(f"📊 RSI超賣狀態 ({rsi:.1f})")
    else:
        tech_summary.append(f"📊 RSI正常區間 ({rsi:.1f})")
    
    # MACD趨勢
    macd = tech_data.get('macd', 0)
    macd_signal = tech_data.get('macd_signal', 0)
    
    if macd > macd_signal and macd > 0:
        tech_summary.append("🚀 MACD黃金交叉，動能向上")
    elif macd < macd_signal and macd < 0:
        tech_summary.append("📉 MACD死亡交叉，動能向下")
    elif macd > macd_signal:
        tech_summary.append("📈 MACD黃金交叉，但仍在零軸下")
    else:
        tech_summary.append("📊 MACD走勢平淡")
    
    # 短期動能
    momentum_5d = tech_data.get('momentum_5d', 0)
    if pd.notna(momentum_5d):
        if momentum_5d > 0.05:
            tech_summary.append(f"🚀 近期表現 (5日漲{momentum_5d*100:.1f}%)")
        elif momentum_5d < -0.05:
            tech_summary.append(f"📉 近期表現 (5日跌{abs(momentum_5d)*100:.1f}%)")
        else:
            tech_summary.append("📊 近期波動平穩")
    
    # 成交量狀況
    volume_ratio = tech_data.get('volume_ratio', 1)
    if volume_ratio > 2:
        tech_summary.append(f"📊 成交量激增 ({volume_ratio:.1f}倍)")
    elif volume_ratio > 1.5:
        tech_summary.append(f"📊 成交量放大 ({volume_ratio:.1f}倍)")
    elif volume_ratio < 0.5:
        tech_summary.append("📊 成交量萎縮")
        summary["風險提醒"].append("成交量萎縮")
    
    summary["技術面摘要"] = tech_summary
    
    # ========= 基本面分析 =========
    fund_summary = []
    
    # ROE表現
    roe = fund_data.get('roe', np.nan)
    if pd.notna(roe):
        if roe > 0.20:
            fund_summary.append(f"⭐ ROE優異 ({roe*100:.1f}%) - 股東權益報酬率超過20%，獲利能力強")
        elif roe > 0.15:
            fund_summary.append(f"👍 ROE良好 ({roe*100:.1f}%) - 股東權益報酬率在15-20%間，獲利表現佳")
        elif roe > 0.08:
            fund_summary.append(f"📊 ROE尚可 ({roe*100:.1f}%) - 股東權益報酬率在8-15%間，獲利能力一般")
        else:
            fund_summary.append(f"⚠️ ROE偏低 ({roe*100:.1f}%) - 股東權益報酬率低於8%，獲利能力較弱")
            summary["風險提醒"].append("ROE偏低，公司獲利能力相對較弱")
    else:
        fund_summary.append("❓ ROE數據不足 - 無法取得股東權益報酬率資料")
    
    # 負債比率
    debt_ratio = fund_data.get('debt_to_asset', np.nan)
    if pd.notna(debt_ratio):
        if debt_ratio < 0.3:
            fund_summary.append(f"💪 負債比率低 ({debt_ratio*100:.1f}%) - 公司借款相對較少，財務結構穩健")
        elif debt_ratio < 0.6:
            fund_summary.append(f"📊 負債比率適中 ({debt_ratio*100:.1f}%) - 公司借款在合理範圍內")
        else:
            fund_summary.append(f"⚠️ 負債比率偏高 ({debt_ratio*100:.1f}%) - 公司借款較多，需注意財務風險")
            summary["風險提醒"].append("負債比率偏高，公司財務槓桿較大")
    
    # PE本益比
    pe_ratio = fund_data.get('pe_ratio', np.nan)
    if pd.notna(pe_ratio) and pe_ratio > 0:
        if pe_ratio < 15:
            fund_summary.append(f"💎 本益比合理 ({pe_ratio:.1f}倍) - 股價相對獲利倍數較低，估值偏便宜")
        elif pe_ratio < 25:
            fund_summary.append(f"📊 本益比適中 ({pe_ratio:.1f}倍) - 股價相對獲利倍數在合理範圍")
        else:
            fund_summary.append(f"⚠️ 本益比偏高 ({pe_ratio:.1f}倍) - 股價相對獲利倍數較高，估值偏貴")
            summary["風險提醒"].append("本益比偏高")
    
    # 股息殖利率
    dividend_yield = fund_data.get('dividend_yield', np.nan)
    if pd.notna(dividend_yield) and dividend_yield > 0:
        if dividend_yield > 5:
            fund_summary.append(f"💰 高股息 ({dividend_yield:.1f}%) - 公司配發股息豐厚，殖利率超過5%")
        elif dividend_yield > 3:
            fund_summary.append(f"💰 股息穩定 ({dividend_yield:.1f}%) - 公司有穩定的股息配發，殖利率在3-5%")
        else:
            fund_summary.append(f"📊 股息普通 ({dividend_yield:.1f}%) - 公司股息配發較少，殖利率低於3%")
    
    # 毛利率
    gross_margin = fund_data.get('gross_margin', np.nan)
    if pd.notna(gross_margin):
        if gross_margin > 0.4:
            fund_summary.append(f"⭐ 毛利率優異 ({gross_margin*100:.1f}%) - 公司產品售價減去成本後仍有超過40%利潤")
        elif gross_margin > 0.25:
            fund_summary.append(f"👍 毛利率良好 ({gross_margin*100:.1f}%) - 公司產品毛利率在25-40%間，獲利結構佳")
        else:
            fund_summary.append(f"📊 毛利率一般 ({gross_margin*100:.1f}%) - 公司產品毛利率低於25%，競爭較激烈")
    
    summary["基本面摘要"] = fund_summary
    
    # ========= 籌碼面分析 =========
    insider_summary = []
    
    # 大股東態度
    insider_score = insider_data.get('insider_score', 0)
    insider_activity = insider_data.get('insider_activity', '中性')
    
    if insider_score >= 1:
        insider_summary.append(f"👍 大股東態度正面 ({insider_activity}) - 內部人或機構投資人近期有增持動作")
    elif insider_score <= -1:
        insider_summary.append(f"👎 大股東態度負面 ({insider_activity}) - 內部人或機構投資人近期有減持動作")
        summary["風險提醒"].append("大股東近期有賣出動作，需留意籌碼變化")
    else:
        if insider_activity == "中性":
            insider_summary.append(f"📊 大股東態度中性 - 內部人與機構投資人近期無明顯買賣動作")
        else:
            insider_summary.append(f"📊 大股東態度中性 ({insider_activity}) - 買賣力道相當或無明顯變化")
    
    # 成交量變化（籌碼活躍度）
    volume_ratio = tech_data.get('volume_ratio', 1)
    if volume_ratio > 1.5:
        insider_summary.append(f"🔥 籌碼活躍 - 成交量比平常多{volume_ratio:.1f}倍，市場關注度高")
    elif volume_ratio < 0.7:
        insider_summary.append(f"😴 籌碼沉寂 - 成交量比平常少，僅{volume_ratio:.1f}倍，市場關注度低")
        summary["風險提醒"].append("成交量清淡")
    else:
        insider_summary.append(f"📊 籌碼正常流動 - 成交量維持在平常{volume_ratio:.1f}倍左右")
    
    # 布林通道位置（價格籌碼聚集度）
    bb_position = tech_data.get('bb_position', 0.5)
    if bb_position > 0.8:
        insider_summary.append(f"📈 股價偏高位置 - 位於布林通道上方({bb_position:.1f})")
    elif bb_position < 0.2:
        insider_summary.append(f"📉 股價偏低位置 - 位於布林通道下方({bb_position:.1f})")
    else:
        insider_summary.append(f"📊 股價中性位置 - 位於布林通道中間({bb_position:.1f})")
    
    summary["籌碼面摘要"] = insider_summary
    
    return summary

def get_lookback_days() -> int:
    """互動式選擇歷史數據回看天數"""
    print("\n📅 選擇歷史數據分析期間：")
    print("1. 預設 (400天，約16個月)")
    print("2. 100天 (約4個月)")
    print("3. 200天 (約8個月)")
    print("4. 600天 (約24個月)")
    print("5. 自訂天數")
    
    while True:
        try:
            choice = input("\n請選擇 (1-5): ").strip()
            
            if choice == "1":
                return DEFAULT_LOOKBACK_DAYS
            elif choice == "2":
                return 100
            elif choice == "3":
                return 200
            elif choice == "4":
                return 600
            elif choice == "5":
                custom_days = input("請輸入自訂天數 (範圍50-1000天): ").strip()
                days = int(custom_days)
                if 50 <= days <= 1000:
                    return days
                else:
                    print("❌ 天數應介於50-1000天之間，請重新輸入")
                    continue
            else:
                print("❌ 請選擇1-5之間的數字")
                continue
                
        except ValueError:
            print("❌ 請輸入有效的數字")
            continue
        except KeyboardInterrupt:
            print("\n使用預設值: 400天")
            return DEFAULT_LOOKBACK_DAYS

def analyze_stock(stock_codes: str | list[str], lookback_days: int = None) -> list[dict]:
    """
    股票分析主函數
    
    Args:
        stock_codes: 股票代碼，可以是字串（單一股票）或列表（多檔股票）
                    支援格式：'2330', ['2330', '2317'], '2330,2317,2454'
        lookback_days: 歷史數據回看天數，如果為None則使用預設值
    
    Returns:
        分析結果列表
    """
    if lookback_days is None:
        lookback_days = DEFAULT_LOOKBACK_DAYS
    print("📊 台股簡化分析工具")
    print(f"📅 分析期間: {lookback_days}天")
    print("=" * 50)
    
    # 處理輸入格式
    if isinstance(stock_codes, str):
        if ',' in stock_codes:
            tickers = [code.strip() for code in stock_codes.split(',')]
        else:
            tickers = [stock_codes.strip()]
    elif isinstance(stock_codes, list):
        tickers = [str(code).strip() for code in stock_codes]
    else:
        raise ValueError("stock_codes 必須是字串或列表格式")
    
    print(f"🔍 分析股票: {', '.join(tickers)}")
    
    # 檢查股票數量限制
    if len(tickers) > 10:
        print(f"❌ 一次最多只能分析10檔股票，您輸入了{len(tickers)}檔")
        print("💡 請減少股票數量或分批進行分析")
        return []
    
    # 標準化股票代碼
    normalized_tickers = normalize_tw_tickers(tickers)
    if not normalized_tickers:
        print("❌ 無法找到有效的股票代碼")
        return []
    
    results = []
    
    for ticker in tqdm(normalized_tickers, desc="分析進度", unit="檔"):
        try:
            print(f"\n🔍 正在分析 {ticker}...")
            
            # 下載歷史數據
            hist = yf.download(
                ticker,
                period=f"{lookback_days}d",
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False
            )
            
            if hist.empty:
                print(f"❌ {ticker} 無法獲取數據")
                continue
            
            # 處理不同的數據格式
            # 如果是MultiIndex（多股票下載），提取單一股票數據
            if isinstance(hist.columns, pd.MultiIndex):
                # 重構數據格式
                try:
                    hist_clean = pd.DataFrame()
                    for col in ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']:
                        if (col, ticker) in hist.columns:
                            hist_clean[col] = hist[(col, ticker)]
                        elif len(hist.columns.get_level_values(0).unique()) == 1:
                            # 只有一個ticker的情況
                            matching_cols = [c for c in hist.columns if c[0] == col]
                            if matching_cols:
                                hist_clean[col] = hist[matching_cols[0]]
                    hist = hist_clean
                except Exception as e:
                    print(f"❌ {ticker} 數據格式處理失敗: {e}")
                    continue
            
            # 確保有必要的列
            if hist.empty:
                print(f"❌ {ticker} 處理後數據為空")
                continue
            
            # 確保列名正確
            if 'Adj Close' in hist.columns and 'Close' not in hist.columns:
                hist['Close'] = hist['Adj Close']
            elif 'Adj Close' in hist.columns:
                # 使用復權價格覆蓋原始收盤價
                hist['Close'] = hist['Adj Close']
            
            # 檢查是否有必要的OHLCV數據
            required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
            missing_cols = [col for col in required_cols if col not in hist.columns]
            if missing_cols:
                print(f"❌ {ticker} 缺少必要數據欄位: {missing_cols}")
                continue
            
            # 計算技術指標
            tech_data = calculate_technical_indicators(hist, ticker)
            if 'error' in tech_data:
                print(f"❌ {ticker} 技術分析失敗: {tech_data['error']}")
                continue
            
            # 獲取基本面數據
            fund_data = fetch_fundamentals_yf(ticker)
            if 'error' in fund_data:
                print(f"⚠️ {ticker} 基本面數據不完整: {fund_data['error']}")
            
            # 獲取籌碼數據
            insider_data = fetch_insider_activity(ticker)
            
            # 獲取股票名稱
            stock_name = get_stock_name(ticker)
            
            # 生成分析摘要
            analysis_summary = generate_analysis_summary(tech_data, fund_data, insider_data, stock_name)
            
            results.append(analysis_summary)
            
            time.sleep(0.5)  # 避免請求過於頻繁
            
        except Exception as e:
            print(f"❌ {ticker} 分析失敗: {e}")
            continue
    
    return results

def display_analysis_results(results: list[dict]):
    """顯示分析結果"""
    if not results:
        print("❌ 沒有成功分析的股票")
        return
    
    print(f"\n📈 分析完成！共 {len(results)} 檔股票")
    print("=" * 80)
    
    for result in results:
        print(f"\n🏢 {result['股票代碼']} - {result['股票名稱']}")
        print(f"💰 當前股價: ${result['當前股價']:.2f}")
        print()
        
        # 技術面
        print("🔧 技術面分析:")
        for item in result['技術面摘要']:
            print(f"   {item}")
        print()
        
        # 基本面
        print("📊 基本面分析:")
        for item in result['基本面摘要']:
            print(f"   {item}")
        print()
        
        # 籌碼面
        print("💼 籌碼面分析:")
        for item in result['籌碼面摘要']:
            print(f"   {item}")
        print()
        
        # 風險提醒
        if result['風險提醒']:
            print("⚠️ 風險提醒:")
            for item in result['風險提醒']:
                print(f"   🚨 {item}")
            print()
        
        print("-" * 80)

def save_analysis_to_excel(results: list[dict], filename: str = None) -> str:
    """將分析結果保存到Excel"""
    if not results:
        return ""
    
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"股票分析結果_{timestamp}.xlsx"
    
    # 準備Excel數據
    excel_data = []
    for result in results:
        row = {
            '股票代碼': result['股票代碼'],
            '股票名稱': result['股票名稱'],
            '當前股價': result['當前股價'],
            '技術面摘要': ' | '.join(result['技術面摘要']),
            '基本面摘要': ' | '.join(result['基本面摘要']),
            '籌碼面摘要': ' | '.join(result['籌碼面摘要']),
            '風險提醒': ' | '.join(result['風險提醒']) if result['風險提醒'] else '無'
        }
        excel_data.append(row)
    
    df = pd.DataFrame(excel_data)
    
    with pd.ExcelWriter(filename, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='股票分析結果', index=False)
        
        # 設定列寬
        worksheet = writer.sheets['股票分析結果']
        column_widths = {
            'A': 12,  # 股票代碼
            'B': 15,  # 股票名稱
            'C': 12,  # 當前股價
            'D': 50,  # 技術面摘要
            'E': 50,  # 基本面摘要
            'F': 40,  # 籌碼面摘要
            'G': 40,  # 風險提醒
        }
        
        for col, width in column_widths.items():
            worksheet.column_dimensions[col].width = width
    
    return filename

def main():
    """主程式"""
    print("🎯 台股現況分析工具 v1.1")
    print("專注於技術面、基本面、籌碼面的客觀分析（純分析無建議）")
    print("資料來源：Yahoo Finance, twstock")
    print("=" * 70)
    print("⚠️  免責聲明：本程式僅供教育與研究用途，不構成投資建議")
    print("   資料不保證正確性與即時性，使用者需自行承擔投資風險")
    print("=" * 70)
    print()
    
    try:
        stock_input = input("請輸入股票代碼（多檔請用逗號隔開，最多10檔，例如: 2330,2317,2454）: ").strip()
        
        if not stock_input:
            print("❌ 未輸入股票代碼")
            return
        
        # 選擇分析期間
        lookback_days = get_lookback_days()
        print(f"\n✅ 已選擇分析期間: {lookback_days}天")
        
        # 執行分析
        results = analyze_stock(stock_input, lookback_days)
        
        if not results:
            print("❌ 分析失敗，請檢查股票代碼或網路連線")
            return
        
        # 顯示結果
        display_analysis_results(results)
        
        # 詢問是否保存Excel
        save_choice = input("\n💾 是否保存分析結果到Excel？(y/n): ").strip().lower()
        if save_choice in ['y', 'yes', '是']:
            filename = save_analysis_to_excel(results)
            print(f"✅ 分析結果已保存: {filename}")
        
    except KeyboardInterrupt:
        print("\n\n👋 程式已退出")
    except Exception as e:
        print(f"\n❌ 執行錯誤: {e}")
        print("💡 請檢查輸入格式或網路連線")

if __name__ == "__main__":
    main()