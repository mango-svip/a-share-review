#!/usr/bin/env python
# -*- coding: utf-8 -*-
import json
import os
from datetime import datetime, timedelta
import pandas as pd
import akshare as ak

# =========================
# 配置参数
# =========================
MIN_PRICE = float(os.getenv("MIN_PRICE", 3))
MIN_TURNOVER = float(os.getenv("MIN_TURNOVER", 1e7))
MAX_STOCKS_FOR_LLM = int(os.getenv("MAX_STOCKS_FOR_LLM", 80))

ENABLE_BASIC_RISK = os.getenv("ENABLE_BASIC_RISK", "1") == "1"
RISK_LOOKBACK_DAYS = int(os.getenv("RISK_LOOKBACK_DAYS", "120"))
FACE_VALUE_WARN = float(os.getenv("FACE_VALUE_WARN", "1.30"))
FACE_VALUE_DANGER = float(os.getenv("FACE_VALUE_DANGER", "1.05"))
FACE_VALUE_HIT_DAYS = int(os.getenv("FACE_VALUE_HIT_DAYS", "3"))

SMALLCAP_WARN = float(os.getenv("SMALLCAP_WARN", "3000000000"))
LIQ_5D_AVG_WARN = float(os.getenv("LIQ_5D_AVG_WARN", "30000000"))

AMPLITUDE_WARN = float(os.getenv("AMPLITUDE_WARN", "15"))
FILTER_OUT_HIGH_RISK = os.getenv("FILTER_OUT_HIGH_RISK", "1") == "1"


# -------------------------
#  数据获取函数
# -------------------------
def fetch_index_snapshot() -> list:
    try:
        idx_df = ak.stock_zh_index_spot_sina()
        codes = ["sh000001", "sz399001", "sz399006"]
        sub = idx_df[idx_df["代码"].isin(codes)].copy()
        sub = sub.rename(columns={"代码": "code", "名称": "name", "最新价": "last",
            "涨跌幅": "pct_chg", "成交额": "amount"})
        sub["last"] = pd.to_numeric(sub["last"], errors="coerce")
        sub["pct_chg"] = pd.to_numeric(sub["pct_chg"], errors="coerce")
        sub["amount"] = pd.to_numeric(sub["amount"], errors="coerce")
        return sub.to_dict(orient="records")
    except Exception as e:
        print(f"Error fetching index: {e}")
        return []

def fetch_industry_board_top(top_n: int = 10) -> list:
    try:
        df = ak.stock_board_industry_name_em()
        df = df.rename(columns={"板块名称": "name", "板块代码": "code", "最新价": "last",
            "涨跌幅": "pct_chg", "总市值": "total_mv", "换手率": "turnover",
            "上涨家数": "up_count", "下跌家数": "down_count",
            "领涨股票": "leader", "领涨股票-涨跌幅": "leader_pct"})
        num_cols = ["last", "pct_chg", "total_mv", "turnover", "up_count", "down_count", "leader_pct"]
        for c in num_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.sort_values("pct_chg", ascending=False).head(top_n)
        return df.to_dict(orient="records")
    except Exception as e:
        print(f"Error fetching industry: {e}")
        return []

def fetch_a_share_spot() -> pd.DataFrame:
    try:
        df = ak.stock_zh_a_spot_em()
        df = df.rename(columns={"代码": "code", "名称": "name", "最新价": "price", "涨跌幅": "pct_chg",
            "涨跌额": "chg", "成交量": "volume", "成交额": "amount", "振幅": "amplitude",
            "最高": "high", "最低": "low", "今开": "open", "昨收": "prev_close",
            "量比": "volume_ratio", "换手率": "turnover_rate", "市盈率-动态": "pe_dynamic",
            "市净率": "pb", "总市值": "total_mv", "流通市值": "float_mv", "涨速": "speed",
            "5分钟涨跌": "pct_chg_5m", "60日涨跌幅": "pct_chg_60d", "年初至今涨跌幅": "pct_chg_ytd"})
        return df
    except Exception as e:
        print(f"Error fetching spot data: {e}")
        return pd.DataFrame()

def fetch_delisted_and_net_stocks() -> pd.DataFrame:
    try:
        df = ak.stock_staq_net_stop()
        df = df.rename(columns={"代码": "code", "名称": "name"})
        df["code"] = df["code"].astype(str).str.zfill(6)
        return df[["code", "name"]]
    except Exception:
        return pd.DataFrame(columns=["code", "name"])

# -------------------------
#  数据处理与过滤
# -------------------------
def basic_filter(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty: return df
    df = df.copy()
    mask_not_st = ~df["name"].astype(str).str.contains("ST", na=False)
    df = df[mask_not_st]
    
    delisted_df = fetch_delisted_and_net_stocks()
    if not delisted_df.empty:
        df = df[~df["code"].isin(delisted_df["code"])]

    df = df[pd.to_numeric(df["price"], errors="coerce").notna()]
    df = df[pd.to_numeric(df["amount"], errors="coerce").notna()]
    df["price"] = df["price"].astype(float)
    df["amount"] = df["amount"].astype(float)

    df = df[df["price"] >= MIN_PRICE]
    df = df[df["amount"] >= MIN_TURNOVER]
    df = df.sort_values("amount", ascending=False).reset_index(drop=True)
    return df

def pre_select_candidates(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty: return df
    df = df.copy()
    for col in ["pct_chg", "amount", "turnover_rate", "volume_ratio", "pct_chg_60d", "pct_chg_ytd", "speed"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[df["pct_chg"] > 1]
    df = df[df["amount"] > 5e7]
    df = df[df["turnover_rate"] > 2]
    df["style_tag"] = "普通活跃"

    mask_leader_like = ((df["pct_chg"] >= 6) & (df["turnover_rate"] >= 8) & (df["amount"] >= 1e8))
    df.loc[mask_leader_like, "style_tag"] = "强势龙头候选"

    mask_active = ((df["pct_chg"] >= 3) & (df["turnover_rate"] >= 5) & (df["amount"] >= 5e7))
    df.loc[mask_active & ~mask_leader_like, "style_tag"] = "主流活跃"

    if "pct_chg_60d" in df.columns and "speed" in df.columns:
        mask_breakout = ((df["pct_chg"].between(1, 4)) & (df["pct_chg_60d"] > 5) & (df["speed"] > 0) & (df["turnover_rate"] >= 3))
        df.loc[mask_breakout, "style_tag"] = "潜在突破"

    df = df[df["style_tag"].isin(["强势龙头候选", "主流活跃", "潜在突破", "普通活跃"])]
    df = df.sort_values(["style_tag", "amount"], ascending=[True, False])
    return df

_hist_cache = {}
def _date_yyyymmdd(days_ago: int = 0) -> str:
    d = datetime.now() - timedelta(days=days_ago)
    return d.strftime("%Y%m%d")

def fetch_hist_daily(code: str, lookback_days: int = RISK_LOOKBACK_DAYS) -> pd.DataFrame:
    code = str(code).zfill(6)
    if code in _hist_cache: return _hist_cache[code]
    end_date = _date_yyyymmdd(0)
    start_date = _date_yyyymmdd(lookback_days)
    try:
        h = ak.stock_zh_a_hist(symbol=code, period="daily", start_date=start_date, end_date=end_date, adjust="")
    except Exception:
        h = pd.DataFrame()
    _hist_cache[code] = h
    return h

def _calc_face_value_risk(hist_df: pd.DataFrame) -> tuple[bool, list]:
    reasons = []
    if hist_df is None or hist_df.empty:
        return False, ["历史K线获取失败/为空（面值风险无法评估）"]
    for col in ["收盘", "成交额"]:
        if col in hist_df.columns:
            hist_df[col] = pd.to_numeric(hist_df[col], errors="coerce")
    closes = hist_df["收盘"].dropna()
    if closes.empty:
        return False, ["历史收盘价缺失"]
    last_close = float(closes.iloc[-1])
    if last_close <= FACE_VALUE_DANGER:
        reasons.append(f"最新收盘价≤{FACE_VALUE_DANGER}（面值高危区）")
    elif last_close <= FACE_VALUE_WARN:
        reasons.append(f"最新收盘价≤{FACE_VALUE_WARN}（面值预警区）")
    
    last_20 = closes.tail(20)
    hit_days = int((last_20 <= 1.0).sum())
    if hit_days >= FACE_VALUE_HIT_DAYS:
        reasons.append(f"近20交易日收盘≤1元出现{hit_days}天")
    if float(last_20.min()) <= 1.02:
        reasons.append("近20交易日出现过极低价（接近1元）")
    is_high = ("面值退市风险显著" in " ".join(reasons)) or (last_close <= FACE_VALUE_DANGER)
    return is_high, reasons

def _calc_liquidity_risk(hist_df: pd.DataFrame) -> list:
    if hist_df is None or hist_df.empty or "成交额" not in hist_df.columns:
        return ["历史成交额缺失"]
    amt = pd.to_numeric(hist_df["成交额"], errors="coerce").dropna()
    if amt.empty: return ["历史成交额为空"]
    avg_5 = float(amt.tail(5).mean())
    if avg_5 < LIQ_5D_AVG_WARN:
        return [f"近5日均成交额<{LIQ_5D_AVG_WARN / 1e8:.2f}亿（流动性偏弱）"]
    return []

def enrich_with_basic_risk(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["price", "amount", "total_mv", "turnover_rate", "amplitude"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    
    risk_scores, risk_levels, risk_reasons = [], [], []
    for _, row in out.iterrows():
        reasons = []
        score = 0
        code = str(row.get("code", "")).zfill(6)
        name = str(row.get("name", ""))
        
        if ("ST" in name.upper()) or ("退" in name):
            score += 80; reasons.append("名称包含ST/退")
        
        mv = row.get("total_mv", None)
        if pd.notna(mv) and float(mv) > 0 and float(mv) < SMALLCAP_WARN:
            score += 12; reasons.append(f"总市值<{SMALLCAP_WARN/1e8:.0f}亿")
            
        amp = row.get("amplitude", None)
        if pd.notna(amp) and float(amp) >= AMPLITUDE_WARN:
            score += 8; reasons.append(f"振幅≥{AMPLITUDE_WARN}%")
            
        hist = fetch_hist_daily(code)
        face_high, face_reasons = _calc_face_value_risk(hist)
        score += 60 if face_high else (20 if any("面值预警" in x for x in face_reasons) else 0)
        reasons.extend(face_reasons)
        
        liq_reasons = _calc_liquidity_risk(hist)
        if any("流动性偏弱" in x for x in liq_reasons): score += 15
        reasons.extend(liq_reasons)
        
        level = "HIGH" if score >= 70 else ("MED" if score >= 35 else "LOW")
        risk_scores.append(score)
        risk_levels.append(level)
        risk_reasons.append("; ".join(reasons))
        
    out["risk_score"] = risk_scores
    out["risk_level"] = risk_levels
    out["risk_reasons"] = risk_reasons
    return out

def apply_basic_risk_filter(candidate_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_df = enrich_with_basic_risk(candidate_df)
    safe_df = all_df[all_df["risk_level"] != "HIGH"].copy() if FILTER_OUT_HIGH_RISK else all_df.copy()
    if "amount" in safe_df.columns:
        safe_df = safe_df.sort_values(["risk_level", "amount"], ascending=[True, False])
    return safe_df, all_df

# -------------------------
#  文本生成
# -------------------------
def build_index_text(index_list: list) -> str:
    lines = []
    for item in index_list:
        try:
            line = f"{item['name']}({item['code']}) 收盘 {float(item['last']):.2f} 点，涨跌幅 {float(item['pct_chg']):+.2f}% ，成交额约 {float(item['amount']) / 1e8:.1f} 亿元"
            lines.append(line)
        except: continue
    return "\n".join(lines)

def build_industry_text(industry_list: list) -> str:
    lines = []
    for item in industry_list:
        try:
            line = f"{item['name']}({item['code']}) 涨跌幅 {float(item['pct_chg']):+.2f}% ，换手率 {float(item['turnover']):.2f}% ，上涨 {int(item['up_count'])} 家 / 下跌 {int(item['down_count'])} 家，领涨 {item['leader']}({float(item['leader_pct']):+.2f}%)"
            lines.append(line)
        except: continue
    return "\n".join(lines)

def build_market_text(df: pd.DataFrame, max_rows: int = MAX_STOCKS_FOR_LLM) -> str:
    rows = []
    subset = df.head(max_rows)
    for _, row in subset.iterrows():
        try:
            code = str(row["code"]).zfill(6)
            name = str(row["name"])
            price = float(row["price"])
            pct_chg = float(row["pct_chg"]) if not pd.isna(row["pct_chg"]) else 0.0
            amount = float(row["amount"])
            turnover = float(row["turnover_rate"]) if not pd.isna(row["turnover_rate"]) else 0.0
            total_mv = float(row["total_mv"]) if not pd.isna(row["total_mv"]) else 0.0
            style = str(row.get("style_tag", "普通活跃"))
            risk = f"风险:{row.get('risk_level','')}({row.get('risk_score','')})"
            line = f"{code} {name} | 风格: {style} | {risk} | 价格: {price:.2f} | 涨跌幅: {pct_chg:+.2f}% | 成交额: {amount/1e8:.2f} 亿 | 换手: {turnover:.2f}% | 市值: {total_mv/1e8:.2f} 亿"
            rows.append(line)
        except: continue
    return "\n".join(rows)

def build_llm_prompt(market_text: str, index_text: str = "", industry_text: str = "") -> str:
    index_text = index_text or "（指数数据略）"
    industry_text = industry_text or "（行业板块表现略）"
    prompt = f"""
下面是今日 A 股的部分盘面数据：

【主要指数概况】
{index_text}

【行业板块概况（涨幅居前）】
{industry_text}

【成交活跃个股列表（部分）】
{market_text}

你的角色：
- 你是一个偏短线、偏趋势的 A 股交易助手，熟悉龙头股、抱团股、题材轮动等常见市场风格。
- 对于 风险:HIGH 的标的，禁止出现在 strong_candidates 中。

任务：
1. 先根据指数和行业板块概况，总结今天整体情绪和资金风格；
2. 再结合成交活跃个股，从中挑出 10-20 只具备短线或波段交易价值的标的（strong_candidates）；
3. 总结今天资金偏好的方向（theme_summary）。

输出：严格按照下面 JSON 模板，不能多字段、不能有注释或说明文字：

{{
  "strong_candidates": [
    {{
      "code": "000000",
      "name": "某某股份",
      "reason": "一句话说明为什么关注，重点从资金、结构、位置、换手等角度说明"
    }}
  ],
  "theme_summary": "一段简短总结今天大致的市场风格和资金方向"
}}
"""
    return prompt.strip()

# -------------------------
#  主流程封装
# -------------------------
def prepare_data_and_prompt() -> dict:
    """
    Step 1: Fetch data, filter, and build prompt.
    Returns a dict containing the prompt and the raw data for later merging.
    """
    spot_df = fetch_a_share_spot()
    if spot_df.empty:
        return {"error": "行情数据为空"}
    
    filtered_df = basic_filter(spot_df)
    candidate_df = pre_select_candidates(filtered_df)
    safe_df, all_risk_df = apply_basic_risk_filter(candidate_df)
    
    index_list = fetch_index_snapshot()
    industry_list = fetch_industry_board_top(top_n=10)
    
    market_text = build_market_text(all_risk_df, max_rows=MAX_STOCKS_FOR_LLM)
    index_text = build_index_text(index_list)
    industry_text = build_industry_text(industry_list)
    
    prompt = build_llm_prompt(market_text, index_text, industry_text)
    
    return {
        "prompt": prompt,
        "index_list": index_list,
        "industry_list": industry_list,
        "all_risk_df": all_risk_df,
        "safe_df": safe_df
    }

def extract_json_from_text(text: str) -> dict:
    text = text.strip()
    try:
        # Remove code blocks if present
        if text.startswith("```json"):
            text = text[7:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start: end + 1])
            except:
                pass
        return {}

def generate_markdown_report(data_context: dict, llm_result: dict) -> str:
    """
    Step 2: Combine LLM result with original data to form a report.
    """
    strong_candidates = llm_result.get("strong_candidates", [])
    theme_summary = llm_result.get("theme_summary", "（无总结）")
    
    all_risk_df = data_context.get("all_risk_df", pd.DataFrame())
    index_list = data_context.get("index_list", [])
    industry_list = data_context.get("industry_list", [])
    date_str = datetime.now().strftime("%Y-%m-%d")

    lines = [f"# {date_str} A股盘后复盘\n"]
    
    lines.append("## 一、指数与市场情绪\n")
    if index_list:
        lines.append(build_index_text(index_list))
    else:
        lines.append("数据缺失")

    lines.append("\n## 二、行业与风格\n")
    if industry_list:
        lines.append("| 行业板块 | 涨跌幅 | 换手率 | 上涨/下跌 | 领涨 | 领涨幅 |")
        lines.append("|---|---|---|---|---|---|")
        for item in industry_list:
            try:
                lines.append(f"| {item['name']} | {item['pct_chg']}% | {item['turnover']}% | {item['up_count']}/{item['down_count']} | {item['leader']} | {item['leader_pct']}% |")
            except: continue
    
    lines.append("\n## 三、AI 资金风格总结\n")
    lines.append(theme_summary)
    
    lines.append("\n## 四、重点关注标的\n")
    if not strong_candidates:
        lines.append("无重点标的")
    else:
        cand_df = pd.DataFrame(strong_candidates)
        # Merge to get real-time data accuracy
        if not all_risk_df.empty and "code" in cand_df.columns:
            # Ensure code format matches
            cand_df["code"] = cand_df["code"].astype(str).str.zfill(6)
            all_risk_df["code"] = all_risk_df["code"].astype(str).str.zfill(6)
            
            # Merge
            merged = cand_df.merge(all_risk_df, on=["code"], how="left", suffixes=("", "_orig"))
            # Use name from LLM or orig? Use orig for safety if available
            if "name_orig" in merged.columns:
                merged["name"] = merged["name_orig"].fillna(merged["name"])
        else:
            merged = cand_df

        lines.append("| 代码 | 名称 | 风格 | 现价 | 涨幅 | 成交(亿) | 换手 | 市值(亿) | 理由 |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        
        for _, row in merged.iterrows():
            code = row.get("code", "")
            name = row.get("name", "")
            style = row.get("style_tag", "-")
            price = row.get("price", 0)
            pct = row.get("pct_chg", 0)
            amt = row.get("amount", 0)
            turn = row.get("turnover_rate", 0)
            mv = row.get("total_mv", 0)
            reason = str(row.get("reason", "")).replace("\n", " ").replace("|", "/")
            
            try:
                line = f"| {code} | {name} | {style} | {float(price):.2f} | {float(pct):.2f}% | {float(amt)/1e8:.2f} | {float(turn):.2f}% | {float(mv)/1e8:.2f} | {reason} |"
                lines.append(line)
            except:
                # Fallback for missing numeric data
                lines.append(f"| {code} | {name} | - | - | - | - | - | - | {reason} |")
                
    return "\n".join(lines)
