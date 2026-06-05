#!/usr/bin/env python3
"""
SP500 Vegas Channel Daily Tracker
Daily chart EMA 144 / EMA 169 touch detection for top 100 S&P 500 stocks
Runs at 22:00 GMT+8 (14:00 UTC) Mon-Fri via GitHub Actions
"""

import os
import sys
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime

import yfinance as yf
import pandas as pd

# Top 100 S&P 500 by market cap (updated 2025)
SP500_TOP100 = [
    ("AAPL",  "Apple Inc."),
    ("MSFT",  "Microsoft Corp."),
    ("NVDA",  "NVIDIA Corp."),
    ("AMZN",  "Amazon.com Inc."),
    ("META",  "Meta Platforms Inc."),
    ("GOOGL", "Alphabet Inc. Class A"),
    ("GOOG",  "Alphabet Inc. Class C"),
    ("TSLA",  "Tesla Inc."),
    ("BRK-B", "Berkshire Hathaway Inc."),
    ("AVGO",  "Broadcom Inc."),
    ("LLY",   "Eli Lilly and Co."),
    ("JPM",   "JPMorgan Chase & Co."),
    ("V",     "Visa Inc."),
    ("MA",    "Mastercard Inc."),
    ("UNH",   "UnitedHealth Group Inc."),
    ("COST",  "Costco Wholesale Corp."),
    ("HD",    "Home Depot Inc."),
    ("NFLX",  "Netflix Inc."),
    ("XOM",   "Exxon Mobil Corp."),
    ("WMT",   "Walmart Inc."),
    ("JNJ",   "Johnson & Johnson"),
    ("BAC",   "Bank of America Corp."),
    ("PG",    "Procter & Gamble Co."),
    ("ABBV",  "AbbVie Inc."),
    ("ORCL",  "Oracle Corp."),
    ("KO",    "Coca-Cola Co."),
    ("AMD",   "Advanced Micro Devices Inc."),
    ("MRK",   "Merck & Co. Inc."),
    ("CSCO",  "Cisco Systems Inc."),
    ("CRM",   "Salesforce Inc."),
    ("CVX",   "Chevron Corp."),
    ("ACN",   "Accenture PLC"),
    ("MCD",   "McDonald's Corp."),
    ("ADBE",  "Adobe Inc."),
    ("IBM",   "International Business Machines Corp."),
    ("TMUS",  "T-Mobile US Inc."),
    ("WFC",   "Wells Fargo & Co."),
    ("ABT",   "Abbott Laboratories"),
    ("LIN",   "Linde PLC"),
    ("GE",    "GE Aerospace"),
    ("TMO",   "Thermo Fisher Scientific Inc."),
    ("ISRG",  "Intuitive Surgical Inc."),
    ("GS",    "Goldman Sachs Group Inc."),
    ("DHR",   "Danaher Corp."),
    ("AXP",   "American Express Co."),
    ("CAT",   "Caterpillar Inc."),
    ("NOW",   "ServiceNow Inc."),
    ("TXN",   "Texas Instruments Inc."),
    ("AMGN",  "Amgen Inc."),
    ("INTU",  "Intuit Inc."),
    ("BKNG",  "Booking Holdings Inc."),
    ("UBER",  "Uber Technologies Inc."),
    ("PEP",   "PepsiCo Inc."),
    ("PM",    "Philip Morris International Inc."),
    ("NEE",   "NextEra Energy Inc."),
    ("MS",    "Morgan Stanley"),
    ("SPGI",  "S&P Global Inc."),
    ("HON",   "Honeywell International Inc."),
    ("UNP",   "Union Pacific Corp."),
    ("AMAT",  "Applied Materials Inc."),
    ("RTX",   "RTX Corp."),
    ("BLK",   "BlackRock Inc."),
    ("LOW",   "Lowe's Companies Inc."),
    ("SYK",   "Stryker Corp."),
    ("C",     "Citigroup Inc."),
    ("SCHW",  "Charles Schwab Corp."),
    ("VRTX",  "Vertex Pharmaceuticals Inc."),
    ("PFE",   "Pfizer Inc."),
    ("MDT",   "Medtronic PLC"),
    ("ADP",   "Automatic Data Processing Inc."),
    ("BMY",   "Bristol-Myers Squibb Co."),
    ("GILD",  "Gilead Sciences Inc."),
    ("LRCX",  "Lam Research Corp."),
    ("T",     "AT&T Inc."),
    ("CB",    "Chubb Ltd."),
    ("DE",    "Deere & Co."),
    ("ETN",   "Eaton Corp. PLC"),
    ("REGN",  "Regeneron Pharmaceuticals Inc."),
    ("ELV",   "Elevance Health Inc."),
    ("SBUX",  "Starbucks Corp."),
    ("MO",    "Altria Group Inc."),
    ("MMC",   "Marsh & McLennan Companies Inc."),
    ("ZTS",   "Zoetis Inc."),
    ("CI",    "The Cigna Group"),
    ("DUK",   "Duke Energy Corp."),
    ("CME",   "CME Group Inc."),
    ("AON",   "Aon PLC"),
    ("ICE",   "Intercontinental Exchange Inc."),
    ("TGT",   "Target Corp."),
    ("KLAC",  "KLA Corp."),
    ("PLD",   "Prologis Inc."),
    ("AMT",   "American Tower Corp."),
    ("NSC",   "Norfolk Southern Corp."),
    ("SNPS",  "Synopsys Inc."),
    ("FI",    "Fiserv Inc."),
    ("APD",   "Air Products & Chemicals Inc."),
    ("MCO",   "Moody's Corp."),
    ("CDNS",  "Cadence Design Systems Inc."),
    ("SO",    "Southern Co."),
    ("CL",    "Colgate-Palmolive Co."),
]


def calculate_ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def download_price_data(tickers: list[str]) -> dict:
    """Batch download ~2 years of daily OHLC data for all tickers at once."""
    print(f"Downloading data for {len(tickers)} tickers...")
    raw = yf.download(
        tickers,
        period="2y",
        auto_adjust=True,
        group_by="ticker",
        progress=False,
        threads=True,
    )
    price_data: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        try:
            df = raw[ticker].dropna(subset=["Close"]).copy() if len(tickers) > 1 else raw.dropna(subset=["Close"]).copy()
            if len(df) >= 200:
                price_data[ticker] = df
        except Exception as e:
            print(f"  Skipping {ticker}: {e}")
    return price_data


def check_vegas_touch(ticker: str, df: pd.DataFrame) -> dict | None:
    """
    Vegas Channel = band between EMA 144 and EMA 169 on daily chart.
    Touch: today's candle (High-Low range) overlaps the EMA band.
    """
    df = df.copy()
    df["EMA144"] = calculate_ema(df["Close"], 144)
    df["EMA169"] = calculate_ema(df["Close"], 169)

    latest = df.iloc[-1]
    ema144 = float(latest["EMA144"])
    ema169 = float(latest["EMA169"])
    ch_low  = min(ema144, ema169)
    ch_high = max(ema144, ema169)

    h = float(latest["High"])
    l = float(latest["Low"])
    c = float(latest["Close"])

    if not (h >= ch_low and l <= ch_high):
        return None

    if c > ch_high:
        status = "由上方觸碰通道 ↓"
    elif c < ch_low:
        status = "由下方觸碰通道 ↑"
    else:
        status = "收盤價進入通道 ⚡"

    return {
        "ticker":    ticker,
        "date":      df.index[-1].strftime("%Y-%m-%d"),
        "close":     round(c, 2),
        "ema144":    round(ema144, 2),
        "ema169":    round(ema169, 2),
        "ch_low":    round(ch_low, 2),
        "ch_high":   round(ch_high, 2),
        "status":    status,
    }


def build_email_html(results: list[dict], report_date: str) -> tuple[str, str]:
    """Return (plain_text, html) for the email body."""
    if results:
        plain_lines = [
            f"SP500 Vegas Channel 觸碰報告 — {report_date}",
            f"共 {len(results)} 檔個股觸碰 Vegas 通道 (EMA144 / EMA169)\n",
        ]
        rows_html = ""
        for r in results:
            plain_lines.append(
                f"• {r['ticker']}  {r['name']}\n"
                f"  日期: {r['date']}  收盤: ${r['close']}\n"
                f"  EMA144: ${r['ema144']}  EMA169: ${r['ema169']}\n"
                f"  通道範圍: ${r['ch_low']} – ${r['ch_high']}\n"
                f"  狀態: {r['status']}\n"
            )
            rows_html += (
                f"<tr>"
                f"<td><b>{r['ticker']}</b></td>"
                f"<td>{r['name']}</td>"
                f"<td>{r['date']}</td>"
                f"<td>${r['close']}</td>"
                f"<td>${r['ema144']}</td>"
                f"<td>${r['ema169']}</td>"
                f"<td>${r['ch_low']} – ${r['ch_high']}</td>"
                f"<td>{r['status']}</td>"
                f"</tr>\n"
            )
        plain = "\n".join(plain_lines)
        html = f"""<html><body style="font-family:sans-serif">
<h2>📊 SP500 Vegas Channel 觸碰報告</h2>
<p><b>日期：</b>{report_date}　<b>觸碰數量：</b>{len(results)}</p>
<table border="1" cellpadding="6" cellspacing="0" style="border-collapse:collapse">
<thead style="background:#f0f0f0">
<tr>
  <th>代號</th><th>股名</th><th>資料日期</th><th>收盤</th>
  <th>EMA 144</th><th>EMA 169</th><th>通道範圍</th><th>狀態</th>
</tr>
</thead>
<tbody>
{rows_html}
</tbody>
</table>
<p style="color:#888;font-size:12px">Vegas Channel = EMA 144 / EMA 169 日線通道。觸碰代表當日K棒與通道有重疊。</p>
</body></html>"""
    else:
        plain = f"SP500 Vegas Channel 報告 — {report_date}\n\nTop 100 S&P 500 今日無個股觸碰 Vegas 通道。"
        html = f"""<html><body style="font-family:sans-serif">
<h2>📊 SP500 Vegas Channel 報告</h2>
<p><b>日期：</b>{report_date}</p>
<p>✅ Top 100 S&amp;P 500 今日無個股觸碰 Vegas 通道。</p>
</body></html>"""
    return plain, html


def send_email(results: list[dict], report_date: str) -> None:
    sender    = os.environ.get("EMAIL_SENDER", "")
    password  = os.environ.get("EMAIL_PASSWORD", "")
    recipient = os.environ.get("EMAIL_RECIPIENT", sender)

    if not sender or not password:
        print("⚠  EMAIL_SENDER / EMAIL_PASSWORD secrets not set — skipping email.")
        return

    subject = (
        f"SP500 Vegas 通道觸碰 {len(results)} 檔 — {report_date}"
        if results
        else f"SP500 Vegas 通道無觸碰 — {report_date}"
    )

    # Attach names to results for email
    name_map = {t: n for t, n in SP500_TOP100}
    for r in results:
        r["name"] = name_map.get(r["ticker"], r["ticker"])

    plain, html = build_email_html(results, report_date)

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"]    = sender
    msg["To"]      = recipient
    msg.attach(MIMEText(plain, "plain", "utf-8"))
    msg.attach(MIMEText(html,  "html",  "utf-8"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as srv:
        srv.login(sender, password)
        srv.sendmail(sender, recipient, msg.as_string())

    print(f"✉  Email sent to {recipient}")


def save_results(results: list[dict], report_date: str) -> None:
    os.makedirs("results", exist_ok=True)
    path = f"results/vegas_touch_{report_date}.csv"
    name_map = {t: n for t, n in SP500_TOP100}
    rows = [{**r, "name": name_map.get(r["ticker"], r["ticker"])} for r in results] if results else []
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"💾 Results saved to {path}")


def main() -> None:
    tickers   = [t for t, _ in SP500_TOP100]
    name_map  = {t: n for t, n in SP500_TOP100}

    price_data = download_price_data(tickers)
    print(f"Downloaded data for {len(price_data)} tickers.\n")

    results: list[dict] = []
    for ticker, df in price_data.items():
        hit = check_vegas_touch(ticker, df)
        if hit:
            results.append(hit)

    report_date = datetime.utcnow().strftime("%Y-%m-%d")

    print("=" * 60)
    print(f"Vegas Channel 觸碰報告 ({report_date} UTC)")
    print("=" * 60)
    if results:
        for r in results:
            print(
                f"  {r['ticker']:6s}  {name_map.get(r['ticker'], ''):40s}"
                f"  Close ${r['close']:>9.2f}"
                f"  EMA144 ${r['ema144']:>9.2f}  EMA169 ${r['ema169']:>9.2f}"
                f"  [{r['status']}]"
            )
    else:
        print("  無個股觸碰 Vegas 通道")
    print("=" * 60)
    print(f"共 {len(results)} 檔")

    save_results(results, report_date)
    send_email(results, report_date)


if __name__ == "__main__":
    main()
