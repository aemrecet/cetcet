
# ONEFILE MINI TERMINAL — no relative imports, everything inside this file.
# Run: pip install -r requirements.txt && streamlit run app_onefile.py

import os, sys, requests, pandas as pd, numpy as np, streamlit as st
import plotly.graph_objects as go
import yfinance as yf
from datetime import datetime, timedelta

APP_TITLE = "📱 OneFile Terminal (BIST/NASDAQ/SP500/CRYPTO)"
START_DATE = "2018-01-01"
FH_KEY = os.getenv("FINNHUB_API_KEY", "")

st.set_page_config(layout="centered", page_title=APP_TITLE, page_icon="📈")
st.markdown("<style>.block-container{max-width:900px}</style>", unsafe_allow_html=True)
st.title(APP_TITLE)
section = st.selectbox("Bölüm", ["Grafik","Tahmin","Haber","Alarmlar"], index=0)

def rsi(series: pd.Series, period: int = 14):
    delta = series.diff()
    up, down = delta.clip(lower=0), -delta.clip(upper=0)
    ma_up = up.ewm(com=period-1, adjust=False).mean()
    ma_down = down.ewm(com=period-1, adjust=False).mean()
    rs = ma_up / (ma_down + 1e-12)
    return 100 - (100/(1+rs))

def macd(series: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_val = ema_fast - ema_slow
    signal_line = macd_val.ewm(span=signal, adjust=False).mean()
    return macd_val, signal_line, macd_val - signal_line

def add_ta(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ret"] = out["Close"].pct_change()
    out["ma5"] = out["Close"].rolling(5).mean()
    out["ma20"] = out["Close"].rolling(20).mean()
    out["vol21"] = out["ret"].rolling(21).std()
    out["rsi14"] = rsi(out["Close"], 14)
    m, s, h = macd(out["Close"])
    out["macd"] = m; out["macd_sig"] = s; out["macd_hist"] = h
    return out

def _yf_symbol(sym: str) -> str:
    s = (sym or "").strip().upper()
    if s.startswith("BIST:"): s = s.split("BIST:")[1] + ".IS"
    return s

def fetch_history(symbol, start=START_DATE, end=None, interval="1d"):
    ys = _yf_symbol(symbol)
    try:
        df = yf.download(ys, start=start, end=end, interval=interval, progress=False, threads=False, auto_adjust=False)
        if df is not None and not df.empty:
            df.index = pd.to_datetime(df.index)
            return df.rename(columns={'Adj Close':'AdjClose'})
    except Exception:
        pass
    return pd.DataFrame()

@st.cache_data(show_spinner=False)
def get_bist_list():
    if not FH_KEY:
        return pd.DataFrame([
            {"symbol":"BIST:THYAO","name":"Turkish Airlines","sector":"BIST"},
            {"symbol":"BIST:GARAN","name":"Garanti BBVA","sector":"BIST"},
            {"symbol":"BIST:AKBNK","name":"Akbank","sector":"BIST"},
            {"symbol":"BIST:ASELS","name":"Aselsan","sector":"BIST"},
            {"symbol":"BIST:BIMAS","name":"BIM","sector":"BIST"},
            {"symbol":"BIST:KCHOL","name":"Koç Holding","sector":"BIST"},
            {"symbol":"BIST:EREGL","name":"Ereğli Demir Çelik","sector":"BIST"},
            {"symbol":"BIST:TCELL","name":"Turkcell","sector":"BIST"},
            {"symbol":"BIST:TUPRS","name":"Tüpraş","sector":"BIST"},
            {"symbol":"BIST:SISE","name":"Şişecam","sector":"BIST"},
        ])
    try:
        from finnhub import Client
        c = Client(api_key=FH_KEY)
        data = c.stock_symbols('BIST')
        rows = []
        for d in data:
            sym = (d.get('symbol') or '').strip()
            name = (d.get('description') or '').strip()
            typ = (d.get('type') or '').lower()
            if typ in ("common stock","equity","") and sym:
                rows.append({"symbol": f"BIST:{sym.replace('.IS','')}", "name": name, "sector":"BIST"})
        return pd.DataFrame(rows).drop_duplicates("symbol")
    except Exception:
        return pd.DataFrame()

@st.cache_data(show_spinner=False)
def get_nasdaq_100():
    import pandas as pd
    url = "https://en.wikipedia.org/wiki/Nasdaq-100"
    try:
        tables = pd.read_html(url)
        for t in tables:
            if "Ticker" in t.columns or "Ticker symbol" in t.columns or "Symbol" in t.columns:
                cands = [c for c in t.columns if "Ticker" in c or "Symbol" in c]
                sym_col = cands[0]
                names_col = [c for c in t.columns if "Company" in c or "Name" in c or "Security" in c]
                name_col = names_col[0] if names_col else sym_col
                df = t[[sym_col, name_col]].copy()
                df.columns = ["symbol","name"]
                df["symbol"] = df["symbol"].astype(str).str.upper()
                df["sector"] = "NDX"
                return df.dropna()
    except Exception:
        pass
    return pd.DataFrame()

@st.cache_data(show_spinner=False)
def get_sp500():
    import pandas as pd
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    try:
        tables = pd.read_html(url)
        df = tables[0].copy()
        sym_col = [c for c in df.columns if "Symbol" in c][0]
        name_col = [c for c in df.columns if "Security" in c or "Company" in c][0]
        sect_col = [c for c in df.columns if "GICS" in c and "Sector" in c][0]
        out = df[[sym_col, name_col, sect_col]].copy()
        out.columns = ["symbol","name","sector"]
        out["symbol"] = out["symbol"].astype(str).str.upper()
        return out.dropna()
    except Exception:
        return pd.DataFrame()

@st.cache_data(show_spinner=False)
def get_top_crypto(limit=500, vs="usd"):
    out, page = [], 1
    while len(out) < limit and page <= 5:
        url = f"https://api.coingecko.com/api/v3/coins/markets?vs_currency={vs}&order=market_cap_desc&per_page=250&page={page}&sparkline=false"
        try:
            j = requests.get(url, timeout=20, headers={"User-Agent":"onefile-terminal/1.0"}).json()
            if isinstance(j, list): out.extend(j)
            else: break
        except Exception:
            break
        page += 1
    if not out: return pd.DataFrame()
    df = pd.DataFrame(out)[["id","symbol","name","current_price","market_cap","price_change_percentage_24h"]]
    df["symbol"] = df["symbol"].astype(str).str.upper()
    return df.head(limit)

def tv_map(market, display_symbol):
    if market=="BIST":
        s = display_symbol.upper()
        if s.startswith("BIST:"): return s
        if s.endswith(".IS"): s = s[:-3]
        return f"BIST:{s}"
    elif market=="NASDAQ100":
        return f"NASDAQ:{display_symbol.upper()}"
    elif market=="SP500":
        return f"NYSE:{display_symbol.upper()}"
    elif market=="CRYPTO":
        base = display_symbol.upper()
        if not base.endswith("USDT"): base += "USDT"
        return f"BINANCE:{base}"
    return display_symbol

def yahoo_map(market, display_symbol):
    if market=="BIST":
        s = display_symbol.upper()
        if s.startswith("BIST:"): s = s.split("BIST:")[1]
        return f"{s}.IS"
    elif market in ("NASDAQ100","SP500"):
        return display_symbol.upper()
    elif market=="CRYPTO":
        base = display_symbol.upper().replace("USDT","")
        return f"{base}-USD"
    return display_symbol

def tv_widget(symbol: str, height=520):
    html = f'''
    <div class="tradingview-widget-container">
      <div id="tradingview_chart"></div>
      <script type="text/javascript" src="https://s3.tradingview.com/tv.js"></script>
      <script type="text/javascript">
        new TradingView.widget({{
          "width": "100%",
          "height": {int(height)},
          "symbol": "{symbol}",
          "interval": "D",
          "timezone": "Etc/UTC",
          "theme": "dark",
          "style": "1",
          "locale": "en",
          "allow_symbol_change": true,
          "container_id": "tradingview_chart"
        }});
      </script>
    </div>
    '''
    st.components.v1.html(html, height=height+20, scrolling=False)

def yahoo_chart(yahoo_symbol: str, start=START_DATE):
    df = fetch_history(yahoo_symbol, start=start)
    if df is None or df.empty:
        return None
    fig = go.Figure(data=[go.Candlestick(
        x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close']
    )])
    fig.update_layout(margin=dict(l=0,r=0,t=10,b=0), height=520)
    return fig

def sector_filter_ui(df, default_label="Tümü"):
    if "sector" in df.columns:
        sectors = [default_label] + sorted([s for s in df["sector"].dropna().astype(str).unique() if s])
        sec = st.selectbox("Sektör", sectors, index=0)
        if sec != default_label:
            df = df[df["sector"].astype(str)==sec]
    return df

from sklearn.ensemble import GradientBoostingClassifier
def make_features(df: pd.DataFrame) -> pd.DataFrame:
    return add_ta(df).dropna()
def train_and_predict(df: pd.DataFrame):
    feat = make_features(df)
    if feat is None or feat.empty:
        return None
    tgt = (feat["Close"].pct_change().shift(-1) > 0).astype(int)
    feat = feat.dropna()
    y = tgt.loc[feat.index]
    X = feat[["ret","ma5","ma20","vol21","rsi14","macd","macd_sig"]].replace([np.inf,-np.inf], np.nan).dropna()
    y = y.loc[X.index]
    if X.empty or y.empty or len(np.unique(y)) < 2:
        return None
    model = GradientBoostingClassifier(random_state=42).fit(X[:-1], y[:-1])
    p_up = float(model.predict_proba(X[-1:])[0,1])
    return p_up

def ensure_universe(name):
    key = f"{name}_df"
    if key in st.session_state and not st.session_state[key].empty:
        return st.session_state[key]
    if name=="bist":
        st.session_state[key] = get_bist_list()
    elif name=="ndx":
        st.session_state[key] = get_nasdaq_100()
    elif name=="spx":
        st.session_state[key] = get_sp500()
    elif name=="cg":
        st.session_state[key] = get_top_crypto(limit=500)
    else:
        st.session_state[key] = pd.DataFrame()
    return st.session_state[key]

# ---------- Grafik ----------
if section=="Grafik":
    market = st.radio("Piyasa", ["BIST","NASDAQ100","SP500","CRYPTO"], horizontal=True)
    engine = st.selectbox("Motor", ["Yerel (Yahoo)","TradingView"], index=0)

    if market=="BIST": df = ensure_universe("bist")
    elif market=="NASDAQ100": df = ensure_universe("ndx")
    elif market=="SP500": df = ensure_universe("spx")
    else: df = ensure_universe("cg")

    if df is None or df.empty:
        st.error("Liste alınamadı.")
    else:
        df = sector_filter_ui(df)
        sym = st.selectbox("Sembol", sorted(df["symbol"].astype(str).unique()))
        tvs = tv_map(market, sym); ysym = yahoo_map(market, sym)
        if market=="BIST": engine = st.selectbox("Motor", ["Yerel (Yahoo)","TradingView"], index=0)
        if engine=="TradingView":
            tv_widget(tvs)
            if market=="BIST": st.info("TradingView BIST hisselerinde lisans kısıtı olabilir. Görünmüyorsa 'Yerel (Yahoo)' seç.")
        else:
            fig = yahoo_chart(ysym, start=START_DATE)
            if fig is None: st.error("Yahoo verisi alınamadı.")
            else: st.plotly_chart(fig, use_container_width=True)

# ---------- Tahmin ----------
elif section=="Tahmin":
    market = st.radio("Piyasa", ["BIST","NASDAQ100","SP500","CRYPTO"], horizontal=True)
    if market=="BIST": df = ensure_universe("bist")
    elif market=="NASDAQ100": df = ensure_universe("ndx")
    elif market=="SP500": df = ensure_universe("spx")
    else: df = ensure_universe("cg")
    if df is None or df.empty:
        st.error("Liste alınamadı.")
    else:
        df = sector_filter_ui(df)
        sym = st.selectbox("Sembol", sorted(df["symbol"].astype(str).unique()))
        ysym = yahoo_map(market, sym)
        data = fetch_history(ysym, start=START_DATE)
        if data is None or data.empty:
            st.error("Veri alınamadı.")
        else:
            if st.button("Tahmin üret"):
                p = train_and_predict(data)
                if p is None: st.warning("Model için yeterli/uygun veri yok.")
                else:
                    label = "YUKARI" if p >= 0.5 else "AŞAĞI"
                    st.metric("AI Tahmin", label, delta=f"Güven: {p:.2f}")

# ---------- Haber ----------
elif section=="Haber":
    st.write("Finnhub anahtarı eklendi ise sembol haberi çekilir.")
    src = st.radio("Kaynak", ["BIST/NASDAQ/SP500","Serbest"], horizontal=True, index=0)
    if src == "Serbest":
        sym_news = st.text_input("Sembol", value="AAPL")
    else:
        market = st.radio("Piyasa", ["BIST","NASDAQ100","SP500"], horizontal=True)
        if market=="BIST":
            df = ensure_universe("bist"); sym = st.selectbox("BIST Sembol", sorted(df["symbol"].astype(str).unique()))
            sym_news = sym.replace("BIST:","") + ".IS"
        elif market=="NASDAQ100":
            df = ensure_universe("ndx"); sym = st.selectbox("NASDAQ100 Sembol", sorted(df["symbol"].astype(str).unique()))
            sym_news = sym
        else:
            df = ensure_universe("spx"); sym = st.selectbox("SP500 Sembol", sorted(df["symbol"].astype(str).unique()))
            sym_news = sym

    if not FH_KEY:
        st.info("Haber için FINNHUB_API_KEY gerekiyor (.env veya Secrets).")
    else:
        try:
            from finnhub import Client
            client = Client(api_key=FH_KEY)
            to_date = datetime.utcnow().date()
            from_date = to_date - timedelta(days=3)
            s = sym_news.upper()
            if s.endswith(".IS"): s = f"BIST:{s[:-3]}"
            news = client.company_news(s, _from=from_date.strftime('%Y-%m-%d'), to=to_date.strftime('%Y-%m-%d'))
            df_news = pd.DataFrame(news)
            if df_news.empty: st.info("Haber bulunamadı.")
            else:
                if 'datetime' in df_news.columns:
                    df_news['datetime'] = pd.to_datetime(df_news['datetime'], unit='s', utc=True)
                cols = [c for c in ["datetime","headline","source","url"] if c in df_news.columns]
                st.dataframe(df_news[cols])
        except Exception as e:
            st.error(f"Haber hatası: {e}")

# ---------- Alarmlar ----------
else:
    st.write("Koşulları seç ve 'Kontrol Et' de. Otomatik yenileme yok (Cloud limitleri için).")
    market = st.radio("Piyasa", ["BIST","NASDAQ100","SP500","CRYPTO"], horizontal=True)
    if market=="BIST": df = ensure_universe("bist")
    elif market=="NASDAQ100": df = ensure_universe("ndx")
    elif market=="SP500": df = ensure_universe("spx")
    else: df = ensure_universe("cg")
    if df is None or df.empty:
        st.error("Liste alınamadı.")
    else:
        df = sector_filter_ui(df)
        sym = st.selectbox("Sembol", sorted(df["symbol"].astype(str).unique()))
        ysym = yahoo_map(market, sym)

        st.markdown("**Koşullar**")
        c1, c2 = st.columns(2)
        with c1:
            use_ma = st.checkbox("Fiyat > MA20", value=True)
            use_rsi = st.checkbox("RSI aralığı", value=False)
            rsi_low = st.number_input("RSI alt", 0, 100, 30, 1)
            rsi_high = st.number_input("RSI üst", 0, 100, 70, 1)
        with c2:
            use_chg = st.checkbox("Günlük değişim %", value=False)
            chg_up = st.number_input("≥", -50.0, 50.0, 3.0, 0.5)
            chg_dn = st.number_input("≤", -50.0, 50.0, -3.0, 0.5)

        if st.button("Şimdi Kontrol Et"):
            data = fetch_history(ysym, start=START_DATE)
            if data is None or data.empty:
                st.error("Veri alınamadı.")
            else:
                close = float(data["Close"].iloc[-1])
                ma20 = float(data["Close"].rolling(20).mean().iloc[-1])
                ret1 = float(data["Close"].pct_change().iloc[-1] * 100.0)
                r = rsi(data["Close"], 14).iloc[-1]
                ok, notes = True, []
                if use_ma:
                    cond = close > ma20; ok = ok and cond
                    notes.append(f"Fiyat({close:.2f}) > MA20({ma20:.2f}) = {'OK' if cond else 'HAYIR'}")
                if use_rsi:
                    cond = (r >= rsi_low) and (r <= rsi_high); ok = ok and cond
                    notes.append(f"RSI({r:.1f}) ∈ [{rsi_low},{rsi_high}] = {'OK' if cond else 'HAYIR'}")
                if use_chg:
                    cond = (ret1 >= chg_up) or (ret1 <= chg_dn); ok = ok and cond
                    notes.append(f"Günlük değişim {ret1:.2f}% şartı = {'OK' if cond else 'HAYIR'}")
                st.markdown(f"<div class='card'><b>Alarm sonucu:</b> {'✅ ŞARTLAR SAĞLANDI' if ok else '❌ HENÜZ DEĞİL'}</div>", unsafe_allow_html=True)
                st.write("Detay:", " · ".join(notes))
