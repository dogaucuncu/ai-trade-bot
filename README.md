<p align="center">
 <img src="https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
 <img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
 <img src="https://img.shields.io/badge/FastAPI-0.110+-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI">
 <img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge" alt="License">
 <img src="https://img.shields.io/badge/Status-Active-brightgreen?style=for-the-badge" alt="Status">
</p>

<h1 align="center">AI Trade Bot</h1>

<p align="center">
 <strong>Yapay Zeka Destekli Kripto & Hisse Senedi Mikro-Sermaye Trading Botu</strong>
</p>

<p align="center">
 LSTM derin öğrenme, ensemble strateji motoru, gerçek zamanlı dashboard ve<br>
 çok katmanlı risk yönetimi ile donatılmış otonom trading sistemi.
</p>

<p align="center">
 <a href="#özellikler">Özellikler</a> •
 <a href="#mimari">Mimari</a> •
 <a href="#kurulum">Kurulum</a> •
 <a href="#kullanım">Kullanım</a> •
 <a href="#stratejiler">Stratejiler</a> •
 <a href="#dürüst-backtesting--edge-durumu">Backtesting</a> •
 <a href="#katkıda-bulunma">Katkıda Bulunma</a>
</p>

---

## İçindekiler

- [Özellikler](#özellikler)
- [Mimari](#mimari)
- [Proje Yapısı](#proje-yapısı)
- [Kurulum](#kurulum)
- [Konfigürasyon](#konfigürasyon)
- [Kullanım](#kullanım)
- [Stratejiler](#stratejiler)
- [Makine Öğrenmesi](#makine-öğrenmesi)
- [Risk Yönetimi](#risk-yönetimi)
- [Dashboard](#dashboard)
- [Dürüst Backtesting & Edge Durumu](#dürüst-backtesting--edge-durumu)
- [API Referansı](#api-referansı)
- [Katkıda Bulunma](#katkıda-bulunma)
- [Lisans](#lisans)
- [Sorumluluk Reddi / Disclaimer](#sorumluluk-reddi)

---

## Özellikler

### Yapay Zeka & Makine Öğrenmesi
- **LSTM Derin Öğrenme Modeli** — Küçük LSTM ağı (hidden 48, 1 katman) ile fiyat yönü tahmini (UP / DOWN / SIDEWAYS)
- **Durağan (stationary) özellikler** — Ham fiyat seviyeleri yerine getiri/oran-bazlı 15 özellik; lookahead-bias'sız scaler; sınıf ağırlıkları
- **Duygu Analizi & Haber Risk Kapısı** — Keyword-bazlı sentiment + Crypto Fear & Greed Index, ücretsiz/keyless haber kaynaklarıyla (RSS + Alpaca News) beslenir. Emir öncesi **muhafazakâr risk kapısı** olarak işler (kötü habere karşı işlem açmayı engeller). **Tamamen Claude/LLM'siz** — runtime'da token harcamaz. Varsayılan kapalı, opt-in (bkz. `.env`)

### Strateji Motoru (kanıt-temelli)
- **Trend Breakout** (4h) — Donchian kopuşu + coin'in günlük trend filtresi + ATR iz süren stop, BTC rejim kapısıyla. **Tek aktif strateji (paper).** 2020–2026 walk-forward OOS PF 1.73 (208 işlem), seçimde kullanılmayan BTC/ETH'de PF 1.80 — bkz. [Dürüst Backtesting](#dürüst-backtesting--edge-durumu)
- **VWAP Reversion / Mean Reversion** (15m) — **KAPALI**: 6+ yıllık, ücret+kayma dahil, long-only testte her yıl zarar (PF 0.66 / 0.64)
- **ML Strategy** (15m) — **KAPALI**: diskteki modeller bayat, long-only hiç doğrulanmadı
- **Breakout** (1h, hacim onaylı eski sürüm) — **KAPALI** (PF<1)
- **Scalping & Momentum** — Uygulanmış ama **varsayılan olarak KAPALI** (dürüst backtestlerde komisyon sonrası para kaybediyorlardı — bkz. [Dürüst Backtesting](#dürüst-backtesting--edge-durumu))
- **Ensemble** — Ağırlıklı oylama altyapısı (opsiyonel)
- **Strateji Doğrulama** — `backtest/edge_lab.py` (parametre ızgarası, walk-forward, 2× maliyet stresi) ve `backtest/validate_trend.py` (evren dışı coin, portföy sınırı, residual-edge girdisi)

### Dürüst Backtesting Altyapısı
- **Leak-free walk-forward** — Model her fold'da geçmişte eğitilip yalnızca görülmemiş gelecekte test edilir
- **Gerçekçi maliyet** — Komisyon + slippage her işlemde; **buy & hold kıyaslaması**
- **Timeframe-bilinçli metrikler** — Doğru yıllıklaştırılmış Sharpe/Sortino, max drawdown, profit factor
- **Paper performans takibi** — Trade/equity SQLite'a yazılır; `paper_report.py` ile dürüst rapor

### Çok Katmanlı Risk Yönetimi
- **Circuit Breaker** — 4 durumlu (NORMAL → CAUTIOUS → HALTED → EMERGENCY) otomatik koruma sistemi
- **Position Sizing** — Kelly Criterion bazlı optimal pozisyon boyutlandırma
- **Risk Manager** — Günlük kayıp limiti, max drawdown, portföy maruziyeti + korelasyon alt-limitleri
- **Trailing Stop** — Dinamik stop-loss güncelleme mekanizması
- **Borsa-tarafı koruyucu stop** — Canlı modda giriş sonrası borsaya gerçek bir stop-loss emri bırakılır; bot çökse/bağlantı kopsa bile pozisyonu korur. Borsa emri kabul etmezse bildirim gider ve bot her dakika yeniden dener; o süre boyunca pozisyonu yalnız çalışan bot korur

### Çoklu Borsa Desteği
- **Binance** — Kripto para çiftleri (SOL, AVAX, XRP, ADA, DOGE — `CRYPTO_SYMBOLS` ile yapılandırılabilir)
- **Alpaca Markets** — ABD hisse senetleri (AAPL, MSFT, TSLA, NVDA, AMD, META) + fractional shares. **Hisse veri feed'i artık canlı** (IEX feed, ücretsiz plan) — piyasa-saatleri kontrolüyle yalnızca borsa açıkken işler
- **Paper & Live Mode** — Paper mod emir göndermez, gerçek piyasa fiyatlarıyla sanal hesap tutar. Live mod Binance testnet'ine veya gerçek hesaba emir gönderir
- **TLS araya girme uyumu** — `truststore` ile OS sertifika mağazası kullanılır (kurumsal proxy/AV SSL inspection olan ağlarda HTTPS'i, doğrulamayı kapatmadan çözer)

### Gerçek Zamanlı Dashboard
- **WebSocket** ile canlı veri akışı
- **TradingView Charts** — Interaktif mum grafikleri
- **Pozisyon & İşlem Takibi** — Açık pozisyonlar, trade geçmişi, sinyal monitörü
- **Bot Kontrolleri** — Start / Stop / Close all / Clear emergency butonları
- **Performans İstatistikleri** — Win rate, Sharpe ratio, equity curve

### Bildirim Sistemi
- **E-posta Bildirimleri** — SMTP üzerinden; engine'e bağlı: pozisyon açılış/kapanış, acil durdurma (circuit breaker) ve günlük P&L özeti
- **WebSocket Push** — Dashboard üzerinden anlık bildirimler (toast)

---

## Mimari

```
┌──────────────────────────────────────────────────────────┐
│                      main.py (Entry Point)                │
│                    CLI args + config loader                │
└────────────────────────┬─────────────────────────────────┘
                         │
              ┌──────────▼──────────┐
              │    BotEngine        │
              │  (Orkestratör)      │
              └──┬───┬───┬───┬─────┘
                 │   │   │   │
    ┌────────────┘   │   │   └─────────────┐
    ▼                ▼   ▼                 ▼
┌────────┐   ┌──────────────┐   ┌──────────────┐
│Strategy│   │ Risk Manager │   │  Executors   │
│Ensemble│   │ + Circuit    │   │ Binance /    │
│        │   │   Breaker    │   │ Alpaca       │
└───┬────┘   └──────────────┘   └──────────────┘
    │
    ├── Trend Breakout (4h)       [aktif, rejim kapılı]
    ├── VWAP Reversion (15m)      [kapali]
    ├── Mean Reversion (15m)      [kapali]
    ├── ML Strategy (15m, LSTM)   [kapali]
    ├── Breakout (1h)             [kapali]
    ├── Scalping (1m)             [kapali]
    └── Momentum (1h)             [kapali]

┌───────────────────────────────────────────┐
│           Dashboard (FastAPI)              │
│  REST API + WebSocket + Jinja2 Templates   │
└───────────────────────────────────────────┘
```

---

## Proje Yapısı

```
AI-Trade-Bot/
│
├── main.py                     # Ana giriş noktası (CLI) — paper/live engine + dashboard
├── run_bot.py                  # Geriye uyumluluk: main.py'ye yönlendirir (tek giriş noktası)
├── train_model.py              # ML model eğitim scripti (coin başına, 15m, küçük model)
├── paper_report.py             # Paper/live performans raporu (DB'den, dürüst metrikler)
├── requirements.txt            # Python bağımlılıkları
│
├── config/                     # Konfigürasyon
│   ├── __init__.py
│   ├── settings.py             # Merkezi ayarlar (dataclass + .env)
│   ├── .env.example            # Ortam değişkenleri şablonu
│   └── .env                    # Gerçek anahtarlar (git'e dahil DEĞİL)
│
├── src/                        # Ana kaynak kodu
│   ├── __init__.py
│   ├── net.py                  # Güvenli TLS yardımcıları (OS sertifika mağazası / truststore)
│   │
│   ├── bot/                    # Bot motoru
│   │   └── engine.py           # Ana orkestratör (trading loop + zamanlama)
│   │
│   ├── data/                   # Veri toplama & depolama
│   │   ├── collector.py        # OHLCV veri toplayıcı (Binance + Alpaca/IEX)
│   │   ├── news_feed.py        # Haber başlıkları (keyless RSS + Alpaca News)
│   │   ├── storage.py          # SQLite async depolama (SQLAlchemy)
│   │
│   ├── indicators/             # Teknik göstergeler
│   │   └── technical.py        # RSI, MACD, Bollinger, EMA, ATR, vb.
│   │
│   ├── strategy/               # Trading stratejileri
│   │   ├── base.py             # Abstract base class + Signal/Position
│   │   ├── trend_breakout.py   # Donchian + coin trendi + ATR iz süren stop (4h) — AKTİF
│   │   ├── vwap_reversion.py   # VWAP ortalamaya dönüş (15m) — KAPALI (kaybettiriyor)
│   │   ├── mean_reversion.py   # Z-score ortalamaya dönüş (15m) — KAPALI (kaybettiriyor)
│   │   ├── ml_strategy.py      # LSTM bazlı ML stratejisi (15m) — KAPALI (doğrulanmadı)
│   │   ├── breakout.py         # Donchian kopuş (1h) — varsayılan KAPALI (edge yok)
│   │   ├── scalping.py         # Scalping (1m) — varsayılan KAPALI (kârsız)
│   │   ├── momentum.py         # Trend takip (1h) — varsayılan KAPALI (kârsız)
│   │   └── ensemble.py         # Ağırlıklı oylama ensemble (opsiyonel)
│   │
│   ├── ml/                     # Makine öğrenmesi modülleri
│   │   ├── lstm_model.py       # LSTM model + predictor wrapper
│   │   ├── predictor.py        # Tahmin pipeline
│   │   ├── trainer.py          # Model eğitim yöneticisi
│   │   └── sentiment.py        # Duygu analizi (keyword + Fear&Greed)
│   │
│   ├── risk/                   # Risk yönetimi
│   │   ├── manager.py          # Risk kontrol merkezi
│   │   ├── circuit_breaker.py  # Circuit breaker (4 durum)
│   │   ├── sentiment_gate.py   # Haber/sentiment risk kapısı (Claude'suz, opt-in)
│   │   └── regime_gate.py      # BTC piyasa rejimi kapısı (trend_breakout'un parçası)
│   │
│   └── execution/              # Emir yürütme
│       ├── order_manager.py    # Emir yönetim sistemi
│       ├── binance_exec.py     # Binance executor (CCXT)
│       └── alpaca_exec.py      # Alpaca executor
│
├── dashboard/                  # Web dashboard
│   ├── __init__.py
│   ├── app.py                  # FastAPI uygulaması + REST API + WebSocket
│   ├── notifications.py        # E-posta & push bildirim sistemi
│   ├── templates/
│   │   └── index.html          # Ana dashboard HTML (TradingView Charts)
│   └── static/                 # CSS, JS, assets
│
├── backtest/                   # Backtesting & değerlendirme
│   ├── __init__.py
│   ├── metrics.py              # Timeframe-bilinçli risk metrikleri + buy&hold
│   ├── fetch_history.py        # Binance'ten çok yıllık mum verisi (önbellekli)
│   ├── edge_lab.py             # Canlı motorla aynı kurallarda hızlı strateji laboratuvarı
│   ├── validate_trend.py       # trend_breakout stres testleri (walk-forward, portföy, alfa)
│   ├── walkforward_ml.py       # Dürüst leak-free walk-forward ML backtest (--all)
│   └── results/                # Sonuç dosyaları (git'e dahil DEĞİL)
│
├── models/                     # Eğitilmiş ML modelleri (train_model.py üretir)
│   └── <COIN>_<TF>/            # ör. DOGE_USDT_15m/ (ağırlıklar git'e dahil DEĞİL)
│
├── data/                       # Veritabanı
│   ├── tradebot.db             # SQLite — işlemler, equity, açık pozisyonlar (git'e dahil DEĞİL)
│   └── klines/                 # backtest.fetch_history önbelleği (git'e dahil DEĞİL)
│
├── logs/                       # Log dosyaları (git'e dahil DEĞİL)
│
├── smoke_live.py               # Canlı veriyle bağlantı + strateji kontrolü (emir yok)
│                               # Testler (hepsi ağsız):
├── test_trend_breakout.py      # Strateji = laboratuvar eşlik testi
├── test_paper_accounting.py    # Paper muhasebe, rejim kapısı, motor testleri
├── test_live_orders.py         # Canlı emir güvenliği: çift emir, başarısız kapanış, komisyon
├── test_live_stops.py          # Borsadaki stop emirleri: takip, yeniden koyma, sahipsiz emir
├── test_live_balance.py        # Canlı bakiye ölçümü: alım zarar sayılmaz
├── test_position_modes.py      # Paper ve canlı pozisyonlar karışmaz
├── test_emergency.py           # Acil durdurma ve acil durumun kaldırılması
├── test_trade_log.py           # Yeniden başlatınca korunan limitler, günlük özet, rapor
├── test_missed_data.py         # Veri hatasında yeniden deneme, fiyat kaynağı
├── test_circuit_breaker_feed.py # Devre kesicinin piyasa verisiyle beslenmesi
├── test_dashboard_auth.py      # Panelin token ve origin kontrolü
├── test_shutdown.py            # Ctrl+C programı kapatır
├── test_ml_target.py           # ML modelinin öğrendiği hareket = tahmin ettiği hareket
└── test_enhancements.py        # Haber/duygu kapısı ve eski strateji testleri
```

---

## Kurulum

### Gereksinimler

| Araç | Versiyon | Zorunlu mu? | İndirme |
|------|---------|:-----------:|--------|
| **Python** | 3.12+ (önerilen 3.13) | Evet | [python.org](https://www.python.org/downloads/) |
| **pip** | Son sürüm | Evet | Python ile birlikte gelir |
| **Git** | 2.40+ | Evet | [git-scm.com](https://git-scm.com/download/win) |
| **NVIDIA CUDA** | 11.8+ | Opsiyonel | [developer.nvidia.com](https://developer.nvidia.com/cuda-downloads) |

### 1. Repoyu Klonlayın

```bash
git clone https://github.com/dogaucuncu/ai-trade-bot.git
cd ai-trade-bot
```

### 2. Sanal Ortam Oluşturun

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Bağımlılıkları Yükleyin

```bash
pip install -r requirements.txt
```

> **PyTorch GPU Desteği (Opsiyonel):**
> Eğer NVIDIA GPU'nuz varsa, LSTM model eğitimi çok daha hızlı olur.
> [pytorch.org](https://pytorch.org/get-started/locally/) adresinden CUDA sürümünüze uygun komutu kullanın.
> ```bash
> # Örnek: CUDA 11.8 için
> pip install torch --index-url https://download.pytorch.org/whl/cu118
> ```
> GPU yoksa PyTorch otomatik olarak CPU modunda çalışır.

### 4. Ortam Değişkenlerini Ayarlayın

```bash
# .env.example dosyasını kopyalayın
cp config/.env.example config/.env

# Editörünüzle açıp API anahtarlarınızı girin
notepad config/.env    # Windows
nano config/.env       # Linux/macOS
```

---

## Konfigürasyon

Tüm ayarlar `config/.env` dosyasından yüklenir. Önemli parametreler:

### Genel Ayarlar

| Parametre | Varsayılan | Açıklama |
|-----------|-----------|----------|
| `TRADING_MODE` | `paper` | `paper` (simülasyon) veya `live` (gerçek) |
| `CONFIRM_LIVE_TRADING` | `false` | **Gerçek-para güvenlik kilidi.** `live` + `BINANCE_TESTNET=false` iken `true` olmadan bot başlamayı reddeder (kazara canlıya geçişi engeller) |
| `INITIAL_CAPITAL` | `1000.0` | Başlangıç sermayesi (USD). En az ~120 $: %30 maruziyet / 7 coin, 5 $ asgari emrin üstünde kalmalı |
| `CRYPTO_SYMBOLS` | `BTC/USDT,ETH/USDT,SOL/USDT,AVAX/USDT,XRP/USDT,ADA/USDT,DOGE/USDT` | İşlenecek coinler (virgülle) |
| `FEE_RATE` / `SLIPPAGE_RATE` | `0.001` / `0.0005` | Paper dolumlarda ve raporlarda kullanılan ücret ve kayma (işlem başına) |
| `LONG_ONLY` | `true` | Spot hesap: SELL yalnız açık alımı kapatır |
| `REENTRY_COOLDOWN_MIN` | `30` | Kapanıştan sonra aynı coine yeniden giriş için bekleme (dk) |
| `MIN_TRADE_CRYPTO` | `5.0` | Asgari emir büyüklüğü (USD) |
| `REGIME_GATE` | `enforce` | `off` / `observe` / `enforce` — BTC 200 günlük ortalamanın altındayken yeni alım yok |
| `STOCKS_ENABLED` | `false` | Alpaca hisse tarafı (kod duruyor, varsayılan kapalı) |
| `LOG_LEVEL` | `INFO` | Log seviyesi (DEBUG/INFO/WARNING/ERROR) |
| `DASHBOARD_HOST` | `127.0.0.1` | Dashboard host — localhost'ta bırakın (auth olmadan `0.0.0.0` yapmayın) |
| `DASHBOARD_PORT` | `8000` | Dashboard port numarası |
| `DASHBOARD_TOKEN` | _(boş)_ | Kontrol uçları (start/stop/emergency-stop) için token. Boşsa her çalıştırmada rastgele üretilir; sabit token için doldurun |

> **Coin seçimi:** Varsayılan 7 likit coin (BTC ve ETH dahil); trend sistemi bu evrende doğrulandı. Değiştirmek için tek satır: `CRYPTO_SYMBOLS=BTC/USDT,ETH/USDT,SOL/USDT`

### API Anahtarları (Zorunlu)

#### Binance API Key Alma

| Parametre | Açıklama |
|-----------|----------|
| `BINANCE_API_KEY` | Binance API anahtarı |
| `BINANCE_SECRET_KEY` | Binance gizli anahtar |
| `BINANCE_TESTNET` | Yalnız `live` modda geçerli: `true` = testnet (önerilen), `false` = gerçek hesap |

**Adımlar:**
1. [binance.com](https://www.binance.com/en/register) adresinden hesap oluşturun
2. Kimlik doğrulaması (KYC) yapın
3. **Testnet için (önerilen):** [testnet.binance.vision](https://testnet.binance.vision/) → GitHub ile giriş → API key oluşturun
4. **Gerçek hesap için:** Binance → Hesap → API Yönetimi → API Oluştur
5. API izinlerinde sadece **"Spot Trading"** ve **"Read"** izinlerini açın
6. **"Withdrawal"** iznini asla açmayın!

> **Testnet'in sınırı:** Testnet açıkken emirler de fiyatlar da testnet'ten gelir; oradaki
> fiyatlar gerçek piyasadan farklıdır. Binance testnet'i yaklaşık ayda bir sıfırlar. Strateji
> 50 ve 200 günlük ortalamaya baktığı için geçmiş mum yetmezse bot orada alım yapmaz. Testnet
> emirlerin çalıştığını denemek içindir; stratejiyi paper modda ölçün.

#### Alpaca API Key Alma

| Parametre | Açıklama |
|-----------|----------|
| `ALPACA_API_KEY` | Alpaca API anahtarı |
| `ALPACA_SECRET_KEY` | Alpaca gizli anahtar |
| `ALPACA_PAPER` | `true` = paper trading (önerilen), `false` = gerçek |

**Adımlar:**
1. [alpaca.markets](https://alpaca.markets/docs/trading/getting_started/) adresinden ücretsiz hesap oluşturun
2. Dashboard'a giriş yapın → Sol menüde **"Paper Trading"** seçin
3. **API Keys** bölümünden **"Generate New Key"** tıklayın
4. `API Key ID` ve `Secret Key` değerlerini kopyalayın
5. Secret key sadece bir kez gösterilir, kaydetmeyi unutmayın!

> **Not:** Alpaca yalnızca ABD hisse senetlerini destekler. ABD dışından kullanım için bazı kısıtlamalar olabilir.

### SMTP E-posta Bildirimleri (Opsiyonel)

| Parametre | Varsayılan | Açıklama |
|-----------|-----------|----------|
| `SMTP_HOST` | `smtp.gmail.com` | SMTP sunucu adresi |
| `SMTP_PORT` | `587` | SMTP port (TLS) |
| `SMTP_USERNAME` | — | E-posta adresiniz |
| `SMTP_PASSWORD` | — | Uygulama şifresi (Gmail App Password) |
| `SMTP_FROM` | — | Gönderici e-posta adresi |
| `SMTP_TO` | — | Alıcı e-posta adresi |

**Gmail Uygulama Şifresi Alma:**
1. [myaccount.google.com](https://myaccount.google.com/) → Güvenlik
2. **"2 Adımlı Doğrulama"** aktif olmalı
3. Güvenlik → **"Uygulama Şifreleri"** → Uygulama seçin: "Posta" → Cihaz: "Diğer" → "AI Trade Bot" yazın
4. Oluşturulan 16 haneli şifreyi `SMTP_PASSWORD` olarak girin
5. Normal Gmail şifrenizi değil, uygulama şifresini kullanın!

### Sentiment / Haber Risk Kapısı (Opsiyonel, Claude'suz)

Emir öncesi muhafazakâr bir haber/sentiment filtresi. Yalnızca **kötü habere
karşı işlem açmayı engeller**; işlem başlatmaz ve **hiçbir LLM/Claude çağrısı
yapmaz** (keyword + Fear&Greed + ücretsiz RSS/Alpaca News). Önce gözlem modunda
(`GATE=false`) loglardan skorları izleyin, güvendikten sonra `GATE=true` yapın.

| Parametre | Varsayılan | Açıklama |
|-----------|-----------|----------|
| `SENTIMENT_ENABLED` | `false` | Kapı için ana anahtar |
| `SENTIMENT_GATE` | `false` | `true` = veto uygula; `false` = sadece gözlemle/logla |
| `SENTIMENT_THRESHOLD` | `0.5` | "Güçlü" sayılan \|skor\| eşiği |
| `SENTIMENT_CACHE_TTL` | `1800` | Sembol başına skor önbelleği (saniye) |
| `CRYPTOPANIC_TOKEN` | — | Opsiyonel ücretsiz CryptoPanic token'ı (yoksa RSS kullanılır) |

### Risk Parametreleri (Hardcoded — `config/settings.py`)

| Parametre | Değer | Açıklama |
|-----------|-------|----------|
| `max_risk_per_trade` | %2 | Trade başına max risk (1.000 $ sermayede 20 $) |
| `daily_loss_limit` | %3 | Günlük max kayıp |
| `max_open_positions` | 7 | Eş zamanlı max pozisyon (coin başına 1) |
| `max_drawdown` | %15 | Maksimum drawdown (Emergency trigger) |
| `max_portfolio_exposure` | %30 | Piyasaya max maruziyet |

---

## Kullanım

### Botu Başlatma

```bash
# Paper mode (varsayılan) — gerçek para riski yok
python main.py

# Verbose logging ile
python main.py -v

# Dashboard hazır olunca tarayıcıda açılsın (start.bat böyle başlatır)
python main.py --open

# Live mode (gerçek para!)
python main.py --mode live
```

> **Gerçek-para kilidi:** `live` modu gerçek Binance hesabına (`BINANCE_TESTNET=false`)
> bağlanacaksa, `config/.env` içinde `CONFIRM_LIVE_TRADING=true` ayarlı olmadıkça
> bot başlamayı reddeder. Bu, kazara canlıya geçişe karşı bilinçli bir güvenlik
> kilididir. Paper modda veya testnet'te bu ayara gerek yoktur.

Canlı modda emir güvenliği (`test_live_orders.py` ve `test_live_stops.py` denetler):

- **Çift emir gitmez:** Borsadan yanıt gelmezse emir yeniden gönderilmez, önce kendi
  kimliğiyle sorulur; ancak borsa "yok" derse tekrar gönderilir.
- **Kapanmayan pozisyon kapandı sayılmaz:** Satış onaylanmazsa pozisyon açık kalır,
  stop geri konur, bir kez bildirim gider ve bot her dakika yeniden dener.
- **Borsadaki stop emirleri her dakika sorulur.** Bot kapalıyken çalışmış olsa bile kapanış
  gerçek fiyatıyla kaydedilir, ikinci satış yapılmaz. Kaybolan stop yeniden konur.
- **Sahipsiz emir kalmaz:** Bot açılışta kendi koyduğu ama kaydında olmayan emirleri iptal
  edip bildirir. Elle verdiğiniz emirlere dokunmaz.
- **Alım zarar sayılmaz** (`test_live_balance.py`): Bakiye, hesaptaki USDT ile açık
  pozisyonların maliyetinin toplamıdır; %15 düşüş sınırı buna göre ölçülür.
- `INITIAL_CAPITAL` hesaptaki tutara eşit olmalı: hesapta bunun %85'inden azı varsa bot
  bunu düşüş sayar, `EMERGENCY` durumunda kalır ve işlem açmaz.
- Bot bir emrin akıbetini öğrenemezse bunu bildirir; o durumda borsa hesabını elle
  kontrol edin.

### Paper Performansını Görme

```bash
# Çalışan/biten paper oturumunun dürüst performans raporu (DB'den)
python paper_report.py
```

### Dürüst Backtesting & Değerlendirme

```bash
# Leak-free walk-forward ML backtest (tek coin)
python -m backtest.walkforward_ml --symbol DOGE/USDT --tf 15m

# Tüm coinlerde ML edge taraması + karşılaştırma tablosu
python -m backtest.walkforward_ml --all --tf 15m --candles 12000 --train 6000 --test 2000

# Kural-bazlı stratejiler: veri indir, laboratuvarı çalıştır, trend sistemini sına
python -m backtest.fetch_history
python -m backtest.edge_lab
python -m backtest.validate_trend
```

### ML Modelini Eğitme

```bash
# Tüm config coinleri (15m, ~20k bar, küçük model)
python train_model.py

# Tek coin (ör. DOGE-ML'i aktive etmek için)
python train_model.py --symbol DOGE/USDT --tf 15m
```

> **Önemli:** Eğitim doğruluğu (val_acc) **kâr kanıtı DEĞİLDİR.** Bir modele güvenmeden önce mutlaka `walkforward_ml` ile out-of-sample edge testinden geçirin.

### Dashboard'a Erişim

Bot çalışırken tarayıcınızda:
```
http://127.0.0.1:8000
```

---

## Stratejiler

> Stratejiler **dürüst out-of-sample backtestten geçirildi** ve canlı motorda yalnızca
> edge gösterenler aktif. Sonuçlar için [Dürüst Backtesting](#dürüst-backtesting--edge-durumu).

### Trend Breakout (4h) — AKTİF (paper)
- **Giriş:** Kapanmış 4h mum, önceki 55 mumun en yükseğinin üstünde kapanır **ve** coin'in bir önceki günlük kapanışı 50 günlük ortalamasının üstündedir. BTC'nin son günlük kapanışı 200 günlük ortalamasının altındaysa rejim kapısı (`REGIME_GATE=enforce`) yeni alımı engeller.
- **Çıkış:** Başlangıç stopu 3×ATR, her 4h mumda 3,5×ATR iz süren stop (yalnız yukarı), kapanış 20 mumun en düşüğünün altına inerse çıkış. Sabit kâr hedefi yok.
- **Evren ve boyut:** BTC, ETH, SOL, AVAX, XRP, ADA, DOGE; coin başına en fazla 1 pozisyon, toplam maruziyet %30 (7 × ~%4,3). 7 coinli portföy (`validate_trend`, 5. adım): walk-forward OOS PF 1.75, en derin düşüş %8.5; sabit canlı ayarlarla yılda ~60 işlem. **Sonuç ölçüm penceresine duyarlı:** pencereler 7 ay önce başlatılınca PF 1.57, en derin düşüş %8.8 ve 2026 zararda.
- **Durum:** Walk-forward OOS PF 1.73, 2023–2026 her yıl pozitif; 96 parametre kombinasyonunun %100'ünde PF>1; BTC/ETH (seçimde kullanılmadı) PF 1.80. `residual-edge-analyzer`: BTC ile düşük ilişki (R² 0.10) ama alfa henüz istatistiksel olarak anlamlı değil → kanıt paper ileri testinde aranıyor. Ayı rejiminde nakitte bekler.

### VWAP Reversion / Mean Reversion (15m) — KAPALI
- 2020–2026, long-only, %0.1 ücret + %0.05 kayma: VWAP PF 0.66, Mean Reversion PF 0.64; **7 yılın hiçbirinde kârlı değil**. Trend/rejim filtreli, ATR stoplu 108 varyantın hiçbiri PF>1 değil. Eski "PF>1" ölçümleri kısa pencere + açığa satış + kaymasız hesaptan geliyordu.

### ML Strategy (15m) — KAPALI
- Diskteki modeller güncel özellik setiyle ve eğitim hedefiyle uyumsuz (bayat) ve long-only/ücretli testte hiç doğrulanmadı. Açmadan önce yeniden eğitin: `python train_model.py`

### Breakout (1h) — varsayılan KAPALI
- Donchian kanal kopuşu + hacim onayı, ATR-tabanlı stop. **Tüm coinlerde PF<1 (0.73–0.91)** → edge yok.

### Scalping (1m) — varsayılan KAPALI
- RSI + Bollinger + hacim. **Tüm coinlerde PF 0.2–0.4** → %0.4 hedef, %0.2 komisyonu kaldıramıyor. Yapısal olarak kârsız.

### Momentum (1h) — varsayılan KAPALI
- MACD + EMA crossover. **Tüm coinlerde PF 0.45–0.88** → komisyon sonrası kaybediyor.

> Stratejileri `src/bot/engine.py` içindeki `enabled_strategies` ile aç/kapat.
> Yeni bir stratejiyi açmadan önce: `python -m backtest.fetch_history` → `python -m backtest.edge_lab` → `python -m backtest.validate_trend` (çok yıllı, ücretli, walk-forward, portföy sınırlı).

---

## Makine Öğrenmesi

### LSTM Modeli

| Özellik | Değer |
|---------|-------|
| Mimari | 1 katmanlı LSTM + FC head (küçük model — overfit önleme) |
| Hidden Size | 48 |
| Dropout | 0.2 |
| Giriş Özellikleri | 15 **durağan** (getiri/oran-bazlı) |
| Çıkış | 3 sınıf (UP / DOWN / SIDEWAYS) |
| Lookback | 60 bar |
| Eğitim verisi | 15m, ~20k bar (~7 ay) — coin başına |

**Neden küçük model?** ~200k parametreli büyük model (eski hidden=128/2-katman) bu veri ölçeğinde ezberler (overfit). Küçük model + bol veri daha sağlıklı.

### Giriş Özellikleri (durağan)
Ham fiyat seviyeleri (trend halinde scaler aralığını taşar → modeli kör eder) yerine
getiri ve oran-bazlı özellikler kullanılır:
```
Getiriler        : log_ret_1, log_ret_3
Mum geometrisi   : hl_range, co_ret, upper_wick, lower_wick
RSI (bounded)    : rsi_norm
MACD (norm.)     : macd_norm, macd_hist_norm
Bollinger        : bb_pband, bb_bandwidth
EMA oranları     : close_ema9_ratio, ema9_ema21_ratio
Volatilite       : atr_pct
Hacim            : volume_ratio
```

### ML Doğruluk İlkeleri
- **Lookahead-bias yok** — scaler yalnızca eğitim bölümüne fit edilir
- **Sınıf ağırlıkları** — SIDEWAYS baskınlığına karşı ters-frekans ağırlıkları
- **Leak-free walk-forward** — gerçek out-of-sample değerlendirme (`backtest/walkforward_ml.py`)

### Sentiment Analizi
- **Keyword-based** — 25 pozitif + 28 negatif borsa terimlerini tarar (LLM yok)
- **Fear & Greed Index** — alternative.me API'den otomatik çekim
- **Kombine skor** — Başlıklar %60 + FGI %40 ağırlıklı harmanlama
- **Haber kaynağı** — `src/data/news_feed.py`: ücretsiz/keyless RSS (kripto) + Alpaca News (hisse)
- **Risk kapısı** — `src/risk/sentiment_gate.py` ile emir öncesi muhafazakâr veto (opt-in; bkz. [Sentiment config](#sentiment--haber-risk-kapısı-opsiyonel-claudesuz))

---

## Risk Yönetimi

### Circuit Breaker Durumları

```
NORMAL ──→ CAUTIOUS ──→ HALTED ──→ EMERGENCY
  ↑           │            │           │
  └───────────┴────────────┴───────────┘
                  (reset)
```

| Durum | Tetikleyici | Eylem |
|-------|------------|-------|
| `NORMAL` | — | Tüm işlemler aktif |
| `CAUTIOUS` | Flash crash (herhangi bir coin'de >%5 / 1dk), stale data (son 1dk mumu kapanalı >30s) | Yeni giriş duraklatılır |
| `HALTED` | Günlük kayıp limiti, API bağlantı kopması (fiyat akışı ya da canlı modda bakiye isteği yanıtsız) | Yeni giriş durdurulur |
| `EMERGENCY` | Max drawdown (%15) aşılması ya da paneldeki **Close all** | Tüm pozisyonlar kapatılır, yeni giriş yapılmaz |

`CAUTIOUS` ve `HALTED` yalnız yeni girişi durdurur: açık pozisyonların stop-loss,
take-profit ve strateji çıkışları her dakika izlenmeye devam eder. Durum her
dakika yeniden hesaplanır; tetikleyen koşul bitince girişler kendiliğinden açılır.

`EMERGENCY` kendiliğinden bitmez: bildirim bir kez gider, paneldeki **Clear emergency**
düğmesi kaldırır. Düşüş sınırı o andan sonra o günkü bakiyeden ölçülür. **Close all** bot
durdurulmuşken de satar ve satılamayan pozisyon kalırsa bunu söyler.

Günün zararı ve en yüksek bakiye açılışta veritabanından hesaplanır: botu yeniden başlatmak
günlük kayıp limitini ve %15 düşüş sınırını sıfırlamaz.

### Position Sizing (Kelly Criterion)
```python
# Optimal pozisyon boyutu hesaplama
kelly_fraction = win_rate - (1 - win_rate) / payoff_ratio
position_size = kelly_fraction * capital * kelly_multiplier
# Minimum $5, maksimum sermayenin %10'u ile sınırlı
```

---

## Dashboard

Dashboard `http://127.0.0.1:8000` adresinde çalışır ve şunları sunar:

- **Canlı Mum Grafikleri** — TradingView Lightweight Charts
- **Hesap Özeti** — Bakiye, P&L, sermaye dağılımı
- **Açık Pozisyonlar** — Gerçek zamanlı unrealized P&L
- **İşlem Geçmişi** — Tüm kapatılmış işlemler
- **Strateji Sinyalleri** — Son alınan sinyaller ve güven skorları
- **Performans Metrikleri** — Win rate, Sharpe ratio, profit factor
- **Bot Kontrolleri** — Start, Stop, Close all (acil durdurma), Clear emergency
- **WebSocket** — 2 saniyelik canlı güncelleme döngüsü

> **Güvenlik:** Dashboard yalnızca `127.0.0.1` üzerinde dinler. Durum değiştiren
> uçlar (start/stop/emergency-stop/clear-emergency) `DASHBOARD_TOKEN` ister; token sayfaya
> gömüldüğü için yerel arayüz çalışır, ancak başka sitelerden (CSRF) çağrılamaz.
> CORS kendi origin'iyle sınırlı, `TrustedHostMiddleware` ile yanlış Host
> başlıkları (DNS-rebinding) reddedilir ve WebSocket Origin kontrolü yapılır.

---

## Dürüst Backtesting & Edge Durumu

> Bu projenin en önemli kısmı: **dürüst, kendini kandırmayan ölçüm.** Eski backtestler
> üç ölümcül hata içeriyordu (in-sample test, lookahead-bias, komisyon churn'ü) ve
> sahte-parlak sonuçlar üretiyordu. Yeni altyapı bunları giderir.

### Komutlar

```bash
# Leak-free walk-forward ML backtest (tek coin / tüm coinler)
python -m backtest.walkforward_ml --symbol DOGE/USDT --tf 15m
python -m backtest.walkforward_ml --all --tf 15m --candles 12000 --train 6000 --test 2000

# Kural-bazlı stratejiler (çok yıllı, ücretli, walk-forward, portföy sınırlı)
python -m backtest.edge_lab
python -m backtest.validate_trend
```

### Özellikler
- **Leak-free walk-forward** — model geçmişte eğitilir, yalnızca görülmemiş gelecekte test edilir
- Gerçekçi komisyon (%0.1) + slippage (%0.05) her işlemde
- **Buy & hold kıyaslaması** — "excess vs hold" raporlanır
- Timeframe-bilinçli Sharpe/Sortino, max drawdown, profit factor (`backtest/metrics.py`)
- JSON sonuç dosyaları (`backtest/results/`)

### Ölçülen Edge Durumu (dürüst) — güncel: 2026-12-01

Araçlar: `backtest/edge_lab.py` (sinyal kapanmış mumda, giriş sonraki mumun açılışında, mum içi stop önce, %0.1 ücret + %0.05 kayma, long-only) ve `backtest/validate_trend.py` (walk-forward, evren dışı coin, portföy sınırı, `residual-edge-analyzer` girdisi). Veri: Binance 15m, 2020-01 → 2026-11.

| Strateji | İşlem | PF (1× maliyet) | PF (2× maliyet) | Pozitif yıl |
|---|---|---|---|---|
| mean_reversion (15m, eski kurallar) | 12 712 | 0.64 | 0.41 | 0/7 |
| vwap_reversion (15m, eski kurallar) | 20 390 | 0.66 | 0.41 | 0/7 |
| mean reversion v2 (108 varyant) | — | hiçbiri > 1 | — | — |
| **trend_breakout 4h — walk-forward OOS** | 208 | **1.73** | — | 4/4 |
| trend_breakout 4h — BTC+ETH (evren dışı) | 132 | 1.80 | — | 5/6 |
| trend_breakout 4h — 7 coin, walk-forward OOS | 315 | 1.75 | — | 4/4 |
| trend_breakout 4h — 7 coin, pencereler 7 ay önce | 279 | 1.57 | — | 3/4 |

> Aşağıdaki tablolar 2026-06 ölçümleridir; kısa pencere ve açığa satış içerdikleri için **geçersiz** sayılır, tarihçe olarak duruyor.

**ML (15m, out-of-sample, komisyon dahil):** 5 coinden yalnızca DOGE pozitif edge gösterdi.

| Coin | Net % | Buy&Hold % | PF | Sharpe | Durum |
|------|-------|-----------|-----|--------|-------|
| **DOGE** | +17.99 | −10.24 | 1.27 | 2.53 | Evet |
| AVAX | −7.43 | −27.51 | 0.92 | −0.74 | Hayir |
| SOL | −26.89 | −15.04 | 0.65 | −3.85 | Hayir |
| XRP | −29.85 | −14.24 | 0.64 | −4.73 | Hayir |
| ADA | −51.72 | −31.88 | 0.52 | −8.14 | Hayir |

**Kural-bazlı (PF = işlem başına edge, komisyon sonrası):** 15 kombinasyondan 2'si PF>1.

| Strateji | En iyi sonuç |
|----------|--------------|
| mean_reversion | **AVAX PF 1.24**, SOL PF 1.03 (diğerleri <1) |
| scalping | hepsinde 0.2–0.4 (kârsız) |
| momentum | hepsinde 0.45–0.88 (kârsız) |

> **Dürüst sonuç (2026-12):** Garantili kâr yok. Ölçülebilir kenarı olan tek sistem 4h trend
> kırılımı; yavaş ve rejime bağlı. (2026-06 notu: "en güçlü sinyaller mean-reversion @ AVAX/SOL
> ve DOGE-ML" idi — uzun veride çürüdü.) Büyük "excess vs hold" sayıları çoğunlukla
> stratejinin düşen piyasada **flat kalmasından** kaynaklanır (beceri değil). Gerçek kanıt =
> uzun süreli paper ileri-test. Test dönemi tek rejimdi (düşüş); farklı rejimde sonuçlar değişebilir.

---

## API Referansı

Dashboard REST API endpoints:

| Method | Endpoint | Açıklama |
|--------|----------|----------|
| `GET` | `/api/status` | Bot durumu (running, mode, uptime) |
| `GET` | `/api/account` | Hesap bilgileri (bakiye, P&L) |
| `GET` | `/api/positions` | Açık pozisyonlar listesi |
| `GET` | `/api/trades` | Son 50 işlem geçmişi |
| `GET` | `/api/signals` | Son 50 strateji sinyali |
| `GET` | `/api/performance` | Performans istatistikleri |
| `GET` | `/api/chart_data?symbol=DOGE/USDT&timeframe=1h` | OHLCV grafik verisi (symbol/timeframe yapılandırılmış evrenle sınırlı) |
| `POST` | `/api/bot/start` | Botu başlat — `X-Dashboard-Token` gerekir |
| `POST` | `/api/bot/stop` | Botu durdur — `X-Dashboard-Token` gerekir |
| `POST` | `/api/bot/emergency-stop` | Acil durdurma: tüm pozisyonları hemen kapatır; satılamayan kalırsa `success: false` — `X-Dashboard-Token` gerekir |
| `POST` | `/api/bot/clear-emergency` | Acil durumu kaldır — `X-Dashboard-Token` gerekir |
| `WS` | `/ws` | WebSocket canlı veri akışı (Origin kontrollü) |

> **Not:** `POST` kontrol uçları `DASHBOARD_TOKEN` ile korunur (`X-Dashboard-Token`
> başlığı). Yerel dashboard arayüzü token'ı otomatik gönderir.

---

## Testler

```bash
# Tüm birim testleri (ağsız, ~15 sn)
venv/Scripts/python.exe -m pytest -q

# Canlı veriyle bağlantı ve strateji kontrolü (emir göndermez)
venv/Scripts/python.exe smoke_live.py
```

---

## Katkıda Bulunma

Katkılarınızı memnuniyetle karşılıyoruz! Lütfen aşağıdaki adımları takip edin:

1. **Fork** yapın — Bu repoyu kendi GitHub hesabınıza fork'layın
2. **Branch** oluşturun — `git checkout -b feature/harika-ozellik`
3. **Commit** yapın — `git commit -m 'feat: harika özellik eklendi'`
4. **Push** edin — `git push origin feature/harika-ozellik`
5. **Pull Request** açın — Değişikliklerinizi açıklayan bir PR oluşturun

### Commit Mesaj Formatı

```
feat: yeni özellik eklendi
fix: hata düzeltildi
docs: dokümantasyon güncellendi
refactor: kod yeniden düzenlendi
test: test eklendi
chore: bakım görevi
```

---

## Lisans

Bu proje [MIT Lisansı](LICENSE) altında lisanslanmıştır.

---

## Sorumluluk Reddi

### 🇹🇷 Türkçe

> **Bu yazılım yalnızca eğitim ve araştırma amaçlıdır. Yatırım, finans, hukuk veya
> vergi tavsiyesi DEĞİLDİR ve bu şekilde yorumlanamaz.**
>
> **Garanti Verilmez (Hiçbir Şekilde).** Bu yazılım, açık veya zımni hiçbir garanti
> olmaksızın **"OLDUĞU GİBİ" (AS IS)** ve **"MEVCUT HALİYLE" (AS AVAILABLE)** sunulur.
> Geliştirici(ler); ticarete elverişlilik, belirli bir amaca uygunluk, ihlal etmeme,
> kesintisiz/hatasız/güvenli çalışma, verilerin doğruluğu ya da herhangi bir kâr,
> getiri veya kazanç dahil ancak bunlarla sınırlı olmamak üzere **hiçbir açık veya
> zımni garanti, taahhüt ya da beyanda bulunmaz.**
>
> **Hiçbir Yasal/Mali Sorumluluk Kabul Edilmez.** Geliştirici(ler) ve katkıda
> bulunanlar; bu yazılımın kullanımından, kullanılamamasından, hatalarından,
> kesintilerinden, alınan işlem kararlarından veya bunların sonuçlarından doğan
> **hiçbir doğrudan, dolaylı, arızi, özel, cezai veya sonuç niteliğindeki zarardan
> (kâr kaybı, sermaye kaybı, veri kaybı dahil) yürürlükteki yasaların izin verdiği
> azami ölçüde sorumlu tutulamaz.** Tüm risk ve sorumluluk tamamen kullanıcıya aittir.
>
> - **"Garantili getiri" diye bir şey yoktur.** Bu botun edge'i dürüstçe ölçüldü ve şu an
>   **marjinal/kanıtlanmamış** (bkz. [Edge Durumu](#ölçülen-edge-durumu-dürüst)). Hiçbir kâr vaadi yoktur.
> - **Geçmiş performans ve backtest sonuçları gelecekteki sonuçların göstergesi değildir.**
> - **Önce uzun süre paper modda çalıştırın.** Gerçek paraya ancak paper'da tutarlı,
>   pozitif risk-ayarlı performans gördükten sonra geçin.
> - Bu bot ile yapılan işlemler finansal kayıplara yol açabilir; kripto ve hisse
>   piyasaları yüksek risk içerir.
> - **Kaybetmeyi göze alamayacağınız parayı asla yatırmayın.**
> - Yatırım kararlarınızdan, tüm işlem, vergi ve yasal yükümlülüklerden ve bulunduğunuz
>   ülkenin mevzuatına uyumdan **yalnızca siz sorumlusunuz.**
> - Üçüncü taraf hizmetler (Binance, Alpaca vb.) bağımsızdır; bu proje onlarla bağlantılı
>   değildir ve onların hizmetlerinden/kesintilerinden sorumlu değildir. Onların kullanım
>   koşulları geçerlidir.
> - **Bu yazılımı kullanarak bu şartların tamamını kabul etmiş sayılırsınız.**

### 🇬🇧 English

> **This software is for educational and research purposes only. It is NOT investment,
> financial, legal, or tax advice and must not be construed as such.**
>
> **No Warranty (Whatsoever).** This software is provided **"AS IS"** and
> **"AS AVAILABLE"**, without warranty of any kind, express or implied. The author(s)
> make **no warranties, guarantees, or representations whatsoever**, including but not
> limited to the implied warranties of merchantability, fitness for a particular
> purpose, non-infringement, uninterrupted/error-free/secure operation, accuracy of
> data, or any profit, return, or gain.
>
> **No Legal or Financial Liability.** To the maximum extent permitted by applicable
> law, the author(s) and contributors **shall not be liable for any direct, indirect,
> incidental, special, punitive, or consequential damages** (including loss of profits,
> loss of capital, or loss of data) arising out of or in connection with the use of,
> or inability to use, this software, its errors or interruptions, any trading
> decisions made, or their outcomes. **All risk and responsibility rest solely with
> the user.**
>
> - **There is no such thing as a "guaranteed return".** This bot's edge has been
>   honestly measured and is currently **marginal/unproven** (see [Edge Status](#ölçülen-edge-durumu-dürüst)).
>   No profit is promised.
> - **Past performance and backtest results are not indicative of future results.**
> - **Run it in paper mode for a long time first.** Only move to real money after you
>   have seen consistent, positive risk-adjusted performance in paper trading.
> - Trading with this bot can lead to financial losses; crypto and equity markets are
>   high-risk.
> - **Never invest money you cannot afford to lose.**
> - **You alone are responsible** for your investment decisions, for all trading, tax,
>   and legal obligations, and for compliance with the laws of your jurisdiction.
> - Third-party services (Binance, Alpaca, etc.) are independent; this project is not
>   affiliated with them and is not responsible for their services or outages. Their
>   terms of use apply.
> - **By using this software, you accept these terms in full.**

---

<p align="center">
 Bu projeyi beğendiyseniz yıldız vermeyi unutmayın!
</p>
