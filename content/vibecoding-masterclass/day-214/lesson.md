# 🌟 程式導師日常：Day 214 - MLOps 企業級監控與可觀測性實戰

嗨！各位程式探險家們，恭喜大家一路堅持到了 Day 214！🎉 

回想當初我們從印出 `Hello World` 開始，現在你們已經準備好踏入 **MLOps（機器學習維運）** 的最高殿堂——**企業級監控與可觀測性（Observability）** 囉！

別被這個酷炫的名詞嚇到了。簡單來說，當我們把 AI 模型部署到雲端服務千萬別有「部署完就沒事了」的心態。模型上線後會遇到各種狀況：資料分佈飄移（Data Drift）、預測延遲增加、甚至是記憶體暴衝。這時，我們就需要建立一套「監控系統」，隨時掌握模型的健康狀況。

今天我們就用 Python 來寫一個極簡版的模型效能與延遲監控實戰！

---

### 🛠️ 實戰演練：為 AI 模型加上心跳監測

我們將使用 `prometheus_client` 這個熱門的監控工具库，來記錄模型的預測時間與請求次數。

如果你還沒安裝，可以在終端機輸入：
```bash
pip install prometheus_client
```

接下來是我們的核心程式碼：

```python
import time
import random
from prometheus_client import start_http_server, Summary, Counter

# 1. 定義監控指標 (Metrics)
# 建立一個計數器，用來計算總預測請求次數
PREDICTION_REQUESTS = Counter(
    'model_prediction_total', 
    'Total number of model predictions'
)

# 建立一個計量器，用來測量模型預測的執行時間 (秒)
PREDICTION_LATENCY = Summary(
    'model_prediction_latency_seconds', 
    'Time spent processing prediction'
)

# 模擬我們的機器學習模型預測函數
@PREDICTION_LATENCY.time()  # 這個裝飾器會自動幫我們計算函數執行時間！
def predict_model(input_data):
    # 模擬模型運算需要一些時間
    time.sleep(random.uniform(0.1, 0.5))
    
    # 記錄請求次數 +1
    PREDICTION_REQUESTS.inc()
    
    # 模擬模型回傳結果
    return "Cat" if random.random() > 0.5 else "Dog"

if __name__ == '__main__':
    # 2. 啟動一個本地的監控伺服器，連接埠設為 8000
    start_http_server(8000)
    print("🚀 MLOps 監控服務已啟動！請造訪 http://localhost:8000 查看指標")

    # 3. 模擬源源不絕的線上流量
    while True:
        mock_data = [random.random() for _ in range(5)]
        result = predict_model(mock_data)
        print(f"收到預測請求，結果為: {result}")
        
        # 隨機暫停一下，模擬真實使用者的請求間隔
        time.sleep(random.uniform(0.5, 2.0))
```

---

### 💡 程式碼亮點解析

1. **`Counter`（計數器）**：就像是商店門口的計數器，只會一路往加。用來追蹤模型被呼叫了多少次，若突然歸零或暴增，通常就是出事了！
2. **`Summary`（摘要）與裝飾器 `@PREDICTION_LATENCY.time()`**：這是效能調校的好幫手。它會安靜地幫你量測每一次模型推論花了多少時間，這對確保系統符合 SLA（服務水準協議）至關重要。
3. **`start_http_server(8000)`**：這行程式碼會在背景開啟一個網頁端點。在企業中，像 Prometheus 或 Datadog 這樣的監控軟體，就會定時來這個網址「巡邏」，把數據抓走並畫成漂亮的儀表板。

---

### 導師給你的溫馨叮嚀 ☕

今天我們跨出了成為資深 MLOps 工程師的重要一步！可觀測性不僅僅是寫寫程式，更是一種「對自己寫的 AI 系統負責」的態度。

把上面的程式碼跑起來，打開瀏覽器看看 `http://localhost:8000`，看著數字不斷跳動，是不是很有成就感呢？

遇到不懂的地方不要慌張，在留言區發問，我們明天見囉！加油！