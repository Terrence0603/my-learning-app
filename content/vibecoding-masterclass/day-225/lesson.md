# Day 225: MLOps 綠色運算與永續 AI 碳足跡優化企業級實戰

哈囉！程式學習的夥伴們，恭喜大家一路堅持到了 Day 225！🚀

當我們每天都在追求模型準確率（Accuracy）、推論速度（Latency）的同時，你有沒有想過：**訓練和運行這些龐大的 AI 模型，消耗了多少地球資源、產生了多少碳排放呢？** 

近年來，「永續 AI（Sustainable AI）」與「綠色運算（Green Computing）」已經成為各大企業 MLOps 團隊的核心指標。今天，我們就要來實戰演練如何在程式碼中追蹤 AI 模型的碳足跡，並透過優化策略讓你的 AI 變得更環保！

---

### 🌍 什麼是 MLOps 碳足跡優化？

簡單來說，MLOps 綠色運算就是在 AI 生命週期中（資料處理、模型訓練、部署推論），盡可能降低能源消耗。我們將使用 Python 的開源工具 `CodeCarbon` 來測量訓練模型時所產生的碳排放量（$CO_2$ eq）。

### 💻 實戰演練：測量並追蹤你的 AI 碳足跡

首先，請確保安裝了 `codecarbon` 套件：
```bash
pip install codecarbon
```

接下來，我們寫一段簡單的機器學習訓練程式碼，並加入碳追蹤器：

```python
import time
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from codecarbon import EmissionsTracker

# 1. 初始化碳追蹤器
# project_name 可以自定義，它會自動記錄硬體（CPU/GPU）的耗電量
tracker = EmissionsTracker(project_name="green_ai_iris_training")

print("🌱 綠色運算任務開始：正在啟動碳足跡追蹤...")
tracker.start()

# 2. 載入資料並進行模型訓練
data = load_iris()
X, y = data.data, data.target

print("正在訓練隨機森林模型...")
model = RandomForestClassifier(n_estimators=1000, random_state=42)
model.fit(X, y)

# 模擬一點額外的運算時間
time.sleep(2)

# 3. 停止追蹤並輸出報告
emissions = tracker.stop()

print(f"✨ 訓練完成！本次任務共產生了 {emissions:.6f} kg 的 CO2 碳排放量。")
```

執行這段程式碼後，`CodeCarbon` 不僅會在終
端機印出詳細報告，還會在當下生成一個 `emissions.csv` 檔案，記錄每一次訓練的能耗數據，方便企業進行長期的永續指標（ESG）稽核！

---

### 🛠️ 企業級綠色 AI 優化心法

除了測量之外，身為 MLOps 工程師，我們還可以透過以下方式來優化碳足跡：
1. **模型量化（Quantization）：** 將 FP32 模型轉為 INT8，大幅降低推論時的硬體運算負擔。
2. **選擇綠能資料區（Green Regions）：** 將雲端訓練任務部署至使用水力、風力等再生能源佔比較高的機房（例如北歐地區）。
3. **動態資源調配：** 避免資源過度配置（Over-provisioning），不用時隨時關閉閒置的 GPU 實例。

---

### 💡 導師結語

寫程式不僅能改變世界，也能守護地球！學會了如何監控與優化 AI 碳足跡，你就不只是個會寫 Code 的工程師，更是具備企業視野的永續 AI 先驅。

別忘了動手跑跑看上面的程式碼，看看你的電腦跑一支小模型會釋放多少二氧化碳喔！我們明天見啦！👋