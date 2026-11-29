好的，程式導師來囉！今天我們要進入 MLOps 的深水區，但別擔心，我會用最輕鬆的方式帶你探索，讓你感覺像是在解鎖一個超酷的遊戲關卡！

---

## 【第 209 天：MLOps 模型再訓練與版本控制】

嘿，程式學習者！恭喜你走到第 209 天！這表示你已經累積了相當多的程式魔法。你可能已經學會了如何訓練模型、如何部署它。但你知道嗎？模型被部署出去後，它的故事才剛剛開始！

想像一下你買了一輛新車，你不會希望它永遠不用保養吧？同樣的，ML 模型也不是一勞永逸的。真實世界的數據總是在變化，所以你的模型也需要定期「保養」和「升級」！這就是我們今天要探討的兩大主題：**模型再訓練（Model Retraining）** 和 **版本控制（Version Control）**。

### 🚗 為什麼要「模型再訓練」？

你的模型在剛訓練好時表現可能很棒，但隨著時間推移，它的表現可能會下降。為什麼呢？

1.  **數據漂移 (Data Drift)：** 這是最常見的原因！現實世界的數據會隨時間變化。
    *   **概念漂移 (Concept Drift)：** 數據本身的關係改變了。例如，用戶的行為模式變了，或是市場趨勢變了。
    *   **特徵漂移 (Feature Drift)：** 輸入數據的統計特性（如平均值、分佈）變了。例如，你的電商網站上，某個商品的熱門度突然暴增，它的特徵值分佈就變了。
    當數據漂移發生時，模型就會「不合時宜」，預測效果自然就差了。

2.  **性能下降 (Performance Degradation)：** 即使沒有明顯的數據漂移，模型也可能因為新的數據出現而有提升空間，或是因為某些異常值而導致表現不穩定。

3.  **新數據的出現 (New Data Availability)：** 隨著時間累積，你會有更多新的、有價值的數據。利用這些新數據來訓練模型，可以讓模型學習到更多資訊，變得更聰明。

所以，「模型再訓練」就像是給你的模型做定期保養和升級，確保它永遠處於最佳狀態！

### 🚀 如何進行「模型再訓練」？

再訓練的過程其實跟你第一次訓練模型很像，只是這次你會使用「更新」的數據集。

1.  **收集新數據：** 這是第一步，獲取最新的數據。
2.  **數據預處理：** 對新數據進行清理、轉換，確保其格式符合模型要求。
3.  **模型訓練：** 使用新數據集（或新舊數據混合）重新訓練模型。你可以用新的數據從頭訓練（train from scratch），或者用舊模型作為起點進行微調（fine-tuning）。
4.  **模型評估：** 評估新模型的性能，確保它比舊模型更好，或者至少沒有變差。
5.  **部署新模型：** 如果新模型表現優異，就將其部署上線，替換舊模型。

在這個過程中，有一個環節至關重要，那就是「版本控制」！

### 📚 「版本控制」的重要性：不只程式碼，還有數據和模型！

你可能已經很熟悉 Git，用它來控制程式碼的版本。但在 MLOps 中，「版本控制」的範疇更大，它包括：

*   **程式碼版本：** 訓練腳本、預處理腳本、模型部署腳本等等。
*   **數據版本：** 用於訓練的數據集是哪一個版本？它在什麼時候被收集和處理的？
*   **模型版本：** 每個訓練出的模型都是一個「版本」。你需要知道哪個版本對應哪個數據集、哪個程式碼、以及它的性能指標。

**為什麼要版本控制？**

*   **可重現性 (Reproducibility)：** 當模型出錯時，你能準確地回溯到「是什麼數據 + 什麼程式碼 + 什麼配置」產生了這個問題模型。
*   **追蹤性 (Traceability)：** 你能清晰地看到模型的演進歷史，每個版本的效果如何，方便比較和分析。
*   **回溯 (Rollback)：** 如果新的模型表現不好，你可以迅速回滾到之前表現良好的版本。
*   **協作 (Collaboration)：** 團隊成員可以清楚地知道彼此正在使用的數據和模型版本。

對於數據和模型的版本控制，有專門的工具，例如 **DVC (Data Version Control)** 或 **MLflow**，它們能幫助你管理這些非程式碼的資產。今天我們會先用一個簡單的例子來模擬這個概念。

### 💻 程式碼範例：簡易模型再訓練與版本控制

為了讓你更好地理解，我們來寫一個簡單的 Python 程式，模擬模型的訓練、再訓練，以及如何為模型加上「版本」的標籤。我們將使用 `scikit-learn` 訓練一個簡單的線性迴歸模型，並用 `joblib` 來儲存它。

```python
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import joblib # 用於儲存和載入模型
from datetime import datetime
import os

# 確保 'models' 目錄存在，用於儲存模型
if not os.path.exists('models'):
    os.makedirs('models')

print("--- MLOps 模型再訓練與版本控制模擬 ---")

# --- 步驟一：模擬數據生成 (包含數據漂移) ---
def simulate_data(version=1):
    """
    模擬不同版本的數據。
    v1: 初始數據
    v2: 數據分佈稍有變化，模擬數據漂移
    """
    if version == 1:
        # 初始數據：特徵1 和 特徵2 決定了目標值 y
        X = pd.DataFrame({'feature1': range(100), 'feature2': [i * 2 for i in range(100)]})
        y = X['feature1'] * 2 + X['feature2'] * 0.5 + 5 + pd.Series(range(100)) * 0.1 # 原始關係
    else: # version == 2，模擬數據漂移
        # 數據分佈和目標值的關係都稍有變化
        X = pd.DataFrame({'feature1': range(100, 200), 'feature2': [i * 2.5 for i in range(100)]})
        y = X['feature1'] * 1.8 + X['feature2'] * 0.7 + 10 + pd.Series(range(100)) * 0.2 # 關係微變
    print(f"模擬生成數據 (版本: {version})，包含 {len(X)} 筆資料。")
    return X, y

# --- 步驟二：訓練並儲存模型 (附帶版本資訊) ---
def train_and_save_model(X, y, model_tag="initial_model"):
    """
    訓練一個線性迴歸模型，並將其與相關元數據一起儲存。
    model_tag 用於標識模型的版本或目的。
    """
    print(f"\n--- 訓練模型 ({model_tag}) ---")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    print(f"模型訓練完成，MSE: {mse:.2f}")

    # 使用時間戳和標籤來建立獨特的檔案名，實現簡易版本控制
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_filename = f"models/linear_regression_{model_tag}_{timestamp}.joblib"
    metadata_filename = f"models/metadata_{model_tag}_{timestamp}.txt"

    # 儲存模型
    joblib.dump(model, model_filename)

    # 儲存模型的元數據 (例如：訓練時間、性能指標、使用的數據信息)
    with open(metadata_filename, 'w') as f:
        f.write(f"Model Tag: {model_tag}\n")
        f.write(f"Training Timestamp: {timestamp}\n")
        f.write(f"Mean Squared Error (MSE): {mse:.2f}\n")
        f.write(f"Model Path: {model_filename}\n")
        f.write(f"Training Data Rows: {len(X)}\n")
        f.write(f"Training Data Features: {list(X.columns)}\n")
        # 這裡還可以加入 Git commit hash, 數據版本等信息

    print(f"模型和元數據已儲存為：\n  - {model_filename}\n  - {metadata_filename}")
    return model_filename, mse, model_tag

# --- 模擬模型再訓練流程 ---

# 1. 初始模型訓練
print("\n========== 第一次模型訓練 (v1) ==========")
X_v1, y_v1 = simulate_data(version=1)
model_path_v1, mse_v1, tag_v1 = train_and_save_model(X_v1, y_v1, model_tag="v1_initial")

# 2. 模擬一段時間後，性能可能下降，需要再訓練
print("\n========== 經過一段時間後... (v2 再訓練) ==========")
# 獲取新的數據 (模擬數據漂移後的數據)
X_v2, y_v2 = simulate_data(version=2)
model_path_v2, mse_v2, tag_v2 = train_and_save_model(X_v2, y_v2, model_tag="v2_retrained")

# 3. 比較不同版本模型的性能 (實際應用中會更複雜，有自動化評估)
print("\n--- 模型性能概覽 ---")
print(f"模型 {tag_v1} (路徑: {model_path_v1}) 的 MSE: {mse_v1:.2f}")
print(f"模型 {tag_v2} (路徑: {model_path_v2}) 的 MSE: {mse_v2:.2f}")

if mse_v2 < mse_v1:
    print(f"恭喜！新訓練的 {tag_v2} 模型表現更好，MSE 從 {mse_v1:.2f} 下降到 {mse_v2:.2f}！")
else:
    print(f"新訓練的 {tag_v2} 模型表現沒有 {tag_v1} 好，MSE 從 {mse_v1:.2f} 變成 {mse_v2:.2f}。需要進一步分析。")


# 4. 模擬載入和使用特定版本的模型
print("\n--- 載入並使用不同版本的模型進行預測範例 ---")

# 載入 v1 模型
loaded_model_v1 = joblib.load(model_path_v1)
# 假設有新的數據 X_new_test 來測試，這裡我們用 v1 風格的數據
X_test_for_v1, _ = simulate_data(version=1)
sample_prediction_v1 = loaded_model_v1.predict(X_test_for_v1.head(1))
print(f"使用 {tag_v1} 模型對 v1 風格數據進行預測: {sample_prediction_v1}")

# 載入 v2 模型
loaded_model_v2 = joblib.load(model_path_v2)
# 這裡我們用 v2 風格的數據來測試 v2 模型，它應該表現更好
X_test_for_v2, _ = simulate_data(version=2)
sample_prediction_v2 = loaded_model_v2.predict(X_test_for_v2.head(1))
print(f"使用 {tag_v2} 模型對 v2 風格數據進行預測: {sample_prediction_v2}")

print("\n你已成功模擬模型的再訓練與版本控制！")
print("查看 'models' 資料夾，你會發現不同時間點儲存的模型檔案和對應的元數據檔案。")
```

**程式碼說明：**

1.  **`simulate_data(version)`：** 這個函數模擬了不同時間點的數據。`version=1` 代表初始數據，`version=2` 則模擬了數據漂移後的數據（特徵分佈和目標關係都有些許變化）。
2.  **`train_and_save_model(X, y, model_tag)`：**
    *   它訓練了一個簡單的線性迴歸模型。
    *   最關鍵的部分是使用 `model_tag` (例如 "v1\_initial", "v2\_retrained") 和 `timestamp` 來共同生成模型的檔案名。這讓你一眼就能看出是哪個版本在什麼時候被訓練的。
    *   我們不僅儲存了模型 (`.joblib` 檔案)，還儲存了一個簡單的文字檔 (`.txt`) 作為模型的「元數據」(metadata)。這個元數據記錄了模型的版本標籤、訓練時間、性能指標 (MSE)、使用的數據行數和特徵等信息。在真實的 MLOps 環境中，這些信息會由 DVC 或 MLflow 等工具自動管理。
3.  **再訓練流程：** 我們首先訓練一個 `v1_initial` 模型，然後模擬數據漂移後，用新數據訓練一個 `v2_retrained` 模型。
4.  **模型比較與載入：** 我們比較了兩個模型的 MSE，並示範如何根據檔案名來載入特定版本的模型進行預測。

這個範例雖然簡單，但它展示了 MLOps 中模型再訓練和版本控制的核心思想：**每次模型更新，都要有明確的標識，並且能夠追蹤其來源和性能。**

### 🚀 總結與展望

走到 MLOps 的這一步，你已經是一個真正的「模型守護者」了！模型再訓練確保你的 AI 應用能持續提供高質量服務，而版本控制則是你的「時光機」和「安全網」，讓你隨時知道模型的前世今生，並能應對突發狀況。

今天的內容可能比之前的稍微進階一點，但你已經成功地掌握了這些重要概念！在未來的學習中，你可以進一步探索 DVC、MLflow 或其他 MLOps 工具，它們會讓你的模型管理更加專業和自動化。

繼續加油，未來的 MLOps 大師！你的程式之旅越來越精彩了！