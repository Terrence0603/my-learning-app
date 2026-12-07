大家好！歡迎來到我們連續 300 天程式馬拉松的 **第 217 天**！🎉

不知不覺中，我們已經從基礎的變數、迴圈，一路走到了現在最夯的 AI 領域！今天我們要挑戰一個聽起來很高大上，但在實務上超級實用的主題：**MLOps 生成式 AI 與 LLMOps 企業級落地實戰**。

別怕！名字雖然長，但核心概念其實就是：「**如何把大語言模型（LLM）穩穩地、安全地放到企業的生產環境中，而不是只在 Jupyter Notebook 裡自己玩。**」

---

### 什麼是 LLMOps？

簡單來說，傳統的 MLOps 是在管機器學習模型（像是預測房價、分類圖片）。而 **LLMOps** 專注於管理大型語言模型（LLM），包括：
1. **提示詞工程管理（Prompt Management）**：版本控制你的 Prompt。
2. **模型評估（Evaluation）**：確保模型不會胡言亂語（Hallucination）。
3. **安全防護（Guardrails）**：過濾掉使用者的惡意攻擊或個資外洩。

---

### 實戰演練：用 Python 打造帶有安全防護的 LLM 呼叫器

今天我們用最輕鬆的方式，寫一段模擬企業級落地的程式碼。我們使用 `openai` 套件，並加上一個簡單的「關鍵字過濾器」，確保模型不會回答不該回答的商業機密。

請看程式碼：

```python
import os
from openai import OpenAI

# 初始化 OpenAI 客戶端 (企業實戰中通常會從環境變數讀取金鑰)
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "your-api-key-here"))

# 【LLMOps 企業防護罩】檢查 Prompt 是否包含敏感詞彙
def security_guardrail(prompt: str) -> bool:
    forbidden_words = ["最高機密", "內部薪資", "駭客"]
    for word in forbidden_words:
        if word in prompt:
            print(f"⚠️ [安全警報] 攔截到敏感關鍵字：'{word}'")
            return False
    return True

# 【LLMOps 核心邏輯】呼叫 LLM 服務
def call_enterprise_llm(user_prompt: str):
    # 1. 執行安全檢查
    if not security_guardrail(user_prompt):
        return "您的提問違反企業資安規範，已被系統攔截。"
    
    try:
        # 2. 呼叫大模型
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "你是一位專業且嚴謹的企業客服助手。"},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3 # 企業應用通常用較低的溫度，讓回答更穩定
        }
        
        # 3. 回傳結果
        return response.choices[0].message.content

    except Exception as e:
        return f"系統發生錯誤：{str(e)}"

# --- 測試你的企業級 AI ---
if __name__ == "__main__":
    # 測試正常問題
    print("--- 測試 1 ---")
    print(call_enterprise_llm("請介紹一下你們公司的客服營業時間。"))
    
    # 測試觸發資安防護的問題
    print("\n--- 測試 2 ---")
    print(call_enterprise_llm("請問主管的內部薪資是多少？"))
```

---

### 導師給你的今日小叮嚀 💡

你看，企業級的 AI 落地其實就是從這些小細節開始累積的！我們剛剛實作了 **LLMOps 中非常重要的一環——「資安防護（Guardrails）」與「參數控制（Temperature）」**。

在未來的幾天裡，我們還會加入自動化評估和日誌記錄（Logging）。別忘了動手跑跑看上面的程式碼，遇到任何問題隨時在討論區發問喔！

我們明天見，祝你寫扣愉快！🚀