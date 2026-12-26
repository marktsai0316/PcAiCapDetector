# PC AI 模型評估工具

偵測電腦的 CPU、記憶體、顯示卡與硬碟，估算能在本機執行多大的語言模型、大約多快。
支援 Windows 10/11 與 Linux，只需要 Python 3.8 以上，不必安裝其他套件，也不需要管理員權限。
執行過程不會連網。

## 單一執行檔（不需要 Python）

從 [Releases](https://github.com/marktsai0316/PcAiCapDetector/releases/latest) 下載：

- Windows 10/11 64 位元：雙擊 `pcaicap-windows-x64.exe`，完成後會自動開啟 HTML 報告
- Linux x86_64（glibc）：`chmod +x pcaicap-linux-x64 && ./pcaicap-linux-x64`

下方所有參數都能用，例如 `pcaicap-windows-x64.exe --quant Q8_0`。

自行打包到 `dist/`（需要網路，工具會裝在暫時環境，用完即刪）：

```
python build.py                         # 在 Windows 產生 Windows 版
uv run --python 3.12 build.py           # 在 Linux 產生 Linux 版，另需 binutils
```

Linux 建議透過 [uv](https://docs.astral.sh/uv/) 的獨立 Python 打包；用系統 Python 打包的檔案，通常無法在較舊的發行版執行。

## 使用方式（以 Python 執行）

- Windows：雙擊 `check.bat`，完成後會自動開啟 HTML 報告
- Linux：`sh check.sh`

或直接執行（Linux 請用 `python3`）：

```
python -m pcaicap                       # 終端機報告
python -m pcaicap --quant Q8_0          # 換量化格式：Q4_K_M、Q5_K_M、Q6_K、Q8_0、F16
python -m pcaicap --context 32768       # 較長的上下文
python -m pcaicap --params 13           # 只評估某個大小，例如 13B
python -m pcaicap --path D:\models      # 檢查其他磁碟的空間
python -m pcaicap --html report.html    # 另存 HTML
python -m pcaicap --json                # 給其他程式使用
```

## 判斷依據

**放不放得下**

    需要記憶體 = 權重 + KV 快取 + 0.8 GiB
    權重       = 參數量 × 每參數位元數 ÷ 8
    KV 快取    = 2 × 層數 × KV heads × head 維度 × 2 bytes × 上下文長度

顯存以 93% 計；系統記憶體保留 20%（2～8 GiB）給作業系統。依序嘗試全部放 GPU、GPU 與 CPU 分擔、只用 CPU。

**跑得多快**

    token/秒 = 頻寬 × 效率 ÷ 每個 token 要讀取的權重

- 系統記憶體頻寬是當場實測；顯存頻寬依顯卡型號查表，查不到時以 200 GB/s 計。
- 效率為經驗值：CPU 0.80、GPU 0.60，MoE 模型再乘 0.70。CPU 運算能力另有上限。
- MoE 模型只計算每次啟用的參數。

## 限制

- 速度是估算，沒有實際執行模型。上下文很長時會更慢，CPU 處理長提示詞也需要額外等待。
- 執行時若其他程式很忙，實測頻寬會偏低。
- 內顯一律視為使用系統記憶體，不計算加速效果（包括 Ryzen AI Max 這類大型內顯）。
- 多張顯卡會合計顯存，速度以最慢的一張計。
- 只評估文字生成，不含圖片、影片生成或模型訓練。

## 自訂模型

編輯 `pcaicap/models.json`，或用 `--models 檔案.json` 指定自己的清單。
欄位可從模型在 Hugging Face 的 `config.json` 取得；MoE 模型另加 `active_b`（啟用的參數量，單位 B）。

## 測試

```
python -m unittest discover tests
```

## 授權

本專案採用 [MIT 授權條款](LICENSE)。
