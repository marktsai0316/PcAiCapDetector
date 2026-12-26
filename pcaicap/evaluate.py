"""由硬體規格估算各模型能否執行與大約速度。這裡是純計算，不碰硬體。

容量：權重 + KV 快取 + 執行開銷 <= 可用的顯存／記憶體
速度：每產生一個 token 都要讀過一次「啟用的權重」，所以上限 = 頻寬 / 該大小
"""
import json
import os
import re

GIB = 1024 ** 3

# 每個參數的平均位元數，由 Qwen3-8B 官方 GGUF 檔案大小回推
QUANTS = {"Q4_K_M": 4.91, "Q5_K_M": 5.71, "Q6_K": 6.57, "Q8_0": 8.51, "F16": 16.0}

OVERHEAD_GIB = 0.8          # 執行程式本身與運算緩衝區
DEFAULT_RAM_BW = 25.0       # 沒有實測值時的保守假設（GB/s）
RAM_EFF, GPU_EFF = 0.80, 0.60   # 實際推論約能用到的頻寬比例（經驗值）
MOE_EFF = 0.70              # MoE 讀取零散，效率再打折（經驗值）
CORE_GBS = {"avx2": 6.0, "none": 1.5}   # 每個核心每秒能處理的權重量（經驗值）

# (等級, 最低 token/秒, 說明)
RATINGS = [("流暢", 20), ("順暢", 8), ("偏慢", 3), ("太慢", 0)]

# 顯存頻寬 GB/s，取自公開規格
GPU_BW = {
    "RTX 5090": 1792, "RTX 5080": 960, "RTX 5070 Ti": 896, "RTX 5070": 672,
    "RTX 5060 Ti": 448, "RTX 5060": 448, "RTX 5050": 320,
    "RTX 4090": 1008, "RTX 4080 SUPER": 736, "RTX 4080": 717, "RTX 4070 Ti SUPER": 672,
    "RTX 4070 Ti": 504, "RTX 4070 SUPER": 504, "RTX 4070": 504, "RTX 4060 Ti": 288,
    "RTX 4060": 272, "RTX 4050": 192,
    "RTX 3090 Ti": 1008, "RTX 3090": 936, "RTX 3080 Ti": 912, "RTX 3080": 760,
    "RTX 3070 Ti": 608, "RTX 3070": 448, "RTX 3060 Ti": 448, "RTX 3060": 360, "RTX 3050": 224,
    "RTX 2080 Ti": 616, "RTX 2080": 448, "RTX 2070": 448, "RTX 2060": 336,
    "GTX 1660 SUPER": 336, "GTX 1660 Ti": 288, "GTX 1660": 192, "GTX 1650": 128,
    "GTX 1080 Ti": 484, "GTX 1080": 320, "GTX 1070": 256, "GTX 1060": 192,
    "RTX 6000 Ada": 960, "RTX A6000": 768, "L40S": 864, "Tesla T4": 320,
    "RX 9070 XT": 645, "RX 9070": 645, "RX 9060 XT": 320,
    "RX 7900 XTX": 960, "RX 7900 XT": 800, "RX 7800 XT": 624, "RX 7700 XT": 432, "RX 7600": 288,
    "RX 6950 XT": 576, "RX 6900 XT": 512, "RX 6800 XT": 512, "RX 6800": 512,
    "RX 6700 XT": 384, "RX 6600 XT": 256, "RX 6600": 224,
    "Arc B580": 456, "Arc B570": 380, "Arc A770": 560, "Arc A750": 512,
}
DEFAULT_GPU_BW = 200.0


def load_models(path=None):
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "models.json")
    with open(path, encoding="utf-8-sig") as f:
        try:
            models = json.load(f)
        except ValueError as e:
            raise ValueError("%s 不是有效的 JSON：%s" % (path, e))
    if not isinstance(models, list) or not models or not all(isinstance(m, dict) for m in models):
        raise ValueError("模型清單必須是至少有一個模型的 JSON 陣列：%s" % path)
    for m in models:
        for key in ("name", "params_b", "layers", "kv_heads", "head_dim"):
            if key not in m:
                raise ValueError("模型清單缺少欄位 %s：%s" % (key, m.get("name", m)))
    return models


def generic_model(params_b):
    """只知道參數量時，用同級模型的常見層數推估 KV 快取。"""
    layers = 28 if params_b < 4 else 36 if params_b < 12 else 40 if params_b < 28 else 64 if params_b < 50 else 80
    return {"name": "自訂 %gB" % params_b, "params_b": params_b,
            "layers": layers, "kv_heads": 8, "head_dim": 128}


def gpu_bandwidth(name):
    """回傳 (GB/s, 是否為查表值)。以最長的型號優先，避免 4070 Ti 被當成 4070。"""
    clean = re.sub(r"\((TM|R)\)", "", name, flags=re.I)
    for key in sorted(GPU_BW, key=len, reverse=True):
        if re.search(r"\b" + re.escape(key).replace(r"\ ", r"\s+") + r"\b", clean, re.I):
            laptop = re.search(r"laptop|mobile|max-q", clean, re.I)
            return GPU_BW[key] * (0.7 if laptop else 1.0), True
    return DEFAULT_GPU_BW, False


def weights_bytes(model, quant):
    if "fixed_size_gb" in model:        # 官方只提供單一量化版本
        return model["fixed_size_gb"] * 1e9
    return model["params_b"] * 1e9 * QUANTS[quant] / 8


def kv_bytes(model, context):
    # key 與 value 各一份，每個值 16 位元
    return 2 * model["layers"] * model["kv_heads"] * model["head_dim"] * 2 * context


def capacity(info):
    """整理出可用於模型的資源。potential = 關閉其他程式後；now = 目前。"""
    gpus = [g for g in info["gpus"] if not g["integrated"] and (g["vram_gib"] or 0) >= 2]
    vram = sum(g["vram_gib"] * 0.93 for g in gpus)
    vram_now = sum(min(g["vram_gib"] * 0.93,
                       g["vram_free_gib"] if g["vram_free_gib"] is not None else g["vram_gib"] * 0.85)
                   for g in gpus)
    total = info["ram"]["total_gib"]
    # 保留給作業系統與常駐程式：20%，介於 2～8 GiB
    ram = max(0.0, total - min(8.0, max(2.0, total * 0.20)))
    bw_ram = info["ram"].get("bandwidth_gbs") or DEFAULT_RAM_BW
    cpu = info["cpu"]
    cpu_cap = cpu["cores"] * CORE_GBS["avx2" if cpu.get("avx2") else "none"]
    bws = [gpu_bandwidth(g["name"]) for g in gpus]
    return {
        "vram": vram, "vram_now": vram_now,
        "ram": ram, "ram_now": max(0.0, min(ram, info["ram"]["available_gib"] - 0.5)),
        "cpu_rate": min(bw_ram * RAM_EFF, cpu_cap),
        "cpu_limited_by": "CPU 運算" if cpu_cap < bw_ram * RAM_EFF else "記憶體頻寬",
        "gpu_rate": min(b for b, _ in bws) * GPU_EFF if bws else 0.0,
        "gpu_bw_known": all(k for _, k in bws),
        "gpu_names": [g["name"] for g in gpus],
    }


def _place(need, vram, ram):
    """回傳 (執行方式, 放在 GPU 的比例)。"""
    if vram >= need:
        return "GPU", 1.0
    # 只有少量層數能放進 GPU 時沒有意義；開銷會在兩邊各佔一份
    frac = max(0.0, vram - OVERHEAD_GIB) / need
    if frac >= 0.1 and ram >= need * (1 - frac) + OVERHEAD_GIB:
        return "GPU+CPU", frac
    if ram >= need:
        return "CPU", 0.0
    return None, 0.0


def rate(tps):
    return next(name for name, low in RATINGS if tps >= low)


def evaluate(model, cap, disk_free_gib, quant="Q4_K_M", context=4096):
    weights = weights_bytes(model, quant)
    need = (weights + kv_bytes(model, context)) / GIB + OVERHEAD_GIB
    mode, frac = _place(need, cap["vram"], cap["ram"])
    r = {"name": model["name"], "download_gb": weights / 1e9, "need_gib": need,
         "quant": "原生" if "fixed_size_gb" in model else quant,
         "mode": mode, "gpu_fraction": frac, "tps": None, "rating": "放不下",
         "fits_now": _place(need, cap["vram_now"], cap["ram_now"])[0] is not None,
         "disk_ok": disk_free_gib * GIB >= weights * 1.05}
    if mode:
        active = weights / 1e9
        if "active_b" in model:
            active *= model["active_b"] / model["params_b"] / MOE_EFF
        seconds = active * (1 - frac) / cap["cpu_rate"]
        if frac:
            seconds += active * frac / cap["gpu_rate"]
        r["tps"] = 1 / seconds
        r["rating"] = rate(r["tps"])
    return r


def evaluate_all(info, models, quant="Q4_K_M", context=4096):
    cap = capacity(info)
    results = [evaluate(m, cap, info["disk"]["free_gib"], quant, context) for m in models]
    return {"info": info, "capacity": cap, "quant": quant, "context": context,
            "results": results, "summary": summarize(info, cap, results)}


def summarize(info, cap, results):
    def biggest(names):
        ok = [r for r in results if r["rating"] in names]
        return max(ok, key=lambda r: r["need_gib"]) if ok else None
    best, limit = biggest(("流暢", "順暢")), biggest(("流暢", "順暢", "偏慢"))
    advice = []
    if not cap["gpu_names"]:
        unknown = [g["name"] for g in info["gpus"] if not g["integrated"]]
        if unknown:
            advice.append("偵測到 %s 但讀不到顯存容量（可能未安裝驅動程式），暫以 CPU 評估。"
                          % "、".join(unknown))
        else:
            advice.append("沒有獨立顯卡，速度受限於%s（約 %.0f GB/s）。想明顯加速，優先加裝 12 GB 以上顯存的顯卡。"
                          % (cap["cpu_limited_by"], cap["cpu_rate"]))
    elif not cap["gpu_bw_known"]:
        advice.append("顯卡不在頻寬表內，速度以 %.0f GB/s 保守估計，可能偏低。" % DEFAULT_GPU_BW)
    if not info["cpu"].get("avx2"):
        advice.append("CPU 不支援 AVX2，用 CPU 執行會非常慢。")
    if not info["ram"].get("bandwidth_gbs"):
        advice.append("記憶體頻寬未實測，以 %.0f GB/s 假設值計算。" % DEFAULT_RAM_BW)
    blocked = [r for r in results if r["mode"] and not r["fits_now"]]
    if blocked:
        advice.append("目前可用記憶體只有 %.1f GiB，標示「需釋放記憶體」的模型要先關閉其他程式。"
                      % info["ram"]["available_gib"])
    if any(r["mode"] and not r["disk_ok"] for r in results):
        advice.append("%s 所在磁碟只剩 %.0f GiB，部分模型放不下，可用 --path 指定其他磁碟。"
                      % (info["disk"]["path"], info["disk"]["free_gib"]))
    return {"recommended": best and best["name"], "largest_usable": limit and limit["name"],
            "advice": advice}
