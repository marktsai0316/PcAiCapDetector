import argparse
import ctypes
import json
import os
import sys
import tempfile

from . import detect, evaluate, report


def positive(kind):
    def parse(s):
        v = kind(s)
        if not 0 < v < 1e7:
            raise ValueError
        return v
    parse.__name__ = "正數"
    return parse


def main(argv=None):
    p = argparse.ArgumentParser(prog="pcaicap", description="評估這台 PC 能在本機執行多大的 AI 模型")
    p.add_argument("--quant", choices=list(evaluate.QUANTS), default="Q4_K_M", help="量化格式（預設 Q4_K_M）")
    p.add_argument("--context", type=positive(int), default=4096, help="上下文長度 token 數（預設 4096）")
    p.add_argument("--params", type=positive(float), metavar="B", help="只評估指定參數量的模型，例如 13 代表 13B")
    p.add_argument("--models", metavar="FILE", help="使用自訂模型清單 JSON")
    p.add_argument("--path", default="~", help="打算存放模型的位置（預設為家目錄）")
    p.add_argument("--ram-bandwidth", type=positive(float), metavar="GB/s", help="手動指定記憶體頻寬，略過實測")
    p.add_argument("--no-bench", action="store_true", help="略過記憶體頻寬實測")
    p.add_argument("--json", action="store_true", help="改為輸出 JSON")
    p.add_argument("--html", metavar="FILE", help="另存 HTML 報告")
    a = p.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):     # 舊編碼的主控台遇到罕見字元時不要中斷
        stream.reconfigure(errors="replace")
    try:
        models = [evaluate.generic_model(a.params)] if a.params else evaluate.load_models(a.models)
        if not a.json:
            print("正在偵測硬體…", file=sys.stderr)
        info = detect.detect(a.path, bench=not (a.no_bench or a.ram_bandwidth))
        if a.ram_bandwidth:
            info["ram"]["bandwidth_gbs"] = a.ram_bandwidth
            info["notes"].append("記憶體頻寬為手動指定，不是實測值。")
        ev = evaluate.evaluate_all(info, models, a.quant, a.context)
        if a.html:
            with open(a.html, "w", encoding="utf-8") as f:
                f.write(report.to_html(ev))
    except (RuntimeError, OSError, ValueError) as e:
        print("錯誤：%s" % e, file=sys.stderr)
        return 1
    print(json.dumps(ev, ensure_ascii=True, indent=2) if a.json else report.text(ev))
    if a.html:
        print("\nHTML 報告已存到 " + a.html, file=sys.stderr)
    return 0


def double_clicked():
    """Windows 執行檔是否由檔案總管雙擊開啟（主控台裡沒有 cmd／PowerShell 等其他程式）。"""
    if os.name != "nt" or not getattr(sys, "frozen", False):
        return False
    pids = (ctypes.c_uint32 * 8)()
    # 單一執行檔本身會有兩個程序：解壓縮用的父程序與實際執行的子程序
    return 0 < ctypes.windll.kernel32.GetConsoleProcessList(pids, 8) <= 2


def run_interactive():
    """雙擊時：把報告存在執行檔旁邊（不能寫入就用暫存資料夾）、開啟報告，並保留視窗。"""
    folder = os.path.dirname(sys.executable)
    target = os.path.join(folder, "report.html")
    try:
        with open(target, "a"):
            pass
    except OSError:
        target = os.path.join(tempfile.gettempdir(), "pcaicap-report.html")
    code = main(["--html", target])
    if code == 0:
        os.startfile(target)
    input("\n按 Enter 鍵關閉視窗…")
    return code


def entry():
    if len(sys.argv) == 1 and double_clicked():
        return run_interactive()
    return main()


if __name__ == "__main__":
    sys.exit(entry())
