"""把評估結果輸出成終端機文字或 HTML。"""
import html
import unicodedata

HEAD = ["模型", "量化", "下載大小", "需要記憶體", "執行方式", "估計速度", "評價", "備註"]


def _speed(tps):
    if tps is None:
        return "-"
    if tps >= 100:
        return "100+ token/秒"
    lo, hi = tps * 0.7, tps * 1.2       # 估算誤差範圍
    fmt = "%.0f~%.0f token/秒" if lo >= 10 else "%.1f~%.1f token/秒"
    return fmt % (lo, hi)


def _row(r):
    mode = r["mode"] or "-"
    if mode == "GPU+CPU":
        mode += " (GPU %d%%)" % round(r["gpu_fraction"] * 100)
    notes = []
    if r["mode"] and not r["fits_now"]:
        notes.append("需釋放記憶體")
    if r["mode"] and not r["disk_ok"]:
        notes.append("磁碟空間不足")
    return [r["name"], r["quant"], "%.1f GB" % r["download_gb"], "%.1f GiB" % r["need_gib"],
            mode, _speed(r["tps"]), r["rating"], "、".join(notes)]


def _hardware(info):
    cpu, ram, disk = info["cpu"], info["ram"], info["disk"]
    simd = "AVX-512" if cpu.get("avx512") else "AVX2" if cpu.get("avx2") else "無 AVX2"
    rows = [("系統", info["os"]),
            ("CPU", "%s（%d 核 %d 緒，%s）" % (cpu["name"], cpu["cores"], cpu["threads"], simd)),
            ("記憶體", "共 %.1f GiB，可用 %.1f GiB%s" % (
                ram["total_gib"], ram["available_gib"],
                "（%s）" % ram["detail"] if ram["detail"] else "")),
            ("記憶體頻寬", "實測約 %.0f GB/s" % ram["bandwidth_gbs"]
             if ram.get("bandwidth_gbs") else "未實測")]
    for g in info["gpus"]:
        if g["integrated"]:
            text = "內顯，與系統共用記憶體"
        elif g["vram_gib"]:
            text = "顯存 %.1f GiB" % g["vram_gib"]
            if g["vram_free_gib"] is not None:
                text += "，可用 %.1f GiB" % g["vram_free_gib"]
        else:
            text = "讀不到顯存容量"
        rows.append(("顯示卡", "%s（%s）" % (g["name"], text)))
    if not info["gpus"]:
        rows.append(("顯示卡", "未偵測到"))
    rows.append(("硬碟", "%s 剩餘 %.0f / %.0f GiB" % (disk["path"], disk["free_gib"], disk["total_gib"])))
    return rows


def _summary(ev):
    s = ev["summary"]
    return [("建議上限", s["recommended"] or "清單中沒有能順暢執行的模型"),
            ("勉強可用上限", s["largest_usable"] or "無")]


LEGEND = "評價：流暢 20 以上｜順暢 8~20｜偏慢 3~8｜太慢 3 以下（token/秒）。速度是估算，不是實測。"


def _pad(s, width):
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)
    return s + " " * (width - w), w


def text(ev):
    out = ["【硬體】"]
    out += ["  %s %s" % (_pad(k, 12)[0], v) for k, v in _hardware(ev["info"])]
    out += ["", "【模型評估】上下文長度 %d token" % ev["context"]]
    table = [HEAD] + [_row(r) for r in ev["results"]]
    widths = [max(_pad(row[i], 0)[1] for row in table) for i in range(len(HEAD))]
    for n, row in enumerate(table):
        out.append("  " + "  ".join(_pad(c, w)[0] for c, w in zip(row, widths)).rstrip())
        if n == 0:
            out.append("  " + "  ".join("-" * w for w in widths))
    out += ["  " + LEGEND, "", "【結論】"]
    out += ["  %s %s" % (_pad(k, 14)[0], v) for k, v in _summary(ev)]
    out += ["  * " + a for a in ev["summary"]["advice"] + ev["info"]["notes"]]
    return "\n".join(out)


CSS = """:root{color-scheme:light dark}
body{font:16px/1.6 system-ui,"Microsoft JhengHei","Noto Sans TC",sans-serif;max-width:1080px;margin:2rem auto;padding:0 1rem}
table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:.45rem .7rem;border-bottom:1px solid #8886}
.wrap{overflow-x:auto}.wrap td{white-space:nowrap}.hw th{width:9rem}
.r{font-weight:600}.r0{color:#1a8f4c}.r1{color:#3b82d6}.r2{color:#b97700}.r3,.r4{color:#c8443c}"""


def to_html(ev):
    e = html.escape
    kv = lambda rows: "".join("<tr><th>%s</th><td>%s</td></tr>" % (e(k), e(v)) for k, v in rows)
    order = ["流暢", "順暢", "偏慢", "太慢", "放不下"]
    body = ""
    for r in ev["results"]:
        cells = _row(r)
        body += "<tr>" + "".join(
            "<td%s>%s</td>" % (' class="r r%d"' % order.index(c) if i == 6 else "", e(c))
            for i, c in enumerate(cells)) + "</tr>"
    notes = "".join("<li>%s</li>" % e(a) for a in ev["summary"]["advice"] + ev["info"]["notes"])
    return ("<!DOCTYPE html><html lang='zh-Hant'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            "<title>PC AI 模型評估</title><style>%s</style></head><body><h1>PC AI 模型評估</h1>"
            "<h2>結論</h2><table class='hw'>%s</table><ul>%s</ul>"
            "<h2>硬體</h2><table class='hw'>%s</table>"
            "<h2>模型評估（上下文 %d token）</h2><div class='wrap'><table><tr>%s</tr>%s</table></div>"
            "<p>%s</p></body></html>") % (
        CSS, kv(_summary(ev)), notes, kv(_hardware(ev["info"])), ev["context"],
        "".join("<th>%s</th>" % h for h in HEAD), body, e(LEGEND))
