"""硬體偵測。只讀取資訊，不需要管理員／root 權限。容量單位一律為 GiB。"""
import ctypes
import glob
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time

GIB = 1024 ** 3

# 內顯沒有專用顯存，使用的是系統記憶體，因此不當成獨立顯卡計算
INTEGRATED = re.compile(
    r"UHD|HD Graphics|Iris|Radeon(\(TM\))? (RX )?Vega \d+ |Radeon(\(TM\))? Graphics"
    r"|Radeon(\(TM\))? \d{3}M\b|Radeon(\(TM\))? 80[456]0S"
    r"|Arc(\(TM\))? (Pro )?(Graphics|1\d\d[VT])", re.I)
# 遠端桌面、虛擬機等的虛擬顯示卡
VIRTUAL = re.compile(r"Basic (Display|Render)|Remote Display|Virtual|Parsec|VMware|"
                     r"VirtualBox|Hyper-V|DisplayLink|Mirage|IddCx|Microsoft Corporation", re.I)


def _run(cmd, timeout=60):
    """執行外部指令；指令不存在、逾時或失敗時回傳空字串。"""
    env = dict(os.environ)
    if getattr(sys, "frozen", False) and os.name != "nt":
        # 打包後的執行檔會改動 LD_LIBRARY_PATH，還原後系統指令才不會載入錯誤的函式庫
        original = env.pop("LD_LIBRARY_PATH_ORIG", None)
        env.pop("LD_LIBRARY_PATH", None)
        if original:
            env["LD_LIBRARY_PATH"] = original
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                           stdin=subprocess.DEVNULL, timeout=timeout, env=env)
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout.decode("utf-8", "replace") if r.returncode == 0 else ""


def _read(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def _gpu(name, vram=None, free=None):
    return {"name": name, "vram_gib": vram, "vram_free_gib": free,
            "integrated": bool(INTEGRATED.search(name))}


# ---------- NVIDIA（兩平台共用） ----------

def parse_nvidia_smi(text):
    gpus = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.rsplit(",", 2)]
        if len(parts) != 3:
            continue

        def mib(s):
            try:
                return float(s) / 1024
            except ValueError:      # 例如 [N/A]
                return None
        gpus.append(_gpu(parts[0], mib(parts[1]), mib(parts[2])))
    return gpus


def nvidia_gpus():
    exe = shutil.which("nvidia-smi")
    if not exe and os.path.exists("/usr/lib/wsl/lib/nvidia-smi"):
        exe = "/usr/lib/wsl/lib/nvidia-smi"
    if not exe:
        return []
    return parse_nvidia_smi(_run([exe, "--query-gpu=name,memory.total,memory.free",
                                  "--format=csv,noheader,nounits"]))


# ---------- Windows ----------

_PS = r"""
$ErrorActionPreference='SilentlyContinue'
[Console]::OutputEncoding=New-Object System.Text.UTF8Encoding $false
$os=Get-CimInstance Win32_OperatingSystem
$key='HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0*'
[pscustomobject]@{
 os="$($os.Caption) $($os.Version)"
 total_kib=$os.TotalVisibleMemorySize
 free_kib=$os.FreePhysicalMemory
 cpu=@(Get-CimInstance Win32_Processor | ForEach-Object {[pscustomobject]@{name=$_.Name;cores=$_.NumberOfCores;threads=$_.NumberOfLogicalProcessors}})
 dimms=@(Get-CimInstance Win32_PhysicalMemory | ForEach-Object {[pscustomobject]@{bytes=$_.Capacity;speed=$_.ConfiguredClockSpeed;type=$_.SMBIOSMemoryType}})
 gpus=@(Get-CimInstance Win32_VideoController | ForEach-Object {[pscustomobject]@{name=$_.Name}})
 vram=@(Get-ItemProperty $key | Where-Object {$_.'HardwareInformation.qwMemorySize'} | ForEach-Object {[pscustomobject]@{name=$_.DriverDesc;bytes=[long]$_.'HardwareInformation.qwMemorySize'}})
} | ConvertTo-Json -Depth 4 -Compress
"""
_DDR = {20: "DDR", 21: "DDR2", 24: "DDR3", 26: "DDR4", 30: "LPDDR4", 34: "DDR5", 35: "LPDDR5"}


def parse_windows(d, nvidia):
    gpus = list(nvidia)
    # WMI 的 AdapterRAM 是 32 位元，超過 4 GB 會失真，所以改用登錄檔的 64 位元數值
    vram = list(d.get("vram") or [])
    for g in d.get("gpus") or []:
        name = g.get("name") or ""
        if not name or VIRTUAL.search(name) or (nvidia and "nvidia" in name.lower()):
            continue
        hit = next((v for v in vram if v["name"] == name), None)
        if hit:
            vram.remove(hit)
        gpus.append(_gpu(name, hit["bytes"] / GIB if hit else None))
    cpus = d.get("cpu") or []
    dimms = d.get("dimms") or []
    desc = ""
    if dimms:
        x = dimms[0]
        desc = "%d 條 %s-%s" % (len(dimms), _DDR.get(x.get("type"), "記憶體"), x.get("speed") or "?")
    return {
        "os": d.get("os") or "Windows",
        "cpu": {"name": (cpus[0]["name"].strip() if cpus else platform.processor()),
                "cores": sum(c.get("cores") or 0 for c in cpus) or os.cpu_count() or 1,
                "threads": sum(c.get("threads") or 0 for c in cpus) or os.cpu_count() or 1},
        "ram": {"total_gib": d["total_kib"] / 1024 ** 2,
                "available_gib": d["free_kib"] / 1024 ** 2, "detail": desc},
        "gpus": gpus,
    }


def _windows():
    out = _run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", _PS])
    try:
        info = parse_windows(json.loads(out), nvidia_gpus())
    except (ValueError, KeyError, TypeError):
        raise RuntimeError("無法透過 PowerShell 讀取 Windows 硬體資訊")
    has = ctypes.windll.kernel32.IsProcessorFeaturePresent
    info["cpu"]["avx2"] = bool(has(40))      # PF_AVX2_INSTRUCTIONS_AVAILABLE
    info["cpu"]["avx512"] = bool(has(41))    # PF_AVX512F_INSTRUCTIONS_AVAILABLE
    return info


# ---------- Linux ----------

def parse_cpuinfo(text):
    def first(key):
        m = re.search(r"^%s\s*:\s*(.+)$" % re.escape(key), text, re.M)
        return m.group(1).strip() if m else ""
    cores, phys = set(), "0"
    for line in text.splitlines():
        k, _, v = line.partition(":")
        if k.strip() == "physical id":
            phys = v.strip()
        elif k.strip() == "core id":
            cores.add((phys, v.strip()))
    threads = len(re.findall(r"^processor\s*:", text, re.M)) or os.cpu_count() or 1
    flags = set(first("flags").split())
    return {"name": first("model name") or platform.machine(),
            "cores": len(cores) or threads, "threads": threads,
            "avx2": "avx2" in flags, "avx512": "avx512f" in flags}


def parse_meminfo(text):
    kv = {k: int(v) for k, v in re.findall(r"^(\w+):\s+(\d+) kB", text, re.M)}
    return {"total_gib": kv["MemTotal"] / 1024 ** 2,
            "available_gib": kv.get("MemAvailable", kv.get("MemFree", 0)) / 1024 ** 2,
            "detail": ""}


def parse_lspci(text):
    """解析 `lspci -mm -D`，回傳 {PCI 位址: 顯示卡名稱}。"""
    found = {}
    for line in text.splitlines():
        f = re.findall(r'"([^"]*)"', line)
        if len(f) >= 3 and re.search(r"VGA|3D|Display", f[0]):
            model = re.search(r"\[([^\]]+)\]\s*$", f[2])
            vendor = re.search(r"NVIDIA|AMD|Intel", f[1])
            found[line.split()[0]] = "%s %s" % (vendor.group(0) if vendor else f[1],
                                                model.group(1) if model else f[2])
    return found


def _linux_gpus():
    gpus = nvidia_gpus()
    has_nvidia = bool(gpus)
    names = parse_lspci(_run(["lspci", "-mm", "-D"]))
    for dev in glob.glob("/sys/class/drm/card[0-9]*/device"):   # 沒有 lspci 時的備援
        if re.search(r"card\d+/device$", dev):
            vendor = {"0x10de": "NVIDIA", "0x1002": "AMD", "0x8086": "Intel"}.get(
                _read(dev + "/vendor").strip())
            if vendor:
                names.setdefault(os.path.basename(os.path.realpath(dev)), vendor + " GPU")
    for addr, name in sorted(names.items()):
        if VIRTUAL.search(name) or (has_nvidia and name.startswith("NVIDIA")):
            continue
        base = "/sys/bus/pci/devices/%s/" % addr
        total, used = _read(base + "mem_info_vram_total"), _read(base + "mem_info_vram_used")
        vram = int(total) / GIB if total.strip().isdigit() else None
        free = vram - int(used) / GIB if vram and used.strip().isdigit() else None
        g = _gpu(name, vram, free)
        # AMD APU 在 lspci 常以代號顯示，專用顯存又很小，一併視為內顯
        if name.startswith("AMD") and vram is not None and vram < 2.5:
            g["integrated"] = True
        gpus.append(g)
    return gpus


def _linux():
    m = re.search(r'^PRETTY_NAME="?([^"\n]+)', _read("/etc/os-release"), re.M)
    info = {"os": (m.group(1) if m else "Linux") + " (" + platform.release() + ")",
            "cpu": parse_cpuinfo(_read("/proc/cpuinfo")),
            "ram": parse_meminfo(_read("/proc/meminfo")),
            "gpus": _linux_gpus()}
    limit = _read("/sys/fs/cgroup/memory.max").strip()
    if limit.isdigit() and int(limit) / GIB < info["ram"]["total_gib"]:
        used = _read("/sys/fs/cgroup/memory.current").strip()
        info["ram"]["total_gib"] = int(limit) / GIB
        if used.isdigit():
            info["ram"]["available_gib"] = min(info["ram"]["available_gib"],
                                               max(0, int(limit) - int(used)) / GIB)
        info["ram"]["detail"] = "受容器限制"
    if "microsoft" in platform.release().lower():
        info["notes"] = ["目前在 WSL 內執行，記憶體是 WSL 分配到的量，不是整台電腦的量；"
                         "磁碟是虛擬磁碟的上限，實際受 Windows 磁碟剩餘空間限制。要評估整台電腦請在 Windows 執行。"]
    return info


# ---------- 記憶體頻寬與磁碟 ----------

def measure_ram_bandwidth(available_gib, cores):
    """多執行緒讀取大區塊記憶體，回傳 GB/s（10^9）；無法測量時回傳 None。

    用 memcmp 比較兩塊相同內容，等於把兩塊都完整讀過一次且不寫入，
    和模型推論的存取方式相近。ctypes 呼叫 C 函式時會釋放 GIL，所以執行緒能真正平行。
    """
    if available_gib < 1.5:
        return None
    try:
        memcmp = ctypes.CDLL("ucrtbase" if os.name == "nt" else None).memcmp
    except (OSError, AttributeError):
        return None
    memcmp.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    size = 64 * 1024 ** 2
    best = 0.0
    for n in sorted({min(2, cores), min(4, cores), min(8, cores)}):
        if n * 2 * size > available_gib * GIB / 2:
            break
        bufs = [(ctypes.create_string_buffer(size), ctypes.create_string_buffer(size))
                for _ in range(n)]
        for a, b in bufs:           # 先寫入，確保系統真的配置了實體記憶體
            ctypes.memset(a, 1, size)
            ctypes.memset(b, 1, size)
        for _ in range(3):
            gate = threading.Barrier(n + 1)
            reps = 4

            def work(a, b):
                gate.wait()
                for _ in range(reps):
                    memcmp(a, b, size)
            ts = [threading.Thread(target=work, args=p) for p in bufs]
            for t in ts:
                t.start()
            gate.wait()
            t0 = time.perf_counter()
            for t in ts:
                t.join()
            best = max(best, 2 * n * reps * size / (time.perf_counter() - t0) / 1e9)
    return best or None


def disk_info(path):
    path = os.path.abspath(os.path.expanduser(path))
    probe = path
    while not os.path.exists(probe):        # 模型資料夾可能還沒建立
        parent = os.path.dirname(probe)
        if parent == probe:
            raise RuntimeError("找不到路徑或磁碟：" + path)
        probe = parent
    u = shutil.disk_usage(probe)
    return {"path": path, "total_gib": u.total / GIB, "free_gib": u.free / GIB}


def detect(path="~", bench=True):
    system = platform.system()
    if system == "Windows":
        info = _windows()
    elif system == "Linux":
        info = _linux()
    else:
        raise RuntimeError("目前只支援 Windows 與 Linux（偵測到 %s）" % system)
    info.setdefault("notes", [])
    info["disk"] = disk_info(path)
    info["ram"]["bandwidth_gbs"] = (
        measure_ram_bandwidth(info["ram"]["available_gib"], info["cpu"]["cores"]) if bench else None)
    return info
