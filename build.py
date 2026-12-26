"""用 PyInstaller 打包成目前系統的單一執行檔，輸出到 dist/。"""
import os
import platform
import subprocess
import sys
import tempfile
import venv

ROOT = os.path.dirname(os.path.abspath(__file__))
WINDOWS = platform.system() == "Windows"
PYINSTALLER = "pyinstaller>=6.10,<7"


def main():
    if platform.system() not in ("Windows", "Linux"):
        sys.exit("只支援在 Windows 或 Linux 打包")
    arch = {"amd64": "x64", "x86_64": "x64", "aarch64": "arm64"}.get(
        platform.machine().lower(), platform.machine().lower())
    name = "pcaicap-%s-%s" % (platform.system().lower(), arch)
    with tempfile.TemporaryDirectory() as tmp:
        env = os.path.join(tmp, "venv")
        venv.create(env, with_pip=True)
        py = os.path.join(env, "Scripts/python.exe" if WINDOWS else "bin/python")
        subprocess.check_call([py, "-m", "pip", "install", "-q", "--disable-pip-version-check", PYINSTALLER])
        entry = os.path.join(tmp, "launcher.py")
        with open(entry, "w") as f:
            f.write("import sys\nfrom pcaicap.__main__ import entry\nsys.exit(entry())\n")
        data = os.path.join(ROOT, "pcaicap", "models.json") + os.pathsep + "pcaicap"
        subprocess.check_call([
            py, "-m", "PyInstaller", "--onefile", "--console", "--clean", "--noconfirm", "--noupx",
            "--log-level", "WARN", "--name", name, "--paths", ROOT, "--add-data", data,
            "--distpath", os.path.join(ROOT, "dist"), "--workpath", os.path.join(tmp, "work"),
            "--specpath", tmp, entry], cwd=tmp)
    out = os.path.join(ROOT, "dist", name + (".exe" if WINDOWS else ""))
    print("完成：%s（%.1f MB）" % (out, os.path.getsize(out) / 1e6))


if __name__ == "__main__":
    main()
