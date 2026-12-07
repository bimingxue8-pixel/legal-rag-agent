"""PyCharm 用的前端启动器：拉起 Vite 开发服务器（http://localhost:5173）。

PyCharm Community Edition 没有 Node.js / npm 运行配置，因此用这个纯标准库脚本
包一层，直接在 IDE 里以「Python」运行配置执行即可，日志同样显示在 Run 窗口。
脚本会自动定位 node.exe（含 WorkBuddy 内置版本），并在 5173 已被占用时拒绝重复启动。
"""
from __future__ import annotations

import glob
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

FRONTEND_DIR = Path(r"D:\trae_prj\trae_project1\frontend")
PORT = 5173


def find_node() -> str | None:
    found = shutil.which("node.exe") or shutil.which("node")
    if found:
        return found
    for candidate in (
        r"C:\Program Files\nodejs\node.exe",
        r"C:\Program Files (x86)\nodejs\node.exe",
    ):
        if os.path.isfile(candidate):
            return candidate
    pattern = os.path.expandvars(r"%USERPROFILE%\.workbuddy\binaries\node\versions\*\node.exe")
    versions = sorted(glob.glob(pattern), reverse=True)
    return versions[0] if versions else None


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def main() -> int:
    if port_in_use(PORT):
        print(f"[前端已在运行] http://localhost:{PORT} —— 直接刷新浏览器即可，无需重复启动。")
        print("如需改由 PyCharm 托管，请先停止占用该端口的进程，再重新运行本配置。")
        return 0

    node = find_node()
    vite_bin = FRONTEND_DIR / "node_modules" / "vite" / "bin" / "vite.js"
    if not node:
        print("[错误] 找不到 node.exe，请安装 Node.js 18+ 并加入 PATH。")
        return 1
    if not vite_bin.is_file():
        print(f"[错误] 缺少 {vite_bin}，请先在 {FRONTEND_DIR} 执行 npm install。")
        return 1

    print(f"[Node] {node}")
    print(f"[Vite] {vite_bin}")
    print(f"[访问] http://localhost:{PORT}   (/api 代理到后端 8000)", flush=True)
    # 显式监听双栈：Vite 默认只绑 ::1（IPv6），而后端 uvicorn 只绑 0.0.0.0（IPv4），
    # 浏览器把 localhost 解析成 127.0.0.1 时会出现 ERR_CONNECTION_REFUSED。
    proc = subprocess.Popen(
        [node, str(vite_bin), "--strictPort", "--host", "::"],
        cwd=str(FRONTEND_DIR),
    )
    try:
        return proc.wait()
    except KeyboardInterrupt:
        print("\n[停止] 正在关闭 Vite ...", flush=True)
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        return 0


if __name__ == "__main__":
    sys.exit(main())
