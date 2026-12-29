#!/usr/bin/env python3
"""Zero-dependency local HTTP server for 100% offline Dikou Township sling-load planner."""
import http.server
import os
import socket
import socketserver
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PORT = int(os.environ.get("DIKOU_OFFLINE_PORT", "8499"))


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def log_message(self, fmt, *args):
        pass


def get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def main():
    os.chdir(ROOT)
    socketserver.TCPServer.allow_reuse_address = True
    httpd = socketserver.ThreadingTCPServer(("0.0.0.0", PORT), QuietHandler)
    lan_ip = get_lan_ip()
    url_local = f"http://127.0.0.1:{PORT}/"
    print("=" * 62)
    print("  建瓯市迪口镇 · 100% 离线吊运装卸点规划系统已启动")
    print(f"  本机电脑访问: {url_local}")
    if lan_ip != "127.0.0.1":
        print(f"  同热点手机/iPad 访问: http://{lan_ip}:{PORT}/")
    print("  全程无需外网/流量，山里无信号可用。按 Ctrl+C 停止服务。")
    print("=" * 62)
    threading.Timer(0.6, lambda: webbrowser.open(url_local)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止离线服务。")


if __name__ == "__main__":
    main()
