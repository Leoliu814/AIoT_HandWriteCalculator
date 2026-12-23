"""Pair a known, directly attached UnitV2. No passwords are used or persisted here."""

from pathlib import Path
import sys
import base64
import hashlib
import socket

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from device import KEYS, HOST, _pm, route_ready


def main():
    pm = _pm()
    if not route_ready():
        raise SystemExit("没有检测到 10.254.239.x 直连网卡。")
    with socket.create_connection((HOST, 22), timeout=5) as sock:
        transport = pm.Transport(sock)
        try:
            transport.start_client(timeout=6)
            key = transport.get_remote_server_key()
        finally:
            transport.close()
    fingerprint = base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip("=")
    keys = pm.HostKeys()
    if KEYS.is_file():
        keys.load(str(KEYS))
        if keys.check(HOST, key):
            print("设备已配对。")
            return
        raise SystemExit(
            "与已配对设备的指纹不符。若确实更换了设备，请先备份并移走 local/known_hosts。"
        )
    print(HOST, key.get_name(), "SHA256:" + fingerprint)
    ok = input("请核对指纹。确认是你直连的 UnitV2 后输入 YES 配对 > ")
    if ok != "YES":
        raise SystemExit("已取消。")
    keys.add(HOST, key.get_name(), key)
    KEYS.parent.mkdir(exist_ok=True)
    keys.save(str(KEYS))
    print("配对完成。")


if __name__ == "__main__":
    main()
