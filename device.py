"""Desktop-side UnitV2 transport. Uses a pinned SSH key and never opens a LAN service."""

import base64
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import socket
import tarfile
import threading
import time
import warnings

ROOT = Path(__file__).resolve().parent
KEYS = ROOT / "local" / "known_hosts"
HOST = "10.254.239.1"
REMOTE = "/home/m5stack/papermind"
FILES = [
    "edge.py",
    "unit_camera.py",
    "live.py",
    "papermind/__init__.py",
    "papermind/model.py",
    "papermind/sequence.py",
    "papermind/free.py",
    "papermind/groups.py",
    "papermind/recheck.py",
    "models/review.npz",
    "models/line.npz",
    "papermind/arithmetic.py",
    "models/glyphs.npz",
    "assets/plain-change.jpg",
    "assets/plain-order.jpg",
    "assets/plain-mistake.jpg",
    "assets/plain-right.jpg",
]

# On the factory firmware /dev/video0 is root:root 0660. Acquire it using only
# the system Python in isolated mode, then drop privileges BEFORE loading app code.
BOOT = """import os,pwd,sys,cv2
p=pwd.getpwnam('m5stack')
c=cv2.VideoCapture(0)
if c.isOpened():
    c.set(3,1280)
    c.set(4,720)
os.setgroups([])
os.setgid(p.pw_gid)
os.setuid(p.pw_uid)
if not c.isOpened():
    print('PM1 {"error":"camera_busy"}',flush=True)
    raise SystemExit(2)
os.chdir('/home/m5stack/papermind')
sys.path.insert(0,os.getcwd())
import edge
edge.main(c)
"""


BOOT_NATIVE = """import os,pwd,sys,cv2
p=pwd.getpwnam('m5stack')
fd=os.open('/dev/video0',os.O_RDWR|os.O_NONBLOCK)
os.setgroups([])
os.setgid(p.pw_gid)
os.setuid(p.pw_uid)
os.chdir('/home/m5stack/papermind')
sys.path.insert(0,os.getcwd())
import edge
edge.main(fd=fd)
"""


class DeviceError(Exception):
    pass


def _pm():
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Blowfish has been deprecated.*")
            import paramiko
        return paramiko
    except ImportError as e:
        raise DeviceError("当前 Python 缺少 paramiko，请用项目启动脚本运行") from e


def route_ready():
    # A UDP connect consults the routing table without sending packets.
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect((HOST, 22))
            return s.getsockname()[0].startswith("10.254.239.")
    except OSError:
        return False


def handshake(password):
    if not route_ready():
        raise DeviceError("未找到 UnitV2 直连网卡。请连接数据线，等待设备启动后重试")
    if not KEYS.exists():
        raise DeviceError("需要先用 tools/pair.py 配对设备")
    pm = _pm()
    client = pm.SSHClient()
    client.load_host_keys(str(KEYS))
    try:
        client.connect(
            HOST,
            username="m5stack",
            password=password,
            allow_agent=False,
            look_for_keys=False,
            timeout=4,
            banner_timeout=5,
            auth_timeout=6,
        )
    except pm.AuthenticationException as e:
        client.close()
        raise DeviceError("设备密码不匹配，请设置 PAPERMIND_DEVICE_PASSWORD") from e
    except pm.BadHostKeyException as e:
        client.close()
        raise DeviceError("UnitV2 身份与已配对设备不一致，已停止连接") from e
    except Exception as e:
        client.close()
        raise DeviceError("SSH 连接失败，请确认 UnitV2 已启动并可访问") from e
    return client


def transfer(client):
    """Sync only this project. BusyBox image has tar but no SFTP subsystem."""
    blob = io.BytesIO()
    digest = hashlib.sha256()
    by_path = {}
    with tarfile.open(fileobj=blob, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for rel in FILES:
            data = (ROOT / rel).read_bytes()
            digest.update(rel.encode() + b"\0" + data)
            by_path[rel] = hashlib.sha256(data).hexdigest()
            entry = tarfile.TarInfo(rel)
            entry.mode = 0o600
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))

    def hashes():
        _, stdout, _ = client.exec_command(
            "cd " + REMOTE + " && sha256sum " + " ".join(FILES), timeout=9
        )
        return {
            ln.split()[1]: ln.split()[0]
            for ln in stdout.read().decode().splitlines()
            if len(ln.split()) == 2
        }

    if hashes() != by_path:
        a, b, c = client.exec_command(
            "umask 077; mkdir -p " + REMOTE + " && cd " + REMOTE + " && tar xf -", timeout=15
        )
        a.write(blob.getvalue())
        a.channel.shutdown_write()
        if b.channel.recv_exit_status() != 0 or hashes() != by_path:
            raise DeviceError("板端文件校验失败，请检查可用空间和连接")
    return digest.hexdigest()[:10]


def password():
    # Factory default published by M5Stack. A changed password is only read from the environment.
    return os.environ.get("PAPERMIND_DEVICE_PASSWORD", "12345678")


class Board:
    def __init__(self):
        self.lock = threading.RLock()
        self.client = None
        self.channel = None
        self.camera = False
        self.info = {}
        self.buffer = b""

    def _read_image(self, length):
        if not isinstance(length, int) or not 12 <= length <= 2800000:
            raise DeviceError("预览帧长度异常")
        parts = bytearray(self.buffer[:length])
        self.buffer = self.buffer[length:]
        while len(parts) < length:
            data = self.channel.recv(length - len(parts))
            if not data:
                raise DeviceError("相机画面中断，请重新连接")
            parts.extend(data)
        if not parts.startswith(b"\xff\xd8"):
            raise DeviceError("相机帧格式异常")
        return bytes(parts)

    def _receive(self, timeout=12, auth=False, preview=False):
        end = time.monotonic() + timeout
        stderr = b""
        while time.monotonic() < end:
            while b"\n" in self.buffer:
                line, self.buffer = self.buffer.split(b"\n", 1)
                if line.startswith(b"PM1 "):
                    msg = json.loads(line[4:].decode())
                    if "error" in msg:
                        hint = "请先关闭占用相机的原厂预览或其他相机程序，再重试"
                        raise DeviceError(
                            hint
                            if msg["error"].startswith("camera")
                            else "设备处理失败，请重新连接"
                        )
                    if "jpegLength" in msg:
                        size = msg.pop("jpegLength")
                        if not preview:
                            raise DeviceError("预览数据顺序异常")
                        msg["jpeg"] = self._read_image(size)
                    return msg
            if self.channel.recv_stderr_ready():
                stderr = (stderr + self.channel.recv_stderr(4096))[-4096:]
                if b"PM_SUDO_REQUEST" in stderr and auth:
                    self.channel.sendall((password() + "\n").encode())
                    stderr = b""
                    auth = False
            if self.channel.recv_ready() or preview:
                chunk = self.channel.recv(131072)
                if not chunk:
                    raise DeviceError("UnitV2 会话已结束，请重新连接")
                self.buffer += chunk
                if len(self.buffer) > 1024 * 1024:
                    raise DeviceError("设备返回数据过大")
            elif self.channel.closed or self.channel.exit_status_ready():
                raise DeviceError("UnitV2 会话已结束，点击重新连接")
            else:
                time.sleep(0.008)
        raise DeviceError("UnitV2 响应超时，检查 USB 和相机占用后重试")

    def start(self, camera):
        with self.lock:
            self.close()
            try:
                self.client = handshake(password())
                revision = transfer(self.client)
                for boot in (BOOT_NATIVE, BOOT) if camera else (None,):
                    self.channel = self.client.get_transport().open_session(timeout=6)
                    self.channel.settimeout(8)
                    if camera:
                        command = (
                            "sudo -k -S -p PM_SUDO_REQUEST /usr/bin/python3 -I -B -u -c "
                            + shlex.quote(boot)
                        )
                    else:
                        command = "cd " + REMOTE + " && python3 -B -u edge.py"
                    self.channel.exec_command(command)
                    self.buffer = b""
                    self.info = self._receive(16, auth=camera)
                    if not self.info.get("nativeUnavailable"):
                        break
                    self.channel.close()
                if not self.info.get("ready") or self.info["uid"] == 0:
                    raise DeviceError("设备初始化失败")
                self.camera = camera
                self.info["revision"] = revision
                return self.info
            except Exception as exc:
                self.close()
                if isinstance(exc, DeviceError):
                    raise
                raise DeviceError("无法启动 UnitV2，请检查连接") from exc

    def call(self, op, **kwargs):
        with self.lock:
            if not self.channel or self.channel.closed:
                raise DeviceError("设备未连接，请重新连接")
            try:
                self.channel.sendall((json.dumps(dict(op=op, **kwargs)) + "\n").encode())
                return self._receive(preview=op == "preview")
            except Exception as exc:
                self.close()
                if isinstance(exc, DeviceError):
                    raise
                raise DeviceError("设备连接中断，请重新连接") from exc

    def close(self):
        with self.lock:
            if self.channel is not None:
                try:
                    self.channel.shutdown_write()
                    end = time.monotonic() + 1
                    while not self.channel.exit_status_ready() and time.monotonic() < end:
                        time.sleep(0.02)
                    self.channel.close()
                except Exception:
                    pass
            if self.client is not None:
                self.client.close()
            self.client, self.channel = None, None
            self.camera = False

    def pad(self, img, mode):
        with self.lock:
            if self.camera:
                raise DeviceError("请先关闭相机预览")
            if not self.channel or self.channel.closed or self.channel.exit_status_ready():
                self.start(False)
            import cv2

            encoded = base64.b64encode(cv2.imencode(".png", img)[1]).decode("ascii")
            try:
                return self.call("pad", ink=encoded, mode=mode)
            except DeviceError:
                # The board ends unused sessions after 15 seconds.
                if not route_ready():
                    raise
                self.start(False)
                return self.call("pad", ink=encoded, mode=mode)

    def selftest(self):
        with self.lock:
            info = self.start(False)
            try:
                rows = []
                for key, expression, expected, truth in (
                    ("change", "12-7", "5", None),
                    ("order", "128+36*2", "200", None),
                    ("mistake", "12*8", "96", False),
                    ("right", "36/4", "9", True),
                ):
                    obj = self.call("sample", key=key, mode="auto")
                    out = obj.get("outcome") or {}
                    passed = (
                        out.get("result") == expected
                        and out.get("correct") == truth
                        and obj.get("expression") == expression
                        and obj.get("answer") == {"mistake": "86", "right": "9"}.get(key, "")
                    )
                    rows.append(dict(key=key, ms=obj["ms"], passed=passed, outcome=out))
                return {"info": info, "rows": rows, "passed": all(row["passed"] for row in rows)}
            finally:
                self.close()
