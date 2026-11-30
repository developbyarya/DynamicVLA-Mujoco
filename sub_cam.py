#!/usr/bin/env python3
"""
Subscriber ZeroMQ (SUB) untuk menerima dan menampilkan stream kamera wrist_cam dari sim.py.
Mendukung Windows dan Linux (X11 / Wayland).

Pemakaian:
  python sub_cam.py
  python sub_cam.py --addr tcp://127.0.0.1:5555 --topic wrist_cam
  python sub_cam.py --backend tk
"""
import argparse
import importlib.util
import json
import os
import signal
import struct
import sys
import threading
import time
from pathlib import Path

import zmq


class BackendInitError(RuntimeError):
    """Gagal menginisialisasi jendela backend GUI."""


def is_windows():
    return sys.platform == "win32"


def is_linux():
    return sys.platform.startswith("linux")


def has_display():
    """Cek apakah sesi grafis tersedia (hanya relevan di Linux)."""
    if not is_linux():
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _cv2_bundled_qt_platforms():
    """Kembalikan daftar file plugin platform Qt bawaan wheel opencv-python, atau None jika tidak ada."""
    spec = importlib.util.find_spec("cv2")
    if spec is None or not spec.origin:
        return None
    platforms_dir = Path(spec.origin).resolve().parent / "qt" / "plugins" / "platforms"
    if not platforms_dir.is_dir():
        return None
    return [p.name.lower() for p in platforms_dir.iterdir() if p.is_file()]


def configure_cv2_env():
    """Atur QT_QPA_PLATFORM di Linux Wayland agar wheel opencv-python tidak crash SIGABRT."""
    if not is_linux():
        return

    has_x11 = bool(os.environ.get("DISPLAY"))
    has_wayland = bool(os.environ.get("WAYLAND_DISPLAY"))
    platforms = _cv2_bundled_qt_platforms()

    if platforms is not None:
        has_qt_xcb = any("xcb" in name for name in platforms)
        has_qt_wayland = any("wayland" in name for name in platforms)
        if has_qt_xcb and not has_qt_wayland and has_x11:
            qpa = os.environ.get("QT_QPA_PLATFORM", "").strip().lower()
            if not qpa or qpa in ("wayland", "wayland-egl"):
                os.environ["QT_QPA_PLATFORM"] = "xcb"
    elif has_wayland and has_x11 and not os.environ.get("QT_QPA_PLATFORM"):
        os.environ["QT_QPA_PLATFORM"] = "wayland;xcb"


def _cv2_build_has_gui(build_info):
    """Deteksi dari cv2.getBuildInformation() apakah OpenCV dibangun dengan dukungan HighGUI."""
    gui_backends = ("win32", "gtk", "qt", "cocoa", "wayland", "carbon")
    in_gui = False
    gui_indent = 0
    saw_gui_section = False

    for line in build_info.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        indent = len(line) - len(line.lstrip())
        if not in_gui:
            if stripped.startswith("GUI:"):
                saw_gui_section = True
                in_gui = True
                gui_indent = indent
                val = stripped.split(":", 1)[1].strip().upper()
                if val in ("NONE", "NO"):
                    return False
                if val and any(k in val.lower() for k in gui_backends):
                    return True
            continue

        if indent <= gui_indent:
            break
        if ":" in stripped:
            key, val = stripped.split(":", 1)
            key_l = key.strip().lower()
            val_u = val.strip().upper()
            if "opengl" in key_l or "vtk" in key_l:
                continue
            if any(k in key_l for k in gui_backends) and val_u.startswith("YES"):
                return True

    return not saw_gui_section


def can_use_cv2():
    """Cek apakah backend OpenCV (cv2) siap dipakai untuk GUI."""
    if is_linux():
        if not has_display():
            return False, "DISPLAY/WAYLAND_DISPLAY tidak diset (sesi headless)"
        platforms = _cv2_bundled_qt_platforms()
        if platforms is not None:
            has_qt_xcb = any("xcb" in name for name in platforms)
            has_qt_wayland = any("wayland" in name for name in platforms)
            if has_qt_xcb and not has_qt_wayland and not os.environ.get("DISPLAY"):
                return False, "wheel opencv-python Qt membutuhkan X11/XWayland (DISPLAY tidak diset)"

    # Cek numpy sebelum import cv2 agar cv2 tidak mencetak pesan error ke stdout jika numpy belum ada
    if importlib.util.find_spec("numpy") is None:
        return False, "paket 'numpy' belum terpasang"

    configure_cv2_env()
    try:
        import cv2
        import numpy  # noqa: F401
    except (ImportError, OSError) as exc:
        return False, f"gagal import cv2/numpy ({exc})"

    try:
        if not _cv2_build_has_gui(cv2.getBuildInformation()):
            return False, "OpenCV terpasang tanpa dukungan GUI (mis. opencv-python-headless)"
    except Exception:
        pass

    return True, None


def can_use_tk():
    """Cek apakah backend Tkinter siap dipakai untuk GUI."""
    if is_linux() and not os.environ.get("DISPLAY"):
        return False, "Tkinter di Linux membutuhkan X11/XWayland (DISPLAY tidak diset)"
    try:
        import tkinter  # noqa: F401
    except (ImportError, OSError) as exc:
        return False, f"gagal import tkinter ({exc})"
    return True, None


def normalize_connect_addr(addr):
    """Normalisasi wildcard bind (tcp://*:port, tcp://0.0.0.0:port) agar valid untuk connect() di Windows & Linux."""
    addr = addr.strip()
    if addr.startswith("tcp://*:"):
        return "tcp://127.0.0.1:" + addr[len("tcp://*:"):]
    if addr.startswith("tcp://0.0.0.0:"):
        return "tcp://127.0.0.1:" + addr[len("tcp://0.0.0.0:"):]
    if addr.startswith("tcp://[::]:"):
        return "tcp://[::1]:" + addr[len("tcp://[::]:"):]
    return addr


def decode_frame(payload, topic_prefix):
    """Parse payload [topic ' '][4B meta_len][meta_json][rgb_bytes] -> (meta, rgb_bytes)."""
    if not payload.startswith(topic_prefix):
        raise ValueError("Payload tidak cocok dengan prefix topik")
    body = payload[len(topic_prefix):]
    if len(body) < 4:
        raise ValueError("Payload terlalu pendek (header meta_len hilang)")
    (meta_len,) = struct.unpack("!I", body[:4])
    meta_end = 4 + meta_len
    if len(body) < meta_end:
        raise ValueError("Payload terpotong pada metadata")
    meta = json.loads(body[4:meta_end].decode("utf-8"))
    rgb_bytes = body[meta_end:]
    w, h = int(meta["width"]), int(meta["height"])
    channels = int(meta.get("channels", 3))
    expected = w * h * channels
    if len(rgb_bytes) != expected:
        raise ValueError(
            f"Ukuran RGB tidak cocok: dapat {len(rgb_bytes)}B, ekspektasi {expected}B ({w}x{h}x{channels})"
        )
    return meta, rgb_bytes


def create_sub_socket(addr, topic, ctx=None):
    connect_addr = normalize_connect_addr(addr)
    if ctx is None:
        ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.SUB)
    try:
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVHWM, 1)
        sock.setsockopt(zmq.CONFLATE, 1)
        if connect_addr.startswith("tcp://["):
            sock.setsockopt(zmq.IPV6, 1)
        prefix = f"{topic} ".encode("utf-8")
        sock.setsockopt(zmq.SUBSCRIBE, prefix)
        sock.connect(connect_addr)
    except zmq.ZMQError as exc:
        sock.close(linger=0)
        if is_windows() and connect_addr.startswith("ipc://"):
            raise RuntimeError(
                f"Endpoint '{connect_addr}' tidak didukung libzmq di Windows ({exc}). "
                "Gunakan TCP, misalnya --addr tcp://127.0.0.1:5555."
            ) from exc
        raise
    return sock, prefix


def install_signal_handlers(stop_event):
    """Pasang handler Ctrl+C/SIGTERM/SIGBREAK agar keluar bersih di Windows dan Linux."""
    prev = {}

    def _handle(signum, frame):
        if stop_event.is_set() and signum == signal.SIGINT:
            signal.default_int_handler(signum, frame)
        stop_event.set()

    sigs = [signal.SIGINT]
    for name in ("SIGTERM", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is not None:
            sigs.append(sig)

    for sig in sigs:
        try:
            prev[sig] = signal.signal(sig, _handle)
        except (OSError, ValueError):
            pass
    return prev


def restore_signal_handlers(prev):
    for sig, handler in prev.items():
        try:
            signal.signal(sig, handler)
        except (OSError, ValueError):
            pass


def run_cv2(sock, prefix, topic="wrist_cam", stop_event=None):
    configure_cv2_env()
    import cv2
    import numpy as np

    if stop_event is None:
        stop_event = threading.Event()

    win = topic
    last_size = (320, 240)
    try:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        placeholder = np.zeros((last_size[1], last_size[0], 3), dtype=np.uint8)
        cv2.putText(
            placeholder,
            f"{topic}: menunggu frame...",
            (16, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )
        cv2.resizeWindow(win, last_size[0], last_size[1])
        cv2.imshow(win, placeholder)
        cv2.waitKey(1)
    except cv2.error as exc:
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
        raise BackendInitError(f"OpenCV gagal membuka jendela GUI: {exc}") from exc

    last_t = None
    fps = 0.0
    was_visible = False
    try:
        while not stop_event.is_set():
            try:
                ready = sock.poll(timeout=15)
            except zmq.ZMQError as exc:
                if exc.errno == zmq.EINTR:
                    continue
                raise

            if ready:
                try:
                    payload = sock.recv(flags=zmq.NOBLOCK)
                except zmq.Again:
                    payload = None

                if payload is not None:
                    try:
                        meta, rgb_bytes = decode_frame(payload, prefix)
                    except (ValueError, struct.error, json.JSONDecodeError) as exc:
                        print(f"[warn] Frame diabaikan: {exc}", file=sys.stderr, flush=True)
                    else:
                        w, h = int(meta["width"]), int(meta["height"])
                        rgb = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape(h, w, 3)
                        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

                        now = time.monotonic()
                        if last_t is not None:
                            dt = now - last_t
                            if dt > 0:
                                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)
                        last_t = now

                        label = f"t={meta['sim_time']:.2f}s  frame={meta['frame']}  {fps:.1f} fps"
                        cv2.putText(bgr, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
                        if (w, h) != last_size:
                            cv2.resizeWindow(win, w, h)
                            last_size = (w, h)
                        cv2.imshow(win, bgr)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break

            try:
                vis = cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE)
            except cv2.error:
                break
            if vis >= 1:
                was_visible = True
            elif was_visible or vis < 0:
                break
    finally:
        try:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
        except cv2.error:
            pass


def run_tk(sock, prefix, topic="wrist_cam", stop_event=None):
    import tkinter as tk

    if stop_event is None:
        stop_event = threading.Event()

    try:
        from PIL import Image, ImageTk
    except (ImportError, OSError):
        Image = None
        ImageTk = None

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise BackendInitError(f"Tkinter gagal membuka jendela GUI: {exc}") from exc

    root.title(f"{topic} (menunggu frame...)")
    label = tk.Label(root, text=f"{topic}: menunggu frame...", bg="black", fg="white", width=40, height=15)
    label.pack(fill=tk.BOTH, expand=True)

    state = {
        "photo": None,
        "size": None,
        "last_t": None,
        "fps": 0.0,
        "after_id": None,
        "closed": False,
        "use_pil": Image is not None and ImageTk is not None,
    }

    def close(_event=None):
        if state["closed"]:
            return
        state["closed"] = True
        if state["after_id"] is not None:
            try:
                root.after_cancel(state["after_id"])
            except tk.TclError:
                pass
            state["after_id"] = None
        try:
            root.destroy()
        except tk.TclError:
            pass

    def render_photo(w, h, rgb_bytes):
        if state["use_pil"]:
            try:
                img = Image.frombytes("RGB", (w, h), rgb_bytes)
                if state["photo"] is not None and state["size"] == (w, h):
                    state["photo"].paste(img)
                    return state["photo"], False
                photo = ImageTk.PhotoImage(img)
                state["photo"] = photo
                state["size"] = (w, h)
                return photo, True
            except (ImportError, OSError, tk.TclError):
                state["use_pil"] = False
                state["photo"] = None
                state["size"] = None

        ppm = f"P6 {w} {h} 255\n".encode("ascii") + rgb_bytes
        photo = tk.PhotoImage(data=ppm, format="PPM")
        state["photo"] = photo
        state["size"] = (w, h)
        return photo, True

    def poll_frame():
        state["after_id"] = None
        if state["closed"] or stop_event.is_set():
            close()
            return

        payload = None
        try:
            payload = sock.recv(flags=zmq.NOBLOCK)
        except zmq.Again:
            payload = None
        except zmq.ZMQError as exc:
            if exc.errno != zmq.EINTR:
                close()
                raise

        if payload is not None:
            try:
                meta, rgb_bytes = decode_frame(payload, prefix)
            except (ValueError, struct.error, json.JSONDecodeError) as exc:
                print(f"[warn] Frame diabaikan: {exc}", file=sys.stderr, flush=True)
            else:
                w, h = int(meta["width"]), int(meta["height"])
                photo, needs_config = render_photo(w, h, rgb_bytes)
                if needs_config:
                    label.configure(image=photo, text="", width=0, height=0)

                now = time.monotonic()
                if state["last_t"] is not None:
                    dt = now - state["last_t"]
                    if dt > 0:
                        state["fps"] = 0.9 * state["fps"] + 0.1 * (1.0 / dt) if state["fps"] > 0 else (1.0 / dt)
                state["last_t"] = now
                root.title(f"{topic} | t={meta['sim_time']:.2f}s | frame={meta['frame']} | {state['fps']:.1f} fps")

        if not state["closed"]:
            state["after_id"] = root.after(10, poll_frame)

    root.protocol("WM_DELETE_WINDOW", close)
    root.bind("<q>", close)
    root.bind("<Q>", close)
    root.bind("<Escape>", close)
    state["after_id"] = root.after(10, poll_frame)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        close()


def select_backend(requested):
    if requested == "cv2":
        ok, reason = can_use_cv2()
        if not ok:
            raise RuntimeError(f"Backend 'cv2' tidak tersedia: {reason}")
        return "cv2"

    if requested == "tk":
        ok, reason = can_use_tk()
        if not ok:
            raise RuntimeError(f"Backend 'tk' tidak tersedia: {reason}")
        return "tk"

    ok_cv2, reason_cv2 = can_use_cv2()
    if ok_cv2:
        return "cv2"

    ok_tk, reason_tk = can_use_tk()
    if ok_tk:
        return "tk"

    hint = (
        "Pasang 'pip install opencv-python numpy' atau gunakan Python dengan Tkinter."
        if is_windows()
        else "Pastikan DISPLAY/XWayland aktif dan pasang 'pip install opencv-python numpy' atau paket 'python3-tk'/'tk'."
    )
    raise RuntimeError(
        f"Tidak ada backend GUI yang tersedia.\n"
        f"  - cv2: {reason_cv2}\n"
        f"  - tk : {reason_tk}\n"
        f"{hint}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--addr", default="tcp://127.0.0.1:5555", help="endpoint ZMQ PUB yang dituju")
    ap.add_argument("--topic", default="wrist_cam", help="nama topik ZMQ SUB")
    ap.add_argument("--backend", choices=["auto", "cv2", "tk"], default="auto", help="backend tampilan")
    args = ap.parse_args()

    try:
        backend = select_backend(args.backend)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr, flush=True)
        return 1

    connect_addr = normalize_connect_addr(args.addr)
    if connect_addr != args.addr.strip():
        print(f"[info] Alamat '{args.addr}' dinormalisasi menjadi '{connect_addr}'", flush=True)

    stop_event = threading.Event()
    prev_signals = install_signal_handlers(stop_event)
    ctx = zmq.Context()
    sock = None
    try:
        sock, prefix = create_sub_socket(connect_addr, args.topic, ctx=ctx)
        print(f"Subscribed to {connect_addr} topic='{args.topic}' (backend={backend})", flush=True)
        if backend == "cv2":
            try:
                run_cv2(sock, prefix, topic=args.topic, stop_event=stop_event)
            except BackendInitError as exc:
                if args.backend != "auto":
                    raise
                ok_tk, reason_tk = can_use_tk()
                if not ok_tk:
                    raise RuntimeError(f"{exc}; fallback tk juga gagal: {reason_tk}") from exc
                print(f"[warn] {exc}; beralih ke backend 'tk'", file=sys.stderr, flush=True)
                run_tk(sock, prefix, topic=args.topic, stop_event=stop_event)
        else:
            run_tk(sock, prefix, topic=args.topic, stop_event=stop_event)
    except KeyboardInterrupt:
        pass
    except (RuntimeError, zmq.ZMQError) as exc:
        print(f"Error: {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        if sock is not None:
            sock.close(linger=0)
        ctx.term()
        restore_signal_handlers(prev_signals)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
