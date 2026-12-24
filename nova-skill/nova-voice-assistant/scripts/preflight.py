"""NOVA preflight: can this computer run NOVA, and which modes?

Read-only. Standard library only. Opens no files and makes no network calls (the port check
only tries to bind 127.0.0.1:8765 and lets go at once).
Prints a short report, then the same facts as JSON on the last line.
"""

import json
import os
import platform
import shutil
import socket
import subprocess
import sys

PORT = 8765
CLOUD_DISK_GB = 0.5  # Kokoro + Piper voices (~260 MB) plus room for the app
OFFLINE_DISK_GB = 5.0  # + Whisper (~550 MB) and Qwen 4-bit (~3 GB)
OFFLINE_RAM_GB = 16  # recommended for offline mode next to a browser


def memory_gb():
    try:
        if sys.platform == "darwin":
            out = subprocess.run(
                ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5
            )
            return int(out.stdout.strip()) / 2**30
        if sys.platform.startswith("linux"):
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (OSError, ValueError, AttributeError, subprocess.SubprocessError):
        pass
    return None


def port_free(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def browser():
    if sys.platform == "darwin":
        for name in ("Google Chrome", "Brave Browser"):
            if os.path.isdir(f"/Applications/{name}.app"):
                return name
        return None
    for command in ("google-chrome", "google-chrome-stable", "chromium", "brave-browser"):
        if shutil.which(command):
            return command
    return None


def main():
    system = platform.system()
    machine = platform.machine().lower()
    apple_silicon = system == "Darwin" and machine in ("arm64", "aarch64")
    supported_os = system in ("Darwin", "Linux")
    home = os.path.expanduser("~")
    free_gb = shutil.disk_usage(home).free / 1e9
    ram = memory_gb()
    facts = {
        "os": system,
        "arch": machine,
        "apple_silicon": apple_silicon,
        "uv_installed": shutil.which("uv") is not None,
        "nova_installed": shutil.which("nova") is not None,
        "free_disk_gb": round(free_gb, 1),
        "memory_gb": round(ram, 1) if ram else None,
        "port_8765_free": port_free(PORT),
        "browser": browser(),
    }
    cloud_ok = supported_os and free_gb >= CLOUD_DISK_GB
    offline_ok = (
        apple_silicon and free_gb >= OFFLINE_DISK_GB and (ram is None or ram >= OFFLINE_RAM_GB)
    )
    facts["modes"] = {"gemini": cloud_ok, "groq": cloud_ok, "offline": offline_ok}

    yes = {True: "yes", False: "no"}
    chip = " (Apple Silicon)" if apple_silicon else ""
    print("NOVA preflight")
    print(f"  system      : {system} {machine}{chip}")
    if not supported_os:
        print("  !! NOVA supports macOS and Linux only (Windows: not supported)")
    print(f"  uv          : {'installed' if facts['uv_installed'] else 'missing (needed)'}")
    print(f"  nova        : {'installed' if facts['nova_installed'] else 'not installed yet'}")
    print(f"  free disk   : {free_gb:.1f} GB")
    print(f"  memory      : {f'{ram:.0f} GB' if ram else 'unknown'}")
    print(f"  port {PORT}   : {'free' if facts['port_8765_free'] else 'IN USE'}")
    print(f"  browser     : {facts['browser'] or 'no Chrome/Brave found (needed for the mic)'}")
    modes = facts["modes"]
    print(
        f"  modes       : Gemini {yes[modes['gemini']]}, Groq {yes[modes['groq']]},"
        f" offline {yes[modes['offline']]}"
    )
    if not offline_ok and apple_silicon:
        print(
            f"  note        : offline needs {OFFLINE_DISK_GB:.0f} GB free disk"
            f" and {OFFLINE_RAM_GB} GB memory"
        )
    print(json.dumps(facts))


if __name__ == "__main__":
    main()
