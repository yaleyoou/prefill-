#!/usr/bin/env python3
"""
PTY SSH bastion executor for running commands on target cluster nodes.
Reads all connection credentials exclusively from environment variables:
  BHS_HOST (e.g. bhs.hkust-gz.edu.cn)
  BHS_USER
  BHS_PASS
  BHS_SUBNET_PREFIX (default: 10.120.72.)
"""
import base64
import os
import pty
import select
import sys
import time


def run_remote(host_suffix: str, cmd: str, timeout: int = 120) -> tuple[int, str]:
    bhs_host = os.environ.get("BHS_HOST", "bhs.hkust-gz.edu.cn")
    user = os.environ["BHS_USER"]
    passwd = os.environ["BHS_PASS"]
    subnet = os.environ.get("BHS_SUBNET_PREFIX", "10.120.72.")

    target_ip = host_suffix if "." in host_suffix else f"{subnet}{host_suffix}"
    ssh_target = f"{user}/{target_ip}/any@{bhs_host}"

    pid, fd = pty.fork()
    if pid == 0:
        os.execvp(
            "ssh",
            [
                "ssh",
                "-tt",
                "-o",
                "StrictHostKeyChecking=no",
                "-o",
                "ServerAliveInterval=30",
                ssh_target,
            ],
        )

    b64 = base64.b64encode(cmd.encode("utf-8")).decode("ascii")
    payload = (
        f' echo "__BHS_""START__"; '
        f'echo "{b64}" | base64 -d | bash; '
        f'__rc=$?; echo "__BHS_""END__:$__rc"; exit\n'
    )

    buf = b""
    sent_login = False
    sent_pass = False
    sent_cmd = False
    deadline = time.time() + timeout
    exit_code = 1

    while time.time() < deadline:
        r, _, _ = select.select([fd], [], [], 0.5)
        if not r:
            continue
        try:
            chunk = os.read(fd, 65536)
        except OSError:
            break
        if not chunk:
            break
        buf += chunk
        text = buf.decode("utf-8", errors="replace")

        if not sent_login and ("login:" in text[-200:] or "Username:" in text[-200:]):
            os.write(fd, f"{user}\n".encode())
            sent_login = True
        elif sent_login and not sent_pass and ("Password:" in text[-200:] or "password:" in text[-200:]):
            os.write(fd, f"{passwd}\n".encode())
            sent_pass = True
        elif sent_pass and not sent_cmd and ("~]$" in text[-250:] or "~]#" in text[-250:] or "$ " in text[-80:]):
            os.write(fd, payload.encode())
            sent_cmd = True
        elif sent_cmd and "__BHS_END__:" in text:
            idx = text.rfind("__BHS_END__:")
            tail = text[idx + len("__BHS_END__:") :]
            if "\n" in tail or "\r" in tail:
                rc_str = tail.splitlines()[0].strip()
                try:
                    exit_code = int(rc_str)
                except ValueError:
                    exit_code = 1
                break

    try:
        os.close(fd)
    except OSError:
        pass
    try:
        os.waitpid(pid, 0)
    except OSError:
        pass

    full_text = buf.decode("utf-8", errors="replace")
    s_idx = full_text.find("__BHS_START__")
    e_idx = full_text.rfind("__BHS_END__:")
    if s_idx != -1 and e_idx != -1 and e_idx > s_idx:
        out = full_text[s_idx + len("__BHS_START__") : e_idx]
        # Strip leading newline from marker echo
        out = out.lstrip("\r\n")
    else:
        out = full_text
    return exit_code, out


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: bhs_exec.py <host_suffix_or_ip> <bash_cmd> [timeout_sec]", file=sys.stderr)
        sys.exit(2)
    h = sys.argv[1]
    c = sys.argv[2]
    t = int(sys.argv[3]) if len(sys.argv) > 3 else 120
    rc, out = run_remote(h, c, t)
    sys.stdout.write(out)
    sys.exit(rc)
