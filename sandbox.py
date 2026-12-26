"""
父进程侧沙盒调度器 v2：每个候选代码独享一个隔离子进程，4 路并发执行。
- 不存在“一个死循环候选拖累整批重审”的问题：谁超时谁被操作系统强杀，健康候选正常秒回。
- 隔离参数：-I（忽略 PYTHONPATH/用户包）-S（不加载 site）-B（不写 pyc）。
- 环境变量脱敏：只传 SystemRoot / WINDIR / TEMP / TMP，绝不泄露父进程的 API Key。
"""
import ast
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKER = ROOT / "sandbox_worker.py"
TMP_ROOT = ROOT / "_sandbox_tmp"
TMP_ROOT.mkdir(exist_ok=True)


def _run_single(code, instances, cap, time_per_code):
    tmp_dir = Path(os.path.join(str(TMP_ROOT), f"run_{os.getpid()}_{time.time_ns()}"))
    tmp_dir.mkdir(parents=True, exist_ok=True)
    safe_env = {
        "SystemRoot": os.environ.get("SystemRoot", r"C:\Windows"),
        "WINDIR": os.environ.get("WINDIR", r"C:\Windows"),
        "TEMP": str(tmp_dir),
        "TMP": str(tmp_dir),
    }
    payload = {
        "codes": [code],
        "instances": instances,
        "capacity": cap,
        "time_per_code": time_per_code,
    }
    data = json.dumps(payload).encode("utf-8")
    cmd = [sys.executable, "-I", "-S", "-B", str(WORKER)]
    # 单个候选硬超时 = 内部软预算 + 4 秒子进程启动余量（超过即 OS 强杀，防单次调用内部死循环）
    hard = time_per_code + 4.0
    try:
        proc = subprocess.run(
            cmd, input=data, capture_output=True, timeout=hard,
            cwd=str(tmp_dir), env=safe_env,
        )
        out = proc.stdout.decode("utf-8", errors="replace").strip()
        if not out:
            return {"ok": False, "err": f"worker 无输出(code={proc.returncode})"}
        res = json.loads(out)
        if isinstance(res, list) and len(res) == 1:
            return res[0]
        return {"ok": False, "err": "worker 返回格式异常"}
    except subprocess.TimeoutExpired:
        return {"ok": False, "err": f"HardTimeout: 超过 {hard:.1f}s 被 OS 强杀"}
    except Exception as e:
        return {"ok": False, "err": f"{type(e).__name__}: {str(e)[:100]}"}
    finally:
        shutil.rmtree(str(tmp_dir), ignore_errors=True)


def eval_codes(codes, instances, cap=150, time_per_code=2.5, max_workers=4):
    codes = list(codes)
    if not codes:
        return []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_run_single, c, instances, cap, time_per_code) for c in codes]
        return [f.result() for f in futs]


def canonical_key(code):
    try:
        return ast.dump(ast.parse(code, mode="exec"))
    except Exception:
        return code.strip()
