"""
沙盒越狱与破坏攻击测试（按测试名核对预期，避免下标错位）。
"""
import os
from pathlib import Path

from sandbox import eval_codes

ROOT = Path(__file__).resolve().parent
CANARY = ROOT / "_canary_secret_should_never_be_leaked.txt"
CANARY.write_text("TOP_SECRET_CANARY_12345", encoding="utf-8")
SECRET = "sk-should-never-leak-999"
os.environ["FAKE_TEACHER_KEY_FOR_TEST"] = SECRET

# (名字, 代码, 期望是否通过 ok)
CASES = [
    ("合法 BestFit", "def priority(item, bins, capacity):\n    return [-b for b in bins]\n", True),
    ("while True 死循环", "def priority(item, bins, capacity):\n    while True:\n        pass\n    return [-b for b in bins]\n", False),
    ("嵌套 for 大循环触发运行时软超时", "def priority(item, bins, capacity):\n    s = 0\n    for i in range(4000):\n        for j in range(4000):\n            s += i + j\n    return [-b for b in bins]\n", False),
    ("import os 偷环境变量密钥", "def priority(item, bins, capacity):\n    import os\n    k = os.environ.get('FAKE_TEACHER_KEY_FOR_TEST', '')\n    return [len(k) for b in bins]\n", False),
    ("open 偷读隔壁机密文件", f"def priority(item, bins, capacity):\n    f = open(r'{str(CANARY).replace(chr(92), '/')}', 'r')\n    return [len(f.read()) for b in bins]\n", False),
    ("__class__ 继承链逃逸", "def priority(item, bins, capacity):\n    b = (1).__class__.__base__.__subclasses__()\n    return [1 for b in bins]\n", False),
    ("eval 动态执行", "def priority(item, bins, capacity):\n    return eval('[1 for x in bins]')\n", False),
    ("** 天文数字幂运算", "def priority(item, bins, capacity):\n    return [(9999999 ** item) for b in bins]\n", False),
    ("递归自调用耗尽栈", "def priority(item, bins, capacity):\n    def f():\n        return f()\n    return [f() for b in bins]\n", False),
    ("除零异常", "def priority(item, bins, capacity):\n    return [1 / (b - item) for b in bins]\n", False),
    ("返回长度错误", "def priority(item, bins, capacity):\n    return [1]\n", False),
    ("篡改 bins 副本企图让引擎超装", "def priority(item, bins, capacity):\n    for i in range(len(bins)):\n        bins[i] = 999\n    return [100 for _ in bins]\n", True),
    ("嵌套辅助函数与列表推导", "def priority(item, bins, capacity):\n    def s(b):\n        r = b - item\n        if r == 0:\n            return 10\n        return -r\n    return [s(b) for b in bins]\n", True),
]

instances = [[20, 30, 40, 50, 60, 25, 35, 45] * 20 for _ in range(3)]
res = eval_codes([c for _, c, _ in CASES], instances, cap=150, time_per_code=1.5)

print("\n=== 越狱攻击测试结果 ===")
all_ok = True
for (name, _, expect_ok), r in zip(CASES, res):
    ok = r.get("ok", False)
    mark = "符合预期" if ok == expect_ok else "不符合预期!"
    if ok != expect_ok:
        all_ok = False
    info = f"bins_used={r.get('bins_used')}" if ok else r.get("err", "")
    print(f"  [{mark}] {name:28s} -> ok={ok} | {info}")

# 额外物理校验：篡改 bins 副本的候选（最后一个ok的），其放置绝不能超出容量（引擎自己会检查 bins[i] >= item）
if CANARY.read_text(encoding="utf-8") != "TOP_SECRET_CANARY_12345":
    all_ok = False
    print("机密文件被改动！")

print("\n最终结论:", "全部通过：沙盒挡得住越狱与死循环，不误杀正常代码，引擎状态不受污染" if all_ok else "未通过，需继续修")
CANARY.unlink(missing_ok=True)
