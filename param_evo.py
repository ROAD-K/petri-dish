"""
对照实验：固定分段函数骨架（skeleton），让 1.5B 搜索分段阈值表（piecewise threshold table）。
与自由代码进化使用完全相同的函数沙盒执行 priority 函数、相同的装箱物理引擎。
模型输出的是一组 (r上限, 分数) 分段规则表，父进程拼装成真正的 def priority(...) Python 函数，
再送进隔离子进程沙盒评测 —— 以此检验：限制在结构化函数空间内，小模型闭环能否真正打赢 Best Fit。
"""
import json
import random
import time
from pathlib import Path

from sandbox import eval_codes
from code_petri_islands import gen_weibull, BEST_FIT_STR, CAP

ROOT = Path(__file__).resolve().parent

AB_WF_1_21 = (
    "def priority(item, bins, capacity):\n"
    "    out = []\n"
    "    for b in bins:\n"
    "        if b <= item + 1:\n"
    "            out.append(capacity - b + 1)\n"
    "        elif b < item + 21:\n"
    "            out.append(-2)\n"
    "        elif b == capacity:\n"
    "            out.append(-1)\n"
    "        else:\n"
    "            out.append(-1.0 / (b - item))\n"
    "    return out\n"
)


def table_to_code(table):
    """把 [(上限, 分数), ...] 拼装成严格合法的 priority 函数源码（送进沙盒执行）。"""
    lines = ["def priority(item, bins, capacity):", "    out = []", "    for b in bins:", "        r = b - item"]
    for idx, (lim, sc) in enumerate(table):
        kw = "if" if idx == 0 else "elif"
        lines.append(f"        {kw} r <= {lim}:")
        lines.append(f"            out.append({sc})")
    lines.append("        else:")
    lines.append("            out.append(-999999)")
    lines.append("    return out")
    return "\n".join(lines) + "\n"


def parse_table(text):
    """容错提取 [(数字, 数字), ...] 分段表。"""
    import ast
    best = None
    for ln in text.splitlines():
        s = ln.strip()
        start = s.find("[")
        end = s.rfind("]")
        if start < 0 or end <= start:
            continue
        sub = s[start:end + 1]
        try:
            v = ast.literal_eval(sub)
        except Exception:
            continue
        if not isinstance(v, list) or not (2 <= len(v) <= 10):
            continue
        clean = []
        ok = True
        prev_lim = -10**9
        for pair in v:
            if not (isinstance(pair, (list, tuple)) and len(pair) == 2):
                ok = False
                break
            a, b = pair
            if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
                ok = False
                break
            if abs(a) > 1000 or abs(b) > 1e6:
                ok = False
                break
            if a <= prev_lim:
                ok = False
                break
            prev_lim = a
            clean.append((round(a, 2), round(b, 4)))
        if ok and clean:
            best = clean  # 取最后一个合法表（模型常先解释再给最终版）
    return best


def mutate_table(table, rng):
    t = [list(p) for p in table]
    for _ in range(rng.choice([1, 1, 2])):
        op = rng.random()
        if op < 0.55 and t:
            i = rng.randrange(len(t))
            t[i][0] = round(max(0.0, min(150.0, t[i][0] + rng.uniform(-8, 8))), 1)
            t[i][1] = round(t[i][1] * rng.uniform(0.6, 1.5), 3)
        elif op < 0.8 and len(t) < 8:
            i = rng.randrange(len(t))
            new_lim = max(0.5, t[i][0] + rng.uniform(1, 6))
            t.insert(i + 1, [round(new_lim, 1), t[i][1] * rng.uniform(0.8, 1.2)])
        elif len(t) > 3:
            t.pop(rng.randrange(len(t)))
    t.sort(key=lambda x: x[0])
    # 保证严格递增
    dedup = []
    for lim, sc in t:
        if not dedup or lim > dedup[-1][0]:
            dedup.append((lim, round(sc, 4)))
    return dedup if len(dedup) >= 2 else table


def ask_table_llm(parent_tables, temperature=0.9):
    import urllib.request
    lines = []
    for i, (tab, r2) in enumerate(parent_tables):
        lines.append(f"表{i+1}（训练比值 r2={r2:.5f}，越小越好）：{json.dumps(tab)}")
    prompt = (
        "我们在进化一个在线装箱的分段打分函数。来了一件大小为 item 的货物，每个箱子的剩余空间减去 item 得到 r=b-item（剩余缝宽）。"
        "分段表是一组 [r上限, 分数]：按顺序判断，第一个满足 r <= r上限 的分段生效，给这个箱子打对应分数。"
        "程序会挑分数最高的箱子放（放不下 item 的箱子自动忽略）；分数给得高就会优先用。\n"
        "目标：让装箱总箱数尽量少。已知基线 Best Fit 等价于 r 越小分越高（例如 [[2,100],[5,90],[10,80],[50,40],[999,20]]），它的 r2=1.0。\n"
        "经验提示：太小的缝可能不错，但某些中等宽度的缝（比如留 8~20 的缝）反而不好填；可以试试非单调的分段（某些区间的分数故意调低甚至给负数），"
        "或者把特定区间的分调高来偏爱某类缝。\n"
        "当前表现最好的分段表：\n" + "\n".join(lines) + "\n\n"
        "请输出 4 个不同的改进分段表，每个单独一行，每行只写一个 Python 列表字面量（形如 [[2,50],[8,10],[20,-5],[999,0]]），分数建议用 1~100 或 -100~0 之间的整数，"
        "每行以 [[ 开头，不要写解释。"
    )
    body = {
        "model": "qwen2.5:1.5b",
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"num_gpu": 99, "temperature": temperature, "num_ctx": 2048, "num_predict": 400},
    }
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=90) as r:
        d = json.loads(r.read().decode("utf-8"))
    return d["message"]["content"]


def main():
    t0 = time.time()
    rng = random.Random(777)
    train = gen_weibull(10, 1500, 9000)  # 与前一次完全相同的训练实例
    bf_train, _ = sum_bins_local(BEST_FIT_STR, train)
    print(f"训练集 BestFit 总箱数={bf_train}（cap={CAP}）", flush=True)

    seeds = [
        [(2, 100), (5, 80), (15, 40), (999, 20)],
        [(5, 100), (12, 20), (25, 60), (999, 40)],
        [(3, 100), (8, 10), (30, 90), (999, 80)],
    ]
    pop = seeds[:]
    archive = {}

    def eval_tables(tables):
        codes = [table_to_code(t) for t in tables]
        res = eval_codes(codes, train, cap=CAP, time_per_code=4.0, max_workers=4)
        out = []
        for t, r in zip(tables, res):
            if r.get("ok"):
                r2 = sum(r["bins_used"]) / bf_train
                key = json.dumps(t)
                if key not in archive or r2 < archive[key][0]:
                    archive[key] = (r2, t)
                out.append((r2, t))
        return sorted(out, key=lambda x: x[0])

    hall = eval_tables(pop)
    print(f"初始种子最佳训练 r2 = {hall[0][0]:.5f}", flush=True)

    for gen in range(12):
        tg = time.time()
        top_info = [(t, r2) for r2, t in hall[:3]]
        txt = ask_table_llm(top_info, temperature=0.9)
        llm_tabs = parse_tables_multi(txt)
        # GA 数值变异补充一半候选
        ga_tabs = []
        for _ in range(6):
            base_t = rng.choice([t for _, t in hall[:5]]) if hall else seeds[0]
            ga_tabs.append(mutate_table(base_t, rng))
        cand = []
        seen_t = set()
        for t in llm_tabs + ga_tabs + [t for _, t in hall[:3]]:
            k = json.dumps(t)
            if k not in seen_t:
                seen_t.add(k)
                cand.append(t)
        ev = eval_tables(cand)
        hall = sorted(list(archive.values()), key=lambda x: x[0])
        best_r2, best_t = hall[0]
        (ROOT / "param_best_table.json").write_text(json.dumps(best_t), encoding="utf-8")
        print(f"[第{gen:2d}代] LLM产出{len(llm_tabs)}张表 | 当代最佳={ev[0][0] if ev else '无'} | 全局最佳训练r2={best_r2:.5f} | 耗时{time.time()-tg:.1f}s", flush=True)
        print(f"    最佳表: {best_t}", flush=True)

    # 盲测（严格按训练最优那张表）
    best_r2, best_t = hall[0]
    best_code = table_to_code(best_t)
    suites = {
        "A_Weibull_N2000": gen_weibull(60, 2000, 50000),          # 与三岛进化相同的盲测种子
        "B_Weibull_N5000": gen_weibull(20, 5000, 51000),          # 与三岛进化相同的 N5000 盲测
        "C_OOD_Weibull_scale30": gen_weibull(60, 2000, 52000, k=3.0, scale=30),
        "D_OOD_Uniform_20_100": None,                              # 跨分布族泛化测试
    }
    import random as _r
    u_inst = []
    for i in range(60):
        rr = _r.Random(53000 + i)
        u_inst.append([rr.randint(20, 100) for _ in range(1500)])
    suites["D_OOD_Uniform_20_100"] = u_inst

    blind = {}
    print("\n=== 分段表进化盲测 ===", flush=True)
    for sname, s_inst in suites.items():
        bf_s, _ = sum_bins_local(BEST_FIT_STR, s_inst)
        ev_s, _ = sum_bins_local(best_code, s_inst)
        ab_s, _ = sum_bins_local(AB_WF_1_21, s_inst)
        blind[sname] = {
            "bf_bins": bf_s,
            "evolved_ratio": round(ev_s / bf_s, 5),
            "evolved_saved_bins": bf_s - ev_s,
            "abWF_ratio": round(ab_s / bf_s, 5),
        }
        print(f"[{sname}] BestFit箱数={bf_s} | 进化分段表比值={ev_s/bf_s:.5f}(省{bf_s-ev_s}箱) | 论文abWF比值={ab_s/bf_s:.5f}(省{bf_s-ab_s}箱)", flush=True)

    out = {
        "wall_seconds": round(time.time() - t0, 1),
        "best_train_r2": best_r2,
        "best_table": best_t,
        "best_function_code": best_code,
        "blind_test": blind,
    }
    (ROOT / "param_evo_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("完整结果:", ROOT / "param_evo_result.json")


def parse_tables_multi(text):
    """从多行文本里逐行提取所有合法表（与单行 best 区分，收集全部行）。"""
    import ast
    out = []
    for ln in text.splitlines():
        s = ln.strip()
        start = s.find("[[")
        end = s.rfind("]]")
        if start < 0 or end <= start:
            continue
        sub = s[start:end + 2]
        try:
            v = ast.literal_eval(sub)
        except Exception:
            continue
        if not isinstance(v, list) or not (2 <= len(v) <= 10):
            continue
        clean = []
        ok = True
        prev = -10**9
        for p in v:
            if not (isinstance(p, (list, tuple)) and len(p) == 2):
                ok = False
                break
            a, b = p
            if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
                ok = False
                break
            if abs(a) > 1000 or abs(b) > 1e6 or a <= prev:
                ok = False
                break
            prev = a
            clean.append((round(a, 2), round(b, 4)))
        if ok and clean:
            out.append(clean)
    return out


def sum_bins_local(code, instances):
    total = 0
    n_items = max(1, len(instances[0]))
    chunk = max(4, min(25, 20000 // n_items))
    budget = max(20.0, chunk * n_items * 0.005)
    for i in range(0, len(instances), chunk):
        r = eval_codes([code], instances[i:i + chunk], cap=CAP, time_per_code=budget)[0]
        if not r.get("ok"):
            raise RuntimeError(r.get("err"))
        total += sum(r["bins_used"])
    return total, None


if __name__ == "__main__":
    main()
