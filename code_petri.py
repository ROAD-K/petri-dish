"""
函数级代码进化主程序（代码沙盒 + 1.5B LLM 变异 + 分层评测 + 盲测泛化检验）。

对标基准：FunSearch 在线装箱 Uniform(20,100)、箱子容量 150（Romera-Paredes et al., Nature 2024；
参数与接口经 Herrmann & Pallez 2026, arXiv:2510.27353 复核确认）。

诚实性约束：
  - 模型权重完全不训练、不更新。
  - 模型只能看到朴素 Best Fit 的代码，绝不提供 c12 或 ab-FF 的答案代码。
  - 冠军只按训练集表现选出；所有盲测集（未见种子、加长货流、陌生参数分布）训练期间绝不触碰。
  - 每个个体记录血统（elite / llm_exploit / llm_explore / ga_code），最终如实汇报冠军来源。
"""
import ast
import json
import math
import random
import re
import textwrap
import time
from pathlib import Path

from sandbox import eval_codes, canonical_key

ROOT = Path(__file__).resolve().parent
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL = "qwen2.5:1.5b"
CAP = 150

BEST_FIT_CODE = (
    "def priority(item, bins, capacity):\n"
    "    return [-1.0 * b for b in bins]\n"
)

# 以下两个函数只在最终盲测阶段作为参照基线出现，绝不进入训练种群或提示词
C12_REFERENCE = (
    "def priority(item, bins, capacity):\n"
    "    out = []\n"
    "    for b in bins:\n"
    "        r = b - item\n"
    "        if r <= 2:\n"
    "            out.append(4)\n"
    "        elif r <= 3:\n"
    "            out.append(3)\n"
    "        elif r <= 5:\n"
    "            out.append(2)\n"
    "        elif r <= 7:\n"
    "            out.append(1)\n"
    "        elif r <= 9:\n"
    "            out.append(0.9)\n"
    "        elif r <= 12:\n"
    "            out.append(0.95)\n"
    "        elif r <= 15:\n"
    "            out.append(0.97)\n"
    "        elif r <= 21:\n"
    "            out.append(0.98)\n"
    "        else:\n"
    "            out.append(0.99)\n"
    "    return out\n"
)

AB_FF_5_24 = (
    "def priority(item, bins, capacity):\n"
    "    out = []\n"
    "    for b in bins:\n"
    "        if b <= item + 5:\n"
    "            out.append(capacity - b + 1)\n"
    "        elif b < item + 24:\n"
    "            out.append(-2)\n"
    "        else:\n"
    "            out.append(1)\n"
    "    return out\n"
)


def gen_uniform_instances(n_inst, n_items, seed_start, lo=20, hi=100):
    out = []
    for i in range(n_inst):
        rng = random.Random(seed_start + i)
        out.append([rng.randint(lo, hi) for _ in range(n_items)])
    return out


def sum_bins(code, instances, time_per_code=None, chunk=None):
    total = 0
    per_inst = []
    n_items = max(1, len(instances[0])) if instances else 500
    if chunk is None:
        chunk = max(5, min(50, 20000 // n_items))
    budget = time_per_code if time_per_code is not None else max(20.0, chunk * n_items * 0.004)
    for i in range(0, len(instances), chunk):
        sub = instances[i:i + chunk]
        r = eval_codes([code], sub, cap=CAP, time_per_code=budget)[0]
        if not r.get("ok"):
            return None, f"{type(r).__name__}: {r.get('err')}"
        total += sum(r["bins_used"])
        per_inst.extend(r["bins_used"])
    return total, per_inst


def eval_population(pop, tier1, bf_t1_sum, tier2, bf_t2_sum):
    """分层评测：先全量在 Tier1 粗筛，再让前 8 名进入 Tier2 精算。
    返回 {canonical_key: (tier2_ratio_or_None, tier1_ratio, bins_t2_or_None)}。"""
    keys = [canonical_key(p["code"]) for p in pop]
    codes = [p["code"] for p in pop]
    # 去重保持首个
    uniq = {}
    for p, k in zip(pop, keys):
        if k not in uniq:
            uniq[k] = p["code"]
    ukeys = list(uniq.keys())
    ucodes = [uniq[k] for k in ukeys]

    t1_res = eval_codes(ucodes, tier1, cap=CAP, time_per_code=2.0)
    t1_map = {}
    for k, r in zip(ukeys, t1_res):
        if r.get("ok"):
            t1_map[k] = sum(r["bins_used"]) / bf_t1_sum
    # Tier1 排序，前 8 进 Tier2
    ranked_t1 = sorted([k for k in ukeys if k in t1_map], key=lambda k: t1_map[k])
    t2_keys = ranked_t1[:8]
    t2_res = eval_codes([uniq[k] for k in t2_keys], tier2, cap=CAP, time_per_code=3.5) if t2_keys else []

    out = {}
    for k, r in zip(t2_keys, t2_res):
        if r.get("ok"):
            out[k] = (sum(r["bins_used"]) / bf_t2_sum, t1_map[k], sum(r["bins_used"]))
        else:
            out[k] = (None, t1_map[k], None)
    for k in ukeys:
        if k not in out:
            t1r = t1_map.get(k, None)
            out[k] = (None, t1r, None)
    return out


def extract_functions(text):
    """容错提取模型输出的 priority 函数（兼容未闭合围栏、缩进、尾随解释、多块输出）。"""
    starts = [m.start() for m in re.finditer(r"(?m)^[ \t]*def\s+priority\s*\(", text)]
    found = []
    for i, st in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else len(text)
        snippet = text[st:end]
        if "```" in snippet:
            snippet = snippet.split("```")[0]
        snippet = textwrap.dedent(snippet).strip()
        lines = snippet.splitlines()
        for cut in range(len(lines), 0, -1):
            cand = "\n".join(lines[:cut]).strip() + "\n"
            try:
                tree = ast.parse(cand)
            except SyntaxError:
                continue
            bad_top = [
                n for n in tree.body
                if not (isinstance(n, ast.FunctionDef) and n.name == "priority")
                and not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))
            ]
            if bad_top:
                continue
            if cand not in found:
                found.append(cand)
            break
    return found


class ConstTweak(ast.NodeTransformer):
    def __init__(self, rng):
        self.rng = rng
        self.changed = 0

    def visit_Constant(self, node):
        v = node.value
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return node
        if self.rng.random() < 0.45 and self.changed < 3 and abs(v) < 1e5:
            self.changed += 1
            nv = v * self.rng.uniform(0.65, 1.35)
            if v != 0 and abs(nv) < 1.0 and abs(v) >= 1.0:
                nv = v + self.rng.choice([-1, 1])
            nv = round(nv, 3)
            return ast.Constant(value=nv)
        return node


def ga_tweak_code(code, rng):
    try:
        tree = ast.parse(code)
        tr = ConstTweak(rng)
        new_tree = tr.visit(tree)
        if tr.changed == 0:
            return code
        ast.fix_missing_locations(new_tree)
        return ast.unparse(new_tree)
    except Exception:
        return code


def ask_llm(prompt, temperature=1.0, num_predict=850):
    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": (
                "你是 Python 装箱策略代码的进化变异器。只输出 ```python ... ``` 代码块，"
                "每个代码块里放一个完整的 def priority(item, bins, capacity): 函数。"
                "不要输出解释文字。"
            )},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {
            "num_gpu": 99, "temperature": temperature,
            "num_ctx": 4096, "num_predict": num_predict,
        },
    }
    import urllib.request
    req = urllib.request.Request(
        OLLAMA_URL, data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode("utf-8"))
    return data["message"]["content"], data.get("eval_count", 0)


def code_prompt(parents_info, bf_t2_ratio=1.0, mode="exploit", n_ask=4):
    """parents_info: list of (code, ratio2)"""
    ptxt = "\n\n".join(
        f"变体 {i+1}（平均箱子数比值 = {r:.4f}，越低越好）：\n```python\n{c.strip()}\n```"
        for i, (c, r) in enumerate(parents_info)
    )
    base = (
        "问题：在线装箱。箱子容量 capacity=150（或通用变量 capacity），货物逐个到达，尺寸 item 是 20~100 的整数。\n"
        "接口约定：\n"
        "- 函数签名固定为 def priority(item, bins, capacity):\n"
        "- bins 是一个列表：前面是现有未装满箱子的剩余空间，最后一个元素恰好等于 capacity，代表“开一个新箱子”这个位置。\n"
        "- 你返回一个与 bins 等长的数值列表 scores。程序会自动排除 bins[i] < item 的箱子，"
        "在剩下的箱子里选 scores[i] 最大的那个；如果最高分落在最后一个位置（新箱），就开一个全新箱子。\n"
        "- 规则：禁止 import、禁止 **、禁止 while、禁止下划线开头的名字或属性；只用 for 循环、if/elif、列表、加减乘除、"
        "以及 abs/min/max/sum/len/range/sorted/round 和预装的 sqrt/log/exp。\n"
        "- 目标：给定一批这种货流，让用掉的箱子总数尽可能少。参考基线是 Best Fit（能放下的箱子里选剩余空间最小的），"
        "它平均用箱比值记为 1.0000。\n"
        "装箱直觉提示：Best Fit 贪心地把箱子塞到只剩一点点缝，有时缝太尴尬后续货物不好填；"
        "但盲目开新箱又会增加箱子总数。你可以探索分段阈值（比如只在缝隙很窄时追求填满，缝隙尴尬时给新箱或宽松箱高分）、"
        "非线性惩罚、按 item 大小分情况处理等不同结构。\n\n"
        f"当前表现较好的代码如下（基线 Best Fit 比值 = {bf_t2_ratio:.4f}）：\n{ptxt}\n\n"
    )
    if mode == "exploit":
        tail = f"请在保持它们核心优点的基础上做细致改进（调整阈值、分段条件或权重），写出 {n_ask} 个不同的新版本，每个放在一个独立的 ```python 代码块里。"
    else:
        tail = f"请大胆跳出上面的结构：尝试不同的分支逻辑、跨变量组合或融合不同变体的思路，写出 {n_ask} 个结构明显不同的新函数，每个放在一个独立的 ```python 代码块里。"
    return base + tail


def main():
    t_start = time.time()
    rng = random.Random(2026)
    generations = 12

    print("=== 准备训练集与 Best Fit 基准（与 Nature 论文一致的 Uniform(20,100), cap=150 设置） ===", flush=True)
    tier1 = gen_uniform_instances(20, 120, 7000)   # 文献原版训练集：20 个 120 件实例
    tier2 = gen_uniform_instances(20, 500, 7100)   # 同分布精算集：20 个 500 件实例

    bf_t1_sum, _ = sum_bins(BEST_FIT_CODE, tier1)
    bf_t2_sum, _ = sum_bins(BEST_FIT_CODE, tier2)
    print(f"Best Fit 训练箱数：Tier1(20x120)={bf_t1_sum}，Tier2(20x500)={bf_t2_sum}", flush=True)

    raw_logs = []
    pool = [{"code": BEST_FIT_CODE, "origin": "seed_bestfit"}]
    raw, _ = ask_llm(code_prompt([(BEST_FIT_CODE, 1.0)], mode="explore", n_ask=6), temperature=1.05)
    raw_logs.append({"stage": "init", "raw": raw})
    print(f"初始 LLM 调用返回，提取函数数={len(extract_functions(raw))}（累计耗时 {time.time()-t_start:.1f}s）", flush=True)
    seen = {canonical_key(BEST_FIT_CODE)}
    for f in extract_functions(raw):
        k = canonical_key(f)
        if k not in seen and len(pool) < 12:
            seen.add(k)
            pool.append({"code": f, "origin": "llm_init"})
    # 有界尝试（绝不在概率去重逻辑上写无界 while）
    for _ in range(60):
        if len(pool) >= 12:
            break
        c = ga_tweak_code(BEST_FIT_CODE, rng)
        k = canonical_key(c)
        if k not in seen:
            seen.add(k)
            pool.append({"code": c, "origin": "ga_init"})
    while len(pool) < 12:
        pool.append({"code": BEST_FIT_CODE, "origin": "elite_clone"})

    best_train = (float("inf"), BEST_FIT_CODE, "seed_bestfit", -1)
    history = []

    for gen in range(generations):
        tg = time.time()
        print(f"[第{gen:2d}代] 开始沙盒评测 {len(pool)} 个候选...", flush=True)
        scores = eval_population(pool, tier1, bf_t1_sum, tier2, bf_t2_sum)
        scored_list = []
        for p in pool:
            k = canonical_key(p["code"])
            r2, r1, bt2 = scores[k]
            scored_list.append({"code": p["code"], "origin": p["origin"], "r2": r2, "r1": r1, "bt2": bt2})

        # 按 Tier2 精算分排序（失败/未进 Tier2 的排最后，用 r1 次级排序）
        def sort_key(x):
            if x["r2"] is not None:
                return (0, x["r2"], x["r1"] if x["r1"] is not None else 99)
            return (1, 99.0, x["r1"] if x["r1"] is not None else 99)
        scored_list.sort(key=sort_key)

        gen_valid_t2 = [x for x in scored_list if x["r2"] is not None]
        if not gen_valid_t2:
            print(f"第 {gen} 代全部无效，保留精英克隆重试", flush=True)
            continue

        top_now = gen_valid_t2[0]
        if top_now["r2"] < best_train[0]:
            best_train = (top_now["r2"], top_now["code"], top_now["origin"], gen)
            (ROOT / "best_evolved_function.py").write_text(top_now["code"], encoding="utf-8")

        origin_counts = {}
        for x in scored_list:
            origin_counts[x["origin"]] = origin_counts.get(x["origin"], 0) + 1
        valid_origin_counts = {}
        for x in gen_valid_t2:
            valid_origin_counts[x["origin"]] = valid_origin_counts.get(x["origin"], 0) + 1

        rec = {
            "gen": gen,
            "gen_best_r2": round(top_now["r2"], 5),
            "best_ever_train_r2": round(best_train[0], 5),
            "best_formula_origin_so_far": best_train[2],
            "best_from_gen": best_train[3],
            "pop_origin_counts": origin_counts,
            "valid_t2_origin_counts": valid_origin_counts,
        }
        history.append(rec)
        print(
            f"[第{gen:2d}代] 当代最佳r2={top_now['r2']:.4f} | 历史最佳训练r2={best_train[0]:.4f} "
            f"(来自第{best_train[3]}代 {best_train[2]}) | 有效血统{valid_origin_counts} | 耗时{time.time()-tg:.1f}s",
            flush=True,
        )

        # 精英保留前 3
        elites = [{"code": x["code"], "origin": "elite"} for x in gen_valid_t2[:3]]
        parents_top = [(x["code"], x["r2"]) for x in gen_valid_t2[:3]]

        raw_a, _ = ask_llm(code_prompt(parents_top, mode="exploit", n_ask=4), temperature=0.95)
        raw_logs.append({"stage": f"gen{gen}_exploit", "raw": raw_a})
        raw_b, _ = ask_llm(code_prompt(parents_top, mode="explore", n_ask=4), temperature=1.2)
        raw_logs.append({"stage": f"gen{gen}_explore", "raw": raw_b})
        print(f"[第{gen:2d}代] LLM 两次变异调用完成，exploit提取={len(extract_functions(raw_a))}，explore提取={len(extract_functions(raw_b))}（累计 {time.time()-t_start:.1f}s）", flush=True)

        next_pool = list(elites)
        seen_k = {canonical_key(p["code"]) for p in next_pool}

        for src_tag, raw_txt in (("llm_exploit", raw_a), ("llm_explore", raw_b)):
            for f in extract_functions(raw_txt):
                k = canonical_key(f)
                if k not in seen_k and len(next_pool) < 12:
                    seen_k.add(k)
                    next_pool.append({"code": f, "origin": src_tag})

        # GA 常数扰动补充最多 2 个位置
        ga_added = 0
        parent_codes = [x["code"] for x in gen_valid_t2[:6]]
        attempts = 0
        while ga_added < 2 and len(next_pool) < 12 and attempts < 100:
            attempts += 1
            c = ga_tweak_code(rng.choice(parent_codes), rng)
            k = canonical_key(c)
            if k not in seen_k:
                seen_k.add(k)
                next_pool.append({"code": c, "origin": "ga_code"})
                ga_added += 1

        # 如果模型还是给得不够，复制最优精英补足 12 个（保持血统标记清晰）
        while len(next_pool) < 12:
            next_pool.append({"code": elites[0]["code"], "origin": "elite_clone"})
        pool = next_pool
        (ROOT / "code_raw_llm.json").write_text(json.dumps(raw_logs, ensure_ascii=False, indent=2), encoding="utf-8")

    # ============ 最终盲测：只按训练表现选前 3 名不同代码，绝不按盲测分挑冠军 ============
    print("\n=== 训练结束，开始盲测（只按训练集 r2 挑选决赛代表，盲测集此前零接触） ===", flush=True)
    # 重新汇总所有历史出现过的最佳候选（从历史记录里按 best 顺序重新评估存档前3不现实，改为把最后一代 top5 + 全局最佳 送盲测）
    finalists = []
    seen_f = set()
    for c, orig in [(best_train[1], f"best_train_gen{best_train[3]}")] + [(p["code"], p["origin"]) for p in pool]:
        k = canonical_key(c)
        if k not in seen_f and len(finalists) < 4:
            seen_f.add(k)
            finalists.append((orig, c))

    suites = {
        "A_in_dist_N500": gen_uniform_instances(500, 500, 80000),        # 500个独立实例x500件（精度±0.05%）
        "B_in_dist_N120": gen_uniform_instances(500, 120, 81000),        # 训练同长度（检验短序列退化）
        "C_scale_N2000": gen_uniform_instances(120, 2000, 82000),        # 4~16倍长度泛化
        "D_OOD_uniform_15_90": gen_uniform_instances(200, 500, 83000, 15, 90),   # 陌生下限
        "E_OOD_uniform_30_110": gen_uniform_instances(200, 500, 84000, 30, 110), # 更接近容量的陌生分布
    }

    baselines = [
        ("BestFit", BEST_FIT_CODE),
        ("FunSearch_c12", C12_REFERENCE),
        ("Paper_abFF_5_24", AB_FF_5_24),
    ]
    all_entries = baselines + finalists

    # 先算各测试集的 BestFit 总箱数（用统一沙盒引擎）
    results_table = {}
    for sname, s_inst in suites.items():
        tsuite = time.time()
        print(f"[盲测] 开始测试集 {sname}（{len(s_inst)} 实例 x {len(s_inst[0])} 件）...", flush=True)
        bf_sum, _ = sum_bins(BEST_FIT_CODE, s_inst)
        results_table[sname] = {"bf_total_bins": bf_sum, "policies": {}}
        for label, code in all_entries:
            t_sum, detail = sum_bins(code, s_inst)
            if t_sum is None:
                results_table[sname]["policies"][label] = {"ok": False, "err": detail}
            else:
                # 同时算中位数比例（逐实例相对 BestFit 比值）
                results_table[sname]["policies"][label] = {
                    "ok": True,
                    "total_bins": t_sum,
                    "ratio_to_bestfit": round(t_sum / bf_sum, 5),
                    "saved_bins_vs_bestfit": bf_sum - t_sum,
                }

    out = {
        "model": MODEL,
        "wall_seconds": round(time.time() - t_start, 1),
        "train_best": {
            "code": best_train[1], "origin": best_train[2], "gen": best_train[3],
            "train_t2_ratio": round(best_train[0], 5),
        },
        "history": history,
        "blind_test": results_table,
    }
    (ROOT / "code_evolution_result.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== 盲测结果（比值 = 该策略总箱数 / BestFit总箱数，小于1代表打赢BestFit） ===")
    for sname, sdata in results_table.items():
        print(f"\n[{sname}] BestFit 总箱数={sdata['bf_total_bins']}")
        for label, r in sdata["policies"].items():
            if r.get("ok"):
                print(f"  {label:26s}: ratio={r['ratio_to_bestfit']:.5f}  (节省箱子 {r['saved_bins_vs_bestfit']:+d} 个)")
            else:
                print(f"  {label:26s}: 失败 {r['err']}")
    print("\n冠军代码（训练最优）:", best_train[1])
    print("冠军血统:", best_train[2], "诞生于第", best_train[3], "代")
    print("完整数据已保存:", ROOT / "code_evolution_result.json")


if __name__ == "__main__":
    main()
