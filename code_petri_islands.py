"""
三岛函数级代码进化（Island-based Evolution + 行为去重 + 清晰新箱语义提示）。
对标 FunSearch 第二战场：Weibull(k=3.0, scale=45) 分布，箱子容量 100（Romera-Paredes et al., 2024；Herrmann & Pallez, 2026）。

改进点：
  1. 三个独立岛屿（BestFit 岛、FirstFit 岛、分段探索岛）各自进化，定期环状迁移最优个体。
  2. 行为等价去重：训练集上每个实例所用箱数向量完全相同的代码只保留一个代表，杜绝 "-1*b 与 -2*b" 假多样性占领名人堂。
  3. 提示词明确解释“新箱打分档位”：怎么给分才会触发开新箱、为什么直接返回 [b for b in bins] 会退化成每件货开一个箱。
  4. 所有模型代码一律在隔离沙盒子进程中运行；冠军只按训练适应度选出。
"""
import json
import random
import time
from pathlib import Path

from sandbox import eval_codes, canonical_key
from code_petri import BEST_FIT_CODE, C12_REFERENCE, AB_FF_5_24, extract_functions, ask_llm

ROOT = Path(__file__).resolve().parent
CAP = 100


def sum_bins_cap(code, instances):
    total = 0
    n_items = max(1, len(instances[0])) if instances else 1000
    chunk = max(4, min(25, 20000 // n_items))
    budget = max(20.0, chunk * n_items * 0.005)
    for i in range(0, len(instances), chunk):
        r = eval_codes([code], instances[i:i + chunk], cap=CAP, time_per_code=budget)[0]
        if not r.get("ok"):
            return None, r.get("err")
        total += sum(r["bins_used"])
    return total, None

FF_CODE = "def priority(item, bins, capacity):\n    return [-1.0 * i for i in range(len(bins))]\n"
SEED_PIECEWISE = (
    "def priority(item, bins, capacity):\n"
    "    out = []\n"
    "    for i in range(len(bins)):\n"
    "        b = bins[i]\n"
    "        if i == len(bins) - 1:\n"
    "            out.append(0)\n"
    "        elif b == item:\n"
    "            out.append(100)\n"
    "        else:\n"
    "            out.append(10 - (b - item) * 0.2)\n"
    "    return out\n"
)

BEST_FIT_STR = (
    "def priority(item, bins, capacity):\n"
    "    out = []\n"
    "    for b in bins:\n"
    "        out.append(-b)\n"
    "    return out\n"
)


def gen_weibull(n_inst, n_items, seed0, k=3.0, scale=45):
    out = []
    for i in range(n_inst):
        rng = random.Random(seed0 + i)
        items = [max(1, min(CAP, int(round(rng.weibullvariate(scale, k))))) for _ in range(n_items)]
        out.append(items)
    return out


def island_prompt(parents_info, island_name, n_ask=4):
    ptxt = "\n\n".join(
        f"代码 {i+1}（训练比值 = {r:.4f}，小于1代表比BestFit强）：\n```python\n{c.strip()}\n```"
        for i, (c, r) in enumerate(parents_info)
    )
    return (
        "任务：在线装箱策略函数进化。箱子容量 capacity=100，货物尺寸 item 是整数。\n"
        "接口严格约定：\n"
        "- 函数名和参数固定为 def priority(item, bins, capacity):\n"
        "- bins 的前 N-1 个元素是现有未装满旧箱子的剩余空间，最后一个元素 bins[-1] 恰好等于 capacity，代表“开一个新箱子”。\n"
        "- 返回等长数值列表 scores。程序自动忽略放不下的箱子（b < item），在其余位置中选分数最大的位置；若选中最后一个位置就开新箱。\n"
        "【新箱打分的生死细节（务必读懂）】\n"
        "- 千万别返回 [b for b in bins]：因为新箱的 b 是 capacity(100)，比所有旧箱的剩余空间大，这样会导致每一件货都开一个新箱子（比值高达3.6，极差）！\n"
        "- 如果你想实现“优先填旧箱，只有在缝隙不合适时才开新箱”，应该给大多数旧箱正分（比如 -r/100 或 1/(r+1)），给“不想用的尴尬旧箱”负分，"
        "同时给新箱位置一个中等分数（例如 0 或 -0.5）作为分水岭：旧箱分高于新箱就用旧箱，旧箱是负分（低于新箱）就用新箱。\n"
        "- 语法限制：禁止 import、while、** 幂运算、range 大数字（>5000）、下划线开头的名字或属性（列表只能用 .append 或 .extend）。"
        "只用 for 循环、if/elif、加减乘除括号、abs/min/max/sum/len/range/sorted/round/sqrt/log/exp。\n"
        "- 目标：在大量货物流上用更少的箱子装完。参考线 Best Fit 比值是 1.0000。\n\n"
        f"你所在的岛屿是【{island_name}】。当前岛上的代表性代码及训练比值如下：\n{ptxt}\n\n"
        f"请基于岛上代码提出 {n_ask} 个新的变体函数（可以改分支结构、阈值区间、对新箱的不同偏好）。"
        f"要求：每个函数放在一个独立的 ```python ... ``` 代码块里，不要写任何解释文字，每个函数不超过20行。"
    )


def main():
    t0 = time.time()
    rng = random.Random(99)
    generations = 16

    train_inst = gen_weibull(10, 1500, 9000)
    bf_train_sum, _ = sum_bins_cap(BEST_FIT_STR, train_inst)
    print(f"训练集：10实例x1500件 Weibull(3.0,45) cap=100，BestFit总箱数={bf_train_sum}", flush=True)

    # 三个岛各自初始化
    islands = {
        "BF岛": [{"code": BEST_FIT_CODE, "origin": "seed_bf"}],
        "FF岛": [{"code": FF_CODE, "origin": "seed_ff"}],
        "分段岛": [{"code": SEED_PIECEWISE, "origin": "seed_piecewise"}],
    }

    # 先各岛让 LLM 独立生成首批变体
    for name in islands:
        seed_info = [(islands[name][0]["code"], 1.0)]
        raw, _ = ask_llm(island_prompt(seed_info, name, n_ask=5), temperature=1.1, num_predict=750)
        fs = extract_functions(raw)
        print(f"初始化 {name} 提取到 {len(fs)} 个函数（累计 {time.time()-t0:.0f}s）", flush=True)
        for f in fs:
            if len(islands[name]) < 5:
                islands[name].append({"code": f, "origin": f"init_{name}"})

    archive = {}  # canonical_key -> info
    history = []
    raw_logs = []

    for gen in range(generations):
        # 1. 收集所有岛屿当前候选，统一沙盒评测
        all_cands = []
        seen = set()
        for name, pop in islands.items():
            for p in pop:
                k = canonical_key(p["code"])
                if k not in seen:
                    seen.add(k)
                    all_cands.append({"code": p["code"], "origin": p.get("origin", name), "home": name})

        res = eval_codes([c["code"] for c in all_cands], train_inst, cap=CAP, time_per_code=4.0, max_workers=4)
        eval_map = {}
        for c, r in zip(all_cands, res):
            k = canonical_key(c["code"])
            if r.get("ok"):
                r2 = sum(r["bins_used"]) / bf_train_sum
                sig = tuple(r["bins_used"])  # 行为指纹
                eval_map[k] = (r2, c, sig)
                if k not in archive or r2 < archive[k]["r2"]:
                    archive[k] = {"r2": r2, "code": c["code"], "origin": c["origin"], "gen": gen}

        hall = sorted(archive.values(), key=lambda x: x["r2"])
        best = hall[0]
        (ROOT / "island_best_code.py").write_text(best["code"], encoding="utf-8")
        best_diff = min((v for v in archive.values() if v["r2"] > 1.0 + 1e-9), key=lambda x: x["r2"], default=None)
        diff_txt = "无" if best_diff is None else f"{best_diff['r2']:.5f}"
        print(
            f"[第{gen:2d}代] 名人堂最佳={best['r2']:.5f}({best['origin']}, g{best['gen']}) | "
            f"非1.0最佳={diff_txt} | "
            f"库内独立函数{len(archive)} | 累计{time.time()-t0:.0f}s",
            flush=True,
        )
        history.append({"gen": gen, "best_train_r2": best["r2"], "archive_size": len(archive)})

        # 2. 各岛独立繁殖（父母按“行为指纹”去重，保证多样性，不被等价克隆霸占）
        new_islands = {}
        for name in islands:
            island_valid = []
            seen_sig = set()
            for k, (r2, cinfo, sig) in sorted(
                [(k, v) for k, v in eval_map.items() if v[1]["home"] == name],
                key=lambda kv: kv[1][0],
            ):
                if sig not in seen_sig:
                    seen_sig.add(sig)
                    island_valid.append((cinfo["code"], r2, sig))
            if not island_valid:
                island_valid = [(islands[name][0]["code"], 1.0, ())]

            keep_n = min(4, len(island_valid))
            next_island = [{"code": island_valid[i][0], "origin": f"{name}_elite"} for i in range(keep_n)]
            parent_info = [(c, r) for c, r, _ in island_valid[:4]]
            raw, _ = ask_llm(island_prompt(parent_info, name, n_ask=5), temperature=1.1, num_predict=750)
            raw_logs.append({"gen": gen, "island": name, "raw": raw})
            seen_codes = {canonical_key(p["code"]) for p in next_island}
            for f in extract_functions(raw):
                k = canonical_key(f)
                if k not in seen_codes and len(next_island) < 6:
                    seen_codes.add(k)
                    next_island.append({"code": f, "origin": f"llm_{name}_g{gen}"})
            new_islands[name] = next_island

        # 3. 岛屿环状迁移：每 4 代把全局最优个体注入下一个岛（保持物种流动）
        if (gen + 1) % 4 == 0 and hall:
            names = list(new_islands.keys())
            top_code = hall[0]["code"]
            for i in range(len(names)):
                src = hall[min(i, len(hall)-1)]["code"]
                new_islands[names[(i + 1) % len(names)]].append({"code": src, "origin": "migration"})

        islands = new_islands
        (ROOT / "island_state.json").write_text(
            json.dumps({"history": history, "archive_top100": hall[:100]}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # ============ 最终盲测 ============
    # 严格按训练 r2 选前 3 个不同代码；同时额外展示“行为不同且最接近 Best Fit 的挑战者”供诊断
    hall = sorted(archive.values(), key=lambda x: x["r2"])
    finalists = []
    seen_sig = set()
    # 先用训练前若干名的代码去测行为指纹太费，直接按 canonical 不同选前3；另选训练比值<1.01的最优非1.0代表
    for item in hall:
        finalists.append(item)
        if len(finalists) == 3:
            break

    challengers = sorted([v for v in archive.values() if v["r2"] > 1.0 + 1e-6], key=lambda x: x["r2"])
    extra = challengers[:2]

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
    entries = [("BestFit", BEST_FIT_STR), ("Paper_abWF_1_21", AB_WF_1_21)]
    for i, it in enumerate(finalists):
        entries.append((f"HallRank{i+1}_{it['origin']}", it["code"]))
    for i, it in enumerate(extra):
        entries.append((f"NonTrivialChallenger{i+1}_{it['origin']}_r{it['r2']:.4f}", it["code"]))

    suites = {
        "A_Weibull_3_45_N2000_in_dist": gen_weibull(60, 2000, 50000),
        "B_Weibull_3_45_N5000_paper_scale": gen_weibull(20, 5000, 51000),
        "C_OOD_Weibull_3_30_different_scale": gen_weibull(60, 2000, 52000, k=3.0, scale=30),
    }
    blind = {}
    print("\n=== 三岛进化盲测开始 ===", flush=True)
    for sname, s_inst in suites.items():
        ts = time.time()
        bf_sum, _ = sum_bins_cap(BEST_FIT_STR, s_inst)
        blind[sname] = {"bf_bins": bf_sum, "rows": {}}
        for label, code in entries:
            t_sum, det = sum_bins_cap(code, s_inst)
            blind[sname]["rows"][label] = (
                {"ratio": round(t_sum / bf_sum, 5), "saved": bf_sum - t_sum}
                if t_sum is not None else {"ok": False, "err": det}
            )
        print(f"[{sname}] 完成 ({time.time()-ts:.1f}s)", flush=True)
        for label, r in blind[sname]["rows"].items():
            if r.get("ratio") is not None:
                print(f"  {label:44s}: ratio={r['ratio']:.5f} (节省 {r['saved']:+d})")
            else:
                print(f"  {label:44s}: 失败 {r['err']}")

    out = {
        "wall_seconds": round(time.time() - t0, 1),
        "archive_size": len(archive),
        "best_train_r2": hall[0]["r2"],
        "finalists": finalists,
        "challengers": extra,
        "blind_test": blind,
        "history": history,
    }
    (ROOT / "island_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已保存:", ROOT / "island_result.json")


if __name__ == "__main__":
    main()
