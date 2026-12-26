"""
函数级进化 v2：修复 v1 的三处实验设计缺陷：
  1. 取消 N=120 低保真粗筛（H1 效应导致 N=120 与 N=500 排名倒挂，粗筛会错杀 c12/ab 类策略）。
     所有去重后的独立候选直接在目标规模 N=500 训练集上评测。
  2. 不用 Best Fit 克隆体凑数；精英保留不覆盖 origin 血统字段。
  3. 建立跨代全局名人堂 archive，最终严格按训练集 r2 选出前 3 名不同代码参加盲测。
"""
import json
import random
import time
from pathlib import Path

from sandbox import eval_codes, canonical_key
from code_petri import (
    BEST_FIT_CODE, C12_REFERENCE, AB_FF_5_24, CAP, MODEL,
    gen_uniform_instances, sum_bins, extract_functions,
    ga_tweak_code, ask_llm, code_prompt,
)

ROOT = Path(__file__).resolve().parent


def main():
    t0 = time.time()
    rng = random.Random(2026)
    generations = 24
    max_pop = 14

    train_inst = gen_uniform_instances(20, 500, 7100)  # 目标训练规模：20 实例 x 500 件
    bf_train_sum, _ = sum_bins(BEST_FIT_CODE, train_inst)
    print(f"训练集：20 x 500 (Uniform(20,100), cap=150)，Best Fit 总箱数={bf_train_sum}", flush=True)

    archive = {}  # canonical_key -> {"r2", "code", "origin", "first_gen"}
    raw_logs = []
    history_all = []

    # 初始化种群
    raw, _ = ask_llm(code_prompt([(BEST_FIT_CODE, 1.0)], mode="explore", n_ask=8), temperature=1.05)
    raw_logs.append({"stage": "init", "raw": raw})
    inits = extract_functions(raw)
    pop = [{"code": BEST_FIT_CODE, "origin": "seed_bestfit"}]
    for f in inits:
        k = canonical_key(f)
        if k not in {canonical_key(p["code"]) for p in pop}:
            pop.append({"code": f, "origin": "llm_init"})
    # GA 数值变体丰富初始多样性（有界 for，绝不凑不满就死循环）
    for _ in range(40):
        if len(pop) >= 10:
            break
        c = ga_tweak_code(rng.choice(pop)["code"], rng)
        k = canonical_key(c)
        if k not in {canonical_key(p["code"]) for p in pop}:
            pop.append({"code": c, "origin": "ga_init"})

    for gen in range(generations):
        tg = time.time()
        # 去重（保证本代每个个体代码不同）
        uniq_pop = []
        seen = set()
        for p in pop:
            k = canonical_key(p["code"])
            if k not in seen:
                seen.add(k)
                uniq_pop.append(p)

        codes = [p["code"] for p in uniq_pop]
        res = eval_codes(codes, train_inst, cap=CAP, time_per_code=4.0, max_workers=4)

        cur_scored = []
        for p, r in zip(uniq_pop, res):
            k = canonical_key(p["code"])
            if r.get("ok"):
                r2 = sum(r["bins_used"]) / bf_train_sum
                cur_scored.append({"code": p["code"], "origin": p["origin"], "r2": r2})
                if k not in archive or r2 < archive[k]["r2"]:
                    archive[k] = {"r2": r2, "code": p["code"], "origin": p["origin"], "first_gen": gen}
            else:
                cur_scored.append({"code": p["code"], "origin": p["origin"], "r2": None, "err": r.get("err", "")})

        valid = sorted([x for x in cur_scored if x["r2"] is not None], key=lambda x: x["r2"])
        hall = sorted(archive.values(), key=lambda x: x["r2"])
        best_ever = hall[0]
        (ROOT / "best_evolved_function_v2.py").write_text(best_ever["code"], encoding="utf-8")

        ok_origins = {}
        for x in valid:
            ok_origins[x["origin"]] = ok_origins.get(x["origin"], 0) + 1

        history_line = {
            "gen": gen,
            "n_unique_tested": len(uniq_pop),
            "n_valid": len(valid),
            "gen_best_r2": round(valid[0]["r2"], 5) if valid else None,
            "best_ever_train_r2": round(best_ever["r2"], 5),
            "best_ever_origin": best_ever["origin"],
            "best_ever_gen": best_ever["first_gen"],
            "valid_origins": ok_origins,
        }
        history_all.append(history_line)
        if gen % 1 == 0:
            print(
                f"[第{gen:2d}代] 去重测试{len(uniq_pop):2d}个/有效{len(valid):2d}个 | 当代最佳={history_line['gen_best_r2']} "
                f"| 名人堂最佳={best_ever['r2']:.5f}({best_ever['origin']}, 第{best_ever['first_gen']}代) "
                f"| 耗时{time.time()-tg:.1f}s | 累计{time.time()-t0:.0f}s",
                flush=True,
            )

        # 繁殖：精英保留 3 个（不覆盖 origin），从名人堂前 8 名里取样做父母（避免只盯一个局部最优）
        next_pop = [{"code": x["code"], "origin": x["origin"]} for x in valid[:3]]
        seen_next = {canonical_key(x["code"]) for x in next_pop}

        hall_parents = [(x["code"], x["r2"]) for x in hall[:6]]
        if not hall_parents:
            hall_parents = [(BEST_FIT_CODE, 1.0)]

        raw_a, _ = ask_llm(code_prompt(hall_parents[:3], mode="exploit", n_ask=5), temperature=0.95)
        raw_b, _ = ask_llm(code_prompt(hall_parents[:5], mode="explore", n_ask=5), temperature=1.2)
        raw_logs.append({"gen": gen, "exploit_raw": raw_a, "explore_raw": raw_b})

        for tag, txt in (("llm_exploit", raw_a), ("llm_explore", raw_b)):
            for f in extract_functions(txt):
                k = canonical_key(f)
                if k not in seen_next and len(next_pop) < max_pop:
                    seen_next.add(k)
                    next_pop.append({"code": f, "origin": tag})

        # 少量 GA 代码常数扰动作为补充（标签 ga_code，如实记录）
        ga_added = 0
        for _ in range(30):
            if ga_added >= 3 or len(next_pop) >= max_pop:
                break
            base_c = rng.choice(hall[:6])["code"] if hall else BEST_FIT_CODE
            c = ga_tweak_code(base_c, rng)
            k = canonical_key(c)
            if k not in seen_next:
                seen_next.add(k)
                next_pop.append({"code": c, "origin": "ga_code"})
                ga_added += 1

        pop = next_pop
        (ROOT / "code_v2_state.json").write_text(
            json.dumps({"history": history_all, "archive_top50": hall[:50], "raw_llm": raw_logs}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # ============ 最终盲测：严格从全局名人堂按训练分取前 3 名不同代码 ============
    hall = sorted(archive.values(), key=lambda x: x["r2"])
    finalists = []
    for item in hall:
        if all(canonical_key(item["code"]) != canonical_key(f["code"]) for f in finalists):
            finalists.append(item)
        if len(finalists) == 3:
            break

    print("\n=== 盲测开始（决赛代表严格按训练 r2 从全局名人堂选出） ===", flush=True)
    entries = [
        ("BestFit", BEST_FIT_CODE),
        ("FunSearch_c12", C12_REFERENCE),
        ("Paper_abFF_5_24", AB_FF_5_24),
    ] + [(f"Rank{i+1}_{it['origin']}_gen{it['first_gen']}", it["code"]) for i, it in enumerate(finalists)]

    suites = {
        "A_in_dist_N500": gen_uniform_instances(500, 500, 80000),
        "B_in_dist_N120": gen_uniform_instances(500, 120, 81000),
        "C_scale_N2000": gen_uniform_instances(120, 2000, 82000),
        "D_OOD_uniform_15_90": gen_uniform_instances(200, 500, 83000, 15, 90),
        "E_OOD_uniform_30_110": gen_uniform_instances(200, 500, 84000, 30, 110),
    }

    blind = {}
    for sname, s_inst in suites.items():
        ts = time.time()
        bf_sum, _ = sum_bins(BEST_FIT_CODE, s_inst)
        blind[sname] = {"bf_bins": bf_sum, "rows": {}}
        for label, code in entries:
            t_sum, det = sum_bins(code, s_inst)
            if t_sum is None:
                blind[sname]["rows"][label] = {"ok": False, "err": det}
            else:
                blind[sname]["rows"][label] = {
                    "ratio": round(t_sum / bf_sum, 5),
                    "saved_bins": bf_sum - t_sum,
                }
        print(f"  [完成] {sname} 耗时 {time.time()-ts:.1f}s", flush=True)
        for label, r in blind[sname]["rows"].items():
            if r.get("ratio") is not None:
                print(f"    {label:30s}: ratio={r['ratio']:.5f} (节省 {r['saved_bins']:+d})")
            else:
                print(f"    {label:30s}: 失败 {r['err']}")

    final = {
        "model": MODEL,
        "wall_seconds": round(time.time() - t0, 1),
        "train_champions_top3": finalists,
        "blind_test": blind,
        "archive_size": len(archive),
        "best_ever_train_r2": hall[0]["r2"],
    }
    (ROOT / "code_evolution_v2_result.json").write_text(
        json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n全部完成！总耗时 {final['wall_seconds']}s，共进化出 {len(archive)} 个不同有效函数。")
    print("保存位置:", ROOT / "code_evolution_v2_result.json")


if __name__ == "__main__":
    main()
