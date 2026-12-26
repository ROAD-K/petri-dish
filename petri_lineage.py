"""
对照实验：隔离“变异算子”这一个变量。
两组共享：初始种群、种群大小、精英保留数、训练种子、代数。
唯一区别：
  - LLM 组：新个体只允许来自 Qwen2.5-1.5B 生成的公式（禁止程序改数字兜底）。
  - GA 组：新个体只允许来自程序正则替换数字（禁止模型参与）。
两组的冠军都只用训练集分数选出，最后才在未见的测试种子上盲测一次。
"""
import json
import random
import time
from pathlib import Path

import petri

ROOT = Path(__file__).resolve().parent


def main():
    t0 = time.time()
    rng = random.Random(42)
    train_seeds = list(range(10))              # 10 个训练种子
    test_seeds = list(range(10000, 10020))     # 20 个独立盲测种子
    pop_size = 8
    elite_n = 3
    generations = 10

    # 1. 生成唯一一份初始种群，两组共用
    human_tr = petri.eval_formula(petri.HUMAN_BASELINE, train_seeds)
    raw, _ = petri.ask_llm(petri.build_prompt([(human_tr, petri.HUMAN_BASELINE)], n_ask=14), temperature=1.0)
    inits = petri.parse_formulas(raw)
    common_init = [petri.HUMAN_BASELINE]
    for f in inits:
        if f not in common_init and len(common_init) < pop_size:
            common_init.append(f)
    while len(common_init) < pop_size:
        cand = petri.ga_mutate(rng.choice(common_init), rng, n=1)
        if cand not in common_init:
            common_init.append(cand)

    pop_llm = list(common_init)
    pop_ga = list(common_init)
    hist = []
    raw_llm_log = [{"gen": "init", "raw": raw, "parsed": inits}]
    best_val_llm = (-1.0, None)
    best_val_ga = (-1.0, None)

    print("共同初始种群:", json.dumps(common_init, ensure_ascii=False), flush=True)

    for gen in range(generations):
        sc_llm = sorted(((petri.eval_formula(f, train_seeds), f) for f in set(pop_llm)), reverse=True)
        sc_ga = sorted(((petri.eval_formula(f, train_seeds), f) for f in set(pop_ga)), reverse=True)

        if sc_llm[0][0] > best_val_llm[0]:
            best_val_llm = (sc_llm[0][0], sc_llm[0][1])
        if sc_ga[0][0] > best_val_ga[0]:
            best_val_ga = (sc_ga[0][0], sc_ga[0][1])

        # 平均个体适应度（含重复精英，按种群位置算）
        avg_llm = sum(petri.eval_formula(f, train_seeds) for f in pop_llm) / len(pop_llm)
        avg_ga = sum(petri.eval_formula(f, train_seeds) for f in pop_ga) / len(pop_ga)

        hist.append({
            "gen": gen,
            "llm_best_train": round(sc_llm[0][0], 1),
            "ga_best_train": round(sc_ga[0][0], 1),
            "llm_pop_unique": len({f for f in pop_llm}),
            "ga_pop_unique": len({f for f in pop_ga}),
        })
        print(
            f"[第{gen:2d}代] LLM组最佳训练分={sc_llm[0][0]:6.0f}(种群唯一数{len({f for f in pop_llm})}) | "
            f"GA组最佳训练分={sc_ga[0][0]:6.0f}(种群唯一数{len({f for f in pop_ga})})",
            flush=True,
        )

        # --- LLM 组繁殖：只允许 LLM 产物 + 精英保留，绝不用 GA 补公式 ---
        elite_llm = [f for _, f in sc_llm[:elite_n]]
        raw, _ = petri.ask_llm(petri.build_prompt(sc_llm[:4], n_ask=12), temperature=1.1)
        parsed_llm = petri.parse_formulas(raw)
        kids_llm = []
        for f in parsed_llm:
            if f not in elite_llm and f not in kids_llm:
                kids_llm.append(f)
        raw_llm_log.append({
            "gen": gen,
            "raw": raw,
            "parsed_valid": parsed_llm,
            "novel_count": len(kids_llm),
        })
        hist[-1]["llm_valid_total"] = len(parsed_llm)
        hist[-1]["llm_novel_count"] = len(kids_llm)
        next_llm = list(elite_llm)
        for f in kids_llm:
            if len(next_llm) < pop_size:
                next_llm.append(f)
        while len(next_llm) < pop_size:
            next_llm.append(elite_llm[0])  # 模型产不出新花样就复制精英，绝不偷塞 GA

        # --- GA 组繁殖：只允许正则改数字 + 相同的精英保留 ---
        elite_ga = [f for _, f in sc_ga[:elite_n]]
        next_ga = list(elite_ga)
        attempts = 0
        while len(next_ga) < pop_size and attempts < 300:
            attempts += 1
            cand = petri.ga_mutate(rng.choice(elite_ga), rng, n=rng.choice([1, 1, 2]))
            if cand not in next_ga:
                next_ga.append(cand)
        while len(next_ga) < pop_size:
            next_ga.append(elite_ga[0])

        pop_llm, pop_ga = next_llm, next_ga

    # 2. 最终盲测（冠军只按训练分数选，测试集直到此刻才碰）
    llm_best_expr = best_val_llm[1]
    ga_best_expr = best_val_ga[1]

    def run_test(expr):
        c = petri.compile_formula(expr)
        scores, max_tiles = [], []
        for s in test_seeds:
            sc, _, mt = petri.play_game(c, s)
            scores.append(sc)
            max_tiles.append(mt)
        s_sorted = sorted(scores)
        return {
            "formula": expr,
            "train_score": None,
            "test_mean": round(sum(scores) / len(scores), 1),
            "test_median": s_sorted[len(s_sorted) // 2],
            "test_max": max(scores),
            "test_min": min(scores),
            "max_tile": max(max_tiles),
            "games_ge_1024": sum(1 for x in max_tiles if x >= 1024),
            "scores": scores,
        }

    human_test = run_test(petri.HUMAN_BASELINE)
    llm_test = run_test(llm_best_expr)
    ga_test = run_test(ga_best_expr)
    llm_test["train_score"] = round(best_val_llm[0], 1)
    ga_test["train_score"] = round(best_val_ga[0], 1)
    human_test["train_score"] = round(human_tr, 1)

    out = {
        "wall_seconds": round(time.time() - t0, 1),
        "setup": "两组共享初始种群、pop_size=8、elite=3、10个训练种子；仅变异算子不同",
        "human_baseline": human_test,
        "llm_only_evolved": llm_test,
        "ga_only_evolved": ga_test,
        "history": hist,
    }
    (ROOT / "lineage_result.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (ROOT / "raw_llm_responses.json").write_text(
        json.dumps(raw_llm_log, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== 盲测决战结果（20 个未见种子） ===")
    print(json.dumps({k: v for k, v in out.items() if k != "history"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
