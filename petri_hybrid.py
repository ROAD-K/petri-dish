"""
第三组实验：混合进化（Hybrid LLM + GA）+ 容错解析层。
验证假设：模型的价值在于“语义/符号跳变”，程序的价值在于“数值微调”，
工程的关键是“解析层替模型擦屁股，而不是指望模型守规矩”。
与 petri_lineage.py 完全相同的训练种子(0~9)、盲测种子(10000~10019)、pop_size=8、elite=3、10代。
"""
import json
import re
import random
import time
from pathlib import Path

import petri

ROOT = Path(__file__).resolve().parent


def parse_formulas_tolerant(text):
    """允许模型照抄 `公式: xxx | 训练对局平均分: yyy` 格式，自动切出里面的合法公式。"""
    out = []
    for raw in text.splitlines():
        s = raw.strip()
        if s.lower() in ("python", "py", "text", "```", "```python", ""):
            continue
        # 只要包含合法变量的最长字符片段，逐个尝试编译
        runs = re.findall(r"[0-9a-zA-Z_+\-*/(). ]+", s)
        runs.sort(key=len, reverse=True)
        for r in runs:
            c = petri.compile_formula(r)
            if c is not None and c[0] not in out:
                out.append(c[0])
                break
    return out


def main():
    t0 = time.time()
    rng = random.Random(42)
    train_seeds = list(range(10))
    test_seeds = list(range(10000, 10020))
    pop_size = 8
    elite_n = 3
    generations = 10

    human_tr = petri.eval_formula(petri.HUMAN_BASELINE, train_seeds)
    # 用与之前相同的共同初始种群（取自 lineage 日志里的 8 条，保证起点一字不差）
    common_init = [
        "40*empty + 8*mono - 15*rough + 20*merge + 10*corner_e + 2*max_e",
        "40*empty + 8*mono - 15*rough - 20*merge + 10*corner_e - 2*max_e",
        "40*empty + 8*mono - 15*rough - 10*merge + 20*corner_e - 2*max_e",
        "40*empty + 8*mono + 15*rough - 20*merge + 10*corner_e + 2*max_e",
        "40*empty + 8*mono + 15*rough - 10*merge + 20*corner_e + 2*max_e",
        "40*empty + 8*mono + 20*rough - 20*merge + 10*corner_e - 2*max_e",
        "40*empty + 8*mono + 20*rough - 10*merge + 20*corner_e - 2*max_e",
        "40*empty + 8*mono - 25*rough + 20*merge + 10*corner_e + 2*max_e",
    ]
    pop = list(common_init)
    hist = []
    best_val = (-1.0, None)

    for gen in range(generations):
        scored = sorted(((petri.eval_formula(f, train_seeds), f) for f in set(pop)), reverse=True)
        if scored[0][0] > best_val[0]:
            best_val = (scored[0][0], scored[0][1])
        hist.append({"gen": gen, "best_train": round(scored[0][0], 1)})
        print(f"[第{gen:2d}代] 最佳训练均分={scored[0][0]:.1f}  最佳公式={scored[0][1]}", flush=True)

        elites = [f for _, f in scored[:elite_n]]
        raw, _ = petri.ask_llm(petri.build_prompt(scored[:4], n_ask=12), temperature=1.1)
        llm_kids = [f for f in parse_formulas_tolerant(raw) if f not in elites]
        rng.shuffle(llm_kids)

        next_pop = list(elites)
        # 前 3 个新位置优先给模型的结构跳变
        for f in llm_kids[:3]:
            if f not in next_pop and len(next_pop) < elite_n + 3:
                next_pop.append(f)
        # 剩余位置交给 GA 数值微调
        attempts = 0
        while len(next_pop) < pop_size and attempts < 300:
            attempts += 1
            cand = petri.ga_mutate(rng.choice([f for _, f in scored[:5]]), rng, n=rng.choice([1, 1, 2]))
            if cand not in next_pop:
                next_pop.append(cand)
        pop = next_pop

    c = petri.compile_formula(best_val[1])
    scores, max_tiles = [], []
    for s in test_seeds:
        sc, _, mt = petri.play_game(c, s)
        scores.append(sc)
        max_tiles.append(mt)
    s_sorted = sorted(scores)

    out = {
        "wall_seconds": round(time.time() - t0, 1),
        "formula": best_val[1],
        "train_score": round(best_val[0], 1),
        "test_mean": round(sum(scores) / len(scores), 1),
        "test_median": s_sorted[len(s_sorted) // 2],
        "test_max": max(scores),
        "test_min": min(scores),
        "max_tile": max(max_tiles),
        "games_ge_1024": sum(1 for x in max_tiles if x >= 1024),
        "scores": scores,
        "history": hist,
    }
    (ROOT / "hybrid_result.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== 混合进化组盲测结果 ===")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
