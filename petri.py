"""
Petri Dish: 用本地 Qwen2.5-1.5B 当“变异源”，用 2048 游戏引擎当“死神”，进化一个策略公式。
不更新模型权重、不训练、无第三方依赖（纯 Python 标准库 + Ollama HTTP 接口）。
"""
import ast
import json
import math
import random
import re
import time
import urllib.request
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL = "qwen2.5:1.5b"

FEATURE_NAMES = {
    "empty", "max_e", "rough", "mono", "merge",
    "corner_e", "edge_flag", "kinds", "gain",
}
ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
    ast.USub, ast.UAdd, ast.Name, ast.Load, ast.Constant,
)
SAFE_GLOBALS = {"__builtins__": {}}
DIRS = ("left", "up", "right", "down")
RING_IDX = {0, 1, 2, 3, 4, 7, 8, 11, 12, 13, 14, 15}

# 人类随手写的初始公式（第 0 代起点，也是对照组）
HUMAN_BASELINE = "40*empty + 8*mono - 15*rough + 20*merge + 10*corner_e + 2*max_e"


@lru_cache(maxsize=None)
def compress_row(row):
    vals = [x for x in row if x]
    out = []
    gain = 0
    i = 0
    while i < len(vals):
        if i + 1 < len(vals) and vals[i] == vals[i + 1]:
            nv = vals[i] + 1
            out.append(nv)
            gain += 1 << nv
            i += 2
        else:
            out.append(vals[i])
            i += 1
    out.extend([0] * (4 - len(out)))
    return tuple(out), gain


def do_move(board, d):
    nb = [0] * 16
    total_gain = 0
    for i in range(4):
        if d == "left":
            line = tuple(board[i * 4 + j] for j in range(4))
            nl, g = compress_row(line)
            for j in range(4):
                nb[i * 4 + j] = nl[j]
        elif d == "right":
            line = tuple(board[i * 4 + (3 - j)] for j in range(4))
            nl, g = compress_row(line)
            for j in range(4):
                nb[i * 4 + (3 - j)] = nl[j]
        elif d == "up":
            line = tuple(board[j * 4 + i] for j in range(4))
            nl, g = compress_row(line)
            for j in range(4):
                nb[j * 4 + i] = nl[j]
        else:  # down
            line = tuple(board[(3 - j) * 4 + i] for j in range(4))
            nl, g = compress_row(line)
            for j in range(4):
                nb[(3 - j) * 4 + i] = nl[j]
        total_gain += g
    nt = tuple(nb)
    return nt, total_gain, nt != board


def spawn(board, rng):
    empties = [i for i, v in enumerate(board) if v == 0]
    if not empties:
        return board
    b = list(board)
    b[rng.choice(empties)] = 1 if rng.random() < 0.9 else 2
    return tuple(b)


def compute_features(b, gain):
    empty = b.count(0)
    max_e = max(b)
    rough = 0
    mono = 0
    merge = 0
    for i in range(4):
        for j in range(4):
            a = b[i * 4 + j]
            for nb_a in ((b[i * 4 + j + 1] if j < 3 else -1), (b[(i + 1) * 4 + j] if i < 3 else -1)):
                if nb_a >= 0 and a > 0 and nb_a > 0:
                    rough += abs(a - nb_a)
                    if a == nb_a:
                        merge += 1
    for k in range(4):
        row = [b[k * 4 + j] for j in range(4)]
        col = [b[j * 4 + k] for j in range(4)]
        for line in (row, col):
            inc = sum(max(0, line[t + 1] - line[t]) for t in range(3))
            dec = sum(max(0, line[t] - line[t + 1]) for t in range(3))
            mono += max(inc, dec)
    corner_e = max(b[0], b[3], b[12], b[15])
    edge_flag = 1 if (max_e > 0 and max(b[i] for i in RING_IDX) == max_e) else 0
    kinds = len({x for x in b if x > 0})
    return {
        "empty": empty, "max_e": max_e, "rough": rough, "mono": mono,
        "merge": merge, "corner_e": corner_e, "edge_flag": edge_flag,
        "kinds": kinds, "gain": gain,
    }


def compile_formula(expr):
    expr = expr.strip()
    if not expr or len(expr) > 200:
        return None
    if not re.fullmatch(r"[0-9a-zA-Z_+\-*/(). \t]+", expr):
        return None
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None
    nodes = list(ast.walk(tree))
    if len(nodes) > 60:
        return None
    for node in nodes:
        if type(node) not in ALLOWED_NODES:
            return None
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                return None
            if abs(node.value) > 1e6:
                return None
        if isinstance(node, ast.Name) and node.id not in FEATURE_NAMES:
            return None
    code = compile(tree, "<petri>", "eval")
    # 冒烟测试一次
    try:
        test_val = eval(code, SAFE_GLOBALS, compute_features((1, 2, 2, 0) * 4, 8))
        if not math.isfinite(test_val):
            return None
    except Exception:
        return None
    return (expr, code)


def choose_move(board, dircodes, rng, random_policy=False):
    options = []
    for d in DIRS:
        nb, gain, changed = do_move(board, d)
        if changed:
            options.append((d, nb, gain))
    if not options:
        return None
    if random_policy:
        return rng.choice(options)
    best = None
    best_val = -float("inf")
    for d, nb, gain in options:
        try:
            v = eval(dircodes[1], SAFE_GLOBALS, compute_features(nb, gain))
            if not math.isfinite(v):
                v = -1e18
        except Exception:
            v = -1e18
        if v > best_val:
            best_val = v
            best = (d, nb, gain)
    return best


def play_game(compiled, seed, max_moves=2500, random_policy=False):
    rng = random.Random(seed)
    board = spawn(spawn((0,) * 16, rng), rng)
    score = 0
    steps = 0
    while steps < max_moves:
        mv = choose_move(board, compiled, rng, random_policy=random_policy)
        if mv is None:
            break
        _, board, gain = mv
        score += gain
        board = spawn(board, rng)
        steps += 1
    return score, steps, (1 << max(board)) if max(board) else 0


def eval_formula(expr, seeds):
    compiled = compile_formula(expr)
    if compiled is None:
        return -1.0
    scores = [play_game(compiled, s)[0] for s in seeds]
    return sum(scores) / len(scores)


def ask_llm(prompt, temperature=1.0, num_predict=700):
    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": (
                "你是 2048 策略公式的变异器。只输出数学公式，每行一个。"
                "不要编号，不要解释，不要代码块，不要等号。"
            )},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {
            "num_gpu": 99, "temperature": temperature,
            "num_ctx": 2048, "num_predict": num_predict,
        },
    }
    req = urllib.request.Request(
        OLLAMA_URL, data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        data = json.loads(r.read().decode("utf-8"))
    return data["message"]["content"], data.get("eval_count", 0)


def parse_formulas(text):
    out = []
    lines = text.splitlines()
    # 若模型包了 markdown 代码块，优先提取代码块内部行
    fenced = []
    inside = False
    for ln in lines:
        st = ln.strip()
        if st.startswith("```"):
            inside = not inside
            continue
        if inside:
            fenced.append(ln)
    candidates = fenced if fenced else lines
    for raw in candidates:
        s = raw.strip()
        if s.lower() in ("python", "py", "text", ""):
            continue
        # 只剥离真正的列表序号（如 "1. "、"2) "、"- "），绝不动 "40*empty" 或 "-15*rough"
        s = re.sub(r"^\d+[.)、]\s*", "", s)
        s = re.sub(r"^[-*•]\s+", "", s)
        s = re.sub(r"^(公式|表达式|Formula|formula)\s*\d*\s*[:：]\s*", "", s)
        s = s.strip("` \t")
        s = s.split("#")[0].strip()
        c = compile_formula(s)
        if c is not None and c[0] not in out:
            out.append(c[0])
    return out


def ga_mutate(parent, rng, n=1):
    literals = list(re.finditer(r"(?<![a-zA-Z_.])\d+(?:\.\d+)?(?![a-zA-Z_])", parent))
    if not literals:
        return parent
    s = parent
    for _ in range(n):
        literals = list(re.finditer(r"(?<![a-zA-Z_.])\d+(?:\.\d+)?(?![a-zA-Z_])", s))
        if not literals:
            break
        m = rng.choice(literals)
        old = float(m.group(0))
        new = old * rng.uniform(0.6, 1.4)
        if new < 0.01:
            new = 0.0
        rep = f"{new:.2f}".rstrip("0").rstrip(".")
        s = s[:m.start()] + rep + s[m.end():]
    return s if compile_formula(s) else parent


def build_prompt(parents_with_scores, n_ask=10):
    # parents_with_scores 元素统一为 (score, formula)
    lines = "\n".join(
        f"公式: {f}  |  训练对局平均分: {sc:.0f}" for sc, f in parents_with_scores
    )
    return (
        "我们要玩 2048。每一步程序都会模拟上下左右四个方向走完之后的新棋盘，"
        "用你的公式给新棋盘打分，选分最高的方向走。平均分越高说明公式越聪明。\n\n"
        "可用变量（都是整数）：\n"
        "empty=空格数(0~16)，越大越不容易死\n"
        "max_e=最大块的指数(2是1,4是2,1024是10)\n"
        "rough=相邻非空块指数差的绝对值之和(越小越平滑，通常乘负系数)\n"
        "mono=行列数字按大小排列的整齐程度(越大越有序)\n"
        "merge=相邻相同块的对数(越大马上能合并的越多)\n"
        "corner_e=四个角上的最大指数(把最大块压在角落很有用)\n"
        "edge_flag=最大块是否贴着最外圈(是1否0)\n"
        "kinds=棋盘上有几种不同数字(种类少通常更好)\n"
        "gain=这一步立即合并拿到的分数(如合成一个4，gain=4)\n\n"
        "规则：只能用上述变量、数字、+ - * / 和括号；不要用 ** 或函数；每条不超过150字符。\n"
        "技巧：高分的项给大正系数，粗糙度和种类给负系数，可以尝试变量相乘如 empty*mono。\n\n"
        f"当前表现较好的公式如下：\n{lines}\n\n"
        f"请基于它们提出 {n_ask} 个不同的改进或变异公式，每行只写一个公式："
    )


def main():
    t_start = time.time()
    rng = random.Random(42)
    train_seeds = [0, 1, 2, 3, 4]
    test_seeds = list(range(10000, 10020))
    pop_size = 8
    generations = 10

    print(f"Ollama 模型: {MODEL} (GPU 模式, 权重零训练零更新)", flush=True)
    seed_compiled = compile_formula(HUMAN_BASELINE)
    human_train = eval_formula(HUMAN_BASELINE, train_seeds)
    print(f"初始人类公式: {HUMAN_BASELINE} | 训练集均分: {human_train:.0f}", flush=True)

    # 第 0 代初始化：1 个人类种子 + LLM 生成 + 遗传算法补足
    raw, _ = ask_llm(build_prompt([(human_train, HUMAN_BASELINE)], n_ask=12), temperature=1.0)
    llm_inits = parse_formulas(raw)
    population = [HUMAN_BASELINE]
    for f in llm_inits:
        if f not in population and len(population) < pop_size:
            population.append(f)
    while len(population) < pop_size:
        cand = ga_mutate(rng.choice(population), rng, n=rng.choice([1, 2]))
        if cand not in population:
            population.append(cand)

    history = []
    best_overall = (human_train, HUMAN_BASELINE, 0)

    for gen in range(generations):
        tg = time.time()
        scored = []
        for f in population:
            sc = eval_formula(f, train_seeds)
            scored.append((sc, f))
        scored.sort(reverse=True)
        gen_best_sc, gen_best_f = scored[0]
        pop_mean = sum(s for s, _ in scored) / len(scored)
        if gen_best_sc > best_overall[0]:
            best_overall = (gen_best_sc, gen_best_f, gen)

        rec = {
            "gen": gen,
            "best_score": round(gen_best_sc, 1),
            "pop_mean": round(pop_mean, 1),
            "best_formula": gen_best_f,
            "unique_pop": len({f for _, f in scored}),
        }
        history.append(rec)
        print(
            f"[第 {gen:2d} 代] 最佳均分={gen_best_sc:7.0f}  种群均值={pop_mean:7.0f}  "
            f"耗时={time.time()-tg:4.1f}s\n    最佳公式: {gen_best_f}",
            flush=True,
        )

        # 精英保留前 3
        elites = [f for _, f in scored[:3]]
        # LLM 看到前 4 名，负责“结构性变异”
        raw, ntok = ask_llm(build_prompt(scored[:4], n_ask=12), temperature=1.05)
        llm_kids = parse_formulas(raw)
        next_pop = list(elites)
        for f in llm_kids:
            if f not in next_pop and len(next_pop) < pop_size:
                next_pop.append(f)
        # GA 数值扰动兜底，保证种群数量和多样性
        attempts = 0
        parents_pool = [f for _, f in scored[:5]]
        while len(next_pop) < pop_size and attempts < 200:
            attempts += 1
            cand = ga_mutate(rng.choice(parents_pool), rng, n=rng.choice([1, 1, 2]))
            if cand not in next_pop:
                next_pop.append(cand)
        while len(next_pop) < pop_size:
            next_pop.append(elites[0])
        rec["llm_valid_count"] = len(llm_kids)
        population = next_pop

    print("\n=== 最终盲测（20 局从未见过的种子 10000~10019，严禁作弊） ===", flush=True)
    rand_scores = [play_game(None, s, random_policy=True)[0] for s in test_seeds]
    base_scores, base_max = [], []
    for s in test_seeds:
        sc, _, mt = play_game(seed_compiled, s)
        base_scores.append(sc)
        base_max.append(mt)

    best_expr = best_overall[1]
    best_compiled = compile_formula(best_expr)
    evo_scores, evo_max, evo_steps = [], [], []
    for s in test_seeds:
        sc, st, mt = play_game(best_compiled, s)
        evo_scores.append(sc)
        evo_max.append(mt)
        evo_steps.append(st)

    def stats(arr):
        s = sorted(arr)
        return {
            "mean": round(sum(arr) / len(arr), 1),
            "median": s[len(s) // 2],
            "max": max(arr),
            "min": min(arr),
        }

    summary = {
        "model": MODEL,
        "train_seeds": train_seeds,
        "test_seeds": test_seeds,
        "wall_seconds": round(time.time() - t_start, 1),
        "random_policy_test": stats(rand_scores),
        "human_baseline": {
            "formula": HUMAN_BASELINE,
            "test": stats(base_scores),
            "max_tile_overall": max(base_max),
            "games_ge_1024": sum(1 for x in base_max if x >= 1024),
        },
        "evolved_best": {
            "formula": best_expr,
            "from_gen": best_overall[2],
            "train_score": round(best_overall[0], 1),
            "test": stats(evo_scores),
            "max_tile_overall": max(evo_max),
            "games_ge_1024": sum(1 for x in evo_max if x >= 1024),
            "games_ge_2048": sum(1 for x in evo_max if x >= 2048),
            "avg_moves": round(sum(evo_steps) / len(evo_steps), 1),
            "all_20_scores": evo_scores,
        },
        "history": history,
    }
    (ROOT / "evolution_log.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, ensure_ascii=False, indent=2), flush=True)
    print("结果已保存到:", ROOT / "evolution_log.json", flush=True)


if __name__ == "__main__":
    main()
