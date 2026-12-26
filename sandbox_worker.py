"""
函数级代码沙盒工作进程（在隔离子进程中运行，父进程绝不在本进程内 exec 模型代码）。

启动方式：python -I -S -B sandbox_worker.py
  -I：隔离模式（忽略 PYTHONPATH、用户 site 包、当前目录不进 sys.path）
  -S：不加载第三方 site 包
  -B：不写 .pyc 缓存文件
输入：stdin 接收 UTF-8 JSON：
  {"instances": [[item, item, ...], ...], "capacity": 150,
   "time_per_code": 4.0, "codes": [code_str, ...]}
输出：stdout 输出 UTF-8 JSON（每个 code 对应一个评测结果 dict）。
"""
import ast
import json
import math
import sys
import time

CAP_DEFAULT = 150

# 运行时仅暴露的纯计算内置函数（无 print/open/__import__/eval/exec/属性内省函数）
SAFE_BUILTINS = {
    "abs": abs, "min": min, "max": max, "sum": sum, "len": len,
    "range": range, "enumerate": enumerate, "zip": zip,
    "sorted": sorted, "reversed": reversed, "round": round,
    "int": int, "float": float, "bool": bool, "list": list,
}

# 预装的安全数学工具（模型被禁止 import，直接用这些函数名）
SAFE_MATH = {
    "sqrt": lambda x: math.sqrt(x) if x >= 0 else 0.0,
    "log": lambda x: math.log(x) if x > 0 else 0.0,
    "exp": lambda x: math.exp(max(-30.0, min(30.0, x))),
}

# AST 节点白名单
ALLOWED_NODES = (
    ast.Module,
    ast.FunctionDef, ast.arguments, ast.arg, ast.Return,
    ast.Assign, ast.AugAssign, ast.For, ast.If,
    ast.Break, ast.Continue, ast.Pass, ast.Expr,
    ast.List, ast.Tuple, ast.Set,
    ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare,
    ast.Subscript, ast.Slice, ast.IfExp,
    ast.ListComp, ast.comprehension,
    ast.Name, ast.Load, ast.Store, ast.Constant, ast.Call,
    ast.Attribute,
    # 运算符节点
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
    ast.UAdd, ast.USub, ast.Not, ast.And, ast.Or,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
)

SAFE_METHODS = {"append", "extend"}  # 只允许列表 append/extend，禁止任何 _ 开头属性

FORBIDDEN_NAMES = {
    "eval", "exec", "open", "import", "__import__", "compile",
    "globals", "locals", "getattr", "setattr", "delattr", "hasattr",
    "type", "object", "super", "input", "exit", "quit", "breakpoint",
    "memoryview", "vars", "dir", "help", "id", "hash", "format",
    "os", "sys", "subprocess", "socket", "pathlib", "builtins",
}


class ASTReject(Exception):
    pass


class CodeTimeout(Exception):
    pass


def validate_ast(src):
    if not isinstance(src, str) or len(src) > 3000:
        raise ASTReject("代码为空或超过3000字符")
    try:
        tree = ast.parse(src, mode="exec")
    except SyntaxError as e:
        raise ASTReject(f"语法错误: {e.msg}")

    # 顶层只允许：恰好一个 def priority(...)（可加文档字符串）
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if len(funcs) != 1 or funcs[0].name != "priority":
        raise ASTReject("顶层必须且只能定义一个名为 priority 的函数")
    for n in tree.body:
        if not isinstance(n, ast.FunctionDef):
            if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
                continue
            raise ASTReject("禁止在函数外部写执行语句")

    fn = funcs[0]
    if fn.decorator_list:
        raise ASTReject("禁止装饰器")
    if fn.args.vararg or fn.args.kwarg or fn.args.defaults or fn.args.kw_defaults:
        raise ASTReject("参数只能是 (item, bins) 或 (item, bins, capacity) 这种简单参数")
    if len(fn.args.args) not in (2, 3):
        raise ASTReject("priority 必须接收 2 或 3 个参数")

    nodes = list(ast.walk(tree))
    if len(nodes) > 350:
        raise ASTReject("语法树过于庞大（>350节点）")

    for node in nodes:
        if type(node) not in ALLOWED_NODES:
            raise ASTReject(f"禁止的语法结构: {type(node).__name__}（注意：禁止 ** 幂运算、import、while 见说明）")
        # 显式拒绝 while（白名单里本来就没放，这里兜底提示）
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr not in SAFE_METHODS:
                raise ASTReject(f"禁止访问属性 .{node.attr}（只允许 .append/.extend）")
        if isinstance(node, ast.While):
            raise ASTReject("禁止 while 循环（请用 for 循环）")
        if isinstance(node, ast.Name):
            if (node.id != "_" and node.id.startswith("_")) or node.id in FORBIDDEN_NAMES:
                raise ASTReject(f"禁止使用名称 {node.id}")
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, str):
                if len(v) > 200:
                    raise ASTReject("字符串常量过长")
            elif isinstance(v, bool):
                pass
            elif isinstance(v, (int, float)):
                if abs(v) > 1e7 or not math.isfinite(v):
                    raise ASTReject("数值常量过大或非法")
            else:
                raise ASTReject("禁止此类常量类型")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range":
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, (int, float)) and abs(arg.value) > 5000:
                    raise ASTReject("range 字面量上限不能超过 5000（防巨型内循环）")
        # 嵌套函数允许（用于内部辅助），但不准再嵌套带默认参数/装饰器的复杂结构
        if isinstance(node, ast.FunctionDef) and node is not fn:
            if node.decorator_list or node.args.vararg or node.args.kwarg:
                raise ASTReject("内部辅助函数不支持装饰器或可变参数")
    return compile(tree, "<sandbox_fn>", "exec")


def run_one_instance(fn, items, cap, deadline):
    open_rem = []
    n_new = 0
    for idx, item in enumerate(items):
        if time.monotonic() > deadline:
            raise CodeTimeout("超出单函数时间预算")
        bins = open_rem + [cap]
        raw = fn(item, list(bins), cap)
        if not isinstance(raw, (list, tuple)) or len(raw) != len(bins):
            raise ValueError("返回值必须是与 bins 等长的列表/元组")
        best_i = -1
        best_s = -1e300
        for i in range(len(bins)):
            if bins[i] < item:
                continue
            v = raw[i]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError("分数必须是 int 或 float 数字")
            if v != v or v == float("inf") or v == float("-inf"):
                raise ValueError("分数不能是 NaN 或无穷大")
            if v > best_s:
                best_s = v
                best_i = i
        # 若模型给所有可行箱子都打了 -inf 或返回空，则退到第一个可行箱（防御性兜底）
        if best_i < 0:
            for i, b in enumerate(bins):
                if b >= item:
                    best_i = i
                    break
        if best_i == len(open_rem):
            open_rem.append(cap - item)
            n_new += 1
        else:
            open_rem[best_i] -= item
            if open_rem[best_i] == 0:
                open_rem.pop(best_i)
    return n_new


def eval_code(src, instances, cap, time_per_code):
    t0 = time.monotonic()
    code_obj = validate_ast(src)
    ns = {"__builtins__": SAFE_BUILTINS, **SAFE_MATH}
    exec(code_obj, ns)
    fn = ns.get("priority")
    if not callable(fn):
        raise ValueError("priority 不可调用")
    deadline = t0 + time_per_code
    bins_used = [run_one_instance(fn, items, cap, deadline) for items in instances]
    elapsed = time.monotonic() - t0
    return {"ok": True, "bins_used": bins_used, "elapsed_s": round(elapsed, 4)}


def main():
    raw = sys.stdin.buffer.read()
    payload = json.loads(raw.decode("utf-8"))
    instances = payload["instances"]
    cap = payload.get("capacity", CAP_DEFAULT)
    time_per_code = payload.get("time_per_code", 4.0)
    results = []
    for src in payload["codes"]:
        try:
            r = eval_code(src, instances, cap, time_per_code)
        except Exception as e:
            r = {"ok": False, "err": f"{type(e).__name__}: {str(e)[:120]}"}
        results.append(r)
    sys.stdout.buffer.write(json.dumps(results, ensure_ascii=False).encode("utf-8"))
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
