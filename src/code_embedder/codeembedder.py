from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Set
import ast
import inspect
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
import time
import math
import builtins
import keyword
import textwrap
import json
from scipy import stats
import sys
import subprocess
import pickle


# -----------------------------------------
# Role categories for AST nodes
# -----------------------------------------

STMT_TYPES = {
    "FunctionDef", "AsyncFunctionDef", "ClassDef",
    "Return", "Delete", "Assign", "AugAssign", "AnnAssign",
    "For", "AsyncFor", "While", "If", "With", "AsyncWith",
    "Raise", "Try", "Assert", "Import", "ImportFrom",
    "Global", "Nonlocal", "Expr", "Pass", "Break", "Continue",
}

OP_TYPES = {
    "Add", "Sub", "Mult", "MatMult", "Div", "Mod", "Pow",
    "LShift", "RShift", "BitOr", "BitXor", "BitAnd",
    "FloorDiv",
    "Eq", "NotEq", "Lt", "LtE", "Gt", "GtE",
    "Is", "IsNot", "In", "NotIn",
}

# One-hot code for statements, expressions, and operations
ROLE_TO_ONEHOT = {
    "stmt": np.array([1.0, 0.0, 0.0], dtype=np.float32),
    "expr": np.array([0.0, 1.0, 0.0], dtype=np.float32),
    "op":   np.array([0.0, 0.0, 1.0], dtype=np.float32),
}


def node_role(node: ast.AST) -> str:
    t = type(node).__name__
    if t in STMT_TYPES:
        return "stmt"
    elif t in OP_TYPES:
        return "op"
    else:
        return "expr"


# -----------------------------------------
# Canonicalization helpers (module-level)
# -----------------------------------------

PURE_BUILTINS = {
    # Safe-ish / side-effect-free builtins (heuristic)
    "abs", "all", "any", "ascii", "bin", "bool", "chr", "divmod",
    "enumerate", "filter", "float", "format", "frozenset",
    "hash", "hex", "int", "isinstance", "issubclass", "iter",
    "len", "list", "map", "max", "min", "oct", "ord", "pow",
    "range", "repr", "reversed", "round", "set", "sorted",
    "str", "sum", "tuple", "zip"
}


def _names_used(node: ast.AST) -> Set[str]:
    """Collect variable names used in Load context anywhere within node."""
    used: Set[str] = set()

    class V(ast.NodeVisitor):
        def visit_Name(self, n: ast.Name):
            if isinstance(n.ctx, ast.Load):
                used.add(n.id)

    V().visit(node)
    return used


def _names_defined_by_simple_assign(stmt: ast.stmt) -> Optional[str]:
    """
    If stmt is a simple assignment to a single Name target, return that name.
    Otherwise return None.
    """
    if isinstance(stmt, ast.Assign):
        if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name) and isinstance(stmt.targets[0].ctx, ast.Store):
            return stmt.targets[0].id
    if isinstance(stmt, ast.AnnAssign):
        if isinstance(stmt.target, ast.Name) and isinstance(stmt.target.ctx, ast.Store):
            return stmt.target.id
    return None


def _call_is_pure(call: ast.Call) -> bool:
    # Only treat calls to known pure builtins as pure.
    if isinstance(call.func, ast.Name):
        return call.func.id in PURE_BUILTINS
    return False


def _expr_is_pure(expr: ast.AST) -> bool:
    """
    Heuristic "purity" check to allow DCE of unused assignments/expressions.
    Conservative: rejects unknown calls, yield/await, etc.
    """
    # Obvious effectful constructs
    if isinstance(expr, (ast.Await, ast.Yield, ast.YieldFrom)):
        return False

    # Calls are only pure if they're to a small whitelist of builtins
    if isinstance(expr, ast.Call):
        if not _call_is_pure(expr):
            return False
        return all(_expr_is_pure(a) for a in expr.args) and all(_expr_is_pure(kw.value) for kw in expr.keywords)

    # Basic literals / names / attribute / subscripts are considered pure
    if isinstance(expr, (ast.Constant, ast.Name)):
        return True
    if isinstance(expr, ast.Attribute):
        return _expr_is_pure(expr.value)
    if isinstance(expr, ast.Subscript):
        return _expr_is_pure(expr.value) and _expr_is_pure(expr.slice)

    # Operators / comparisons
    if isinstance(expr, ast.UnaryOp):
        return _expr_is_pure(expr.operand)
    if isinstance(expr, ast.BinOp):
        return _expr_is_pure(expr.left) and _expr_is_pure(expr.right)
    if isinstance(expr, ast.BoolOp):
        return all(_expr_is_pure(v) for v in expr.values)
    if isinstance(expr, ast.Compare):
        return _expr_is_pure(expr.left) and all(_expr_is_pure(c) for c in expr.comparators)
    if isinstance(expr, ast.IfExp):
        return _expr_is_pure(expr.test) and _expr_is_pure(expr.body) and _expr_is_pure(expr.orelse)

    # Collections
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        return all(_expr_is_pure(e) for e in expr.elts)
    if isinstance(expr, ast.Dict):
        return all((k is None or _expr_is_pure(k)) and _expr_is_pure(v) for k, v in zip(expr.keys, expr.values))

    # Comprehensions: treat as pure if their pieces are pure and any calls inside are whitelisted
    if isinstance(expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
        if not _expr_is_pure(expr.elt):
            return False
        for gen in expr.generators:
            if not _expr_is_pure(gen.iter):
                return False
            if any(not _expr_is_pure(if_) for if_ in gen.ifs):
                return False
        return True
    if isinstance(expr, ast.DictComp):
        if not (_expr_is_pure(expr.key) and _expr_is_pure(expr.value)):
            return False
        for gen in expr.generators:
            if not _expr_is_pure(gen.iter):
                return False
            if any(not _expr_is_pure(if_) for if_ in gen.ifs):
                return False
        return True

    # Lambda is pure (captures can be tricky, but okay for embedding)
    if isinstance(expr, ast.Lambda):
        return _expr_is_pure(expr.body)

    # Fallback: unknown expression types treated as impure
    return False


def _dce_in_block(stmts: List[ast.stmt]) -> List[ast.stmt]:
    """
    Backward liveness sweep on a straight-line block.
    Also recurses into structured statements to DCE inside their bodies.
    """
    # First recurse into sub-bodies so that inner dead code gets removed too.
    for s in stmts:
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            # Do not DCE inside nested defs/classes here (they're their own scopes)
            continue

        if isinstance(s, ast.If):
            s.body = _dce_in_block(s.body)
            s.orelse = _dce_in_block(s.orelse)
            # If body is empty, add a pass statement
            if not s.body:
                s.body = [ast.Pass()]
            if not s.orelse:
                s.orelse = []
        elif isinstance(s, (ast.For, ast.AsyncFor, ast.While)):
            s.body = _dce_in_block(s.body)
            s.orelse = _dce_in_block(s.orelse)
            # If body is empty, add a pass statement
            if not s.body:
                s.body = [ast.Pass()]
            if not s.orelse:
                s.orelse = []
        elif isinstance(s, ast.Try):
            s.body = _dce_in_block(s.body)
            s.orelse = _dce_in_block(s.orelse)
            s.finalbody = _dce_in_block(s.finalbody)
            # If body is empty, add a pass statement
            if not s.body:
                s.body = [ast.Pass()]
            for h in s.handlers:
                h.body = _dce_in_block(h.body)
                if not h.body:
                    h.body = [ast.Pass()]
        elif isinstance(s, (ast.With, ast.AsyncWith)):
            s.body = _dce_in_block(s.body)
            # If body is empty, add a pass statement
            if not s.body:
                s.body = [ast.Pass()]

    # Now do backward sweep for dead assigns / dead pure exprs.
    live: Set[str] = set()
    kept_rev: List[ast.stmt] = []

    for s in reversed(stmts):
        # Dead pure expression statement: `expr` by itself
        if isinstance(s, ast.Expr) and _expr_is_pure(s.value):
            # If expression has no side effects, drop it
            # (We still need to update live with any names it reads)
            live |= _names_used(s.value)
            continue

        defined = _names_defined_by_simple_assign(s)
        if defined is not None:
            # Determine RHS expression for Assign/AnnAssign
            rhs = None
            if isinstance(s, ast.Assign):
                rhs = s.value
            elif isinstance(s, ast.AnnAssign):
                rhs = s.value  # may be None

            used = set()
            if rhs is not None:
                used |= _names_used(rhs)

            # If var isn't live later and RHS is pure, remove
            if defined not in live and rhs is not None and _expr_is_pure(rhs):
                live |= used
                continue

            # Keep assignment: update live (kill defined, add used)
            live.discard(defined)
            live |= used
            kept_rev.append(s)
            continue

        # For other statements: conservatively keep and update live with used names.
        live |= _names_used(s)
        kept_rev.append(s)

    kept_rev.reverse()
    return kept_rev


def _rename_identifiers(tree: ast.AST) -> ast.AST:
    """
    Rename variables to v0, v1, v2, etc.
    Preserve builtins, keywords, magic names
    """
    # Collect all user-defined names that should be renamed
    reserved = set(dir(builtins)) | set(keyword.kwlist) | {"__name__", "__main__", "__file__"}
    
    user_names: Set[str] = set()
    
    class NameCollector(ast.NodeVisitor):
        def visit_Name(self, node: ast.Name):
            if node.id not in reserved:
                user_names.add(node.id)
        
        def visit_FunctionDef(self, node: ast.FunctionDef):
            if node.name not in reserved:
                user_names.add(node.name)
            for arg in node.args.args:
                if arg.arg not in reserved:
                    user_names.add(arg.arg)
            self.generic_visit(node)
        
        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
            if node.name not in reserved:
                user_names.add(node.name)
            for arg in node.args.args:
                if arg.arg not in reserved:
                    user_names.add(arg.arg)
            self.generic_visit(node)
    
    NameCollector().visit(tree)
    
    # Create mapping from old names to new canonical names
    name_map = {name: f"v{i}" for i, name in enumerate(sorted(user_names))}
    
    # Apply renaming
    class NameRenamer(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name):
            if node.id in name_map:
                node.id = name_map[node.id]
            return node
        
        def visit_FunctionDef(self, node: ast.FunctionDef):
            if node.name in name_map:
                node.name = name_map[node.name]
            for arg in node.args.args:
                if arg.arg in name_map:
                    arg.arg = name_map[arg.arg]
            self.generic_visit(node)
            return node
        
        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
            if node.name in name_map:
                node.name = name_map[node.name]
            for arg in node.args.args:
                if arg.arg in name_map:
                    arg.arg = name_map[arg.arg]
            self.generic_visit(node)
            return node
    
    return NameRenamer().visit(tree)


def canonicalize_code(code: str) -> str:
    """
    Canonicalize Python code (script or function) to remove superficial differences:

    - Dedent and parse to AST
    - DCE pass: remove dead assignments to unused variables (heuristic purity)
    - Rename user-defined identifiers (variables, function names, args) to v0, v1, v2, ...
    - Preserve Python keywords, builtins, and magic names (__name__, etc.)

    Intended for *embedding / similarity* only.
    Not for for execution.
    """
    code = textwrap.dedent(code)
    tree = ast.parse(code)

    # Apply DCE to module-level code and to each function body
    tree.body = _dce_in_block(tree.body)

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            node.body = _dce_in_block(node.body)

    # Rename identifiers
    tree = _rename_identifiers(tree)
    
    # Unparse back to code
    return ast.unparse(tree)


class CodeEmbedder:
    """
    Embed code using structural symbols extracted from code AST
    """


    def __init__(self):

        # --- Global AST node-type vocabulary ---
        self.node_types = sorted(
            name
            for name, obj in inspect.getmembers(ast)
            if inspect.isclass(obj) and issubclass(obj, ast.AST)
        )
        self.type_to_idx: Dict[str, int] = {t: i for i, t in enumerate(self.node_types)}
        self.num_node_types = len(self.node_types)


    # Helpers
    # --------------------------------------------------------------------------

    @staticmethod
    def _safe_l2(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
        n = np.linalg.norm(x)
        return x if n < eps else x / n

    @staticmethod
    def _squash(x: float, c: float = 3.0) -> float:
        """Bound to (-1, 1) smoothly; good for cosine embeddings."""
        if not np.isfinite(x):
            return 0.0
        ax = abs(x)
        return float(x / (ax + c))


    # Call method
    # --------------------------------------------------------------------------

    def __call__(self, code: str, clip=None) -> np.ndarray:
        
        parts = []
        raw_code = code
        canon_code = code
    
        # Canonicalize
        canon_code = canonicalize_code(code)

        struct_emb = self._safe_l2(self._structural_embedding(canon_code)) 
        parts.append(struct_emb)
    
        if not parts:
            return np.array([], dtype=np.float32)

        full = np.concatenate(parts, axis=0).astype(np.float32)
        #full = np.tanh(full)          # or full / (np.abs(full) + 3.0)
        full = self._safe_l2(full)
        return np.clip(full, -clip, clip) if clip is not None else full

    
    def _compute_depths(self, root: ast.AST) -> Tuple[Dict[int, int], int]:
        depths: Dict[int, int] = {}
        max_depth = 0

        def dfs(node: ast.AST, depth: int) -> None:
            nonlocal max_depth
            depths[id(node)] = depth
            if depth > max_depth:
                max_depth = depth
            for child in ast.iter_child_nodes(node):
                dfs(child, depth + 1)

        dfs(root, 0)
        return depths, max_depth

    def _build_node_feature(
        self,
        node: ast.AST,
        depths: Dict[int, int],
        max_depth: int,
    ) -> np.ndarray:
        """
        One AST node -> feature:
          - one-hot node type (global vocab)
          - one-hot role (stmt / expr / op)
          - normalized depth
        """
        tname = type(node).__name__
        type_idx = self.type_to_idx.get(tname, None)
        type_onehot = np.zeros(self.num_node_types, dtype=np.float32)
        if type_idx is not None:
            type_onehot[type_idx] = 1.0

        rname = node_role(node)
        role_onehot = ROLE_TO_ONEHOT[rname]

        d = depths[id(node)]
        depth_norm = d / max_depth if max_depth > 0 else 0.0
        depth_feat = np.array([depth_norm], dtype=np.float32)

        return np.concatenate([type_onehot, role_onehot, depth_feat], axis=0)

    def _node_features_from_tree(self, tree: ast.AST) -> np.ndarray:
        depths, max_depth = self._compute_depths(tree)
        feats: List[np.ndarray] = []
        for node in ast.walk(tree):
            feats.append(self._build_node_feature(node, depths, max_depth))
        return np.stack(feats, axis=0)

    @staticmethod
    def _pool_structural_vector(node_features: np.ndarray) -> np.ndarray:
        """
        Mean + max pooling over node features.
        """
        mean_pool = node_features.mean(axis=0)
        max_pool = node_features.max(axis=0)
        return np.concatenate([mean_pool, max_pool], axis=0)

        
    def _extra_structural_features(self, tree: ast.AST) -> np.ndarray:
        """
        Static signals as a small feature vector, based on _StructuralCounter.
        """
        # Use the first FunctionDef we find (you can adapt if you have many)
        func_def = next(
            (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)), None
        )
        if func_def is None:
            # Fallback: no function; return zeros
            return np.zeros(30, dtype=np.float32)

        func_name = func_def.name
        counter = self._StructuralCounter(func_name)
        counter.visit(tree)

            # Build a feature vector; counts via log1p, flags as floats
        feats = [
            np.log1p(counter.num_for),
            np.log1p(counter.num_while),
            np.log1p(counter.max_loop_depth),
            np.log1p(counter.num_if),
            np.log1p(counter.num_ifs_in_loop),
            np.log1p(counter.num_assign),
            np.log1p(counter.num_aug_assign),
            np.log1p(counter.num_return),
            np.log1p(counter.num_comprehensions),
            np.log1p(counter.num_append_calls),
            np.log1p(counter.num_subscript),
            np.log1p(counter.num_slice),
            np.log1p(counter.num_compare),
            np.log1p(counter.num_boolop),
            np.log1p(counter.num_calls),
            np.log1p(counter.num_len_calls),
            np.log1p(counter.num_range_calls),
            np.log1p(counter.num_list_literals),
            np.log1p(counter.num_tuple_literals),
            np.log1p(counter.num_dict_literals),
            np.log1p(counter.num_set_literals),
            np.log1p(counter.num_add_ops),
            np.log1p(counter.num_sub_ops),
            np.log1p(counter.num_mult_ops),
            np.log1p(counter.num_div_ops),
            np.log1p(counter.num_pow_ops),
            float(counter.has_recursion),
            float(counter.writes_to_param_subscript),
            float(counter.uses_factorial_or_comb),
            float(counter.has_import_math),
        ]
        return np.array(feats, dtype=np.float32)

    
    class _StructuralCounter(ast.NodeVisitor):
        """
        Collects static signals over a function body.
        Counts are log1p-transformed later; some are binary flags.
        """

        def __init__(self, func_name: str):
            self.func_name = func_name

            # Existing-ish signals
            self.num_for = 0
            self.num_while = 0
            self.max_loop_depth = 0
            self.current_loop_depth = 0
            self.num_if = 0
            self.num_ifs_in_loop = 0
            self.num_assign = 0
            self.num_aug_assign = 0
            self.num_return = 0
            self.num_comprehensions = 0
            self.num_append_calls = 0
            self.num_subscript = 0
            self.num_compare = 0
            self.num_boolop = 0
            self.num_calls = 0
            self.has_recursion = 0
            self.num_slice = 0                    # arr[a:b]
            self.num_len_calls = 0                # len(...)
            self.num_range_calls = 0              # range(...)
            self.num_list_literals = 0            # [ ... ]
            self.num_tuple_literals = 0           # ( ... )
            self.num_dict_literals = 0            # {k: v, ...}
            self.num_set_literals = 0             # {a, b, ...} as set
            self.num_add_ops = 0                  # +
            self.num_sub_ops = 0                  # -
            self.num_mult_ops = 0                 # *
            self.num_div_ops = 0                  # / or //
            self.num_pow_ops = 0                  # **
            self.writes_to_param_subscript = 0    # arr[i] = ... style writes
            self.uses_factorial_or_comb = 0       # math.factorial / math.comb / factorial / comb
            self.has_import_math = 0
            self.param_names: List[str] = []      # filled from FunctionDef

        # --- Function / params ---

        def visit_FunctionDef(self, node: ast.FunctionDef):
            self.param_names = [arg.arg for arg in node.args.args]
            self.generic_visit(node)

        # --- Loop nesting ---

        def _enter_loop(self):
            self.current_loop_depth += 1
            if self.current_loop_depth > self.max_loop_depth:
                self.max_loop_depth = self.current_loop_depth

        def _leave_loop(self):
            self.current_loop_depth -= 1

        def visit_For(self, node: ast.For):
            self.num_for += 1
            self._enter_loop()
            self.generic_visit(node)
            self._leave_loop()

        def visit_While(self, node: ast.While):
            self.num_while += 1
            self._enter_loop()
            self.generic_visit(node)
            self._leave_loop()

        # --- Conditionals ---

        def visit_If(self, node: ast.If):
            self.num_if += 1
            if self.current_loop_depth > 0:
                self.num_ifs_in_loop += 1
            self.generic_visit(node)

        # --- Assignments / writes ---

        def visit_Assign(self, node: ast.Assign):
            self.num_assign += 1
            for target in node.targets:
                if isinstance(target, ast.Subscript):
                    if isinstance(target.value, ast.Name) and target.value.id in self.param_names:
                        self.writes_to_param_subscript = 1
            self.generic_visit(node)

        def visit_AugAssign(self, node: ast.AugAssign):
            self.num_aug_assign += 1
            target = node.target
            if isinstance(target, ast.Subscript):
                if isinstance(target.value, ast.Name) and target.value.id in self.param_names:
                    self.writes_to_param_subscript = 1
            self.generic_visit(node)

        # --- Returns ---

        def visit_Return(self, node: ast.Return):
            self.num_return += 1
            self.generic_visit(node)

        # --- Comprehensions ---

        def visit_ListComp(self, node: ast.ListComp):
            self.num_comprehensions += 1
            self.generic_visit(node)

        def visit_SetComp(self, node: ast.SetComp):
            self.num_comprehensions += 1
            self.generic_visit(node)

        def visit_DictComp(self, node: ast.DictComp):
            self.num_comprehensions += 1
            self.generic_visit(node)

        def visit_GeneratorExp(self, node: ast.GeneratorExp):
            self.num_comprehensions += 1
            self.generic_visit(node)

        # --- Literal containers ---

        def visit_List(self, node: ast.List):
            self.num_list_literals += 1
            self.generic_visit(node)

        def visit_Tuple(self, node: ast.Tuple):
            self.num_tuple_literals += 1
            self.generic_visit(node)

        def visit_Dict(self, node: ast.Dict):
            self.num_dict_literals += 1
            self.generic_visit(node)

        def visit_Set(self, node: ast.Set):
            self.num_set_literals += 1
            self.generic_visit(node)

        # --- Indexing / slicing ---

        def visit_Subscript(self, node: ast.Subscript):
            self.num_subscript += 1
            if isinstance(node.slice, ast.Slice):
                self.num_slice += 1
            self.generic_visit(node)

        # --- Comparisons / boolean ops ---

        def visit_Compare(self, node: ast.Compare):
            self.num_compare += 1
            self.generic_visit(node)

        def visit_BoolOp(self, node: ast.BoolOp):
            self.num_boolop += 1
            self.generic_visit(node)

        # --- Arithmetic ops in BinOp ---
        def visit_BinOp(self, node: ast.BinOp):
            op = node.op
            if isinstance(op, ast.Add):
                self.num_add_ops += 1
            elif isinstance(op, ast.Sub):
                self.num_sub_ops += 1
            elif isinstance(op, ast.Mult):
                self.num_mult_ops += 1
            elif isinstance(op, (ast.Div, ast.FloorDiv)):
                self.num_div_ops += 1
            elif isinstance(op, ast.Pow):
                self.num_pow_ops += 1
            self.generic_visit(node)

        # --- Calls, recursion, len/range/comb/factorial ---
        def visit_Call(self, node: ast.Call):
            self.num_calls += 1

            # recursion detection
            if isinstance(node.func, ast.Name) and node.func.id == self.func_name:
                self.has_recursion = 1

            # .append calls
            if isinstance(node.func, ast.Attribute) and node.func.attr == "append":
                self.num_append_calls += 1

            # len / range / factorial / comb detection
            if isinstance(node.func, ast.Name):
                if node.func.id == "len":
                    self.num_len_calls += 1
                if node.func.id == "range":
                    self.num_range_calls += 1
                if node.func.id in ("factorial", "comb"):
                    self.uses_factorial_or_comb = 1
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr in ("factorial", "comb"):
                    self.uses_factorial_or_comb = 1

            self.generic_visit(node)

        # --- Imports ---

        def visit_Import(self, node: ast.Import):
            for alias in node.names:
                if alias.name == "math":
                    self.has_import_math = 1
            self.generic_visit(node)

        def visit_ImportFrom(self, node: ast.ImportFrom):
            if node.module == "math":
                self.has_import_math = 1
            self.generic_visit(node)
            
    def _structural_embedding(self, code: str) -> np.ndarray:
        """
        Full static structural embedding:

          struct_raw = concat( pooled_AST_features,
                               extra_structural_features )

        No padding; dimensionality is whatever this concat yields.
        """
        #try:
        tree = ast.parse(code)
        node_feats = self._node_features_from_tree(tree)
        pooled = self._pool_structural_vector(node_feats)
        extra = self._extra_structural_features(tree)
        struct_raw = np.concatenate([pooled, extra], axis=0)
        #except Exception as e:
        #    print("Could not compile function")
        #    raise e
        return struct_raw.astype(float)


