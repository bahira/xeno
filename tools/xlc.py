#!/usr/bin/env python3
"""
xlc — Minimal, self-contained XL kernel compiler & Python ctypes binding generator.

Pipeline (single command):
    kernel.xl  --->  AST  --->  strict C99 (-std=c99 -O3 -Wall -Wextra -Werror)
               --->  native shared library (.dll / .so / .dylib)
               --->  typed Python ctypes wrapper (<name>_xl.py)

CLI usage:
    python tools/xlc.py inspect <kernel.xl> [--json]
    python tools/xlc.py build <kernel.xl> --out <dir> [--cc gcc] [--c-source file.c]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# Type System Tables
# ---------------------------------------------------------------------------

XL_TO_C_TYPE: Dict[str, str] = {
    "f32": "float",
    "f64": "double",
    "i8": "int8_t",
    "i16": "int16_t",
    "i32": "int32_t",
    "i64": "int64_t",
    "u8": "uint8_t",
    "u16": "uint16_t",
    "u32": "uint32_t",
    "u64": "uint64_t",
    "usize": "size_t",
    "isize": "ptrdiff_t",
    "bool": "bool",
    "void": "void",
}

XL_TO_CTYPES: Dict[str, str] = {
    "f32": "ctypes.c_float",
    "f64": "ctypes.c_double",
    "i8": "ctypes.c_int8",
    "i16": "ctypes.c_int16",
    "i32": "ctypes.c_int32",
    "i64": "ctypes.c_int64",
    "u8": "ctypes.c_uint8",
    "u16": "ctypes.c_uint16",
    "u32": "ctypes.c_uint32",
    "u64": "ctypes.c_uint64",
    "usize": "ctypes.c_size_t",
    "isize": "ctypes.c_ssize_t",
    "bool": "ctypes.c_bool",
    "void": "None",
}

XL_TO_PY_SCALAR: Dict[str, str] = {
    "f32": "float",
    "f64": "float",
    "i8": "int",
    "i16": "int",
    "i32": "int",
    "i64": "int",
    "u8": "int",
    "u16": "int",
    "u32": "int",
    "u64": "int",
    "usize": "int",
    "isize": "int",
    "bool": "bool",
    "void": "None",
}

MATH_BUILTINS_F32: Dict[str, str] = {
    "exp": "expf",
    "log": "logf",
    "sqrt": "sqrtf",
    "sin": "sinf",
    "cos": "cosf",
    "tanh": "tanhf",
    "floor": "floorf",
    "ceil": "ceilf",
    "abs": "fabsf",
    "fabs": "fabsf",
    "pow": "powf",
}

BITCAST_BUILTINS: Dict[str, str] = {
    "from_bits_f32": "xl_from_bits_f32",
    "to_bits_f32": "xl_to_bits_f32",
    "from_bits_f64": "xl_from_bits_f64",
    "to_bits_f64": "xl_to_bits_f64",
}

ASSIGN_OPS = {
    "=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>=",
}


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class XlcError(Exception):
    """Base error for xlc parsing, codegen, or compilation failures."""


class XlcParseError(XlcError):
    """Syntax error while parsing an .xl source file."""


class XlcCompileError(XlcError):
    """Error while compiling generated or linked C99 code."""


# ---------------------------------------------------------------------------
# AST Nodes
# ---------------------------------------------------------------------------

@dataclass
class ConstDecl:
    name: str
    xl_type: str
    expr: Any  # Expr
    raw_expr: str


@dataclass
class Param:
    name: str
    base_type: str
    dims: List[str] = field(default_factory=list)
    is_ptr: bool = False
    is_mut: bool = False
    explicit_qual: Optional[str] = None  # "const", "mut", or None

    @property
    def is_buffer(self) -> bool:
        return bool(self.dims) or self.is_ptr

    def xl_type_str(self) -> str:
        qual = f"{self.explicit_qual} " if self.explicit_qual else ""
        if self.is_ptr and not self.dims:
            return f"{qual}*{self.base_type}"
        dim_suffix = "".join(f"[{d}]" for d in self.dims)
        return f"{qual}{self.base_type}{dim_suffix}"

    def c_param_str(self) -> str:
        ctype = XL_TO_C_TYPE[self.base_type]
        if self.is_buffer:
            const_prefix = "" if self.is_mut else "const "
            return f"{const_prefix}{ctype} *{self.name}"
        return f"{ctype} {self.name}"


@dataclass
class FunctionDecl:
    name: str
    kind: str  # "fn" or "kernel"
    exported: bool
    attrs: List[str]
    params: List[Param]
    return_type: str
    body: Optional[List[Any]] = None  # List[Stmt] or None if declaration-only
    inline_c: Optional[str] = None

    def signature_str(self) -> str:
        p_str = ", ".join(f"{p.name}: {p.xl_type_str()}" for p in self.params)
        return f"{self.kind} {self.name}({p_str}) -> {self.return_type}"


@dataclass
class Module:
    source_path: str
    constants: List[ConstDecl]
    functions: List[FunctionDecl]

    @property
    def exported_functions(self) -> List[FunctionDecl]:
        return [f for f in self.functions if f.exported]


# Statements
@dataclass
class LetStmt:
    name: str
    xl_type: Optional[str]
    init: Any
    is_mut: bool = True


@dataclass
class AssignStmt:
    target: Any  # IdentExpr or IndexExpr
    op: str
    value: Any


@dataclass
class IfStmt:
    cond: Any
    then_body: List[Any]
    else_body: Optional[List[Any]] = None


@dataclass
class ForStmt:
    var: str
    start: Any
    end: Any
    inclusive: bool
    body: List[Any]


@dataclass
class WhileStmt:
    cond: Any
    body: List[Any]


@dataclass
class ReturnStmt:
    value: Optional[Any]


@dataclass
class BreakStmt:
    pass


@dataclass
class ContinueStmt:
    pass


@dataclass
class ExprStmt:
    expr: Any


@dataclass
class InlineCStmt:
    code: str


# Expressions
@dataclass
class LitExpr:
    kind: str  # "int", "float", "bool"
    value: str


@dataclass
class IdentExpr:
    name: str


@dataclass
class IndexExpr:
    base: Any
    indices: List[Any]


@dataclass
class CallExpr:
    callee: str
    args: List[Any]


@dataclass
class UnaryExpr:
    op: str
    operand: Any


@dataclass
class BinaryExpr:
    op: str
    left: Any
    right: Any


@dataclass
class ParenExpr:
    inner: Any


# ---------------------------------------------------------------------------
# Lexer
# ---------------------------------------------------------------------------

@dataclass
class Token:
    kind: str
    value: str
    line: int
    col: int
    pos: int
    end_pos: int


_MULTI_OPS = (
    "..=", "<<=", ">>=",
    "..", "->", "==", "!=", "<=", ">=", "&&", "||", "<<", ">>",
    "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=",
)

_SINGLE_OPS = set("+-*/%&|^~!=<>")
_PUNCTS = set("()[]{},;:@")


def tokenize(source: str) -> List[Token]:
    tokens: List[Token] = []
    n = len(source)
    i = 0
    line = 1
    line_start = 0

    while i < n:
        ch = source[i]

        # Whitespace
        if ch in " \t\r":
            i += 1
            continue
        if ch == "\n":
            i += 1
            line += 1
            line_start = i
            continue

        # Line comment //
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue

        # Block comment /* ... */
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            start_line = line
            i += 2
            closed = False
            while i + 1 < n:
                if source[i] == "\n":
                    line += 1
                    line_start = i + 1
                if source[i] == "*" and source[i + 1] == "/":
                    i += 2
                    closed = True
                    break
                i += 1
            if not closed:
                raise XlcParseError(f"Unterminated block comment starting at line {start_line}")
            continue

        col = i - line_start + 1

        # Identifier / Keyword
        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (source[i].isalnum() or source[i] == "_"):
                i += 1
            tokens.append(Token("IDENT", source[start:i], line, col, start, i))
            continue

        # Number (int or float, incl. hex and scientific notation)
        if ch.isdigit():
            start = i
            is_float = False
            if ch == "0" and i + 1 < n and source[i + 1] in "xX":
                i += 2
                while i < n and (source[i].isdigit() or source[i] in "abcdefABCDEF_"):
                    i += 1
                tokens.append(Token("INT", source[start:i].replace("_", ""), line, col, start, i))
                continue

            while i < n and (source[i].isdigit() or source[i] == "_"):
                i += 1
            # Decimal point (not range `..`)
            if i < n and source[i] == "." and not (i + 1 < n and source[i + 1] == "."):
                is_float = True
                i += 1
                while i < n and (source[i].isdigit() or source[i] == "_"):
                    i += 1
            # Exponent
            if i < n and source[i] in "eE":
                is_float = True
                i += 1
                if i < n and source[i] in "+-":
                    i += 1
                while i < n and (source[i].isdigit() or source[i] == "_"):
                    i += 1
            raw_num = source[start:i].replace("_", "")
            tokens.append(Token("FLOAT" if is_float else "INT", raw_num, line, col, start, i))
            continue

        # Multi-character operators
        matched_multi = None
        for op in _MULTI_OPS:
            if source.startswith(op, i):
                matched_multi = op
                break
        if matched_multi is not None:
            end_p = i + len(matched_multi)
            tokens.append(Token("OP", matched_multi, line, col, i, end_p))
            i = end_p
            continue

        if ch in _SINGLE_OPS:
            tokens.append(Token("OP", ch, line, col, i, i + 1))
            i += 1
            continue

        if ch in _PUNCTS:
            tokens.append(Token("PUNCT", ch, line, col, i, i + 1))
            i += 1
            continue

        raise XlcParseError(f"Unexpected character {ch!r} at line {line}, col {col}")

    tokens.append(Token("EOF", "", line, i - line_start + 1, n, n))
    return tokens


# ---------------------------------------------------------------------------
# Recursive-Descent Parser
# ---------------------------------------------------------------------------

class Parser:
    def __init__(self, source: str, source_path: str = "<memory>") -> None:
        self.source = source
        self.source_path = source_path
        self.tokens = tokenize(source)
        self.idx = 0

    def peek(self, offset: int = 0) -> Token:
        pos = self.idx + offset
        if pos >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[pos]

    def advance(self) -> Token:
        tok = self.tokens[self.idx]
        if self.idx < len(self.tokens) - 1:
            self.idx += 1
        return tok

    def match(self, kind: str, value: Optional[str] = None) -> Optional[Token]:
        tok = self.peek()
        if tok.kind == kind and (value is None or tok.value == value):
            return self.advance()
        return None

    def expect(self, kind: str, value: Optional[str] = None) -> Token:
        tok = self.peek()
        if tok.kind == kind and (value is None or tok.value == value):
            return self.advance()
        expected = f"{kind}({value!r})" if value is not None else kind
        raise XlcParseError(
            f"{self.source_path}:{tok.line}:{tok.col}: expected {expected}, got {tok.kind}({tok.value!r})"
        )

    def _capture_raw_brace_block(self) -> str:
        """Consume `{ ... }` balanced block and return raw inner source text."""
        open_tok = self.expect("PUNCT", "{")
        depth = 1
        while depth > 0:
            tok = self.peek()
            if tok.kind == "EOF":
                raise XlcParseError(
                    f"{self.source_path}:{open_tok.line}:{open_tok.col}: unterminated raw C block"
                )
            self.advance()
            if tok.kind == "PUNCT" and tok.value == "{":
                depth += 1
            elif tok.kind == "PUNCT" and tok.value == "}":
                depth -= 1
                if depth == 0:
                    return self.source[open_tok.end_pos : tok.pos].strip()
        return ""

    def parse_module(self) -> Module:
        constants: List[ConstDecl] = []
        functions: List[FunctionDecl] = []

        while self.peek().kind != "EOF":
            attrs: List[str] = []
            while self.match("PUNCT", "@"):
                attr_name = self.expect("IDENT").value
                attrs.append(attr_name)

            tok = self.peek()
            if tok.kind == "IDENT" and tok.value == "const":
                constants.append(self.parse_const())
            elif tok.kind == "IDENT" and tok.value in ("fn", "kernel"):
                functions.append(self.parse_function(attrs))
            elif tok.kind == "PUNCT" and tok.value == ";":
                self.advance()
            else:
                raise XlcParseError(
                    f"{self.source_path}:{tok.line}:{tok.col}: unexpected top-level token {tok.value!r}"
                )

        # If a module has no explicit @export and no `kernel` keyword, treat all top-level `fn` as exported
        if functions and not any(f.exported for f in functions):
            for fn in functions:
                fn.exported = True

        # Infer buffer mutability for each function
        for fn in functions:
            _infer_param_mutability(fn)

        return Module(source_path=self.source_path, constants=constants, functions=functions)

    def parse_const(self) -> ConstDecl:
        self.expect("IDENT", "const")
        name = self.expect("IDENT").value
        self.expect("PUNCT", ":")
        xl_type = self.expect("IDENT").value
        if xl_type not in XL_TO_C_TYPE:
            raise XlcParseError(f"Unknown XL type {xl_type!r} in const {name}")
        self.expect("OP", "=")
        start_pos = self.peek().pos
        expr = self.parse_expr()
        end_pos = self.tokens[self.idx - 1].end_pos
        raw_expr = self.source[start_pos:end_pos].strip()
        self.match("PUNCT", ";")
        return ConstDecl(name=name, xl_type=xl_type, expr=expr, raw_expr=raw_expr)

    def parse_function(self, attrs: List[str]) -> FunctionDecl:
        kind_tok = self.advance()  # "fn" or "kernel"
        kind = kind_tok.value
        name = self.expect("IDENT").value
        self.expect("PUNCT", "(")

        params: List[Param] = []
        if not self.match("PUNCT", ")"):
            while True:
                params.append(self.parse_param())
                if not self.match("PUNCT", ","):
                    break
                if self.peek().kind == "PUNCT" and self.peek().value == ")":
                    break
            self.expect("PUNCT", ")")

        return_type = "void"
        if self.match("OP", "->"):
            return_type = self.expect("IDENT").value
            if return_type not in XL_TO_C_TYPE:
                raise XlcParseError(f"Unknown return type {return_type!r} in {name}")

        exported = (kind == "kernel") or ("export" in attrs) or ("kernel" in attrs)

        body: Optional[List[Any]] = None
        inline_c: Optional[str] = None

        if self.peek().kind == "IDENT" and self.peek().value == "c_inline":
            self.advance()
            inline_c = self._capture_raw_brace_block()
        elif self.peek().kind == "PUNCT" and self.peek().value == "{":
            if "c" in attrs or "c_inline" in attrs:
                inline_c = self._capture_raw_brace_block()
            else:
                body = self.parse_block()
        else:
            # Bodyless declaration (extern / C-lowering linked)
            self.match("PUNCT", ";")

        return FunctionDecl(
            name=name,
            kind=kind,
            exported=exported,
            attrs=attrs,
            params=params,
            return_type=return_type,
            body=body,
            inline_c=inline_c,
        )

    def parse_param(self) -> Param:
        name = self.expect("IDENT").value
        self.expect("PUNCT", ":")

        explicit_qual: Optional[str] = None
        if self.peek().kind == "IDENT" and self.peek().value in ("const", "mut"):
            explicit_qual = self.advance().value

        is_ptr = False
        if self.match("OP", "*"):
            is_ptr = True
            if explicit_qual is None and self.peek().kind == "IDENT" and self.peek().value in ("const", "mut"):
                explicit_qual = self.advance().value

        base_type = self.expect("IDENT").value
        if base_type not in XL_TO_C_TYPE:
            raise XlcParseError(f"Unknown parameter type {base_type!r} for {name}")

        dims: List[str] = []
        while self.match("PUNCT", "["):
            if self.match("PUNCT", "]"):
                dims.append("")
            else:
                dim_tokens: List[str] = []
                while not (self.peek().kind == "PUNCT" and self.peek().value == "]"):
                    if self.peek().kind == "EOF":
                        raise XlcParseError(f"Unterminated array dimension in parameter {name}")
                    dim_tokens.append(self.advance().value)
                self.expect("PUNCT", "]")
                dims.append(" ".join(dim_tokens))

        is_mut = explicit_qual == "mut"
        return Param(
            name=name,
            base_type=base_type,
            dims=dims,
            is_ptr=is_ptr,
            is_mut=is_mut,
            explicit_qual=explicit_qual,
        )

    def parse_block(self) -> List[Any]:
        self.expect("PUNCT", "{")
        stmts: List[Any] = []
        while not (self.peek().kind == "PUNCT" and self.peek().value == "}"):
            if self.peek().kind == "EOF":
                raise XlcParseError(f"{self.source_path}: unterminated block '{{'")
            if self.match("PUNCT", ";"):
                continue
            stmts.append(self.parse_stmt())
        self.expect("PUNCT", "}")
        return stmts

    def parse_stmt(self) -> Any:
        tok = self.peek()

        # Inline C block inside function body: `c_inline { ... }` or `@c { ... }`
        if tok.kind == "IDENT" and tok.value == "c_inline":
            self.advance()
            return InlineCStmt(self._capture_raw_brace_block())
        if tok.kind == "PUNCT" and tok.value == "@" and self.peek(1).value in ("c", "c_inline"):
            self.advance()
            self.advance()
            return InlineCStmt(self._capture_raw_brace_block())

        if tok.kind == "IDENT" and tok.value == "let":
            return self.parse_let()
        if tok.kind == "IDENT" and tok.value == "if":
            return self.parse_if()
        if tok.kind == "IDENT" and tok.value == "for":
            return self.parse_for()
        if tok.kind == "IDENT" and tok.value == "while":
            return self.parse_while()
        if tok.kind == "IDENT" and tok.value == "return":
            return self.parse_return()
        if tok.kind == "IDENT" and tok.value == "break":
            self.advance()
            self.match("PUNCT", ";")
            return BreakStmt()
        if tok.kind == "IDENT" and tok.value == "continue":
            self.advance()
            self.match("PUNCT", ";")
            return ContinueStmt()

        # Expression or assignment
        expr = self.parse_expr()
        if self.peek().kind == "OP" and self.peek().value in ASSIGN_OPS:
            op = self.advance().value
            rhs = self.parse_expr()
            self.match("PUNCT", ";")
            return AssignStmt(target=expr, op=op, value=rhs)

        self.match("PUNCT", ";")
        return ExprStmt(expr)

    def parse_let(self) -> LetStmt:
        self.expect("IDENT", "let")
        is_mut = True
        if self.peek().kind == "IDENT" and self.peek().value == "mut":
            self.advance()
        name = self.expect("IDENT").value
        xl_type: Optional[str] = None
        if self.match("PUNCT", ":"):
            xl_type = self.expect("IDENT").value
            if xl_type not in XL_TO_C_TYPE:
                raise XlcParseError(f"Unknown type {xl_type!r} in let {name}")
        self.expect("OP", "=")
        init = self.parse_expr()
        self.match("PUNCT", ";")
        return LetStmt(name=name, xl_type=xl_type, init=init, is_mut=is_mut)

    def parse_if(self) -> IfStmt:
        self.expect("IDENT", "if")
        cond = self.parse_expr()
        then_body = self.parse_block()
        else_body: Optional[List[Any]] = None
        if self.peek().kind == "IDENT" and self.peek().value == "else":
            self.advance()
            if self.peek().kind == "IDENT" and self.peek().value == "if":
                else_body = [self.parse_if()]
            else:
                else_body = self.parse_block()
        return IfStmt(cond=cond, then_body=then_body, else_body=else_body)

    def parse_for(self) -> ForStmt:
        self.expect("IDENT", "for")
        var = self.expect("IDENT").value
        self.expect("IDENT", "in")
        start = self.parse_expr()
        if self.match("OP", "..="):
            inclusive = True
        else:
            self.expect("OP", "..")
            inclusive = False
        end = self.parse_expr()
        body = self.parse_block()
        return ForStmt(var=var, start=start, end=end, inclusive=inclusive, body=body)

    def parse_while(self) -> WhileStmt:
        self.expect("IDENT", "while")
        cond = self.parse_expr()
        body = self.parse_block()
        return WhileStmt(cond=cond, body=body)

    def parse_return(self) -> ReturnStmt:
        ret_tok = self.expect("IDENT", "return")
        nxt = self.peek()
        # Bare return if followed by `}`, `;`, EOF, or on a new line
        if (
            nxt.kind == "EOF"
            or (nxt.kind == "PUNCT" and nxt.value in ("}", ";"))
            or nxt.line > ret_tok.line
        ):
            self.match("PUNCT", ";")
            return ReturnStmt(value=None)
        val = self.parse_expr()
        self.match("PUNCT", ";")
        return ReturnStmt(value=val)

    # Expression precedence climbing
    def parse_expr(self) -> Any:
        return self.parse_or()

    def parse_or(self) -> Any:
        left = self.parse_and()
        while self.match("OP", "||"):
            left = BinaryExpr("||", left, self.parse_and())
        return left

    def parse_and(self) -> Any:
        left = self.parse_bitor()
        while self.match("OP", "&&"):
            left = BinaryExpr("&&", left, self.parse_bitor())
        return left

    def parse_bitor(self) -> Any:
        left = self.parse_bitxor()
        while self.match("OP", "|"):
            left = BinaryExpr("|", left, self.parse_bitxor())
        return left

    def parse_bitxor(self) -> Any:
        left = self.parse_bitand()
        while self.match("OP", "^"):
            left = BinaryExpr("^", left, self.parse_bitand())
        return left

    def parse_bitand(self) -> Any:
        left = self.parse_equality()
        while self.match("OP", "&"):
            left = BinaryExpr("&", left, self.parse_equality())
        return left

    def parse_equality(self) -> Any:
        left = self.parse_relational()
        while self.peek().kind == "OP" and self.peek().value in ("==", "!="):
            op = self.advance().value
            left = BinaryExpr(op, left, self.parse_relational())
        return left

    def parse_relational(self) -> Any:
        left = self.parse_shift()
        while self.peek().kind == "OP" and self.peek().value in ("<", "<=", ">", ">="):
            op = self.advance().value
            left = BinaryExpr(op, left, self.parse_shift())
        return left

    def parse_shift(self) -> Any:
        left = self.parse_additive()
        while self.peek().kind == "OP" and self.peek().value in ("<<", ">>"):
            op = self.advance().value
            left = BinaryExpr(op, left, self.parse_additive())
        return left

    def parse_additive(self) -> Any:
        left = self.parse_multiplicative()
        while self.peek().kind == "OP" and self.peek().value in ("+", "-"):
            op = self.advance().value
            left = BinaryExpr(op, left, self.parse_multiplicative())
        return left

    def parse_multiplicative(self) -> Any:
        left = self.parse_unary()
        while self.peek().kind == "OP" and self.peek().value in ("*", "/", "%"):
            op = self.advance().value
            left = BinaryExpr(op, left, self.parse_unary())
        return left

    def parse_unary(self) -> Any:
        if self.peek().kind == "OP" and self.peek().value in ("-", "+", "!", "~"):
            op = self.advance().value
            return UnaryExpr(op, self.parse_unary())
        return self.parse_postfix()

    def parse_postfix(self) -> Any:
        expr = self.parse_primary()
        while True:
            if self.match("PUNCT", "["):
                indices = [self.parse_expr()]
                while self.match("PUNCT", ","):
                    indices.append(self.parse_expr())
                self.expect("PUNCT", "]")
                expr = IndexExpr(base=expr, indices=indices)
            elif self.match("PUNCT", "("):
                if not isinstance(expr, IdentExpr):
                    raise XlcParseError("Only direct function calls are supported")
                args: List[Any] = []
                if not self.match("PUNCT", ")"):
                    while True:
                        args.append(self.parse_expr())
                        if not self.match("PUNCT", ","):
                            break
                    self.expect("PUNCT", ")")
                expr = CallExpr(callee=expr.name, args=args)
            else:
                break
        return expr

    def parse_primary(self) -> Any:
        tok = self.peek()
        if tok.kind == "INT":
            self.advance()
            return LitExpr("int", tok.value)
        if tok.kind == "FLOAT":
            self.advance()
            return LitExpr("float", tok.value)
        if tok.kind == "IDENT":
            self.advance()
            if tok.value in ("true", "false"):
                return LitExpr("bool", tok.value)
            return IdentExpr(tok.value)
        if self.match("PUNCT", "("):
            inner = self.parse_expr()
            self.expect("PUNCT", ")")
            return ParenExpr(inner)
        raise XlcParseError(
            f"{self.source_path}:{tok.line}:{tok.col}: unexpected token {tok.kind}({tok.value!r}) in expression"
        )


def parse_xl(source: str, source_path: str = "<memory>") -> Module:
    """Parse an XL source string into a Module AST."""
    return Parser(source, source_path=source_path).parse_module()


def parse_xl_file(path: Path | str) -> Module:
    """Read and parse an .xl file from disk."""
    p = Path(path)
    return parse_xl(p.read_text(encoding="utf-8"), source_path=str(p))


# ---------------------------------------------------------------------------
# Mutability Analysis
# ---------------------------------------------------------------------------

def _root_ident(expr: Any) -> Optional[str]:
    while isinstance(expr, IndexExpr):
        expr = expr.base
    if isinstance(expr, IdentExpr):
        return expr.name
    return None


def _collect_mutated_idents(stmts: Sequence[Any], out: Set[str]) -> None:
    for stmt in stmts:
        if isinstance(stmt, AssignStmt):
            root = _root_ident(stmt.target)
            if root is not None:
                out.add(root)
        elif isinstance(stmt, IfStmt):
            _collect_mutated_idents(stmt.then_body, out)
            if stmt.else_body:
                _collect_mutated_idents(stmt.else_body, out)
        elif isinstance(stmt, (ForStmt, WhileStmt)):
            _collect_mutated_idents(stmt.body, out)


def _infer_param_mutability(fn: FunctionDecl) -> None:
    mutated: Set[str] = set()
    if fn.body is not None:
        _collect_mutated_idents(fn.body, mutated)

    for p in fn.params:
        if not p.is_buffer:
            p.is_mut = False
            continue
        if p.explicit_qual == "mut":
            p.is_mut = True
        elif p.explicit_qual == "const":
            p.is_mut = False
        elif fn.body is not None:
            p.is_mut = p.name in mutated
        else:
            # Bodyless declaration or inline C without explicit qualifier:
            # treat *_out / out / dst as mutable, otherwise mutable by default
            # unless explicitly marked `const`.
            p.is_mut = True


# ---------------------------------------------------------------------------
# Strict C99 Code Generator
# ---------------------------------------------------------------------------

class C99Emitter:
    def __init__(self, module: Module) -> None:
        self.module = module
        self.param_dims: Dict[str, List[str]] = {}
        self.uses_math = False
        self.uses_bitcasts: Set[str] = set()

    def emit(self) -> str:
        fn_blocks: List[str] = []
        for fn in self.module.functions:
            if fn.body is None and fn.inline_c is None:
                raise XlcCompileError(
                    f"Kernel '{fn.name}' has no XL body or inline C; supply --c-source or a matching .c lowering."
                )
            fn_blocks.append(self._emit_function(fn))

        lines: List[str] = [
            f"/* Auto-generated strict C99 by xlc (tools/xlc.py) from {Path(self.module.source_path).name} */",
            "#include <stdbool.h>",
            "#include <stddef.h>",
            "#include <stdint.h>",
            "#include <string.h>",
        ]
        if self.uses_math:
            lines.append("#include <math.h>")
        lines.extend([
            "",
            "#if defined(_WIN32)",
            "#define XL_API __declspec(dllexport)",
            "#else",
            "#define XL_API __attribute__((visibility(\"default\")))",
            "#endif",
            "",
        ])

        if self.uses_bitcasts:
            lines.extend(self._emit_bitcast_helpers())

        if self.module.constants:
            for c in self.module.constants:
                ctype = XL_TO_C_TYPE[c.xl_type]
                expr_c = self._emit_expr(c.expr, float_suffix=(c.xl_type == "f32"))
                lines.append(f"#define {c.name} (({ctype})({expr_c}))")
            lines.append("")

        for blk in fn_blocks:
            lines.append(blk)
            lines.append("")

        return "\n".join(lines).rstrip() + "\n"

    def _emit_bitcast_helpers(self) -> List[str]:
        helpers: List[str] = []
        if "xl_from_bits_f32" in self.uses_bitcasts:
            helpers.extend([
                "static inline float xl_from_bits_f32(uint32_t u) {",
                "    float f = 0.0f;",
                "    memcpy(&f, &u, sizeof(f));",
                "    return f;",
                "}",
                "",
            ])
        if "xl_to_bits_f32" in self.uses_bitcasts:
            helpers.extend([
                "static inline uint32_t xl_to_bits_f32(float f) {",
                "    uint32_t u = 0u;",
                "    memcpy(&u, &f, sizeof(u));",
                "    return u;",
                "}",
                "",
            ])
        if "xl_from_bits_f64" in self.uses_bitcasts:
            helpers.extend([
                "static inline double xl_from_bits_f64(uint64_t u) {",
                "    double d = 0.0;",
                "    memcpy(&d, &u, sizeof(d));",
                "    return d;",
                "}",
                "",
            ])
        if "xl_to_bits_f64" in self.uses_bitcasts:
            helpers.extend([
                "static inline uint64_t xl_to_bits_f64(double d) {",
                "    uint64_t u = 0u;",
                "    memcpy(&u, &d, sizeof(u));",
                "    return u;",
                "}",
                "",
            ])
        return helpers

    def _emit_function(self, fn: FunctionDecl) -> str:
        self.param_dims = {p.name: p.dims for p in fn.params if p.dims}
        qualifier = "XL_API" if fn.exported else "static inline"
        ret_c = XL_TO_C_TYPE[fn.return_type]
        if fn.params:
            params_c = ", ".join(p.c_param_str() for p in fn.params)
        else:
            params_c = "void"

        lines = [f"{qualifier} {ret_c} {fn.name}({params_c}) {{"]
        if fn.inline_c is not None:
            for raw_line in fn.inline_c.splitlines():
                lines.append(f"    {raw_line}" if raw_line.strip() else "")
        elif fn.body is not None:
            for stmt in fn.body:
                lines.extend(self._emit_stmt(stmt, indent=1, ret_type=fn.return_type))
        lines.append("}")
        return "\n".join(lines)

    def _emit_stmt(self, stmt: Any, indent: int, ret_type: str) -> List[str]:
        pad = "    " * indent
        if isinstance(stmt, InlineCStmt):
            return [f"{pad}{ln}" if ln.strip() else "" for ln in stmt.code.splitlines()]

        if isinstance(stmt, LetStmt):
            ctype = XL_TO_C_TYPE[stmt.xl_type] if stmt.xl_type else "float"
            use_f = stmt.xl_type == "f32"
            val_c = self._emit_expr(stmt.init, float_suffix=use_f)
            return [f"{pad}{ctype} {stmt.name} = {val_c};"]

        if isinstance(stmt, AssignStmt):
            lhs_c = self._emit_expr(stmt.target, float_suffix=False)
            rhs_c = self._emit_expr(stmt.value, float_suffix=False)
            return [f"{pad}{lhs_c} {stmt.op} {rhs_c};"]

        if isinstance(stmt, IfStmt):
            cond_c = self._emit_expr(stmt.cond, float_suffix=False)
            out = [f"{pad}if ({cond_c}) {{"]
            for s in stmt.then_body:
                out.extend(self._emit_stmt(s, indent + 1, ret_type))
            if stmt.else_body is not None:
                if len(stmt.else_body) == 1 and isinstance(stmt.else_body[0], IfStmt):
                    elif_lines = self._emit_stmt(stmt.else_body[0], indent, ret_type)
                    elif_lines[0] = f"{pad}}} else {elif_lines[0].lstrip()}"
                    out.extend(elif_lines)
                else:
                    out.append(f"{pad}}} else {{")
                    for s in stmt.else_body:
                        out.extend(self._emit_stmt(s, indent + 1, ret_type))
                    out.append(f"{pad}}}")
            else:
                out.append(f"{pad}}}")
            return out

        if isinstance(stmt, ForStmt):
            start_c = self._emit_expr(stmt.start, float_suffix=False)
            end_c = self._emit_expr(stmt.end, float_suffix=False)
            cmp_op = "<=" if stmt.inclusive else "<"
            out = [
                f"{pad}for (size_t {stmt.var} = (size_t)({start_c}); "
                f"{stmt.var} {cmp_op} (size_t)({end_c}); ++{stmt.var}) {{"
            ]
            for s in stmt.body:
                out.extend(self._emit_stmt(s, indent + 1, ret_type))
            out.append(f"{pad}}}")
            return out

        if isinstance(stmt, WhileStmt):
            cond_c = self._emit_expr(stmt.cond, float_suffix=False)
            out = [f"{pad}while ({cond_c}) {{"]
            for s in stmt.body:
                out.extend(self._emit_stmt(s, indent + 1, ret_type))
            out.append(f"{pad}}}")
            return out

        if isinstance(stmt, ReturnStmt):
            if stmt.value is None:
                return [f"{pad}return;"]
            val_c = self._emit_expr(stmt.value, float_suffix=(ret_type == "f32"))
            return [f"{pad}return {val_c};"]

        if isinstance(stmt, BreakStmt):
            return [f"{pad}break;"]

        if isinstance(stmt, ContinueStmt):
            return [f"{pad}continue;"]

        if isinstance(stmt, ExprStmt):
            return [f"{pad}{self._emit_expr(stmt.expr, float_suffix=False)};"]

        raise XlcCompileError(f"Unsupported statement node: {type(stmt).__name__}")

    def _emit_expr(self, expr: Any, float_suffix: bool = False) -> str:
        if isinstance(expr, LitExpr):
            if expr.kind == "float":
                return f"{expr.value}f" if float_suffix else expr.value
            return expr.value

        if isinstance(expr, IdentExpr):
            return expr.name

        if isinstance(expr, ParenExpr):
            return f"({self._emit_expr(expr.inner, float_suffix=float_suffix)})"

        if isinstance(expr, UnaryExpr):
            return f"({expr.op}{self._emit_expr(expr.operand, float_suffix=float_suffix)})"

        if isinstance(expr, BinaryExpr):
            lhs = self._emit_expr(expr.left, float_suffix=float_suffix)
            rhs = self._emit_expr(expr.right, float_suffix=float_suffix)
            return f"({lhs} {expr.op} {rhs})"

        if isinstance(expr, IndexExpr):
            base_c = self._emit_expr(expr.base, float_suffix=False)
            if len(expr.indices) == 1:
                idx_c = self._emit_expr(expr.indices[0], float_suffix=False)
                return f"{base_c}[{idx_c}]"
            # Multi-dimensional indexing K[i, k] -> K[(size_t)(i) * (size_t)(D) + (size_t)(k)]
            dims = self.param_dims.get(base_c, [])
            if len(dims) != len(expr.indices):
                raise XlcCompileError(
                    f"Multi-dimensional indexing on '{base_c}' expects {len(dims)} dims, got {len(expr.indices)}"
                )
            flat_terms: List[str] = []
            for d_i, idx_expr in enumerate(expr.indices):
                idx_c = f"(size_t)({self._emit_expr(idx_expr, float_suffix=False)})"
                stride_dims = dims[d_i + 1 :]
                if stride_dims:
                    stride = " * ".join(f"(size_t)({d})" for d in stride_dims)
                    flat_terms.append(f"({idx_c} * {stride})")
                else:
                    flat_terms.append(idx_c)
            return f"{base_c}[{' + '.join(flat_terms)}]"

        if isinstance(expr, CallExpr):
            callee = expr.callee
            # XL type cast: f32(x), u32(x), usize(x), i32(x), f64(x), ...
            if callee in XL_TO_C_TYPE and callee != "void":
                if len(expr.args) != 1:
                    raise XlcCompileError(f"Type cast {callee}() expects 1 argument, got {len(expr.args)}")
                arg_c = self._emit_expr(expr.args[0], float_suffix=(callee == "f32"))
                return f"(({XL_TO_C_TYPE[callee]})({arg_c}))"

            if callee in BITCAST_BUILTINS:
                helper = BITCAST_BUILTINS[callee]
                self.uses_bitcasts.add(helper)
                args_c = ", ".join(self._emit_expr(a, float_suffix=False) for a in expr.args)
                return f"{helper}({args_c})"

            if callee in MATH_BUILTINS_F32:
                self.uses_math = True
                c_fn = MATH_BUILTINS_F32[callee]
                args_c = ", ".join(self._emit_expr(a, float_suffix=True) for a in expr.args)
                return f"{c_fn}({args_c})"

            args_c = ", ".join(self._emit_expr(a, float_suffix=False) for a in expr.args)
            return f"{callee}({args_c})"

        raise XlcCompileError(f"Unsupported expression node: {type(expr).__name__}")


def emit_c99(module: Module) -> str:
    """Generate strict C99 source code from a parsed XL Module."""
    return C99Emitter(module).emit()


# ---------------------------------------------------------------------------
# Typed Python ctypes Wrapper Generator
# ---------------------------------------------------------------------------

def _eval_const_for_python(c: ConstDecl) -> str:
    """Render an XL constant expression as a clean Python expression."""
    raw = c.raw_expr
    if c.xl_type in ("usize", "isize", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64"):
        # Integer division `/` in XL constants -> `//` in Python
        return re.sub(r"(?<!/)/(?!/)", "//", raw)
    return raw


def emit_python_wrapper(module: Module, lib_filename: str) -> str:
    """Generate a typed Python ctypes wrapper module for all exported XL kernels."""
    exported = module.exported_functions
    lines: List[str] = [
        '"""',
        f"Auto-generated typed Python ctypes wrapper for {Path(module.source_path).name}.",
        f"Generated by xlc (tools/xlc.py). Native library: {lib_filename}",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "import ctypes",
        "from pathlib import Path",
        "from typing import Any, Dict, List, MutableSequence, Optional, Sequence, Tuple, Union",
        "",
        f"SOURCE_XL = {Path(module.source_path).name!r}",
        f"LIB_PATH = Path(__file__).resolve().with_name({lib_filename!r})",
        "LIB = ctypes.CDLL(str(LIB_PATH))",
        "",
    ]

    # Constants
    const_names: List[str] = []
    if module.constants:
        for c in module.constants:
            lines.append(f"{c.name} = {_eval_const_for_python(c)}")
            const_names.append(c.name)
        lines.append("")
    lines.append(
        "CONSTANTS: Dict[str, Union[int, float, bool]] = {"
        + ", ".join(f"{n!r}: {n}" for n in const_names)
        + "}"
    )
    lines.append(f"KERNELS: List[str] = {[f.name for f in exported]!r}")
    lines.append("")

    # Buffer marshaling helper
    lines.extend([
        "def _as_c_buffer(buf: Any, ctype: Any, is_mut: bool) -> Tuple[Any, Optional[Any]]:",
        '    """Convert Python sequence/ctypes array to a ctypes pointer/array.',
        "",
        "    Returns (c_arg, writeback_buf). If a Python list/bytearray was copied",
        "    into a temporary ctypes array for a mutable parameter, writeback_buf",
        "    holds the temporary ctypes array so changes are synced back after call.",
        '    """',
        "    if buf is None:",
        "        return None, None",
        "    if isinstance(buf, ctypes.Array) and buf._type_ is ctype:",
        "        return buf, None",
        "    if isinstance(buf, ctypes._Pointer):",
        "        return buf, None",
        "    arr = (ctype * len(buf))(*buf)",
        "    return arr, (arr if is_mut and isinstance(buf, (list, bytearray)) else None)",
        "",
        "",
        "def _sync_back(py_buf: Any, c_arr: Optional[Any]) -> None:",
        "    if c_arr is None or py_buf is None:",
        "        return",
        "    if isinstance(py_buf, bytearray):",
        "        py_buf[:] = bytes(c_arr)",
        "    else:",
        "        py_buf[:] = list(c_arr)",
        "",
    ])

    # Configure ctypes argtypes / restype
    for fn in exported:
        argtypes = []
        for p in fn.params:
            ct = XL_TO_CTYPES[p.base_type]
            if p.is_buffer:
                argtypes.append(f"ctypes.POINTER({ct})")
            else:
                argtypes.append(ct)
        restype = XL_TO_CTYPES[fn.return_type]
        lines.append(f"LIB.{fn.name}.argtypes = [{', '.join(argtypes)}]")
        lines.append(f"LIB.{fn.name}.restype = {restype}")
    lines.append("")

    # Typed Python wrapper functions
    for fn in exported:
        py_params: List[str] = []
        for p in fn.params:
            py_scalar = XL_TO_PY_SCALAR[p.base_type]
            if p.is_buffer:
                if p.is_mut:
                    if p.base_type == "u8":
                        ann = "Optional[Union[MutableSequence[int], bytearray, ctypes.Array]]"
                    else:
                        ann = f"Optional[Union[MutableSequence[{py_scalar}], ctypes.Array]]"
                else:
                    if p.base_type == "u8":
                        ann = "Optional[Union[Sequence[int], bytes, bytearray, ctypes.Array]]"
                    else:
                        ann = f"Optional[Union[Sequence[{py_scalar}], ctypes.Array]]"
            else:
                ann = py_scalar
            py_params.append(f"{p.name}: {ann}")

        ret_ann = XL_TO_PY_SCALAR[fn.return_type]
        lines.append(f"def {fn.name}(")
        for i, pp in enumerate(py_params):
            comma = "," if i < len(py_params) - 1 else ""
            lines.append(f"    {pp}{comma}")
        lines.append(f") -> {ret_ann}:")
        lines.append(f'    """Native XL kernel: `{fn.signature_str()}`."""')

        call_args: List[str] = []
        writebacks: List[Tuple[str, str]] = []
        for p in fn.params:
            if p.is_buffer:
                ct = XL_TO_CTYPES[p.base_type]
                lines.append(
                    f"    _c_{p.name}, _wb_{p.name} = _as_c_buffer({p.name}, {ct}, {p.is_mut!r})"
                )
                call_args.append(f"_c_{p.name}")
                if p.is_mut:
                    writebacks.append((p.name, f"_wb_{p.name}"))
            else:
                ct = XL_TO_CTYPES[p.base_type]
                call_args.append(f"{ct}({p.name})")

        call_expr = f"LIB.{fn.name}({', '.join(call_args)})"
        if fn.return_type == "void":
            lines.append(f"    {call_expr}")
            for pname, wb in writebacks:
                lines.append(f"    _sync_back({pname}, {wb})")
            lines.append("    return None")
        else:
            lines.append(f"    _res = {call_expr}")
            for pname, wb in writebacks:
                lines.append(f"    _sync_back({pname}, {wb})")
            if fn.return_type == "bool":
                lines.append("    return bool(_res)")
            elif fn.return_type in ("f32", "f64"):
                lines.append("    return float(_res)")
            else:
                lines.append("    return int(_res)")
        lines.append("")

    lines.append(
        "__all__ = "
        + repr(["LIB", "LIB_PATH", "KERNELS", "CONSTANTS", "SOURCE_XL", *const_names, *[f.name for f in exported]])
    )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Compiler Driver
# ---------------------------------------------------------------------------

def shared_lib_name(base_name: str) -> str:
    sys_name = platform.system()
    if sys_name == "Windows":
        return f"{base_name}.dll"
    if sys_name == "Darwin":
        return f"lib{base_name}.dylib"
    return f"lib{base_name}.so"


def wrapper_module_name(base_name: str) -> str:
    if base_name.endswith("_xl"):
        return f"{base_name}.py"
    return f"{base_name}_xl.py"


def find_c_compiler(preferred: Optional[str] = None) -> str:
    candidates = [preferred] if preferred else ["gcc", "cc", "clang"]
    for cand in candidates:
        if not cand:
            continue
        found = shutil.which(cand)
        if found:
            return found
    raise XlcCompileError(f"No C compiler found on PATH (tried: {', '.join(c for c in candidates if c)})")


def _discover_matching_c_lowering(xl_path: Path) -> Optional[Path]:
    stem = xl_path.stem
    for candidate in (
        xl_path.with_suffix(".c"),
        xl_path.with_name(f"{stem}_runtime.c"),
    ):
        if candidate.is_file():
            return candidate
    return None


@dataclass
class BuildResult:
    source_xl: str
    c_path: str
    lib_path: Optional[str]
    wrapper_path: Optional[str]
    compiler: Optional[str]
    compile_cmd: List[str]
    used_external_c: bool
    kernels: List[str]


def build_xl(
    xl_path: Path | str,
    out_dir: Path | str,
    *,
    cc: Optional[str] = None,
    c_source: Optional[Path | str] = None,
    module_name: Optional[str] = None,
    emit_c_only: bool = False,
) -> BuildResult:
    """Compile an .xl file into C99, native shared library, and typed Python wrapper."""
    xl_p = Path(xl_path).resolve()
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)

    module = parse_xl_file(xl_p)
    base_name = module_name or xl_p.stem

    has_bodyless = any(f.body is None and f.inline_c is None for f in module.functions)
    used_external_c = False

    if c_source is not None:
        ext_c = Path(c_source).resolve()
        if not ext_c.is_file():
            raise XlcCompileError(f"Specified C lowering file not found: {ext_c}")
        c_path = out_p / f"{base_name}.c"
        shutil.copyfile(ext_c, c_path)
        used_external_c = True
    elif has_bodyless:
        discovered = _discover_matching_c_lowering(xl_p)
        if discovered is None:
            raise XlcCompileError(
                f"{xl_p.name} contains bodyless kernel declarations and no matching .c lowering "
                f"({xl_p.stem}.c or {xl_p.stem}_runtime.c) was found. Pass --c-source <file.c>."
            )
        c_path = out_p / f"{base_name}.c"
        shutil.copyfile(discovered, c_path)
        used_external_c = True
    else:
        c_code = emit_c99(module)
        c_path = out_p / f"{base_name}.c"
        c_path.write_text(c_code, encoding="utf-8")

    if emit_c_only:
        return BuildResult(
            source_xl=str(xl_p),
            c_path=str(c_path),
            lib_path=None,
            wrapper_path=None,
            compiler=None,
            compile_cmd=[],
            used_external_c=used_external_c,
            kernels=[f.name for f in module.exported_functions],
        )

    compiler = find_c_compiler(cc)
    lib_fname = shared_lib_name(base_name)
    lib_path = out_p / lib_fname

    cmd: List[str] = [
        compiler,
        "-std=c99",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-shared",
    ]
    if platform.system() != "Windows":
        cmd.append("-fPIC")
    cmd.extend([str(c_path), "-o", str(lib_path), "-lm"])

    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not lib_path.is_file():
        raise XlcCompileError(
            f"C99 compilation failed (exit {proc.returncode}):\n"
            f"Command: {' '.join(cmd)}\n"
            f"Stderr:\n{proc.stderr.strip()}"
        )

    wrapper_code = emit_python_wrapper(module, lib_fname)
    wrapper_path = out_p / wrapper_module_name(base_name)
    wrapper_path.write_text(wrapper_code, encoding="utf-8")

    return BuildResult(
        source_xl=str(xl_p),
        c_path=str(c_path),
        lib_path=str(lib_path),
        wrapper_path=str(wrapper_path),
        compiler=compiler,
        compile_cmd=cmd,
        used_external_c=used_external_c,
        kernels=[f.name for f in module.exported_functions],
    )


def inspect_module_dict(module: Module) -> Dict[str, Any]:
    return {
        "source": module.source_path,
        "constants": [
            {"name": c.name, "type": c.xl_type, "expr": c.raw_expr}
            for c in module.constants
        ],
        "functions": [
            {
                "name": f.name,
                "kind": f.kind,
                "exported": f.exported,
                "attrs": f.attrs,
                "return_type": f.return_type,
                "has_body": f.body is not None or f.inline_c is not None,
                "params": [
                    {
                        "name": p.name,
                        "type": p.base_type,
                        "dims": p.dims,
                        "is_buffer": p.is_buffer,
                        "is_mut": p.is_mut,
                        "c_param": p.c_param_str(),
                    }
                    for p in f.params
                ],
            }
            for f in module.functions
        ],
    }


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def _cmd_inspect(args: argparse.Namespace) -> int:
    module = parse_xl_file(args.input)
    info = inspect_module_dict(module)
    if args.json:
        print(json.dumps(info, indent=2))
        return 0

    print(f"XL Source: {info['source']}")
    if info["constants"]:
        print(f"Constants ({len(info['constants'])}):")
        for c in info["constants"]:
            print(f"  const {c['name']}: {c['type']} = {c['expr']}")
    print(f"Functions ({len(info['functions'])}):")
    for f in info["functions"]:
        tag = "@export" if f["exported"] else "helper"
        body_tag = "body" if f["has_body"] else "extern"
        p_str = ", ".join(p["c_param"] for p in f["params"])
        print(f"  [{tag} | {body_tag}] {f['kind']} {f['name']}({p_str}) -> {f['return_type']}")
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    res = build_xl(
        args.input,
        args.out,
        cc=args.cc,
        c_source=args.c_source,
        module_name=args.name,
        emit_c_only=args.emit_c_only,
    )
    if args.json:
        print(json.dumps(asdict(res), indent=2))
        return 0

    mode = "linked-c" if res.used_external_c else "xl->c99"
    print(f"[xlc] built {Path(res.source_xl).name} ({mode})")
    print(f"  C99:     {res.c_path}")
    if res.lib_path:
        print(f"  Native:  {res.lib_path}")
    if res.wrapper_path:
        print(f"  Wrapper: {res.wrapper_path}")
    print(f"  Kernels: {', '.join(res.kernels)}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="xlc",
        description="XL kernel compiler: .xl -> strict C99 -> native shared library -> typed Python ctypes wrapper",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Parse an .xl file and display constants & kernel signatures")
    p_inspect.add_argument("input", help="Path to input .xl file")
    p_inspect.add_argument("--json", action="store_true", help="Emit JSON output")
    p_inspect.set_defaults(func=_cmd_inspect)

    p_build = sub.add_parser("build", help="Compile an .xl file to C99, native .dll/.so/.dylib, and Python wrapper")
    p_build.add_argument("input", help="Path to input .xl file")
    p_build.add_argument("--out", "-o", required=True, help="Output directory for generated artifacts")
    p_build.add_argument("--cc", default=None, help="C compiler binary (default: gcc/cc/clang)")
    p_build.add_argument("--c-source", default=None, help="Optional external C99 lowering file to link instead of codegen")
    p_build.add_argument("--name", default=None, help="Override base output name")
    p_build.add_argument("--emit-c-only", action="store_true", help="Only emit C99 source without compiling")
    p_build.add_argument("--json", action="store_true", help="Emit JSON build report")
    p_build.set_defaults(func=_cmd_build)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except XlcError as exc:
        print(f"xlc error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
