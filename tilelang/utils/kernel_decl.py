"""Lightweight C/HIP/CUDA ``__global__`` kernel declaration scanner."""

from __future__ import annotations

from dataclasses import dataclass

_KERNEL_ATTR_NAMES = frozenset(
    {
        "__attribute__",
        "__attribute",
        "__launch_bounds__",
        "__cluster_dims__",
        "__declspec",
        "alignas",
    }
)

_RAW_STRING_PREFIXES = ("u8R", "LR", "uR", "UR", "R")


@dataclass(frozen=True)
class GlobalKernelDecl:
    """One parsed ``__global__ void`` kernel declaration."""

    global_start: int
    name: str
    lparen_pos: int
    is_extern_c: bool


def _skip_ws_and_comments(code: str, pos: int) -> int:
    n = len(code)
    while pos < n:
        ch = code[pos]
        if ch.isspace():
            pos += 1
        elif ch == "/" and pos + 1 < n and code[pos + 1] == "/":
            nl = code.find("\n", pos + 2)
            pos = n if nl == -1 else nl + 1
        elif ch == "/" and pos + 1 < n and code[pos + 1] == "*":
            end = code.find("*/", pos + 2)
            pos = n if end == -1 else end + 2
        else:
            break
    return pos


def _skip_quoted_literal(code: str, pos: int) -> int:
    quote = code[pos]
    pos += 1
    n = len(code)
    while pos < n:
        ch = code[pos]
        if ch == "\\" and pos + 1 < n:
            if code[pos + 1] == "\r" and pos + 2 < n and code[pos + 2] == "\n":
                pos += 3
                continue
            pos += 2
            continue
        if ch == "\n":
            return pos
        pos += 1
        if ch == quote:
            return pos
    return n


def _match_raw_string(code: str, pos: int) -> int:
    """If *pos* starts a C++11 raw string literal, return the index past its closing quote, else -1."""
    n = len(code)
    for prefix in _RAW_STRING_PREFIXES:
        plen = len(prefix)
        if code.startswith(prefix, pos) and pos + plen < n and code[pos + plen] == '"':
            if pos > 0 and (code[pos - 1].isalnum() or code[pos - 1] == "_"):
                return -1
            delim_start = pos + plen + 1
            open_paren = code.find("(", delim_start)
            if open_paren == -1:
                return n
            delim = code[delim_start:open_paren]
            if any(c.isspace() or c in ("\\", ")", '"') for c in delim):
                return -1
            closing = ")" + delim + '"'
            end = code.find(closing, open_paren + 1)
            return n if end == -1 else end + len(closing)
    return -1


def _skip_numeric_literal(code: str, pos: int) -> int:
    """Skip a C++ numeric literal including C++14 ``'`` digit separators and exponents."""
    n = len(code)
    pos += 1
    while pos < n:
        ch = code[pos]
        if ch.isalnum() or ch in ("_", ".", "'"):
            if ch in ("e", "E", "p", "P") and pos + 1 < n and code[pos + 1] in ("+", "-"):
                pos += 2
                continue
            pos += 1
            continue
        break
    return pos


def _skip_balanced(code: str, pos: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    n = len(code)
    while pos < n:
        ch = code[pos]
        if ch.isdigit() or (ch == "." and pos + 1 < n and code[pos + 1].isdigit()):
            pos = _skip_numeric_literal(code, pos)
            continue
        raw_end = _match_raw_string(code, pos)
        if raw_end != -1:
            pos = raw_end
            continue
        if ch in ('"', "'"):
            pos = _skip_quoted_literal(code, pos)
            continue
        if ch == "/" and pos + 1 < n and code[pos + 1] in ("/", "*"):
            pos = _skip_ws_and_comments(code, pos)
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return pos + 1
        pos += 1
    return -1


def _skip_preprocessor_directive(code: str, pos: int) -> int:
    """Skip a preprocessor directive line, including line continuations and multi-line ``/* */`` comments."""
    n = len(code)
    while pos < n:
        ch = code[pos]
        if ch == "\\" and pos + 1 < n:
            if code[pos + 1] == "\n":
                pos += 2
                continue
            if code[pos + 1] == "\r" and pos + 2 < n and code[pos + 2] == "\n":
                pos += 3
                continue
            pos += 2
            continue
        if ch == "\n":
            return pos + 1
        if ch == "/" and pos + 1 < n and code[pos + 1] == "/":
            nl = code.find("\n", pos + 2)
            return n if nl == -1 else nl + 1
        if ch == "/" and pos + 1 < n and code[pos + 1] == "*":
            end = code.find("*/", pos + 2)
            pos = n if end == -1 else end + 2
            continue
        if ch.isdigit() or (ch == "." and pos + 1 < n and code[pos + 1].isdigit()):
            pos = _skip_numeric_literal(code, pos)
            continue
        raw_end = _match_raw_string(code, pos)
        if raw_end != -1:
            pos = raw_end
            continue
        if ch in ('"', "'"):
            pos = _skip_quoted_literal(code, pos)
            continue
        pos += 1
    return n


def iter_global_kernel_decls(code: str) -> list[GlobalKernelDecl]:
    """Extract ``__global__ void`` kernel declarations, handling nested attributes and C++17 literals."""
    decls: list[GlobalKernelDecl] = []
    n = len(code)
    pos = 0
    at_line_start = True
    prev_extern = False
    prev_extern_c = False
    prev_void = False
    brace_depth = 0
    extern_c_depths: list[int] = []

    while pos < n:
        ch = code[pos]
        if ch in " \t\r\f\v":
            pos += 1
            continue
        if ch == "\n":
            pos += 1
            at_line_start = True
            continue
        if ch == "/" and pos + 1 < n and code[pos + 1] in ("/", "*"):
            end = _skip_ws_and_comments(code, pos)
            if "\n" in code[pos:end]:
                at_line_start = True
            pos = end
            continue
        if at_line_start and ch == "#":
            pos = _skip_preprocessor_directive(code, pos)
            at_line_start = True
            prev_extern = False
            prev_extern_c = False
            prev_void = False
            continue

        at_line_start = False

        if ch.isdigit() or (ch == "." and pos + 1 < n and code[pos + 1].isdigit()):
            pos = _skip_numeric_literal(code, pos)
            prev_extern = False
            prev_extern_c = False
            prev_void = False
            continue

        raw_end = _match_raw_string(code, pos)
        if raw_end != -1:
            pos = raw_end
            prev_extern = False
            prev_extern_c = False
            prev_void = False
            continue

        if ch in ('"', "'"):
            end = _skip_quoted_literal(code, pos)
            if prev_extern and code[pos:end] == '"C"':
                prev_extern_c = True
            else:
                prev_extern_c = False
            prev_extern = False
            prev_void = False
            pos = end
            continue

        if ch == "{":
            brace_depth += 1
            if prev_extern_c:
                extern_c_depths.append(brace_depth)
            prev_extern = False
            prev_extern_c = False
            prev_void = False
            pos += 1
            continue

        if ch == "}":
            if extern_c_depths and extern_c_depths[-1] == brace_depth:
                extern_c_depths.pop()
            if brace_depth > 0:
                brace_depth -= 1
            prev_extern = False
            prev_extern_c = False
            prev_void = False
            pos += 1
            continue

        if ch == "[" and pos + 1 < n and code[pos + 1] == "[":
            after = _skip_balanced(code, pos, "[", "]")
            if after == -1:
                break
            pos = after
            prev_extern = False
            continue

        if ch.isalpha() or ch == "_":
            start = pos
            pos += 1
            while pos < n and (code[pos].isalnum() or code[pos] == "_"):
                pos += 1
            tok = code[start:pos]
            if tok == "extern":
                prev_extern = True
                prev_extern_c = False
                prev_void = False
                continue
            if tok == "void":
                prev_extern = False
                prev_void = True
                continue
            if tok in _KERNEL_ATTR_NAMES:
                nxt = _skip_ws_and_comments(code, pos)
                if nxt < n and code[nxt] == "(":
                    after = _skip_balanced(code, nxt, "(", ")")
                    if after == -1:
                        break
                    pos = after
                    prev_extern = False
                    continue
            if tok == "__global__":
                is_extern_c = prev_extern_c or bool(extern_c_depths)
                saw_void = prev_void
                prev_extern = False
                prev_extern_c = False
                prev_void = False
                scan = _skip_ws_and_comments(code, pos)
                while scan < n:
                    if code[scan] == "[" and scan + 1 < n and code[scan + 1] == "[":
                        after = _skip_balanced(code, scan, "[", "]")
                        if after == -1:
                            break
                        scan = _skip_ws_and_comments(code, after)
                        continue
                    if code[scan] in (";", "{", "}"):
                        break
                    if code[scan].isalpha() or code[scan] == "_":
                        tstart = scan
                        scan += 1
                        while scan < n and (code[scan].isalnum() or code[scan] == "_"):
                            scan += 1
                        ident = code[tstart:scan]
                        nxt = _skip_ws_and_comments(code, scan)
                        if ident == "void" and not (nxt < n and code[nxt] == "("):
                            saw_void = True
                            scan = nxt
                            continue
                        if nxt < n and code[nxt] == "(":
                            if ident == "void":
                                break
                            if ident in _KERNEL_ATTR_NAMES:
                                after = _skip_balanced(code, nxt, "(", ")")
                                if after == -1:
                                    break
                                scan = _skip_ws_and_comments(code, after)
                                continue
                            if ident.startswith("__") and ident.endswith("__"):
                                after = _skip_balanced(code, nxt, "(", ")")
                                if after == -1:
                                    break
                                after_ws = _skip_ws_and_comments(code, after)
                                if after_ws < n and code[after_ws] not in ("{", ";"):
                                    scan = after_ws
                                    continue
                            if saw_void:
                                decls.append(GlobalKernelDecl(start, ident, nxt, is_extern_c))
                                pos = nxt + 1
                            break
                        scan = nxt
                        continue
                    break
                continue
            prev_extern = False
            prev_extern_c = False
            prev_void = False
            continue

        prev_extern = False
        prev_extern_c = False
        prev_void = False
        pos += 1

    return decls
