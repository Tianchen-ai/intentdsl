"""Read-only language reference and static shape checks. No device or JIT required."""

from functools import lru_cache
from importlib.resources import files
import math
import re
from typing import TypedDict

from .unified.shapes import check_reshape, named_contraction, reduction_axes, window_shape
from .unified.types import DTYPES, SCALARS, Type, broadcast


@lru_cache(maxsize=1)
def _manual():
    text = files("intentdsl").joinpath("authoring.md").read_text(encoding="utf-8")
    chapters, aliases = {}, {}
    for chapter in text.split("\n## ")[1:]:
        name, contents = chapter.split("\n", 1)
        chapters[name] = contents.strip()
        entries = chapters[name].split("\n", 1)[0]
        for key in re.findall(r"\bI\.(\w+)", entries):
            aliases[key] = name
    for symbol in SCALARS:
        aliases.setdefault(symbol, "arithmetic")
    for dtype in DTYPES:
        aliases.setdefault(dtype, "types")
    return chapters, aliases


def _symbol(name):
    key = name.strip().split("(", 1)[0].strip().removeprefix("@")
    return key.removeprefix("intentdsl.").removeprefix("I.")


def _chapter(name):
    chapters, aliases = _manual()
    key = _symbol(name)
    if key in chapters:
        return key
    if key.startswith("arg_reduce.") and key[11:] in {"min", "max"}:
        return "reduction"
    if key.startswith("reduce.") and key[7:] in {"sum", "mean", "max", "min", "all", "any"}:
        return "reduction"
    return aliases.get(key)


def _terms(text):
    return set(re.findall(r"[a-z0-9_]+", text.casefold()))


def search(query: str) -> str:
    """Find relevant chapters by concept or API name."""
    chapters, aliases = _manual()
    q, exact = _terms(query), _chapter(query)

    def score(key):
        names = {s.lower() for s, chapter in aliases.items() if chapter == key}
        return (key == exact, len(q & _terms(key)), len(q & names), len(q & _terms(chapters[key])))
    names = sorted(chapters, key=score, reverse=True)

    def snippet(key):
        parts = chapters[key].split("\n\n")
        return max(parts, key=lambda part: len(q & _terms(part))).replace("\n", " ")[:480]

    return "\n".join(f"{k} — {snippet(k)}" for k in names[:4] if any(score(k))) or (
        "Available chapters include " + ", ".join(chapters)
    )


def api(name: str) -> str:
    """Look up an IntentDSL symbol, e.g. I.unfold or I.arg_reduce.max."""
    key = _chapter(name)
    if key is None:
        return f"Unknown symbol {name!r}.\n{search(name)}"
    symbol = _symbol(name)
    prefix = ""
    if symbol in SCALARS:
        arity, family = SCALARS[symbol]
        prefix = f"I.{symbol} takes {arity} {family} operand(s).\n"
    return prefix + _manual()[0][key]


def chapter(id: str) -> str:
    """Read one reference chapter. An empty id lists the chapters."""
    docs, _ = _manual()
    return docs.get(id, "Available chapters include " + ", ".join(docs))


def _shape(values):
    values = tuple(values)
    if any(type(v) is not int or v < 0 for v in values):
        raise ValueError("expected nonnegative static integer extents")
    return values


class ContractionInfo(TypedDict):
    """Static axes and extents exposed to both Python and MCP clients."""
    left: tuple[int, ...]
    right: tuple[int, ...]
    left_batch: tuple[int, ...]
    right_batch: tuple[int, ...]
    permutation: tuple[int, ...]
    shape: tuple[int, ...]


def contraction(equation: str, left: list[int], right: list[int]) -> ContractionInfo:
    """Check an explicit two-operand I.einsum and return axes, permutation and result shape."""
    plan = named_contraction(equation, _shape(left), _shape(right))
    return ContractionInfo(**plan._asdict())


def unfold(shape: list[int], sizes: list[int], axes: list[int] | None = None,
           stride: int | list[int] = 1, padding: int | list[int] = 0,
           dilation: int | list[int] = 1) -> list[int]:
    """Compute the position and tap extents of a logical I.unfold."""
    geometry = tuple(tuple(v) if isinstance(v, list) else v for v in (axes, stride, padding, dilation))
    result, *_ = window_shape(_shape(shape), tuple(sizes), *geometry)
    return list(result)


def _geometry(query):
    if query.startswith("reduce "):
        source, sep, axes = query[7:].partition("->")
        if not sep:
            raise ValueError("expected reduce dimensions -> axes")
        shape = _shape(map(int, source.split(",")))
        dims = reduction_axes(len(shape), tuple(map(int, axes.split(","))))
        dropped = tuple(n for i, n in enumerate(shape) if i not in dims)
        kept = tuple(1 if i in dims else n for i, n in enumerate(shape))
        return f"Reduction shape {dropped}. With keepdims=True the shape is {kept}."
    axes = re.fullmatch(r"axes\s+([a-zA-Z]+)\s*->\s*([a-zA-Z]+)\s*:\s*([a-zA-Z*]+)", query)
    if axes:
        source, output, access = axes.groups()
        if len(set(source)) != len(source) or sorted(source) != sorted(output) or len(output) != len(access):
            raise ValueError("expected distinct input axes, a permutation and one subscript per output axis")
        mapping = dict(zip(output, access))
        return "[" + ", ".join(":" if mapping[k] == "*" else mapping[k] for k in source) + "]"
    for command, delimiter in (("view ", "->"), ("broadcast ", "+")):
        if not query.startswith(command):
            continue
        first, sep, second = query[len(command):].partition(delimiter)
        if not sep:
            raise ValueError(f"expected {delimiter!r} between shapes")
        left, right = (_shape(map(int, s.split(","))) for s in (first, second))
        if command == "view ":
            check_reshape(left, right)
            return f"Equal element counts ({math.prod(left)}). Preserve linear order."
        shape = broadcast([Type("f32", left), Type("f32", right)], "f32").shape
        return f"Broadcast shape {shape}"
    return None


def lookup(topics: list[str]) -> str:
    """Read symbols or check view, broadcast, reduce and axes expressions together."""
    replies = []
    for item in topics:
        try:
            reply = _geometry(item.strip()) or api(item)
        except ValueError as error:
            reply = f"Invalid geometry. {error}"
        replies.append(item + "\n" + reply)
    return "\n\n".join(replies)


def server():
    """Load the optional MCP SDK only when starting the stdio service."""
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations

    service = FastMCP("IntentDSL")
    for fn in (lookup, search, api, chapter, contraction, unfold):
        service.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))(fn)
    return service


def main():
    try:
        service = server()
    except ModuleNotFoundError as error:
        if error.name != "mcp":
            raise
        raise SystemExit("Install the optional intentdsl[manual] dependencies.") from error
    service.run(transport="stdio")


if __name__ == "__main__":
    main()
