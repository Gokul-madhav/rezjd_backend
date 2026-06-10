"""
Static LaTeX validator — runs before attempting compilation.
Checks:
  1. Missing begin/end document
  2. Unmatched braces
  3. Unescaped special characters in text runs
  4. Unclosed environments
"""
import re
from dataclasses import dataclass, field
from typing import List


@dataclass
class ValidationResult:
    valid: bool
    errors: List[str] = field(default_factory=list)

    def as_text(self) -> str:
        return "\n".join(self.errors) if self.errors else "OK"


# Special chars that must be escaped outside of commands/math
_SPECIAL_RE = re.compile(r'(?<!\\)[&%#_~^]')
# Lines that are safe to skip (commands, comments, math, urls)
_SAFE_LINE_RE = re.compile(r'^\s*(%|\\|.*\$.*\$|.*\\href|.*\\url)', re.IGNORECASE)


def validate_latex(source: str) -> ValidationResult:
    errors: List[str] = []

    # 1. begin/end document
    if r"\begin{document}" not in source:
        errors.append(r"Missing \begin{document}")
    if r"\end{document}" not in source:
        errors.append(r"Missing \end{document}")

    # 2. Brace balance
    depth = 0
    for ch in source:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        if depth < 0:
            errors.append("Unmatched closing brace '}'")
            break
    if depth > 0:
        errors.append(f"Unclosed brace: {depth} opening brace(s) never closed")

    # 3. Unescaped special characters (scan text lines only)
    for lineno, line in enumerate(source.splitlines(), 1):
        stripped = line.strip()
        if not stripped or _SAFE_LINE_RE.match(stripped):
            continue
        # Remove content inside \href{...}{...} before scanning
        cleaned = re.sub(r'\\href\{[^}]*\}\{[^}]*\}', '', stripped)
        cleaned = re.sub(r'\\url\{[^}]*\}', '', cleaned)
        # Remove math mode
        cleaned = re.sub(r'\$[^$]*\$', '', cleaned)
        matches = _SPECIAL_RE.findall(cleaned)
        if matches:
            errors.append(
                f"Line {lineno}: possibly unescaped special char(s) {matches!r}: {stripped[:80]}"
            )

    # 4. Unclosed \begin{env} environments
    begins = re.findall(r'\\begin\{(\w+)\}', source)
    ends = re.findall(r'\\end\{(\w+)\}', source)
    begin_counts: dict = {}
    end_counts: dict = {}
    for e in begins:
        begin_counts[e] = begin_counts.get(e, 0) + 1
    for e in ends:
        end_counts[e] = end_counts.get(e, 0) + 1
    for env, count in begin_counts.items():
        end_count = end_counts.get(env, 0)
        if count != end_count:
            errors.append(
                f"Environment '{env}': {count} \\begin but {end_count} \\end"
            )

    return ValidationResult(valid=len(errors) == 0, errors=errors)
