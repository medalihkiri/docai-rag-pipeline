"""
Code block detection module.

Identifies programming code using indentation, symbols, and syntax heuristics.
"""

import re
from typing import List, Optional, Tuple

from parsers.layout_parser import BlockType, LayoutBlock
from utils.logger import get_logger

logger = get_logger(__name__)


# Patterns that strongly indicate code
CODE_KEYWORDS = {
    "python": ["def ", "class ", "import ", "from ", "return ", "if __name__", "lambda ", "async ", "await "],
    "javascript": ["function ", "const ", "let ", "var ", "=>", "async ", "await "],
    "java": ["public ", "private ", "void ", "class ", "extends ", "implements "],
    "cpp": ["#include", "using namespace", "std::", "template<"],
    "c": ["#include", "int main", "printf", "scanf", "void "],
    "sql": ["SELECT ", "INSERT ", "UPDATE ", "DELETE ", "FROM ", "WHERE ", "JOIN "],
    "bash": ["#!/bin/", "echo ", "cd ", "mkdir ", "grep ", "sed ", "awk "],
}

# Symbols common in code
CODE_SYMBOLS = ["{", "}", ";", "()", "[]", "->", "=>", "::", "++", "--", "!=", "=="]

# Indentation pattern (spaces or tabs at line start)
INDENT_PATTERN = re.compile(r"^(\s+)\S")


class CodeBlockDetector:
    """
    Detects code blocks in document text using heuristics.

    Identifies language and outputs Markdown code blocks.
    """

    def __init__(self) -> None:
        """Initialize code block detector."""
        pass

    def detect_and_wrap(
        self,
        blocks: List[LayoutBlock],
    ) -> List[LayoutBlock]:
        """
        Detect code blocks and ensure they are properly marked.

        Args:
            blocks: Layout blocks from layout detector.

        Returns:
            Blocks with code blocks properly identified and formatted.
        """
        result = []
        for block in blocks:
            if block.block_type == BlockType.CODE:
                result.append(block)
                continue
            if block.block_type == BlockType.PARAGRAPH:
                # Check if this paragraph looks like code
                lang, is_code = self._classify_as_code(block.text)
                if is_code:
                    result.append(
                        LayoutBlock(
                            block_type=BlockType.CODE,
                            text=block.text,
                            bbox=block.bbox,
                            page=block.page,
                            confidence=block.confidence,
                            metadata={"language": lang},
                        )
                    )
                    continue
            result.append(block)
        return result

    def _classify_as_code(self, text: str) -> Tuple[str, bool]:
        """
        Classify text as code and detect language.

        Returns:
            (language, is_code) tuple.
        """
        lines = text.strip().split("\n")
        if not lines:
            return "text", False

        score = 0
        detected_lang = "text"

        # Check for consistent indentation
        indents = []
        for line in lines:
            m = INDENT_PATTERN.match(line)
            if m:
                indent = len(m.group(1).replace("\t", "    "))
                indents.append(indent)
        if len(indents) >= 2 and len(set(indents)) >= 2:
            score += 2  # Multiple indent levels suggest code

        # Check keywords per language
        text_lower = text.lower()
        for lang, keywords in CODE_KEYWORDS.items():
            matches = sum(1 for kw in keywords if kw.lower() in text_lower or kw in text)
            if matches >= 2:
                score += 3
                detected_lang = lang
                break

        # Check for code symbols
        symbol_count = sum(1 for s in CODE_SYMBOLS if s in text)
        if symbol_count >= 2:
            score += 2

        # Check for common code patterns
        if re.search(r"\b(def|class|function|const|var)\s+\w+\s*[\(:]", text):
            score += 3
        if re.search(r"^\s{4,}\w+", text, re.MULTILINE):
            score += 1  # 4+ space indent
        if re.search(r"[{};]", text) and len(lines) > 1:
            score += 1

        is_code = score >= 4
        return (detected_lang if is_code else "text", is_code)

    def wrap_as_markdown_code(self, text: str, language: str = "") -> str:
        """
        Wrap text in Markdown code block.

        Args:
            text: Code content.
            language: Optional language identifier.

        Returns:
            Markdown formatted code block.
        """
        lang_spec = language if language else "text"
        return f"```{lang_spec}\n{text}\n```"
