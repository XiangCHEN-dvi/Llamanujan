from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from .formal import MathlibDeclaration


_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_']*|[0-9]+|[^\sA-Za-z0-9_]", re.UNICODE)


@dataclass(frozen=True)
class KnowledgeRecord:
    id: str
    source: str
    text: str
    symbols: tuple[str, ...] = ()
    payload: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id.strip() or not self.source.strip() or not self.text.strip():
            raise ValueError("knowledge id, source, and text must not be empty")

    def context(self) -> str:
        symbol_text = f" symbols={','.join(self.symbols)}" if self.symbols else ""
        return f"[{self.source}] {self.id}: {self.text}{symbol_text}"


@dataclass(frozen=True)
class KnowledgeHit:
    record: KnowledgeRecord
    score: float
    matched_tokens: tuple[str, ...]
    matched_symbols: tuple[str, ...]


class KnowledgeIndex:
    """Small local hybrid index over text tokens and formal structure symbols."""

    def __init__(self, records: Iterable[KnowledgeRecord] = ()) -> None:
        self._records: dict[str, KnowledgeRecord] = {}
        self._tokens: dict[str, Counter[str]] = {}
        for record in records:
            self.add(record)

    @property
    def records(self) -> tuple[KnowledgeRecord, ...]:
        return tuple(self._records.values())

    def add(self, record: KnowledgeRecord) -> None:
        self._records[record.id] = record
        self._tokens[record.id] = Counter(_tokenize(record.id + " " + record.text))

    def add_mathlib(self, declarations: Iterable[MathlibDeclaration]) -> None:
        for declaration in declarations:
            self.add(
                KnowledgeRecord(
                    id=declaration.name,
                    source="mathlib",
                    text=declaration.signature,
                    symbols=_extract_symbols(declaration.signature),
                )
            )

    def add_notebook(self, records: Sequence[Mapping[str, object]]) -> None:
        for record in records:
            identifier = record.get("id")
            statement = record.get("statement")
            if not isinstance(identifier, str) or not isinstance(statement, Mapping):
                continue
            text = " ".join(
                str(statement.get(key, ""))
                for key in ("proposition", "lhs", "rhs", "assumptions")
            ).strip()
            if not text:
                continue
            self.add(
                KnowledgeRecord(
                    id=identifier,
                    source="notebook",
                    text=text,
                    symbols=_extract_symbols(text),
                    payload=record,
                )
            )

    def search(
        self,
        query: str,
        *,
        symbols: Iterable[str] = (),
        limit: int = 10,
    ) -> tuple[KnowledgeHit, ...]:
        if limit < 1:
            raise ValueError("knowledge search limit must be positive")
        if not self._records:
            return ()
        query_tokens = Counter(_tokenize(query))
        query_symbols = set(symbols) | set(_extract_symbols(query))
        document_frequency = Counter(
            token for tokens in self._tokens.values() for token in tokens
        )
        hits: list[KnowledgeHit] = []
        total = len(self._records)
        for identifier, record in self._records.items():
            tokens = self._tokens[identifier]
            matched_tokens = set(query_tokens) & set(tokens)
            lexical = sum(
                (1.0 + math.log1p(tokens[token]))
                * math.log((total + 1) / (document_frequency[token] + 0.5) + 1)
                for token in matched_tokens
            )
            matched_symbols = query_symbols & set(record.symbols)
            structural = 2.5 * len(matched_symbols)
            score = lexical + structural
            if score:
                hits.append(
                    KnowledgeHit(
                        record,
                        round(score, 6),
                        tuple(sorted(matched_tokens)),
                        tuple(sorted(matched_symbols)),
                    )
                )
        hits.sort(key=lambda item: (-item.score, item.record.id))
        return tuple(hits[:limit])


def _tokenize(text: str) -> tuple[str, ...]:
    expanded = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    return tuple(token.casefold() for token in _TOKEN.findall(expanded) if token.strip())


def _extract_symbols(text: str) -> tuple[str, ...]:
    symbols = {
        token
        for token in _TOKEN.findall(text)
        if token in {"=", "→", "↔", "∀", "∃", "+", "-", "*", "/", "%", "^", "∑"}
        or "." in token
    }
    return tuple(sorted(symbols))
