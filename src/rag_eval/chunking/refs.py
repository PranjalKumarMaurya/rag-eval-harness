"""References in the directions' text, found and linked: "paragraph 20(3)", "Annex II", a title.

Only the structure strategy links references: the others have no numbered paragraph to point at.
Each reference ends in one of these:

- linked: a unit or a section of this document, or of another of the 37 ("paragraph 61(1) of the
  Reserve Bank of India (Commercial Banks – …) Directions") -> `refs`;
- document: another of the 37 named by its title alone -> `refs_documents`, which is not a link;
- unresolved: anything else found (an Act, a circular, an amendment, a paragraph not found)
  -> `refs_unresolved`, as written;
- self: the unit's own paragraph, or the document naming itself -> dropped.

A unit holding a footnote's marker (<sup>13</sup>) is linked to the footnote unit of that page.
"""

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from rag_eval.chunking.records import Section, Unit
from rag_eval.chunking.text import heading, plain, split_lines

Status = Literal["linked", "self", "document", "unresolved"]
RefKind = Literal["paragraph", "sub-paragraph", "section", "title", "act", "circular", "footnote"]
REFERENCE_CHARS = 150  # an unresolved reference's text is cut to this length

_NUMBER = r"\d{1,3}[A-Z]{0,2}(?:\.\d{1,3})*(?:\s?\((?:\d{1,3}[A-Z]?|[a-z]{1,4})\))*"
_PARAGRAPH_REF = re.compile(
    rf"\b(?:sub-?)?para(?:graph)?s?\.?\s+({_NUMBER}(?:\s*(?:,|and|to|&|or|-|–)\s*{_NUMBER})*)",
    re.IGNORECASE,
)
_NUMBER_OR_RANGE = re.compile(rf"({_NUMBER})|\b(to)\b|(-|–)")
_SUB_REF = re.compile(
    r"\b(?:sub-?para(?:graph)?s?|sub-?clauses?|clauses?|items?)\s+"
    r"((?:\((?:\d{1,3}|[a-z]{1,4})\)\s?)+)",
    re.IGNORECASE,
)
_SECTION_REF = re.compile(
    r"\b(Annex(?:ure)?|Appendix|Schedule|Chapter)s?\s*[-–—]?\s*([IVXLC]+|\d+)\b"
)
_TITLE = (
    r"Reserve Bank of India\s*\(([^()]{3,200})\)\s*((?:\w+\s+)?Amendment\s+)?"
    r"(?:Directions?|Guidelines)"
)
_TITLE_REF = re.compile(_TITLE, re.IGNORECASE)
_ACT_REF = re.compile(
    r"\bSections?\s+\d+[A-Z]{0,3}(?:\s?\(\w{1,4}\))*(?:\s*(?:,|and|to)\s*\d+[A-Z]{0,3}(?:\s?\(\w{1,4}\))*)*"
    r"\s+of\s+(?:the\s+)?[A-Z][\w ,()'’.&-]{2,80}?\bAct\b(?:,?\s*\d{4})?"
)
_CIRCULAR_REF = re.compile(
    r"\b(?:[Cc]ircular|[Nn]otification)s?\s+(?:No\.\s*)?[A-Z][A-Za-z]*\.[\w./()&-]{4,80}"
    r"(?:\s+dated\s+[A-Z][a-z]+\s+\d{1,2},\s*\d{4})?"
)
_OLD_DIRECTION_REF = re.compile(
    r"\bMaster Directions?\s*[-–—]\s*(?!Reserve Bank of India)([A-Z][^,.;()]{3,100})"
)
_SCOPE = r"^\W{0,4}(?:of|in|under)\s+(?:the\s+)?(?:said\s+)?"
_SCOPE_TITLE = re.compile(_SCOPE + r"(?:Master\s+Directions?\s*[-–—]?\s*)?" + _TITLE, re.IGNORECASE)
_SCOPE_SECTION = re.compile(
    _SCOPE + r"(Annex(?:ure)?|Appendix|Schedule|Chapter|Part)\s*[-–—]?\s*([IVXLC]+|\d+|[A-Z])\b",
    re.IGNORECASE,
)
_SCOPE_HERE = re.compile(
    r"^\W{0,4}(?:of|in|under)\s+(?:these|this|the\s+above|above|the\s+said\s+Directions"
    r"|the\s+(?:Master\s+)?Directions?\b(?!\W{0,3}ibid))",
    re.IGNORECASE,
)
_SCOPE_ELSEWHERE = re.compile(r"^\W{0,4}(?:of|in|under)\s+(?:the\s+)?(?:[A-Z0-9])")
_SECTION_LABEL = re.compile(
    r"^(chapter|annex(?:ure)?|appendix|schedule|part)\s*[-–—:]?\s*([IVXLC]+|\d+|[A-Z])\b", re.I
)
_FOOTNOTE_NUMBER = re.compile(r"^\s*>?\s*_?(\d{1,3}|[ivx]{1,5})(?=[\s_A-Z]|$)")
_MARKER = re.compile(r"<sup>(?:\*\*)?(\d{1,3}|[ivx]{1,5})(?:\*\*)?</sup>")  # also <sup>**4**</sup>


@dataclass(frozen=True)
class Reference:
    """One reference found in a unit, and what it ended in."""

    text: str
    kind: RefKind
    status: Status
    targets: tuple[str, ...] = ()  # unit or section ids if linked; a document id if "document"


@dataclass
class DocumentIndex:
    """What references in one document can point at."""

    paragraphs: dict[str, str] = field(default_factory=dict)  # "20", "237(1)", "1.2" -> unit id
    order: list[str] = field(default_factory=list)  # paragraph numbers in document order
    sections: list[tuple[str, frozenset[str]]] = field(default_factory=list)  # id, path labels
    footnotes: dict[int, list[tuple[str, frozenset[str]]]] = field(default_factory=dict)


def title_key(text: str) -> str:
    """The words in a title's brackets -> a key that ignores case, commas, dashes and spaces."""
    text = re.sub(r"[-–—]", " - ", plain(text).lower().replace(",", " "))
    return re.sub(r"\s+", " ", text).strip()


def title_keys(titles: Mapping[str, str]) -> dict[str, str]:
    """Document ids and their titles -> each title's key and its document."""
    keys = {}
    for doc_id, title in titles.items():
        match = re.search(r"\(([^()]+)\)\s*(?:Directions|Guidelines)", title)
        if match:
            keys[title_key(match[1])] = doc_id
    return keys


def section_label(name: str) -> str | None:
    """A heading's name -> "annex 2", "chapter 4" …, or None if it has no such label.

    Roman numerals become numbers, so "Annex II" and "Annex 2" are one label.
    """
    match = _SECTION_LABEL.match(name)
    if not match:
        return None
    word = match[1].lower()
    return f"{'annex' if word.startswith('annex') else word} {_number(match[2])}"


def _number(label: str) -> str:
    """A label -> itself, or its number if it is a Roman numeral: "IV" -> "4", "A" -> "A"."""
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}
    upper = label.upper()
    if label.isdigit() or not upper or any(char not in values for char in upper) or upper == "C":
        return upper.lstrip("0") or "0"
    total = 0
    for char, after in zip(upper, upper[1:] + " ", strict=True):
        value = values[char]
        total += -value if after in values and values[after] > value else value
    return str(total)


def build_index(units: Sequence[Unit], sections: Sequence[Section]) -> DocumentIndex:
    """One document's units and sections -> its index."""
    index = DocumentIndex()
    for unit in units:
        if unit.kind in ("paragraph", "subparagraph") and unit.para_numbers:
            label = unit.para_numbers[0]
            if label not in index.paragraphs:
                index.paragraphs[label] = unit.unit_id
                if "(" not in label:
                    index.order.append(label)
        if unit.kind == "footnote":
            numbers = frozenset(
                match[1]
                for line in unit.text.split("\n")
                if (match := _FOOTNOTE_NUMBER.match(line))
            )
            for page in {span.page for span in unit.spans}:
                index.footnotes.setdefault(page, []).append((unit.unit_id, numbers))
    for section in sections:
        labels = frozenset(filter(None, (section_label(name) for name in section.section_path)))
        if labels:
            index.sections.append((section.section_id, labels))
    return index


def find_section(index: DocumentIndex, labels: Iterable[str]) -> str | None:
    """Labels such as {"chapter 3", "part A"} -> the first section whose path has them all."""
    wanted = frozenset(labels)
    return next((section for section, have in index.sections if wanted <= have), None)


def _cut(text: str) -> str:
    text = text.strip(" ,;:.")
    return text if len(text) <= REFERENCE_CHARS else text[: REFERENCE_CHARS - 1].rstrip() + "…"


def _numbers(listed: str) -> list[tuple[str, str | None]]:
    """ "22 to 29A, 31 and 8 (4)" -> [("22", "29A"), ("31", None), ("8(4)", None)]."""
    result: list[tuple[str, str | None]] = []
    ranged = False
    for match in _NUMBER_OR_RANGE.finditer(listed):
        if match[1]:
            number = re.sub(r"\s+", "", match[1])
            if ranged and result and result[-1][1] is None:
                result[-1] = (result[-1][0], number)
            else:
                result.append((number, None))
            ranged = False
        else:
            ranged = True
    return result


def _find(index: DocumentIndex, label: str) -> str | None:
    """A paragraph number, maybe with sub-parts -> the unit of the deepest part that has one."""
    while label:
        if label in index.paragraphs:
            return index.paragraphs[label]
        if "(" not in label:
            return None
        label = label[: label.rfind("(")].rstrip()
    return None


def _root(label: str) -> str:
    return label.split("(")[0]


class Linker:
    """Finds the references of units, and links them, across the whole corpus."""

    def __init__(
        self, units: Sequence[Unit], sections: Sequence[Section], titles: Mapping[str, str]
    ) -> None:
        by_doc_units: dict[str, list[Unit]] = defaultdict(list)
        by_doc_sections: dict[str, list[Section]] = defaultdict(list)
        for unit in units:
            by_doc_units[unit.doc_id].append(unit)
        for section in sections:
            by_doc_sections[section.doc_id].append(section)
        self.indexes = {
            doc: build_index(by_doc_units[doc], by_doc_sections[doc]) for doc in by_doc_units
        }
        self.titles = title_keys(titles)

    def _scope(self, unit: Unit, after: str) -> tuple[str | None, str, str]:
        """The words after a reference -> (document it points into, or None if outside the 37;
        a section label if it says "of Annex II"; the scope's own words)."""
        if match := _SCOPE_TITLE.match(after):
            doc = None if match[2] else self.titles.get(title_key(match[1]))
            return doc, "", match[0]
        if match := _SCOPE_SECTION.match(after):
            return unit.doc_id, section_label(f"{match[1]} {match[2]}") or "", match[0]
        if match := _SCOPE_HERE.match(after):
            return unit.doc_id, "", ""
        if match := _SCOPE_ELSEWHERE.match(after):
            words = re.match(r"^\W{0,4}(?:of|in|under)\s+[^.;:]{0,80}", after)
            return None, "", words[0] if words else match[0]
        return unit.doc_id, "", ""

    def _link(self, unit: Unit, kind: RefKind, text: str, targets: Iterable[str]) -> Reference:
        found = tuple(dict.fromkeys(target for target in targets if target))
        others = tuple(target for target in found if target != unit.unit_id)
        if others:
            return Reference(text, kind, "linked", others)
        return Reference(text, kind, "self" if found else "unresolved")

    def find(self, unit: Unit) -> list[Reference]:
        """A unit -> every reference in it, and what each ended in."""
        found: list[Reference] = []
        for line in split_lines(unit.text[unit.copied_chars :]):
            if line.blank or heading(line.text):
                continue
            clean = plain(line.text)
            found += self._paragraphs(unit, clean)
            found += self._sub_paragraphs(unit, clean)
            found += self._sections(unit, clean)
            found += self._titles(unit, clean)
            found += [
                Reference(_cut(match[0]), "act", "unresolved") for match in _ACT_REF.finditer(clean)
            ]
            found += [
                Reference(_cut(match[0]), "circular", "unresolved")
                for match in _CIRCULAR_REF.finditer(clean)
            ]
            found += [
                Reference(_cut(match[0]), "title", "unresolved")
                for match in _OLD_DIRECTION_REF.finditer(clean)
            ]
        found += self._footnotes(unit)
        return found

    def _paragraphs(self, unit: Unit, clean: str) -> list[Reference]:
        result = []
        for match in _PARAGRAPH_REF.finditer(clean):
            doc, section, scope = self._scope(unit, clean[match.end() : match.end() + 260])
            text = _cut(match[0] + scope)
            if doc is None:
                result.append(Reference(text, "paragraph", "unresolved"))
                continue
            index = self.indexes.get(doc)
            if index is None:
                result.append(Reference(text, "paragraph", "unresolved"))
                continue
            if section:
                result.append(
                    self._link(unit, "section", text, [find_section(index, [section]) or ""])
                )
                continue
            targets: list[str] = []
            for first, last in _numbers(match[1]):
                if last is None:
                    targets.append(_find(index, first) or "")
                    continue
                order = index.order
                low, high = _root(first), _root(last)
                if low in order and high in order and order.index(low) <= order.index(high):
                    targets += [
                        index.paragraphs[label]
                        for label in order[order.index(low) : order.index(high) + 1]
                    ]
                else:
                    targets += [_find(index, first) or "", _find(index, last) or ""]
            if not any(targets):
                result.append(Reference(text, "paragraph", "unresolved"))
            else:
                result.append(self._link(unit, "paragraph", text, targets))
        return result

    def _sub_paragraphs(self, unit: Unit, clean: str) -> list[Reference]:
        result = []
        index = self.indexes[unit.doc_id]
        own = (
            unit.para_numbers[0]
            if unit.para_numbers and unit.kind in ("paragraph", "subparagraph")
            else ""
        )
        for match in _SUB_REF.finditer(clean):
            start = match.start()
            if re.search(r"\d\s*$", clean[max(0, start - 3) : start]):
                continue  # "8 clauses (a)" is not this pattern's
            marks = re.sub(r"\s+", "", match[1])
            text = _cut(match[0])
            if not own:
                result.append(Reference(text, "sub-paragraph", "unresolved"))
                continue
            target = index.paragraphs.get(own + marks) or index.paragraphs.get(_root(own) + marks)
            result.append(self._link(unit, "sub-paragraph", text, [target or unit.unit_id]))
        return result

    def _sections(self, unit: Unit, clean: str) -> list[Reference]:
        result = []
        for match in _SECTION_REF.finditer(clean):
            label = section_label(f"{match[1]} {match[2]}") or ""
            doc, within, scope = self._scope(unit, clean[match.end() : match.end() + 260])
            text = _cut(match[0] + scope)
            index = self.indexes.get(doc) if doc else None
            target = find_section(index, filter(None, [label, within])) if index else None
            result.append(self._link(unit, "section", text, [target or ""]))
        return result

    def _titles(self, unit: Unit, clean: str) -> list[Reference]:
        result = []
        for match in _TITLE_REF.finditer(clean):
            doc = None if match[2] else self.titles.get(title_key(match[1]))
            if doc is None:
                result.append(Reference(_cut(match[0]), "title", "unresolved"))
            elif doc == unit.doc_id:
                result.append(Reference(_cut(match[0]), "title", "self"))
            else:
                result.append(Reference(_cut(match[0]), "title", "document", (doc,)))
        return result

    def _footnotes(self, unit: Unit) -> list[Reference]:
        markers = set(_MARKER.findall(unit.text))
        if not markers or unit.kind == "footnote":
            return []
        index = self.indexes[unit.doc_id]
        targets = [
            footnote
            for page in sorted({span.page for span in unit.spans})
            for footnote, numbers in index.footnotes.get(page, [])
            if numbers & markers
        ]
        if not targets:
            return []
        return [self._link(unit, "footnote", "<sup> " + ", ".join(sorted(markers)), targets)]

    def link(self, unit: Unit) -> Unit:
        """A unit -> the same unit with refs, refs_unresolved and refs_documents filled in."""
        references = self.find(unit)
        refs = [target for ref in references if ref.status == "linked" for target in ref.targets]
        documents = [
            target for ref in references if ref.status == "document" for target in ref.targets
        ]
        unresolved = [ref.text for ref in references if ref.status == "unresolved"]
        return unit.model_copy(
            update={
                "refs": tuple(dict.fromkeys(refs)),
                "refs_unresolved": tuple(dict.fromkeys(unresolved)),
                "refs_documents": tuple(dict.fromkeys(documents)),
            }
        )
