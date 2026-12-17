"""FB2 XML/ZIP loading, namespace-agnostic flattening, and traversal."""

from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..artifacts import sha256_bytes, sha256_file


class InputError(Exception):
    """A user-facing input error without prose from the book."""


def local_name(tag: Any) -> str:
    """Return an XML tag's local name, ignoring any namespace URI."""
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _indexed_children(element: ET.Element) -> list[tuple[str, int, ET.Element]]:
    counts: Counter[str] = Counter()
    result: list[tuple[str, int, ET.Element]] = []
    for child in element:
        tag = local_name(child.tag)
        counts[tag] += 1
        result.append((tag, counts[tag], child))
    return result


def flatten_element(element: ET.Element) -> tuple[str, list[dict[str, Any]]]:
    """Return exact display text and inline markup spans relative to it."""
    parts: list[str] = []
    spans: list[dict[str, Any]] = []
    pos = 0

    def walk(node: ET.Element) -> None:
        nonlocal pos
        if node.text:
            parts.append(node.text)
            pos += len(node.text)
        for child in node:
            span = {"tag": local_name(child.tag), "start": pos, "end": pos}
            spans.append(span)
            walk(child)
            span["end"] = pos
            if child.tail:
                parts.append(child.tail)
                pos += len(child.tail)

    walk(element)
    return "".join(parts), spans


def extract_title(title_el: ET.Element | None) -> tuple[str, list[dict[str, Any]]]:
    """Flatten a section title; multiple title <p> blocks become newline-joined."""
    if title_el is None:
        return "", []
    direct_ps = [child for child in title_el if local_name(child.tag) == "p"]
    if not direct_ps:
        return flatten_element(title_el)

    parts: list[str] = []
    markup: list[dict[str, Any]] = []
    offset = 0
    for index, p_el in enumerate(direct_ps):
        part_text, part_markup = flatten_element(p_el)
        if index:
            parts.append("\n")
            offset += 1
        for span in part_markup:
            markup.append({
                "tag": span["tag"],
                "start": span["start"] + offset,
                "end": span["end"] + offset,
            })
        parts.append(part_text)
        offset += len(part_text)
    return "".join(parts), markup


@dataclass
class ParagraphNode:
    element: ET.Element
    xpath: str


@dataclass
class SectionNode:
    element: ET.Element
    xpath: str
    title_element: ET.Element | None
    title_xpath: str | None
    paragraphs: list[ParagraphNode]
    child_sections: list["SectionNode"]
    ordered_children: list[tuple[str, ParagraphNode | "SectionNode"]]


@dataclass
class DocumentStructure:
    root_xpath: str
    sections: list[SectionNode]


def traverse_document(root: ET.Element) -> DocumentStructure:
    """Traverse direct body sections and their paragraphs in document order."""
    root_tag = local_name(root.tag)
    if root_tag != "FictionBook":
        raise InputError(f"unexpected root element <{root_tag}>; expected <FictionBook>")

    root_xpath = f"/{root_tag}"
    top_sections: list[SectionNode] = []

    def collect_section(element: ET.Element, xpath: str) -> SectionNode:
        indexed = _indexed_children(element)
        title_el: ET.Element | None = None
        title_xpath: str | None = None
        paragraphs: list[ParagraphNode] = []
        child_sections: list[SectionNode] = []
        ordered_children: list[tuple[str, ParagraphNode | SectionNode]] = []

        for tag, index, child in indexed:
            child_xpath = f"{xpath}/{tag}[{index}]"
            if tag == "title" and title_el is None:
                title_el = child
                title_xpath = child_xpath
            elif tag == "p":
                paragraph = ParagraphNode(element=child, xpath=child_xpath)
                paragraphs.append(paragraph)
                ordered_children.append(("paragraph", paragraph))
            elif tag == "section":
                child_section = collect_section(child, child_xpath)
                child_sections.append(child_section)
                ordered_children.append(("section", child_section))

        return SectionNode(
            element=element,
            xpath=xpath,
            title_element=title_el,
            title_xpath=title_xpath,
            paragraphs=paragraphs,
            child_sections=child_sections,
            ordered_children=ordered_children,
        )

    for tag, index, child in _indexed_children(root):
        if tag != "body":
            continue
        body_xpath = f"{root_xpath}/{tag}[{index}]"
        for child_tag, child_index, section_el in _indexed_children(child):
            if child_tag != "section":
                continue
            section_xpath = f"{body_xpath}/{child_tag}[{child_index}]"
            top_sections.append(collect_section(section_el, section_xpath))

    if not top_sections:
        raise InputError("FB2 contains no <body>/<section> elements")

    return DocumentStructure(root_xpath=root_xpath, sections=top_sections)


def parse_fb2_xml(fb2_bytes: bytes) -> ET.Element:
    try:
        return ET.fromstring(fb2_bytes)
    except ET.ParseError as exc:
        raise InputError(f"invalid FB2 XML: {exc}") from exc


def load_fb2(
    input_path: Path,
    member: str | None = None,
) -> tuple[ET.Element, dict[str, Any]]:
    resolved = input_path.resolve()
    if not resolved.is_file():
        raise InputError(f"input file not found: {resolved}")

    source_sha = sha256_file(resolved)
    looks_like_zip = resolved.suffix.lower() == ".zip" or zipfile.is_zipfile(resolved)
    archive_member: str | None = None

    if looks_like_zip:
        try:
            with zipfile.ZipFile(resolved) as archive:
                if member is not None:
                    try:
                        info = archive.getinfo(member)
                    except KeyError as exc:
                        raise InputError(f"ZIP member not found: {member}") from exc
                    if info.is_dir():
                        raise InputError(f"ZIP member is a directory: {member}")
                    archive_member = member
                else:
                    fb2_members = [
                        info.filename
                        for info in archive.infolist()
                        if not info.is_dir() and info.filename.lower().endswith(".fb2")
                    ]
                    if not fb2_members:
                        raise InputError("ZIP archive contains no .fb2 member")
                    if len(fb2_members) > 1:
                        raise InputError(
                            "ZIP archive contains multiple .fb2 members; pass --member"
                        )
                    archive_member = fb2_members[0]
                fb2_bytes = archive.read(archive_member)
        except zipfile.BadZipFile as exc:
            raise InputError(f"invalid ZIP archive: {resolved}") from exc
        source_kind = "zip"
    else:
        if member is not None:
            raise InputError("--member is valid only for ZIP input")
        try:
            fb2_bytes = resolved.read_bytes()
        except OSError as exc:
            raise InputError(f"cannot read input file: {resolved}") from exc
        source_kind = "fb2"

    provenance = {
        "source_path": str(resolved),
        "source_sha256": source_sha,
        "source_kind": source_kind,
        "archive_member": archive_member,
        "fb2_sha256": sha256_bytes(fb2_bytes),
        "fb2_bytes": len(fb2_bytes),
    }
    root = parse_fb2_xml(fb2_bytes)
    return root, provenance
