from __future__ import annotations

import hashlib
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from actor_voice_id.text.fb2 import (
    InputError,
    extract_title,
    flatten_element,
    load_fb2,
    local_name,
    traverse_document,
)


def _fb2(title: str = "Рассказ", paragraph: str = "Текст.") -> bytes:
    return (
        "<?xml version=\"1.0\" encoding=\"utf-8\"?>"
        "<FictionBook><body><section>"
        f"<title><p>{title}</p></title><p>{paragraph}</p>"
        "</section></body></FictionBook>"
    ).encode("utf-8")


class FB2StructureTests(unittest.TestCase):
    def test_namespace_agnostic_flattening_and_inline_markup(self) -> None:
        root = ET.fromstring(
            """<?xml version="1.0" encoding="utf-8"?>
            <FictionBook xmlns="urn:fb2">
              <body>
                <section>
                  <title>
                    <p>Про<emphasis>лог</emphasis></p>
                    <p><strong>Начало</strong></p>
                  </title>
                  <p>Текст <strong>важный</strong> и <emphasis>ещё<strong>глубже</strong></emphasis>.</p>
                </section>
              </body>
            </FictionBook>
            """
        )

        document = traverse_document(root)
        self.assertEqual(document.root_xpath, "/FictionBook")
        self.assertEqual(len(document.sections), 1)

        section = document.sections[0]
        self.assertEqual(section.xpath, "/FictionBook/body[1]/section[1]")
        self.assertEqual(
            section.title_xpath,
            "/FictionBook/body[1]/section[1]/title[1]",
        )
        self.assertEqual(
            section.paragraphs[0].xpath,
            "/FictionBook/body[1]/section[1]/p[1]",
        )

        title_text, title_markup = extract_title(section.title_element)
        self.assertEqual(title_text, "Пролог\nНачало")
        self.assertEqual(
            title_markup,
            [
                {"tag": "emphasis", "start": 3, "end": 6},
                {"tag": "strong", "start": 7, "end": 13},
            ],
        )

        paragraph_text, paragraph_markup = flatten_element(
            section.paragraphs[0].element
        )
        self.assertEqual(paragraph_text, "Текст важный и ещёглубже.")
        self.assertEqual(
            paragraph_markup,
            [
                {"tag": "strong", "start": 6, "end": 12},
                {"tag": "emphasis", "start": 15, "end": 24},
                {"tag": "strong", "start": 18, "end": 24},
            ],
        )

    def test_title_without_direct_paragraph_uses_flattening(self) -> None:
        title = ET.fromstring("<title>Про<emphasis>лог</emphasis></title>")
        self.assertEqual(
            extract_title(title),
            ("Пролог", [{"tag": "emphasis", "start": 3, "end": 6}]),
        )

    def test_local_name_removes_only_namespace(self) -> None:
        self.assertEqual(local_name("{urn:fb2}section"), "section")
        self.assertEqual(local_name("section"), "section")
        self.assertEqual(local_name(None), "")

    def test_structure_errors(self) -> None:
        with self.assertRaises(InputError) as wrong_root:
            traverse_document(ET.fromstring("<Wrong/>"))
        self.assertEqual(
            str(wrong_root.exception),
            "unexpected root element <Wrong>; expected <FictionBook>",
        )

        with self.assertRaises(InputError) as no_sections:
            traverse_document(
                ET.fromstring("<FictionBook><body><title/></body></FictionBook>")
            )
        self.assertEqual(
            str(no_sections.exception),
            "FB2 contains no <body>/<section> elements",
        )


class FB2LoadingTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tempdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tempdir.name)

    def tearDown(self) -> None:
        self._tempdir.cleanup()

    def test_direct_fb2_provenance(self) -> None:
        path = self.tmp / "book.fb2"
        content = _fb2("Прямой файл")
        path.write_bytes(content)

        root, provenance = load_fb2(path)

        self.assertEqual(local_name(root.tag), "FictionBook")
        self.assertEqual(
            provenance,
            {
                "source_path": str(path.resolve()),
                "source_sha256": hashlib.sha256(content).hexdigest(),
                "source_kind": "fb2",
                "archive_member": None,
                "fb2_sha256": hashlib.sha256(content).hexdigest(),
                "fb2_bytes": len(content),
            },
        )

    def test_zip_auto_selects_single_case_insensitive_fb2_member(self) -> None:
        archive_path = self.tmp / "book.zip"
        content = _fb2("Из архива")
        with zipfile.ZipFile(archive_path, "w") as archive:
            archive.writestr("books/", b"")
            archive.writestr("books/story.FB2", content)
            archive.writestr("notes.txt", b"ignored")

        root, provenance = load_fb2(archive_path)

        self.assertEqual(local_name(root.tag), "FictionBook")
        self.assertEqual(provenance["source_path"], str(archive_path.resolve()))
        self.assertEqual(
            provenance["source_sha256"],
            hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        )
        self.assertEqual(provenance["source_kind"], "zip")
        self.assertEqual(provenance["archive_member"], "books/story.FB2")
        self.assertEqual(
            provenance["fb2_sha256"],
            hashlib.sha256(content).hexdigest(),
        )
        self.assertEqual(provenance["fb2_bytes"], len(content))

    def test_zip_requires_member_when_multiple_fb2_files_exist(self) -> None:
        archive_path = self.tmp / "multiple.zip"
        first = _fb2("Первый")
        second = _fb2("Второй")
        with zipfile.ZipFile(archive_path, "w") as archive:
            archive.writestr("a.fb2", first)
            archive.writestr("nested/b.FB2", second)

        with self.assertRaises(InputError) as multiple:
            load_fb2(archive_path)
        self.assertEqual(
            str(multiple.exception),
            "ZIP archive contains multiple .fb2 members; pass --member",
        )

        root, provenance = load_fb2(archive_path, "nested/b.FB2")
        self.assertEqual(provenance["archive_member"], "nested/b.FB2")
        section = traverse_document(root).sections[0]
        self.assertEqual(extract_title(section.title_element)[0], "Второй")

    def test_zip_member_and_archive_errors(self) -> None:
        archive_path = self.tmp / "book.zip"
        with zipfile.ZipFile(archive_path, "w") as archive:
            archive.writestr("dir/", b"")
            archive.writestr("dir/only.fb2", _fb2())

        with self.assertRaises(InputError) as missing_member:
            load_fb2(archive_path, "missing.fb2")
        self.assertEqual(
            str(missing_member.exception),
            "ZIP member not found: missing.fb2",
        )

        with self.assertRaises(InputError) as directory_member:
            load_fb2(archive_path, "dir/")
        self.assertEqual(
            str(directory_member.exception),
            "ZIP member is a directory: dir/",
        )

        empty_archive = self.tmp / "no-fb2.zip"
        with zipfile.ZipFile(empty_archive, "w") as archive:
            archive.writestr("readme.txt", b"no book")
        with self.assertRaises(InputError) as no_member:
            load_fb2(empty_archive)
        self.assertEqual(
            str(no_member.exception),
            "ZIP archive contains no .fb2 member",
        )

        direct_path = self.tmp / "direct.fb2"
        direct_path.write_bytes(_fb2())
        with self.assertRaises(InputError) as direct_member:
            load_fb2(direct_path, "book.fb2")
        self.assertEqual(
            str(direct_member.exception),
            "--member is valid only for ZIP input",
        )

        bad_zip = self.tmp / "broken.zip"
        bad_zip.write_bytes(b"not a zip")
        with self.assertRaises(InputError) as invalid_zip:
            load_fb2(bad_zip)
        self.assertEqual(
            str(invalid_zip.exception),
            f"invalid ZIP archive: {bad_zip.resolve()}",
        )

        missing_path = self.tmp / "missing.fb2"
        with self.assertRaises(InputError) as not_found:
            load_fb2(missing_path)
        self.assertEqual(
            str(not_found.exception),
            f"input file not found: {missing_path.resolve()}",
        )

    def test_invalid_xml_raises_input_error(self) -> None:
        path = self.tmp / "invalid.fb2"
        path.write_bytes(b"<FictionBook><body>")

        with self.assertRaises(InputError) as invalid_xml:
            load_fb2(path)

        self.assertTrue(
            str(invalid_xml.exception).startswith("invalid FB2 XML: ")
        )


if __name__ == "__main__":
    unittest.main()
