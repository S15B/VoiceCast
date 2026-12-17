from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from actor_voice_id import cli
from actor_voice_id.text import build_summary


def _fb2(title: str = "Рассказ", paragraph: str = "Текст.") -> bytes:
    return (
        "<FictionBook><body><section>"
        f"<title><p>{title}</p></title><p>{paragraph}</p>"
        "</section></body></FictionBook>"
    ).encode("utf-8")


class ParseFB2CLITests(unittest.TestCase):
    def setUp(self) -> None:
        self._tempdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tempdir.name)
        self.input_path = self.tmp / "book.fb2"
        self.input_path.write_bytes(
            _fb2(
                title="Сцена",
                paragraph="— Привет, — сказал он.",
            )
        )

    def tearDown(self) -> None:
        self._tempdir.cleanup()

    def _invoke(self, argv: list[str]) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = cli.main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_defaults_to_stdout_and_summary_to_stderr(self) -> None:
        code, stdout, stderr = self._invoke(["parse-fb2", str(self.input_path)])

        self.assertEqual(code, 0)
        self.assertEqual(stderr, "")
        self.assertTrue(stdout.endswith("\n"))
        records = [json.loads(line) for line in stdout.splitlines()]
        self.assertEqual(records[0]["record_kind"], "document")
        self.assertEqual(records[0]["schema"], "speech-processing.fb2-jsonl.v1")
        self.assertEqual(records[0]["parser"]["name"], "parse_fb2.py")

        summary_code, summary_stdout, summary_stderr = self._invoke(
            ["parse-fb2", str(self.input_path), "--summary"]
        )
        self.assertEqual(summary_code, 0)
        self.assertEqual(summary_stdout, stdout)
        self.assertEqual(
            summary_stderr,
            json.dumps(build_summary(records), ensure_ascii=False, sort_keys=True)
            + "\n",
        )
        self.assertIn('": ', summary_stderr)

    def test_output_option_writes_same_bytes_as_stdout(self) -> None:
        _, stdout, _ = self._invoke(["parse-fb2", str(self.input_path)])
        output_path = self.tmp / "nested" / "records.jsonl"

        code, option_stdout, stderr = self._invoke(
            [
                "parse-fb2",
                str(self.input_path),
                "-o",
                str(output_path),
            ]
        )

        self.assertEqual(code, 0)
        self.assertEqual(option_stdout, "")
        self.assertEqual(stderr, "")
        self.assertEqual(output_path.read_bytes(), stdout.encode("utf-8"))

        second_output = self.tmp / "second.jsonl"
        code, _, _ = self._invoke(
            [
                "parse-fb2",
                str(self.input_path),
                "--output",
                str(second_output),
            ]
        )
        self.assertEqual(code, 0)
        self.assertEqual(second_output.read_bytes(), output_path.read_bytes())

    def test_version_output(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit) as exit_info,
        ):
            cli.main(["parse-fb2", "--version"])

        self.assertEqual(exit_info.exception.code, 0)
        self.assertEqual(stdout.getvalue(), "parse_fb2.py 1.0.0\n")
        self.assertEqual(stderr.getvalue(), "")

    def test_zip_member_option(self) -> None:
        archive_path = self.tmp / "collection.zip"
        with zipfile.ZipFile(archive_path, "w") as archive:
            archive.writestr("first.fb2", _fb2(title="Первый"))
            archive.writestr("second.fb2", _fb2(title="Второй"))

        code, stdout, stderr = self._invoke(["parse-fb2", str(archive_path)])
        self.assertEqual(code, 1)
        self.assertEqual(stdout, "")
        self.assertEqual(
            stderr,
            "parse_fb2.py: error: ZIP archive contains multiple .fb2 members; pass --member\n",
        )

        code, stdout, stderr = self._invoke(
            [
                "parse-fb2",
                str(archive_path),
                "--member",
                "second.fb2",
            ]
        )
        self.assertEqual(code, 0)
        self.assertEqual(stderr, "")
        records = [json.loads(line) for line in stdout.splitlines()]
        section = next(
            record for record in records if record["record_kind"] == "section"
        )
        self.assertEqual(section["display_text"], "Второй")
        self.assertEqual(
            records[0]["provenance"]["archive_member"],
            "second.fb2",
        )

    def test_runtime_input_errors_return_one_with_stderr_message(self) -> None:
        missing_path = self.tmp / "missing.fb2"
        code, stdout, stderr = self._invoke(["parse-fb2", str(missing_path)])
        self.assertEqual((code, stdout), (1, ""))
        self.assertEqual(
            stderr,
            f"parse_fb2.py: error: input file not found: {missing_path.resolve()}\n",
        )

        code, stdout, stderr = self._invoke(
            [
                "parse-fb2",
                str(self.input_path),
                "--output",
                str(self.input_path),
            ]
        )
        self.assertEqual((code, stdout), (1, ""))
        self.assertEqual(
            stderr,
            "parse_fb2.py: error: output path must differ from the source FB2 path\n",
        )
        self.assertEqual(
            self.input_path.read_bytes(),
            _fb2(title="Сцена", paragraph="— Привет, — сказал он."),
        )

        invalid_xml = self.tmp / "invalid.fb2"
        invalid_xml.write_bytes(b"<FictionBook><body>")
        code, stdout, stderr = self._invoke(["parse-fb2", str(invalid_xml)])
        self.assertEqual((code, stdout), (1, ""))
        self.assertTrue(
            stderr.startswith("parse_fb2.py: error: invalid FB2 XML: ")
        )

        wrong_root = self.tmp / "wrong.fb2"
        wrong_root.write_bytes(b"<Wrong/>")
        code, stdout, stderr = self._invoke(["parse-fb2", str(wrong_root)])
        self.assertEqual((code, stdout), (1, ""))
        self.assertEqual(
            stderr,
            "parse_fb2.py: error: unexpected root element <Wrong>; expected <FictionBook>\n",
        )

        no_sections = self.tmp / "empty.fb2"
        no_sections.write_bytes(b"<FictionBook><body/></FictionBook>")
        code, stdout, stderr = self._invoke(["parse-fb2", str(no_sections)])
        self.assertEqual((code, stdout), (1, ""))
        self.assertEqual(
            stderr,
            "parse_fb2.py: error: FB2 contains no <body>/<section> elements\n",
        )

    def test_missing_command_or_input_exits_two(self) -> None:
        for argv in ([], ["parse-fb2"]):
            with self.subTest(argv=argv):
                stderr = io.StringIO()
                with (
                    contextlib.redirect_stderr(stderr),
                    self.assertRaises(SystemExit) as exit_info,
                ):
                    cli.main(argv)
                self.assertEqual(exit_info.exception.code, 2)
                self.assertIn("usage:", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
