from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

from pypdf import PdfReader


DEFAULT_TESSERACT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")


def find_tesseract() -> Path:
    if DEFAULT_TESSERACT.exists():
        return DEFAULT_TESSERACT
    return Path("tesseract")


def ocr_image(image_bytes: bytes, image_name: str, tessdata_dir: Path, lang: str) -> str:
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp_dir = Path(raw_tmp)
        image_path = tmp_dir / image_name
        output_base = tmp_dir / "page_ocr"
        image_path.write_bytes(image_bytes)

        command = [
            str(find_tesseract()),
            str(image_path),
            str(output_base),
            "--tessdata-dir",
            str(tessdata_dir),
            "-l",
            lang,
            "--psm",
            "6",
        ]
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if completed.returncode != 0:
            raise RuntimeError(
                "Tesseract OCR failed:\n"
                f"stdout: {completed.stdout}\n"
                f"stderr: {completed.stderr}"
            )
        return output_base.with_suffix(".txt").read_text(encoding="utf-8", errors="replace")


def pdf_to_markdown(pdf_path: Path, output_path: Path, tessdata_dir: Path, lang: str) -> None:
    reader = PdfReader(str(pdf_path))
    sections: list[str] = [
        f"# OCR Markdown: {pdf_path.name}",
        "",
        "> Generated from scanned PDF pages using Tesseract OCR.",
        "",
    ]

    for page_index, page in enumerate(reader.pages, start=1):
        print(f"OCR page {page_index}/{len(reader.pages)}")
        page_texts = []
        for image_index, image in enumerate(page.images, start=1):
            image_name = image.name or f"page_{page_index}_image_{image_index}.png"
            text = ocr_image(image.data, image_name, tessdata_dir, lang)
            if text.strip():
                page_texts.append(text.strip())

        page_text = "\n\n".join(page_texts).strip()
        sections.extend(
            [
                f"## Page {page_index}",
                "",
                page_text if page_text else "_No OCR text detected._",
                "",
            ]
        )

    output_path.write_text("\n".join(sections), encoding="utf-8")
    print(f"Wrote {output_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="OCR a scanned PDF into Markdown.")
    parser.add_argument("pdf_path", type=Path)
    parser.add_argument("output_path", type=Path)
    parser.add_argument("--tessdata-dir", type=Path, default=Path("tessdata"))
    parser.add_argument("--lang", default="vie+eng")
    args = parser.parse_args()

    pdf_to_markdown(args.pdf_path, args.output_path, args.tessdata_dir, args.lang)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
