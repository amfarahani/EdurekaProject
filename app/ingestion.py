from pathlib import Path

import fitz
import pandas as pd


def decode_text(content: bytes) -> str:
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return content.decode("cp1252")


def normalize_text(text: str) -> str:
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def pdf_text(path: Path) -> tuple[str, list[dict[str, object]], bool]:
    text_parts: list[str] = []
    metadata: list[dict[str, object]] = []
    try:
        with fitz.open(path) as document:
            for page_number, page in enumerate(document, start=1):
                text = normalize_text(page.get_text("text"))
                text_parts.append(text)
                metadata.append({"page": page_number, "characters": len(text)})
    except Exception:
        from pypdf import PdfReader

        reader = PdfReader(path)
        for page_number, page in enumerate(reader.pages, start=1):
            text = normalize_text(page.extract_text() or "")
            text_parts.append(text)
            metadata.append({"page": page_number, "characters": len(text)})

    text = normalize_text("\n".join(text_parts))
    likely_scanned = len(text) < 50
    return text, metadata, likely_scanned


def csv_text(path: Path) -> tuple[str, list[dict[str, object]]]:
    content = path.read_bytes()
    text = decode_text(content)
    try:
        frame = pd.read_csv(path)
    except UnicodeDecodeError:
        frame = pd.read_csv(path, encoding="cp1252")

    lines = [
        f"[row {index}] " + " | ".join(f"{column}: {value}" for column, value in row.items())
        for index, row in frame.fillna("").iterrows()
    ]
    metadata = [{"rows": len(frame), "columns": list(frame.columns)}]
    return normalize_text("\n".join(lines)), metadata


def delimited_text(content: bytes) -> str:
    text = decode_text(content)
    return normalize_text(text)


def excel_sheets(path: Path) -> list[str]:
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        import openpyxl

        workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
        return workbook.sheetnames
    if suffix == ".xls":
        import xlrd

        workbook = xlrd.open_workbook(path)
        return workbook.sheet_names()
    return []


def excel_text(path: Path, sheet: str) -> tuple[str, list[dict[str, object]]]:
    frame = pd.read_excel(path, sheet_name=sheet)
    lines = [
        f"[row {index}] " + " | ".join(f"{column}: {value}" for column, value in row.items())
        for index, row in frame.fillna("").iterrows()
    ]
    metadata = [{"sheet": sheet, "rows": len(frame), "columns": list(frame.columns)}]
    return normalize_text("\n".join(lines)), metadata
