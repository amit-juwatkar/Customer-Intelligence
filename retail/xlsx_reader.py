"""
Read an Excel (.xlsx) file with the Python standard library only.

An .xlsx file is a ZIP archive of XML files. This module opens the archive,
looks up the worksheets, and streams each sheet row by row, so even the
1-million-row Online Retail II file can be read without extra libraries.
"""
import re
import zipfile
from datetime import datetime, timedelta
from xml.etree.ElementTree import iterparse, fromstring

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
PKG_REL_NS = "{http://schemas.openxmlformats.org/package/2006/relationships}"
EXCEL_EPOCH = datetime(1899, 12, 30)


def excel_date(serial):
    """Convert an Excel date number (days since 1899-12-30) to a datetime."""
    return EXCEL_EPOCH + timedelta(days=float(serial))


def _col_index(cell_ref):
    """'C12' -> 2 (zero-based column number)."""
    letters = re.match(r"[A-Z]+", cell_ref).group(0)
    n = 0
    for ch in letters:
        n = n * 26 + (ord(ch) - 64)
    return n - 1


def _shared_strings(zf):
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    strings = []
    with zf.open("xl/sharedStrings.xml") as f:
        for _, el in iterparse(f):
            if el.tag == NS + "si":
                strings.append("".join(t.text or "" for t in el.iter(NS + "t")))
                el.clear()
    return strings


def list_sheets(path):
    """Return [(sheet name, path inside the zip)] in workbook order."""
    with zipfile.ZipFile(path) as zf:
        wb = fromstring(zf.read("xl/workbook.xml"))
        rels = fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        targets = {r.get("Id"): r.get("Target") for r in rels.iter(PKG_REL_NS + "Relationship")}
        sheets = []
        for s in wb.iter(NS + "sheet"):
            target = targets[s.get(REL_NS + "id")].lstrip("/")
            if not target.startswith("xl/"):
                target = "xl/" + target
            sheets.append((s.get("name"), target))
        return sheets


def iter_rows(path, sheet_target):
    """Yield each row of one sheet as a list of cell values.

    Text comes back as str and numbers as float. Dates stay as Excel numbers;
    convert them with excel_date().
    """
    with zipfile.ZipFile(path) as zf:
        shared = _shared_strings(zf)
        with zf.open(sheet_target) as f:
            row = {}
            for event, el in iterparse(f, events=("end",)):
                tag = el.tag
                if tag == NS + "c":
                    ctype = el.get("t")
                    if ctype == "inlineStr":
                        value = "".join(t.text or "" for t in el.iter(NS + "t"))
                    else:
                        v = el.find(NS + "v")
                        if v is None or v.text is None:
                            value = None
                        elif ctype == "s":
                            value = shared[int(v.text)]
                        elif ctype in ("str", "e"):
                            value = v.text
                        elif ctype == "b":
                            value = v.text == "1"
                        else:
                            value = float(v.text)
                    ref = el.get("r")
                    row[_col_index(ref) if ref else len(row)] = value
                    el.clear()
                elif tag == NS + "row":
                    if row:
                        width = max(row) + 1
                        yield [row.get(i) for i in range(width)]
                    row = {}
                    el.clear()
