"""Stamp 'n / N' page numbers at the bottom centre of a printed PDF.

The Edge print pipeline cannot use CSS margin boxes, so the numbers are added
after printing.  Always run on a freshly printed PDF (it rewrites the file).

Usage: python docs/stamp_pdf.py <pdf> [<pdf> ...]
"""
import sys

import pymupdf


def stamp(path):
    doc = pymupdf.open(path)
    total = doc.page_count
    for index, page in enumerate(doc, start=1):
        text = f'{index} / {total}'
        size = 8
        width = pymupdf.get_text_length(text, fontname='helv', fontsize=size)
        x = (page.rect.width - width) / 2
        y = page.rect.height - 26
        page.insert_text((x, y), text, fontname='helv', fontsize=size,
                         color=(0.42, 0.42, 0.42))
    doc.saveIncr()
    print(f'stamped {path}: {total} page(s)')


if __name__ == '__main__':
    for path in sys.argv[1:]:
        stamp(path)
