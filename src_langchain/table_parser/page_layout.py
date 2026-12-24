"""PDF text coverage and residual table candidates, in upright page coordinates."""

import math
import re
from collections import defaultdict

import pymupdf as fitz


def normalized(page, box):
    bounds = fitz.Rect(box) * page.rotation_matrix
    return [v / (page.rect.width if i % 2 == 0 else page.rect.height) for i, v in enumerate(bounds)]


def transformed(box, transform):
    """Map PDF boxes through the same expanded Pillow rotations as the image."""
    if not transform.get('original_size'):
        return box
    w, h = transform['original_size']
    angle = (transform.get('deskew') or {}).get('angle', 0) - transform['coarse_clockwise']
    if not angle:
        return box
    tw, th = transform['upright_size']
    a = math.radians(angle)
    points = [((x - 0.5) * w, (y - 0.5) * h) for x in box[::2] for y in box[1::2]]
    xs = [0.5 + (x * math.cos(a) + y * math.sin(a)) / tw for x, y in points]
    ys = [0.5 + (y * math.cos(a) - x * math.sin(a)) / th for x, y in points]
    return [min(xs), min(ys), max(xs), max(ys)]


def area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def covered(box, boxes, fraction=0.5):
    return any(
        area([max(box[0], b[0]), max(box[1], b[1]), min(box[2], b[2]), min(box[3], b[3])]) >= area(box) * fraction
        for b in boxes
    )


def page_profile(page):
    text = ''.join(page.get_text('text').split())
    bad = sum(c == '\ufffd' or '\ue000' <= c <= '\uf8ff' for c in text)
    images = [normalized(page, i['bbox']) for i in page.get_image_info()]
    images = [[max(0, x), max(0, y), min(1, r), min(1, b)] for x, y, r, b in images]
    words = [(normalized(page, w[:4]), w[4]) for w in page.get_text('words')]
    coverage = sum(area(b) for b, _ in words)
    large = [b for b in images if area(b) >= 0.08]
    scan = sum(map(area, large)) >= 0.55 and (coverage < 0.055 or len(text) < 100)
    usable = (
        not page.rotation and len(text) - bad >= 16 and bad <= len(text) * 0.03 and coverage >= 0.002 and not scan
    )
    return dict(usable=usable, characters=len(text), invalid=bad, text_coverage=coverage, images=large), words


def residual_regions(words, images, boxes):
    """Find rows sharing numeric left/right edges outside previously detected grids."""
    result = []
    for box in images:
        if not covered(box, boxes, 0.15) and not any(covered(b, [box]) for b in boxes):
            result.append(dict(kind='image_candidate', box=box))
    rows = []
    for b, text in sorted(words, key=lambda item: sum(item[0][1::2])):
        if covered(b, boxes) or area(b) <= 0:
            continue
        center = (b[1] + b[3]) / 2
        if not rows or center - rows[-1][0] > 0.005:
            rows.append((center, []))
        rows[-1][1].append((b, text))
    groups = []
    for i, (y, row) in enumerate(rows):
        numeric = [b for b, t in row if re.fullmatch(r'[(（+\-−]?\d[\d,.，]*[%％)）]?', t)]
        if len(numeric) < 2:
            continue
        if groups:
            last, edges = groups[-1][-1]
            aligned = sum(any(abs(a[k] - b[k]) < 0.012 for b in edges for k in (0, 2)) for a in numeric)
            if y - rows[last][0] < 0.055 and aligned >= 2:
                groups[-1].append((i, numeric))
                continue
        groups.append([(i, numeric)])
    for group in groups:
        if len(group) < 3:
            continue
        start, end = group[0][0], group[-1][0]
        for _ in range(2):
            if start and rows[start][0] - rows[start - 1][0] < 0.035 and len(rows[start - 1][1]) >= 2:
                start -= 1
        parts = [b for _, row in rows[start : end + 1] for b, _ in row]
        box = [
            max(0, min(b[0] for b in parts) - 0.008),
            max(0, min(b[1] for b in parts) - 0.005),
            min(1, max(b[2] for b in parts) + 0.008),
            min(1, max(b[3] for b in parts) + 0.005),
        ]
        if not covered(box, boxes, 0.1):
            result = [r for r in result if not covered(box, [r['box']])]
            result.append(dict(kind='table', box=box, detection='aligned_numbers'))
    return result


def partition_blocks(page, blocks, transform, regions):
    """Retain original PDF blocks for audit. Split mixed blocks into searchable lines."""
    tables = [r for r in regions if r['kind'] in ('table', 'key_value')]
    replacements = [r for r in regions if 'ocr_document' in r['stages'] and r.get('status') == 'parsed']
    indexed = defaultdict(list)
    for w in page.get_text('words'):
        indexed[w[5]].append(w)
    for block in blocks:
        block['normalized_box'] = transformed(normalized(page, block['bbox']), transform)
        lines = defaultdict(list)
        owners = set()
        for w in indexed[block['block_number']]:
            box = transformed(normalized(page, w[:4]), transform)
            owner = next((r for r in tables + replacements if covered(box, [r['box']])), None)
            if owner:
                owners.add(owner['region'])
            else:
                lines[w[6]].append((box, w[4]))
        if owners:
            block['covered_by_regions'] = sorted(owners)
            block['body_text'] = '\n'.join(' '.join(t for _, t in line) for line in lines.values())
        elif not lines and covered(block['normalized_box'], [r['box'] for r in tables + replacements]):
            block['body_text'] = ''
        block['body_lines'] = [
            dict(
                text=' '.join(t for _, t in line),
                box=[fn(b[k] for b, _ in line) for k, fn in enumerate((min, min, max, max))],
            )
            for line in lines.values()
        ]
