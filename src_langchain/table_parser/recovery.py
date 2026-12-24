"""Bounded retries for long tables. Only stitch at a verified, unique row overlap."""

import copy

import numpy as np
from PIL import Image

from .context import compact, rows_of
from .execution import setting
from .grid import grid_errors


def separators(image):
    ink = np.asarray(image.convert('L')) < 185
    density = ink.mean(axis=1)

    def centers(mask):
        indexes = np.flatnonzero(mask)
        if not len(indexes):
            return []
        return [int((g[0] + g[-1]) // 2) for g in np.split(indexes, np.where(np.diff(indexes) > 1)[0] + 1)]

    rules = centers(density > 0.55)
    if len(rules) < 6:
        rules = centers(density < 0.012)
    edges = [0]
    for y in rules:
        if y - edges[-1] >= 8 and image.height - y >= 8:
            edges.append(y)
    return edges + [image.height]


def stitch(left, right, header_count):
    a, b = rows_of(left), rows_of(right)

    def signatures(rows):
        return [
            tuple((c['col'], c['rowspan'], c['colspan'], compact(c['text'])) for c in row) for row in rows.values()
        ]

    if left['structure']['col_count'] != right['structure']['col_count']:
        raise ValueError('band_width_changed')
    if len(a) != left['structure']['row_count'] or len(b) != right['structure']['row_count']:
        raise ValueError('band_ambiguous_rowspan')
    first, second = signatures(a), signatures(b)
    if any(t.get('header_rows', header_count) != header_count for t in (left, right)):
        raise ValueError('band_header_depth_changed')
    if header_count and first[:header_count] != second[:header_count]:
        raise ValueError('band_header_changed')
    tail = second[header_count:]
    overlaps = [
        k
        for k in range(1, min(4, len(first) - header_count, len(tail) - 1) + 1)
        if first[-k:] == tail[:k] and any(c[-1] for row in tail[:k] for c in row)
    ]
    if len(overlaps) != 1:
        raise ValueError('band_overlap_ambiguous')
    k = overlaps[0]
    if first[-k:] in [first[i : i + k] for i in range(len(first) - k)] or any(
        tail[i : i + k] == tail[:k] for i in range(1, len(tail) - k + 1)
    ):
        raise ValueError('band_duplicate_rows')
    skip = header_count + k
    if any(c['row'] < skip < c['row'] + c['rowspan'] for c in right['structure']['cells']) or any(
        c['row'] < len(first) - k < c['row'] + c['rowspan'] for c in left['structure']['cells']
    ):
        raise ValueError('band_crossing_span')
    joined = copy.deepcopy(left)
    structure = joined['structure']
    structure['cells'].extend(
        dict(c, row=c['row'] + len(first) - skip) for c in right['structure']['cells'] if c['row'] >= skip
    )
    structure['row_count'] += len(second) - skip
    if grid_errors(structure, complete=True):
        raise ValueError('band_invalid_grid')
    return joined


def read_bands(path, read, header_count=1):
    """Repeat printed top band and share two physical rows across adjacent crops."""
    with Image.open(path) as source:
        image = source.convert('RGB')
    edges = separators(image)
    count = len(edges) - 1
    if count < header_count + 6 or header_count > 6:
        return [], ['no_safe_band_boundary']
    attempts = int(setting('TABLE_SPLIT_ATTEMPTS', 2, 1, True))
    for level in range(1, min(attempts, 3) + 1):
        parts = 2**level
        if count - header_count < 3 * parts:
            break
        cuts = [header_count + round((count - header_count) * i / parts) for i in range(parts + 1)]
        joined, bands = None, []
        for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
            start = edges[a - 2] if i else 0
            head = edges[header_count] if i else 0
            band = Image.new('RGB', (image.width, head + edges[b] - start), 'white')
            if head:
                band.paste(image.crop((0, 0, image.width, head)))
            band.paste(image.crop((0, start, image.width, edges[b])), (0, head))
            target = path.with_name(f'{path.stem}_split{level}_{i}.png')
            band.save(target)
            tables, issues = read(target)
            if issues or len(tables) != 1:
                joined = None
                break
            bands.append(dict(crop=str(target), y=[start, edges[b]], repeated_header_pixels=head))
            try:
                joined = tables[0] if joined is None else stitch(joined, tables[0], header_count)
            except ValueError as exc:
                return [], [str(exc)]
        if joined:
            joined.setdefault('provenance', {})['bands'] = bands
            return [joined], []
    return [], ['band_retry_exhausted']
