#!/usr/bin/env python3
"""Turns the lines bench/run_compare.sh collected into markdown tables.

Every configuration ran REPS times; the tables show the best median frame time of each, which is the
least disturbed by whatever else the machine was doing.

usage: report.py build-compare/results.txt > build-compare/results.md
"""
import collections
import re
import sys

NAMES = {
    'torus.obj': 'torus',
    'textured_torus.obj': 'textured torus',
    'knot_100k.obj': 'knot 100k',
    'knot_400k.obj': 'knot 400k',
}

SECTIONS = [
    ('Default view (the model covers about 11 to 15 % of the image), smooth shading', '1.00', 'smooth'),
    ('Close-up (zoom 0.5, the model covers about 73 % of the image), smooth shading', '0.50', 'smooth'),
    ('Normals shading (no lighting, the cheapest pixel shader)', '1.00', 'normals'),
]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else 'build-compare/results.txt'
    medians = collections.defaultdict(list)
    triangles = {}
    header = []
    gl = ''
    threads_seen = set()

    for line in open(path, encoding='utf-8'):
        if line.startswith('#'):
            header.append(line[1:].strip())
            continue
        fields = dict(re.findall(r'(\w+)=("[^"]*"|\S+)', line))
        if not fields:
            continue
        key = (fields['model'], fields['size'], fields['zoom'], fields['shade'], fields['threads'], fields['engine'])
        medians[key].append(float(fields['median_ms']))
        triangles[fields['model']] = int(fields['triangles'])
        threads_seen.add(fields['threads'])
        if fields['engine'] == 'llvmpipe':
            gl = f"{fields['gl_renderer'].strip(chr(34))}, OpenGL {fields['gl_version'].strip(chr(34))}"

    threads = sorted(threads_seen, key=int)
    print('Median frame time in ms, OpenRast / llvmpipe; the factor is how many times faster OpenRast is.')
    print()
    for line in header + ([f'llvmpipe: {gl}'] if gl else []):
        print(f'- {line}')

    for title, zoom, shade in SECTIONS:
        rows = sorted({k[:2] for k in medians if k[2] == zoom and k[3] == shade},
                      key=lambda k: (triangles[k[0]], int(k[1].split('x')[0])))
        if not rows:
            continue
        print(f'\n### {title}\n')
        head = '| Model | Triangles | Size |'
        rule = '| --- | ---: | --- |'
        for t in threads:
            label = '1 thread' if t == '1' else f'{t} threads'
            head += f' {label} | |'
            rule += ' ---: | ---: |'
        print(head)
        print(rule)
        for model, size in rows:
            cells = []
            for t in threads:
                ours = medians.get((model, size, zoom, shade, t, 'openrast'))
                theirs = medians.get((model, size, zoom, shade, t, 'llvmpipe'))
                if not ours or not theirs:
                    cells += ['–', '']
                    continue
                best_ours, best_theirs = min(ours), min(theirs)
                cells += [f'{best_ours:.1f} / {best_theirs:.1f}', f'**{best_theirs / best_ours:.1f}×**']
            print(f"| {NAMES.get(model, model)} | {triangles[model]:,} | {size.replace('x', ' × ')} | " + ' | '.join(cells) + ' |')

    spreads = [(max(v) / min(v), k) for k, v in medians.items() if len(v) > 1]
    if spreads:
        worst, key = max(spreads)
        print(f'\nLargest difference between the runs of one configuration: {worst:.2f}× '
              f"({key[5]}, {NAMES.get(key[0], key[0])}, {key[1].replace('x', ' × ')}, "
              f"{key[4]} thread{'' if key[4] == '1' else 's'}).")


if __name__ == '__main__':
    main()
