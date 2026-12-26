#!/usr/bin/env python3
"""Draws the README's benchmark chart: how many times faster OpenRast renders than Mesa llvmpipe.

usage: scripts/make_bench_chart.py [out_dir]        (default docs/media)

Writes benchmark-light.svg and benchmark-dark.svg; the README picks one by the reader's color scheme.
The factors are the 1920 x 1080 default view rows of bench/RESULTS.md, keep them in step with it.
"""
import os
import sys

# (model, triangles, factor with 1 thread, factor with all cores)
MACHINES = [
    ('Xeon virtual machine · 4 cores', [
        ('torus', '2.3k', 1.6, 2.7),
        ('textured torus', '4.1k', 1.9, 2.4),
        ('knot 100k', '102k', 3.2, 5.0),
        ('knot 400k', '410k', 3.3, 5.0),
    ]),
    ('Ryzen AI 9 HX 370 laptop · 12 cores', [
        ('torus', '2.3k', 2.0, 2.1),
        ('textured torus', '4.1k', 1.4, 1.9),
        ('knot 100k', '102k', 3.3, 7.9),
        ('knot 400k', '410k', 3.4, 7.7),
    ]),
]

THEMES = {
    'light': dict(ink='#191919', ink2='#666666', grid='#e7e7e7', axis='#c2c2c2',
                  series=('#257de0', '#f47230')),
    'dark': dict(ink='#efefef', ink2='#9c9c9c', grid='#30363d', axis='#484f58',
                 series=('#338ced', '#e76624')),
}
SERIES = ('1 thread', 'all cores')
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"

WIDTH = 880
LABEL_RIGHT = 140          # right edge of the model names
PANEL_X = (160, 515)       # where the 0× baseline of each panel is
PANEL_W = 290              # 0× to MAX_FACTOR
MAX_FACTOR = 8
TOP = 136                  # first row
ROW = 52                   # row pitch
BAR = 12                   # bar thickness
GAP = 2                    # surface gap between the two bars of a row
RADIUS = 4                 # rounded data end


def x_of(panel, factor):
    return PANEL_X[panel] + factor / MAX_FACTOR * PANEL_W


def bar_path(x0, y, x1):
    """A horizontal bar, square at the baseline and rounded at its end."""
    r = min(RADIUS, (x1 - x0) / 2, BAR / 2)
    return (f'M{x0:.1f},{y:.1f} H{x1 - r:.1f} A{r},{r} 0 0 1 {x1:.1f},{y + r:.1f} '
            f'V{y + BAR - r:.1f} A{r},{r} 0 0 1 {x1 - r:.1f},{y + BAR:.1f} H{x0:.1f} Z')


def chart(theme):
    t = THEMES[theme]
    rows = len(MACHINES[0][1])
    plot_top = TOP - 10
    plot_bottom = TOP + rows * ROW - 10
    height = plot_bottom + 76
    out = []
    add = out.append

    add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
        f'viewBox="0 0 {WIDTH} {height}" font-family="{FONT}" role="img" aria-labelledby="title desc">')
    desc = '; '.join(f'{name}: ' + ', '.join(f'{m} {a}× with 1 thread, {b}× with all cores' for m, _, a, b in data)
                     for name, data in MACHINES)
    add('<title id="title">How many times faster OpenRast renders than Mesa llvmpipe</title>')
    add(f'<desc id="desc">1920 × 1080, smooth shading. {desc}.</desc>')

    add(f'<text x="0" y="24" font-size="17" font-weight="600" fill="{t["ink"]}">'
        'How many times faster OpenRast renders than Mesa llvmpipe</text>')
    add(f'<text x="0" y="46" font-size="13" fill="{t["ink2"]}">'
        '1920 × 1080, smooth shading, the whole model in view · llvmpipe frame time ÷ OpenRast frame time</text>')

    # legend
    lx = 0
    for k, name in enumerate(SERIES):
        add(f'<rect x="{lx}" y="64" width="12" height="12" rx="3" fill="{t["series"][k]}"/>')
        add(f'<text x="{lx + 18}" y="74.5" font-size="13" fill="{t["ink"]}">{name}</text>')
        lx += 18 + 8 * len(name) + 24

    for p, (machine, data) in enumerate(MACHINES):
        x0 = PANEL_X[p]
        add(f'<text x="{x0}" y="{TOP - 20}" font-size="13" font-weight="600" fill="{t["ink"]}">{machine}</text>')
        # grid and ticks
        for f in range(0, MAX_FACTOR + 1, 2):
            x = x_of(p, f)
            if f:
                add(f'<line x1="{x:.1f}" y1="{plot_top}" x2="{x:.1f}" y2="{plot_bottom}" '
                    f'stroke="{t["grid"]}" stroke-width="1"/>')
            add(f'<text x="{x:.1f}" y="{plot_bottom + 18}" font-size="11" fill="{t["ink2"]}" '
                f'text-anchor="middle" font-variant-numeric="tabular-nums">{f}×</text>')
        # bars
        for r, (model, triangles, *factors) in enumerate(data):
            y = TOP + r * ROW
            if p == 0:
                add(f'<text x="{LABEL_RIGHT}" y="{y + 10}" font-size="13" fill="{t["ink"]}" '
                    f'text-anchor="end">{model}</text>')
                add(f'<text x="{LABEL_RIGHT}" y="{y + 26}" font-size="11" fill="{t["ink2"]}" '
                    f'text-anchor="end">{triangles} triangles</text>')
            for k, factor in enumerate(factors):
                by = y + k * (BAR + GAP)
                x1 = x_of(p, factor)
                add(f'<path d="{bar_path(x0, by, x1)}" fill="{t["series"][k]}"/>')
                add(f'<text x="{x1 + 5:.1f}" y="{by + 10}" font-size="11" fill="{t["ink"]}">{factor:.1f}×</text>')
        # baseline over the bars' square ends, then the llvmpipe reference line at 1×
        add(f'<line x1="{x0}" y1="{plot_top}" x2="{x0}" y2="{plot_bottom}" stroke="{t["axis"]}" stroke-width="1"/>')
        xr = x_of(p, 1)
        add(f'<line x1="{xr:.1f}" y1="{plot_top}" x2="{xr:.1f}" y2="{plot_bottom}" stroke="{t["ink2"]}" '
            'stroke-width="1.5" stroke-dasharray="6 4"/>')
        add(f'<text x="{xr:.1f}" y="{plot_bottom + 34}" font-size="11" fill="{t["ink2"]}" '
            'text-anchor="middle">llvmpipe = 1×</text>')

    add(f'<text x="0" y="{height - 6}" font-size="11" fill="{t["ink2"]}">'
        'Best median of 3 runs of 100 frames each, the laptop with an earlier version. All numbers and how they were measured: '
        'bench/RESULTS.md</text>')
    add('</svg>')
    return '\n'.join(out) + '\n'


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else 'docs/media'
    os.makedirs(out_dir, exist_ok=True)
    for theme in THEMES:
        path = os.path.join(out_dir, f'benchmark-{theme}.svg')
        with open(path, 'w', encoding='utf-8') as f:
            f.write(chart(theme))
        print(f'wrote {path}')


if __name__ == '__main__':
    main()
