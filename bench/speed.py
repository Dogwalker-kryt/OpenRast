#!/usr/bin/env python3
"""Compares the working tree with another version of OpenRast: how much faster or slower is it, and are its pictures the same?

usage: bench/speed.py [version]        a commit, branch or tag, by default the one where this branch left origin/main

Builds the program of both versions in build-speed/ and draws the same scenes with them. Every round runs both right after
each other and swaps who comes first, so whatever else the machine is doing hits both. What counts is the change from one to
the other in each round: the table has the middle one of all rounds, and the range the real one is in with at least 95 %
probability (from 6 rounds on). Bold are changes of more than 1 % whose whole range lies on one side of 0.

Environment:
    ROUNDS   how often every scene runs with both versions   (10)
    FRAMES   frames of one run, during one camera turn       (40)
    SCENES   only those whose name fits this regular expression, e.g. "knot|cutouts"
    SUMMARY  a file that gets the table too, appended        (none)
"""
import math
import os
import re
import shutil
import statistics
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'build-speed')
ROUNDS = int(os.environ.get('ROUNDS', 10))
FRAMES = int(os.environ.get('FRAMES', 40))
SIZE = (1280, 720)

# what, the model, options
SCENES = [
    ('knot, smooth', 'knot_100k', ''),
    ('knot, smooth, 1 thread', 'knot_100k', '-threads 1'),
    ('knot, smooth, MSAA', 'knot_100k', '-msaa 4'),
    ('big knot, smooth', 'knot_400k', ''),
    ('textures close up, 1 thread', 'textured_torus', '-zoom 0.5 -threads 1'),
    ('normal maps, 1 thread', 'bumpy_torus', '-threads 1'),
    ('normal maps, shadows, floor', 'bumpy_torus', '-lights sun -shadows -floor'),
    ('knot, pbr, 1 thread', 'knot_100k', '-shade pbr -threads 1'),
    ('knot, sky, shadows, ground, MSAA', 'knot_100k', '-sun 20 -shadows -floor -msaa 4'),
    ('cutouts, sky, shadows, ground', 'lattice_torus', '-sun 20 -shadows -floor'),
    ('glowing knot at dusk, MSAA', 'neon_knot', '-sun -9 -shadows -floor -msaa 4'),
    ('glass balls at dusk, MSAA', 'glass_balls', '-sun -6 -shadows -floor -msaa 4'),
]


def git(*args):
    return subprocess.run(['git', '-C', ROOT, *args], check=True, capture_output=True, text=True).stdout.strip()


def commit_of(version):
    """The full name of a commit, None when it isn't there."""
    try:
        return git('rev-parse', '--verify', '--quiet', f'{version}^{{commit}}')
    except subprocess.CalledProcessError:
        return None


def unpack(commit):
    """The source of a commit in build-speed/old-source."""
    source, build, stamp = (os.path.join(OUT, name) for name in ('old-source', 'old', 'old-commit'))
    if os.path.exists(stamp) and open(stamp, encoding='utf-8').read() == commit:
        return source, build
    # the files of another commit can be older than what was built from the last one, and ninja only looks at the time
    for path in (source, build):
        shutil.rmtree(path, ignore_errors=True)
    os.makedirs(source)
    archive = subprocess.Popen(['git', '-C', ROOT, 'archive', commit], stdout=subprocess.PIPE)
    subprocess.run(['tar', '-x', '-C', source], stdin=archive.stdout, check=True)
    if archive.wait() != 0:
        sys.exit(f'git archive {commit} failed')
    with open(stamp, 'w', encoding='utf-8') as f:
        f.write(commit)
    return source, build


def build(source, build_dir):
    """The program of a version, without the window and the tests."""
    subprocess.run(['cmake', '-S', source, '-B', build_dir, '-G', 'Ninja', '-DOPENRAST_GTK=OFF', '-DOPENRAST_BUILD_TESTS=OFF',
                    '-DOPENRAST_BUILD_EXAMPLES=OFF'], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(['cmake', '--build', build_dir, '--target', 'openrast'], check=True, stdout=subprocess.DEVNULL)
    return os.path.join(build_dir, 'openrast')


class Failed(Exception):
    """A version that can't draw a scene, because it doesn't know an option yet."""


def run(program, model, options, *what):
    """What the program prints."""
    # -obj and not -model, which versions before 2026-12-19 don't know
    done = subprocess.run([program, '-obj', os.path.join('models', f'{model}.obj'), '-w', str(SIZE[0]), '-h', str(SIZE[1]),
                           *options.split(), *what], cwd=ROOT, capture_output=True, text=True)
    printed = re.sub(r'\x1b\[[0-9;]*m', '', done.stdout + done.stderr)
    if done.returncode != 0:
        why = re.search(r'\[error\] *(.*)', printed)
        raise Failed(why.group(1) if why else f'exit code {done.returncode}')
    return printed


def median_ms(program, model, options):
    return float(re.search(r'median ([0-9.]+)', run(program, model, options, '-bench', str(FRAMES))).group(1))


def compare_pictures(old, new, model, options):
    """Whether both draw the same picture, in words."""
    pixels = []
    for name, program in (('old', old), ('new', new)):
        path = os.path.join(OUT, f'{name}.ppm')
        try:
            run(program, model, options, '-ppm', path)
        except Failed as why:
            raise Failed(f'{name}: {why}') from None
        with open(path, 'rb') as f:
            pixels.append(f.read()[-3 * SIZE[0] * SIZE[1]:])
    if pixels[0] == pixels[1]:
        return 'the same'
    different, most = 0, 0
    row = 3 * SIZE[0]
    for start in range(0, len(pixels[0]), row):
        a, b = (p[start:start + row] for p in pixels)
        if a == b:
            continue
        apart = [abs(x - y) for x, y in zip(a, b)]
        different += sum(any(apart[i:i + 3]) for i in range(0, row, 3))
        most = max(most, *apart)
    return f'{different:,} pixels differ, by up to {most} of 255'


def middle_and_range(values):
    """The median, and a range that has the real one in it with at least 95 % probability, whatever the values are like:
    each of them is above or below the real one like a flipped coin, and n coins rarely show only a few heads or tails."""
    values = sorted(values)
    n = len(values)
    edge, chance = 0, 1 / 2 ** n
    while 2 * (chance + math.comb(n, edge + 1) / 2 ** n) <= 0.05:
        edge += 1
        chance += math.comb(n, edge) / 2 ** n
    return statistics.median(values), values[edge], values[n - 1 - edge]


def percent(ratio):
    return f'{ratio * 100 - 100:+.1f}'.replace('-', '−')


def processor():
    for line in open('/proc/cpuinfo', encoding='utf-8'):
        if line.startswith('model name'):
            return line.split(':', 1)[1].strip()
    return 'unknown processor'


def main():
    if len(sys.argv) > 2 or sys.argv[1:2] in (['-h'], ['--help']):
        sys.exit(__doc__.strip())
    version = sys.argv[1] if len(sys.argv) > 1 else ''
    commit = commit_of(version) if version else None
    if version and not commit:
        print(f"{version} isn't there, taking the version where this branch left origin/main instead")
    if not commit:
        if not commit_of('origin/main'):
            sys.exit('there is no origin/main here, say which version to compare with')
        commit = git('merge-base', 'HEAD', 'origin/main')
        if commit == commit_of('HEAD') and not git('status', '--porcelain', '--untracked-files=no'):
            commit = commit_of('HEAD^') or commit  # on main itself

    os.makedirs(OUT, exist_ok=True)
    source, old_build = unpack(commit)
    scenes = [scene for scene in SCENES if re.search(os.environ.get('SCENES', ''), scene[0])]
    if not scenes:
        sys.exit('no scene fits, there are: ' + '; '.join(scene[0] for scene in SCENES))

    names = [git('rev-parse', '--short', commit), git('describe', '--always', '--dirty', '--exclude', '*')]
    print(f'building {names[0]} and {names[1]}', flush=True)
    new = build(ROOT, os.path.join(OUT, 'new'))
    try:
        old = build(source, old_build)
    except subprocess.CalledProcessError:
        sys.exit(f"{names[0]} can't be built here, so there is nothing to compare with")

    for model in sorted({scene[1] for scene in scenes}):
        path = os.path.join('models', f'{model}.obj')
        if not os.path.exists(os.path.join(ROOT, path)):
            subprocess.run([sys.executable, 'scripts/gen_test_models.py', path], cwd=ROOT, check=True)

    pictures, failed = [], set()
    for i, (_, model, options) in enumerate(scenes):
        try:
            pictures.append(compare_pictures(old, new, model, options))
        except Failed as why:
            pictures.append(str(why))
            failed.add(i)
    times = [[] for _ in scenes]
    for r in range(ROUNDS):
        print(f'round {r + 1} of {ROUNDS}', flush=True)
        for i, (_, model, options) in enumerate(scenes):
            if i in failed:
                continue
            pair = {}
            for program in (old, new) if r % 2 == 0 else (new, old):
                pair[program] = median_ms(program, model, options)
            times[i].append((pair[old], pair[new]))

    lines = [f'### Speed and pictures of {names[1]}, compared with {names[0]}', '',
             f'{processor()}, {os.cpu_count()} CPUs. Median time of a frame of {SIZE[0]} × {SIZE[1]}, the middle one of {ROUNDS} runs with '
             f'{FRAMES} frames each.', '',
             f'| Scene | {names[0]} | {names[1]} | Time | | Picture |', '| --- | ---: | ---: | ---: | --- | --- |']
    for (what, _, _), picture, pairs in zip(scenes, pictures, times):
        if not pairs:
            lines.append(f'| {what} | – | – | – | | {picture} |')
            continue
        middle, low, high = middle_and_range([after / before for before, after in pairs])
        change = f'{percent(middle)} %'
        if abs(middle - 1) > 0.01 and (low > 1 or high < 1):
            change = f'**{change}**'
        before, after = (statistics.median(column) for column in zip(*pairs))
        lines.append(f'| {what} | {before:.2f} ms | {after:.2f} ms | {change} | {percent(low)} to {percent(high)} | {picture} |')
    table = '\n'.join(lines) + '\n'
    print('\n' + table)
    if os.environ.get('SUMMARY'):
        with open(os.environ['SUMMARY'], 'a', encoding='utf-8') as f:
            f.write(table)


if __name__ == '__main__':
    main()
