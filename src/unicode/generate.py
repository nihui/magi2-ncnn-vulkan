# SPDX-License-Identifier: Apache-2.0
"""Regenerate data.h from the Unicode 18.0.0 UCD. Usage: python3 generate.py /path/to/ucd"""
import sys
from pathlib import Path

ucd = Path(sys.argv[1])
props = (ucd / 'DerivedNormalizationProps.txt').read_text(encoding='utf-8')
assert props.startswith('# DerivedNormalizationProps-18.0.0.txt')
excluded = set()
for line in props.splitlines():
    fields = line.partition('#')[0].strip().split(';')
    if len(fields) < 2 or fields[1].strip() != 'Full_Composition_Exclusion':
        continue
    limits = [int(x, 16) for x in fields[0].strip().split('..')]
    excluded.update(range(limits[0], limits[-1] + 1))

properties = [(0, 0)] * 0x110000
mapping = {}
category = {'L': 1, 'M': 2, 'N': 3, 'Z': 4}
for line in (ucd / 'UnicodeData.txt').read_text(encoding='utf-8').splitlines():
    cp, name, gc, ccc, _, decomp, *rest = line.split(';')
    cp = int(cp, 16)
    value = (category.get(gc[0], 0), int(ccc))
    if name.endswith(', First>'):
        first = cp
    elif name.endswith(', Last>'):
        properties[first:cp + 1] = [value] * (cp - first + 1)
    else:
        properties[cp] = value
    if decomp and not decomp.startswith('<'):
        mapping[cp] = [int(x, 16) for x in decomp.split()]
    # The tokenizer only lowercases the ASCII letters in contraction suffixes.
    lower = rest[7]
    if cp >= 128 and lower:
        assert chr(int(lower, 16)) not in 'strevmld'

def expand(cp):
    if cp not in mapping:
        return [cp]
    return [part for x in mapping[cp] for part in expand(x)]

ranges = [(i, *v) for i, v in enumerate(properties) if i == 0x10ffff or v != properties[i + 1]]
scalars, decompositions, compositions = [], [], []
for cp, seq in sorted(mapping.items()):
    parts = expand(cp)
    assert len(parts) <= 4 and len(scalars) < 65536
    decompositions.append((cp, len(scalars), len(parts)))
    scalars.extend(parts)
    if len(seq) == 2 and cp not in excluded:
        compositions.append((*seq, cp))

with Path(__file__).with_name('data.h').open('w', encoding='ascii', newline='\n') as f:
    f.write('// SPDX-License-Identifier: Unicode-3.0\n')
    f.write('// Generated from Unicode 18.0.0 by generate.py. See LICENSE.txt.\n')
    for decl, rows in [('PropertyRange properties', ranges), ('int scalars', scalars),
                       ('Decomposition decompositions', decompositions), ('Composition compositions', sorted(compositions))]:
        f.write('\nstatic const ' + decl + '[] = {\n')
        items = [('{' + ', '.join(map(str, row)) + '}') if isinstance(row, tuple) else str(row) for row in rows]
        count = 4 if isinstance(rows[0], tuple) else 12
        for i in range(0, len(items), count):
            f.write('    ' + ', '.join(items[i:i + count]) + ',\n')
        f.write('};\n')
