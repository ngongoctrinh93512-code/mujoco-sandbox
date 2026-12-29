"""Build a metadata-only LIBERO-CF64k split. Run python3 -B e5_cf.py.

The split is local to this experiment. No archive is opened and no outcome is
inferred from a perturbation name. Join sample_id/context_id to the original
indices for NPZ paths and expected payload digests.
"""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / 'upstream/assets/cf64k'
OUT = HERE / 'out/e5/cf'
FIRST = 'shards/samples-00000.tar'
DATASET_SHA256 = 'feb66f6b8d42bc174b82ce8d81ba114a21d3ebfc17ba5bf81d7c31bb6bebc085'
RATIOS = {'train': .8, 'validation': .1, 'test': .1}
GT_NAMES = {'gt', 'ground_truth', 'ground-truth'}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def valid_record(row):
    return (type(row['bytes']) is int and row['bytes'] > 0 and
            re.fullmatch('[0-9a-f]{64}', row['sha256']))


def read(data, expected_sha):
    raw = (data / 'dataset.json').read_bytes()
    hashes = {'dataset.json': digest(raw)}
    check(hashes['dataset.json'] == expected_sha, 'dataset.json SHA256 mismatch')
    doc = json.loads(raw)

    def verified(name):
        buf = (data / name).read_bytes()
        hashes[name] = digest(buf)
        check(hashes[name] == doc['indices'][name], name + ' SHA256 mismatch')
        return buf

    shards = {}
    for r in json.loads(verified('shards.json')):
        path = r['path']
        check(valid_record(r) and re.fullmatch(r'shards/(samples|contexts)-\d{5}\.tar', path)
              and path not in shards and type(r['members']) is int and r['members'] > 0,
              f'invalid or repeated shard {path}')
        shards[path] = r
    check(FIRST in shards, 'missing first sample shard')
    members, fields = Counter(), {}

    def records(kind):
        rows, cols = {}, set()
        for line in verified(kind + '.jsonl').splitlines():
            row = json.loads(line)
            cols.update(row)
            rid, task, shard = row[kind[:-1] + '_id'], row['task_id'], row['shard']
            check(type(rid) is int and 0 <= rid < doc[kind] and rid not in rows
                  and type(task) is int and task >= 0 and valid_record(row)
                  and row['path'] == f'{kind}/{rid:05d}.npz'
                  and shard in shards and shard.startswith('shards/' + kind + '-'),
                  f'invalid or duplicate {kind} id {rid}')
            rows[rid] = row
            members[shard] += 1
        fields[kind] = sorted(cols)
        check(len(rows) == doc[kind], f'{kind} count mismatch')
        return rows

    contexts, samples = records('contexts'), records('samples')
    check(members == Counter({s: r['members'] for s, r in shards.items()}),
          'index vs manifest shard member counts')
    for c in contexts.values():
        check(type(c['parent_id']) is int and c['parent_id'] >= 0 and
              type(c['state_length']) is int and c['state_length'] > 0, c['path'])
    for r in samples.values():
        cid = r['context_id']
        check(type(cid) is int and cid in contexts and contexts[cid]['task_id'] == r['task_id']
              and isinstance(r['perturbation'], str) and r['perturbation'].strip(), r['path'])
    return doc, hashes, fields, shards, contexts, samples


def assign(contexts, samples, seed):
    """Group globally by parent, joining parents with identical context NPZ hashes."""
    links, owner, size = {}, {}, Counter(r['context_id'] for r in samples.values())

    def root(p):
        while links[p] != p:
            links[p] = links[links[p]]
            p = links[p]
        return p

    for c in contexts.values():
        p = c['parent_id']
        links[p] = p
    for c in contexts.values():
        p = c['parent_id']
        a, b = root(p), root(owner.setdefault(c['sha256'], p))
        links[max(a, b)] = min(a, b)
    # Balance parent counts and sample counts within each task. A connected
    # component is indivisible even if its parents span more than one task.
    counts = defaultdict(Counter)
    seen = set()
    for cid, c in contexts.items():
        t, p = c['task_id'], c['parent_id']
        v = counts[root(p)]
        if (t, p) not in seen:
            v[t, 'parents'] += 1
            seen.add((t, p))
        v[t, 'samples'] += size[cid]
    totals = Counter()
    for v in counts.values():
        totals.update(v)
    current = {k: Counter() for k in RATIOS}
    where = {}
    for group in sorted(counts, key=lambda x: digest(f'{seed}/{x}'.encode())):
        v = counts[group]

        def cost(split):
            # Change in sum of squared normalized deviations from each target.
            return sum(n * (2 * current[split][k] + n) / (RATIOS[split] * totals[k] ** 2)
                       for k, n in sorted(v.items()) if n)

        dest = min(RATIOS, key=cost)
        where[group] = dest
        current[dest].update(v)
    result = {cid: where[root(c['parent_id'])] for cid, c in contexts.items()}
    for field in ('parent_id', 'sha256'):
        seen = {}
        for cid, c in contexts.items():
            check(seen.setdefault(c[field], result[cid]) == result[cid], 'split leakage ' + field)
    return result, len(counts)


def groups(contexts, samples, splits, first=False):
    rows = defaultdict(list)
    for sid, s in sorted(samples.items()):
        if not first or s['shard'] == FIRST:
            rows[s['context_id']].append(dict(sample_id=sid, shard=s['shard'],
                                              perturbation=s['perturbation']))
    return [dict(context_id=i, parent_id=c['parent_id'], task_id=c['task_id'],
                 context_shard=c['shard'], split=splits[i], samples=rows[i])
            for i, c in sorted(contexts.items()) if i in rows]


def pairs(n):
    return n * (n - 1) // 2


def stats(rows):
    sizes = Counter(len(r['samples']) for r in rows)
    summary = dict(parents=len({r['parent_id'] for r in rows}), starts=len(rows),
                   samples=sum(n * m for n, m in sizes.items()),
                   starts_with_pairs=len(rows) - sizes[1],
                   within_start_pairs=sum(pairs(n) * m for n, m in sizes.items()))
    return summary


def describe(rows, shards):
    by_task, by_split = defaultdict(list), defaultdict(list)
    hist, gt_starts, gt_pairs, same = Counter(), 0, 0, 0
    for r in rows:
        by_task[r['task_id']].append(r)
        by_split[r['split']].append(r)
        h = Counter(s['perturbation'] for s in r['samples'])
        hist.update(h)
        same += sum(pairs(n) for n in h.values())
        gt = sum(n for k, n in h.items() if k.lower() in GT_NAMES)
        gt_starts += int(gt > 0)
        gt_pairs += gt * (len(r['samples']) - gt)

    def required(subset):
        paths = sorted({r['context_shard'] for r in subset} |
                       {s['shard'] for r in subset for s in r['samples']})
        return dict(paths=paths, bytes=sum(shards[p]['bytes'] for p in paths))

    totals = stats(rows)
    return dict(**totals, required_shards=required(rows), perturbations=dict(hist),
                different_perturbation_pairs=totals['within_start_pairs'] - same,
                has_gt_perturbation=bool(gt_starts), starts_with_gt=gt_starts,
                gt_vs_other_pairs=gt_pairs,
                by_task={t: stats(v) for t, v in by_task.items()},
                by_split={k: dict(**stats(v), required_shards=required(v),
                                  by_task={t: stats([r for r in v if r['task_id'] == t])
                                           for t in by_task})
                          for k in RATIOS for v in [by_split[k]]})


def build(data, seed, expected_sha=DATASET_SHA256):
    doc, hashes, fields, shards, contexts, samples = read(data, expected_sha)
    splits, components = assign(contexts, samples, seed)
    all_rows = groups(contexts, samples, splits)
    first = groups(contexts, samples, splits, first=True)
    label_fields = {k: [x for x in cols if re.search('success|reward|outcome|return|terminal', x, re.I)]
                    for k, cols in fields.items()}
    summary = dict(source_split=doc.get('split'), sha256=hashes, manifest_pinned=bool(expected_sha),
                   index_fields=fields, verified_indices=True, verified_payloads=False,
                   outcome_fields=label_fields, has_success_field=any(
                       'success' in x.lower() for cols in fields.values() for x in cols),
                   declared_parent_trajectories=doc.get('parent_trajectories'),
                   unique_parent_ids=len({c['parent_id'] for c in contexts.values()}),
                   unique_context_sha256=len({c['sha256'] for c in contexts.values()}),
                   unused_contexts=len(contexts) - len(all_rows), parent_components=components,
                   seed=seed, target_ratios=RATIOS, parent_overlap=0, context_id_overlap=0,
                   context_sha256_overlap=0, split_method='SHA256(seed/parent component minimum ID) order. '
                   'Greedy task-stratified balancing of parent and sample counts. Parent IDs are global. '
                   'Identical declared context NPZ digests link parents across IDs.',
                   interpretation='Unordered sample pairs within context_id, not independent trials or '
                   'necessarily distinct actions. GT denotes only a named perturbation, not success. '
                   'Only index columns were inspected. First shard uses the full split and counts only '
                   'pairs within that shard. Required bytes are whole tar sizes, not download status.',
                   gt_names=sorted(GT_NAMES), full=describe(all_rows, shards),
                   first_sample_shard=FIRST, first_shard=describe(first, shards))
    return all_rows, first, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--seed', type=int, default=652032)
    args = parser.parse_args()
    rows, first, report = build(args.data, args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    report['output_sha256'] = {}
    for name, subset in [('groups.jsonl', rows), ('first_shard.jsonl', first)]:
        buf = ''.join(json.dumps(r, separators=(',', ':')) + '\n' for r in subset).encode()
        (OUT / name).write_bytes(buf)
        report['output_sha256'][name] = digest(buf)
    (OUT / 'summary.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps(dict(out=str(OUT), full=stats(rows), first=stats(first),
                          splits={k: stats([r for r in rows if r['split'] == k]) for k in RATIOS},
                          categories=report['full']['perturbations'], success=report['has_success_field'])))


if __name__ == '__main__':
    main()
