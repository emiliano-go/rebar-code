"""Build a shallow-arithmetic curriculum, with depth held out rather than mixed.

The branch's `expr-cot-train` mixes depths 2-5, and one pass over it is enough:
held-out depth-5 cross-entropy bottoms at step 250 and then climbs to 1.196 while
train loss falls to 0.28. The weights fit the file, not the arithmetic, and a
mixed curriculum is what invites that -- deep chains it cannot learn share the
same stream as shallow ones it can.

So this asks the smaller question. Depth 2 and 3 problems are written to the
training corpus, where recall is the expected outcome and the honest claim is
only that the model can reproduce them. Depth 4 and 5 go to a corpus training
never reads, so whatever comes back from them is composition rather than
contamination. The two are scored apart.

The grammar comes from `codegen/reason_eval.py` so corpus, test set and scorer
cannot drift from one another.

Run: python training/codegen_reason_corpus.py
"""
import argparse
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir, "codegen"))
sys.path.insert(0, os.path.join(HERE, os.pardir, "model"))
from reason_eval import sample_task  # noqa: E402
from core import PlainWriter  # noqa: E402


def doc_text(task):
    body = "\n".join("S %s%s%s=%s" % (a, op, b, c)
                     for a, op, b, c in task["steps"])
    return ("E %s\n%s\nANS %d\n" % (task["expr"], body, task["value"])).encode()


def write(root, tasks):
    """One corpus: every task as a document, BOS and EOT written by the writer."""
    writer = PlainWriter(root)
    for task in tasks:
        writer.add_doc(doc_text(task))
    return writer.close()["n_positions"]


def build(count, depths, seed):
    rng = random.Random(seed)
    return [sample_task(rng, depths[i % len(depths)]) for i in range(count)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/data/ornith-byte/plain")
    ap.add_argument("--train", type=int, default=200000)
    ap.add_argument("--val", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    plan = [
        ("expr-shallow", a.train, (2, 3), a.seed),
        ("expr-shallow-val", a.val, (2, 3), a.seed + 1),
        ("expr-deep-val", a.val, (4, 5), a.seed + 2),
    ]
    for name, count, depths, seed in plan:
        root = os.path.join(a.root, name)
        positions = write(root, build(count, depths, seed))
        print("%-17s depths %s docs %6d positions %8d -> %s"
              % (name, depths, count, positions, root))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
