"""Measure arithmetic reasoning: the answer, the work, and the honesty of both.

The branch already carries a worked-solution corpus, `expr-cot-train`, where a
document is

    E ((1+5)*(8*5))
    S 1+5=6
    S 8*5=40
    S 6*40=240
    ANS 240

Every line is independently checkable with Python arithmetic, so a model can be
scored on the work as well as the answer. A right answer with wrong intermediate
steps (luck) and a wrong answer with right steps (a calculation slip) are
different failures, and this counts them separately instead of collapsing both
into accuracy.

Tasks are generated here rather than read from the corpus: the corpus is what
training sees, and a test drawn from the same generator is the only way to know
whether the model learned the arithmetic or the file. Depths 2-5 bracket what
the corpus holds and what is hard, and Python computes the answer, so the oracle
cannot agree with a wrong model.

Run: python codegen/reason_eval.py --ckpt <path> [--depths 2,3,4,5]
     python codegen/reason_eval.py --ckpt <path> --depths 4 --samples 6 --select all
     python codegen/reason_eval.py --self-test
"""
import argparse
import json
import os
import random
import re
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir, "model"))
from core import decode, load_model  # noqa: E402

BOS = 257          # document boundary the corpus writes before each problem
EOT = 256          # and after the answer
OPS = ("+", "-", "*")
ANS_RE = re.compile(r"^ANS\s+(-?\d+)\s*$", re.M)
STEP_RE = re.compile(r"^S\s*(-?\d+)\s*([-+*])\s*(-?\d+)\s*=\s*(-?\d+)\s*$",
                     re.M)


def apply_op(a, op, b):
    return a + b if op == "+" else (a - b if op == "-" else a * b)


def _gen(rng, depth):
    """Returns (value, text, reductions), text and reductions from one tree.

    Reductions follow the corpus's post-order: left subtree, right subtree,
    then the node that combines them. The value comes from the same recursion
    so a tie between text and arithmetic is impossible.
    """
    if depth <= 1:
        v = rng.randint(1, 9)
        return v, str(v), []
    lv, lt, ls = _gen(rng, depth - 1)
    rv, rt, rs = _gen(rng, depth - 1)
    op = rng.choice(OPS)
    value = apply_op(lv, op, rv)
    # Operands are the values already reached, as the corpus writes them: a
    # reduction is `S 6*40=240`, never `S (1+5)*(8*5)=240`.
    return (value, "(%s%s%s)" % (lt, op, rt),
            ls + rs + [(str(lv), op, str(rv), value)])


def sample_task(rng, depth):
    value, text, steps = _gen(rng, depth)
    return {"expr": text, "value": value, "steps": steps}


def render_answers(task):
    """The perfect answer: what the scorer must accept without complaint."""
    body = "\n".join("S %s%s%s=%s" % (a, op, b, c)
                     for a, op, b, c in task["steps"])
    return "E %s\n%s\nANS %d\n" % (task["expr"], body, task["value"])


def score(text, task):
    """What the model got right: format, answer, work.

    The answer is the first ANS line: a model that fails to stop writes a second
    problem afterwards, and its answer to the first is the one that counts. Steps
    are every S line that parses. A line that does not parse is not a step, so a
    model cannot earn work credit by printing shapes it never computed.
    """
    clean = text.split("\x00")[0]
    answers = ANS_RE.findall(clean)
    got = int(answers[0]) if answers else None
    parsed = STEP_RE.findall(clean)
    steps = [apply_op(int(a), op, int(b)) == int(c)
             for a, op, b, c in parsed]
    printed, ok, want = len(steps), sum(steps), len(task["steps"])
    last = int(parsed[-1][3]) if parsed else None
    return {
        "answer": got,
        "answer_ok": got is not None and got == task["value"],
        "has_ans": got is not None,
        "steps_printed": printed,
        "steps_ok": ok,
        "steps_expected": want,
        # A model that loops prints more reductions than the task holds, so raw
        # counts over-credit it. Precision asks how much of what it wrote was
        # true; recall asks how much of the work it reached. Only the pair means
        # anything, and neither can be pushed up by writing more.
        "step_precision": ok / printed if printed else 0.0,
        "step_recall": min(1.0, ok / want) if want else 0.0,
        "chain_ok": bool(steps) and all(steps) and got == task["value"],
        "steps_correct_all": printed == want and printed > 0 and all(steps),
        # The work checks itself even when it is incomplete: every printed
        # reduction is true and the answer is the last one reached. This is
        # what a verifier can know without the truth.
        "consistent": bool(parsed) and all(steps) and got is not None
                      and got == last,
        "last_step": last,
    }


def select(cands, mode):
    """Pick one sampled candidate for a task, without seeing the truth.

    first     the greedy sample (what the model does by default)
    vote      majority answer (self-consistency)
    verified  prefer a chain that is complete and checked, then one whose
              printed work is internally consistent, then the most complete
              chain. The verifier is arithmetic over the printed lines, so
              it cannot be impressed by volume: a loop has high recall but
              fails the consistency test.
    """
    if not cands:
        return None
    if mode == "first" or len(cands) == 1:
        return cands[0]
    if mode == "vote":
        votes = {}
        for c in cands:
            if c["answer"] is not None:
                votes[c["answer"]] = votes.get(c["answer"], 0) + 1
        if not votes:
            return cands[0]
        ans = max(votes.items(), key=lambda kv: kv[1])[0]
        return next(c for c in cands if c["answer"] == ans)
    return max(cands, key=lambda c: (
        int(bool(c["steps_correct_all"])), int(bool(c["consistent"])),
        c["step_recall"], c["step_precision"], -c["steps_printed"]))


def depth_budget(cap, depth):
    """Bytes to generate for one task at this depth.

    A depth-d chain writes 2^d-1 reductions of about eleven bytes each plus the
    header, so a fixed budget either truncates deep chains or wastes shallow
    ones. It matters because decode recomputes the prefix every step: cost grows
    with the square of the budget, so an over-generous depth-5 budget buys
    nothing and costs minutes.
    """
    return min(cap, 80 + 72 * depth)


def run_model(ckpt, depths, per_depth, gen_bytes, topk, temperature, seed,
              samples=1, select_mode="first"):
    model, _ck = load_model(ckpt)
    model.eval()
    dev = next(model.parameters()).device
    rng = random.Random(seed)
    rows = []
    t0 = time.time()
    modes = (("first", "vote", "verified") if select_mode == "all"
             else (select_mode,))
    # A selector that sees more than the greedy sample needs every sample:
    # stopping at the first right answer would hand it a different, easier
    # candidate set than the one the greedy arm was scored on.
    collect = samples > 1 and any(m != "first" for m in modes)
    for depth in depths:
        budget = depth_budget(gen_bytes, depth)
        for _ in range(per_depth):
            task = sample_task(rng, depth)
            ids = torch.tensor([BOS] + list(("E %s\n" % task["expr"]).encode()),
                               dtype=torch.long, device=dev)
            cands = []
            for k in range(samples):
                gen, hits = decode(model, ids, budget,
                                   topk=0 if k == 0 else topk,
                                   temperature=temperature, stop=EOT)
                text = bytes(b for b in gen if b < 256).decode("utf-8", "replace")
                s = score(text, task)
                s["text"] = text
                s["copy_hits"] = hits
                cands.append(s)
                if not collect and s["answer_ok"]:
                    break
            picked = {m: select(cands, m) for m in modes}
            row = dict(picked["first"])
            row["samples"] = len(cands)
            row["vote_answer"] = select(cands, "vote")["answer"]
            row["vote_ok"] = row["vote_answer"] == task["value"]
            for m in modes:
                row["%s_ok" % m] = picked[m]["answer_ok"]
                row["%s_chain" % m] = picked[m]["chain_ok"]
            row.update({"depth": depth, "expr": task["expr"],
                        "truth": task["value"]})
            rows.append(row)
        done = [r for r in rows if r["depth"] == depth]
        print("  depth %d: answer %d/%d  chain %d/%d  prec %.2f  recall %.2f"
              "  format %d/%d"
              % (depth, sum(r["answer_ok"] for r in done), len(done),
                 sum(r["chain_ok"] for r in done), len(done),
                 sum(r["step_precision"] for r in done) / len(done),
                 sum(r["step_recall"] for r in done) / len(done),
                 sum(r["has_ans"] for r in done), len(done))
              + "".join("  %s %d/%d" % (m, sum(r["%s_ok" % m] for r in done),
                                        len(done))
                        for m in modes if m != "first"))
        sys.stdout.flush()
    return {
        "ckpt": ckpt,
        "tasks": len(rows),
        "seconds": round(time.time() - t0, 1),
        "samples": samples,
        "select": select_mode,
        "modes": {m: {
            "answer_ok": sum(r["%s_ok" % m] for r in rows),
            "chain_ok": sum(r["%s_chain" % m] for r in rows),
        } for m in modes},
        "answer_ok": sum(r["answer_ok"] for r in rows),
        "chain_ok": sum(r["chain_ok"] for r in rows),
        "vote_ok": sum(r["vote_ok"] for r in rows),
        "format_ok": sum(r["has_ans"] for r in rows),
        "steps_ok": sum(r["steps_ok"] for r in rows),
        "steps_expected": sum(r["steps_expected"] for r in rows),
        "step_precision": sum(r["step_precision"] for r in rows) / len(rows),
        "step_recall": sum(r["step_recall"] for r in rows) / len(rows),
        "by_depth": {str(d): {
            "n": sum(1 for r in rows if r["depth"] == d),
            "answer_ok": sum(r["answer_ok"] for r in rows if r["depth"] == d),
            "chain_ok": sum(r["chain_ok"] for r in rows if r["depth"] == d),
            "format_ok": sum(r["has_ans"] for r in rows if r["depth"] == d),
            "step_precision": (sum(r["step_precision"] for r in rows
                                   if r["depth"] == d)
                               / max(1, sum(1 for r in rows if r["depth"] == d))),
            "step_recall": (sum(r["step_recall"] for r in rows
                                if r["depth"] == d)
                            / max(1, sum(1 for r in rows if r["depth"] == d))),
        } for d in depths},
        "rows": rows,
    }


def self_test():
    """The scorer must accept a perfect answer and refuse every wrong one."""
    rng = random.Random(7)
    ok = 0
    for depth in (2, 3, 4):
        task = sample_task(rng, depth)
        perfect = render_answers(task)
        s = score(perfect, task)
        assert s["answer_ok"] and s["chain_ok"] and s["steps_correct_all"], s
        assert s["steps_printed"] == len(task["steps"]), s
        ok += 1
        off = perfect.replace("ANS %d" % task["value"],
                              "ANS %d" % (task["value"] + 1))
        assert not score(off, task)["answer_ok"], off
        a, op, b, c = task["steps"][0]
        bad = perfect.replace("S %s%s%s=%s" % (a, op, b, c),
                              "S %s%s%s=%s" % (a, op, b, c + 3), 1)
        assert not score(bad, task)["chain_ok"], bad
        assert not score("E %s\n" % task["expr"], task)["has_ans"]
    print("SELF-TEST-OK %d depths; wrong answers, wrong steps and silence "
          "all refused" % ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/runs/codegen_big2.pt")
    ap.add_argument("--depths", default="2,3,4,5")
    ap.add_argument("--per_depth", type=int, default=16)
    ap.add_argument("--bytes", type=int, default=600)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--select",
                    choices=("first", "vote", "verified", "all"),
                    default="first",
                    help="which sampled candidate answers: the greedy first "
                         "one, the majority vote, the arithmetic verifier, "
                         "or all three on the same sample set")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return
    res = run_model(a.ckpt, [int(x) for x in a.depths.split(",")], a.per_depth,
                    a.bytes, a.topk, a.temperature, a.seed, a.samples,
                    select_mode=a.select)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=2))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
