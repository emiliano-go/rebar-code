"""copyfix2 correctness battery (CPU, synthetic). PASS/FAIL gates."""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import core  # noqa: E402,F401  - the seam resolves the base and its paths
from obindex import ByteIndexV2, key_hashes, ctx_hashes, P, B  # noqa: E402

FAILS = []


def gate(name, ok, detail=""):
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, detail))
    if not ok:
        FAILS.append(name)


def py_hash(bs):
    return sum(int(b) * pow(B, len(bs) - 1 - i, P) for i, b in enumerate(bs)) % P


def test_key_hashes():
    seq = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17, 99, 98]])
    h = key_hashes(seq, 8)
    gate("k8 early sentinel", bool((h[0, :7] == -1).all()) and int(h[0, 7]) != -1)
    # position 7 covers bytes 0..7
    ok7 = int(h[0, 7]) == py_hash([10, 11, 12, 13, 14, 15, 16, 17])
    gate("k8 hash value p7", ok7, "got %d want %d" % (int(h[0, 7]), py_hash([10, 11, 12, 13, 14, 15, 16, 17])))
    ok8 = int(h[0, 8]) == py_hash([11, 12, 13, 14, 15, 16, 17, 99])
    gate("k8 hash value p8", ok8)
    h16 = key_hashes(seq, 16)
    gate("k16 all sentinel (short seq)", bool((h16 == -1).all()))


def test_context_selection():
    """Same key, two pre-contexts, two different continuations."""
    ix = ByteIndexV2(table_bits=8, k=4, cands=4, ctx=4, device="cpu")
    key = torch.tensor([111111])
    # context A: looks like the app style; context B: framework style
    ctxA = torch.tensor([1, 2, 3, 4])
    ctxB = torch.tensor([9, 9, 9, 9])
    ix.store_bulk(torch.tensor([key[0], key[0]]),
                  torch.tensor([65, 66]),
                  torch.stack([ctxA, ctxB]))
    nbA, hitA, simA = ix.retrieve(torch.tensor([key[0]]), ctxA.unsqueeze(0))
    nbB, hitB, simB = ix.retrieve(torch.tensor([key[0]]), ctxB.unsqueeze(0))
    gate("ctx A selects 65", bool(hitA[0]) and int(nbA[0]) == 65,
         "nb=%d sim=%d" % (int(nbA[0]), int(simA[0])))
    gate("ctx B selects 66", bool(hitB[0]) and int(nbB[0]) == 66,
         "nb=%d sim=%d" % (int(nbB[0]), int(simB[0])))
    # an unseen context: still hits (some candidate) with its best sim
    nbC, hitC, simC = ix.retrieve(torch.tensor([key[0]]), torch.tensor([[1, 2, 3, 5]]))
    gate("unseen ctx still hits", bool(hitC[0]) and int(simC[0]) == 3)


def test_short_context():
    """A prompt shorter than k + ctx still retrieves: the tail is compared.

    gen_span hands a live context that is as short as the prompt when the
    prompt is short, and retrieve used to require exactly ctx columns.
    """
    ix = ByteIndexV2(table_bits=8, k=4, cands=4, ctx=4, device="cpu")
    key = torch.tensor([222222])
    ix.store_bulk(key, torch.tensor([65]), torch.tensor([[1, 2, 3, 4]]))
    nb, hit, sim = ix.retrieve(key, torch.tensor([[3, 4]]))
    gate("short context still hits", bool(hit[0]) and int(nb[0]) == 65,
         "hit=%s nb=%d" % (bool(hit[0]), int(nb[0])))
    gate("short context compares the stored tail", int(sim[0]) == 2,
         "sim=%d" % int(sim[0]))


def test_dedup_latest_wins():
    """Same (key, next byte) seen twice: one candidate, latest context."""
    ix = ByteIndexV2(table_bits=8, k=4, cands=4, ctx=4, device="cpu")
    key = torch.tensor([222222])
    ctxA = torch.tensor([[5, 5, 5, 5]])
    ctxB = torch.tensor([[6, 6, 6, 6]])
    ix.store_bulk(torch.tensor([key[0], key[0]]), torch.tensor([70, 70]),
                  torch.cat([ctxA, ctxB]))
    nb, hit, sim = ix.retrieve(torch.tensor([key[0]]), ctxB)
    gate("dedup latest ctx wins", bool(hit[0]) and int(nb[0]) == 70
         and int(sim[0]) == 4, "sim=%d" % int(sim[0]))
    gate("occupancy 1 after dedup", ix.occupancy() == 1)


def test_eviction_last_c():
    ix = ByteIndexV2(table_bits=0, k=4, cands=2, ctx=2, device="cpu")
    keys = torch.arange(500, 506)
    ctxs = torch.stack([torch.tensor([i, i]) for i in range(6)])
    ix.store_bulk(keys, torch.arange(80, 86), ctxs)
    gate("eviction keeps 2", ix.occupancy() == 2)
    # last two keys (504, 505) must survive with their bytes (84, 85)
    nb4, hit4, _ = ix.retrieve(torch.tensor([504]), torch.tensor([[4, 4]]))
    nb5, hit5, _ = ix.retrieve(torch.tensor([505]), torch.tensor([[5, 5]]))
    nb0, hit0, _ = ix.retrieve(torch.tensor([500]), torch.tensor([[0, 0]]))
    gate("evicted key gone / last keys kept",
         (not bool(hit0[0])) and int(nb4[0]) == 84 and int(nb5[0]) == 85,
         "hit0=%s nb4=%d nb5=%d" % (bool(hit0[0]), int(nb4[0]), int(nb5[0])))


def test_no_false_positive():
    ix = ByteIndexV2(table_bits=8, k=4, cands=4, ctx=4, device="cpu")
    ix.store_bulk(torch.tensor([111111]), torch.tensor([65]), torch.tensor([[1, 2, 3, 4]]))
    nb, hit, _ = ix.retrieve(torch.tensor([111112]), torch.tensor([[1, 2, 3, 4]]))
    gate("fingerprint mismatch is a miss", not bool(hit[0]))


def test_store_one():
    ix = ByteIndexV2(table_bits=8, k=4, cands=4, ctx=4, device="cpu")
    ix.store_one(333333, 90, torch.tensor([7, 7, 7, 7]))
    ix.store_one(333333, 90, torch.tensor([7, 8, 7, 7]))   # refresh ctx
    ix.store_one(333333, 92, torch.tensor([8, 8, 8, 8]))   # new next byte
    nb, hit, sim = ix.retrieve(torch.tensor([333333]), torch.tensor([[7, 8, 7, 7]]))
    gate("store_one refresh", bool(hit[0]) and int(nb[0]) == 90)
    nb2, _, _ = ix.retrieve(torch.tensor([333333]), torch.tensor([[8, 8, 8, 8]]))
    gate("store_one second nb", int(nb2[0]) == 92)
    gate("store_one occupancy 2", ix.occupancy() == 2)


def test_prefill_repeat_pattern():
    """A repetitive stream: the pattern's key must be retrievable with the
    right context from the stored window."""
    class M:
        tile = 16
    ix = ByteIndexV2(table_bits=10, k=4, cands=4, ctx=4, device="cpu")
    # windows of 64 bytes: pattern 'ABCD' repeated, then a second style
    # 'XXXX' followed by different bytes
    pat = [65, 66, 67, 68]
    w1 = torch.tensor([pat * 16])                       # ABCD*64
    w2 = torch.tensor([[88, 88, 88, 88] * 16])           # XXXX*64
    import obindex
    # fake dataset
    class DS:
        def __init__(self, items):
            self.items = items
            self.n = len(items)
        def __len__(self):
            return self.n
        def __getitem__(self, i):
            return (self.items[i], 0, 0)
    ds = DS([w1[0], w2[0]])
    # prefill_v2 reads the corpus through textshards when the base ships it,
    # and through the branch's plainshards reader when it does not. Patch
    # whichever one this checkout would use, so the test runs in both.
    try:
        import textshards as reader
    except ImportError:
        import plainshards as reader
    orig = reader.PlainDataset
    reader.PlainDataset = lambda d, seq_len: ds
    n = obindex.prefill_v2(M(), ix, "fake", batch=8)
    reader.PlainDataset = orig
    gate("prefill stored rows", ix.occupancy() > 0, "occ=%d" % ix.occupancy())
    # query 'ABCD' with ABCD-style context -> next 'A'; with other ctx, still hit
    nb, hit, sim = ix.retrieve(torch.tensor([py_hash([65, 66, 67, 68])]),
                               torch.tensor([[67, 68, 65, 66]]))
    gate("prefill repeat next byte", bool(hit[0]) and int(nb[0]) == 65,
         "hit=%s nb=%d" % (bool(hit[0]), int(nb[0])))
    nb2, hit2, _ = ix.retrieve(torch.tensor([py_hash([88, 88, 88, 88])]),
                               torch.tensor([[88, 88, 88, 88]]))
    gate("prefill second style", bool(hit2[0]) and int(nb2[0]) == 88)


if __name__ == "__main__":
    test_key_hashes()
    test_context_selection()
    test_short_context()
    test_dedup_latest_wins()
    test_eviction_last_c()
    test_no_false_positive()
    test_store_one()
    test_prefill_repeat_pattern()
    print("FAILS: %d" % len(FAILS))
    sys.exit(1 if FAILS else 0)
