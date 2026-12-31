"""Runs three of the released networks and checks their answers independently. Run with python test_looped.py."""
import os
import random
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import looped  # noqa: E402

NETS = os.path.dirname(HERE)


def read(name):
    with open(os.path.join(NETS, name, "example_input.txt"), encoding="utf-8", newline="") as f:
        return f.read()


def respond(name, *texts, backend="numpy"):
    folder = os.path.join(NETS, name)
    net, tokenize = looped.load(folder), looped.load_tokenizer(folder)
    return [looped.run(net, tokenize, text, backend)[0] for text in texts]


def matrix(text):
    return [[float(x) for x in row.split()] for row in re.findall(r"\[([^\[\]]+)\]", text)]


class TestReleasedNetworks(unittest.TestCase):
    def test_scc(self):
        rng, texts, graphs = random.Random(1), [read("clrs_scc")], []
        for _ in range(8):
            A = [[int(rng.random() < 0.3) for _ in range(5)] for _ in range(5)]
            rows = ", ".join("[" + " ".join(map(str, row)) + "]" for row in A)
            texts.append(re.sub(r"A: \[\[.*?\]\]", f"A: [{rows}]", texts[0]))
        for text, out in zip(texts, respond("clrs_scc", *texts)):
            A = matrix(re.search(r"A: (\[\[.*?\]\])", text)[1])
            n = len(A)
            reach = [[bool(A[i][j]) or i == j for j in range(n)] for i in range(n)]
            for k in range(n):
                for i in range(n):
                    for j in range(n):
                        reach[i][j] = reach[i][j] or (reach[i][k] and reach[k][j])
            ids = re.fullmatch(r"\[([\d ]+)\]\s*", out)[1].split()
            self.assertEqual(len(ids), n)
            for i in range(n):
                for j in range(n):
                    self.assertEqual(ids[i] == ids[j], reach[i][j] and reach[j][i], text)

    def test_mst_prim(self):
        text = read("clrs_mst_prim")
        A, start = matrix(re.search(r"A: (\[\[.*?\]\])", text)[1]), int(re.search(r"s: (\d+)", text)[1])
        parent = [int(x) for x in re.fullmatch(r"\[([\d ]+)\]\s*", respond("clrs_mst_prim", text)[0])[1].split()]
        self.assertEqual(parent[start], start)
        done, best = {start}, 0.0                         # Prim's algorithm gives the least total weight
        while len(done) < len(A):
            w, v = min((A[i][j], j) for i in done for j in range(len(A)) if j not in done and A[i][j])
            done.add(v)
            best += w
        edges = [(v, p) for v, p in enumerate(parent) if v != start]
        self.assertTrue(all(A[v][p] for v, p in edges))
        self.assertAlmostEqual(sum(A[v][p] for v, p in edges), best)
        for v in range(len(A)):                           # every node leads back to the start, so it is a tree
            for _ in A:
                v = parent[v]
            self.assertEqual(v, start)

    def test_numpy32(self):
        for name in ("clrs_scc", "clrs_lcs_length"):
            self.assertEqual(respond(name, read(name), backend="numpy32"), respond(name, read(name)), name)


if __name__ == "__main__":
    unittest.main()
