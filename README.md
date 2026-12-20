# cosine-similarity-lab

A small, runnable lab for word embeddings and cosine similarity. Ten toy words get hand-made 4-dimensional vectors (roughly royalty, male, food, animal), and the script ranks them by cosine similarity, runs analogy arithmetic, and shows why cosine ignores vector length while Euclidean distance does not.

Companion demo for the BlogLLM article: https://blogllm.com/p/word-embeddings-cosine-similarity

## Run it

```bash
pip install numpy matplotlib
python3 demo.py
```

It prints the tables below and saves a chart to `results.png`.

![Cosine similarity to "king", bar chart](results.png)

## Real output

Captured from an actual run of `python3 demo.py`:

```text
LAB REPORT: COSINE SIMILARITY ON TOY WORD EMBEDDINGS

============================================================
1. TOY EMBEDDINGS
============================================================
word        royalty     male     food   animal
----------------------------------------------
king           0.95     0.90     0.05     0.02
queen          0.95    -0.90     0.05     0.02
man            0.05     0.90     0.05     0.10
woman          0.05    -0.90     0.05     0.10
prince         0.70     0.85     0.05     0.05
princess       0.70    -0.85     0.05     0.05
apple          0.02     0.00     0.95     0.05
banana         0.01     0.05     0.90     0.10
dog            0.02     0.20     0.10     0.95
cat            0.05    -0.20     0.10     0.90

============================================================
2. COSINE SIMILARITY RANKINGS
============================================================

Query word: king
rank  word        cosine
------------------------
1     prince       0.992
2     man          0.725
3     dog          0.174
4     banana       0.085
5     queen        0.056
6     apple        0.054
7     princess    -0.067
8     cat         -0.090
9     woman       -0.637

Query word: apple
rank  word        cosine
------------------------
1     banana       0.997
2     cat          0.160
3     dog          0.154
4     man          0.062
5     woman        0.062
6     prince       0.061
7     princess     0.061
8     king         0.054
9     queen        0.054

============================================================
3. ANALOGY ARITHMETIC
============================================================
king - man + woman -> queen (cosine = 1.000)
prince - man + woman -> princess (cosine = 0.999)

============================================================
4. MAGNITUDE INVARIANCE: COSINE VS EUCLIDEAN
============================================================
Compare 'king' with the same vector scaled by 10
Cosine similarity  : 1.000
Euclidean distance : 11.788
Direction is unchanged, so cosine stays at its maximum,
while Euclidean distance grows with the length of the vector.

============================================================
5. CHART
============================================================
Saved bar chart to results.png
```

## What to notice

- `prince` is nearest to `king` (0.992) because both vectors point in almost the same direction.
- `queen` scores only 0.056 against `king`. That looks wrong until you see the toy design: the male dimension is signed, so king is +0.90 and queen is -0.90 on it, and that one flipped dimension cancels most of the shared royalty signal. Real trained embeddings do not come with labelled dimensions, which is exactly why a single cosine number needs context.
- Analogy arithmetic works cleanly here: king - man + woman lands on queen with cosine 1.000, and prince - man + woman lands on princess at 0.999. It works because the vectors were built to make it work.
- Scaling the king vector by 10 leaves cosine at 1.000 but pushes Euclidean distance to 11.788. Cosine compares direction only.

## Limits

- These are toy vectors written by hand, not trained embeddings. Nothing here was learned from text.
- Real embeddings have hundreds or thousands of unlabelled dimensions, and analogy results on them are noisy and reflect biases in the training text.
- Cosine similarity is a ranking tool, not an absolute score. A value that means "close" in one model can mean something else in another.

## Sources

- Mikolov et al. (2013), "Efficient Estimation of Word Representations in Vector Space": https://arxiv.org/abs/1301.3781
