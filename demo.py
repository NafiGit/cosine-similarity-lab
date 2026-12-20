"""Cosine similarity lab with hand-made toy word embeddings.

Everything is deterministic: no random numbers are used.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

# Dimensions: [royalty, male, food, animal]
# "male" runs from +1 (male) to -1 (female), with 0 for no gender.
EMBEDDINGS = {
    "king": np.array([0.95, 0.90, 0.05, 0.02]),
    "queen": np.array([0.95, -0.90, 0.05, 0.02]),
    "man": np.array([0.05, 0.90, 0.05, 0.10]),
    "woman": np.array([0.05, -0.90, 0.05, 0.10]),
    "prince": np.array([0.70, 0.85, 0.05, 0.05]),
    "princess": np.array([0.70, -0.85, 0.05, 0.05]),
    "apple": np.array([0.02, 0.00, 0.95, 0.05]),
    "banana": np.array([0.01, 0.05, 0.90, 0.10]),
    "dog": np.array([0.02, 0.20, 0.10, 0.95]),
    "cat": np.array([0.05, -0.20, 0.10, 0.90]),
}

BACKGROUND = "#111111"
GOLD = "#d4af37"
LIGHT_GOLD = "#e8c15a"
TEXT = "#eeeeee"


def cosine_similarity(a, b):
    """Return the cosine of the angle between vectors a and b."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def euclidean_distance(a, b):
    """Return the straight line distance between vectors a and b."""
    return float(np.linalg.norm(a - b))


def rank_by_similarity(vector, exclude=()):
    """Return (word, score) pairs sorted by cosine similarity, highest first."""
    scores = [
        (word, cosine_similarity(vector, other))
        for word, other in EMBEDDINGS.items()
        if word not in exclude
    ]
    return sorted(scores, key=lambda pair: (-pair[1], pair[0]))


def header(title):
    print()
    print("=" * 60)
    print(title)
    print("=" * 60)


def show_embeddings():
    header("1. TOY EMBEDDINGS")
    print(f"{'word':<10}{'royalty':>9}{'male':>9}{'food':>9}{'animal':>9}")
    print("-" * 46)
    for word, vector in EMBEDDINGS.items():
        print(f"{word:<10}" + "".join(f"{value:>9.2f}" for value in vector))


def show_rankings(queries):
    header("2. COSINE SIMILARITY RANKINGS")
    for query in queries:
        print()
        print(f"Query word: {query}")
        print(f"{'rank':<6}{'word':<10}{'cosine':>8}")
        print("-" * 24)
        ranked = rank_by_similarity(EMBEDDINGS[query], exclude=(query,))
        for rank, (word, score) in enumerate(ranked, start=1):
            print(f"{rank:<6}{word:<10}{score:>8.3f}")


def show_analogies(analogies):
    header("3. ANALOGY ARITHMETIC")
    for start, minus, plus in analogies:
        result = EMBEDDINGS[start] - EMBEDDINGS[minus] + EMBEDDINGS[plus]
        word, score = rank_by_similarity(result, exclude=(start, minus, plus))[0]
        print(f"{start} - {minus} + {plus} -> {word} (cosine = {score:.3f})")


def show_magnitude_invariance(word, factor):
    header("4. MAGNITUDE INVARIANCE: COSINE VS EUCLIDEAN")
    original = EMBEDDINGS[word]
    scaled = factor * original
    print(f"Compare '{word}' with the same vector scaled by {factor}")
    print(f"Cosine similarity  : {cosine_similarity(original, scaled):.3f}")
    print(f"Euclidean distance : {euclidean_distance(original, scaled):.3f}")
    print("Direction is unchanged, so cosine stays at its maximum,")
    print("while Euclidean distance grows with the length of the vector.")


def save_chart(query, path):
    ranked = rank_by_similarity(EMBEDDINGS[query], exclude=(query,))
    words = [word for word, _ in ranked]
    scores = [score for _, score in ranked]

    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    fig.patch.set_facecolor(BACKGROUND)
    ax.set_facecolor(BACKGROUND)

    colors = [LIGHT_GOLD if i == 0 else GOLD for i in range(len(words))]
    bars = ax.barh(words, scores, color=colors, height=0.7)
    ax.invert_yaxis()  # highest similarity at the top

    ax.bar_label(bars, fmt="%.3f", padding=5, color=TEXT, fontsize=11)
    ax.axvline(0, color="#777777", linewidth=1)
    # Leave room for value labels on both sides of zero.
    left = min(0.0, min(scores))
    ax.set_xlim(left - 0.24 if left < 0 else 0.0, max(scores) + 0.12)

    ax.set_title(f'Cosine similarity to "{query}"', color=TEXT, fontsize=16, pad=14)
    ax.set_xlabel("cosine similarity", color=TEXT, fontsize=12)
    ax.tick_params(colors=TEXT, labelsize=12)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#777777")

    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=BACKGROUND)
    plt.close(fig)


def main():
    print("LAB REPORT: COSINE SIMILARITY ON TOY WORD EMBEDDINGS")
    show_embeddings()
    show_rankings(["king", "apple"])
    show_analogies([("king", "man", "woman"), ("prince", "man", "woman")])
    show_magnitude_invariance("king", 10)
    header("5. CHART")
    save_chart("king", "results.png")
    print("Saved bar chart to results.png")


if __name__ == "__main__":
    main()
