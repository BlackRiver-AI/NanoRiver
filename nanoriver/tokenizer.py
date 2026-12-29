from collections import Counter


def get_stats(tokens):
    pairs = zip(tokens, tokens[1:])
    return Counter(pairs)


def merge(tokens, pair, new_id):
    result = []
    i = 0

    while i < len(tokens):
        if (
            i < len(tokens) - 1
            and (tokens[i], tokens[i + 1]) == pair
        ):
            result.append(new_id)
            i += 2
        else:
            result.append(tokens[i])
            i += 1

    return result


class NanoTokenizer:
    def __init__(self):
        self.merges = {}
        self.vocab = {
            i: bytes([i])
            for i in range(256)
        }

    def train(self, text, vocab_size):
        assert vocab_size >= 256

        tokens = list(text.encode("utf-8"))

        for new_id in range(256, vocab_size):
            stats = get_stats(tokens)

            if not stats:
                break

            pair = stats.most_common(1)[0][0]

            tokens = merge(tokens, pair, new_id)
            self.merges[pair] = new_id

            self.vocab[new_id] = (
                self.vocab[pair[0]]
                + self.vocab[pair[1]]
            )

            print(
                f"{pair} -> {new_id} "
                f"{self.vocab[new_id]!r}"
            )

    def encode(self, text):
        tokens = list(text.encode("utf-8"))

        while len(tokens) >= 2:
            stats = get_stats(tokens)

            pair = min(
                stats,
                key=lambda p: self.merges.get(
                    p, float("inf")
                )
            )

            if pair not in self.merges:
                break

            tokens = merge(
                tokens,
                pair,
                self.merges[pair]
            )

        return tokens

    def decode(self, tokens):
        data = b"".join(
            self.vocab[token]
            for token in tokens
        )

        return data.decode("utf-8", errors="replace")
