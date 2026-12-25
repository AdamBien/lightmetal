package lm.decision.control;

import module java.base;

// Gemma 4's tokenizer, read from the GGUF: byte-fallback BPE over the text with spaces written
// as ▁. A control token spelled out in the text is not recognised, so it stays text.
record BpeTokenizer(List<String> tokens, Map<String, Integer> ids, Map<Long, Merge> merges) {

    static final char SPACE = ' ';
    static final char ENCODED_SPACE = '▁';

    record Merge(int rank, int id) {
    }

    record Candidate(int rank, int left, int right, int leftId, int rightId, int id) implements Comparable<Candidate> {
        @Override
        public int compareTo(Candidate other) {
            return rank != other.rank ? Integer.compare(rank, other.rank) : Integer.compare(left, other.left);
        }
    }

    static BpeTokenizer of(Object[] vocabulary, Object[] rankedMerges) {
        var tokens = Stream.of(vocabulary).map(String.class::cast).toList();
        var ids = HashMap.<String, Integer>newHashMap(tokens.size());
        for (var id = 0; id < tokens.size(); id++) ids.put(tokens.get(id), id);
        var merges = HashMap.<Long, Merge>newHashMap(rankedMerges.length);
        for (var rank = 0; rank < rankedMerges.length; rank++) {
            var pair = (String) rankedMerges[rank];
            var separator = pair.indexOf(SPACE, 1);
            var left = ids.get(pair.substring(0, separator));
            var right = ids.get(pair.substring(separator + 1));
            var merged = ids.get(pair.substring(0, separator) + pair.substring(separator + 1));
            if (left != null && right != null && merged != null) {
                merges.putIfAbsent(key(left, right), new Merge(rank, merged));
            }
        }
        return new BpeTokenizer(tokens, ids, merges);
    }

    String piece(int token) {
        return tokens.get(token).replace(ENCODED_SPACE, SPACE);
    }

    int[] tokenize(String text) {
        var symbols = symbols(text.replace(SPACE, ENCODED_SPACE));
        var count = symbols.length;
        // a doubly linked list over the symbols; a merge keeps the left one and drops the right
        var next = IntStream.rangeClosed(1, count).toArray();
        var previous = IntStream.range(-1, count - 1).toArray();
        var candidates = new PriorityQueue<Candidate>();
        for (var i = 0; i + 1 < count; i++) offer(candidates, symbols, i, i + 1);
        while (!candidates.isEmpty()) {
            var best = candidates.poll();
            var outdated = symbols[best.left()] != best.leftId() || symbols[best.right()] != best.rightId()
                    || next[best.left()] != best.right();
            if (outdated) continue;
            symbols[best.left()] = best.id();
            symbols[best.right()] = -1;
            next[best.left()] = next[best.right()];
            if (next[best.left()] < count) {
                previous[next[best.left()]] = best.left();
                offer(candidates, symbols, best.left(), next[best.left()]);
            }
            if (previous[best.left()] >= 0) offer(candidates, symbols, previous[best.left()], best.left());
        }
        return IntStream.of(symbols).filter(id -> id >= 0).toArray();
    }

    void offer(PriorityQueue<Candidate> candidates, int[] symbols, int left, int right) {
        var merge = merges.get(key(symbols[left], symbols[right]));
        if (merge == null) return;
        candidates.add(new Candidate(merge.rank(), left, right, symbols[left], symbols[right], merge.id()));
    }

    // one token per character, or one per UTF-8 byte where the vocabulary lacks the character
    int[] symbols(String text) {
        return text.codePoints().mapToObj(Character::toString).flatMapToInt(this::symbol).toArray();
    }

    IntStream symbol(String character) {
        var id = ids.get(character);
        if (id != null) return IntStream.of(id);
        var bytes = character.getBytes(StandardCharsets.UTF_8);
        return IntStream.range(0, bytes.length).map(i -> ids.get("<0x%02X>".formatted(bytes[i])));
    }

    static long key(int left, int right) {
        return (long) left << 32 | right;
    }
}
