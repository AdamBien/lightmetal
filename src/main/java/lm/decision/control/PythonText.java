package lm.decision.control;

// Python's notion of whitespace, which the reference strips and collapses with: Unicode
// separators (Zs, Zl, Zp) plus the ASCII controls Python's str.isspace() accepts — a
// non-breaking space counts, a zero-width space or a byte-order mark does not.
public final class PythonText {

    private PythonText() {
    }

    public static boolean isSpace(int c) {
        return switch (c) {
            case '\t', '\n', 0x0B, '\f', '\r', 0x1C, 0x1D, 0x1E, 0x1F, 0x85 -> true;
            default -> {
                var type = Character.getType(c);
                yield type == Character.SPACE_SEPARATOR || type == Character.LINE_SEPARATOR
                        || type == Character.PARAGRAPH_SEPARATOR;
            }
        };
    }

    // str.strip()
    public static String strip(String s) {
        if (s == null) return "";
        var start = 0;
        var end = s.length();
        while (start < end && isSpace(s.codePointAt(start))) start += Character.charCount(s.codePointAt(start));
        while (end > start && isSpace(s.codePointBefore(end))) end -= Character.charCount(s.codePointBefore(end));
        return s.substring(start, end);
    }

    // " ".join(s.split()): runs of whitespace become one space, none at the edges
    public static String collapse(String s) {
        if (s == null) return "";
        var out = new StringBuilder();
        s.codePoints().forEach(c -> {
            if (isSpace(c)) {
                out.append(' ');
            } else {
                out.appendCodePoint(c);
            }
        });
        var parts = new java.util.ArrayList<String>();
        for (var part : out.toString().split(" ")) if (!part.isEmpty()) parts.add(part);
        return String.join(" ", parts);
    }
}
