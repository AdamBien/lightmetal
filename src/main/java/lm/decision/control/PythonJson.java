package lm.decision.control;

import module java.base;

import org.json.JSONArray;
import org.json.JSONObject;

// Structured request content rendered the way the Strands Decider renders it: Python's
// json.dumps(indent=2, ensure_ascii=False) — two-space indentation, ", " never, ": " after a
// key, keys in their own order, non-ASCII kept.
public final class PythonJson {

    private PythonJson() {
    }

    public static String dumps(Object value) {
        var out = new StringBuilder();
        write(value, 0, out);
        return out.toString();
    }

    static void write(Object value, int level, StringBuilder out) {
        switch (value) {
            case null -> out.append("null");
            case JSONObject o when o.isEmpty() -> out.append("{}");
            case JSONObject o -> {
                out.append("{\n");
                var first = true;
                for (var key : o.keySet()) {
                    if (!first) out.append(",\n");
                    first = false;
                    indent(level + 1, out);
                    out.append(quote(key)).append(": ");
                    write(o.opt(key), level + 1, out);
                }
                out.append('\n');
                indent(level, out);
                out.append('}');
            }
            case JSONArray a when a.isEmpty() -> out.append("[]");
            case JSONArray a -> {
                out.append("[\n");
                for (var i = 0; i < a.length(); i++) {
                    if (i > 0) out.append(",\n");
                    indent(level + 1, out);
                    write(a.opt(i), level + 1, out);
                }
                out.append('\n');
                indent(level, out);
                out.append(']');
            }
            case String s -> out.append(quote(s));
            case Boolean b -> out.append(b ? "true" : "false");
            case Number n when JSONObject.NULL.equals(n) -> out.append("null");
            case Number n -> out.append(number(n));
            default -> out.append(JSONObject.NULL.equals(value) ? "null" : quote(String.valueOf(value)));
        }
    }

    static String number(Number n) {
        return switch (n) {
            case Integer _, Long _, Short _, Byte _, BigInteger _ -> n.toString();
            case BigDecimal d -> d.scale() <= 0 && d.toPlainString().length() < 17 ? d.toBigInteger().toString() : pythonFloat(d.doubleValue());
            default -> pythonFloat(n.doubleValue());
        };
    }

    // Python's float repr: the shortest round-trip digits (which Java also produces), laid out
    // in fixed notation for exponents -4..15 and as "1.5e+16" / "1e-05" outside that range.
    static String pythonFloat(double v) {
        if (Double.isNaN(v)) return "NaN";
        if (Double.isInfinite(v)) return v > 0 ? "Infinity" : "-Infinity";
        if (v == 0) return 1 / v < 0 ? "-0.0" : "0.0";
        var java = shortest(Math.abs(v));
        var sign = v < 0 ? "-" : "";
        var mantissa = java;
        var exponent = 0;
        var e = java.indexOf('E');
        if (e >= 0) {
            mantissa = java.substring(0, e);
            exponent = Integer.parseInt(java.substring(e + 1));
        }
        var dot = mantissa.indexOf('.');
        var digits = (mantissa.substring(0, dot) + mantissa.substring(dot + 1)).replaceFirst("^0+", "");
        var pointAfter = dot + exponent - leadingZeros(mantissa.substring(0, dot) + mantissa.substring(dot + 1));
        digits = digits.replaceFirst("0+$", "");
        if (digits.isEmpty()) digits = "0";
        var exp10 = pointAfter - 1;
        if (exp10 >= -4 && exp10 < 16) {
            String fixed;
            if (pointAfter <= 0) {
                fixed = "0." + "0".repeat(-pointAfter) + digits;
            } else if (pointAfter >= digits.length()) {
                fixed = digits + "0".repeat(pointAfter - digits.length()) + ".0";
            } else {
                fixed = digits.substring(0, pointAfter) + "." + digits.substring(pointAfter);
            }
            return sign + fixed;
        }
        var sci = digits.length() == 1 ? digits : digits.charAt(0) + "." + digits.substring(1);
        return sign + sci + "e" + (exp10 < 0 ? "-" : "+") + (Math.abs(exp10) < 10 ? "0" : "") + Math.abs(exp10);
    }

    // Java prints a subnormal with one digit too many (4.9E-324 for 5e-324); the shortest
    // round-trip form is searched for those, everything else is already shortest
    static String shortest(double v) {
        if (v >= Double.MIN_NORMAL) return Double.toString(v);
        for (var precision = 0; precision < 17; precision++) {
            var candidate = String.format(Locale.ROOT, "%." + precision + "e", v);
            if (Double.parseDouble(candidate) == v) {
                return Double.toString(Double.parseDouble(candidate)).equals(candidate) ? candidate : normalise(candidate);
            }
        }
        return Double.toString(v);
    }

    // "4.9e-324" style from String.format into Java's "4.9E-324" shape the parser below reads
    static String normalise(String formatted) {
        var e = formatted.indexOf('e');
        var mantissa = formatted.substring(0, e);
        if (!mantissa.contains(".")) mantissa += ".0";
        return mantissa + "E" + Integer.parseInt(formatted.substring(e + 1));
    }

    static int leadingZeros(String digits) {
        var n = 0;
        while (n < digits.length() && digits.charAt(n) == '0') n++;
        return n;
    }

    static void indent(int level, StringBuilder out) {
        out.append("  ".repeat(level));
    }

    // Python escapes ", \ and control characters; everything else, non-ASCII included, stays
    static String quote(String s) {
        var out = new StringBuilder("\"");
        for (var i = 0; i < s.length(); i++) {
            var c = s.charAt(i);
            switch (c) {
                case '"' -> out.append("\\\"");
                case '\\' -> out.append("\\\\");
                case '\n' -> out.append("\\n");
                case '\r' -> out.append("\\r");
                case '\t' -> out.append("\\t");
                case '\b' -> out.append("\\b");
                case '\f' -> out.append("\\f");
                default -> {
                    if (c < 0x20) out.append(String.format("\\u%04x", (int) c));
                    else out.append(c);
                }
            }
        }
        return out.append('"').toString();
    }
}
