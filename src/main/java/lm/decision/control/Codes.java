package lm.decision.control;

import java.util.ArrayList;
import java.util.List;

// The 255 answer codes: the spreadsheet column names A..IV without GZ, which Gemma 4's
// tokenizer splits in two. A question with k options uses the first k; the readout has one
// row per code.
public final class Codes {

    public static final List<String> ALL = codes();
    public static final int BOS = 2;
    public static final int TURN_OPEN = 105;
    public static final int TURN_CLOSE = 106;

    private Codes() {
    }

    static List<String> codes() {
        var names = new ArrayList<String>();
        for (var c = 'A'; c <= 'Z'; c++) names.add(String.valueOf(c));
        for (var a = 'A'; a <= 'Z'; a++) {
            for (var b = 'A'; b <= 'Z'; b++) names.add("" + a + b);
        }
        return names.subList(0, 256).stream().filter(c -> !c.equals("GZ")).toList();
    }
}
