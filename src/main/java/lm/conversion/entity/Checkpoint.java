package lm.conversion.entity;

import module java.base;

import org.json.JSONObject;

// A downloaded Hugging Face checkpoint: its configuration and the tensors of its weight
// parts, in the order the parts list them.
public record Checkpoint(Path dir, JSONObject config, Hyperparameters hyperparameters, List<Tensor> tensors) {

    static final Pattern VERSION_OR_NUMBER = Pattern.compile("^(v\\d+(?:\\.\\d+)*|\\d.*)$");

    public String architecture() {
        return architecture(config);
    }

    public static String architecture(JSONObject config) {
        var text = config.optJSONObject("text_config");
        if (text != null && text.optJSONArray("architectures") != null) {
            return text.getJSONArray("architectures").getString(0);
        }
        var architectures = config.optJSONArray("architectures");
        if (architectures == null || architectures.isEmpty()) {
            throw new IllegalStateException("config.json names no architecture");
        }
        return architectures.getString(0);
    }

    // the directory name as a display name: words capitalised, acronyms, versions and numbers kept
    public String title() {
        return Stream.of(dir.getFileName().toString().strip().replace('-', ' ').split("\\s+"))
                .map(Checkpoint::titled)
                .collect(Collectors.joining(" "));
    }

    static String titled(String word) {
        if (!isLowerCase(word) || VERSION_OR_NUMBER.matcher(word).matches()) return word;
        var titled = new StringBuilder();
        var insideWord = false;
        for (var c : word.toCharArray()) {
            titled.append(insideWord ? c : Character.toUpperCase(c));
            insideWord = Character.isLetter(c);
        }
        return titled.toString();
    }

    static boolean isLowerCase(String word) {
        return word.chars().anyMatch(Character::isLetter) && word.equals(word.toLowerCase(Locale.ROOT));
    }
}
