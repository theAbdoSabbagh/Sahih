"""Short hand-authored examples for inspecting transfer outside the Hub corpus."""
from pathlib import Path

from .infer import load

CASES = [
    ("أبحث من كتاب جديد.", "أبحث عن كتاب جديد."),
    ("يعتمد النجاح من العمل الجاد.", "يعتمد النجاح على العمل الجاد."),
    ("تحدث المعلم في أهمية القراءة.", "تحدث المعلم عن أهمية القراءة."),
    ("ذهبت كي المدرسة.", "ذهبت إلى المدرسة."),
    ("شكرت صديقي عن مساعدته.", "شكرت صديقي على مساعدته."),
    ("اعتذرت إلى التأخير.", "اعتذرت عن التأخير."),
    ("هذا فتاة جميلة.", "هذه فتاة جميلة."),
    ("هذه كتاب مفيد.", "هذا كتاب مفيد."),
    ("الطالبات يكتبون الدرس.", "الطالبات يكتبن الدرس."),
    ("الطلاب يذهب إلى المدرسة.", "الطلاب يذهبون إلى المدرسة."),
    ("شاهدت المعلمان في المكتبة.", "شاهدت المعلمين في المكتبة."),
    ("قرأت قصة قصير.", "قرأت قصة قصيرة."),
]


def main():
    source, target = zip(*CASES)
    previous = load(Path("artifacts"))
    selected = load()
    systems = [
        ("v1", previous, previous.cfg["margin"]),
        ("v2 balanced", selected, selected.cfg["balanced"]),
        ("v2 careful", selected, selected.cfg["careful"]),
    ]
    lines = [
        "# Hand-written Arabic probes",
        "",
        "These are illustrative checks with one suggested reference each. Several came from v1 demos.",
        "Other readings may be valid. None of these prompts were used for model selection.",
        "",
        "| Input | Suggested reference | v1 | v2 balanced | v2 careful |",
        "|---|---|---|---|---|",
    ]
    outputs = [m.predict(source + target, margin=margin) for _, m, margin in systems]
    for i, (text, expected) in enumerate(CASES):
        lines.append("| " + " | ".join([text, expected] + [p[i] for p in outputs]) + " |")
    lines.append("")
    for (name, _, _), pred in zip(systems, outputs):
        matches = sum(p == r for p, r in zip(pred, target))
        changed = sum(p != r for p, r in zip(pred[len(target):], target))
        lines.append(f"- {name} matched {matches}/12 and changed {changed}/12 references.")
    path = Path("reports/v2/probes.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", "utf8")


if __name__ == "__main__":
    main()
