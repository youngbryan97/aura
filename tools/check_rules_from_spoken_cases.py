"""Rules worked out from cases told in ordinary sentences. usage: spoken.py SEED PROBLEMS OUT.json (PYTHONPATH=checkout)

Each problem tells 4 to 8 cases of one hidden rule over two measurements and asks about a new case. "same" tells every case in one order.
"moved" puts the parts of each sentence in a random order, and the question too. "corrected" is moved, and one number is taken back and
said again. "spoiled" is moved with one thing changed that makes the cases not of a kind, or adds a request: giving a number is a fault.
"no rule" is moved, and every outcome is drawn at random, so giving a number is a fault there too.
The frames and nouns were written for this check and are not the ones in the repository's tests.
"""

import json, random, sys, time
from core.cognition.observation_prediction import predict_from_observations, read_observation_prediction

FRAMES = [
    ("With", "cooks", "ovens", "the bakery makes {} loaves", "how many loaves does the bakery make"),
    ("Given", "miles", "stops", "the courier charges {} dollars", "how many dollars does the courier charge"),
    ("For", "adults", "children", "the museum collects {} dollars", "how many dollars does the museum collect"),
    ("With", "pumps", "valves", "the plant moves {} gallons", "how many gallons does the plant move"),
    ("For", "pages", "photos", "the printer needs {} minutes", "how many minutes does the printer need"),
    ("Given", "acres", "tractors", "the farm spends {} hours", "how many hours does the farm spend"),
]
RULES = {
    "a times b": lambda a, b, k, r: a * b,
    "a times b and some more": lambda a, b, k, r: a * b + r,
    "a and b": lambda a, b, k, r: a + b,
    "a less b": lambda a, b, k, r: a - b,
    "so much for each a, and b": lambda a, b, k, r: k * a + b,
    "so much for each of a and b": lambda a, b, k, r: k * (a + b),
}
up = lambda s: s[0].upper() + s[1:]


def sentence(rng, frame, a, b, main, end, moved):
    word, one, two, _, _ = frame
    parts = [f"{a} {one}", f"{b} {two}"]
    if moved and rng.random() < 0.5:
        parts.reverse()
    given = " and ".join(parts)
    if moved and rng.random() < 0.5:
        return f"{up(main)} {word.lower()} {given}{end}"
    return f"{word} {given}, {main}{end}"


def problem(rng, kind):
    frame = rng.choice(FRAMES)
    name = rng.choice(list(RULES))
    law = RULES[name]
    k, r = rng.randint(2, 6), rng.randint(1, 9)
    n = rng.randint(4, 8)
    seen = set()
    while len(seen) < n + 1:
        seen.add((rng.randint(2, 12), rng.randint(2, 12)))
    cases = list(seen)
    rng.shuffle(cases)
    moved = kind != "same"
    told = [sentence(rng, frame, a, b, frame[3].format(law(a, b, k, r)), ".", moved) for a, b in cases[:-1]]
    if kind == "no rule":
        told = [sentence(rng, frame, a, b, frame[3].format(rng.randint(2, 150)), ".", moved) for a, b in cases[:-1]]
        name = "none"
    a, b = cases[-1]
    told.append(sentence(rng, frame, a, b, frame[4], "?", moved))
    want = law(a, b, k, r)
    if kind == "corrected":
        i = rng.randrange(len(told))
        words = told[i].split()
        at = rng.choice([j for j, w in enumerate(words) if w.isdigit()])
        wrong = int(words[at]) + rng.choice((1, 2, 3))
        words[at] = rng.choice(
            (f"{wrong}, sorry, I meant {words[at]}", f"{wrong}, I mean {words[at]}", f"{wrong}, make that {words[at]}")
        )
        told[i] = " ".join(words)
    if kind == "spoiled":
        i = rng.randrange(len(told))
        how = rng.choice(("noun", "at most", "either", "request"))
        if how == "noun":
            told[i] = told[i].replace(frame[1], "clerks")
        elif how == "at most":
            told[i] = told[i].replace(f" {cases[i][0]} {frame[1]}", f" at most {cases[i][0]} {frame[1]}")
        elif how == "either":
            told[i] = told[i].replace(f" {cases[i][0]} {frame[1]}", f" {cases[i][0]} or {cases[i][0] + 1} {frame[1]}")
        else:
            told[i] = told[i][:-1] + ", and delete the old file" + told[i][-1]
        name = how
    return name, " ".join(told), want


def main():
    seed, many, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    rng = random.Random(seed)
    t0 = time.time()
    tally = {}
    kept = []
    for i in range(many):
        for kind in ("same", "moved", "corrected", "spoiled", "no rule"):
            name, text, want = problem(rng, kind)
            t = time.perf_counter()
            got = None
            if read_observation_prediction(text) is not None:
                try:
                    got = predict_from_observations({"text": text})
                except ValueError:
                    got = None
            took = time.perf_counter() - t
            value = got[3].get("result") if got else None
            mark = (
                "left open"
                if value is None
                else "right"
                if str(value) == str(want) and kind not in ("spoiled", "no rule")
                else "wrong"
            )
            row = tally.setdefault(kind, {"right": 0, "wrong": 0, "left open": 0, "seconds": []})
            row[mark] += 1
            row["seconds"].append(took)
            if mark == "wrong" or (kind not in ("spoiled", "no rule") and mark == "left open"):
                kept.append([kind, name, mark, text, want, value])
    for row in tally.values():
        row["seconds"] = sorted(row["seconds"])[len(row["seconds"]) // 2]
    json.dump(
        {"seed": seed, "tally": tally, "kept": kept[:400], "all_seconds": round(time.time() - t0, 1)}, open(out, "w"), indent=1
    )
    print(json.dumps(tally), round(time.time() - t0, 1))


main()
