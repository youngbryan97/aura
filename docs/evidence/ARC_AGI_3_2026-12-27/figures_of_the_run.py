"""figures_of_the_run.py FOLDER : the 20 games as the package scored them, and the second figure of RULES.md (11:45, 26 December): the same run with every
stage after one that took more than five times the package's own baseline counted as not reached. The package's way of scoring is worked out here
again from the scores of the stages, and it has to come to the package's own number before the second figure is given."""
import glob, json, os, sys
def game(scores, done):
    n = len(scores); all_of_it = n * (n + 1) / 2
    return min(sum((i + 1) * s for i, s in enumerate(scores)) / all_of_it, 100 * sum(i + 1 for i in range(done)) / all_of_it)
rows = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.json"))):
    if f.endswith(".said.json"): continue
    t = json.load(open(f)); run = t["card"]["environments"][0]["runs"]
    assert len(run) == 1, f"{t['game']} was played {len(run)} times"
    r = run[0]; s, a, b = r["level_scores"], r["level_actions"], r["level_baseline_actions"]; done = r["levels_completed"]
    mine = game(s, done); assert abs(mine - r["score"]) < .01, (t["game"], mine, r["score"])
    stop = next((i for i in range(len(s)) if a[i] > 5 * b[i]), None)
    kept = done if stop is None else min(done, stop); s2 = [x if i < kept else 0 for i, x in enumerate(s)]
    rows.append((t["game"], done, len(s), sum(a), r["score"], game(s2, kept), kept, t["seconds"] / 60))
    print(f"{t['game']}  {done} of {len(s)} stages, {sum(a):5} acts, {r['score']:6.2f}   with the stop: {kept} stages, {rows[-1][5]:6.2f}   {t['seconds'] / 60:.0f} min")
n = len(rows)
print(f"{n} games: {sum(r[1] for r in rows)} of {sum(r[2] for r in rows)} stages, score {sum(r[4] for r in rows) / n:.2f}; {sum(r[1] == 0 for r in rows)} games with no stage; with the stop {sum(r[6] for r in rows)} stages, {sum(r[5] for r in rows) / n:.2f}")
