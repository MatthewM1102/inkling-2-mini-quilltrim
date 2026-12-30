"""Regenerate Quilltrim's nine selected paired comparisons. Python 3.12 standard library."""
import csv
import hashlib
import math
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

HERE = Path(__file__).resolve().parent
COUNTS = {"GPQA Diamond": 198, "AIME 2026": 30, "HMMT Nov 2025": 30,
          "MMLU-Pro": 200, "IFEval": 200, "GSM8K": 200, "SuperGPQA": 200,
          "MATH dev": 128, "BFCL standard": 400}
COLUMNS = ("benchmark n stock r31s50 wins losses stock_length r31_length both_stop "
           "both_stop_wins both_stop_losses stock_credit_at_length r31_credit_at_length stock_generated r31_generated cap").split()


def rate(k, n, signed=False):
    z = (Decimal(k * 100) / Decimal(n)).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
    return ("+" if signed and z > 0 else "") + str(z)


def sign_test(wins, losses):
    n = wins + losses
    return min(1, 2 * sum(math.comb(n, i) for i in range(min(wins, losses)+1)) / 2**n)


def check(value):
    if not value:
        raise ValueError("Inconsistent or incomplete result table")


def read(path):
    check(hashlib.sha256(path.read_bytes()).hexdigest() ==
          "4787326688248e9718d592532b1a49a3727c5534947bfdb0972fb4650b96ee1c")
    with path.open(encoding="utf8", newline="") as file:
        reader = csv.DictReader(file)
        check(reader.fieldnames == COLUMNS)
        rows = {}
        for row in reader:
            label = row.pop("benchmark")
            check(label in COUNTS and label not in rows and None not in row)
            d = {name: int(val) for name, val in row.items()}
            n = d["n"]
            check(n == COUNTS[label] and all(x >= 0 for x in d.values()))
            check(d["cap"] == (64_000 if label == "GPQA Diamond" else 65_536))
            won, lost = d["wins"], d["losses"]
            common = d["stock"] - lost
            check(0 <= common == d["r31s50"] - won and common + lost + won <= n)
            for arm, short in (("stock", "stock"), ("r31s50", "r31")):
                cap = d[short + "_length"]
                credit = d[short + "_credit_at_length"]
                check(credit <= cap <= n and 0 <= d[arm] - credit <= n - cap)
                check(0 < d[short + "_generated"] <= n * d["cap"])
            check(n - d["stock_length"] - d["r31_length"] <= d["both_stop"] <=
                  n - max(d["stock_length"], d["r31_length"]))
            a, b = d["both_stop_wins"], d["both_stop_losses"]
            check(a <= won and b <= lost and a + b <= d["both_stop"])
            check(won + lost - a - b <= n - d["both_stop"])
            rows[label] = d
    check(list(rows) == list(COUNTS))
    return rows


def scores(rows):
    result = ["| Benchmark | N | Stock (%) | r31s50 (%) | Change (pp) |",
              "|:---|---:|---:|---:|---:|"]
    for label, d in rows.items():
        n, a, b = d["n"], d["stock"], d["r31s50"]
        result.append(f"| {label} | {n} | {rate(a,n)} | {rate(b,n)} | {rate(b-a,n,True)} |")
    return "\n".join(result)


def breakdown(rows):
    result = ["| Benchmark | Correct, stock / r31s50 | Wins / losses / ties | Length stops, stock / r31s50 | Generated tokens, stock / r31s50 | Paired p |",
              "|:---|---:|---:|---:|---:|---:|"]
    for label, d in rows.items():
        w, l = d["wins"], d["losses"]
        result.append(f"| {label} | {d['stock']} / {d['r31s50']} | {w} / {l} / {d['n']-w-l} | "
                      f"{d['stock_length']} / {d['r31_length']} | {d['stock_generated']:,} / "
                      f"{d['r31_generated']:,} | {sign_test(w,l):.4f} |")
    return "\n".join(result)


def summary(rows):
    t = {key: sum(d[key] for d in rows.values()) for key in COLUMNS[1:] if key != "cap"}
    equal = [sum(Decimal(d[arm])/d["n"] for d in rows.values())*100/len(rows)
             for arm in ("stock", "r31s50")]
    net = t["wins"] - t["losses"]
    completed = t["both_stop_wins"] - t["both_stop_losses"]
    return (f"Across {t['n']:,} positions stock scored {t['stock']:,} ({rate(t['stock'],t['n'])}%) "
            f"and r31s50 scored {t['r31s50']:,} ({rate(t['r31s50'],t['n'])}%). "
            f"Equal weight per benchmark gives {equal[0]:.2f}% and {equal[1]:.2f}%. "
            f"r31s50 won {t['wins']} and lost {t['losses']} with "
            f"{t['n']-t['wins']-t['losses']:,} ties.\n\n"
            f"Generated tokens fell from {t['stock_generated']:,} to {t['r31_generated']:,}, "
            f"a reduction of {t['stock_generated']-t['r31_generated']:,} ({rate(t['stock_generated']-t['r31_generated'],t['stock_generated'])}%). "
            f"Stock had {t['stock_length']} length stops and r31s50 had {t['r31_length']}.\n\n"
            f"Of the {net} extra correct answers on net, {net-completed} came from the "
            f"{t['n']-t['both_stop']} pairs where at least one model hit the limit. "
            f"On the {t['both_stop']:,} pairs where both finished, r31s50 won "
            f"{t['both_stop_wins']} and lost {t['both_stop_losses']}, a net gain of {completed}.")


if __name__ == "__main__":
    data = read(HERE / "results.csv")
    print(scores(data), summary(data), breakdown(data), sep="\n\n")
