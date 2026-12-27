"""Train on past tickets, evaluate ONCE on held-out tickets. Run: python scripts/evaluate.py"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pandas as pd
from sklearn.metrics import confusion_matrix
from ticket_router import TicketRouter
from ticket_router.evaluate import evaluate

D = pathlib.Path(__file__).resolve().parents[1] / "data"
past = pd.read_csv(D / "past_tickets.csv"); held = pd.read_csv(D / "heldout_tickets.csv")
r = TicketRouter().fit(past.title, past.body, past.repo)
res = evaluate(r, held)
print(f"Held-out accuracy: {res['accuracy']:.1%}  ({res['n']} tickets, 5 teams, chance = 20%)")
print("\nconfidence | tickets | accuracy")
for c, n, a in res["by_confidence"]:
    print(f"    {c}      | {n:7d} | {a:.1%}")
teams = sorted(held.repo.unique())
print("\nPer-team accuracy:")
for t in teams:
    m = held.repo.to_numpy() == t
    print(f"  {t:24s} {(res['pred'][m] == t).mean():.1%}")
print("\nConfusion (rows=true, cols=predicted):", teams)
print(confusion_matrix(held.repo, res["pred"], labels=teams))
hi = res["conf"] >= 4
print(f"\nIf only confidence>=4 is auto-routed: {hi.mean():.0%} of tickets automated at {res['correct'][hi].mean():.1%} accuracy; rest go to a human.")
