import pathlib, sys, unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pandas as pd
from ticket_router import TicketRouter
from ticket_router.router import confidence_from
from ticket_router.llm import verify
from ticket_router.router import Routing

TEAMS = ["billing", "auth"]
TITLES = ["invoice charged twice", "refund for invoice", "card payment failed invoice",
          "login password reset fails", "cannot login with password", "password token expired login"]
BODIES = [""] * 6
LABELS = ["billing"] * 3 + ["auth"] * 3


class T(unittest.TestCase):
    def setUp(self):
        self.r = TicketRouter(k=3).fit(TITLES, BODIES, LABELS)

    def test_routes_to_matching_team(self):
        self.assertEqual(self.r.route("invoice refund please").team, "billing")
        self.assertEqual(self.r.route("password login broken").team, "auth")

    def test_unrelated_ticket_is_low_confidence(self):
        self.assertEqual(self.r.route("zzzz qqqq").confidence, 1)

    def test_confidence_monotonic(self):
        self.assertGreater(confidence_from(1.0, 1.0, 0.5), confidence_from(0.5, 0.0, 0.5))

    def test_comment_mentions_team_and_evidence(self):
        out = self.r.route("invoice refund please")
        self.assertIn("billing", out.comment)
        self.assertEqual(len(out.evidence), 3)

    def test_verify_rejects_wrong_or_missing_team(self):
        r = Routing("billing", 5, 1, 1)
        self.assertTrue(verify("Send to billing.", r, set(TEAMS)))
        self.assertFalse(verify("Send to auth.", r, set(TEAMS)))
        self.assertFalse(verify("Send to billing, not auth.", r, set(TEAMS)))

    def test_heldout_accuracy_floor(self):
        d = pathlib.Path(__file__).resolve().parents[1] / "data"
        p, h = pd.read_csv(d / "past_tickets.csv"), pd.read_csv(d / "heldout_tickets.csv")
        r = TicketRouter().fit(p.title, p.body, p.repo)
        acc = (pd.Series([x.team for x in r.route_many(h.title, h.body)]) == h.repo).mean()
        self.assertGreater(acc, 0.9)

if __name__ == "__main__":
    unittest.main()
