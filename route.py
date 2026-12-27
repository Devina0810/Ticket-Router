"""CLI: python route.py "title" "optional body"   (add --llm to use the optional LLM comment)"""
import sys, pathlib
import pandas as pd
from ticket_router import TicketRouter
from ticket_router.llm import llm_comment

args = [a for a in sys.argv[1:] if a != "--llm"]
if not args:
    sys.exit(__doc__)
past = pd.read_csv(pathlib.Path(__file__).parent / "data" / "past_tickets.csv")
router = TicketRouter().fit(past.title, past.body, past.repo)
title, body = args[0], (args[1] if len(args) > 1 else "")
r = router.route(title, body)
print(llm_comment(r, title, body, set(past.repo)) if "--llm" in sys.argv else r.comment)
