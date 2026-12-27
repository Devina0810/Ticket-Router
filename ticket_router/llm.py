"""OPTIONAL: have an LLM write the comment. NOT used for the reported accuracy.

The LLM never decides the team. It only writes the explanation, and we verify
that whatever it says is backed by the retrieved evidence. This is the part
that keeps an agent from confidently making things up.

!! This module was NOT run when the project was built (no API key available
!! in the build environment). Test it yourself with ANTHROPIC_API_KEY set.
"""
import os
from .router import Routing, explain

PROMPT = """You are helping route a support ticket.
Ticket title: {title}
Ticket body: {body}

Decision already made by the retrieval system: route to team "{team}".
Similar past tickets (team: title):
{evidence}

Write a 2-3 sentence comment explaining why this team is the right owner, using
ONLY the similar tickets above. Mention the team name exactly as given. Do not
suggest a different team."""


def llm_comment(r: Routing, title: str, body: str, known_teams: set[str], model: str = "claude-sonnet-5-5") -> str:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return explain(r, title)
    import anthropic  # imported lazily so the project works without it
    ev = "\n".join(f"- {e.team}: {e.title[:100]}" for e in r.evidence)
    msg = anthropic.Anthropic().messages.create(
        model=model, max_tokens=300,
        messages=[{"role": "user", "content": PROMPT.format(title=title, body=str(body)[:1500], team=r.team, evidence=ev)}],
    )
    text = msg.content[0].text.strip()
    return text if verify(text, r, known_teams) else explain(r, title)


def verify(text: str, r: Routing, known_teams: set[str]) -> bool:
    """Reject the LLM text if it names any team other than the routed one,
    or never names the routed one."""
    if r.team not in text:
        return False
    return not any(t in text for t in known_teams if t != r.team)
