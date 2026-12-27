"""Tiny web demo: paste a ticket, get the team, confidence and reason.
Run locally:  python app.py   (then open http://localhost:5000)
Deploy:       gunicorn app:app
"""
import os, pathlib
import pandas as pd
from flask import Flask, jsonify, request, render_template_string
from ticket_router import TicketRouter

past = pd.read_csv(pathlib.Path(__file__).parent / "data" / "past_tickets.csv")
router = TicketRouter().fit(past.title, past.body, past.repo)
app = Flask(__name__)

PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Ticket Router</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;max-width:720px;margin:2rem auto;padding:0 1rem;color:#222}
input,textarea{width:100%;padding:.6rem;border:1px solid #bbb;border-radius:6px;font:inherit;box-sizing:border-box;margin:.3rem 0 .8rem}
button{padding:.6rem 1.2rem;border:0;border-radius:6px;background:#1a56db;color:#fff;font:inherit;cursor:pointer}
.card{border:1px solid #ddd;border-radius:8px;padding:1rem;margin-top:1.2rem}
.badge{display:inline-block;padding:.1rem .6rem;border-radius:99px;color:#fff;font-weight:600}
small,.muted{color:#666}pre{white-space:pre-wrap;margin:0}
</style>
<h1>Ticket Router</h1>
<p class=muted>Finds the most similar past tickets and routes to the team that owned them. Demo teams are 5 open-source repos
(react, tensorflow, vscode, bitcoin, opencv). <a href="https://github.com/Devina0810/Ticket-Router">Source</a></p>
<label>Ticket title</label><input id=t placeholder="useEffect cleanup warning on unmount">
<label>Body (optional)</label><textarea id=b rows=4 placeholder="React 18 strict mode ..."></textarea>
<button onclick=go()>Route ticket</button>
<div id=out></div>
<script>
async function go(){
  const r=await fetch('/route',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({title:t.value,body:b.value})});
  const d=await r.json(); if(d.error){out.innerHTML='<div class=card>'+d.error+'</div>';return}
  const col=['','#c0392b','#d35400','#b7950b','#27ae60','#1e8449'][d.confidence];
  out.innerHTML='<div class=card><h3>'+d.team+' <span class=badge style="background:'+col+'">confidence '+d.confidence+'/5</span></h3><pre></pre></div>';
  out.querySelector('pre').textContent=d.comment;
}
</script>"""

@app.get("/")
def index():
    return render_template_string(PAGE)

@app.post("/route")
def route():
    data = request.get_json(silent=True) or {}
    title = str(data.get("title", "")).strip()
    if not title:
        return jsonify(error="Please enter a ticket title."), 400
    r = router.route(title[:300], str(data.get("body", ""))[:3000])
    return jsonify(team=r.team, confidence=r.confidence, comment=r.comment)

if __name__ == "__main__":
    app.run(port=int(os.environ.get("PORT", 5000)))
