"""Render the ordering subsets of both benchmarks, plus traced runs of the deployed operator, as HTML."""
import html
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from utils.data import EvalDatasetMLVU, EvalDatasetVideoMME
from utils.event_order.decompose import parse_order, is_ordering_question, _events_in_stem

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "mlvu_order_templates.html")
DURATIONS = {"order_342.mp4": 515.19, "order_118.mp4": 699.22}


def family_of(question, perms, mode):
    """Where the event text lives: the question stem, the options, or nowhere the parser can read."""
    if not perms:
        return "unparsed"
    return "stem" if mode in ("num", "alpha", "circled") else "named"


def collect():
    rows = []
    ml = EvalDatasetMLVU(data_path="./data/MLVU/MLVU")
    for r in ml.data:
        if r.get("task_type") != "order":
            continue
        events, perms = parse_order(r["question"], r["candidates"])
        _, mode, _ = _events_in_stem(r["question"])
        rows.append({"b": "mlvu", "v": r["video_name"], "q": r["question"], "c": r["candidates"],
                     "a": r.get("answer"), "f": family_of(r["question"], perms, mode),
                     "n": len(events or {})})
    vm = EvalDatasetVideoMME(data_path="./data/VideoMME")
    for r in vm.data:
        if not is_ordering_question(r["question"]):
            continue
        events, perms = parse_order(r["question"], r["candidates"])
        _, mode, _ = _events_in_stem(r["question"])
        rows.append({"b": "videomme", "v": r["video_name"], "q": r["question"], "c": r["candidates"],
                     "a": r.get("answer"), "f": family_of(r["question"], perms, mode),
                     "n": len(events or {})})
    return rows


def esc(s):
    return html.escape(str(s))


def mark_q(q):
    s = esc(q)
    s = re.sub(r"\((\d+)\)", r'<em class="tok">(\1)</em>', s)
    s = re.sub(r"\(([a-e])\)", r'<em class="tok">(\1)</em>', s)
    s = re.sub(r"([①-⑩])", r'<em class="tok">\1</em>', s)
    return s


def strip_letter(cand):
    """Option text without the leading option letter the source may already carry."""
    return re.sub(r"^[A-D][\.\)]\s*", "", cand.strip())


def token_stats(rows):
    """PE-tokenizer length of the parsed event texts per group, against the 32-token text context."""
    from core.vision_encoder.transforms import get_text_tokenizer
    tok = get_text_tokenizer(32)
    groups = {}
    for r in rows:
        if r["f"] == "unparsed":
            continue
        events, _ = parse_order(r["q"], r["c"])
        key = f'{r["b"]}-{r["f"]}'
        groups.setdefault(key, []).extend((events or {}).values())
    out = {}
    for key, texts in groups.items():
        lens = sorted(int((tok([t])[0] != 0).sum()) for t in texts)
        out[key] = {"n": len(lens), "median": lens[len(lens) // 2], "max": lens[-1],
                    "capped": sum(1 for x in lens if x >= 32)}
    return out


def tidy(text):
    """A captured span with its whitespace collapsed and trailing separator dropped, as the parser does."""
    return re.sub(r"\s+", " ", text).strip().rstrip(";.,")


def parse_steps(t):
    """The extraction actually performed on this row, stage by stage, with its real captures."""
    q, cands = t["question"], t["candidates"]
    stem_hits = re.findall(r"\((\d+)\)\s*(.+?)(?=\(\d+\)|$)", q, re.S)
    steps = []
    if len(stem_hits) >= 3:
        caps = "".join(
            f'<tr><td class="num">({k})</td><td>{esc(tidy(v))}</td></tr>' for k, v in stem_hits)
        steps.append((
            "Stem markers",
            f'<p class="note">The stem carries {len(stem_hits)} parenthesised indices, so the events are '
            f'read from the question and the options only have to supply their order.</p>'
            f'<table><thead><tr><th>marker</th><th>captured event text</th></tr></thead>'
            f'<tbody>{caps}</tbody></table>'))
        rows = ""
        for c in cands:
            body = strip_letter(c)
            seq = [int(x) for x in re.findall(r"\d+", body)]
            ok = len(seq) == len(stem_hits) and set(seq) == set(range(1, len(stem_hits) + 1))
            rows += (f'<tr><td class="num">{esc(c.strip()[0])}</td>'
                     f'<td class="num">{esc(body)}</td>'
                     f'<td class="num">{"→".join(str(x) for x in seq)}</td>'
                     f'<td class="{"ok" if ok else "no"}">{"permutation" if ok else "rejected"}</td></tr>')
        steps.append((
            "Option check",
            f'<p class="note">Each option must list every marker exactly once. One option that repeats or '
            f'drops an id rejects the whole row.</p>'
            f'<table><thead><tr><th></th><th>option</th><th>read as</th><th></th></tr></thead>'
            f'<tbody>{rows}</tbody></table>'))
    else:
        steps.append((
            "Stem markers",
            f'<p class="note">No parenthesised, lettered or circled enumeration appears in the stem — it '
            f'names no events at all — so the stem path yields nothing and the parser falls through to '
            f'reading the options.</p>'))
        rows = ""
        splits = []
        for c in cands:
            body = strip_letter(c).rstrip(".")
            parts = [p.strip().lower() for p in re.split(r"\s*-+>\s*|→", body) if p.strip()]
            splits.append(parts)
            rows += (f'<tr><td class="num">{esc(c.strip()[0])}</td><td>'
                     + " <span class=\"tok\">·</span> ".join(esc(p) for p in parts)
                     + f'</td><td class="num">{len(parts)}</td></tr>')
        shared = len({frozenset(s) for s in splits}) == 1
        canonical = splits[0]
        steps.append((
            "Split options",
            f'<p class="note">Each option is split on its arrows. Under three parts it would be re-split on '
            f'commas or semicolons instead.</p>'
            f'<table><thead><tr><th></th><th>parts</th><th>n</th></tr></thead><tbody>{rows}</tbody></table>'))
        steps.append((
            "Shared-set check",
            f'<p class="note">All four options must name one identical set, with no repeats — otherwise they '
            f'are not rearrangements of the same events and the row is rejected. Here they '
            f'{"do" if shared else "do not"}, so the ids are assigned in the order the first option lists '
            f'them.</p>'
            f'<table><thead><tr><th>id</th><th>event name</th></tr></thead><tbody>'
            + "".join(f'<tr><td class="num">{i+1}</td><td>{esc(p)}</td></tr>'
                      for i, p in enumerate(canonical))
            + '</tbody></table>'))
    return steps


def mark_o(s):
    s = esc(s)
    s = s.replace("--&gt;", '<em class="tok">--&gt;</em>')
    s = re.sub(r"(?<!-)-&gt;", '<em class="tok">-&gt;</em>', s)
    return s


CSS = """
:root{
  --ground:#f6f7f9; --panel:#fff; --sunk:#f1f3f7; --ink:#191d23; --muted:#5f6874; --faint:#8b939f;
  --rule:#dde2e9; --rule-soft:#e9edf2;
  --stem:#3f4ea8; --stem-wash:#edeffb;
  --named:#1c7266; --named-wash:#e6f2ef;
  --unparsed:#9a6216; --unparsed-wash:#fbf2e4;
  --good:#1c7266; --bad:#b3401f; --accent:#3f4ea8;
  --shadow:0 1px 2px rgba(20,26,40,.06);
}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){
  --ground:#111418; --panel:#181c22; --sunk:#141820; --ink:#e6eaef; --muted:#98a1ae; --faint:#6d7784;
  --rule:#272d35; --rule-soft:#20252c;
  --stem:#9aa8ee; --stem-wash:#1b2038;
  --named:#6fc6b5; --named-wash:#132a27;
  --unparsed:#d8a651; --unparsed-wash:#2a2317;
  --good:#6fc6b5; --bad:#e08163; --accent:#9aa8ee; --shadow:none;
}}
:root[data-theme="dark"]{
  --ground:#111418; --panel:#181c22; --sunk:#141820; --ink:#e6eaef; --muted:#98a1ae; --faint:#6d7784;
  --rule:#272d35; --rule-soft:#20252c;
  --stem:#9aa8ee; --stem-wash:#1b2038;
  --named:#6fc6b5; --named-wash:#132a27;
  --unparsed:#d8a651; --unparsed-wash:#2a2317;
  --good:#6fc6b5; --bad:#e08163; --accent:#9aa8ee; --shadow:none;
}
*{box-sizing:border-box}
body{background:var(--ground); color:var(--ink); margin:0;
  font-family:"IBM Plex Sans",-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
  font-size:15px; line-height:1.55; -webkit-font-smoothing:antialiased}
.wrap{max-width:1120px; margin:0 auto; padding:54px 28px 96px}
h1,h2,h3,h4{font-family:"IBM Plex Serif",Georgia,serif; text-wrap:balance; margin:0}
h1{font-size:34px; font-weight:600; letter-spacing:-.015em}
h2{font-size:21px; font-weight:600; letter-spacing:-.008em}
h3{font-size:16px; font-weight:600}
h4{font-size:13.5px; font-weight:600}
code,.mono{font-family:"IBM Plex Mono",ui-monospace,monospace}
.eyebrow{font-family:"IBM Plex Mono",monospace; font-size:11px; letter-spacing:.13em;
  text-transform:uppercase; color:var(--faint); margin:0 0 12px}
.lede{color:var(--muted); max-width:66ch; margin:14px 0 0; font-size:16px}
header{border-bottom:1px solid var(--rule); padding-bottom:32px}
.stats{display:grid; grid-template-columns:repeat(4,1fr); gap:1px; background:var(--rule-soft);
  border:1px solid var(--rule); border-radius:3px; margin-top:32px; overflow:hidden}
.stat{background:var(--panel); padding:15px 17px}
.stat b{display:block; font-family:"IBM Plex Mono",monospace; font-size:25px; font-weight:500;
  letter-spacing:-.02em; font-variant-numeric:tabular-nums}
.stat span{display:block; color:var(--muted); font-size:12.5px; margin-top:2px}
section{margin-top:52px}
.section-head{display:flex; align-items:baseline; justify-content:space-between; gap:16px;
  border-bottom:1px solid var(--rule); padding-bottom:10px; margin-bottom:22px}
.section-head p{margin:0; color:var(--faint); font-size:13px}

/* ---- traced runs ---- */
.trace{background:var(--panel); border:1px solid var(--rule); border-radius:4px; margin-bottom:22px;
  box-shadow:var(--shadow); overflow:hidden; border-top:3px solid var(--fam)}
.trace.named{--fam:var(--named); --wash:var(--named-wash)}
.trace.stem{--fam:var(--stem); --wash:var(--stem-wash)}
.trace-head{padding:18px 22px; border-bottom:1px solid var(--rule-soft);
  display:flex; align-items:baseline; gap:12px; flex-wrap:wrap}
.trace-head h3{color:var(--fam)}
.verdict{margin-left:auto; font-family:"IBM Plex Mono",monospace; font-size:11.5px;
  letter-spacing:.05em; text-transform:uppercase; padding:3px 9px; border-radius:2px}
.verdict.fired{background:var(--good); color:var(--panel)}
.verdict.held{background:var(--sunk); color:var(--muted); border:1px solid var(--rule)}
.step{display:grid; grid-template-columns:132px 1fr; gap:20px; padding:16px 22px;
  border-bottom:1px solid var(--rule-soft)}
.step:last-child{border-bottom:none}
.step-label{font-family:"IBM Plex Mono",monospace; font-size:11px; letter-spacing:.1em;
  text-transform:uppercase; color:var(--faint); padding-top:2px}
.step-label b{display:block; color:var(--fam); font-size:13px; letter-spacing:0;
  text-transform:none; font-family:"IBM Plex Sans",sans-serif; font-weight:600; margin-bottom:1px}
.step-body{min-width:0}
.step-body p{margin:0 0 9px}
.step-body p:last-child{margin-bottom:0}
.note{color:var(--muted); font-size:13px}
.qtext{font-size:14px; line-height:1.5; margin-bottom:10px !important}
.opts{list-style:none; margin:0; padding:0; display:flex; flex-direction:column; gap:4px}
.opts li{font-family:"IBM Plex Mono",monospace; font-size:12.5px; line-height:1.5; color:var(--muted);
  overflow-x:auto; white-space:nowrap}
.opts li.correct{color:var(--ink)}
.letter{display:inline-block; min-width:17px; text-align:center; border-radius:2px; margin-right:7px;
  font-weight:600; font-family:"IBM Plex Mono",monospace}
.opts li.correct .letter{background:var(--fam); color:var(--panel)}
.tok{font-style:normal; color:var(--fam,var(--accent)); font-weight:600}
table{border-collapse:collapse; width:100%; font-size:12.5px}
th,td{text-align:left; padding:5px 10px 5px 0; border-bottom:1px solid var(--rule-soft)}
th{font-family:"IBM Plex Mono",monospace; font-size:10.5px; letter-spacing:.07em;
  text-transform:uppercase; color:var(--faint); font-weight:500}
td.num{font-family:"IBM Plex Mono",monospace; font-variant-numeric:tabular-nums}
tr.win td{color:var(--ink); font-weight:500}
tr.win td:first-child{color:var(--fam)}
.timeline{margin:6px 0 12px; position:relative; height:58px}
.tl-axis{position:absolute; left:0; right:0; top:34px; height:1px; background:var(--rule)}
.tl-mark{position:absolute; top:16px; width:1px; height:18px; background:var(--fam)}
.tl-dot{position:absolute; top:30px; width:9px; height:9px; border-radius:50%;
  background:var(--fam); transform:translateX(-4px)}
.tl-cap{position:absolute; top:0; font-family:"IBM Plex Mono",monospace; font-size:10.5px;
  color:var(--muted); transform:translateX(-50%); white-space:nowrap}
.tl-end{position:absolute; top:40px; font-family:"IBM Plex Mono",monospace; font-size:10.5px;
  color:var(--faint)}
.links{display:flex; flex-direction:column; gap:7px; margin-bottom:10px}
.link{display:grid; grid-template-columns:1fr 128px 46px; gap:10px; align-items:center; font-size:12.5px}
.link-txt{color:var(--muted); overflow:hidden; text-overflow:ellipsis; white-space:nowrap}
.bar{position:relative; height:7px; background:var(--sunk); border-radius:4px; overflow:hidden}
.bar i{position:absolute; left:0; top:0; bottom:0; border-radius:4px; background:var(--fam)}
.bar.fail i{background:var(--bad)}
.bar::after{content:""; position:absolute; left:50%; top:-2px; bottom:-2px; width:1px;
  background:var(--faint)}
.link-p{font-family:"IBM Plex Mono",monospace; font-variant-numeric:tabular-nums; text-align:right}
.link-p.fail{color:var(--bad)}
.outcome{display:flex; gap:26px; flex-wrap:wrap}
.outcome div{font-size:13px}
.outcome span{display:block; font-family:"IBM Plex Mono",monospace; font-size:10.5px;
  letter-spacing:.07em; text-transform:uppercase; color:var(--faint); margin-bottom:2px}
.outcome b{font-family:"IBM Plex Mono",monospace; font-size:17px; font-weight:600}
.ok{color:var(--good)} .no{color:var(--bad)}
td.ok,td.no{font-size:11.5px}
.fig{margin:0}
.fig svg{width:100%; max-width:990px; height:auto; display:block; color:var(--ink)}
.fig figcaption{color:var(--muted); font-size:13px; margin-top:14px; max-width:74ch; line-height:1.6}
.fig{overflow-x:auto}
.measured{background:var(--panel); border:1px solid var(--rule); border-radius:4px;
  padding:18px 20px; margin-top:26px; box-shadow:var(--shadow)}
.measured h4{margin-bottom:8px}
.measured .note{max-width:74ch; margin:0 0 14px}
.measured table{max-width:760px}
.rx{background:var(--sunk); border:1px solid var(--rule); border-radius:3px; padding:9px 12px;
  font-size:12px; color:var(--muted); overflow-x:auto; white-space:nowrap; margin:0 0 14px}
.qspan{font-family:"IBM Plex Mono",monospace; font-size:12.5px; line-height:2.1; margin-bottom:16px;
  word-break:break-word}
.qspan .drop{color:var(--faint); text-decoration:line-through; text-decoration-color:var(--rule)}
.qspan .span{padding:3px 2px; border-radius:2px}
.qspan .span.s0{background:var(--stem-wash); box-shadow:inset 0 -2px 0 var(--stem)}
.qspan .span.s1{background:var(--named-wash); box-shadow:inset 0 -2px 0 var(--named)}
.qspan .marker{font-style:normal; font-weight:600; color:var(--ink); margin-right:2px}
.qspan .sepmark{font-style:normal; color:var(--faint)}
.measured h5{font-family:"IBM Plex Serif",Georgia,serif; font-size:14px; font-weight:600;
  margin:26px 0 10px; padding-top:18px; border-top:1px solid var(--rule-soft)}
.measured h5:first-of-type{margin-top:18px}
.quoted{font-family:"IBM Plex Mono",monospace; font-size:12px; color:var(--ink)}
.pill{display:inline-block; padding:1px 7px; border-radius:100px; font-size:11.5px;
  font-family:"IBM Plex Mono",monospace}
.pill.p0{background:var(--stem-wash); color:var(--stem)}
.pill.p1{background:var(--named-wash); color:var(--named)}
.pill.p2{background:var(--unparsed-wash); color:var(--unparsed)}
.pill.p3{background:var(--sunk); color:var(--muted)}
td .sepmark{font-style:normal; color:var(--faint)}

/* ---- corpus ---- */
.controls{display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:18px}
.chip{font:inherit; font-size:13px; padding:5px 13px; border:1px solid var(--rule);
  background:var(--panel); color:var(--muted); border-radius:100px; cursor:pointer}
.chip[aria-pressed="true"]{background:var(--ink); color:var(--ground); border-color:var(--ink)}
.chip:focus-visible,input:focus-visible{outline:2px solid var(--accent); outline-offset:2px}
.sep{width:1px; height:20px; background:var(--rule); margin:0 4px}
input[type=search]{font:inherit; font-size:13px; padding:6px 12px; border:1px solid var(--rule);
  background:var(--panel); color:var(--ink); border-radius:3px; min-width:210px; flex:1}
.tally{font-family:"IBM Plex Mono",monospace; font-size:12px; color:var(--faint);
  font-variant-numeric:tabular-nums; margin-left:auto}
.rows{display:flex; flex-direction:column; gap:9px}
.row{background:var(--panel); border:1px solid var(--rule); border-radius:4px; padding:15px 17px;
  border-left:3px solid var(--fam)}
.row.stem{--fam:var(--stem)} .row.named{--fam:var(--named)} .row.unparsed{--fam:var(--unparsed)}
.row-head{display:flex; gap:9px; align-items:baseline; margin-bottom:8px}
.vid{font-family:"IBM Plex Mono",monospace; font-size:11.5px; color:var(--faint)}
.bench{font-family:"IBM Plex Mono",monospace; font-size:10.5px; letter-spacing:.06em;
  text-transform:uppercase; color:var(--muted)}
.tag{font-family:"IBM Plex Mono",monospace; font-size:10.5px; letter-spacing:.06em;
  text-transform:uppercase; color:var(--fam); margin-left:auto; flex:none}
.row .q{margin:0 0 10px; font-size:13.5px; line-height:1.5; white-space:pre-wrap}
.legend{display:flex; gap:18px; flex-wrap:wrap; margin-bottom:16px; font-size:12.5px; color:var(--muted)}
.legend i{display:inline-block; width:9px; height:9px; border-radius:2px; margin-right:6px}
footer{margin-top:64px; padding-top:20px; border-top:1px solid var(--rule);
  color:var(--faint); font-size:12.5px; line-height:1.7}
@media (max-width:760px){
  .wrap{padding:36px 17px 72px}
  .stats{grid-template-columns:repeat(2,1fr)}
  .step{grid-template-columns:1fr; gap:8px}
  .link{grid-template-columns:1fr 80px 42px}
}
@media (prefers-reduced-motion:reduce){*{transition:none!important;animation:none!important}}
"""


DIAGRAM = """
<figure class="fig">
<svg viewBox="0 0 990 600" role="img" width="990"
     aria-label="Decision flow of parse_order: the ordering-intent test admits a question, the parser
     first tries to read enumerated events out of the question stem and the option indices, falls
     through to reading event names out of the options themselves, and returns no decomposition when
     neither path validates.">
  <defs>
    <marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7"
            orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="currentColor"/></marker>
    <marker id="ah-stem" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7"
            orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="var(--stem)"/></marker>
    <marker id="ah-named" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7"
            orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="var(--named)"/></marker>
    <marker id="ah-no" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7"
            orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="var(--unparsed)"/></marker>
  </defs>
  <g fill="none" stroke="currentColor" stroke-width="1.4">
    <rect x="375" y="12" width="240" height="40" rx="3" opacity=".55"/>
    <rect x="335" y="78" width="320" height="50" rx="3" opacity=".55"/>
    <line x1="495" y1="52" x2="495" y2="74" marker-end="url(#ah)"/>
    <polyline points="495,128 495,146 205,146 205,161" marker-end="url(#ah-stem)" stroke="var(--stem)"/>
  </g>
  <rect x="30" y="165" width="350" height="272" rx="4" fill="var(--stem-wash)"
        stroke="var(--stem)" stroke-width="1.2"/>
  <rect x="575" y="165" width="360" height="272" rx="4" fill="var(--named-wash)"
        stroke="var(--named)" stroke-width="1.2"/>
  <rect x="250" y="505" width="290" height="52" rx="3" fill="none" stroke="currentColor"
        stroke-width="1.4" opacity=".55"/>
  <rect x="640" y="505" width="300" height="52" rx="3" fill="none" stroke="var(--unparsed)"
        stroke-width="1.4"/>

  <g font-family="IBM Plex Sans, sans-serif" fill="currentColor">
    <text x="495" y="37" font-size="13" text-anchor="middle">question + its four options</text>
    <text x="495" y="100" font-size="13" text-anchor="middle" font-weight="600">is_ordering_question</text>
    <text x="495" y="118" font-size="10.5" text-anchor="middle" opacity=".65">order · sequence · arrange · chronological · first…then · steps</text>

    <text x="46" y="192" font-size="13" font-weight="600" fill="var(--stem)">Events from the question stem</text>
    <text x="46" y="209" font-size="10.5" opacity=".7">first enumeration pattern with 3 or more captures wins</text>
    <text x="46" y="236" font-size="11.5" font-family="IBM Plex Mono, monospace">(1) … (2) … (3) …</text>
    <text x="46" y="258" font-size="11.5" font-family="IBM Plex Mono, monospace">(a) … (b) … (c) …</text>
    <text x="46" y="280" font-size="11.5" font-family="IBM Plex Mono, monospace">① … ② … ③ …</text>
    <text x="364" y="236" font-size="11" text-anchor="end" opacity=".7">numeric ids</text>
    <text x="364" y="258" font-size="11" text-anchor="end" opacity=".7">lettered ids</text>
    <text x="364" y="280" font-size="11" text-anchor="end" opacity=".7">circled ids</text>
    <line x1="46" y1="296" x2="364" y2="296" stroke="var(--stem)" opacity=".35"/>
    <text x="46" y="316" font-size="11.5">then every option must read as a permutation</text>
    <text x="46" y="332" font-size="11.5">of exactly those ids</text>
    <text x="46" y="356" font-size="11.5" font-family="IBM Plex Mono, monospace">A. 2-&gt;1-&gt;3-&gt;4</text>
    <text x="160" y="356" font-size="11" fill="var(--good)">accepted</text>
    <text x="46" y="376" font-size="11.5" font-family="IBM Plex Mono, monospace">A. 2-&gt;1-&gt;1-&gt;4</text>
    <text x="160" y="376" font-size="11" fill="var(--bad)">rejected, id repeats</text>
    <text x="46" y="404" font-size="11" opacity=".7">The event text lives in the question; the options</text>
    <text x="46" y="420" font-size="11" opacity=".7">carry nothing but the order.</text>

    <text x="591" y="192" font-size="13" font-weight="600" fill="var(--named)">Events from the options</text>
    <text x="591" y="209" font-size="10.5" opacity=".7">the fallback, used when the stem enumerates nothing</text>
    <text x="591" y="236" font-size="11.5">split every option on its arrows</text>
    <text x="591" y="256" font-size="11.5">under three parts, split on , ; 、 instead</text>
    <text x="591" y="280" font-size="11.5" font-family="IBM Plex Mono, monospace">A. abseiling --&gt; milking cow --&gt; …</text>
    <line x1="591" y1="296" x2="919" y2="296" stroke="var(--named)" opacity=".35"/>
    <text x="591" y="316" font-size="11.5">reject when the parts are bare digits —</text>
    <text x="591" y="332" font-size="11.5">those are ids referring elsewhere, not names</text>
    <text x="591" y="356" font-size="11.5">require one identical set across all four</text>
    <text x="591" y="372" font-size="11.5">options, at least three, none repeated</text>
    <text x="591" y="400" font-size="11" opacity=".7">Ids are assigned in the order the first option</text>
    <text x="591" y="416" font-size="11" opacity=".7">happens to list them.</text>

    <text x="395" y="528" font-size="12.5" text-anchor="middle" font-weight="600">events + candidate orderings</text>
    <text x="395" y="545" font-size="10.5" text-anchor="middle" opacity=".65">localise · sort · match · gate</text>
    <text x="790" y="528" font-size="12.5" text-anchor="middle" font-weight="600" fill="var(--unparsed)">no decomposition</text>
    <text x="790" y="545" font-size="10.5" text-anchor="middle" opacity=".65">operator no-ops, the VLM answer stands</text>
  </g>

  <g fill="none" stroke-width="1.4">
    <polyline points="380,310 569,310" stroke="var(--named)" marker-end="url(#ah-named)"/>
    <polyline points="205,437 205,531 244,531" stroke="var(--stem)" marker-end="url(#ah-stem)"/>
    <polyline points="755,437 755,478 395,478 395,499" stroke="var(--named)" marker-end="url(#ah-named)"/>
    <polyline points="880,437 880,499" stroke="var(--unparsed)" marker-end="url(#ah-no)"/>
    <polyline points="655,103 965,103 965,531 946,531" stroke="var(--unparsed)"
              marker-end="url(#ah-no)" stroke-dasharray="4 3"/>
  </g>
  <g font-family="IBM Plex Sans, sans-serif" font-size="10.5" fill="currentColor" opacity=".75">
    <text x="474" y="288" text-anchor="middle">no markers in the stem, or the</text>
    <text x="474" y="301" text-anchor="middle">options are not permutations of them</text>
    <text x="872" y="462" text-anchor="end">options name different sets</text>
    <text x="790" y="95" text-anchor="middle">question does not read as an ordering request</text>
  </g>
</svg>
<figcaption>Every path through <code>parse_order</code>. The event text is read from exactly one of two
places — the enumeration in the stem, or the names spelled out in the options — and each path carries a
validity check that can return no decomposition at all, which leaves the VLM's own answer untouched.</figcaption>
</figure>
"""


def span_panel():
    """Worked view of what the parser takes the event text to be: the raw span each marker delimits."""
    q = ("Arrange the following events from the video in the correct chronological order: "
         "(1)A white car drives by in the background; (2)A black car drives by in the background; "
         "(3)Two people walk by in the background; (4)The ball is kicked into the camera.")
    segs = re.findall(r"\((\d+)\)\s*(.+?)(?=\(\d+\)|$)", q, re.S)
    head = q[:q.index("(1)")]

    marked = f'<span class="drop">{esc(head)}</span>'
    for n, (k, v) in enumerate(segs):
        marked += (f'<span class="span s{n % 2}"><em class="marker">({esc(k)})</em>{esc(v)}</span>')

    rows = "".join(
        f'<tr><td class="num">({esc(k)})</td><td class="mono">{esc(repr(v))}</td>'
        f'<td>{esc(tidy(v))}</td></tr>' for k, v in segs)

    arrow_q = "Please identify the option that corresponds to the order of events as they occur in the video."
    arrow_opts = ["A. abseiling --> making jewelry --> milking cow --> cleaning toilet",
                  "B. making jewelry --> abseiling --> cleaning toilet --> milking cow",
                  "C. milking cow --> cleaning toilet --> abseiling --> making jewelry",
                  "D. cleaning toilet --> milking cow --> abseiling --> making jewelry"]
    splits = [[p.strip().lower() for p in re.split(r"\s*-+>\s*|→", strip_letter(c).rstrip(".")) if p.strip()]
              for c in arrow_opts]
    canonical = splits[0]
    shared = len({frozenset(s) for s in splits}) == 1

    opt_marked = "".join(
        f'<span class="span s{n % 2}">{esc(p)}</span>'
        + ('<em class="sepmark"> --&gt; </em>' if n < len(canonical) - 1 else '')
        for n, p in enumerate(canonical))
    split_rows = "".join(
        f'<tr><td class="num">{esc(c.strip()[0])}</td><td>'
        + ' <em class="sepmark">·</em> '.join(
            f'<span class="pill p{canonical.index(p)}">{esc(p)}</span>' for p in parts)
        + '</td></tr>'
        for c, parts in zip(arrow_opts, splits))
    id_rows = "".join(f'<tr><td class="num">{i+1}</td><td><span class="pill p{i}">{esc(p)}</span></td>'
                      f'<td class="mono">{esc(repr(p))}</td></tr>'
                      for i, p in enumerate(canonical))

    return f"""
<div class="measured">
  <h4>What the parser takes the event text to be</h4>
  <p class="note">Nothing inspects whether a captured piece describes an event. Once the separators
  match, the event is simply whatever text sits between them — the parser is cutting a string, not
  reading a question. Both shapes work this way; only the separator and the place it cuts differ.</p>

  <h5>Shape one — markers enumerate the events in the stem</h5>
  <p class="rx mono">re.findall(r"\\((\\d+)\\)\\s*(.+?)(?=\\(\\d+\\)|$)", question, re.S)</p>
  <div class="qspan">{marked}</div>
  <p class="note">Each event is the span running from its marker to the next one, and the last span runs
  to the end of the string — so anything trailing after the final event is swallowed into it. The
  instruction before the first marker is dropped, because the pattern only ever captures after a
  marker.</p>
  <table><thead><tr><th>marker</th><th>raw capture</th><th>after whitespace collapse and trailing
  <code>;.,</code> strip</th></tr></thead><tbody>{rows}</tbody></table>

  <h5>Shape two — the options spell the events out, the stem names none</h5>
  <p class="note">The stem here is <span class="quoted">{esc(arrow_q)}</span> — it enumerates nothing,
  so there is no span to cut in the question at all and the parser turns to the options.</p>
  <p class="rx mono">re.split(r"\\s*-+&gt;\\s*|→", option)&nbsp;&nbsp;# under 3 parts, re-split on , ; 、</p>
  <div class="qspan">{opt_marked}</div>
  <p class="note">Every option is cut the same way, and each piece is taken as an event name verbatim —
  lower-cased, but otherwise unexamined.</p>
  <table><thead><tr><th></th><th>pieces after the split</th></tr></thead>
  <tbody>{split_rows}</tbody></table>
  <p class="note" style="margin-top:16px">The four options {"name one identical set" if shared else
  "name different sets"}, which is the only validity check on this path: options naming different sets
  are not rearrangements of one thing and the row is refused. Ids are then handed out in the order the
  <em>first</em> option happens to list its pieces — nothing about the video or the question decides
  which event is number one.</p>
  <table><thead><tr><th>id</th><th>event</th><th>text handed to the encoder</th></tr></thead>
  <tbody>{id_rows}</tbody></table>
</div>
"""


LOCALISE_DIAGRAM = """
<figure class="fig">
<svg viewBox="0 0 990 470" role="img" width="990"
     aria-label="Localisation flow: each parsed event text is embedded whole by the Perception Encoder's
     text tower and compared against the video's cached frame embeddings; the argmax of each row gives
     the event's timestamp and the softmax of each z-scored row gives the distribution the gate reads.">
  <defs>
    <marker id="ah2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7"
            orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="currentColor"/></marker>
  </defs>
  <g fill="none" stroke="currentColor" stroke-width="1.4" opacity=".55">
    <rect x="40" y="18" width="270" height="72" rx="3"/>
    <rect x="40" y="128" width="270" height="52" rx="3"/>
    <rect x="680" y="18" width="270" height="72" rx="3"/>
    <rect x="680" y="128" width="270" height="52" rx="3"/>
    <rect x="110" y="352" width="350" height="86" rx="3"/>
    <rect x="530" y="352" width="350" height="86" rx="3"/>
  </g>
  <rect x="385" y="212" width="220" height="104" rx="4" fill="var(--stem-wash)"
        stroke="var(--stem)" stroke-width="1.3"/>
  <g stroke="var(--stem)" stroke-width=".8" opacity=".45">
    <line x1="385" y1="238" x2="605" y2="238"/><line x1="385" y1="264" x2="605" y2="264"/>
    <line x1="385" y1="290" x2="605" y2="290"/>
    <line x1="429" y1="212" x2="429" y2="316"/><line x1="473" y1="212" x2="473" y2="316"/>
    <line x1="517" y1="212" x2="517" y2="316"/><line x1="561" y1="212" x2="561" y2="316"/>
  </g>

  <g fill="none" stroke="currentColor" stroke-width="1.4">
    <line x1="175" y1="90" x2="175" y2="124" marker-end="url(#ah2)"/>
    <line x1="815" y1="90" x2="815" y2="124" marker-end="url(#ah2)"/>
    <polyline points="175,180 175,264 379,264" marker-end="url(#ah2)"/>
    <polyline points="815,180 815,264 611,264" marker-end="url(#ah2)"/>
    <polyline points="450,316 450,334 285,334 285,348" marker-end="url(#ah2)"/>
    <polyline points="540,316 540,334 705,334 705,348" marker-end="url(#ah2)"/>
  </g>

  <g font-family="IBM Plex Sans, sans-serif" fill="currentColor">
    <text x="56" y="42" font-size="13" font-weight="600">the parsed event texts</text>
    <text x="56" y="61" font-size="11.5" opacity=".72">each one embedded whole, exactly as parsed —</text>
    <text x="56" y="77" font-size="11.5" opacity=".72">no keywords pulled out, nothing split further</text>
    <text x="56" y="152" font-size="13" font-weight="600">PE-Core text tower</text>
    <text x="56" y="169" font-size="11.5" opacity=".72">frozen · 32-token context · one vector per event</text>

    <text x="696" y="42" font-size="13" font-weight="600">the video's frames</text>
    <text x="696" y="61" font-size="11.5" opacity=".72">sampled at 1 fps, then every second frame —</text>
    <text x="696" y="77" font-size="11.5" opacity=".72">one embedding per 2 seconds of video</text>
    <text x="696" y="152" font-size="13" font-weight="600">PE-Core image tower</text>
    <text x="696" y="169" font-size="11.5" opacity=".72">frozen · built once, then read from disk</text>

    <text x="495" y="196" font-size="12.5" text-anchor="middle" font-weight="600" fill="var(--stem)">cosine similarity, events × frames</text>

    <text x="126" y="378" font-size="13" font-weight="600">take the single best frame</text>
    <text x="126" y="397" font-size="11.5" opacity=".72">the argmax of the event's row is its timestamp.</text>
    <text x="126" y="413" font-size="11.5" opacity=".72">Deliberately top-1: averaging the relevance curve</text>
    <text x="126" y="429" font-size="11.5" opacity=".72">blurs the peak and localises worse.</text>

    <text x="546" y="378" font-size="13" font-weight="600">keep the whole row as well</text>
    <text x="546" y="397" font-size="11.5" opacity=".72">the row, z-scored then softmaxed, is a distribution</text>
    <text x="546" y="413" font-size="11.5" opacity=".72">over time. The gate reads these, not the argmax,</text>
    <text x="546" y="429" font-size="11.5" opacity=".72">to ask whether one event really precedes another.</text>
  </g>
</svg>
<figcaption>Localisation runs on the event text exactly as the decomposer produced it. Unlike the
retrieval path, which breaks a question into short sub-queries before searching, the ordering operator
issues one query per event and keeps it whole — so however the events are extracted, that text is what
the encoder has to match against a frame. The four chosen frames also yield <code>esim</code>, their
maximum pairwise similarity, which is how the operator knows when the events look too alike to
separate.</figcaption>
</figure>
"""


def render_trace(t):
    fam = t["family"] if t["family"] in ("named",) else "stem"
    dur = DURATIONS.get(t["video"], max(t["positions"].values()) * 1.1)
    ev = t["events"]
    ids = sorted(ev, key=int)

    opts = "".join(
        f'<li class="{"correct" if c.strip()[0] == t["gold"] else ""}">'
        f'<span class="letter">{esc(c.strip()[0])}</span>'
        f'{mark_o(strip_letter(c))}</li>' for c in t["candidates"])

    ev_rows = "".join(
        f'<tr><td class="num">{i}</td><td>{esc(ev[i])}</td>'
        f'<td class="num">{t["positions"][i]}s</td></tr>' for i in ids)

    marks = ""
    for i in ids:
        pct = 100 * t["positions"][i] / dur
        pct = min(max(pct, 1.5), 98.5)
        marks += (f'<span class="tl-cap" style="left:{pct}%">{esc(ev[i])[:22]}</span>'
                  f'<span class="tl-mark" style="left:{pct}%"></span>'
                  f'<span class="tl-dot" style="left:{pct}%"></span>')

    order_txt = " → ".join(esc(ev[str(i)]) for i in t["derived_order"])

    k_rows = "".join(
        f'<tr class="{"win" if L == t["grounded"] else ""}"><td class="num">{esc(L)}</td>'
        f'<td class="num">{"→".join(str(x) for x in t["orderings"][L])}</td>'
        f'<td class="num">{k}</td></tr>'
        for L, k in sorted(t["kendall"].items(), key=lambda kv: kv[1]))

    link_rows = ""
    for l in t["links"]:
        fail = l["p"] <= 0.5
        link_rows += (
            f'<div class="link"><span class="link-txt">{esc(ev[str(l["a"])])} '
            f'before {esc(ev[str(l["b"])])}</span>'
            f'<span class="bar{" fail" if fail else ""}"><i style="width:{l["p"]*100:.1f}%"></i></span>'
            f'<span class="link-p{" fail" if fail else ""}">{l["p"]:.3f}</span></div>')

    step_html = "".join(
        f'<div class="step"><div class="step-label"><b>{title}</b>regex</div>'
        f'<div class="step-body">{body}</div></div>' for title, body in parse_steps(t))
    perm_rows = "".join(
        f'<tr><td class="num">{esc(L)}</td><td class="num">'
        + " → ".join(f"{i} {esc(ev[str(i)])}" for i in seq) + '</td></tr>'
        for L, seq in t["orderings"].items())

    gate_note = (f'Weakest link <b>{t["link_min"]:.3f}</b> '
                 f'{"exceeds" if t["link_min"] > 0.5 else "falls below"} the 0.5 midpoint; '
                 f'smallest gap between localised events is {t["min_sep"]}s.')

    correct = t["final"] == t["gold"]
    return f"""
<article class="trace {fam}">
  <div class="trace-head">
    <h3>{esc(t["video"])}</h3>
    <span class="bench mono">MLVU · {"events named in options" if fam == "named" else "events enumerated in stem"}</span>
    <span class="verdict {"fired" if t["fired"] else "held"}">{"gate fired" if t["fired"] else "gate held"}</span>
  </div>

  <div class="step"><div class="step-label"><b>Question</b>input</div><div class="step-body">
    <p class="qtext">{mark_q(t["question"])}</p><ul class="opts">{opts}</ul></div></div>

  <div class="step"><div class="step-label"><b>Intent test</b>regex</div><div class="step-body">
    <p class="note">The stem matches <code>{esc(t["intent_match"])}</code>, so the question reads as an
    ordering request and the parser is allowed to run.</p></div></div>

  {step_html}

  <div class="step"><div class="step-label"><b>Parsed</b>result</div><div class="step-body">
    <p class="note">What the decomposer hands downstream: the event texts to ground, and each option as
    a permutation of their ids.</p>
    <table><thead><tr><th>option</th><th>ordering</th></tr></thead><tbody>{perm_rows}</tbody></table>
    </div></div>

  <div class="step"><div class="step-label"><b>Localise</b>frozen PE</div><div class="step-body">
    <p class="note">Each event's text is matched against the video's frame embeddings; its best frame
    becomes its timestamp.</p>
    <table><thead><tr><th>id</th><th>event text</th><th>localised at</th></tr></thead>
    <tbody>{ev_rows}</tbody></table>
    <div class="timeline">{marks}<span class="tl-axis"></span>
      <span class="tl-end" style="left:0">0s</span>
      <span class="tl-end" style="right:0">{dur:.0f}s</span></div>
    <p class="note">Mutual visual similarity of the four chosen frames
    <code>esim = {t["esim"]:.3f}</code>{" — the events look nearly alike to the encoder." if t["esim"] > 0.8 else " — the events look clearly distinct."}</p>
    </div></div>

  <div class="step"><div class="step-label"><b>Sort &amp; match</b>code</div><div class="step-body">
    <p class="note">Sorting by timestamp gives {order_txt}. Each option is scored by how many pairs it
    disagrees with.</p>
    <table><thead><tr><th>option</th><th>ordering</th><th>discordant pairs</th></tr></thead>
    <tbody>{k_rows}</tbody></table></div></div>

  <div class="step"><div class="step-label"><b>Gate</b>code</div><div class="step-body">
    <p class="note">Every adjacent pair of the derived order must be more likely than not in that
    order. The tick marks the 0.5 midpoint.</p>
    <div class="links">{link_rows}</div>
    <p class="note">{gate_note}</p></div></div>

  <div class="step"><div class="step-label"><b>Outcome</b></div><div class="step-body">
    <div class="outcome">
      <div><span>VLM answer</span><b>{esc(t["holistic"])}</b></div>
      <div><span>grounded</span><b>{esc(t["grounded"])}</b></div>
      <div><span>gold</span><b>{esc(t["gold"])}</b></div>
      <div><span>returned</span><b class="{"ok" if correct else "no"}">{esc(t["final"])}</b></div>
    </div>
    <p class="note" style="margin-top:10px">{
      "The grounded order overrode a wrong VLM answer." if t["fired"] and correct else
      "The grounded order matched the gold option, but the weakest link fell below the midpoint, so the wrong VLM answer was kept."
      if not t["fired"] and t["grounded"] == t["gold"] and not correct else
      "The gate held and the VLM answer stood."}</p></div></div>
</article>"""


def main():
    rows = collect()
    traces = json.load(open(os.path.join(HERE, "traces.json")))
    ml = [r for r in rows if r["b"] == "mlvu"]
    vm = [r for r in rows if r["b"] == "videomme"]
    vm_parsed = [r for r in vm if r["f"] != "unparsed"]
    stems = Counter(r["q"].split(":")[0].strip() if ":" in r["q"] else r["q"].strip() for r in ml)

    LABELS = {"mlvu-stem": "MLVU · events in the stem", "mlvu-named": "MLVU · events in the options",
              "videomme-stem": "VideoMME · events in the stem",
              "videomme-named": "VideoMME · events in the options"}
    tok_rows = "".join(
        f'<tr><td>{LABELS.get(k, k)}</td><td class="num">{s["n"]}</td>'
        f'<td class="num">{s["median"]}</td><td class="num">{s["max"]}</td>'
        f'<td class="num">{s["capped"]}</td></tr>'
        for k, s in sorted(token_stats(rows).items()))

    trace_html = "".join(render_trace(t) for t in traces)
    payload = [{"b": r["b"], "v": r["v"], "q": r["q"], "c": r["c"], "a": r["a"], "f": r["f"]}
               for r in rows]

    doc = f"""<title>Ordering Question Anatomy</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Serif:wght@500;600&display=swap">
<style>{CSS}</style>
<div class="wrap">
<header>
  <p class="eyebrow">MLVU · VideoMME — temporal ordering</p>
  <h1>What the ordering questions look like, and what the operator does with them</h1>
  <p class="lede">Every ordering question in both benchmarks, the option formats the decomposer has to
  read, and two complete traced runs of the deployed operator with its real localisations and gate
  values.</p>
  <div class="stats">
    <div class="stat"><b>{len(ml)}</b><span>MLVU ordering questions</span></div>
    <div class="stat"><b>{len(vm)}</b><span>VideoMME with ordering intent</span></div>
    <div class="stat"><b>{len(ml) + len(vm_parsed)}</b><span>the parser can read</span></div>
    <div class="stat"><b>{len(vm) - len(vm_parsed)}</b><span>it declines, all VideoMME</span></div>
  </div>
</header>

<section>
  <div class="section-head"><h2>How the events are read out of the text</h2>
  <p>utils/event_order/decompose.py</p></div>
  {DIAGRAM}
  {span_panel()}
</section>

<section>
  <div class="section-head"><h2>What the parsed events are then matched against</h2>
  <p>utils/event_order/localize.py</p></div>
  {LOCALISE_DIAGRAM}
  <div class="measured">
    <h4>Do the event texts fit the encoder?</h4>
    <p class="note">The text tower truncates at 32 tokens, so a long event description could silently
    lose its tail. Measured over every parsed event, it does not: only three events in either benchmark
    reach the cap, all of them in VideoMME. The stem-enumerated events are three times longer than the
    named ones, but that is a difference in how much detail they carry, not in what the encoder sees.</p>
    <table><thead><tr><th>group</th><th>events</th><th>median tokens</th><th>longest</th>
    <th>at the 32-token cap</th></tr></thead><tbody>{tok_rows}</tbody></table>
  </div>
</section>

<section>
  <div class="section-head"><h2>Two traced runs</h2>
  <p>real values, from the cached frame index</p></div>
  {trace_html}
</section>

<section>
  <div class="section-head"><h2>Every ordering question</h2>
  <p>correct option highlighted</p></div>
  <div class="legend">
    <span><i style="background:var(--stem)"></i>events enumerated in the question stem</span>
    <span><i style="background:var(--named)"></i>events named inside the options</span>
    <span><i style="background:var(--unparsed)"></i>parser declines</span>
  </div>
  <div class="controls">
    <button class="chip" data-k="b" data-v="all" aria-pressed="true">Both</button>
    <button class="chip" data-k="b" data-v="mlvu" aria-pressed="false">MLVU</button>
    <button class="chip" data-k="b" data-v="videomme" aria-pressed="false">VideoMME</button>
    <span class="sep"></span>
    <button class="chip" data-k="f" data-v="all" aria-pressed="true">All shapes</button>
    <button class="chip" data-k="f" data-v="stem" aria-pressed="false">Stem</button>
    <button class="chip" data-k="f" data-v="named" aria-pressed="false">Named</button>
    <button class="chip" data-k="f" data-v="unparsed" aria-pressed="false">Declined</button>
    <input type="search" id="q" placeholder="Search questions and options" aria-label="Search questions and options">
    <span class="tally" id="tally"></span>
  </div>
  <div class="rows" id="rows"></div>
</section>

<footer>
  Questions from <code>data/MLVU/MLVU/json/5_order.json</code> and the VideoMME release parquet, via
  <code>utils.data</code>. Shape labels and parses from
  <code>utils.event_order.decompose.parse_order</code>; traces from
  <code>utils.event_order</code> localise / aggregate / gate over the cached
  <code>graphs/pe_index/PE-Core-L14-336</code> embeddings.
</footer>
</div>

<script>
const DATA = {json.dumps(payload, ensure_ascii=False)};
const esc = s => String(s).replace(/[&<>"]/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[c]));
const markQ = s => esc(s).replace(/\\((\\d+)\\)/g, '<em class="tok">($1)</em>')
                         .replace(/\\(([a-e])\\)/g, '<em class="tok">($1)</em>')
                         .replace(/([\\u2460-\\u2469])/g, '<em class="tok">$1</em>');
const markO = s => esc(s).replace(/--&gt;/g, '<em class="tok">--&gt;</em>')
                         .replace(/(?<!-)-&gt;/g, '<em class="tok">-&gt;</em>');
const LABEL = {{stem:'stem', named:'named', unparsed:'declined'}};
const state = {{b:'all', f:'all'}};
let term = '';

function render() {{
  const t = term.trim().toLowerCase();
  const shown = DATA.filter(r =>
    (state.b === 'all' || r.b === state.b) &&
    (state.f === 'all' || r.f === state.f) &&
    (!t || r.q.toLowerCase().includes(t) || r.c.some(c => c.toLowerCase().includes(t))));
  document.getElementById('tally').textContent = shown.length + ' / ' + DATA.length;
  document.getElementById('rows').innerHTML = shown.map(r => {{
    const opts = r.c.map(c => {{
      const letter = c.trim()[0];
      const body = c.replace(/^[A-D]\\.\\s*/, '');
      return '<li class="' + (letter === r.a ? 'correct' : '') + '">' +
             '<span class="letter">' + esc(letter) + '</span>' + markO(body) + '</li>';
    }}).join('');
    return '<article class="row ' + r.f + '">' +
      '<div class="row-head"><span class="bench">' + r.b + '</span>' +
      '<span class="vid">' + esc(r.v) + '</span>' +
      '<span class="tag">' + LABEL[r.f] + '</span></div>' +
      '<p class="q">' + markQ(r.q) + '</p><ul class="opts">' + opts + '</ul></article>';
  }}).join('');
}}

document.querySelectorAll('.chip').forEach(b => b.addEventListener('click', () => {{
  state[b.dataset.k] = b.dataset.v;
  document.querySelectorAll('.chip[data-k="' + b.dataset.k + '"]').forEach(x =>
    x.setAttribute('aria-pressed', String(x === b)));
  render();
}}));
document.getElementById('q').addEventListener('input', e => {{ term = e.target.value; render(); }});
render();
</script>
"""
    with open(OUT, "w") as f:
        f.write(doc)
    print(f"[done] {OUT}  ({len(doc)/1024:.0f} KB; mlvu {len(ml)}, videomme {len(vm)} "
          f"({len(vm_parsed)} parsed))")


if __name__ == "__main__":
    main()
