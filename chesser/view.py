"""A self-contained HTML page for a convert output: hover a board for its game, click to open it on lichess."""

import base64
import html
import json
from pathlib import Path

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
  html, body { margin: 0; background: #111; color: #eee; font: 14px system-ui, sans-serif; }
  #stage { position: relative; display: block; width: 100%; max-width: calc(100vh * __ASPECT__); margin: 0 auto; }
  #stage img { display: block; width: 100%; }
  #cells { position: absolute; inset: 0; display: grid;
           grid-template-columns: repeat(__COLS__, 1fr); grid-template-rows: repeat(__ROWS__, 1fr); }
  #cells a { box-sizing: border-box; display: block; }
  #cells a:hover { outline: 2px solid #fff; outline-offset: -2px; background: rgba(255,255,255,.12); }
  #tip { position: fixed; z-index: 2; pointer-events: none; display: none; width: 232px; padding: 10px;
         background: rgba(20,20,20,.94); border: 1px solid #444; border-radius: 8px; box-shadow: 0 6px 24px #000a; }
  #tip .mini { display: grid; grid-template-columns: repeat(8, 1fr); width: 212px; height: 212px; margin-bottom: 8px; }
  #tip .mini span { display: flex; align-items: center; justify-content: center; font-size: 22px; line-height: 1; }
  #tip .l { background: #b9b9b9; color: #000; } #tip .d { background: #6c6c6c; color: #000; }
  #tip b { display: block; } #tip small { color: #aaa; }
  #tip .tag { color: #7fd07f; } #tip .gen { color: #e0b060; }
</style></head><body>
<div id="stage"><img src="data:__MIME__;base64,__IMAGE__" alt=""><div id="cells"></div></div>
<div id="tip"></div>
<script>
const DATA = __DATA__;
const GLYPH = { K:"♔",Q:"♕",R:"♖",B:"♗",N:"♘",P:"♙",k:"♚",q:"♛",r:"♜",b:"♝",n:"♞",p:"♟" };
const cells = document.getElementById("cells"), tip = document.getElementById("tip");
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));

function mini(fen) {
  let out = "", rank = 0;
  for (const row of fen.split(" ")[0].split("/")) {
    let file = 0;
    for (const ch of row) {
      const n = /\\d/.test(ch) ? +ch : 1;
      for (let i = 0; i < n; i++, file++)
        out += `<span class="${(rank + file) % 2 ? "d" : "l"}">${/\\d/.test(ch) ? "" : GLYPH[ch]}</span>`;
    }
    rank++;
  }
  return `<div class="mini">${out}</div>`;
}

function link(b) {
  return b.game ? b.game.url : "https://lichess.org/analysis/" + b.fen.replace(/ /g, "_");
}

function info(b) {
  const g = b.game;
  if (!g) return `<b class="gen">Generated position</b><small>legal, not from a real game</small>`;
  return `<b>${esc(g.White)} <small>(${esc(g.WhiteElo)})</small></b><b>${esc(g.Black)} <small>(${esc(g.BlackElo)})</small></b>` +
         `<small>${esc(g.Event)} · ${esc(g.UTCDate)} · result ${esc(g.Result)}<br>move ${Math.ceil(g.ply / 2)} · click to replay on lichess.org</small>`;
}

for (const b of DATA.boards) {
  const a = document.createElement("a");
  a.href = link(b); a.target = "_blank"; a.rel = "noopener";
  a.style.gridColumn = b.col + 1; a.style.gridRow = b.row + 1;
  a.onmousemove = e => {
    tip.innerHTML = mini(b.fen) + info(b);
    tip.style.display = "block";
    const x = e.clientX + 18, y = e.clientY + 18;
    tip.style.left = Math.min(x, innerWidth - tip.offsetWidth - 8) + "px";
    tip.style.top = Math.min(y, innerHeight - tip.offsetHeight - 8) + "px";
  };
  a.onmouseleave = () => { tip.style.display = "none"; };
  cells.appendChild(a);
}
</script></body></html>
"""


def build_page(png_path, json_path, title=None):
    png_path = Path(png_path)
    data = json.loads(Path(json_path).read_text())
    cols, rows = data["boards_wide"], data["boards_high"]
    image = base64.b64encode(png_path.read_bytes()).decode()
    # Board cells are equal slices of the image, so only the aspect ratio is needed.
    from PIL import Image
    with Image.open(png_path) as im:
        w, h = im.size
    page = PAGE
    for key, value in {
        "__TITLE__": html.escape(title or png_path.stem),
        "__ASPECT__": f"{w / h:.5f}",
        "__COLS__": str(cols),
        "__ROWS__": str(rows),
        "__MIME__": "image/png",
        "__IMAGE__": image,
        "__DATA__": json.dumps(data).replace("</", "<\\/"),
    }.items():
        page = page.replace(key, value)
    return page
