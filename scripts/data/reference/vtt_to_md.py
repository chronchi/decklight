#!/usr/bin/env python3
"""YouTube auto-caption .vtt (+ yt-dlp .info.json) -> a readable Markdown transcript with a [mm:ss] mark per paragraph.

Auto captions repeat each line across cues (rolling captions); this keeps every new word once, then groups the text
into ~30 s paragraphs. Source: `uvx yt-dlp --skip-download --write-auto-subs --sub-langs en --write-info-json`.

    python3 scripts/data/reference/vtt_to_md.py data/cache/yt/<id>.en.vtt data/cache/yt/<id>.info.json docs/reference/joshua-schmidt/<slug>.md
"""
import json, re, sys

def ts(s):
    h, m, x = s.split(":"); return int(h) * 3600 + int(m) * 60 + float(x)

def words(vtt):
    out, seen_end = [], 0.0
    for block in open(vtt, encoding="utf-8").read().split("\n\n"):
        m = re.search(r"(\d+:\d+:\d+\.\d+) --> (\d+:\d+:\d+\.\d+)", block)
        if not m:
            continue
        t0 = ts(m.group(1))
        for line in block.splitlines()[1:]:
            if "-->" in line or "<" not in line:
                continue  # rolling captions: only lines with word timings (<c>) are new text
            for t, w in re.findall(r"(?:<(\d+:\d+:\d+\.\d+)>)?(?:<c>)?\s*([^<\s]+)\s*(?:</c>)?", line):
                if w:
                    out.append((ts(t) if t else t0, w))
    return out

def main():
    vtt, info, dst = sys.argv[1:4]
    meta = json.load(open(info, encoding="utf-8"))
    ws = words(vtt)
    if not ws:
        sys.exit(f"{vtt}: no words parsed")
    paras, cur, start = [], [], ws[0][0]
    for t, w in ws:
        if cur and t - start >= 30 and cur[-1][-1:] not in ("-",):
            paras.append((start, " ".join(cur))); cur, start = [], t
        cur.append(w)
    paras.append((start, " ".join(cur)))
    hdr = [f"# {meta['title']}", "",
           f"- Channel: {meta.get('channel')} · uploaded {meta.get('upload_date')} · {meta.get('duration_string')}",
           f"- Source: https://www.youtube.com/watch?v={meta['id']}",
           "- Transcript: YouTube automatic captions (English), de-duplicated by scripts/data/reference/vtt_to_md.py. Card names"
           " are often misheard; check them against the card database before quoting.", ""]
    body = [f"[{int(t)//60:02d}:{int(t)%60:02d}] {p}" for t, p in paras]
    open(dst, "w", encoding="utf-8").write("\n".join(hdr) + "\n" + "\n\n".join(body) + "\n")
    print(f"{dst}: {len(ws)} words, {len(paras)} paragraphs")

if __name__ == "__main__":
    main()
