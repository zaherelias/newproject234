"""Build the standalone Netlify site from site/ into dist/.

site/index.html is written for Claude Artifacts, which wraps the page in a
<!doctype html> skeleton at publish time. For Netlify we add that skeleton here.
"""
import pathlib
import shutil

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "site"
OUT = ROOT / "dist"

if OUT.exists():
    shutil.rmtree(OUT)
shutil.copytree(SRC, OUT)

page = (SRC / "index.html").read_text(encoding="utf-8")
page = page.replace('<meta name="claude:viewport-fit-sides" content="cover">\n', "")
head, sep, rest = page.partition("</style>\n")
if not sep:
    raise SystemExit("site/index.html: expected a </style> line ending the head section")

(OUT / "index.html").write_text(
    "<!doctype html>\n<html lang=\"en\">\n<head>\n"
    "<meta charset=\"utf-8\">\n"
    "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1, viewport-fit=cover\">\n"
    "<style>:root{padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}</style>\n"
    + head + sep + "</head>\n<body>\n" + rest + "\n</body>\n</html>\n",
    encoding="utf-8",
)
print(f"Built {OUT / 'index.html'}")
