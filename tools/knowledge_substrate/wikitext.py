"""The text of a Wikipedia article, with what its boxes, tables and templates say.

Wikipedia keeps much of what it knows outside its sentences. A person's
birthday, a ship's length and the winner of a match stand in a fact box, in a
table or inside ``{{...}}``. A reader that throws those away leaves "long and
wide" where the page says "110 m long and 12 m wide", and loses every fact
that only a table has.

A box becomes "birth place: Lyon; occupation: painter". A row of a table
becomes "Year: 1999; Film: ...; Result: Won", under the heading it stands
below. A template in a sentence becomes the words it shows.

Wikipedia has several hundred thousand templates, so there is no list of them
here. What one shows is told from how it is given what it is given. The few
that are named work otherwise: they are citations and notes to editors, or
they do something to what they are given (a date, a measurement, a fraction).
"""
from __future__ import annotations

import html
import re
from collections.abc import Callable
from datetime import date

#: How many words of a fact box go in one paragraph. An ordinary paragraph of an article has about this many.
_BOX_WORDS = 80

_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_NOT_READ = re.compile(r"<(ref|gallery|timeline|imagemap|score|syntaxhighlight|source|templatestyles|section|indicator)\b(?:[^>]*/>|[^>]*>.*?</\1\s*>)", re.DOTALL | re.I)
_MATH = re.compile(r"<(math|chem|ce)\b[^>/]*>(.*?)</\1>", re.DOTALL | re.I)
# A link or a template that holds no other. A lone bracket may stand in either ("[[...|K2[PtCl4]]]", "{{math|{0, 1} }}").
_INNERMOST = re.compile(r"\[\[(?P<link>(?:[^\[\]{}]|\[(?!\[)|\](?!\])|\](?=\]\](?!\]))|\{(?!\{)|\}(?!\}))*)\]\]"
                        r"|\{\{(?P<template>(?:[^\[\]{}]|\{(?!\{)|\}(?!\})|\}(?=\}\}(?!\}))|\[(?!\[)|\](?!\]))*)\}\}")
_NOT_A_PAGE = re.compile(r"\s*:?(?:file|image|category|media)\s*:", re.I)
_OUTSIDE_LINK = re.compile(r"\[(?:https?:)?//[^\s\]]+[ \t]*([^\]\n]*)\]")
_TABLE = re.compile(r"^[ \t:*]*\{\|((?:(?!^[ \t:*]*\{\|).)*?)^[ \t]*\|\}", re.DOTALL | re.MULTILINE)
#: Rows of a table that a template opened, so that the page itself has no "{|" for them.
_ROWS = re.compile(r"(?:^[ \t]*[|!][^\n]*\n?)+", re.MULTILINE)
_HEADING = re.compile(r"^=+[ \t]*(.*?)[ \t]*=+[ \t]*$", re.MULTILINE)
_RAISED = re.compile(r"<sup\b[^>]*>\s*([-+−–]?\s*[\d.]+|[-+−–]|[a-z])\s*</sup>", re.I)
_BREAK = re.compile(r"<br\s*/?>|</(?:p|div|li)>", re.I)
_TAG = re.compile(r"</?[a-zA-Z][^<>]*>")
_NAMED = re.compile(r"\s*([^=|<>\n\[\]{}]{0,60}?)\s*=(.*)", re.DOTALL)

# Marks that stand for a character of the page while it is read, and are none of its own.
_PIPE, _BOX, _MATH_MARK, _EQUALS, _ROW = "\x01", "\x02", "\x03", "\x04", "\x05"

_CHARACTERS = {
    "'": "'", "'s": "'s", "=": _EQUALS, "!": _PIPE, "-'": "'", "\"'": "\"'", "'\"": "'\"", "snd": " – ", "spnd": " – ", "spaced ndash": " – ", "ndash": "–",
    "en dash": "–", "mdash": "—", "em dash": "—", "spaced mdash": " — ", "nbsp": " ", "spaces": " ", "space": " ", "thinsp": " ", "zwsp": "", "·": " · ",
    "dot": " · ", "middot": " · ", "bull": " • ", "bullet": " • ", "•": " • ", ",": ", ", "comma": ",", "times": "×", "x": "×", "minus": "−", "pi": "π",
    "number sign": "#", "pound": "£", "euro": "€", "degree": "°", "ellipsis": "...", "(": "{", ")": "}",
}
#: Sources, notes to editors and pointers to other pages. They say nothing of the subject.
_ABOUT_THE_PAGE = re.compile(
    r"(?:sfn|harv|efn|refn|ref|cite|citation|rp$|r$|note|notelist|reflist|webarchive|short desc|use [a-z]+ (?:dates|english|spelling)|engvar|main$|see also|further|about$|for$|for |"
    r"other uses|redirect|distinguish|hatnote|portal|commons|wikisource|wiktionary|sister|authority control|defaultsort|coord|anchor|clear|toc|cn$|fact$|"
    r"citation needed|page needed|clarify|when$|who$|which$|by whom|dubious|better source|failed ver|unreferenced|more citations|refimprove|multiple issues|"
    r"update|expand|cleanup|orphan|primary|notability|pp[- ]|good article|featured|italic title|displaytitle|lowercase|external|official (?:website|url)|imdb|"
    r"party (?:color|shading)|colou?r box|dead link|cbignore|subscription|open access|in lang|ipa|respell|pronunciation|audio|listen|location map|"
    r"increase$|decrease$|steady$|age$|age in (?!years and days$)|inflation|flatlist end|end|div col|col[- ]|image|multiple image|#|formatnum:|pagename|currentyear|sort under|"
    r"stub|.* stub$|.*-stub$|bots$|nobots$)", re.I)
_SHOWN_BY_ITS_NAME = {"yes": "Yes", "yes2": "Yes", "no": "No", "no2": "No", "won": "Won", "nom": "Nominated", "nominated": "Nominated", "lost": "Lost", "pending": "Pending",
                      "n/a": "N/A", "na": "N/A", "checkmark": "Yes", "check": "Yes", "tick": "Yes", "ya": "Yes", "xmark": "No", "cross": "No", "na2": "N/A",
                      "present": "present", "tba": "TBA", "tbd": "TBD", "unknown": "Unknown", "sold out": "Sold out", "active": "Active", "win": "Win", "loss": "Loss",
                      "draw": "Draw", "gold": "Gold", "silver": "Silver", "bronze": "Bronze", "gold1": "Gold", "silver2": "Silver", "bronze3": "Bronze"}
_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")
_BETWEEN = {"to": "to", "-": "–", "–": "–", "and": "and", "or": "or", "by": "by", "x": "×", "×": "×", "+/-": "±", "±": "±", "and(-)": "and", "to(-)": "to", "*": "×", "e": "e"}
_NUMBER = re.compile(r"[-−+~]?[\d.,]+(?:[/+][\d/.]+)?(?:e[-+]?\d+)?$", re.I)
_LOOKS = re.compile(r"#[0-9a-f]{3,8}$|\d*\.?\d+(?:px|em|%)$|(?:left|right|center|none|top|bottom)$|[a-z-]+:[^ ].*;?$|(?:x?\d+px)$|[\w .,()'-]+\.(?:jpe?g|png|svg|gif|tiff?|ogg|oga|webm|webp|pdf)$|(?:https?:)?//\S+$", re.I)
_HOW_IT_LOOKS = re.compile(r"(?:image|img|photo|logo|map|flag|signature|alt|caption|colou?r|style|width|height px|size|align|bg|background|border|class|id|url|website|"
                           r"access-?date|archive|ref|refs|references|footnotes|nocat|module|embed|child|coordinates?|coord|pushpin|label position|df|mf|state|float|name ?list|"
                           r"zoom|frame|mapframe|qid|qualifier|autocat|italic title)(?:[ _-].*|\d*)$|.*[ _](?:image|size|alt|caption|colou?r|style|width|map|url|ref|footnotes|logo|link|align)\d*$", re.I)


def _day(parts: list[str]) -> str:
    """"28 March 1952" of ["1952", "3", "28"]; as much of it as is given."""
    year, *rest = parts
    if rest and rest[0].isdigit() and 1 <= int(rest[0]) <= 12:
        month = _MONTHS[int(rest[0]) - 1]
        return f"{int(rest[1])} {month} {year}" if len(rest) > 1 and rest[1].isdigit() else f"{month} {year}"
    return year


def _dated(given: list[str], _named: dict[str, str]) -> str:
    return _day(given[:3]) if given and re.fullmatch(r"\d{3,4}", given[0]) else (given[0] if given else "")


def _measured(given: list[str], _named: dict[str, str]) -> str:
    """"5 to 10 km" of a {{convert|5|to|10|km|mi}}: what was measured, and none of what it is turned into."""
    said: list[str] = []
    a_unit_is_due = False
    for part in given:
        if _NUMBER.match(part):
            said.append(part)
            a_unit_is_due = True
        elif part in _BETWEEN and a_unit_is_due:
            said.append(_BETWEEN[part])
        elif a_unit_is_due:
            said.append(part)
            a_unit_is_due = False
        else:
            break
    return " ".join(said)


def _a_height(given: list[str], named: dict[str, str]) -> str:
    return " ".join(f"{named[unit]} {unit}" for unit in ("m", "cm", "ft", "in", "kg", "lb", "st") if named.get(unit)) or _measured(given, named)


def _a_value(given: list[str], named: dict[str, str]) -> str:
    power, unit = named.get("e", ""), named.get("u") or named.get("ul") or ""
    return "±".join(given[:2]) + (f"×10^{power}" if power else "") + (f" {unit}" if unit else "")


def _a_source(_given: list[str], named: dict[str, str]) -> str:
    """A book or a paper in a list of works. One in a <ref> was taken out before this."""
    who = named.get("last") or named.get("last1") or named.get("author") or named.get("author1") or ""
    first = named.get("first") or named.get("first1") or ""
    where = named.get("journal") or named.get("magazine") or named.get("newspaper") or named.get("work") or named.get("publisher") or ""
    title = named.get("title") or named.get("chapter") or ""
    return ". ".join(part for part in (f"{first} {who}".strip(), title, ", ".join(p for p in (where, named.get("year") or named.get("date") or "") if p)) if part) if title else ""


def _nth(n: int) -> Callable[[list[str], dict[str, str]], str]:
    return lambda given, named: given[n] if -len(given) <= n < len(given) else (given[-1] if given else "")


def _joined(by: str) -> Callable[[list[str], dict[str, str]], str]:
    return lambda given, named: by.join(part for part in given if part)


def _an_age(given: list[str], _named: dict[str, str]) -> str:
    """"71 years, 261 days" of the two days it lies between."""
    try:
        born, then = date(*map(int, given[:3])), date(*map(int, given[3:6]))
        years = then.year - born.year - ((then.month, then.day) < (born.month, born.day))
        return f"{years} years, {(then - born.replace(year=born.year + years)).days} days"
    except (TypeError, ValueError):
        return ""


def _glossed(given: list[str], _named: dict[str, str]) -> str:
    said = [part for part in given if part]
    return f"{said[0]} ({', '.join(said[1:3])})" if len(said) > 1 else "".join(said)


_WORKED: dict[str, Callable[[list[str], dict[str, str]], str]] = {
    **dict.fromkeys(("convert", "cvt", "conv", "convertsp"), _measured), **dict.fromkeys(("height", "weight"), _a_height), "val": _a_value,
    **dict.fromkeys(("lang", "langx", "transliteration", "transl", "translit", "sort", "legend", "legend2", "color", "colour", "font color", "fontcolor", "bg", "resize"), _nth(1)),
    **dict.fromkeys(("ill", "interlanguage link", "abbr", "tooltip", "url", "vanchor", "visible anchor", "hover title", "abbrlink", "flagicon", "small", "nowrap", "nihongo2"), _nth(0)),
    **dict.fromkeys(("ubl", "unbulleted list", "hlist", "plainlist", "plain list", "flatlist", "bulleted list", "cslist", "comma separated entries", "indented plainlist"), _joined(", ")),
    **dict.fromkeys(("frac", "sfrac", "fraction", "rating", "tfrac"), _joined("/")), **dict.fromkeys(("chem", "su", "element", "bracket", "bra", "ket"), _joined("")),
    **dict.fromkeys(("reign", "reign-", "ndash range", "mlbyy", "date range"), _joined("–")), "nihongo": _glossed, "ayd": _an_age, "age in years and days": _an_age, "sortname": lambda given, named: " ".join(given[:2]),
    **dict.fromkeys(("circa", "c.", "ca"), lambda given, named: "c. " + "–".join(given)), **dict.fromkeys(("floruit", "fl."), lambda given, named: "fl. " + "–".join(given)),
    "sqrt": lambda given, named: f"√({given[0]})" if given else "", "radic": lambda given, named: f"√({given[0]})" if given else "",
    **dict.fromkeys(("sup", "e", "10^"), lambda given, named: f"^{given[-1]}" if given else ""), "sub": _joined(""),
}


def _what_a_template_shows(inside: str) -> str:
    name, _, rest = inside.partition("|")
    as_written = " ".join(name.replace("_", " ").split())
    name = as_written.lower()
    if name in _CHARACTERS and not rest:
        return _CHARACTERS[name]
    given: list[str] = []
    named: dict[str, str] = {}
    for part in rest.split("|") if rest else ():
        hit = _NAMED.fullmatch(part)
        if hit is None:
            given.append(part.strip())
        elif hit[1].isdigit():
            given.append(hit[2].strip())
        elif value := hit[2].strip():
            named[" ".join(hit[1].replace("_", " ").split()).lower()] = value
    if name.startswith(("cite ", "citation")) and named.get("title"):
        return _said_in_a_line(_a_source(given, named))
    if _ABOUT_THE_PAGE.match(name):
        return ""
    if name in _SHOWN_BY_ITS_NAME:
        return next((part for part in given if part), _SHOWN_BY_ITS_NAME[name])
    if name in _WORKED:
        return _said_in_a_line(_WORKED[name](given, named))
    if re.search(r"\b(?:date|year|as of|dts)\b", name) and given and given[0]:
        return ("As of " if name == "as of" else "") + _dated(given, named)
    shown = [part for part in given if part and not _LOOKS.fullmatch(part)]
    facts = [(key, _said_in_a_line(value)) for key, value in named.items() if not _HOW_IT_LOOKS.match(key) and not _LOOKS.fullmatch(value)]
    facts = [(key, value) for key, value in facts if value and value.lower() not in ("yes", "no", "y", "n", "on", "off", "auto")]
    if facts and len(facts) > 2 * len(shown):
        return f"\n{_BOX}" + "; ".join(f"{key}: {value}" for key, value in facts) + f"{_BOX}\n"
    # {{USS|Enterprise}} shows its own name before what it is given.
    prefix = [as_written] if shown and re.fullmatch(r"[A-Z]{2,4}", as_written) else []
    return _said_in_a_line(" ".join([*prefix, *shown]))


def _said_in_a_line(value: str) -> str:
    """What stands in a cell or a field, in one line: its list items and line breaks as commas, and a box within it opened."""
    value = _BREAK.sub("\n", value.replace(_BOX, "\n"))
    lines = [line.strip().lstrip("*#:;").strip(" ,") for line in value.split("\n")]
    return ", ".join(line for line in lines if line)


def _what_it_shows(hit: re.Match[str]) -> str:
    """The words of a link or a template that holds no other."""
    if (link := hit["link"]) is None:
        words = _what_a_template_shows(hit["template"])
    else:
        words = "" if _NOT_A_PAGE.match(link) else link.rpartition("|")[2]
    # In a table "|-" and "|+" begin something, and a cell that holds -0.6 does not.
    return " " + words if words[:1] in ("+", "-", "}", "!") else words


def _cell(written: str) -> tuple[str, int, int]:
    """What a cell says, and how many rows and columns it covers. What stands before a lone pipe is how it looks."""
    before, pipe, said = written.partition("|")
    if not pipe or "\n" in before.strip():
        before, said = "", written

    def covers(which: str) -> int:
        hit = re.search(which + r"\s*=\s*[\"']?\s*(\d+)", before, re.I)
        return min(200, max(1, int(hit[1]))) if hit else 1

    return _said_in_a_line(_TAG.sub("", _BREAK.sub("\n", said)).replace(_PIPE, " ").replace(_ROW, " ")), covers("rowspan"), covers("colspan")


def _rows_of(table: str) -> tuple[str, list[list[tuple[str, bool]]]]:
    """The caption of a table, and its rows with every cell that covers several of them said in each. A cell is (words, is a heading)."""
    caption = ""
    rows: list[list[tuple[str, bool]]] = []
    still: dict[int, tuple[int, str, bool]] = {}  # column -> (rows left, words, is a heading)
    for part in re.split(r"^[ \t]*\|-[^\n]*$", table, flags=re.MULTILINE):
        cells: list[tuple[str, bool]] = []
        for line in re.split(r"\n[ \t]*(?=[|!])", "\n" + part.strip()):
            line = line.strip()
            if line.startswith("|+"):
                caption = _cell(line[2:])[0]
            elif line.startswith("!"):
                cells += [(one, True) for one in re.split(r"!!|\|\|", line[1:])]
            elif line.startswith("|"):
                cells += [(one, False) for one in line[1:].split("||")]
        row: list[tuple[str, bool]] = []

        def kept_from_above(row: list[tuple[str, bool]] = row) -> None:
            while (held := still.get(len(row))) is not None:
                left, words, heading = held
                if left > 1:
                    still[len(row)] = (left - 1, words, heading)
                else:
                    del still[len(row)]
                row.append((words, heading))

        for written, heading in cells:
            kept_from_above()
            words, down, across = _cell(written)
            for _ in range(across):
                if down > 1:
                    still[len(row)] = (down - 1, words, heading)
                row.append((words, heading))
        if cells:
            kept_from_above()
            rows.append(row)
    return caption, rows


def _what_a_table_says(table: str) -> str:
    caption, rows = _rows_of(table)
    heads: list[str] = []
    said: list[str] = []
    for row in rows:
        if sum(heading for _words, heading in row) > len(row) / 2 and len(row) > 1:
            # A second line of headings under the first divides what the first one names.
            if heads and not said and len(heads) == len(row):
                heads = [" ".join(dict.fromkeys(part for part in (above, words) if part)) for above, (words, _h) in zip(heads, row, strict=True)]
            else:
                heads = [words for words, _h in row]
            continue
        if len(row) > 1 and len({words for words, _h in row}) == 1:
            row = row[:1]  # one cell across the whole table divides it
            heads_here = []
        else:
            heads_here = heads
        parts: list[str] = []
        for at, (words, _heading) in enumerate(row):
            if not words or at and row[at - 1][0] == words and (at >= len(heads_here) or heads_here[at] == heads_here[at - 1]):
                continue
            head = heads_here[at] if at < len(heads_here) else ""
            parts.append(f"{head}: {words}" if head and head != words else words)
        if parts:
            said.append("; ".join(parts))
    return "\n" + "\n".join(f"{_ROW}{caption}{_ROW}{line}" for line in said) + "\n"


def _under_their_headings(text: str) -> str:
    """Give each row of a table the caption it has, or else the heading it stands below."""
    if _ROW not in text:
        return text.replace(_PIPE, "|")
    lines: list[str] = []
    heading = ""
    for line in text.split("\n"):
        if title := _HEADING.fullmatch(line):
            heading = title[1]
        elif line.startswith(_ROW):
            _, caption, line = line.split(_ROW, 2)
            line = f"{caption or heading}: {line}" if caption or heading else line
        lines.append(line.replace(_PIPE, "|"))
    return "\n".join(lines)


def _boxes_after_the_opening(text: str) -> str:
    """Move the boxes that stand before an article's first sentence to the end of its opening, where they do not stand in for it."""
    first = _HEADING.search(text)
    opening, rest = (text[:first.start()], text[first.start():]) if first else (text, "")
    boxes = re.findall(f"{_BOX}([^{_BOX}]*){_BOX}", opening)
    if boxes:
        opening = re.sub(f"{_BOX}[^{_BOX}]*{_BOX}", "", opening).rstrip() + "\n" + "\n".join(f"{_BOX}{box}{_BOX}" for box in boxes) + "\n"
    return opening + rest


def _in_paragraphs(box: re.Match[str]) -> str:
    """The facts of a box, as many to a paragraph as an ordinary one has words."""
    said: list[str] = []
    words = _BOX_WORDS
    for fact in box[1].split("; "):
        size = len(fact.split())
        if not said or words + size > _BOX_WORDS:
            said.append(fact)
            words = size
        else:
            said[-1] += "; " + fact
            words += size
    return "\n" + "\n".join(said) + "\n"


def text_of(raw: str) -> str:
    """The article ``raw`` is the wikitext of, as plain text."""
    formulas: list[str] = []

    def put_by(hit: re.Match[str]) -> str:
        formulas.append(hit[2].strip())
        return f"{_MATH_MARK}{len(formulas) - 1}{_MATH_MARK}"

    text = _COMMENT.sub("", re.sub("[\x01-\x05]", "", raw))
    text = _NOT_READ.sub("", _MATH.sub(put_by, text))
    text = _RAISED.sub(lambda hit: "^" + hit[1].replace(" ", ""), text).replace("'''", "").replace("''", "")
    text = _OUTSIDE_LINK.sub(r"\1", text)
    for _ in range(40):
        text, changed = _INNERMOST.subn(_what_it_shows, text)
        if not changed:
            break
    for _ in range(12):
        text, changed = _TABLE.subn(lambda hit: _what_a_table_says(hit[1]), text)
        if not changed:
            break
    text = _ROWS.sub(lambda hit: _what_a_table_says(hit[0]) if "|-" in hit[0] else hit[0], text)
    text = _under_their_headings(_boxes_after_the_opening(text))
    text = re.sub(f"{_BOX}([^{_BOX}]*){_BOX}", _in_paragraphs, text).replace(_BOX, "")
    text = _HEADING.sub(r"\1.", text).replace(_EQUALS, "=")
    text = html.unescape(_TAG.sub("", _BREAK.sub(" ", text))).replace("\xa0", " ")
    text = re.sub(f"{_MATH_MARK}(\\d+){_MATH_MARK}", lambda hit: formulas[int(hit[1])], text)
    text = re.sub(r"\((?:[\s,;:/]|or\b)*\)", "", text)
    text = re.sub(r"\(\s*(?:[,;:]\s*)+", "(", text)
    text = re.sub(r"[ \t]+([,.;:)])(?=\s|$)", r"\1", re.sub(r"[ \t]{2,}", " ", text))
    return re.sub(r"[ \t]*\n(?:[ \t]*\n){2,}", "\n\n", text).strip()
