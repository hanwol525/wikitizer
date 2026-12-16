"""Tests for evals/fc/fc_lint.py -- the 24 mechanical checks + candidate extraction.

Fully offline, fabricated WOFs. A small well-formed ``GOOD`` fixture is mutated per check to
force pass / fail / partial / na. Includes the review-fix regressions: FIX #2 (inline-anchor
must not fail a grouping heading), FIX #3 (fndef.* work under a renamed footnotes section),
FIX #4 (figure_candidates excludes refs/anchor/link/slug digits).
"""

from evals.fc import fc_lint as L
from evals.common.parse import parse_wof

GOOD = """\
# Title

Subtitle prose here.

---

## Locations

### <a id="alpha"></a>Alpha

Alpha is near [Beta](#beta).[^1]

### <a id="beta"></a>Beta

Beta is a place.[^1][^2]

---

## Footnotes

[^1]: `alpha quote` — Matt, log.txt
[^2]: `beta one` / `beta two` — Sam, log.txt
"""

NO_TITLE = """\
# Locations

## Alpha

Alpha is a place.
"""


def st(text, fn):
    return fn(parse_wof(text)).status.value


def it(text, fn):
    return fn(parse_wof(text))


# --- a sanity floor: GOOD passes or n/a's every mechanical check ------------- #

def test_good_fixture_all_pass_or_na():
    items = L.run_lint(parse_wof(GOOD))
    assert len(items) == 24
    bad = [(i.id, i.status.value) for i in items if i.status.value not in ("pass", "na")]
    assert bad == [], bad


# --- title ------------------------------------------------------------------ #

def test_single_h1_pass_fail_na():
    assert st(GOOD, L.check_title_single_h1) == "pass"
    two = GOOD.replace("## Footnotes", "# Stray H1\n\n## Footnotes")
    assert st(two, L.check_title_single_h1) == "fail"
    assert st(NO_TITLE, L.check_title_single_h1) == "na"


def test_subtitle_pass_fail_na():
    assert st(GOOD, L.check_title_subtitle) == "pass"
    no_sub = "# Title\n\n---\n\n## Locations\n\n### <a id=\"alpha\"></a>Alpha\n\nBody.\n"
    assert st(no_sub, L.check_title_subtitle) == "fail"
    assert st(NO_TITLE, L.check_title_subtitle) == "na"


# --- sections --------------------------------------------------------------- #

def test_sections_consistent_depth():
    assert st(GOOD, L.check_sections_consistent_depth) == "pass"
    # An HR-preceded heading at the wrong level is an inconsistent "section divider".
    bad = GOOD.replace("---\n\n## Footnotes", "---\n\n### Footnotes")
    assert it(bad, L.check_sections_consistent_depth).status.value in ("fail", "partial")


# An untitled WOF with `##` sections, `###` entries, and NO `---` rules anywhere -- the shape
# the real renderer emits. (Regression: with no HRs the check used to grade the first N
# headings in the file, i.e. the `###` ENTRIES, as if they were sections.)
UNTITLED_NO_HR = """\
## Locations

### <a id="alpha"></a>Alpha

Alpha is near [Beta](#beta).[^1]

### <a id="beta"></a>Beta

Beta is a place.[^1]

### <a id="gamma"></a>Gamma

Gamma is a place.[^1]

## History

- <a id="founding"></a>**Founding** — 200 years ago. It happened.[^1]

## Footnotes

[^1]: `q` — Matt, log.txt
"""


def test_sections_consistent_depth_untitled_no_hr_passes():
    item = it(UNTITLED_NO_HR, L.check_sections_consistent_depth)
    assert item.status.value == "pass", item.evidence


def test_sections_deeper_than_one_below_title_pass_when_consistent():
    # `#` title, sections at `###`, entries at `####`: more than one level below the title,
    # but every section sits at the SAME level -- consistent, so it passes (as does entry depth).
    deep = (GOOD.replace("### <a id", "#### <a id")
                .replace("## Locations", "### Locations")
                .replace("## Footnotes", "### Footnotes"))
    p = parse_wof(deep)
    assert (p.section_level, p.entry_level) == (3, 4)
    assert [s.title for s in p.sections] == ["Locations", "Footnotes"]
    assert st(deep, L.check_sections_consistent_depth) == "pass"
    assert st(deep, L.check_entries_depth) == "pass"
    assert st(deep, L.check_fndef_collected) == "pass"


def test_sections_no_anchor():
    assert st(GOOD, L.check_sections_no_anchor) == "pass"
    bad = GOOD.replace("## Locations", '## <a id="locations"></a>Locations')
    assert it(bad, L.check_sections_no_anchor).status.value in ("fail", "partial")


_THREE_SECTIONS = GOOD.replace(
    "---\n\n## Footnotes",
    "---\n\n## History\n\n- <a id=\"ev\"></a>**Event** — it happened.[^1]\n\n---\n\n## Footnotes",
)


def test_layout_hr_separators():
    assert st(GOOD, L.check_layout_hr) == "pass"
    assert st(_THREE_SECTIONS, L.check_layout_hr) == "pass"          # --- at every boundary
    # A MIX is the failure: drop the rule before Footnotes but keep the one before History.
    mixed = _THREE_SECTIONS.replace("\n---\n\n## Footnotes", "\n\n## Footnotes")
    item = it(mixed, L.check_layout_hr)
    assert item.status.value in ("fail", "partial")
    assert item.evidence.found == "1 with, 1 without"


def test_layout_hr_none_at_all_is_consistent_and_passes():
    # Using NO `---` anywhere is a consistent style choice, not a failure.
    assert st(UNTITLED_NO_HR, L.check_layout_hr) == "pass"
    no_rules = _THREE_SECTIONS.replace("\n---\n", "\n")
    assert "---" not in no_rules
    assert st(no_rules, L.check_layout_hr) == "pass"


def test_layout_hr_single_section_is_na():
    assert st(NO_TITLE, L.check_layout_hr) == "na"


# --- entries ---------------------------------------------------------------- #

def test_entries_depth():
    assert st(GOOD, L.check_entries_depth) == "pass"
    bad = GOOD.replace("### <a id=\"beta\"></a>Beta", "#### <a id=\"beta\"></a>Beta")
    assert it(bad, L.check_entries_depth).status.value in ("fail", "partial")


def test_entries_inline_anchor_pass_and_fail():
    assert st(GOOD, L.check_entries_inline_anchor) == "pass"
    # Anchor present but NOT leading the name -> mis-positioned (FIX #2 territory).
    bad = GOOD.replace('### <a id="alpha"></a>Alpha', '### Alpha <a id="alpha"></a>')
    assert it(bad, L.check_entries_inline_anchor).status.value in ("fail", "partial")


def test_entries_inline_anchor_ignores_grouping_heading():
    # FIX #2: a legitimate anchorless grouping heading must NOT fail inline-anchor (that's the
    # model check's job). inline-anchor only judges anchors that exist.
    with_group = GOOD.replace(
        "---\n\n## Footnotes",
        "### Could Not Place\n\n- <a id=\"x\"></a>**X** — a thing.[^1]\n\n---\n\n## Footnotes",
    )
    assert st(with_group, L.check_entries_inline_anchor) == "pass"


def test_entries_alphabetized():
    assert st(GOOD, L.check_entries_alphabetized) == "pass"
    swapped = GOOD.replace(
        '### <a id="alpha"></a>Alpha\n\nAlpha is near [Beta](#beta).[^1]\n\n### <a id="beta"></a>Beta\n\nBeta is a place.[^1][^2]',
        '### <a id="beta"></a>Beta\n\nBeta is a place.[^1][^2]\n\n### <a id="alpha"></a>Alpha\n\nAlpha is near [Beta](#beta).[^1]',
    )
    assert it(swapped, L.check_entries_alphabetized).status.value in ("fail", "partial")


def test_alphabetized_ignores_leading_the():
    text = """\
# T

sub

---

## S

### <a id="apple"></a>Apple

x[^1]

### <a id="the-banana"></a>The Banana

y[^1]

### <a id="cherry"></a>Cherry

z[^1]

---

## Footnotes

[^1]: `q` — Matt, log.txt
"""
    # Apple, (The) Banana, Cherry -> in order once "The" is ignored.
    assert st(text, L.check_entries_alphabetized) == "pass"


# --- anchors & slugs -------------------------------------------------------- #

def test_anchors_html_form():
    assert st(GOOD, L.check_anchors_html_form) == "pass"
    bad = GOOD.replace('<a id="alpha"></a>', '<a name="alpha"></a>')
    assert it(bad, L.check_anchors_html_form).status.value in ("fail", "partial")


def test_anchors_unique():
    assert st(GOOD, L.check_anchors_unique) == "pass"
    dup = GOOD.replace('<a id="beta"></a>', '<a id="alpha"></a>')
    assert it(dup, L.check_anchors_unique).status.value in ("fail", "partial")


def test_slugs_kebab_case():
    assert st(GOOD, L.check_slugs_kebab) == "pass"
    bad = GOOD.replace('id="alpha"', 'id="Alpha_1"')
    assert it(bad, L.check_slugs_kebab).status.value in ("fail", "partial")


def test_slugs_punctuation():
    assert st(GOOD, L.check_slugs_punctuation) == "pass"
    bad = GOOD.replace('id="alpha"', "id=\"al'pha\"")
    assert it(bad, L.check_slugs_punctuation).status.value in ("fail", "partial")


def test_slugs_non_ascii():
    assert st(GOOD, L.check_slugs_non_ascii) == "na"       # no non-ASCII names in GOOD
    ok = GOOD.replace('<a id="alpha"></a>Alpha', '<a id="skjöldr"></a>Skjöldr')
    assert st(ok, L.check_slugs_non_ascii) == "pass"
    # Consistently transliterating to ASCII is ALSO a valid style -> pass.
    folded = GOOD.replace('<a id="alpha"></a>Alpha', '<a id="skjoldr"></a>Skjöldr')
    assert st(folded, L.check_slugs_non_ascii) == "pass"
    # Only a MIX of the two styles fails.
    mixed = (GOOD.replace('<a id="alpha"></a>Alpha', '<a id="skjoldr"></a>Skjöldr')
                 .replace('<a id="beta"></a>Beta', '<a id="aldvarðr"></a>Aldvarðr'))
    assert it(mixed, L.check_slugs_non_ascii).status.value in ("fail", "partial")


def test_slugs_disambiguation():
    assert st(GOOD, L.check_slugs_disambiguation) == "na"   # no cross-section clash in GOOD
    clash = """\
# T

sub

---

## Locations

### <a id="citadel"></a>Citadel

A place.[^1]

---

## Organizations

### <a id="citadel-2"></a>The Citadel

A body.[^1]

---

## Footnotes

[^1]: `q` — Matt, log.txt
"""
    assert st(clash, L.check_slugs_disambiguation) == "pass"
    # Keeping the leading article in the slug ("the-citadel" / "the-citadel-2") is just as
    # disambiguated -- the golden itself both keeps and drops the article.
    kept_article = (clash.replace('id="citadel"', 'id="the-citadel"')
                         .replace('id="citadel-2"', 'id="the-citadel-2"'))
    assert st(kept_article, L.check_slugs_disambiguation) == "pass"
    # Two distinct but UNSUFFIXED anchors are not -N disambiguation.
    no_suffix = (clash.replace('id="citadel"', 'id="the-citadel"')
                      .replace('id="citadel-2"', 'id="citadel"'))
    assert st(no_suffix, L.check_slugs_disambiguation) in ("fail", "partial")
    # Distinct and -N suffixed, but not slugs of the clashing name at all.
    wrong_stem = (clash.replace('id="citadel"', 'id="foo-2"')
                       .replace('id="citadel-2"', 'id="bar-3"'))
    assert st(wrong_stem, L.check_slugs_disambiguation) in ("fail", "partial")


def _clash_wof(name, first_anchor, second_anchor):
    return (f"# T\n\nsub\n\n## Locations\n\n### <a id=\"{first_anchor}\"></a>{name}\n\nA place.[^1]\n\n"
            f"## Characters\n\n### <a id=\"{second_anchor}\"></a>{name}\n\nA person.[^1]\n\n"
            f"## Footnotes\n\n[^1]: `q` — Matt, log.txt\n")


def test_slugs_disambiguation_accepts_every_slug_style_of_the_name():
    # The stem may be the name's slug in ANY style: golden (letters kept), ASCII-folded, or the
    # production pipeline's own text_norm.slug (which also drops "&" / "." instead of
    # hyphenating). Real pipeline output for a clashing accented or punctuated name must pass.
    from text_norm import slug as pipeline_slug
    for name, kept in (("Skjöldr", "skjöldr"), ("Björn's Café", "björns-café"),
                       ("Fish&Chips", "fish-chips"), ("J.R. Krieger", "j-r-krieger")):
        made = pipeline_slug(name)                       # what the pipeline writes
        assert st(_clash_wof(name, made, made + "-2"), L.check_slugs_disambiguation) == "pass", name
        assert st(_clash_wof(name, kept, kept + "-2"), L.check_slugs_disambiguation) == "pass", name
        # A wrong stem still fails, whichever style the name's real slug would take.
        assert st(_clash_wof(name, "foo", "bar-2"), L.check_slugs_disambiguation) in ("fail", "partial")


# --- cross-links ------------------------------------------------------------ #

def test_links_format():
    assert st(GOOD, L.check_links_format) == "pass"
    bad = GOOD.replace("[Beta](#beta)", "[Beta] (#beta)")   # space between ] and (
    assert it(bad, L.check_links_format).status.value in ("fail", "partial")


def test_links_resolve():
    assert st(GOOD, L.check_links_resolve) == "pass"
    bad = GOOD.replace("[Beta](#beta)", "[Beta](#nowhere)")
    assert it(bad, L.check_links_resolve).status.value in ("fail", "partial")


# --- list entries ----------------------------------------------------------- #

def _with_history(bullets):
    return GOOD.replace(
        "---\n\n## Footnotes",
        "## History\n\n" + bullets + "\n\n---\n\n## Footnotes",
    )


def test_list_anchor_bold_na_pass_fail():
    assert st(GOOD, L.check_list_anchor_bold) == "na"       # no bullet sections
    ok = _with_history("- <a id=\"the-founding\"></a>**The Founding** — it happened.[^1]")
    assert st(ok, L.check_list_anchor_bold) == "pass"
    bad = _with_history("- <a id=\"the-founding\"></a>The Founding — no bold.[^1]")
    assert it(bad, L.check_list_anchor_bold).status.value in ("fail", "partial")


def test_list_anchor_bold_anchor_optional_but_must_lead():
    # An anchorless bullet that still opens with the **bold** name is fine (the renderer
    # withholds anchors from entries nothing links to; the anchor is invisible when rendered).
    mixed = _with_history(
        "- <a id=\"the-founding\"></a>**The Founding** — it happened.[^1]\n"
        "- **The War Between Two Very Long-Named Houses** — later.[^1]")
    assert st(mixed, L.check_list_anchor_bold) == "pass"
    # But an anchor that exists must LEAD the name, not trail it.
    trailing = _with_history("- **The Founding** <a id=\"the-founding\"></a>— it happened.[^1]")
    assert it(trailing, L.check_list_anchor_bold).status.value in ("fail", "partial")
    # And a bullet with neither an anchor nor a bold name still fails.
    plain = _with_history("- The Founding — it happened.[^1]")
    assert it(plain, L.check_list_anchor_bold).status.value in ("fail", "partial")


# --- footnote refs ---------------------------------------------------------- #

def test_fnref_format():
    assert st(GOOD, L.check_fnref_format) == "pass"
    bad = GOOD.replace("Alpha is near [Beta](#beta).[^1]", "Alpha is near [Beta](#beta).[^one]")
    assert it(bad, L.check_fnref_format).status.value in ("fail", "partial")


def test_fnref_adjacent():
    assert st(GOOD, L.check_fnref_adjacent) == "pass"       # GOOD has [^1][^2] adjacent
    bad = GOOD.replace("Beta is a place.[^1][^2]", "Beta is a place.[^1], [^2]")
    assert it(bad, L.check_fnref_adjacent).status.value in ("fail", "partial")


# --- footnote defs ---------------------------------------------------------- #

def test_fndef_collected_and_fix3_renamed_section():
    assert st(GOOD, L.check_fndef_collected) == "pass"
    # FIX #3: the footnotes section renamed "Notes" is still located structurally.
    renamed = GOOD.replace("## Footnotes", "## Notes")
    assert st(renamed, L.check_fndef_collected) == "pass"


def test_fndef_numeric_order():
    assert st(GOOD, L.check_fndef_numeric_order) == "pass"
    bad = GOOD.replace("[^2]: `beta one`", "[^0]: `beta one`")   # 1 then 0 -> not ascending
    assert it(bad, L.check_fndef_numeric_order).status.value in ("fail", "partial")


def test_fndef_format():
    assert st(GOOD, L.check_fndef_format) == "pass"
    bad = GOOD.replace("[^1]: `alpha quote` — Matt, log.txt", "[^1]: just some prose, no quote")
    assert it(bad, L.check_fndef_format).status.value in ("fail", "partial")


def test_fndef_multi_quote_sep():
    assert st(GOOD, L.check_fndef_multi_quote_sep) == "pass"   # GOOD [^2] uses ' / '
    # "and" between two same-speaker excerpts is an accepted connective (golden [^117]).
    and_variant = GOOD.replace("`beta one` / `beta two`", "`beta one` and `beta two`")
    assert st(and_variant, L.check_fndef_multi_quote_sep) == "pass"
    # Two excerpts jammed together with no separator is the real violation.
    jammed = GOOD.replace("`beta one` / `beta two`", "`beta one``beta two`")
    assert it(jammed, L.check_fndef_multi_quote_sep).status.value in ("fail", "partial")


# --- other markers ---------------------------------------------------------- #

def test_markers_asterisk_na_pass_fail():
    assert st(GOOD, L.check_markers_asterisk) == "na"       # no '*' markers
    ok = GOOD.replace(">Alpha\n", ">Alpha*\n").replace(">Beta\n", ">Beta*\n")
    assert st(ok, L.check_markers_asterisk) == "pass"
    bad = GOOD.replace(">Alpha\n", ">Alpha *\n")            # space before the '*'
    assert it(bad, L.check_markers_asterisk).status.value in ("fail", "partial")


# --- status_from_counts ----------------------------------------------------- #

def test_status_from_counts_thresholds():
    from evals.fc.models import Status
    assert L.status_from_counts(20, 0) == Status.PASS
    assert L.status_from_counts(20, 1) == Status.PARTIAL     # a lone straggler (1 <= 20//10)
    assert L.status_from_counts(20, 3) == Status.FAIL        # 3 > 2
    assert L.status_from_counts(5, 1) == Status.PARTIAL      # max(1, 0) == 1
    assert L.status_from_counts(5, 2) == Status.FAIL


# --- candidate extraction --------------------------------------------------- #

def test_grouping_candidates():
    with_group = GOOD.replace(
        "---\n\n## Footnotes",
        "## History\n\n### Could Not Place\n\n- <a id=\"x\"></a>**X** — a thing.[^1]\n\n---\n\n## Footnotes",
    )
    cands = L.grouping_candidates(parse_wof(with_group))
    assert len(cands) == 1
    assert cands[0]["label"] == "Could Not Place"
    assert cands[0]["entries_beneath"] == ["X"]


def test_figure_candidates_excludes_refs_and_slug_digits():
    # FIX #4: '[^1]' and the '2' inside 'krieger-imperium-2' / '#beta2' must NOT surface as
    # figures; the prose '200' must.
    text = """\
# T

sub

---

## Locations

### <a id="krieger-imperium-2"></a>Realm

It rose 200 years ago.[^1] See [Realm](#krieger-imperium-2).

---

## Footnotes

[^1]: `q` — Matt, log.txt
"""
    figs = L.figure_candidates(parse_wof(text))
    all_figs = {f["figure"] for f in figs}
    assert "200" in all_figs
    assert "1" not in all_figs        # the [^1] ref was stripped
    assert "2" not in all_figs        # the slug digit was stripped


def test_figure_candidates_skip_figures_hedged_in_words():
    # "around 40" / "about 200" / "50 or so" / "~12" already signal approximation -> not
    # candidates; only the bare figure is left for the judge.
    text = """\
## History

- <a id="a"></a>**A** — Around 40 years ago. It took about 200 days and 50 or so ships.[^1]
- <a id="b"></a>**B** — ~12 years ago. It cost 7000 gold.[^1]

## Footnotes

[^1]: `q` — Matt, log.txt
"""
    figs = {f["figure"] for f in L.figure_candidates(parse_wof(text))}
    assert figs == {"7000"}


def test_tbd_candidates_one_per_entry():
    cands = L.tbd_candidates(parse_wof(GOOD))
    names = {c["name"] for c in cands}
    assert names == {"Alpha", "Beta"}
    assert all("body" in c for c in cands)
