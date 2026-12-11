"""Build the V&V site from tiny fixtures and check the page rules."""

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "gen_vv_site.py"


@pytest.fixture(scope="module")
def gen():
    spec = importlib.util.spec_from_file_location("gen_vv_site", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["gen_vv_site"] = mod
    spec.loader.exec_module(mod)
    return mod


ROWS = [
    {
        "id": "T1",
        "name": "Passing",
        "criterion": "c1",
        "status": "covered",
        "test": "TestPass",
    },
    {
        "id": "T2",
        "name": "Limit",
        "criterion": "c2",
        "status": "xfail",
        "test": "TestLimit",
        "note": "Model has no cohesion.",
    },
    {"id": "T3", "name": "Later", "criterion": "c3", "status": "pending"},
    {
        "id": "T4",
        "name": "Local",
        "criterion": "c4",
        "status": "test-local",
        "test": "TestLocal",
    },
    {
        "id": "T5",
        "name": "Up",
        "criterion": "c5",
        "status": "covered",
        "test": "TestUp",
    },
    {
        "id": "T5",
        "name": "Down",
        "criterion": "c5",
        "status": "covered",
        "test": "TestDown",
    },
    {
        "id": "T6",
        "name": "Lift",
        "criterion": "c6",
        "status": "not-supported",
        "test": "TestLift",
        "note": "Needs a lift component.",
    },
]


def result(test_id, status, **kw):
    return {
        "test_id": f"tests/vv/test_x.py::{test_id}",
        "status": status,
        "test_source": "tests/vv/test_x.py::f",
        "model": "CollisionFreeSpeedModel",
        "jupedsim_version": "1.0",
        "jupedsim_scenarios_version": "2.0",
        "pedpy_version": "3.0",
        "commit_sha": "abc123def456",
        "run_id": "42",
        "timestamp": "2026-01-01T00:00:00+00:00",
        **kw,
    }


@pytest.fixture
def inputs(tmp_path):
    (tmp_path / "standards").mkdir()
    manifest = {
        "standards": [
            {"id": "std", "name": "Std", "full_name": "Standard", "tests": ROWS}
        ]
    }
    definitions = {
        "standards": {
            "std": {"title": "T", "groups": [{"id": "g", "title": "Group G"}]}
        },
        "tests": [
            {
                "slug": "std-t1",
                "standard": "std",
                "coverage": {"id": "T1"},
                "group": "g",
                "title": "Pass title",
                "source": "S p. 1",
                "definition": "d",
                "expected": "e",
                "deviations": ["dev"],
                "scenario_files": [],
            }
        ],
    }
    results = [
        result("TestPass::test_a", "pass", measured=[1.5], unit="s", n=3.0, seed=7.0),
        result("TestLimit::test_b", "xfail"),
        result("TestUp::test_c", "pass"),
        result("TestDown::test_d", "fail"),
        result("TestOrphan::test_e", "pass"),
        result("TestLift::test_f", "xfail", measured=[23.7], unit="s"),
    ]
    paths = {}
    for name, data in [
        ("coverage", manifest),
        ("definitions", definitions),
        ("results", results),
    ]:
        paths[name] = tmp_path / "standards" / f"{name}.json"
        paths[name].write_text(json.dumps(data))
    return paths


def build(gen, paths, content, *, results=True):
    argv = [
        "--manifest",
        str(paths["coverage"]),
        "--definitions",
        str(paths["definitions"]),
        "--hugo-content",
        str(content),
    ]
    if results:
        argv += ["--results", str(paths["results"])]
    assert gen.main(argv) == 0


@pytest.fixture
def content(tmp_path):
    return tmp_path / "site" / "content"


def page(content, slug):
    return (content / "standards" / "std" / slug / "index.md").read_text()


def test_every_row_gets_a_page_bundle(gen, inputs, content):
    build(gen, inputs, content)
    pages = sorted(
        p.parent.name for p in (content / "standards" / "std").glob("*/index.md")
    )
    assert len(pages) == len(ROWS)
    assert "std-t1" in pages
    assert "std-t5-up" in pages and "std-t5-down" in pages
    index = (content / "standards" / "std" / "_index.md").read_text()
    assert "Other tests" in index and "Group G" in index
    assert "type" in index and "docs" in index


def test_sidebar_weights_follow_test_order(gen, inputs, content):
    build(gen, inputs, content)
    slugs = ["std-t1", "std-t2", "std-t3", "std-t4", "std-t5-up", "std-t5-down"]
    weights = [int(page(content, s).split("weight: ")[1].split("\n")[0]) for s in slugs]
    assert weights == sorted(weights) and len(set(weights)) == len(slugs)


def test_status_rendering(gen, inputs, content):
    build(gen, inputs, content)
    assert '{{< status "PASS" >}}' in page(content, "std-t1")
    limit = page(content, "std-t2")
    assert '{{< status "FAIL" >}}' in limit and "Model has no cohesion." in limit
    assert '{{< status "PENDING" >}}' in page(content, "std-t3")
    assert '{{< status "SCRIPTED" >}}' in page(content, "std-t4")
    assert '{{< status "FAIL" >}}' in page(content, "std-t5-down")
    lift = page(content, "std-t6")
    assert '{{< status "NOT SUPPORTED" >}}' in lift
    assert "Needs a lift component." in lift
    assert "FAIL" not in lift and "23.7" in lift
    assert "1.5" in page(content, "std-t1")


def test_page_sections(gen, inputs, content):
    build(gen, inputs, content)
    text = page(content, "std-t1")
    for n, name in enumerate(
        [
            "Definition",
            "Scenario",
            "What to expect",
            "Our result",
            "Our implementation",
            "Our notebook",
        ],
        start=1,
    ):
        assert f"## {n}. {name}" in text


def test_no_forbidden_wording(gen, inputs, content):
    build(gen, inputs, content)
    for f in content.rglob("*.md"):
        text = f.read_text().lower()
        for word in ("xfail", "expected failure", "known"):
            assert word not in text, (f, word)


def test_missing_results_and_notebooks(gen, inputs, content):
    build(gen, inputs, content, results=False)
    index = (content / "_index.md").read_text()
    assert "not available in this run" in index
    run = json.loads((content.parent / "data" / "run.json").read_text())
    assert run["run"]["local"] is True
    assert "No notebook for this test yet" in page(content, "std-t1")
    assert "Scenario picture not available" in page(content, "std-t1")
    assert not (content / "diagnostics.md").exists()


def notebook_inputs(tmp_path, inputs, status):
    nb_dir = tmp_path / "nb"
    (nb_dir / "html").mkdir(parents=True)
    (nb_dir / "html" / "a.html").write_text("<html></html>")
    (nb_dir / "figs").mkdir()
    (nb_dir / "figs" / "r.png").write_bytes(b"png")
    manifest = {
        "notebooks": [
            {
                "path": "nb/a.ipynb",
                "status": status,
                "error_summary": "ValueError: boom",
                "html": "html/a.html",
                "figures": {"result": ["figs/r.png"]},
            }
        ]
    }
    if status is not None:
        (nb_dir / "manifest.json").write_text(json.dumps(manifest))
    cov = json.loads(inputs["coverage"].read_text())
    cov["standards"][0]["tests"][0]["notebook"] = "nb/a.ipynb"
    inputs["coverage"].write_text(json.dumps(cov))
    return nb_dir


@pytest.mark.parametrize("status", ["error", None])
def test_unexecuted_notebook_is_not_run(gen, inputs, content, tmp_path, status):
    nb_dir = notebook_inputs(tmp_path, inputs, status)
    argv = [
        "--manifest",
        str(inputs["coverage"]),
        "--definitions",
        str(inputs["definitions"]),
        "--results",
        str(inputs["results"]),
        "--hugo-content",
        str(content),
        "--notebooks",
        str(nb_dir),
    ]
    if status is None:
        (nb_dir / "manifest.json").write_text(json.dumps({"notebooks": []}))
    assert gen.main(argv) == 0
    text = page(content, "std-t1")
    section = text.split("## 6. Our notebook")[1]
    assert "NOT RUN" in section
    assert "did not execute in this run" in section
    assert "FAIL" not in section
    assert "static-link" not in section
    assert "No notebook for this test yet" not in section
    assert "figures/" not in text
    assert not list((content.parent / "static").rglob("*.html"))


def test_footer_data(gen, inputs, content):
    build(gen, inputs, content)
    run = json.loads((content.parent / "data" / "run.json").read_text())
    assert run["run"]["commit_sha"] == "abc123def456"
    assert run["run"]["run_id"] == "42"
    assert run["run"]["time"]["iso"] == "2026-01-01T00:00:00.000+00:00"
    assert run["run"]["time"]["text"] == "2026-01-01 00:00 UTC"
    assert run["versions"][0] == {"name": "jupedsim", "version": "1.0"}
    assert not (content / "diagnostics.md").exists()
    assert "Join diagnostics" not in (content / "_index.md").read_text()


def test_join_diagnostics_go_to_stdout_and_step_summary(
    gen, inputs, content, tmp_path, monkeypatch, capsys
):
    summary = tmp_path / "summary.md"
    summary.write_text("earlier\n")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    build(gen, inputs, content)
    out = capsys.readouterr().out
    assert "join: results row maps to no coverage row: " in out
    assert "TestOrphan" in out
    text = summary.read_text()
    assert text.startswith("earlier\n")
    assert "## Join diagnostics: 1 unmapped result rows, " in text
    assert "covered rows without results" in text
    assert "- `" in text and "TestOrphan" in text


def test_join_diagnostics_not_written_without_step_summary(
    gen, inputs, content, tmp_path, monkeypatch
):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.chdir(tmp_path)
    build(gen, inputs, content)
    assert not list(tmp_path.glob("*.md"))


def test_pages_commit_shown_only_when_it_differs(gen, inputs, content, monkeypatch):
    monkeypatch.setenv("GITHUB_SHA", "f" * 40)
    build(gen, inputs, content)
    run = json.loads((content.parent / "data" / "run.json").read_text())
    assert run["run"]["pages_commit_sha"] == "f" * 40
    monkeypatch.setenv("GITHUB_SHA", "abc123def456")
    build(gen, inputs, content)
    run = json.loads((content.parent / "data" / "run.json").read_text())
    assert run["run"]["pages_commit_sha"] is None


def test_pages_commit_falls_back_to_git_then_none(gen, tmp_path, monkeypatch):
    monkeypatch.delenv("GITHUB_SHA", raising=False)
    assert gen.pages_commit(Path(SCRIPT).parent)
    assert gen.pages_commit(tmp_path) is None


def test_footer_without_run_ids(gen):
    run = gen.pick_run([{"commit_sha": "a" * 40}], None)
    assert run["time"] is None and not run["local"]
    assert gen.format_time("2026-10-15T10:38:07.421947+00:00") == {
        "iso": "2026-10-15T10:38:07.421+00:00",
        "text": "2026-10-15 10:38 UTC",
    }


def test_summary_cards_and_blocking_count(gen, inputs, content):
    rows = json.loads(inputs["coverage"].read_text())
    rows["standards"][0]["tests"][0]["note"] = (
        "Counterflow 50 blocks; blocking documented."
    )
    inputs["coverage"].write_text(json.dumps(rows))
    build(gen, inputs, content)
    index = (content / "_index.md").read_text()
    assert 'blocking="1"' in index
    assert 'pass="2"' in index and 'fail="2"' in index
    assert 'scripted="1"' in index and 'pending="1"' in index
    assert 'not_run="0"' in index and 'not_supported="1"' in index
    assert "blocking documented" in page(content, "std-t1")


def test_blocking_from_definition_deviation(gen):
    row = {"id": "X", "note": "Seed 42: 0 -> 46 s."}
    assert not gen.blocking_documented(row)
    definition = {"deviations": ["Level N is reported as blocking documented."]}
    assert gen.blocking_documented(row, definition)


def test_summary_intro_and_references(gen, inputs, content):
    defs = json.loads(inputs["definitions"].read_text())
    defs["standards"]["std"].update(citation="Cite A (2020).", doi="10.1/x")
    inputs["definitions"].write_text(json.dumps(defs))
    build(gen, inputs, content)
    index = (content / "_index.md").read_text()
    assert "Verification only" not in index
    assert 'title: "JuPedSim verification"' in index
    assert "(https://www.jupedsim.org)" in index
    assert "not validation" in index
    assert "live verification" not in index and "expected result" not in index
    assert "(https://github.com/PedestrianDynamics/jupedsim-web-community)" in index
    assert "Cite A (2020)." in index
    assert "(https://doi.org/10.1/x)" in index


@pytest.mark.skipif(shutil.which("hugo") is None, reason="hugo not installed")
def test_hugo_builds_fixture_site(gen, inputs, tmp_path):
    site_src = Path(__file__).resolve().parents[1] / "site"
    site = tmp_path / "site"
    shutil.copytree(
        site_src,
        site,
        ignore=shutil.ignore_patterns("content", "data", "public", "resources"),
    )
    build(gen, inputs, site / "content")
    proc = subprocess.run(
        ["hugo", "--minify", "--panicOnWarning"],
        cwd=site,
        capture_output=True,
        check=False,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert (site / "public" / "standards" / "std" / "std-t1" / "index.html").is_file()
    assert not (site / "public" / "diagnostics").exists()
    index = (site / "public" / "index.html").read_text()
    assert "diagnostics" not in index.lower()
    assert "theme-toggle" in index


def test_number_format_keeps_pass_fail_reading(gen):
    assert gen.fmt_number(1.2230104463633147) == "1.223"
    assert gen.fmt_number(20.0) == "20"
    assert gen.fmt_number(13.7004, (13.0, 13.7)) == "13.7004"
    assert gen.fmt_number(13.7, (13.0, 13.7)) == "13.7"
    assert gen.fmt_number(0.9999999, (1.0,)) == "0.9999999"


def view(gen, **fields):
    row = {"test_id": "t.py::TestA::test_x", "status": "pass"} | fields
    return gen.result_view(row)


def test_result_cell_range_forms(gen):
    both = view(gen, quantity="q", measured=13.15, unit="s", lower=13.0, upper=13.7)
    cell = gen.result_cell(both)
    assert cell.startswith("q = 13.15 s<br>")
    assert "accepted 13 – 13.7 s" in cell
    low = gen.result_cell(view(gen, measured=2.0, unit="s", lower=1.5))
    assert "accepted ≥ 1.5 s" in low
    up = gen.result_cell(view(gen, measured=2.0, unit="s", upper=3.0))
    assert "accepted ≤ 3 s" in up


def test_result_cell_missing_values(gen):
    assert gen.result_cell(view(gen)) == "&mdash;"
    assert gen.result_cell(view(gen, quantity="q")) == "q: not reported"
    assert gen.run_cell(view(gen)) == "&mdash;"
    assert (
        gen.run_cell(view(gen, n=1.0, seed=42.0))
        == '<span class="vv-nw">n = 1</span> &middot; <span class="vv-nw">seed 42</span>'
    )
    assert gen.run_cell(view(gen, seed=7.0)) == '<span class="vv-nw">seed 7</span>'


def test_result_cell_dict_and_list_measured(gen):
    cell = gen.result_cell(
        view(gen, quantity="d", measured={"a": 1.0, "b": 0.93687862718091, "c": None})
    )
    assert "a: 1<br>b: 0.9369<br>c: \u2014 (not reached)" in cell
    assert "0.936878" not in cell
    listed = gen.result_cell(view(gen, quantity="l", measured=[1.5, 2.123456]))
    assert listed == "l = 1.5, 2.123"


def test_unreached_entries_get_a_note(gen):
    views = [view(gen, quantity="d", measured={"a": 1.0, "b": None})]
    text = "\n".join(gen.case_table(views))
    assert "b: \u2014 (not reached)" in text
    assert "recorded no value" in text
    plain = "\n".join(gen.case_table([view(gen, quantity="d", measured={"a": 1.0})]))
    assert "not reached" not in plain


def test_case_table_has_four_columns_and_rule_notes(gen):
    views = [view(gen, rule="Needs <b> & more", quantity="q", measured=1.0)]
    text = "\n".join(gen.case_table(views))
    assert "<th>Case</th><th>Status</th><th>Result</th><th>Run</th>" in text
    assert 'title="t.py::TestA::test_x">test_<wbr>x</code>' in text
    assert "Needs &lt;b&gt; &amp; more" in text
    assert "\n\n<" not in text.split("</table>")[0].split("<table")[1]


def test_dimensionless_unit_is_not_printed(gen):
    cell = gen.result_cell(view(gen, quantity="p", measured=0.5, unit="1", lower=0.05))
    assert cell.startswith("p = 0.5<br>")
    assert "accepted \u2265 0.05<" in cell


def test_rule_note_omitted_only_when_it_restates_bounds(gen):
    same = view(gen, lower=9.5, upper=10.5, rule="bound: 9.50 <= measured <= 10.5")
    one = view(gen, lower=0.05, rule="bound: measured > 0.05")
    more = view(gen, lower=0.05, rule="bound: measured > 0.05 (KS test)")
    other = view(gen, lower=1.0, rule="bound: 0.9 <= measured")
    assert gen.restates_bounds(same)
    assert gen.restates_bounds(one)
    assert not gen.restates_bounds(more)
    assert not gen.restates_bounds(other)
    text = "\n".join(gen.case_table([same]))
    assert "vv-rules" not in text
    assert "vv-rules" in "\n".join(gen.case_table([more]))


def test_case_names_break_after_underscores(gen):
    assert gen.wrap_name("test_down_faster") == "test_<wbr>down_<wbr>faster"


RIMEA4 = {
    "control1": {
        "density": [0.5, 1.0, 1.5, 2.0],
        "speed": [1.3, 1.2, 1.1, 1.0],
        "flow": [0.65, 1.2, 1.65, 2.0],
    },
    "main": {
        "density": [0.25, 0.5, 0.75, 1.0],
        "speed": [1.4, 1.3, 1.2, 1.1],
        "flow": [0.35, 0.65, 0.9, 1.1],
    },
}


def nested_view(gen, measured, **fields):
    return view(gen, quantity="q", measured=measured, **fields)


def read_csv_rows(path):
    import csv

    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def test_nested_summary_and_cell(gen):
    v = nested_view(gen, RIMEA4, unit="P/m^2, m/s, P/(m s)")
    assert v["table"]["summary"] == "2 groups \u00d7 3 series \u00d7 4 points"
    assert v["items"] == [] and v["measured"] == ""
    cell = gen.result_cell(v)
    assert cell.startswith("<strong>q (P/m^2, m/s, P/(m s))</strong><br>2 groups")
    assert "<details" in cell and "Show values</summary>" in cell
    assert "Download CSV" not in cell


def test_nested_csv_for_dict_of_dicts_of_lists(gen, tmp_path):
    views = [nested_view(gen, RIMEA4, unit="P/m^2, m/s, P/(m s)")]
    gen.attach_csv_files(views, tmp_path)
    assert views[0]["csv"] == "data/test_x.csv"
    assert 'href="data/test_x.csv"' in gen.result_cell(views[0])
    rows = read_csv_rows(tmp_path / "data" / "test_x.csv")
    assert rows[0] == [
        "group",
        "point",
        "density [P/m^2]",
        "speed [m/s]",
        "flow [P/(m s)]",
    ]
    assert rows[1] == ["control1", "1", "0.5", "1.3", "0.65"]
    assert len(rows) == 1 + 2 * 4


def test_nested_csv_units_dropped_when_counts_differ(gen, tmp_path):
    views = [nested_view(gen, RIMEA4, unit="P/m^2, m/s")]
    gen.attach_csv_files(views, tmp_path)
    header = read_csv_rows(tmp_path / "data" / "test_x.csv")[0]
    assert header == ["group", "point", "density", "speed", "flow"]


def test_nested_ragged_falls_back_to_long_rows(gen, tmp_path):
    ragged = {"a": {"x": [1.0, 2.0, 3.0]}, "b": {"x": [4.0, 5.0], "y": [6.0]}}
    views = [nested_view(gen, ragged, unit="s")]
    assert (
        views[0]["table"]["summary"]
        == "2 groups \u00d7 2 series \u00d7 1\u20133 points"
    )
    gen.attach_csv_files(views, tmp_path)
    rows = read_csv_rows(tmp_path / "data" / "test_x.csv")
    assert rows[0] == ["group", "series", "index", "value"]
    assert rows[1] == ["a", "x", "1", "1.0"]
    assert len(rows) == 1 + 3 + 2 + 1


def test_nested_none_and_mixed_types(gen, tmp_path):
    mixed = {"t": [1.0, None, "late", 4, True], "n": 0.123456789}
    views = [nested_view(gen, mixed)]
    cell = gen.result_cell(views[0])
    assert gen.NOT_REACHED in cell
    assert "<td>0.1235</td>" in cell
    gen.attach_csv_files(views, tmp_path)
    rows = read_csv_rows(tmp_path / "data" / "test_x.csv")
    assert rows[0] == ["series", "index", "value"]
    assert ["t", "2", ""] in rows
    assert ["n", "1", "0.123456789"] in rows


def test_long_list_is_nested_and_short_forms_are_not(gen):
    long_list = nested_view(gen, [1.5, 2.0, 3.0, 4.0, 5.0], unit="s")
    assert long_list["table"]["summary"] == "5 values"
    assert nested_view(gen, [1.5, 2.0, 3.0, 4.0])["table"] is None
    flat = nested_view(gen, {"a": 1.0, "b": [20.0, 20.0], "c": None})
    assert flat["table"] is None
    assert flat["items"][1] == ("b", "20, 20")
    assert "a: 1<br>b: 20, 20<br>c: \u2014 (not reached)" in gen.result_cell(flat)


def test_csv_names_do_not_clash(gen):
    used: set = set()
    assert gen.csv_name("test_a[x]", used) == "data/test_a-x.csv"
    assert gen.csv_name("test_a[x]", used) == "data/test_a-x-2.csv"


def test_single_unit_not_applied_to_mixed_series(gen):
    ragged = {"a": [1.0, 2.0, 3.0, 4.0, 5.0], "b": [1.0, 2.0]}
    table = gen.result_view(
        {"test_id": "t::T::x", "status": "pass", "measured": ragged, "unit": "s"}
    )["table"]
    assert table["header"] == ["series", "index", "value"]


def test_single_unit_applied_to_single_series(gen):
    uneven = {"a": {"x": [1.0, 2.0, 3.0]}, "b": {"x": [4.0, 5.0]}}
    table = nested_view(gen, uneven, unit="s")["table"]
    assert table["header"] == ["group", "series", "index", "value [s]"]


def test_not_supported_row_still_reports_a_crash(gen, inputs, content):
    results = json.loads(inputs["results"].read_text())
    results[-1]["status"] = "error"
    inputs["results"].write_text(json.dumps(results))
    build(gen, inputs, content)
    lift = page(content, "std-t6")
    assert '{{< status "FAIL" >}}' in lift
    assert "NOT SUPPORTED" not in lift


# Verification objective overlap matrix


def overlap_entry(test_id, slug, status, objective=None, notes=None):
    row = {"id": test_id}

    if objective is not None:
        row["objective"] = objective

    if notes is not None:
        row["objective_notes"] = notes

    return {
        "row": row,
        "slug": slug,
        "status": status,
    }


def overlap_standard(sid, name, entries):
    return {
        "std": {"id": sid, "name": name},
        "entries": entries,
    }


def test_overlap_shared_objective(gen):
    objective = "Walking speed in a corridor"

    standards = [
        overlap_standard("rimea", "RiMEA", [
            overlap_entry("Test 1", "rimea-test-1", "PASS", objective),
        ]),
        overlap_standard("iso", "ISO", [
            overlap_entry("Test 2", "iso-test-2", "FAIL", objective),
        ]),
    ]

    matrix = gen.overlap_matrix(standards)

    rows = [
        line for line in matrix.splitlines()
        if line.startswith(f"| {objective} |")
    ]

    assert len(rows) == 1
    assert "[Test 1](standards/rimea/rimea-test-1/)" in rows[0]
    assert "[Test 2](standards/iso/iso-test-2/)" in rows[0]
    assert gen.status_chip("PASS") in rows[0]
    assert gen.status_chip("FAIL") in rows[0]


def test_overlap_missing_objective(gen, inputs, content):
    # The existing fixture contains no objective keys.
    build(gen, inputs, content)

    summary = (content / "_index.md").read_text()

    assert "Verification objective overlap" not in summary
    assert "References" in summary


def test_overlap_multiple_objectives_and_tests(gen):
    standards = [
        overlap_standard("rimea", "RiMEA", [
            overlap_entry("Test 2", "rimea-test-2", "PASS", "Upstairs"),
            overlap_entry("Test 3", "rimea-test-3", "PASS", "Downstairs"),
            overlap_entry("Test 4", "rimea-test-4", "PASS", "Upstairs"),
        ]),
        overlap_standard("iso", "ISO", [
            overlap_entry(
                "Test 3", "iso-test-3", "PASS",
                ["Upstairs", "Downstairs"],
            ),
        ]),
    ]

    matrix = gen.overlap_matrix(standards)

    upstairs = next(
        line for line in matrix.splitlines()
        if line.startswith("| Upstairs |")
    )
    downstairs = next(
        line for line in matrix.splitlines()
        if line.startswith("| Downstairs |")
    )

    assert "rimea-test-2/" in upstairs
    assert "rimea-test-4/" in upstairs
    assert "rimea-test-3/" in downstairs
    assert "iso-test-3/" in upstairs
    assert "iso-test-3/" in downstairs
    assert "<br>" in upstairs


def test_overlap_related_tests(gen):
    objective = "Congestion at a staircase"
    note = "Different verification criteria."

    standards = [
        overlap_standard("rimea", "RiMEA", [
            overlap_entry(
                "Test 13", "rimea-test-13", "PASS",
                objective, {objective: note},
            ),
        ]),
        overlap_standard("iso", "ISO", [
            overlap_entry(
                "Test 10", "iso-test-10", "NOT SUPPORTED", objective,
            ),
        ]),
    ]

    matrix = gen.overlap_matrix(standards)

    assert gen.md_link(
        "Test 13*", "standards/rimea/rimea-test-13/"
    ) in matrix
    assert note in matrix
    assert gen.status_chip("NOT SUPPORTED") in matrix


def test_overlap_excludes_single_standard_objectives(gen):
    standards = [
        overlap_standard("rimea", "RiMEA", [
            overlap_entry("Test 1", "rimea-test-1", "PASS", "Unique"),
            overlap_entry("Test 2", "rimea-test-2", "PASS", "Unique"),
            overlap_entry("Test 3", "rimea-test-3", "PASS", "Shared"),
            overlap_entry("Test 4", "rimea-test-4", "PASS"),
        ]),
        overlap_standard("iso", "ISO", [
            overlap_entry("Test 1", "iso-test-1", "PASS", "Shared"),
        ]),
    ]

    matrix = gen.overlap_matrix(standards)

    assert "| Shared |" in matrix
    assert "| Unique |" not in matrix
    assert "rimea-test-4/" not in matrix
