from conftest import DATA

from contractguard.cli import main


def test_cli_review_writes_html(tmp_path, capsys):
    out = tmp_path / "r.html"
    code = main(["review", str(DATA / "contracts" / "saas_msa.txt"), "--html", str(out), "--no-color"])
    assert code == 0 and out.read_text().startswith("<!doctype html>")
    assert "ContractGuard Review" in capsys.readouterr().out


def test_cli_fail_on_gate():
    assert main(["review", str(DATA / "contracts" / "saas_msa.txt"), "--json", "--fail-on", "50"]) == 1
