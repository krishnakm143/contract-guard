from contractguard.segmenter import segment


def test_segments_numbered_headings_and_subsections():
    text = """MASTER AGREEMENT

This agreement is made between Acme Corp and Beta LLC for testing purposes only.

Section 1 - Fees and Payment
Customer shall pay all invoices within thirty (30) days.

ARTICLE II. TERM
This Agreement continues for one (1) year from the Effective Date.

3. GENERAL
3.1 Governing Law. This Agreement is governed by the laws of the State of Delaware.
3.2 Assignment. Neither party may assign this Agreement without the prior written consent of the other party.
"""
    segs = segment(text)
    headings = [s.heading for s in segs]
    assert headings == ["Master Agreement", "Fees and Payment", "Term", "Governing Law", "Assignment"]
    assert segs[3].number == "3.1"
    assert "Delaware" in segs[3].text


def test_unstructured_text_returns_single_segment():
    segs = segment("the parties agree to cooperate in good faith on all matters going forward")
    assert len(segs) == 1


def test_sample_contracts_segment_fully(contracts):
    counts = {name: len(segment(text)) for name, text in contracts.items()}
    assert counts == {"nda.txt": 10, "saas_msa.txt": 15, "employment_agreement.txt": 10}
