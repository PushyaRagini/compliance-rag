from scripts.fetch_ecfr import to_markdown

from compliance_rag.chunking import chunk_document

XML = b"""<DIV5 N="164" TYPE="PART"><DIV8 N="164.312" TYPE="SECTION">
<HEAD>\xc2\xa7 164.312   Technical safeguards.</HEAD><P>(a) <I>Access control.</I> Implement policies.</P>
<P>(b) Audit controls.</P></DIV8><DIV8 N="164.999" TYPE="SECTION"><HEAD>\xc2\xa7 164.999 Other.</HEAD><P>x</P></DIV8></DIV5>"""


def test_ecfr_xml_becomes_a_loadable_document():
    chunks, bad = chunk_document(to_markdown(XML, "d", "HIPAA", 45, 164, {"164.312"}))
    assert not bad and len(chunks) == 1
    assert chunks[0].citation == "45 CFR 164.312" and chunks[0].heading == "Technical safeguards."
    assert "Access control. Implement" in chunks[0].text
