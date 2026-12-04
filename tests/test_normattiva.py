from nostrano.corpus.normattiva import clean_article_text


def test_removes_header_heading_and_markers():
    raw = " Art. 2. \n \n (Pene accessorie militari). \n Quando nelle leggi ((si fa menzione)) di pene.\n"
    assert clean_article_text(raw) == "Quando nelle leggi si fa menzione di pene."


def test_removes_republic_preamble():
    raw = ("IL PRESIDENTE DELLA REPUBBLICA\nVisto l'articolo 87 della Costituzione;\n"
           "E M A N A\nil seguente decreto:\nArt. 1\nAmbito di applicazione.\nIl presente regolamento disciplina.")
    assert clean_article_text(raw).endswith("Il presente regolamento disciplina.")
    assert "Visto" not in clean_article_text(raw)


def test_removes_royal_preamble():
    raw = ("VITTORIO EMANUELE III\nPER GRAZIA DI DIO\nVista la legge 25 novembre 1926;\n"
           "Abbiamo decretato e decretiamo:\nArt. 1.\nLe pene sono ragguagliate.")
    assert clean_article_text(raw) == "Le pene sono ragguagliate."


def test_drops_update_notes():
    raw = "Il testo vigente.\n---------------\nAGGIORNAMENTO (3)\nLa legge ha disposto..."
    assert clean_article_text(raw) == "Il testo vigente."


def test_legacy_accents():
    from nostrano.corpus.text import fix_legacy_accents

    assert fix_legacy_accents("la capacita' e' piena, perche' ne' l'uno.") == "la capacità è piena, perché né l'uno."
    assert fix_legacy_accents("un po' di tempo") == "un po' di tempo"


def test_jurifindit_match():
    from nostrano.corpus.exclusion import is_jurifindit_act

    keys = {("2023-03-31", 36), ("1947-12-27", None)}
    assert is_jurifindit_act("2023-03-31", "36", keys)
    assert not is_jurifindit_act("2023-03-31", "37", keys)
    assert is_jurifindit_act("1947-12-27", "1", keys)


def test_removes_any_enacting_formula_and_repeated_heading():
    raw = ("IL CAPO PROVVISORIO DELLO STATO\nVisto il decreto;\nil seguente decreto legislativo:\n"
           "Art. 1.\nDisposizioni transitorie\nLe strutture esistenti sono fatte salve.")
    assert clean_article_text(raw, "Disposizioni transitorie") == "Le strutture esistenti sono fatte salve."


def test_table_detection():
    from nostrano.corpus.text import looks_like_table

    table = "Grado dei Posti\n9° - Assistenti capi........ 12\n10° - Assistenti........ 25\n11° - Altri....... 30"
    assert looks_like_table(table)
    assert not looks_like_table("1. Il presente decreto entra in vigore.\n2. Le norme si applicano dal 2024.")


def test_drops_closing_formula_with_signatures():
    raw = ("Art. 1\n1. La presente legge entra in vigore domani.\n"
           "La presente legge, munita del sigillo dello Stato, sarà inserita nella Raccolta ufficiale.\n"
           "Data a Roma, addì 21 febbraio 2006\nCIAMPI\nBerlusconi, Presidente del Consiglio dei Ministri\n"
           "Visto, il Guardasigilli: Castelli")
    assert clean_article_text(raw) == "1. La presente legge entra in vigore domani."


def test_conversion_law_with_articolo_unico():
    raw = ("La Camera dei deputati ed il Senato della Repubblica hanno approvato;\nIL PRESIDENTE DELLA REPUBBLICA\n"
           "PROMULGA\nla seguente legge:\nArticolo unico\nIl decreto-legge è convertito in legge.")
    assert clean_article_text(raw) == "Il decreto-legge è convertito in legge."


def test_enacting_formula_without_header():
    raw = ("IL PRESIDENTE DELLA REPUBBLICA\nVisto l'art. 4 del decreto;\nPromulga\n"
           "il seguente decreto legislativo, approvato dal Consiglio dei Ministri:\nLe tabelle sono sostituite.")
    assert clean_article_text(raw) == "Le tabelle sono sostituite."


def test_typographic_apostrophe_accents():
    from nostrano.corpus.text import fix_legacy_accents

    assert fix_legacy_accents("le modalita’ e l’attivita’ nonche’ altro") == "le modalità e l’attività nonché altro"


def test_article_header_is_not_a_table_row():
    from nostrano.corpus.text import looks_like_table

    prose = "Art. 18\n3. Per i contratti collettivi decentrati la sottoscrizione è autorizzata nei limiti di legge."
    assert not looks_like_table(prose)
    assert looks_like_table("Tabella\nA 12 34\nB 56 78\nC 90 12\nD 34 56")


def test_closing_formula_variants():
    from nostrano.corpus.normattiva import clean_article_text
    text = ("Art. 1\n1. La norma si applica dal 1 gennaio.\n"
            "Il presente decreto, munito del sigillo di Stato, sarà inserito nella Raccolta ufficiale.\n"
            "Roma addì 28 novembre 1987\nIl Ministro: LA PERGOLA Visto, il Guardasigilli: VASSALLI")
    cleaned = clean_article_text(text, "")
    assert "sigillo" not in cleaned and "VASSALLI" not in cleaned
    assert "si applica dal 1 gennaio" in cleaned


def test_spaced_dot_leaders_are_table_rows():
    from nostrano.corpus.text import looks_like_table
    rows = "\n".join(f"grado {i} . . . . . . . . L. {i}00" for i in range(5))
    assert looks_like_table("Misura mensile:\n" + rows)
