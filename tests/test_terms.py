from lipreader.terms import Terms


def test_preferred_spelling_never_inserts_missing_words():
    terms = Terms(["GitHub", "Leila", "New York"])
    assert (
        terms.spell("Open git hub with leila in new york") == "Open GitHub with Leila in New York"
    )
    assert terms.spell("A githubber and a lawyer") == "A githubber and a lawyer"
    assert terms.spell("gone") == "gone"
    assert not terms.bonus("a hub")
    assert terms.bonus("git hub") == terms.bonus("github github")


def test_bound_dictionary_variants_and_reject_punctuation():
    terms = Terms(["A B", "A B C", "<img>", "123", "four fine words are enough"])
    assert terms.spell("a b c") == "A B C"
    assert len(terms.names) == 2
    assert Terms().spell("Hello World") == "Hello World"
