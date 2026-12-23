from talking_head.text import is_finish_phrase, split_sentences


def test_splits_sentences_across_token_boundaries():
    tokens = ["Hel", "lo the", "re.", " How are", " you? ", "Fine"]
    assert list(split_sentences(tokens)) == ["Hello there.", "How are you?", "Fine"]


def test_yields_a_sentence_before_the_stream_ends():
    seen = []

    def tokens():
        for token in ["One. ", "Two."]:
            seen.append(token)
            yield token

    assert next(split_sentences(tokens())) == "One."
    assert seen == ["One. "]


def test_keeps_decimals_and_closing_quotes_together():
    assert list(split_sentences(['Pi is 3.14 or so. "Really?" Yes!'])) == ["Pi is 3.14 or so.", '"Really?"', "Yes!"]


def test_empty_stream_yields_nothing():
    assert list(split_sentences(["", "  "])) == []


def test_finish_phrases():
    assert is_finish_phrase(" The end. ")
    assert is_finish_phrase("Finish!")
    assert not is_finish_phrase("Did you finish it?")
