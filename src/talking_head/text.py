"""Text handling for the conversation loop, free of any model or audio dependency."""
import re

SENTENCE_END = re.compile(r'[.!?…]+["\')\]]?\s')
FINISH_PHRASES = {"finish", "the end"}


def split_sentences(tokens):
    """Yield complete sentences from a stream of text tokens as soon as each one ends."""
    buf = ""
    for token in tokens:
        buf += token
        while (m := SENTENCE_END.search(buf)):
            sentence, buf = buf[:m.end()].strip(), buf[m.end():]
            yield sentence
    if buf.strip():  # the last sentence often has no trailing space
        yield buf.strip()


def is_finish_phrase(text):
    return text.strip().rstrip(".!?").lower() in FINISH_PHRASES
