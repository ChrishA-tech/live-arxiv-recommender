"""Named error types. Every failure path raises one of these loudly.

There is no silent fallback anywhere in this project: if live data cannot
be fetched, parsed, or validated, the run stops with a named error.
"""


class RecommenderError(Exception):
    """Base class for all named errors raised by this project."""


class ConfigError(RecommenderError):
    """Invalid user configuration, for example an out-of-range option."""


class DisallowedHostError(RecommenderError):
    """A URL pointed at a host or scheme outside the allowlist."""


class ArxivFetchError(RecommenderError):
    """The live arXiv API request failed after all retries."""


class ArxivParseError(RecommenderError):
    """The arXiv API response was not well-formed Atom XML."""


class SchemaValidationError(RecommenderError):
    """A catalogue entry was missing a required field or held a bad value."""


class EmptyCatalogueError(RecommenderError):
    """The live catalogue returned zero usable papers."""


class EmptyVocabularyError(RecommenderError):
    """TF-IDF fitting produced an empty vocabulary."""


class UnknownPaperError(RecommenderError):
    """A requested seed paper id was not present in the live catalogue."""
