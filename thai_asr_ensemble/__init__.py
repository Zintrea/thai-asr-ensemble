"""Thai ASR ensemble: run several Thai speech-to-text models, vote syllable by
syllable (ROVER-style), let an LLM pick only among the candidates the models
proposed, and flag what is still uncertain for a human to listen to."""

__version__ = "0.1.0"

DEFAULT_ENGINES = ["visai", "openthai_offline", "pathumma"]   # best vote on three real recordings, see docs/LOG.md
