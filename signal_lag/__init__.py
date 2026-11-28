"""signal-lag: patent-landscape-style foresight on AI-safety research.

``__version__`` is the single source of version truth for the package. Keep it in step
with ``CITATION.cff`` (``version:``) and the git tag of the corresponding release — the
Zenodo archive cites all three, so a mismatch is visible in the published record.
"""

__version__ = "1.0.0"

#: Sent as the User-Agent by every outbound HTTP client in ``signal_lag.ingest``, so
#: upstream APIs can identify (and if necessary contact about) the traffic.
USER_AGENT = "signal-lag/%s (research foresight tool; +https://github.com/delschlangen/signal-lag)" % __version__
