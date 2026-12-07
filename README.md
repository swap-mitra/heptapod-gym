# Heptapod Gym

A multi-turn RL environment for enterprise integration work, built on [Heptapod](https://github.com/swap-mitra/heptapod). An agent completes support-desk tasks across REST, SQL and SOAP backends, and a verifier scores the backends' final state, not the transcript.

Early development. `spike/tool_route.py` compares two ways of exposing Heptapod's tools through OpenEnv; run it with `uv run python spike/tool_route.py` from a checkout next to Heptapod's.
