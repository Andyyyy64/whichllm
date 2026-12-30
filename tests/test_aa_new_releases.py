"""Open-weights releases on the AA leaderboard that had no Hub mapping.

AA lists Qwen4 35B A3B at 24.7 on index v5 (85.2 on whichllm's scale), Inkling
2 Mini at 20.1 and a dozen more open releases, but a live AA row is dropped
unless data/aa_names.json maps it to a repository. None of them was mapped,
so every Qwen4 upload ranked on its parameter count alone.
"""

from __future__ import annotations

import pytest

from whichllm.engine.ranking_filters import _generation_bonus
from whichllm.models.benchmark_sources.aa_index import (
    _AA_CANON_TO_HF_IDS,
    AA_NAME_TO_HF_IDS,
    _canonical_name,
)
from whichllm.models.hf import _FRONTIER_MODEL_IDS


def _mapped(display_name: str) -> list[str]:
    # The lookup fetch_aa_index_scores() makes for a leaderboard row.
    return AA_NAME_TO_HF_IDS.get(display_name) or _AA_CANON_TO_HF_IDS.get(
        _canonical_name(display_name), []
    )


@pytest.mark.parametrize(
    ("leaderboard_name", "repo"),
    [
        # Names as the leaderboard spells them on 2026-12-07.
        ("Qwen4 35B A3B (Xhigh)", "Qwen/Qwen4-35B-A3B"),
        ("Qwen4 35B A3B (Xhigh)", "Qwen/Qwen4-35B-A3B-FP8"),
        ("Inkling 2 Mini", "thinkingmachines/Inkling-2-Mini"),
        ("Inkling 2 Small", "thinkingmachines/Inkling-2-Small"),
        ("Tencent Hy4 Flash", "tencent/Hy4-flash"),
        ("Ling-3.2-air", "inclusionAI/Ling-3.2-air"),
        ("ERNIE 5.5 Flash Preview", "baidu/ERNIE-5.5-Flash-Preview"),
        ("MiniCPM5-15B-A2.5B", "openbmb/MiniCPM5-15B-A2.5B"),
        ("Gemma 4 E4B (Reasoning)", "google/gemma-4-E4B-it"),
        ("LFM3-1.7B", "LiquidAI/LFM3-1.7B"),
        ("K2 Horizon MoVA 36B A4B", "IFM/K2-Horizon-MoVA-36B-A4B"),
    ],
)
def test_open_releases_on_the_leaderboard_map_to_their_repos(leaderboard_name, repo):
    assert repo in _mapped(leaderboard_name)


def test_closed_releases_stay_unmapped():
    # Qwen4 Max is an API model; its 42.8 must not land on the 35B.
    assert _mapped("Qwen4 Max") == []


def test_qwen4_takes_the_newest_qwen_bonus_without_moving_the_others():
    # A step of its own would lower Qwen3.8's bonus and every older one's.
    assert _generation_bonus("Qwen/Qwen4-35B-A3B") == _generation_bonus(
        "Qwen/Qwen3.8-27B"
    )
    assert _generation_bonus("Qwen/Qwen3.8-27B") > _generation_bonus("Qwen/Qwen3.6-27B")
    assert _generation_bonus("unsloth/Qwen4-35B-A3B-GGUF") == _generation_bonus(
        "Qwen/Qwen4-35B-A3B"
    )


def test_the_index_fetches_qwen4():
    assert "Qwen/Qwen4-35B-A3B" in _FRONTIER_MODEL_IDS


def test_the_index_fetches_muse_glimmer_1_5():
    assert "meta-models/Muse-Glimmer-1.5-30B" in _FRONTIER_MODEL_IDS
