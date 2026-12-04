"""Fixed `draft_then_jev` variants (thresholds chosen BEFORE any test run; see experiments/draft_then_jev.md).

Real setting (Jev is the policy, Laya drafts):
    ./jb compare prune_actions jevbench.techniques.draft_variants:LayaPrune15 \
        jevbench.techniques.draft_variants:LayaSkip jevbench.techniques.draft_variants:LayaSkipPrune --tasks 100

Stand-in setting (Laya plays Jev, so drafting needs a SMALLER model):
    JEVBENCH_JEV_URL=http://127.0.0.1:8791 ./jb compare prune_actions \
        jevbench.techniques.draft_variants:LexPrune15 jevbench.techniques.draft_variants:ChatPrune15 \
        jevbench.techniques.draft_variants:ChatSkipPrune --tasks 30
"""

from .draft import DraftThenJev


# ---- Jev + Laya drafter (the intended method)
class LayaPrune15(DraftThenJev):
    """Prune only: Jev sees Laya's top-15 elements; re-ask on the full page if Jev's confidence < 0.5."""
    name = "laya_prune15"
    group = "B"
    defaults = {"drafter": "laya", "keep": 15, "accept": None, "rescue": 0.5}


class LayaPrune25(DraftThenJev):
    name = "laya_prune25"
    group = "B"
    defaults = {"drafter": "laya", "keep": 25, "accept": None, "rescue": 0.5}


class LayaSkip(DraftThenJev):
    """Predict only: take Laya's action when P(op)*P(target) >= 0.9, otherwise plain Jev on the full page."""
    name = "laya_skip90"
    defaults = {"drafter": "laya", "keep": None, "accept": 0.9, "rescue": None}


class LayaSkipPrune(DraftThenJev):
    """Both: confident Laya steps skip Jev; the rest go to Jev on Laya's top-15 (rescued if Jev is unsure)."""
    name = "laya_skip90_prune15"
    defaults = {"drafter": "laya", "keep": 15, "accept": 0.9, "rescue": 0.5}


# ---- stand-in runs (Laya plays Jev): a smaller drafter
class LexPrune15(DraftThenJev):
    """No-model ranking (word overlap), same pruning/rescue rule as LayaPrune15: the floor for any drafter."""
    name = "lex_prune15"
    group = "B"
    defaults = {"drafter": "lexical", "keep": 15, "accept": None, "rescue": 0.5}


class ChatPrune15(DraftThenJev):
    """qwen2.5:0.5b ranks; Jev (here: Laya) sees its top-15."""
    name = "chat_prune15"
    group = "B"
    defaults = {"drafter": "chat", "keep": 15, "accept": None, "rescue": 0.5}


class ChatSkipPrune(DraftThenJev):
    name = "chat_skip90_prune15"
    defaults = {"drafter": "chat", "keep": 15, "accept": 0.9, "rescue": 0.5}


# ---- + text cut to 1500 chars (added after the prune_probe stand-in run showed it is ~free: -15% tokens,
#      99.7% same decision). Declared before any draft_then_jev run.
class LayaPrune15Text(DraftThenJev):
    name = "laya_prune15_text1500"
    group = "B"
    defaults = {"drafter": "laya", "keep": 15, "text_chars": 1500, "accept": None, "rescue": 0.5}


class LayaSkipPruneText(DraftThenJev):
    name = "laya_skip90_prune15_text1500"
    defaults = {"drafter": "laya", "keep": 15, "text_chars": 1500, "accept": 0.9, "rescue": 0.5}


class LexPrune15Text(DraftThenJev):
    name = "lex_prune15_text1500"
    group = "B"
    defaults = {"drafter": "lexical", "keep": 15, "text_chars": 1500, "accept": None, "rescue": 0.5}


# ---- adaptive pruning (answers "what if Laya prunes the right element?"): prune only when Laya's probability is
#      concentrated; when the top 20 elements do not hold 95% of it, send Jev the full page. Declared before any run.
class LayaPruneAdaptive(DraftThenJev):
    name = "laya_prune_mass95"
    group = "B"
    defaults = {"drafter": "laya", "keep": 20, "keep_mass": 0.95, "keep_min": 5, "text_chars": 1500,
                "accept": None, "rescue": 0.5}


class LayaSkipPruneAdaptive(DraftThenJev):
    name = "laya_skip90_prune_mass95"
    defaults = {"drafter": "laya", "keep": 20, "keep_mass": 0.95, "keep_min": 5, "text_chars": 1500,
                "accept": 0.9, "rescue": 0.5}
