"""Fixed `prune_probe` variants, so several probes share ONE baseline in a single comparison:

    ./jb compare jevbench.techniques.prune_probe_variants:Drop30 \
                 jevbench.techniques.prune_probe_variants:TextEmpty ... --out results/prune-probe

Each variant changes exactly one thing (see prune_probe.py). Names are what reports show.
"""

from .prune_probe import PruneProbe


class Drop30(PruneProbe):
    name = "probe_drop30"
    defaults = {"drop": 0.3}


class Drop60(PruneProbe):
    name = "probe_drop60"
    defaults = {"drop": 0.6}


class TextEmpty(PruneProbe):
    name = "probe_text_empty"
    defaults = {"text": "empty"}


class Text1500(PruneProbe):
    name = "probe_text1500"
    defaults = {"text": 1500}


class Labels20(PruneProbe):
    name = "probe_labels20"
    defaults = {"label_chars": 20}


class Shuffle(PruneProbe):
    name = "probe_shuffle"
    defaults = {"shuffle": True}


ALL = ["Drop30", "Drop60", "TextEmpty", "Text1500", "Labels20", "Shuffle"]
