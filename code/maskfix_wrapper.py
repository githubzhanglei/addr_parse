"""Runtime correction of upstream lexicon padding-mask polarity."""
import inspect
import sys
import textwrap
from runtime_resources import GT
OLD = 'socres.masked_fill_(word_mask.bool(), -1e9)'
NEW = 'socres.masked_fill_(~word_mask.bool(), -1e9)'
def apply_patch():
    """Replace WordEmbeddingAdapter.forward in the shared `model.lebert` module."""
    if str(GT) not in sys.path:
        sys.path.insert(0, str(GT))
    import model.lebert as lebert  # the same module object the trainer will import
    forward = lebert.WordEmbeddingAdapter.forward
    saved = getattr(forward, "_address_mask_sources", None)
    if saved is not None:
        return lebert, *saved
    original = textwrap.dedent(inspect.getsource(forward))
    if original.count(OLD) != 1 or NEW in original:
        raise SystemExit("MASKFIX_SOURCE_MISMATCH")
    fixed = original.replace(OLD, NEW)
    namespace: dict = {}
    exec(compile(fixed, "<maskfix WordEmbeddingAdapter.forward>", "exec"),
         lebert.__dict__, namespace)
    namespace["forward"]._address_mask_sources = (original, fixed)
    lebert.WordEmbeddingAdapter.forward = namespace["forward"]
    return lebert, original, fixed
