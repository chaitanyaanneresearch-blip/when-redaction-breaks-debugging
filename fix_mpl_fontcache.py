"""One-off fix for matplotlib on macOS 27: `system_profiler SPFontsDataType` no longer returns an `_items`
list, so building the font cache raises KeyError('_items') on `import matplotlib.pyplot`. This builds the
cache once with that call returning an empty list; fonts are still found by matplotlib's directory scan, and
later imports read the saved cache. Re-run after upgrading matplotlib if the error comes back."""
import plistlib, subprocess
_orig = subprocess.check_output
def _patched(cmd, *a, **k):
    if isinstance(cmd, (list, tuple)) and cmd[:1] == ["system_profiler"]:
        return plistlib.dumps([{"_items": []}])
    return _orig(cmd, *a, **k)
subprocess.check_output = _patched
import matplotlib.font_manager as fm
subprocess.check_output = _orig
print("font cache built:", len(fm.fontManager.ttflist), "fonts;", "DejaVu Sans" in {f.name for f in fm.fontManager.ttflist})
