"""File-system plumbing of the MM Nodepack: origin lookup for uploads, the unified
target resolution (single file + batch), folder batch picking, and the per-mode
last-dialog folder memory (stored in ComfyUI's temp dir, never in the repository).

With the file access policy active (shared server) every resolution authorizes
its results before any further use: sources and folders against the approved
read roots (ComfyUI input/output) and targets against the output root."""
import json
import logging
import os
import random
import threading

from .common import (
    _FMT_EXT,
    IMAGE_EXTS,
    LRUCache,
    _clean,
    _ext_for,
    _pick_free,
    authorize,
    get_folder_paths,
    list_folder_images,
)

# The three values of the MMPreviewSave `save_dir` input: they decide WHERE a
# save lands (the filename_prefix only decides what it is called in that folder).
SAVE_DIR_LOAD = "load image folder"
SAVE_DIR_OUTPUT = "output folder"
SAVE_DIR_CUSTOM = "custom folder"
SAVE_DIRS = (SAVE_DIR_LOAD, SAVE_DIR_OUTPUT, SAVE_DIR_CUSTOM)

_ORIGIN_CACHE = LRUCache(64)  # (upload path, mtime, size) -> identical originals in the output tree

_last_dir_lock = threading.Lock()  # serializes read-modify-write of the last-dir memory file
_corrupt_last_dir_warned = False  # a corrupt memory file is logged once per process


def _md5(p: str) -> str:
    import hashlib
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _files_of_size(root: str, size: int) -> list:
    """All files below `root` with exactly `size` bytes (scandir: sizes come with the listing)."""
    hits, stack = [], [root]
    while stack:
        d = stack.pop()
        try:
            with os.scandir(d) as it:
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            stack.append(e.path)
                        elif e.stat(follow_symlinks=False).st_size == size:
                            hits.append(e.path)
                    except OSError:
                        pass
        except OSError:
            pass
    return hits


def find_origin_files(src: str, out_dir: str, forced: bool = False) -> list:
    """An upload is a copy: find its original(s) in the output tree. Same name + same content
    first, else any file with the same content (uploads renamed to 'image (3).png').
    Several hits = identical copies in different folders (the browser never sends the real
    location, so the caller has to ask). Pasted bitmaps have no original -> []. Cached.
    With the policy active (or `forced`, e.g. a non-local request on a private
    server) both the upload and the scanned tree must be in the approved read
    roots (checked before the scan)."""
    authorize(src, "read", forced=forced)
    authorize(out_dir, "read", forced=forced)
    try:
        st = os.stat(src)
    except OSError:
        return []
    key = (os.path.abspath(src), st.st_mtime, st.st_size)
    if key in _ORIGIN_CACHE:
        return _ORIGIN_CACHE[key]
    same = _files_of_size(out_dir, st.st_size)
    named = [p for p in same if os.path.basename(p) == os.path.basename(src)]
    res = []
    if same:
        want = _md5(src)
        res = [p for p in named if _md5(p) == want] or [p for p in same if _md5(p) == want]
    res.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    _ORIGIN_CACHE[key] = res
    return res


def find_origin_file(src: str, out_dir: str, forced: bool = False):
    """The original of an upload when it is unambiguous (exactly one copy), else None."""
    f = find_origin_files(src, out_dir, forced=forced)
    return f[0] if len(f) == 1 else None


def find_origin(src: str, out_dir: str, forced: bool = False):
    """Folder of the original of an upload (see find_origin_file) or None."""
    f = find_origin_file(src, out_dir, forced=forced)
    return os.path.dirname(f) if f else None


def source_save_dir(src: str, forced: bool = False) -> str:
    """Folder for saves of `src`: next to the file – except uploads in ComfyUI/input
    (only a copy of the user's file): those go next to the original in ComfyUI/output when it
    is found there (same name + content), else to ComfyUI/output (same subfolder).
    With the policy active (or `forced`) the result must be a write location (output root)."""
    d = os.path.dirname(os.path.abspath(src))
    try:
        fp = get_folder_paths()
        inp = os.path.abspath(fp.get_input_directory())
        if os.path.commonpath([inp, os.path.abspath(src)]) == inp:
            out = fp.get_output_directory()
            d = find_origin(src, out, forced=forced) or os.path.normpath(os.path.join(out, os.path.relpath(d, inp)))
    except Exception:
        pass
    authorize(d, "write", forced=forced)
    return d


# Backwards-compatible alias: the function used to be named save_dir, before
# the MMPreviewSave `save_dir` input (the save-location switch) took the name.
save_dir = source_save_dir


def resolve_source(image: str, path: str, forced: bool = False) -> str:
    """`path` (stripped, quotes removed) wins; else the upload combo via folder_paths.
    The file must exist, else ValueError with the path. With the file access
    policy active (shared server) or `forced` (a non-local request on a private
    server) the resolved file must live in the approved read roots."""
    p = _clean(path)
    if p:
        p = os.path.abspath(p)
    else:
        p = get_folder_paths().get_annotated_filepath(image)
    # authorize BEFORE the existence check: a restricted request must not be
    # able to probe file existence outside the approved roots
    authorize(p, "read", forced=forced)
    if not os.path.isfile(p):
        raise ValueError(f"source file not found: {p}")
    return p


def pick_position(files: list, batch_mode: bool = False, index: int = 1) -> int:
    """0-based position of the picked image inside an already sorted (natural
    order) list: incremental (1-based index, 1 = first image, wraps after the
    last) or random (seeded by index). Using the caller's own listing keeps
    the picked file, the reported position and any list output consistent
    (no second scan that could disagree with the first)."""
    count = len(files)
    if count == 0:
        raise ValueError("no images found in folder")
    if batch_mode:
        return random.Random(int(index)).randrange(count)
    return (max(1, int(index)) - 1) % count


def resolve_folder_image(folder: str, batch_mode: bool = False, index: int = 1, forced: bool = False) -> tuple:
    """Pick one image from `folder` (see pick_position for the modes).
    Returns (abs_path, position_0_based, total_count)."""
    files = list_folder_images(folder, forced=forced)
    if not files:
        raise ValueError(f"no images found in folder: {os.path.abspath(_clean(folder))}")
    pos = pick_position(files, bool(batch_mode), int(index))
    return files[pos], pos, len(files)


def _default_ext(src, fmt: str) -> str:
    """Extension for a target whose prefix carries no image extension: the format
    widget (same as source -> the source image's own extension; without a source
    .png unless another concrete format is set)."""
    if src:
        return _ext_for(src, fmt)
    return ".png" if fmt == "same as source" else _FMT_EXT.get(fmt, ".png")


def resolve_save_folder(source, mode: str, custom_folder: str, forced: bool = False) -> str:
    """The folder a save lands in, chosen by `mode` (the MMPreviewSave save_dir
    input; the filename_prefix is ALWAYS relative to the result):
      - "load image folder": the folder of `source` (uploads resolve to the
        original's folder or the mirrored output location, see
        source_save_dir()); without a source: ComfyUI's output dir (this
        source-less fallback applies to this mode only)
      - "output folder": ComfyUI's output dir (the source only feeds %source%)
      - "custom folder": `custom_folder` (quotes stripped) – an absolute path
        is used as-is and must be an existing folder; a relative path
        (renders/v2) is inside the output dir (core convention), created when
        missing, and cannot escape it. An empty, missing or escaping path
        raises ValueError – there is never a silent fallback.
    With the policy active (or `forced`) the folder must be a write location
    (output root)."""
    out = os.path.abspath(get_folder_paths().get_output_directory())
    if mode == SAVE_DIR_CUSTOM:
        cf = _clean(custom_folder)
        if not cf:
            raise ValueError("custom folder is missing: pick a folder or switch save_dir")
        cf = cf.replace("\\", "/")
        if os.path.isabs(cf):
            d = os.path.abspath(cf)
            if not os.path.isdir(d):
                raise ValueError(f"custom folder not found: {cf}")
            folder = d
        else:
            folder = os.path.abspath(os.path.join(out, cf))
            try:
                escapes = os.path.commonpath([out, folder]) != out
            except ValueError:  # different drive: definitely outside the output dir
                escapes = True
            if escapes:
                raise ValueError(f"custom folder outside output: {cf}")
            os.makedirs(folder, exist_ok=True)
    elif mode == SAVE_DIR_OUTPUT or not source:
        # "output folder" mode – and "load image folder" without a source,
        # where the output dir is the only folder that exists
        folder = out
    else:  # SAVE_DIR_LOAD with a source (routes normalize unknown modes to it)
        folder = source_save_dir(source, forced=forced)
    authorize(folder, "write", forced=forced)
    return folder


def prefix_target_base(source, prefix: str, fmt: str, folder: str):
    """Shared core of next_target(), resolve_save_target() and resolve_targets():
    returns (base, ext) – base = target path without extension, may contain '#'.

    `folder` = the folder the prefix is relative to (see resolve_save_folder);
    `prefix` (filename_prefix grammar, cf. legacy_save_settings()):
      - quotes are removed; an empty prefix means the default "%source%_#"
      - %source% = the source file name without extension ("preview" without a source)
      - the prefix is ALWAYS relative to `folder`: a file name and optional
        subfolders (render, v2/render); an absolute prefix or a ".." path that
        escapes the folder raises ValueError (the folder is chosen with the
        save_dir input, never with the prefix)
      - a trailing image extension in the prefix wins over the format widget,
        otherwise the format decides (see _default_ext)
    """
    pfx = _clean(prefix).replace("\\", "/")
    if not pfx:
        pfx = "%source%_#"
    src = os.path.abspath(str(source)) if source else None
    stem = os.path.splitext(os.path.basename(src))[0] if src else "preview"
    pfx = pfx.replace("%source%", stem)
    if os.path.isabs(pfx):
        raise ValueError("filename_prefix must be a name, set the folder with save_dir")
    base = os.path.abspath(os.path.join(folder, pfx))
    try:
        # base == folder ("." or "sub/..") would name the folder itself, i.e. a
        # sibling file "<folder>.png" outside it
        escapes = os.path.commonpath([folder, base]) != folder or base == folder
    except ValueError:  # different drive: base is definitely outside the folder
        escapes = True
    if escapes:
        raise ValueError("filename_prefix must be a name, set the folder with save_dir")
    root, bext = os.path.splitext(base)
    if bext.lower() in IMAGE_EXTS:
        ext = bext.lower()
        base = root
    else:
        ext = _default_ext(src, fmt)
    return base, ext


def legacy_save_settings(suffix: str, save_as: str) -> tuple:
    """Map a legacy (suffix, save_as) pair onto (save_dir, custom_folder, prefix)
    – the same rule the browser-side migration applies (web/lib/mm_prefix.mjs,
    legacySaveSettings; the browser can only detect a folder by a trailing
    slash, the server additionally recognizes an existing directory):
      - empty save_as: "load image folder" + "%source%" + suffix
      - relative save_as: "load image folder" + save_as (a name relative to
        the source folder, exactly like the old behaviour)
      - absolute save_as naming a folder (trailing slash or an existing
        directory): "custom folder" + that folder + the default prefix
      - absolute save_as naming a file: "custom folder" + its dirname +
        its basename as prefix
    """
    sa = _clean(save_as)
    if not sa:
        return (SAVE_DIR_LOAD, "", "%source%" + _clean(suffix))
    if not os.path.isabs(sa):
        return (SAVE_DIR_LOAD, "", sa)
    if sa.endswith(("/", "\\")) or os.path.isdir(sa):
        return (SAVE_DIR_CUSTOM, sa.rstrip("/\\"), "%source%_#")
    return (SAVE_DIR_CUSTOM, os.path.dirname(sa), os.path.basename(sa))


def next_target(source: str, prefix: str = "%source%_#", fmt: str = "same as source",
                forced: bool = False, save_dir: str = SAVE_DIR_LOAD,
                custom_folder: str = "") -> str:
    """Absolute target path for the next saved image. Never overwrites.

    `save_dir`/`custom_folder` choose the folder the prefix is relative to
    (resolve_save_folder); `prefix` follows the filename_prefix grammar of
    prefix_target_base(): '#' = smallest free number (haus_1.png, then
    haus_2.png); no '#' and the file exists -> _2, _3 ... (never overwrite).

    With the policy active (or `forced`) the target must be a write location
    (output root); the source itself is authorized by the caller (route
    handler / node).
    """
    src = _clean(source)
    if not src:
        raise ValueError("next_target: empty source path")
    src = os.path.abspath(src)
    if not os.path.isfile(src):
        raise ValueError(f"next_target: source not found: {src}")
    folder = resolve_save_folder(src, save_dir, custom_folder, forced=forced)
    base, ext = prefix_target_base(src, prefix, fmt, folder)
    t = os.path.abspath(_pick_free(base, ext))
    authorize(t, "write", forced=forced)
    return t


def resolve_save_target(source, prefix: str, fmt: str, forced: bool = False,
                        save_dir: str = SAVE_DIR_LOAD, custom_folder: str = ""):
    """Next free save target, also for saves with NO source (e.g. a txt2img
    preview). With a source: same rules as next_target() (ValueError when the
    source is missing). Without a source: %source% resolves to "preview" and
    the "load image folder" mode falls back to ComfyUI's output dir. The
    prefix is always relative to the save_dir folder (never absolute, never
    escaping it). Never overwrites. With the policy active (or `forced`) the
    target must be a write location (output root)."""
    src = _clean(source)
    if src:
        src = os.path.abspath(src)
        if not os.path.isfile(src):
            raise ValueError(f"source not found: {src}")
    else:
        src = None
    folder = resolve_save_folder(src, save_dir, custom_folder, forced=forced)
    base, ext = prefix_target_base(src, prefix, fmt, folder)
    t = os.path.abspath(_pick_free(base, ext))
    authorize(t, "write", forced=forced)
    return t


def resolve_targets(images, source, prefix: str, fmt: str, forced: bool = False,
                    save_dir: str = SAVE_DIR_LOAD, custom_folder: str = "") -> list:
    """One target per image in the batch – running numbers (haus_1, haus_2, ...),
    never overwriting. Same rules as next_target, but the batch reserves its own
    numbers (the files do not exist on disk while they are computed).
    `source` = absolute source path or None (no source: the output dir).
    `save_dir`/`custom_folder` choose the folder (resolve_save_folder); with the
    policy active (or `forced`) every target must be a write location (output root)."""
    src = _clean(source)
    src = os.path.abspath(src) if src else None
    folder = resolve_save_folder(src, save_dir, custom_folder, forced=forced)
    base, ext = prefix_target_base(src, prefix, fmt, folder)
    taken, out = [], []
    for _ in images:
        t = os.path.abspath(_pick_free(base, ext, taken))
        authorize(t, "write", forced=forced)
        taken.append(t)
        out.append(t)
    return out


class NoSourceError(ValueError):
    """Nothing in the payload identifies a source (no folder, path, or image)."""


def resolve_source_like(data: dict, forced: bool = False) -> str:
    """Absolute source path from a route payload: folder mode wins (the image the folder
    batch currently points at), then 'path' (stripped, quotes removed), then the upload
    combo via folder_paths. Raises NoSourceError when nothing is given and ValueError
    from resolve_folder_image when the folder has no supported images.
    `forced` passes through to the policy gates (list_folder_images / read roots)."""
    if data.get("mode") == "folder" and _clean(str(data.get("folder", ""))):
        p, _, _ = resolve_folder_image(str(data.get("folder", "")), bool(data.get("batch_mode", False)),
                                       int(data.get("index", 1)), forced=forced)
        return p
    p = _clean(str(data.get("path", "")))
    if p:
        # authorize BEFORE any existence probe by the caller (route handler)
        p = os.path.abspath(p)
        authorize(p, "read", forced=forced)
        return p
    image = str(data.get("image", ""))
    if not image:
        raise NoSourceError("no source (path or image)")
    p = os.path.abspath(get_folder_paths().get_annotated_filepath(image))
    authorize(p, "read", forced=forced)
    return p


def last_dir_file() -> str:
    """Path of the last-dialog folder memory: in ComfyUI's temp dir (outside the
    repository) when available, else the OS temp dir."""
    try:
        d = get_folder_paths().get_temp_directory()
    except Exception:
        import tempfile
        d = tempfile.gettempdir()
    return os.path.join(d, "mm_nodepack_last_dir.json")


def load_last_dir(mode: str = "open") -> str:
    """Persisted last dialog folder for `mode` ('' = none). A legacy file that
    holds one shared 'dir' entry answers with that dir for every mode. A file
    that exists but cannot be parsed is logged once per process and treated
    as empty (the remembered folder resets)."""
    global _corrupt_last_dir_warned
    try:
        with open(last_dir_file()) as f:
            data = json.load(f)
    except FileNotFoundError:
        return ""
    except Exception as e:
        if not _corrupt_last_dir_warned:
            _corrupt_last_dir_warned = True
            logging.getLogger(__name__).warning(
                "[MM Nodepack] last-dir memory file could not be read (%s); the remembered folder is reset",
                type(e).__name__)
        return ""
    if not isinstance(data, dict):
        return ""
    if "dir" in data:  # legacy file: one shared dir for all modes
        val = data.get("dir", "")
        return val if isinstance(val, str) else ""
    value = data.get(mode, "")
    return value if isinstance(value, str) else ""


def save_last_dir(path: str, mode: str = "open") -> None:
    """Persist the last dialog folder per mode (survives reboot). A legacy
    single-'dir' file is migrated: its dir seeds every mode exactly once.
    The whole read-modify-write runs under a module lock and the write goes
    through a thread-unique temp file + os.replace, so concurrent dialog
    closes never corrupt the file or lose each other's folders."""
    with _last_dir_lock:
        try:
            p = last_dir_file()
            os.makedirs(os.path.dirname(p), exist_ok=True)
            data = None
            try:
                with open(p) as f:
                    stored = json.load(f)
                if isinstance(stored, dict) and "dir" in stored:
                    data = {m: stored.get("dir", "") for m in ("open", "save", "folder")}
                elif isinstance(stored, dict):
                    data = stored
            except Exception:
                data = None
            data = data if data is not None else {}
            data[mode] = path
            tmp = f"{p}.{os.getpid()}.{threading.get_ident()}.tmp"
            try:
                with open(tmp, "w") as f:
                    json.dump(data, f)
                os.replace(tmp, p)
            except Exception:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
        except Exception:
            pass
