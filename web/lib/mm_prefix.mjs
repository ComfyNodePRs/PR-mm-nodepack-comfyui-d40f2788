// MM Nodepack – pure save-target helpers, shared by the Preview & Save MM
// frontend (web/mm_nodepack.js) and unit-tested under tests/js/.
//
// Save rules (mirrored on the server in py/paths.py):
//   - WHERE a save lands is chosen by the save_dir input:
//       "load image folder" – the loader's source folder (ComfyUI output dir
//         when there is no loader),
//       "output folder"     – ComfyUI's output dir,
//       "custom folder"     – the custom_folder value (absolute path, or
//         relative = inside the output dir)
//   - WHAT it is called is the filename_prefix, ALWAYS relative to that folder:
//       - quotes are stripped ("D:/x/y" is treated like D:/x/y)
//       - %source% is replaced with the source image file name (no extension);
//         without a source image it is "preview"
//       - # is replaced with the next free number (never overwrites)
//       - a prefix without # appends _2, _3, ... when the file already exists
//       - a file name and optional subfolders (render, v2/render); an absolute
//         prefix or a ".." that escapes the folder is refused on the server
//       - a trailing image extension in the prefix wins over the format widget,
//         otherwise the format widget decides (same as source → source
//         extension, without a source .png)
export const DEFAULT_PREFIX = "%source%_#";

// The three values of the save_dir input (same strings as the schema options).
export const SAVE_DIR_LOAD = "load image folder";
export const SAVE_DIR_OUTPUT = "output folder";
export const SAVE_DIR_CUSTOM = "custom folder";
export const SAVE_DIRS = [SAVE_DIR_LOAD, SAVE_DIR_OUTPUT, SAVE_DIR_CUSTOM];

// Mirror of the Python _clean() helper: trim, strip one matching pair of
// surrounding quotes, trim again.
export function cleanStr(s) {
  if (typeof s !== "string") return "";
  let out = s.trim();
  if (out.length >= 2) {
    const first = out[0];
    const last = out[out.length - 1];
    if ((first === '"' && last === '"') || (first === "'" && last === "'")) {
      out = out.slice(1, -1).trim();
    }
  }
  return out;
}

// Map the legacy suffix/save_as pair onto { saveDir, customFolder, prefix }
// (same rule as py/paths.py legacy_save_settings; the browser cannot stat
// paths, so a directory save_as is recognized by a trailing slash only):
//   - empty save_as  -> "load image folder" + "%source%" + suffix
//   - relative       -> "load image folder" + save_as (name relative to the
//                       source folder, exactly like the old behaviour)
//   - absolute dir   -> "custom folder" + that folder + the default prefix
//   - absolute file  -> "custom folder" + its dirname + its basename
export function legacySaveSettings(suffix, saveAs) {
  const sa = cleanStr(saveAs);
  if (!sa) return { saveDir: SAVE_DIR_LOAD, customFolder: "", prefix: "%source%" + cleanStr(suffix) };
  const isAbs = /^[A-Za-z]:[\\/]/.test(sa) || sa.startsWith("/") || sa.startsWith("\\\\");
  if (!isAbs) return { saveDir: SAVE_DIR_LOAD, customFolder: "", prefix: sa };
  if (/[\\/]/.test(sa.slice(-1))) {
    return { saveDir: SAVE_DIR_CUSTOM, customFolder: sa.replace(/[\\/]+$/, ""), prefix: DEFAULT_PREFIX };
  }
  const norm = sa.replace(/\\/g, "/");
  const i = norm.lastIndexOf("/");
  let dir;
  if (i === -1) dir = norm; // bare drive letter – keep as-is
  else if (i === 0) dir = "/";
  else dir = norm.slice(0, i);
  if (/^[A-Za-z]:$/.test(dir)) dir += "/"; // drive root: keep an explicit root ("C:/")
  return { saveDir: SAVE_DIR_CUSTOM, customFolder: dir, prefix: norm.slice(i + 1) };
}

// Migrate older widgets_values shapes to the current 8-value shape
//   [auto_save, auto_send, save_dir, source, custom_folder, filename_prefix, format, quality]:
//   - 6 values (filename_prefix era):  [auto_save, auto_send, source, filename_prefix, format, quality]
//     -> save_dir "load image folder" + empty custom_folder
//   - 7 values (legacy suffix/save_as): [auto_save, auto_send, source, suffix, save_as, format, quality]
//     -> mapped with legacySaveSettings
// Returns null for anything else (incl. the current 8 values) so callers
// leave modern workflows untouched.
function _isBool(v) {
  return typeof v === "boolean";
}

function _isNum(v) {
  return typeof v === "number" && Number.isFinite(v);
}

export function migratePreviewSaveValues(values) {
  if (!Array.isArray(values)) return null;
  if (values.length === 6) {
    if (!(_isBool(values[0]) && _isBool(values[1]) && typeof values[2] === "string" &&
          typeof values[3] === "string" && typeof values[4] === "string" && _isNum(values[5]))) {
      return null;
    }
    return [values[0], values[1], SAVE_DIR_LOAD, values[2], "", values[3], values[4], values[5]];
  }
  if (values.length === 7) {
    if (!(_isBool(values[0]) && _isBool(values[1]) && typeof values[2] === "string" &&
          typeof values[3] === "string" && typeof values[4] === "string" &&
          typeof values[5] === "string" && _isNum(values[6]))) {
      return null;
    }
    const { saveDir, customFolder, prefix } = legacySaveSettings(values[3], values[4]);
    return [values[0], values[1], saveDir, values[2], customFolder, prefix, values[5], values[6]];
  }
  return null;
}

// Middle-ellipsis shortening for the node's target display line.
export function shortenMiddle(s, max = 60) {
  if (typeof s !== "string" || s.length <= max) return s ?? "";
  const half = Math.floor((max - 1) / 2);
  return s.slice(0, half) + "…" + s.slice(s.length - half);
}
