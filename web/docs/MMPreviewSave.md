# Preview & Save MM (`MMPreviewSave`)

See the results, compare them with the source image and save the one you keep. One node replaces preview, compare and save: hold or slide over the preview to compare the creation with the original from Load Image MM. **Where** a file goes is set with `save dir`, **what** it is called with `filename prefix` — nothing else decides the location (only the **save as…** dialog can pick one-off). Saves never overwrite an existing file.

## How to use

1. Connect your images; the node finds Load Image MM automatically as the source.
2. Queue the workflow; the preview shows the results.
3. Switch the compare mode below the preview: hold, slider or off.
4. Select the creation you keep, then use **save** (next free name in the `save dir` folder), **save as…** (choose folder and name once) or **send to loader** (saves and loads the result into Load Image MM for the next run).
5. Or turn on `auto save` to save every result after each run, and `auto send` to feed them back into the loader automatically.

Above the node title, the lines show where the next save goes: `from: <source image>` (only for *load image folder*) and `to: <next target>` (hover the node for the full paths). They update live when you change the prefix, the save dir, the format or the loader; a problem (e.g. a missing custom folder) shows red on the `to:` line.

## Inputs / Outputs

- **Inputs:** `images`, `auto save`, `auto send`, `save dir`, `source`, `custom folder`, `filename prefix`, `format`, `quality`
- **Output:** `saved` — one path per saved file (auto save)

## Save dir (where)

- **load image folder** (default) — next to the source image (uploads: next to the original it came from); without a loader the `output` folder.
- **output folder** — ComfyUI's `output` folder; the source still feeds `%source%` in the name.
- **custom folder** — the `custom folder` value: an absolute folder path, or a relative folder inside `output` (created when missing). Pick it with the **choose folder** button. An empty, missing or escaping folder is an error — the node never falls back silently.

## Filename prefix (what)

One name for every save path (buttons, auto save, auto send), default `%source%_#` — always relative to the `save dir` folder:

- `%source%` = the source image name without extension; without a loader it is `preview`.
- `#` = the next free number (`name_1`, `name_2`, …); without `#`, an existing file gets `_2`, `_3`, … instead (never overwrites).
- A name plus optional subfolders: `render`, `v2/render`, `%source%_#`. Absolute paths and `..` escapes are refused — set the folder with `save dir` instead.
- An image extension in the prefix (e.g. `render_v2.jpg`) wins over `format`; surrounding quotes are ignored.
- Old workflows (`suffix` / `save as`, and the newer `filename_prefix` shape) are migrated automatically on load.

## Tips

- Numbered saves (`name_1`, `name_2`, …) mean existing files are never touched; with no loader the files go to the `output` folder instead.
- `auto send` is skipped (with a toast) when several loaders exist or the loader is in folder mode — use **send to loader**, which switches the loader to single mode first. With `auto save` on, the auto-saved file is the one that gets sent.
- PNG saves always embed the workflow metadata (prompt and settings).
- Right-click the preview for quick open / copy actions on both the creation and the original.
- Buttons that an active auto switch already handles are dimmed.
- The `source` picker stays hidden while auto picks unambiguously (one loader upstream or the only one) and saves land in the loader's folder; it appears when several Load Image MM nodes could be the source, or when you pin one (`#id`) — `auto send` keeps it visible in the other save dirs too.
