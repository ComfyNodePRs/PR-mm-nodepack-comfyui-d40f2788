// Unit tests for the save-target helpers
// (web/lib/mm_prefix.mjs, imported by web/mm_nodepack.js).
import assert from "node:assert/strict";
import {
  cleanStr,
  legacySaveSettings,
  migratePreviewSaveValues,
  shortenMiddle,
  DEFAULT_PREFIX,
  SAVE_DIR_LOAD,
  SAVE_DIR_CUSTOM,
} from "../../web/lib/mm_prefix.mjs";

const tests = [];
const test = (name, fn) => tests.push([name, fn]);

test("cleanStr: trims and strips matching surrounding quotes", () => {
  assert.equal(cleanStr("  a b  "), "a b");
  assert.equal(cleanStr('"D:/x/y"'), "D:/x/y");
  assert.equal(cleanStr("'sub/img'"), "sub/img");
  assert.equal(cleanStr('"a\'b"'), "a'b");
  assert.equal(cleanStr("'\"weird\"'"), '"weird"');
  assert.equal(cleanStr('"unmatched)'), '"unmatched)');
  assert.equal(cleanStr("'unmatched' extra"), "'unmatched' extra");
  assert.equal(cleanStr(""), "");
  assert.equal(cleanStr(undefined), "");
  assert.equal(cleanStr(123), "");
});

test("legacySaveSettings: empty save_as -> load folder + %source% + suffix", () => {
  assert.deepEqual(legacySaveSettings("", ""), { saveDir: SAVE_DIR_LOAD, customFolder: "", prefix: "%source%" });
  assert.deepEqual(legacySaveSettings("_#", ""), { saveDir: SAVE_DIR_LOAD, customFolder: "", prefix: "%source%_#" });
  assert.deepEqual(legacySaveSettings("_edit", ""), { saveDir: SAVE_DIR_LOAD, customFolder: "", prefix: "%source%_edit" });
  assert.deepEqual(legacySaveSettings("  ", ""), { saveDir: SAVE_DIR_LOAD, customFolder: "", prefix: "%source%" });
});

test("legacySaveSettings: relative save_as -> load folder + save_as as prefix", () => {
  assert.deepEqual(legacySaveSettings("_#", "sub/render"), { saveDir: SAVE_DIR_LOAD, customFolder: "", prefix: "sub/render" });
  assert.deepEqual(legacySaveSettings("_#", "neu.jpg"), { saveDir: SAVE_DIR_LOAD, customFolder: "", prefix: "neu.jpg" });
});

test("legacySaveSettings: absolute save_as -> custom folder (dir or dirname/basename)", () => {
  // trailing slash = a folder
  assert.deepEqual(legacySaveSettings("_#", "C:/saves/"), { saveDir: SAVE_DIR_CUSTOM, customFolder: "C:/saves", prefix: DEFAULT_PREFIX });
  assert.deepEqual(legacySaveSettings("_#", "C:\\saves\\"), { saveDir: SAVE_DIR_CUSTOM, customFolder: "C:\\saves", prefix: DEFAULT_PREFIX });
  // a file: custom folder = its dirname, prefix = its basename
  assert.deepEqual(legacySaveSettings("_#", "C:/saves/x.png"), { saveDir: SAVE_DIR_CUSTOM, customFolder: "C:/saves", prefix: "x.png" });
  assert.deepEqual(legacySaveSettings("", "D:\\a\\b\\p.jpg"), { saveDir: SAVE_DIR_CUSTOM, customFolder: "D:/a/b", prefix: "p.jpg" });
  // a file directly in the drive root keeps the explicit root folder
  assert.deepEqual(legacySaveSettings("", "C:/x.png"), { saveDir: SAVE_DIR_CUSTOM, customFolder: "C:/", prefix: "x.png" });
  // a POSIX root file
  assert.deepEqual(legacySaveSettings("", "/x.png"), { saveDir: SAVE_DIR_CUSTOM, customFolder: "/", prefix: "x.png" });
  // quoted save_as is cleaned
  assert.deepEqual(legacySaveSettings("", '"D:/saves/pic"'), { saveDir: SAVE_DIR_CUSTOM, customFolder: "D:/saves", prefix: "pic" });
});

test("migratePreviewSaveValues: legacy 7-value shape -> 8 values", () => {
  // suffix only: load folder + %source% + suffix
  assert.deepEqual(
    migratePreviewSaveValues([false, false, "auto", "_#", "", "same as source", 95]),
    [false, false, SAVE_DIR_LOAD, "auto", "", "%source%_#", "same as source", 95],
  );
  // pinned source + suffix
  assert.deepEqual(
    migratePreviewSaveValues([true, false, "#12", "_edit", "", "jpg", 80]),
    [true, false, SAVE_DIR_LOAD, "#12", "", "%source%_edit", "jpg", 80],
  );
  // absolute file save_as -> custom folder + dirname + basename
  assert.deepEqual(
    migratePreviewSaveValues([false, true, "auto", "_#", "D:/saves/pic.png", "webp", 90]),
    [false, true, SAVE_DIR_CUSTOM, "auto", "D:/saves", "pic.png", "webp", 90],
  );
  // absolute dir save_as (trailing slash) -> custom folder + default prefix
  assert.deepEqual(
    migratePreviewSaveValues([false, false, "auto", "_#", "C:/out/", "png", 95]),
    [false, false, SAVE_DIR_CUSTOM, "auto", "C:/out", DEFAULT_PREFIX, "png", 95],
  );
  // relative save_as -> load folder + prefix
  assert.deepEqual(
    migratePreviewSaveValues([false, false, "auto", "", "sub/render", "png", 95]),
    [false, false, SAVE_DIR_LOAD, "auto", "", "sub/render", "png", 95],
  );
  // quoted save_as is cleaned
  assert.deepEqual(
    migratePreviewSaveValues([false, false, "auto", "", '"D:/saves/pic"', "png", 95]),
    [false, false, SAVE_DIR_CUSTOM, "auto", "D:/saves", "pic", "png", 95],
  );
});

test("migratePreviewSaveValues: 6-value shape -> 8 values (load folder + empty custom)", () => {
  assert.deepEqual(
    migratePreviewSaveValues([false, false, "auto", "%source%_edit", "jpg", 80]),
    [false, false, SAVE_DIR_LOAD, "auto", "", "%source%_edit", "jpg", 80],
  );
  assert.deepEqual(
    migratePreviewSaveValues([true, true, "#7", "render/x", "same as source", 100]),
    [true, true, SAVE_DIR_LOAD, "#7", "", "render/x", "same as source", 100],
  );
});

test("migratePreviewSaveValues: modern and garbage shapes are left untouched (null)", () => {
  // the current 8-value shape
  assert.equal(migratePreviewSaveValues([false, false, SAVE_DIR_LOAD, "auto", "", "%source%_#", "same as source", 95]), null);
  assert.equal(migratePreviewSaveValues([false, false, SAVE_DIR_CUSTOM, "auto", "D:/x", "a", "png", 95]), null);
  // the old 6-value shape must be recognized, shorter/longer arrays are not
  assert.equal(migratePreviewSaveValues([false, false, "auto", "%source%_#"]), null);
  assert.equal(migratePreviewSaveValues([]), null);
  assert.equal(migratePreviewSaveValues(undefined), null);
  assert.equal(migratePreviewSaveValues("nope"), null);
  // value type guards: wrong types are not migrated
  assert.equal(migratePreviewSaveValues(["x", false, "auto", "_#", "", "jpg", 80]), null);
  assert.equal(migratePreviewSaveValues([false, false, "auto", "%source%_#", "jpg", "high"]), null);
});

test("shortenMiddle: keeps short strings, ellipsizes long ones in the middle", () => {
  assert.equal(shortenMiddle("D:/x/y.png", 60), "D:/x/y.png");
  const long = "D:/very/long/path/with/many/segments/indeed/finally/finally-again/picture-name.png";
  const out = shortenMiddle(long, 60);
  assert.ok(out.length < long.length);
  assert.ok(out.includes("…"));
  assert.ok(out.startsWith("D:/very"));
  assert.ok(out.endsWith("picture-name.png"));
  const exact = "a".repeat(60);
  assert.equal(shortenMiddle(exact, 60), exact);
  const over = "b".repeat(61);
  assert.ok(shortenMiddle(over, 60).includes("…"));
  assert.equal(shortenMiddle("", 60), "");
  assert.equal(shortenMiddle(null, 60), "");
});

test("DEFAULT_PREFIX matches the schema default", () => {
  assert.equal(DEFAULT_PREFIX, "%source%_#");
});

let failed = 0;
for (const [name, fn] of tests) {
  try {
    fn();
  } catch (err) {
    failed += 1;
    console.error(`FAIL ${name}\n${err.stack ?? err}`);
  }
}
if (failed) {
  console.error(`${failed}/${tests.length} save-target migration tests failed`);
  process.exit(1);
}
console.log(`${tests.length} save-target migration tests passed`);
