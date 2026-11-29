// Flat ESLint config (ESLint 9) for the MM Nodepack frontend (web/).
//
// The repo intentionally ships without package.json / node_modules, so this
// config has to work with:
//   npx --yes eslint@9 web
// and with the VS Code ESLint extension (point "ESLint.runtime" at a local
// eslint install or at npx).
//
// Why the recommended ruleset is inlined:
//   A flat config cannot do `import js from "@eslint/js"` here. The repo has
//   no node_modules and Node resolves bare imports relative to this file, so
//   npx's cached copy of @eslint/js (next to the eslint binary in the npm
//   cache) is unreachable: "ERR_MODULE_NOT_FOUND: Cannot find package
//   '@eslint/js'". The rules below therefore mirror @eslint/js
//   `js.configs.recommended` (ESLint 9.x) verbatim, plus our overrides.
//   If the repo ever gains a package.json with @eslint/js as a dependency,
//   replace the inline object with `import js from "@eslint/js"`.

// Mirrors @eslint/js js.configs.recommended.rules (ESLint 9.x).
const recommendedRules = {
  "constructor-super": "error",
  "for-direction": "error",
  "getter-return": "error",
  "no-async-promise-executor": "error",
  "no-case-declarations": "error",
  "no-class-assign": "error",
  "no-compare-neg-zero": "error",
  "no-cond-assign": "error",
  "no-const-assign": "error",
  "no-constant-binary-expression": "error",
  "no-constant-condition": "error",
  "no-control-regex": "error",
  "no-debugger": "error",
  "no-delete-var": "error",
  "no-dupe-args": "error",
  "no-dupe-class-members": "error",
  "no-dupe-else-if": "error",
  "no-dupe-keys": "error",
  "no-duplicate-case": "error",
  "no-empty": "error",
  "no-empty-character-class": "error",
  "no-empty-pattern": "error",
  "no-empty-static-block": "error",
  "no-ex-assign": "error",
  "no-extra-boolean-cast": "error",
  "no-fallthrough": "error",
  "no-func-assign": "error",
  "no-global-assign": "error",
  "no-import-assign": "error",
  "no-invalid-regexp": "error",
  "no-irregular-whitespace": "error",
  "no-loss-of-precision": "error",
  "no-misleading-character-class": "error",
  "no-new-native-nonconstructor": "error",
  "no-nonoctal-decimal-escape": "error",
  "no-obj-calls": "error",
  "no-octal": "error",
  "no-prototype-builtins": "error",
  "no-redeclare": "error",
  "no-regex-spaces": "error",
  "no-self-assign": "error",
  "no-setter-return": "error",
  "no-shadow-restricted-names": "error",
  "no-sparse-arrays": "error",
  "no-this-before-super": "error",
  "no-undef": "error",
  "no-unexpected-multiline": "error",
  "no-unreachable": "error",
  "no-unsafe-finally": "error",
  "no-unsafe-negation": "error",
  "no-unsafe-optional-chaining": "error",
  "no-unused-labels": "error",
  "no-unused-private-class-members": "error",
  "no-unused-vars": "error",
  "no-useless-backreference": "error",
  "no-useless-catch": "error",
  "no-useless-escape": "error",
  "no-with": "error",
  "require-yield": "error",
  "use-isnan": "error",
  "valid-typeof": "error",
};

// Browser globals used by the ComfyUI frontend extensions, plus the
// LiteGraph classes that ComfyUI injects into the page.
const globals = {
  // DOM
  window: "readonly",
  document: "readonly",
  location: "readonly",
  history: "readonly",
  navigator: "readonly",
  HTMLElement: "readonly",
  Node: "readonly",
  Event: "readonly",
  CustomEvent: "readonly",
  MouseEvent: "readonly",
  KeyboardEvent: "readonly",
  PointerEvent: "readonly",
  DOMParser: "readonly",
  MutationObserver: "readonly",
  ResizeObserver: "readonly",
  IntersectionObserver: "readonly",
  CSS: "readonly",
  getComputedStyle: "readonly",
  matchMedia: "readonly",
  scrollTo: "readonly",
  requestAnimationFrame: "readonly",
  cancelAnimationFrame: "readonly",
  alert: "readonly",
  confirm: "readonly",
  prompt: "readonly",
  devicePixelRatio: "readonly",
  // web APIs
  fetch: "readonly",
  Headers: "readonly",
  Request: "readonly",
  Response: "readonly",
  FormData: "readonly",
  XMLHttpRequest: "readonly",
  WebSocket: "readonly",
  Blob: "readonly",
  File: "readonly",
  FileReader: "readonly",
  FileList: "readonly",
  Image: "readonly",
  URL: "readonly",
  URLSearchParams: "readonly",
  structuredClone: "readonly",
  TextEncoder: "readonly",
  TextDecoder: "readonly",
  atob: "readonly",
  btoa: "readonly",
  crypto: "readonly",
  localStorage: "readonly",
  sessionStorage: "readonly",
  caches: "readonly",
  Notification: "readonly",
  Worker: "readonly",
  SharedWorker: "readonly",
  ServiceWorker: "readonly",
  MessageChannel: "readonly",
  MessageEvent: "readonly",
  MessagePort: "readonly",
  postMessage: "readonly",
  close: "readonly",
  performance: "readonly",
  setTimeout: "readonly",
  clearTimeout: "readonly",
  setInterval: "readonly",
  clearInterval: "readonly",
  queueMicrotask: "readonly",
  reportError: "readonly",
  console: "readonly",
  self: "readonly",
  globalThis: "readonly",
  // canvas / images / async APIs
  CanvasRenderingContext2D: "readonly",
  Path2D: "readonly",
  ImageData: "readonly",
  createImageBitmap: "readonly",
  AbortController: "readonly",
  AbortSignal: "readonly",
  ClipboardItem: "readonly",
  DOMRect: "readonly",
  // ComfyUI / LiteGraph runtime (injected by the ComfyUI frontend)
  LiteGraph: "readonly",
  LGraphCanvas: "readonly",
  LGraphNode: "readonly",
};

export default [
  {
    files: ["web/**/*.js", "web/**/*.mjs"],
    languageOptions: {
      ecmaVersion: "latest",
      sourceType: "module",
      globals,
    },
    rules: {
      ...recommendedRules,
      // warn (not error) so dead code is flagged without blocking; leading
      // underscore args are intentional (e.g. unused callback params)
      "no-unused-vars": ["warn", { argsIgnorePattern: "^_" }],
    },
  },
];
