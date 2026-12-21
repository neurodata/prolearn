// Typesets the math in the built docs once, at build time, so readers' browsers
// do not run MathJax: no script to download and run, and no layout shift as the
// equations appear. conf.py runs this after Sphinx writes the HTML:
//
//   node docs/mathjax/prerender.mjs docs/_build/html
//
// It reads the same MathJax settings as the page did (mathjax4_config in
// conf.py, passed as JSON in MATHJAX_CONFIG), writes MathJax's CHTML output and
// stylesheet into each page, and removes the MathJax script from that page. A
// page whose math fails to typeset keeps its script, so the browser still
// renders it, and the run exits non-zero to say so.
//
// The math font is New Computer Modern (@mathjax/mathjax-newcm-font), the font
// the browser build used, loaded from jsDelivr at the pinned version.

import MathJax from '@mathjax/src';
import fs from 'node:fs';
import path from 'node:path';

const root = process.argv[2];
if (!root) {
  console.error('usage: node prerender.mjs BUILD_DIR');
  process.exit(2);
}
const pageConfig = JSON.parse(process.env.MATHJAX_CONFIG || '{}');
const FONT_VERSION = JSON.parse(
  fs.readFileSync(new URL('./node_modules/@mathjax/mathjax-newcm-font/package.json', import.meta.url)),
).version;

await MathJax.init({
  ...pageConfig,
  loader: {load: ['input/tex', 'output/chtml', 'adaptors/liteDOM', 'a11y/assistive-mml']},
  tex: {...(pageConfig.tex || {})},
  chtml: {
    // In a browser MathJax measures the page font and scales math to match its
    // x-height; over NewCM Book that comes to 97.6%. Node has no font to
    // measure, so the scale is fixed to that value.
    scale: 0.976,
    matchFontHeight: false,
    ...(pageConfig.chtml || {}),
    fontURL: `https://cdn.jsdelivr.net/npm/@mathjax/mathjax-newcm-font@${FONT_VERSION}/chtml/woff2`,
  },
  options: {
    processHtmlClass: 'tex2jax_process|mathjax_process|math|output_area',
    ...(pageConfig.options || {}),
  },
  startup: {typeset: false},
});

const adaptor = MathJax.startup.adaptor;
// The MathJax script tag and its inline config that sphinx.ext.mathjax adds.
const SCRIPT = /<script[^>]*src="[^"]*mathjax[^"]*"[^>]*><\/script>\s*/gi;
const CONFIG = /<script>\s*window\.MathJax\s*=[\s\S]*?<\/script>\s*/g;

function* htmlFiles(dir) {
  for (const entry of fs.readdirSync(dir, {withFileTypes: true})) {
    const p = path.join(dir, entry.name);
    if (entry.isDirectory()) yield* htmlFiles(p);
    else if (entry.name.endsWith('.html')) yield p;
  }
}

let pages = 0, equations = 0;
const failed = [];
for (const file of htmlFiles(root)) {
  const html = fs.readFileSync(file, 'utf8');
  if (!SCRIPT.test(html)) continue;  // Sphinx adds the script only to pages with math.
  SCRIPT.lastIndex = 0;
  const doc = MathJax.startup.getDocument(html);
  await doc.renderPromise();
  const math = Array.from(doc.math);
  const errors = math.filter((m) => adaptor.outerHTML(m.typesetRoot).includes('mjx-merror'));
  if (errors.length) {
    failed.push(`${path.relative(root, file)}: ${errors.length} equation(s) failed`);
    continue;  // keep the page as Sphinx wrote it: the browser typesets it
  }
  let out = adaptor.doctype(doc.document) + adaptor.outerHTML(adaptor.root(doc.document));
  out = out.replace(SCRIPT, '').replace(CONFIG, '');
  fs.writeFileSync(file, out);
  pages += 1;
  equations += math.length;
  MathJax.startup.output.clearCache?.();
}

console.log(`prerendered ${equations} equations on ${pages} pages`);
if (failed.length) {
  console.error('left for the browser to typeset:\n  ' + failed.join('\n  '));
  process.exitCode = 1;
}
MathJax.done?.();
