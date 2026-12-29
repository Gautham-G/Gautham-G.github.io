import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import MarkdownIt from 'markdown-it';
import { katex } from '@mdit/plugin-katex';
import Prism from 'prismjs';
import loadLanguages from 'prismjs/components/index.js';

const read = path => readFileSync(path, 'utf8');
const posts = JSON.parse(read('posts/index.json'));
const header = read('_header.html').trim();
const minifyCSS = css => css
  .replace(/\/\*[\s\S]*?\*\//g, '')
  .replace(/\s+/g, ' ')
  .replace(/\s*([{}:;,])\s*/g, '$1')
  .replace(/;}/g, '}')
  .replace(/\b0\.(\d)/g, '.$1')
  .trim();
const siteCSS = minifyCSS(read('styles.css'));
const prismCSS = minifyCSS(read('node_modules/prismjs/themes/prism.css'));
const formatDate = new Intl.DateTimeFormat('en-US', { dateStyle: 'long', timeZone: 'UTC' });

const md = new MarkdownIt({
  html: true,
  highlight(code, language) {
    if (language === 'mermaid') {
      return `<pre class="mermaid">${md.utils.escapeHtml(code)}</pre>`;
    }
    if (language && !Object.hasOwn(Prism.languages, language)) loadLanguages(language);
    const grammar = language && Prism.languages[language];
    const highlighted = grammar ? Prism.highlight(code, grammar, language) : md.utils.escapeHtml(code);
    const langClass = language ? ` class="language-${language}"` : '';
    return `<pre${langClass}><code${langClass}>${highlighted}</code></pre>`;
  }
}).use(katex, { delimiters: 'all', output: 'mathml' });

function minifyHTML(html) {
  const slots = [];
  const protectedHTML = html.replace(/<(pre|script|style|textarea)\b[\s\S]*?<\/\1>/gi, block => {
    slots.push(block);
    return `<!--SLOT${slots.length - 1}-->`;
  });
  return protectedHTML
    .replace(/>\s+</g, '><')
    .replace(/<!--SLOT(\d+)-->/g, (_, i) => slots[Number(i)])
    .trim();
}

function speculation(urls) {
  if (!urls.length) return '';
  const rules = JSON.stringify({prerender:[{source:'list', urls, eagerness:'eager'}]});
  return `<script>addEventListener('load',()=>{const s=document.createElement('script');s.type='speculationrules';s.textContent=${JSON.stringify(rules)};document.head.appendChild(s)})</script>`;
}

function page(title, content, extraHead = '', css = siteCSS, prerender = []) {
  return minifyHTML(`<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>${md.utils.escapeHtml(title)}</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Ctext y='20' font-size='22' fill='%23DA7756'%3EG%3C/text%3E%3C/svg%3E">
<style>${css}</style>
${extraHead}
${speculation(prerender)}
</head>
<body>
<div class="container">
${header}
<main>
${content}
</main>
<footer><p></p></footer>
</div>
</body>
</html>`);
}

posts.sort((a, b) => b.date.localeCompare(a.date));
const links = [];
for (const { slug, title, date } of posts) {
  if (!/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(slug)) throw new Error(`Invalid slug: ${slug}`);
  const label = md.renderInline(title);
  links.push(`<a class="article-link" href="/${slug}/">${label}</a>`);
  const body = md.render(read(`posts/${slug}.md`));
  const article = `<a href="/" class="back-link">Back</a>
<article>
<div class="article-header">
<p class="article-date">${formatDate.format(new Date(date))}</p>
<h1 class="article-title">${label}</h1>
</div>
<div class="article-content">
${body}</div>
</article>`;
  const diagrams = body.includes('<pre class="mermaid">')
    ? '<script defer src="https://cdn.jsdelivr.net/npm/mermaid@13.0.0/dist/mermaid.min.js"></script>'
    : '';
  const css = body.includes('class="token ') ? siteCSS + prismCSS : siteCSS;
  mkdirSync(slug, { recursive: true });
  writeFileSync(`${slug}/index.html`, page(title, article, diagrams, css));
}

// Fragments never reach GitHub Pages. Only redirect known legacy article URLs.
const homeHead = `<script>if(location.hash){const s=location.hash.slice(1);if(${JSON.stringify(posts.map(post => post.slug))}.includes(s))location.replace("/"+s+"/")}addEventListener("hashchange",()=>{const s=location.hash.slice(1);if(${JSON.stringify(posts.map(post => post.slug))}.includes(s))location.replace("/"+s+"/")})</script>`;
const list = `<div class="article-list">${links.join('') || '<p>No articles yet.</p>'}</div>`;
writeFileSync('index.html', page('Gautham Gururajan', list, homeHead, siteCSS, posts.map(post => `/${post.slug}/`)));
