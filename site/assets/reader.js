// Opens a Markdown note of the repository: reader.html?doc=docs/README.md
import { PHONE } from "./screen.js";

const REPO = "https://github.com/gabrielmaialva33/viva/blob/master/";
const MERMAID = "https://cdn.jsdelivr.net/npm/mermaid@11.17.2/dist/mermaid.esm.min.mjs";

const WORDS = {
  en: {
    tag: "en",
    name: "English",
    skip: "Skip to the text",
    docs: "Docs",
    source: "Source code",
    all: "All docs",
    find: "Find a doc",
    contents: "On this page",
    none: "No doc has that word in its title or headings.",
    clear: "Clear the search",
    now: "VIVA today",
    experiments: "Experiments",
    ideas: "Ideas",
    qd: "VIVA-QD",
    elixir: "Elixir archive",
    old: "I wrote this for the old Elixir version. The code has changed since.",
    current: "Read about VIVA today",
    outdated: "The English original changed after this translation.",
    original: "Read it in English",
    failed: "This doc didn't open",
    failedText: "There's no doc at this address:",
    offline: "The page couldn't load. Check your connection.",
    retry: "Try again",
    diagram: "This diagram has an error, so here is its source.",
    next: "Next:",
    prereg: "criteria",
    report: "report",
    data: "Data (CSV)",
    copyLink: "Link to this section",
  },
  "pt-br": {
    tag: "pt-BR",
    name: "Português",
    skip: "Ir para o texto",
    docs: "Documentos",
    source: "Código-fonte",
    all: "Todos os documentos",
    find: "Procurar",
    contents: "Nesta página",
    none: "Nenhum documento tem essa palavra no título ou nas seções.",
    clear: "Limpar a busca",
    now: "A VIVA hoje",
    experiments: "Experimentos",
    ideas: "Ideias",
    qd: "VIVA-QD",
    elixir: "Arquivo do Elixir",
    old: "Escrevi isto para a versão antiga, em Elixir. O código mudou desde então.",
    current: "Ler sobre a VIVA de hoje",
    outdated: "O original em inglês mudou depois desta tradução.",
    original: "Ler em inglês",
    failed: "Este documento não abriu",
    failedText: "Não há documento neste endereço:",
    offline: "A página não carregou. Confira a sua conexão.",
    retry: "Tentar de novo",
    diagram: "Este diagrama tem um erro, então aqui está o código dele.",
    next: "Próximo:",
    prereg: "critérios",
    report: "relatório",
    data: "Dados (CSV)",
    copyLink: "Link para esta seção",
  },
  "zh-cn": {
    tag: "zh-CN",
    name: "中文",
    skip: "跳到正文",
    docs: "文档",
    source: "源代码",
    all: "全部文档",
    find: "查找文档",
    contents: "本页内容",
    none: "没有文档的标题或小节包含这个词。",
    clear: "清除搜索",
    now: "现在的 VIVA",
    experiments: "实验",
    ideas: "想法",
    qd: "VIVA-QD",
    elixir: "Elixir 存档",
    old: "这篇是为旧的 Elixir 版本写的，此后代码已经改变。",
    current: "阅读现在的 VIVA",
    outdated: "英文原文在这篇译文之后有改动。",
    original: "阅读英文版",
    failed: "这篇文档没有打开",
    failedText: "这个地址没有文档：",
    offline: "页面无法加载，请检查网络连接。",
    retry: "重试",
    diagram: "这张图有错误，下面是它的源码。",
    next: "下一篇：",
    prereg: "判定标准",
    report: "报告",
    data: "数据（CSV）",
    copyLink: "本节链接",
  },
};

const $ = (id) => document.getElementById(id);
const make = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};
const isPublished = (path) => /^(docs|experiments)\//.test(path) && !path.split("/").includes("..");
// `lang` is the language of the page around the note, when the note is in another one.
const address = (path, lang) =>
  `reader.html?doc=${path}${lang && lang !== (langOf(path) ?? "en") ? `&lang=${lang}` : ""}`;
const langOf = (path) => path.match(/^docs\/i18n\/(pt-br|zh-cn)\//)?.[1];

const query = new URLSearchParams(location.search);

async function requestedPath() {
  const path = query.get("doc") || "docs/README.md";
  if (isPublished(path)) return path;
  // Addresses from before the docs moved still work.
  const legacy = await fetch("legacy-paths.json")
    .then((r) => r.json())
    .catch(() => ({}));
  return legacy[path] ?? path;
}

const slug = (text) =>
  text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}_\s-]/gu, "")
    .trim()
    .replace(/\s/g, "-");

function render(markdown, path, words, lang) {
  const holder = document.createElement("template");
  holder.innerHTML = marked.parse(markdown, { gfm: true });
  const page = holder.content;
  const resolve = (link) => new URL(link, `https://repo.invalid/${path}`);
  const external = /^([a-z][a-z0-9+.-]*:|\/)/i;

  const used = new Map();
  page.querySelectorAll("h1, h2, h3, h4, h5, h6").forEach((heading) => {
    const base = slug(heading.textContent);
    const count = used.get(base) ?? 0;
    used.set(base, count + 1);
    heading.id = count ? `${base}-${count}` : base;
    if (heading.tagName !== "H1")
      heading.append(
        " ",
        make("a", { className: "anchor", href: `#${heading.id}`, textContent: "#", ariaLabel: words.copyLink }),
      );
  });

  page.querySelectorAll("a[href]:not(.anchor)").forEach((link) => {
    const href = link.getAttribute("href");
    if (external.test(href) || href.startsWith("#")) return;
    const url = resolve(href);
    const target = decodeURIComponent(url.pathname.slice(1));
    if (isPublished(target) && target.endsWith(".md"))
      link.href = address(target, langOf(target) ? null : lang) + url.hash;
    else if (isPublished(target) && !target.endsWith("/")) link.href = target;
    else link.href = REPO + target + url.hash;
  });

  page.querySelectorAll("img[src]").forEach((image) => {
    const src = image.getAttribute("src");
    if (!external.test(src)) image.src = resolve(src).pathname.slice(1);
    image.loading = "lazy";
    // site/art.py draws these ones again for a phone. GitHub only shows the wide ones.
    if (!/\/assets\/(how|life|healing)\.svg$/.test(image.src)) return;
    const picture = make(
      "picture",
      {},
      make("source", { media: PHONE, srcset: image.getAttribute("src").replace(/\.svg$/, "-narrow.svg") }),
    );
    image.replaceWith(picture);
    picture.append(image);
  });

  // GitHub alerts: > [!NOTE]
  page.querySelectorAll("blockquote > p:first-child").forEach((p) => {
    p.innerHTML = p.innerHTML.replace(/^\s*\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*(<br>)?/, () => {
      p.parentElement.classList.add("alert");
      return "";
    });
  });

  page.querySelectorAll("table").forEach((table) => {
    const box = make("div", { className: "wide", tabIndex: 0 });
    table.replaceWith(box);
    box.append(table);
  });
  return page;
}

// Older diagrams pick their own colours, some of them unreadable here. The site has one palette.
const plain = (source) => source.replace(/^\s*(style|linkStyle|classDef|class(?!.*\{))\s.*$/gm, "");

// Mermaid's step curve ends sideways, which is wrong where the diagram flows down: turn it by a quarter.
function straighten(figure, source) {
  if (!/^\s*(flowchart|graph)\s+(TB|TD|BT)\b/m.test(source)) return;
  figure.querySelectorAll("path[data-points]").forEach((path) => {
    const points = JSON.parse(atob(path.dataset.points));
    const steps = points.slice(1).map(({ x, y }, i) => `V${(points[i].y + y) / 2}H${x}V${y}`);
    path.setAttribute("d", `M${points[0].x},${points[0].y}${steps.join("")}`);
  });
}

// A line may cross the name of a group. The name then moves to the nearest free place along the top of its box, or
// above the box when there is none inside.
function clearNames(figure) {
  const lines = [...figure.querySelectorAll("path[data-points]")].flatMap((path) => {
    const matrix = path.getScreenCTM();
    return Array.from({ length: Math.ceil(path.getTotalLength() / 4) }, (_, i) =>
      path.getPointAtLength(i * 4).matrixTransform(matrix),
    );
  });
  const things = [...figure.querySelectorAll(".node, .edgeLabel")]
    .map((node) => node.getBoundingClientRect())
    .filter(({ width }) => width);
  figure.querySelectorAll(".cluster").forEach((group) => {
    const name = group.querySelector(".cluster-label");
    const box = group.querySelector("rect")?.getBoundingClientRect();
    const { left, top, height, width } = name?.getBoundingClientRect() ?? {};
    if (!box || !width) return;
    const free = ([x, y]) =>
      lines.every(
        (point) => point.x < x - 8 || point.x > x + width + 8 || point.y < y - 4 || point.y > y + height + 4,
      ) &&
      things.every(
        (thing) => thing.right < x - 4 || thing.left > x + width + 4 || thing.bottom < y || thing.top > y + height,
      );
    const row = (from, to, y) =>
      Array.from({ length: Math.max(0, Math.floor((to - from) / 4)) }, (_, i) => [from + i * 4, y]);
    const nearest = (places) => places.filter(free).sort(([a], [b]) => Math.abs(a - left) - Math.abs(b - left))[0];
    const best =
      nearest([[left, top], ...row(box.left + 10, box.right - width - 10, top)]) ??
      nearest(row(box.left - width, box.right, box.top - height - 3));
    if (!best) return;
    const scale = name.getScreenCTM().a;
    name.setAttribute(
      "transform",
      `translate(${(best[0] - left) / scale}, ${(best[1] - top) / scale}) ${name.getAttribute("transform") ?? ""}`,
    );
  });
}

async function drawDiagrams(article, words) {
  const blocks = [...article.querySelectorAll("code.language-mermaid")];
  if (!blocks.length) return;
  let mermaid;
  try {
    mermaid = (await import(MERMAID)).default;
    mermaid.initialize({
      startOnLoad: false,
      securityLevel: "strict",
      suppressErrorRendering: true,
      theme: "base",
      themeVariables: {
        fontFamily: "Bricolage Grotesque, Noto Sans SC, sans-serif",
        fontSize: "16px",
        primaryColor: "#fff4e2",
        primaryTextColor: "#4a1241",
        primaryBorderColor: "#4a1241",
        lineColor: "#4a1241",
        secondaryColor: "#ffaff3",
        tertiaryColor: "#ffe6fb",
        clusterBkg: "#ffe6fb",
        clusterBorder: "#e98bdc",
        edgeLabelBackground: "#fff4e2",
        noteBkgColor: "#ffaff3",
        noteBorderColor: "#4a1241",
      },
      flowchart: {
        curve: "step",
        padding: 14,
        nodeSpacing: 40,
        rankSpacing: 56,
        subGraphTitleMargin: { top: 6, bottom: 12 },
      },
      // Here and not in reader.css, because mermaid measures the words with it.
      themeCSS:
        '.cluster-label, .cluster-label * { font-family: "Pixelify Sans", "Fusion Pixel", sans-serif; font-size: 18px; }',
    });
    await document.fonts.ready;
  } catch {
    return; // The source of each diagram stays on the page.
  }
  // One at a time: an error in a diagram must not touch the text or the others.
  for (const [i, block] of blocks.entries()) {
    const frame = block.closest("pre");
    try {
      const { svg } = await mermaid.render(`diagram-${i}`, plain(block.textContent));
      const figure = make("div", { className: "diagram", tabIndex: 0 });
      figure.innerHTML = svg;
      // Lines are thick here, so their heads grow too.
      figure
        .querySelectorAll("marker")
        .forEach((marker) =>
          ["markerWidth", "markerHeight"].forEach((side) => marker.setAttribute(side, marker.getAttribute(side) * 1.8)),
        );
      straighten(figure, block.textContent);
      // Never smaller than three quarters: the letters would be too small, so a wide one scrolls inside its frame.
      const drawing = figure.querySelector("svg");
      const { width } = drawing.viewBox.baseVal;
      drawing.style.maxWidth = "none";
      drawing.style.width = `clamp(${width * 0.75}px, 100%, ${width}px)`;
      frame.replaceWith(figure);
      clearNames(figure);
    } catch {
      document.getElementById(`ddiagram-${i}`)?.remove();
      frame.before(make("p", { className: "broken", textContent: words.diagram }));
    }
  }
}

const label = (note, lang, words) => {
  const version = note.versions[lang];
  const kind = version.path.endsWith("prereg.md") ? words.prereg : "";
  const title = version.title.replace(/: preregistration$/, "");
  return kind ? `${title}: ${kind}` : title;
};

function buildIndex(notes, current, lang, words) {
  const list = $("reader-index");
  for (const shelf of [...new Set(notes.map((n) => n.shelf))]) {
    const items = notes
      .filter((n) => n.shelf === shelf)
      .map((note) => {
        const version = note.versions[lang];
        const link = make("a", { href: address(version.path, lang), textContent: label(note, lang, words) });
        if (note === current) link.ariaCurrent = "page";
        const item = make("li", {}, link);
        item.words = Object.values(note.versions)
          .flatMap((v) => [v.title, ...v.headings])
          .join("\n")
          .toLowerCase();
        return item;
      });
    const group = make(
      "details",
      { open: shelf !== "elixir" || current?.shelf === shelf },
      make("summary", { textContent: words[shelf] }),
      make("ul", {}, ...items),
    );
    group.usually = group.open;
    list.append(group);
  }
  const search = $("reader-search");
  search.addEventListener("input", () => {
    const wanted = search.value.trim().toLowerCase();
    let found = 0;
    for (const group of list.children) {
      let here = 0;
      for (const item of group.querySelectorAll("li")) {
        item.hidden = !item.words.includes(wanted);
        here += !item.hidden;
      }
      group.hidden = !here;
      group.open = wanted ? true : group.usually;
      found += here;
    }
    $("reader-none").replaceChildren(
      ...(found
        ? []
        : [
            words.none,
            " ",
            make("button", {
              className: "button",
              type: "button",
              textContent: words.clear,
              onclick: () => {
                search.value = "";
                search.dispatchEvent(new Event("input"));
                search.focus();
              },
            }),
          ]),
    );
  });
}

function notice(text, linkText, href) {
  $("reader-notice").append(make("p", {}, text, " ", ...(href ? [make("a", { href, textContent: linkText })] : [])));
}

async function open() {
  let path = await requestedPath();
  const notes = await fetch("assets/notes.json")
    .then((r) => r.json())
    .catch(() => []);
  const current = notes.find((n) => Object.values(n.versions).some((v) => v.path === path));
  // A link to the English text from a page in another language opens the translation.
  if (!langOf(path)) path = current?.versions[query.get("lang")]?.path ?? path;
  const lang = WORDS[query.get("lang")] ? query.get("lang") : (langOf(path) ?? "en");
  const words = WORDS[lang];

  document.documentElement.lang = words.tag;
  document.querySelectorAll("[data-text]").forEach((node) => (node.textContent = words[node.dataset.text]));
  $("reader-docs").href = address(notes[0]?.versions[lang]?.path ?? "docs/README.md");
  $("reader-home").href = lang === "en" ? "./" : `${lang}/`;
  $("reader-languages").append(
    ...Object.entries(WORDS).map(([code, { tag, name }]) => {
      const version = current?.versions[code];
      const target = version?.path ?? `docs/${code === "en" ? "" : `i18n/${code}/`}README.md`;
      const link = make("a", { href: address(target, code), textContent: name, lang: tag, hreflang: tag });
      if (code === lang) link.ariaCurrent = "true";
      // The living figure is at the same address in every language. The other sections are not.
      link.addEventListener("click", () => (link.hash = location.hash === "#live" ? "live" : ""));
      return link;
    }),
  );
  buildIndex(notes, current, lang, words);
  const wide = matchMedia("(min-width: 1000px)");
  const place = () => ($("reader-shelves").open = wide.matches);
  wide.addEventListener("change", place);
  place();

  const article = $("reader-article");
  let response;
  try {
    if (!isPublished(path) || !path.endsWith(".md")) response = { ok: false };
    else response = await fetch(path);
  } catch {
    response = null;
  }
  if (!response?.ok) {
    document.title = `${words.failed} | VIVA`;
    article.append(
      make("h1", { textContent: words.failed }),
      response
        ? make("p", {}, `${words.failedText} `, make("code", { textContent: path }))
        : make("p", { textContent: words.offline }),
      response
        ? make("p", {}, make("a", { href: address("docs/README.md", lang), textContent: words.current }))
        : make("button", { className: "button", textContent: words.retry, onclick: () => location.reload() }),
    );
    $("reader-note").ariaBusy = "false";
    return;
  }

  article.append(render(await response.text(), path, words, lang));
  $("reader-note").ariaBusy = "false";
  article.lang = WORDS[langOf(path) ?? "en"].tag;
  document.title = `${article.querySelector("h1")?.textContent ?? (current ? label(current, lang, words) : words.docs)} | VIVA`;

  if (current?.shelf === "elixir")
    notice(words.old, words.current, address(notes[0].versions[lang]?.path ?? "docs/README.md"));
  if (current?.versions[lang]?.outdated) notice(words.outdated, words.original, address(current.versions.en.path));

  const contents = () => {
    const headings = [...article.querySelectorAll("h2")];
    $("reader-contents").hidden = headings.length < 3;
    $("reader-contents")
      .querySelector("ul")
      .replaceChildren(
        ...headings.map((h) =>
          make("li", {}, make("a", { href: `#${h.id}`, textContent: h.textContent.replace(/ #$/, "") })),
        ),
      );
  };
  contents();

  const after = notes[notes.indexOf(current) + 1];
  if (current && after?.shelf === current.shelf) {
    const version = after.versions[lang];
    $("reader-next").append(
      make("img", { src: "assets/egg.svg", width: 56, height: 56, alt: "" }),
      make(
        "p",
        {},
        `${words.next} `,
        make("a", { href: address(version.path, lang), textContent: label(after, lang, words) }),
      ),
    );
  }

  const jump = () => {
    if (location.hash) document.getElementById(decodeURIComponent(location.hash.slice(1)))?.scrollIntoView();
  };
  jump();
  const figures = import("./live/figure.js").then((m) => m.mount(article, lang)).catch(console.error);
  await drawDiagrams(article, words);
  await figures;
  contents(); // the living figure has a title too
  jump();
  const figure = $("live");
  if (figure && location.hash === "#live" && document.activeElement === document.body) {
    figure.tabIndex = -1;
    figure.focus({ preventScroll: true });
  }
}

open();

// Opens again without a connection. Only on the site itself: on localhost it would keep old files around.
if (location.protocol === "https:") navigator.serviceWorker?.register(new URL("../sw.js", import.meta.url));
