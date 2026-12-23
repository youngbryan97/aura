// What a document is, read from the page, and the files people exchange it as: written and read here, as code.
//
// A program that makes documents saves them in the formats other programs open
// (.docx, .odt, .rtf, .html, .md, .txt) and opens them back. Asked of her model
// each time, a part that writes a .docx is a guess at a file format; here it is
// one implementation, tested against the programs that read those files, and a
// part only has to call it. Nothing here knows which program it is in: the
// document is whatever the work area edits.
//
// app.formats.blocks(el)        the document as blocks (paragraphs, headings, list items, tables) of styled runs
// app.formats.write(kind, el)   a Blob of the document as kind: "docx" | "odt" | "rtf" | "html" | "md" | "txt" | "pdf"
// app.formats.read(file)        Promise of the HTML of a picked file ({name, text, dataUrl, file}) of any of those kinds
// app.formats.save(kind, name)  write and download it; app.formats.open(accept) pick a file and put it in the document
(function (app) {
  const KINDS = {
    docx: { ext: "docx", label: "Word Document (.docx)", type: "application/vnd.openxmlformats-officedocument.wordprocessingml.document" },
    odt: { ext: "odt", label: "OpenDocument Text (.odt)", type: "application/vnd.oasis.opendocument.text" },
    rtf: { ext: "rtf", label: "Rich Text (.rtf)", type: "application/rtf" },
    html: { ext: "html", label: "Web Page (.html)", type: "text/html" },
    md: { ext: "md", label: "Markdown (.md)", type: "text/markdown" },
    txt: { ext: "txt", label: "Plain Text (.txt)", type: "text/plain" },
    pdf: { ext: "pdf", label: "PDF (.pdf)", type: "application/pdf", writeOnly: true },
  };
  const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  const BLOCK = /^(P|DIV|H[1-6]|LI|BLOCKQUOTE|PRE|TABLE|UL|OL|HR|SECTION|ARTICLE)$/;

  function documentElement() {
    const d = app.doc;
    if (d instanceof Element) return d;
    for (const k of ["element", "el", "page", "body", "editor"]) if (d && d[k] instanceof Element) return d[k];
    return app.work.querySelector('[contenteditable="true"], [contenteditable=""]') || app.work;
  }
  function hex(color) {
    const m = String(color || "").match(/rgba?\((\d+),\s*(\d+),\s*(\d+)(?:,\s*([\d.]+))?/);
    if (!m || (m[4] !== undefined && Number(m[4]) === 0)) return "";
    const h = [m[1], m[2], m[3]].map((n) => Number(n).toString(16).padStart(2, "0")).join("").toUpperCase();
    return h === "000000" ? "" : h;
  }
  function highlight(el) {
    for (let e = el; e && e !== documentElement() && e !== document.body; e = e.parentElement) {
      if (/^(P|LI|H[1-6]|TD|TH|DIV|BLOCKQUOTE)$/.test(e.nodeName)) return "";
      const h = hex(getComputedStyle(e).backgroundColor);
      if (h && h !== "FFFFFF") return h;
    }
    return "";
  }
  function paragraphOf(el) {
    const cs = getComputedStyle(el), size = parseFloat(cs.fontSize) || 16, lh = parseFloat(cs.lineHeight);
    return { indent: Math.round((parseFloat(cs.marginLeft) || 0) * 0.75), after: Math.round((parseFloat(cs.marginBottom) || 0) * 0.75 * 2) / 2,
      before: Math.round((parseFloat(cs.marginTop) || 0) * 0.75 * 2) / 2, lineHeight: isFinite(lh) ? Math.round((lh / size) * 100) / 100 : 0 };
  }
  // A line under or through words is drawn over everything inside the element that asks for it, though only that element's style says so.
  function drawnOver(el) {
    let said = "";
    for (let e = el; e && e !== document.body; e = e.parentElement) {
      const cs = getComputedStyle(e); said += ` ${cs.textDecorationLine || cs.textDecoration || ""}`;
      if (BLOCK.test(e.nodeName) || /^T[DH]$/.test(e.nodeName) || e === documentElement()) break;
    }
    return said;
  }
  function runStyle(el, base) {
    const cs = getComputedStyle(el), deco = drawnOver(el), raised = el.closest("sup, sub");
    const size = parseFloat(cs.fontSize) * 0.75;
    return {
      b: Number(cs.fontWeight) >= 600 || cs.fontWeight === "bold", i: cs.fontStyle === "italic",
      u: /underline/.test(deco), s: /line-through/.test(deco),
      // Words in the page's own ink are left to the ink of whatever shows the file, which on a dark page is a light one.
      color: cs.color === getComputedStyle(documentElement()).color ? "" : hex(cs.color),
      size: Math.abs(size - base) > 0.4 ? Math.round(size * 2) / 2 : 0,
      font: (cs.fontFamily || "").split(",")[0].replace(/["']/g, "").trim(), href: el.closest("a") ? el.closest("a").href : "",
      bg: highlight(el), v: raised ? raised.nodeName.toLowerCase() : "",
    };
  }
  let listCount = 0;
  function blocks(root = documentElement()) {
    const base = parseFloat(getComputedStyle(root).fontSize) * 0.75, out = [];
    let current = null;
    const start = (type, el, extra = {}) => {
      current = { type, align: el ? (getComputedStyle(el).textAlign.replace("start", "left").replace("end", "right")) : "left", runs: [], ...extra };
      out.push(current);
      return current;
    };
    const inline = (node, el) => {
      if (!current) start("p", el);
      if (node.nodeType === 3) {
        // Where the page keeps spaces and line ends as typed, as in a block of code, so does the file.
        const kept = /^pre/.test(getComputedStyle(node.parentElement).whiteSpace), pieces = kept ? node.textContent.split("\n") : [node.textContent.replace(/\s+/g, " ")];
        pieces.forEach((text, n) => {
          if (n) current.runs.push({ br: true, text: "" });
          if (text.trim() || (text && (kept || current.runs.length))) current.runs.push({ text, ...runStyle(node.parentElement, base) });
        });
      } else if (node.nodeName === "BR") {
        current.runs.push({ br: true, text: "" });
      } else if (node.nodeName === "IMG") {
        current.runs.push({ img: node, text: "", width: node.getBoundingClientRect().width * 0.75, height: node.getBoundingClientRect().height * 0.75 });
      } else if (node.nodeType === 1) {
        for (const child of node.childNodes) walk(child, node);
      }
    };
    const walk = (node, parentEl, list) => {
      if (node.nodeType !== 1) return inline(node, parentEl);
      const tag = node.nodeName;
      if (getComputedStyle(node).display === "none" || tag === "SCRIPT" || tag === "STYLE") return;
      if (!BLOCK.test(tag)) return inline(node, parentEl);
      if (tag === "UL" || tag === "OL") {
        const id = list ? list.id : ++listCount;
        for (const child of node.children) walk(child, node, { kind: tag === "OL" ? "ol" : "ul", level: (list ? list.level + 1 : 0), id });
        current = null; return;
      }
      if (tag === "HR") { start("hr", node); current = null; return; }
      if (node.dataset && node.dataset.break === "page") { start("pagebreak", node); current = null; return; }
      if (tag === "TABLE") {
        const rows = [...node.querySelectorAll(":scope > tr, :scope > * > tr")].map((tr) => [...tr.children].map((td) => blocks(td)));
        start("table", node, { rows }); current = null; return;
      }
      const type = /^H[1-6]$/.test(tag) ? tag.toLowerCase() : tag === "LI" ? "li" : "p";
      start(type, node, { ...paragraphOf(node), ...(type === "li" ? { list: list ? list.kind : "ul", level: list ? list.level : 0, id: list ? list.id : 0 } : {}) });
      for (const child of node.childNodes) {
        if (child.nodeType === 1 && BLOCK.test(child.nodeName)) { walk(child, node, list); start("p", node); }
        else walk(child, node, list);
      }
      current = null;
    };
    for (const child of root.childNodes) walk(child, root);
    return out.filter((b) => b.type === "hr" || b.type === "table" || b.type === "pagebreak" || b.runs.some((r) => r.text.trim() || r.br || r.img) || b.type !== "p" || out.length === 1);
  }

  // ── writing ─────────────────────────────────────────────────────────
  const twips = (points) => Math.round(points * 20);
  // The colours of a Word highlighter by name; any other colour behind words is shading, which some readers do not show.
  const NAMED = { yellow: "FFFF00", green: "00FF00", cyan: "00FFFF", magenta: "FF00FF", blue: "0000FF", red: "FF0000", darkBlue: "000080", darkCyan: "008080", darkGreen: "008000",
    darkMagenta: "800080", darkRed: "800000", darkYellow: "808000", darkGray: "808080", lightGray: "C0C0C0", black: "000000" };
  const marker = (color) => Object.keys(NAMED).find((name) => NAMED[name] === color);
  // A picture's own bytes where the page holds them, else as it is drawn; null where the page may not read it.
  function pictureOf(img) {
    let url = img.currentSrc || img.src || "";
    if (!/^data:image\/(png|jpeg);base64,/.test(url)) {
      const c = document.createElement("canvas"); c.width = img.naturalWidth || 1; c.height = img.naturalHeight || 1;
      try { c.getContext("2d").drawImage(img, 0, 0); url = c.toDataURL("image/png"); } catch (e) { return null; }
    }
    const said = url.match(/^data:image\/(png|jpeg);base64,([\s\S]*)$/);
    return said ? { type: `image/${said[1]}`, ext: said[1] === "jpeg" ? "jpg" : "png", bytes: Uint8Array.from(atob(said[2]), (ch) => ch.charCodeAt(0)) } : null;
  }
  // Items given flat with their depths, set as the lists inside lists they are, in a format's own marks.
  function nested(items, marks) {
    const open = []; let out = "";
    for (const b of items) {
      const depth = (b.level || 0) + 1;
      while (open.length > depth) out += marks.endItem + marks.end(open.pop());
      if (open.length === depth) { out += marks.endItem; if (open[depth - 1].list !== b.list) out += marks.end(open.pop()); }
      while (open.length < depth) { out += marks.list(b, open.length); open.push(b); if (open.length < depth) out += marks.item(null); }
      out += marks.item(b);
    }
    while (open.length) out += marks.endItem + marks.end(open.pop());
    return out;
  }
  // The blocks in order, the items of one list handed over together.
  function inOrder(bs, one, items) {
    let out = "";
    for (let n = 0; n < bs.length; n++) {
      if (bs[n].type !== "li") { out += one(bs[n], n); continue; }
      let to = n; while (to + 1 < bs.length && bs[to + 1].type === "li" && bs[to + 1].id === bs[n].id) to++;
      out += items(bs.slice(n, to + 1)); n = to;
    }
    return out;
  }
  // Every list of a document with the kind each of its levels is, so that one list's numbers never run on from another's.
  function listsOf(bs, found = new Map()) {
    for (const b of bs) {
      if (b.type === "table") b.rows.forEach((row) => row.forEach((cell) => listsOf(cell, found)));
      if (b.type !== "li") continue;
      if (!found.has(b.id)) found.set(b.id, []);
      found.get(b.id)[b.level || 0] = b.list;
    }
    return found;
  }

  // What is said of a run and of a paragraph has an order in this format (ECMA-376, CT_RPr and CT_PPr). Out of order, a reader may
  // leave out what it did not expect there: Apple's dropped every bold and italic that came before the typeface.
  function docxRun(r, kept) {
    if (r.br) return "<w:r><w:br/></w:r>";
    if (r.img) return docxPicture(r, kept);
    const p = [r.font && `<w:rFonts w:ascii="${esc(r.font)}" w:hAnsi="${esc(r.font)}" w:cs="${esc(r.font)}"/>`, r.b && "<w:b/>", r.i && "<w:i/>", r.s && "<w:strike/>",
      r.color && `<w:color w:val="${r.color}"/>`, r.size && !r.v && `<w:sz w:val="${Math.round(r.size * 2)}"/>`,
      r.bg && marker(r.bg) && `<w:highlight w:val="${marker(r.bg)}"/>`, r.u && '<w:u w:val="single"/>',
      r.bg && `<w:shd w:val="clear" w:color="auto" w:fill="${r.bg}"/>`, r.v && `<w:vertAlign w:val="${r.v === "sup" ? "superscript" : "subscript"}"/>`].filter(Boolean).join("");
    const run = `<w:r>${p ? `<w:rPr>${p}</w:rPr>` : ""}<w:t xml:space="preserve">${esc(r.text)}</w:t></w:r>`;
    return r.href ? `<w:hyperlink r:id="${kept.linked(r.href)}">${run}</w:hyperlink>` : run;
  }
  function docxPicture(r, kept) {
    const pic = pictureOf(r.img);
    if (!pic) return "";
    const id = kept.pictured(pic), n = kept.pictures.length, size = `cx="${Math.round(r.width * 12700)}" cy="${Math.round(r.height * 12700)}"`, name = esc(r.img.alt || `Picture ${n}`);
    return `<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent ${size}/><wp:docPr id="${n}" name="Picture ${n}" descr="${name}"/>` +
      `<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic><pic:nvPicPr><pic:cNvPr id="${n}" name="Picture ${n}"/><pic:cNvPicPr/></pic:nvPicPr>` +
      `<pic:blipFill><a:blip r:embed="${id}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext ${size}/></a:xfrm>` +
      '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>';
  }
  function docxBlock(b, kept) {
    if (b.type === "pagebreak") return '<w:p><w:r><w:br w:type="page"/></w:r></w:p>';
    if (b.type === "hr") return '<w:p><w:pPr><w:pBdr><w:bottom w:val="single" w:sz="6" w:space="1" w:color="auto"/></w:pBdr></w:pPr></w:p>';
    if (b.type === "table") {
      const cell = (c) => `<w:tc>${(c.length ? c : [{ type: "p", runs: [] }]).map((x) => docxBlock(x, kept)).join("")}${c.length && c[c.length - 1].type === "table" ? "<w:p/>" : ""}</w:tc>`;
      return `<w:tbl><w:tblPr><w:tblStyle w:val="TableGrid"/><w:tblW w:w="0" w:type="auto"/><w:tblBorders>${["top", "left", "bottom", "right", "insideH", "insideV"]
        .map((s) => `<w:${s} w:val="single" w:sz="4" w:space="0" w:color="auto"/>`).join("")}</w:tblBorders></w:tblPr><w:tblGrid>${(b.rows[0] || [])
        .map(() => `<w:gridCol w:w="${Math.floor(9360 / Math.max(1, (b.rows[0] || []).length))}"/>`).join("")}</w:tblGrid>${b.rows.map((row) => `<w:tr>${row.map(cell).join("")}</w:tr>`).join("")}</w:tbl>`;
    }
    const li = b.type === "li", inset = (li ? 36 * ((b.level || 0) + 1) : 0) + (b.indent || 0);
    const apart = [b.before !== undefined && `w:before="${twips(b.before)}"`, b.after !== undefined && `w:after="${twips(b.after)}"`,
      b.lineHeight && `w:line="${Math.round(b.lineHeight * 240)}" w:lineRule="auto"`].filter(Boolean).join(" ");
    const pPr = [/^h[1-6]$/.test(b.type) && `<w:pStyle w:val="Heading${b.type[1]}"/>`,
      li && `<w:numPr><w:ilvl w:val="${b.level || 0}"/><w:numId w:val="${kept.lists.indexOf(b.id) + 1}"/></w:numPr>`, apart && `<w:spacing ${apart}/>`,
      inset && `<w:ind w:left="${twips(inset)}"${li ? ' w:hanging="360"' : ""}/>`,
      b.align && b.align !== "left" && `<w:jc w:val="${b.align === "justify" ? "both" : b.align}"/>`].filter(Boolean).join("");
    return `<w:p>${pPr ? `<w:pPr>${pPr}</w:pPr>` : ""}${b.runs.map((r) => docxRun(r, kept)).join("")}</w:p>`;
  }
  function docx(bs) {
    const W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"', OFFICE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
    const lists = listsOf(bs), kept = { lists: [...lists.keys()], links: [], pictures: [],
      linked(href) { let at = this.links.indexOf(href); if (at < 0) at = this.links.push(href) - 1; return `link${at + 1}`; }, pictured(pic) { return `picture${this.pictures.push(pic)}`; } };
    const body = bs.map((b) => docxBlock(b, kept)).join("");
    const heading = (n) => `<w:style w:type="paragraph" w:styleId="Heading${n}"><w:name w:val="heading ${n}"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>` +
      `<w:pPr><w:keepNext/><w:spacing w:before="240" w:after="80"/><w:outlineLvl w:val="${n - 1}"/></w:pPr><w:rPr><w:b/><w:sz w:val="${[40, 32, 28, 26, 24, 22][n - 1]}"/></w:rPr></w:style>`;
    const lvl = (kind, i) => `<w:lvl w:ilvl="${i}"><w:start w:val="1"/><w:numFmt w:val="${kind === "ol" ? ["decimal", "lowerLetter", "lowerRoman"][i % 3] : "bullet"}"/>` +
      `<w:lvlText w:val="${kind === "ol" ? `%${i + 1}.` : ["•", "◦", "▪"][i % 3]}"/><w:lvlJc w:val="left"/><w:pPr><w:ind w:left="${720 * (i + 1)}" w:hanging="360"/></w:pPr></w:lvl>`;
    const ofLists = [...lists.values()].map((kinds) => Array.from({ length: 9 }, (_, i) => kinds[i] || kinds.find(Boolean)));
    return app.zip({
      "[Content_Types].xml": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">' +
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>' +
        '<Default Extension="png" ContentType="image/png"/><Default Extension="jpg" ContentType="image/jpeg"/>' +
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>' +
        '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>' +
        '<Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/></Types>',
      "_rels/.rels": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' +
        `<Relationship Id="rId1" Type="${OFFICE}/officeDocument" Target="word/document.xml"/></Relationships>`,
      "word/_rels/document.xml.rels": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' +
        `<Relationship Id="rId1" Type="${OFFICE}/styles" Target="styles.xml"/><Relationship Id="rId2" Type="${OFFICE}/numbering" Target="numbering.xml"/>` +
        kept.links.map((href, n) => `<Relationship Id="link${n + 1}" Type="${OFFICE}/hyperlink" Target="${esc(href)}" TargetMode="External"/>`).join("") +
        kept.pictures.map((pic, n) => `<Relationship Id="picture${n + 1}" Type="${OFFICE}/image" Target="media/picture${n + 1}.${pic.ext}"/>`).join("") + "</Relationships>",
      ...Object.fromEntries(kept.pictures.map((pic, n) => [`word/media/picture${n + 1}.${pic.ext}`, pic.bytes])),
      "word/styles.xml": `<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:styles ${W}><w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/>` +
        '<w:sz w:val="22"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="120" w:line="264" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>' +
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style>' + [1, 2, 3, 4, 5, 6].map(heading).join("") +
        '<w:style w:type="table" w:styleId="TableGrid"><w:name w:val="Table Grid"/></w:style></w:styles>',
      "word/numbering.xml": `<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:numbering ${W}>` +
        ofLists.map((kinds, n) => `<w:abstractNum w:abstractNumId="${n}"><w:multiLevelType w:val="hybridMultilevel"/>${kinds.map(lvl).join("")}</w:abstractNum>`).join("") +
        ofLists.map((_, n) => `<w:num w:numId="${n + 1}"><w:abstractNumId w:val="${n}"/></w:num>`).join("") + "</w:numbering>",
      "word/document.xml": `<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document ${W} xmlns:r="${OFFICE}" xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" ` +
        `xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><w:body>${body}` +
        `<w:sectPr><w:pgSz w:w="${Math.round(paper().w * 20)}" w:h="${Math.round(paper().h * 20)}"${paper().w > paper().h ? ' w:orient="landscape"' : ""}/>` +
        `<w:pgMar w:top="${Math.round(paper().m * 20)}" w:right="${Math.round(paper().m * 20)}" w:bottom="${Math.round(paper().m * 20)}" w:left="${Math.round(paper().m * 20)}" w:header="720" w:footer="720" w:gutter="0"/></w:sectPr></w:body></w:document>`,
    }, KINDS.docx.type);
  }
  function odt(bs) {
    const texts = [], paras = [], lists = [], pictures = [];
    const named = (all, said, letter) => { if (!said) return ""; let at = all.indexOf(said); if (at < 0) at = all.push(said) - 1; return `${letter}${at + 1}`; };
    const textStyle = (r) => named(texts, [r.b && 'fo:font-weight="bold"', r.i && 'fo:font-style="italic"', r.u && 'style:text-underline-style="solid" style:text-underline-width="auto" style:text-underline-color="font-color"',
      r.s && 'style:text-line-through-style="solid"', r.color && `fo:color="#${r.color}"`, r.bg && `fo:background-color="#${r.bg}"`, r.size && !r.v && `fo:font-size="${r.size}pt"`,
      r.font && `fo:font-family="${esc(r.font)}"`, r.v && `style:text-position="${r.v === "sup" ? "super" : "sub"} 58%"`].filter(Boolean).join(" "), "T");
    const paraStyle = (b, turned) => named(paras, [b.align && b.align !== "left" && `fo:text-align="${b.align === "right" ? "end" : b.align}"`, b.indent && `fo:margin-left="${b.indent}pt"`,
      b.before !== undefined && `fo:margin-top="${b.before}pt"`, b.after !== undefined && `fo:margin-bottom="${b.after}pt"`, b.lineHeight && `fo:line-height="${Math.round(b.lineHeight * 100)}%"`,
      b.type === "hr" && 'fo:border-bottom="0.5pt solid #000000"', turned && 'fo:break-before="page"'].filter(Boolean).join(" "), "P");
    const span = (r) => {
      if (r.br) return "<text:line-break/>";
      if (r.img) {
        const pic = pictureOf(r.img); if (!pic) return "";
        const n = pictures.push(pic);
        return `<draw:frame draw:name="Picture ${n}" text:anchor-type="as-char" svg:width="${r.width.toFixed(2)}pt" svg:height="${r.height.toFixed(2)}pt"><draw:image xlink:href="Pictures/picture${n}.${pic.ext}" xlink:type="simple" xlink:show="embed" xlink:actuate="onLoad"/></draw:frame>`;
      }
      const style = textStyle(r), text = style ? `<text:span text:style-name="${style}">${esc(r.text)}</text:span>` : esc(r.text);
      return r.href ? `<text:a xlink:type="simple" xlink:href="${esc(r.href)}">${text}</text:a>` : text;
    };
    const attr = (name) => (name ? ` text:style-name="${name}"` : "");
    const para = (b, turned) => b.type === "table"
      ? `<table:table table:name="Table"><table:table-column table:number-columns-repeated="${Math.max(1, (b.rows[0] || []).length)}"/>${b.rows.map((row) => `<table:table-row>${row.map((cell) =>
        `<table:table-cell table:style-name="Cell" office:value-type="string">${all(cell) || "<text:p/>"}</table:table-cell>`).join("")}</table:table-row>`).join("")}</table:table>`
      : /^h[1-6]$/.test(b.type) ? `<text:h${attr(paraStyle(b, turned))} text:outline-level="${b.type[1]}">${b.runs.map(span).join("")}</text:h>`
        : `<text:p${attr(paraStyle(b, turned))}>${b.runs.map(span).join("")}</text:p>`;
    const items = (some) => {
      const style = named(lists, [...listsOf(some).values()].map((kinds) => Array.from({ length: 9 }, (_, i) => kinds[i] || kinds.find(Boolean)).join())[0], "L");
      return nested(some, { list: (b, at) => `<text:list${at ? "" : attr(style)}>`, end: () => "</text:list>", endItem: "</text:list-item>",
        item: (b) => `<text:list-item>${b ? `<text:p${attr(paraStyle(b))}>${b.runs.map(span).join("")}</text:p>` : ""}` });
    };
    // A page is turned by the paragraph that starts the next one.
    const all = (some) => inOrder(some, (b, n) => b.type === "pagebreak" ? (some[n + 1] && /^(p|h[1-6])$/.test(some[n + 1].type) ? "" : para({ type: "p", runs: [] }, true)) : para(b, n > 0 && some[n - 1].type === "pagebreak"), items);
    const body = all(bs);
    const NS = 'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:style="urn:oasis:names:tc:opendocument:xmlns:style:1.0" xmlns:xlink="http://www.w3.org/1999/xlink" ' +
      'xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0" xmlns:svg="urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0" ' +
      'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" xmlns:fo="urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0"';
    const automatic = texts.map((p, n) => `<style:style style:name="T${n + 1}" style:family="text"><style:text-properties ${p}/></style:style>`).join("") +
      paras.map((p, n) => `<style:style style:name="P${n + 1}" style:family="paragraph"><style:paragraph-properties ${p}/></style:style>`).join("") +
      '<style:style style:name="Cell" style:family="table-cell"><style:table-cell-properties fo:border="0.5pt solid #000000" fo:padding="4pt"/></style:style>' +
      lists.map((said, n) => `<text:list-style style:name="L${n + 1}">${said.split(",").map((kind, i) => { const room = `<style:list-level-properties text:space-before="${18 + 36 * i}pt" text:min-label-width="18pt"/>`;
        return kind === "ol" ? `<text:list-level-style-number text:level="${i + 1}" style:num-suffix="." style:num-format="${["1", "a", "i"][i % 3]}">${room}</text:list-level-style-number>`
          : `<text:list-level-style-bullet text:level="${i + 1}" text:bullet-char="${["•", "◦", "▪"][i % 3]}">${room}</text:list-level-style-bullet>`; }).join("")}</text:list-style>`).join("");
    return app.zip({
      mimetype: KINDS.odt.type,
      "META-INF/manifest.xml": '<?xml version="1.0" encoding="UTF-8"?><manifest:manifest xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0" manifest:version="1.2">' +
        `<manifest:file-entry manifest:full-path="/" manifest:media-type="${KINDS.odt.type}"/><manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml"/><manifest:file-entry manifest:full-path="styles.xml" manifest:media-type="text/xml"/>` +
        pictures.map((pic, n) => `<manifest:file-entry manifest:full-path="Pictures/picture${n + 1}.${pic.ext}" manifest:media-type="${pic.type}"/>`).join("") + "</manifest:manifest>",
      ...Object.fromEntries(pictures.map((pic, n) => [`Pictures/picture${n + 1}.${pic.ext}`, pic.bytes])),
      "content.xml": `<?xml version="1.0" encoding="UTF-8"?><office:document-content ${NS} office:version="1.2"><office:automatic-styles>${automatic}</office:automatic-styles>` +
        `<office:body><office:text>${body}</office:text></office:body></office:document-content>`,
      "styles.xml": `<?xml version="1.0" encoding="UTF-8"?><office:document-styles ${NS} office:version="1.2"><office:automatic-styles><style:page-layout style:name="Page"><style:page-layout-properties ` +
        `fo:page-width="${paper().w}pt" fo:page-height="${paper().h}pt" style:print-orientation="${paper().w > paper().h ? "landscape" : "portrait"}" fo:margin="${paper().m}pt"/></style:page-layout></office:automatic-styles>` +
        '<office:master-styles><style:master-page style:name="Standard" style:page-layout-name="Page"/></office:master-styles></office:document-styles>',
    }, KINDS.odt.type);
  }
  function rtf(bs) {
    const colors = [], fonts = ["Calibri"];
    const at = (all, what) => { let n = all.indexOf(what); if (n < 0) n = all.push(what) - 1; return n; };
    const u = (s) => [...s].map((ch) => { const c = ch.codePointAt(0); return ch === "\\" || ch === "{" || ch === "}" ? "\\" + ch : ch === "\t" ? "\\tab " : c > 0xffff
      ? [...Array(ch.length)].map((_, n) => `\\u${ch.charCodeAt(n) - 65536}?`).join("") : c > 127 ? `\\u${c > 32767 ? c - 65536 : c}?` : ch; }).join("");
    const run = (r) => {
      if (r.br) return "\\line ";
      if (r.img) {
        const pic = pictureOf(r.img); if (!pic) return "";
        const bytes = [...pic.bytes].map((n) => n.toString(16).padStart(2, "0")).join("").replace(/.{128}/g, "$&\n");
        return `{\\pict\\${pic.ext === "jpg" ? "jpegblip" : "pngblip"}\\picw${r.img.naturalWidth || 1}\\pich${r.img.naturalHeight || 1}\\picwgoal${twips(r.width)}\\pichgoal${twips(r.height)}\n${bytes}}`;
      }
      const pre = [r.color && `\\cf${at(colors, r.color) + 1}`, r.bg && `\\chshdng0\\chcbpat${at(colors, r.bg) + 1}\\cb${at(colors, r.bg) + 1}`, r.font && `\\f${at(fonts, r.font)}`, r.b && "\\b", r.i && "\\i", r.u && "\\ul",
        r.s && "\\strike", r.v && (r.v === "sup" ? "\\super" : "\\sub"), r.size && !r.v && `\\fs${Math.round(r.size * 2)}`].filter(Boolean).join("");
      const text = pre ? `{${pre} ${u(r.text)}}` : u(r.text);
      return r.href ? `{\\field{\\*\\fldinst{HYPERLINK "${u(r.href)}"}}{\\fldrslt ${text}}}` : text;
    };
    // A list is said twice: by its place in the table of lists, and as the text a program that has no lists shows.
    const lists = listsOf(bs), kept = [...lists.keys()], counts = []; let listed = null;
    const mark = (b) => {
      if (b.type !== "li") { listed = null; return ""; }
      if (listed !== b.id) { counts.length = 0; listed = b.id; }
      const deep = b.level || 0; counts.length = deep + 1; counts[deep] = (counts[deep] || 0) + 1;
      return `\\ls${kept.indexOf(b.id) + 1}\\ilvl${deep} {\\listtext\\tab ${b.list === "ol" ? `${counts[deep]}.` : "\\u8226?"}\\tab}`;
    };
    const level = (kind, i) => `{\\listlevel\\levelnfc${kind === "ol" ? [0, 4, 2][i % 3] : 23}\\leveljc0\\levelfollow0\\levelstartat1{\\leveltext${kind === "ol" ? `\\'02\\'0${i}.` : "\\'01\\u8226?"};}{\\levelnumbers${kind === "ol" ? "\\'01" : ""};}\\fi-360\\li${720 * (i + 1)}}`;
    const listTable = () => kept.length ? `{\\*\\listtable${kept.map((id, n) => `{\\list\\listtemplateid${n + 1}\\listhybrid${Array.from({ length: 9 }, (_, i) => level(lists.get(id)[i] || lists.get(id).find(Boolean), i)).join("")}{\\listname ;}\\listid${n + 1}}`).join("\n")}}\n` +
      `{\\*\\listoverridetable${kept.map((_, n) => `{\\listoverride\\listid${n + 1}\\listoverridecount0\\ls${n + 1}}`).join("")}}\n` : "";
    const set = (b, inside) => {
      const li = b.type === "li", inset = twips((li ? 36 * ((b.level || 0) + 1) : 0) + (b.indent || 0)), marked = mark(b);
      return `\\pard\\plain${inside ? "\\intbl\\itap1" : ""}\\fs22${{ center: "\\qc", right: "\\qr", justify: "\\qj" }[b.align] || ""}${inset ? `\\li${inset}` : ""}${li ? "\\fi-360" : ""}` +
        `${b.before !== undefined ? `\\sb${twips(b.before)}` : ""}${b.after !== undefined ? `\\sa${twips(b.after)}` : ""}${b.lineHeight ? `\\sl${Math.round(b.lineHeight * 240)}\\slmult1` : ""}` +
        `${/^h[1-6]$/.test(b.type) ? `\\outlinelevel${b.type[1] - 1}` : ""}${b.type === "hr" ? "\\brdrb\\brdrs\\brdrw10" : ""} ${marked}${(b.runs || []).map(run).join("")}`;
    };
    const table = (b) => b.rows.map((row) => `\\itap1\\trowd\\trgaph108${row.map((_, n) => `\\clbrdrt\\brdrs\\brdrw10\\clbrdrl\\brdrs\\brdrw10\\clbrdrb\\brdrs\\brdrw10\\clbrdrr\\brdrs\\brdrw10\\cellx${Math.round((9360 * (n + 1)) / row.length)}`).join("")}\n` +
      `${row.map((cell) => `${(cell.length ? cell : [{ type: "p", runs: [] }]).map((x) => x.type === "table" ? set({ type: "p", runs: x.rows.flat(2).flatMap((y) => y.runs || []) }, true) : set(x, true)).join("\\par\n")}\\cell\n`).join("")}\\row\n`).join("");
    const body = bs.map((b) => b.type === "table" ? table(b) : b.type === "pagebreak" ? "\\pard\\plain\\page\n" : `${set(b)}\\par\n`).join("");
    return new Blob([`{\\rtf1\\ansi\\ansicpg1252\\deff0\\uc1{\\fonttbl${fonts.map((f, n) => `{\\f${n} ${f};}`).join("")}}{\\colortbl;${colors.map((c) =>
      `\\red${parseInt(c.slice(0, 2), 16)}\\green${parseInt(c.slice(2, 4), 16)}\\blue${parseInt(c.slice(4, 6), 16)};`).join("")}}\n${listTable()}${["paperw", "paperh", "margl", "margr", "margt", "margb"].map((k) => `\\${k}${Math.round(20 * (k === "paperw" ? paper().w : k === "paperh" ? paper().h : paper().m))}`).join("")}` +
      `${paper().w > paper().h ? "\\landscape" : ""}\\fs22\n${body}}`], { type: KINDS.rtf.type });
  }
  function htmlOf(bs) {
    const run = (r) => {
      if (r.br) return "<br>";
      if (r.img) return `<img src="${esc(r.img.currentSrc || r.img.src || "")}" alt="${esc(r.img.alt || "")}"${r.width ? ` style="width:${Math.round(r.width / 0.75)}px"` : ""}>`;
      // Spaces kept side by side are shown side by side.
      let t = esc(r.text).replace(/ {2}/g, " \u00a0");
      const css = [r.color && `color:#${r.color}`, r.bg && `background-color:#${r.bg}`, r.size && !r.v && `font-size:${r.size}pt`, r.font && `font-family:${/^[\w-]+$/.test(r.font) ? r.font : `'${esc(r.font.replace(/'/g, ""))}'`}`].filter(Boolean).join(";");
      if (r.b) t = `<strong>${t}</strong>`; if (r.i) t = `<em>${t}</em>`; if (r.u) t = `<u>${t}</u>`; if (r.s) t = `<s>${t}</s>`; if (r.v) t = `<${r.v}>${t}</${r.v}>`;
      if (css) t = `<span style="${css}">${t}</span>`; if (r.href) t = `<a href="${esc(r.href)}">${t}</a>`;
      return t;
    };
    const styled = (b) => { const css = [b.align && b.align !== "left" && `text-align:${b.align}`, b.indent && `margin-left:${b.indent}pt`, b.before !== undefined && `margin-top:${b.before}pt`,
      b.after !== undefined && `margin-bottom:${b.after}pt`, b.lineHeight && `line-height:${b.lineHeight}`].filter(Boolean).join(";"); return css ? ` style="${css}"` : ""; };
    const bare = (c) => c.length === 1 && c[0].type === "p" && !styled(c[0]);
    return inOrder(bs, (b) => b.type === "hr" ? "<hr>" : b.type === "pagebreak" ? '<div class="page-break" data-break="page" contenteditable="false"></div>'
      : b.type === "table" ? `<table border="1" cellspacing="0" cellpadding="4">${b.rows.map((row) => `<tr>${row.map((c) => `<td>${bare(c) ? c[0].runs.map(run).join("") || "<br>" : htmlOf(c)}</td>`).join("")}</tr>`).join("")}</table>`
        : `<${b.type}${styled(b)}>${b.runs.map(run).join("") || "<br>"}</${b.type}>`,
    (items) => nested(items, { list: (b) => `<${b.list}>`, end: (b) => `</${b.list}>`, endItem: "</li>", item: (b) => (b ? `<li${styled(b)}>${b.runs.map(run).join("") || "<br>"}` : "<li>") }));
  }
  function md(bs) {
    const run = (r) => { if (r.br) return "  \n"; let t = r.text.replace(/([*_`#\\])/g, "\\$1"); if (!t.trim()) return t;
      if (r.b) t = `**${t}**`; if (r.i) t = `*${t}*`; if (r.s) t = `~~${t}~~`; return r.href ? `[${t}](${r.href})` : t; };
    // A heading is bold by being a heading; its runs are not marked bold again.
    const said = bs.map((b) => b.type === "hr" ? "---" : b.type === "table" ? b.rows.map((row, n) => `| ${row.map((c) => c.map((x) => x.runs.map(run).join("")).join(" ")).join(" | ")} |` +
      (n === 0 ? `\n|${row.map(() => " --- ").join("|")}|` : "")).join("\n")
      : /^h[1-6]$/.test(b.type) ? "#".repeat(Number(b.type[1])) + " " + b.runs.map((r) => run({ ...r, b: false })).join("").trim()
        : `${b.type === "li" ? "  ".repeat(b.level || 0) + (b.list === "ol" ? "1. " : "- ") : ""}${b.runs.map(run).join("").trim()}`);
    // Items of one list follow one another on the next line; everything else is a paragraph apart.
    return said.map((line, n) => (n === 0 ? "" : bs[n].type === "li" && bs[n - 1].type === "li" ? "\n" : "\n\n") + line).join("") + "\n";
  }
  function txt(bs) {
    let n = 0;
    return bs.map((b) => { if (b.type !== "li" || b.list !== "ol") n = 0;
      return b.type === "hr" ? "----------" : b.type === "table" ? b.rows.map((row) => row.map((c) => txt(c).trim()).join("\t")).join("\n")
        : (b.type === "li" ? "  ".repeat(b.level || 0) + (b.list === "ol" ? `${++n}. ` : "• ") : "") + b.runs.map((r) => (r.br ? "\n" : r.text)).join("").trim(); }).join("\n\n") + "\n";
  }

  // The page: its size and margins in points, as the program's page setup has them, else US Letter with an inch.
  function paper() {
    const ps = app.pageSetup && app.pageSetup.get ? app.pageSetup.get() : null;
    const [w, h] = ps && app.pageSetup.inches ? app.pageSetup.inches() : [8.5, 11];
    return { w: w * 72, h: h * 72, m: (ps ? Number(ps.margin) || 1 : 1) * 72 };
  }

  // ── PDF ─────────────────────────────────────────────────────────────
  // Laid out here into pages: each paragraph's lines broken where its words would break, in the faces
  // every PDF reader has (Helvetica, Times, Courier, each in bold and italic), every run in its own
  // size and colour, underlined, struck through or highlighted as it is; headings, lists, indents,
  // line spacing, alignment (justified lines spread to both edges), tables, pictures and page breaks.
  const FACES = { sans: ["Helvetica", "Helvetica-Bold", "Helvetica-Oblique", "Helvetica-BoldOblique"],
    serif: ["Times-Roman", "Times-Bold", "Times-Italic", "Times-BoldItalic"], mono: ["Courier", "Courier-Bold", "Courier-Oblique", "Courier-BoldOblique"] };
  const SHOWN_AS = { sans: "Helvetica, Arial, sans-serif", serif: "Times, 'Times New Roman', serif", mono: "Courier, 'Courier New', monospace" };
  const faceOf = (font) => { const f = String(font || "").toLowerCase();
    return /mono|courier|menlo|consol|code/.test(f) ? "mono" : /times|georgia|garamond|cambria|palatino|book|minion|serif/.test(f) && !/sans/.test(f) ? "serif" : "sans"; };
  const WIN = { 0x20ac: 0x80, 0x201a: 0x82, 0x0192: 0x83, 0x201e: 0x84, 0x2026: 0x85, 0x2020: 0x86, 0x2021: 0x87, 0x02c6: 0x88, 0x2030: 0x89, 0x0160: 0x8a,
    0x2039: 0x8b, 0x0152: 0x8c, 0x017d: 0x8e, 0x2018: 0x91, 0x2019: 0x92, 0x201c: 0x93, 0x201d: 0x94, 0x2022: 0x95, 0x2013: 0x96, 0x2014: 0x97, 0x02dc: 0x98,
    0x2122: 0x99, 0x0161: 0x9a, 0x203a: 0x9b, 0x0153: 0x9c, 0x017e: 0x9e, 0x0178: 0x9f };
  const plainSpaces = (t) => String(t).replace(/ /g, "    ").replace(/[    ]/g, " ").replace(/[​‌‍﻿]/g, "");
  function pdfText(t) {
    let out = "(";
    for (const ch of plainSpaces(t)) {
      const c = ch.codePointAt(0);
      const b = c < 128 ? c : c >= 0xa0 && c <= 0xff ? c : WIN[c] || 63;
      if (b === 40 || b === 41 || b === 92) out += "\\" + String.fromCharCode(b);
      else if (b < 32 || b > 126) out += "\\" + b.toString(8).padStart(3, "0");
      else out += String.fromCharCode(b);
    }
    return out + ")";
  }
  const ruler = document.createElement("canvas").getContext("2d");
  function measure(text, face, b, i, size) { ruler.font = `${i ? "italic " : ""}${b ? "bold " : ""}${size}px ${SHOWN_AS[face]}`; return ruler.measureText(plainSpaces(text)).width; }
  const num = (n) => (Math.round(n * 100) / 100).toString();
  const rgb = (h) => [0, 2, 4].map((k) => num(parseInt(h.slice(k, k + 2), 16) / 255)).join(" ");
  function pdf(bs) {
    const { w: W, h: H, m: M } = paper();
    const root = documentElement(), rootStyle = getComputedStyle(root);
    const baseSize = Math.round(parseFloat(rootStyle.fontSize) * 0.75 * 2) / 2 || 12, baseFace = faceOf(rootStyle.fontFamily);
    const fonts = [], images = [], pages = [];
    let ops = [], y = 0;
    const fontId = (face, b, i) => { const name = FACES[face][(b ? 1 : 0) + (i ? 2 : 0)]; let k = fonts.indexOf(name); if (k < 0) { fonts.push(name); k = fonts.length - 1; } return `F${k + 1}`; };
    const newPage = () => { ops = []; pages.push(ops); y = H - M; };
    const room = (tall) => { if (y - tall < M && y < H - M - 0.5) newPage(); };
    newPage();
    function words(runs) {
      // A run cut into words and the spaces between, each with its style and width.
      const out = [];
      for (const r of runs) {
        if (r.br) { out.push({ br: true }); continue; }
        if (r.img) { out.push({ img: r.img, width: r.width, height: r.height }); continue; }
        const face = r.font ? faceOf(r.font) : baseFace, size = r.size || baseSize;
        for (const piece of plainSpaces(r.text).split(/(\s+)/)) {
          if (!piece) continue;
          out.push({ text: piece, space: /^\s+$/.test(piece), face, b: r.b, i: r.i, u: r.u, s: r.s, color: r.color, bg: r.bg, size, width: measure(piece, face, r.b, r.i, size) });
        }
      }
      return out;
    }
    function lines(pieces, width) {
      const out = []; let line = [], used = 0;
      const end = () => { while (line.length && line[line.length - 1].space) used -= line.pop().width; out.push({ pieces: line, width: used }); line = []; used = 0; };
      for (let p of pieces) {
        if (p.br) { end(); out[out.length - 1].forced = true; continue; }
        if (p.space && !line.length) continue;
        if (used + p.width > width && line.length && !p.space) end();
        if (p.width > width && !p.space && !p.img) {
          // One word wider than the line: broken by letters.
          let part = "";
          for (const ch of p.text) { const next = part + ch; if (measure(next, p.face, p.b, p.i, p.size) > width && part) { line.push({ ...p, text: part, width: measure(part, p.face, p.b, p.i, p.size) }); end(); part = ch; } else part = next; }
          p = { ...p, text: part, width: measure(part, p.face, p.b, p.i, p.size) };
        }
        line.push(p); used += p.width;
      }
      if (line.length || !out.length) end();
      return out;
    }
    function draw(line, x0, width, align, last, spacing) {
      const tall = Math.max(...line.pieces.map((p) => p.img ? p.height : p.size), baseSize);
      const lead = line.pieces.some((p) => p.img) ? tall + 4 : tall * spacing;
      room(lead);
      const baseline = y - Math.max(...line.pieces.map((p) => (p.img ? p.height : p.size * 0.8)), baseSize * 0.8);
      const gaps = line.pieces.filter((p) => p.space).length;
      const spread = align === "justify" && !last && !line.forced && gaps ? (width - line.width) / gaps : 0;
      let x = x0 + (align === "center" ? (width - line.width) / 2 : align === "right" ? width - line.width : 0);
      for (const p of line.pieces) {
        if (p.img) {
          try {
            const canvas = document.createElement("canvas");
            canvas.width = Math.max(1, Math.round(p.width * 2)); canvas.height = Math.max(1, Math.round(p.height * 2));
            const ctx = canvas.getContext("2d"); ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, canvas.width, canvas.height); ctx.drawImage(p.img, 0, 0, canvas.width, canvas.height);
            const bytes = atob(canvas.toDataURL("image/jpeg", 0.9).split(",")[1]);
            let hexed = ""; for (let k = 0; k < bytes.length; k++) hexed += bytes.charCodeAt(k).toString(16).padStart(2, "0");
            images.push({ w: canvas.width, h: canvas.height, data: hexed + ">" });
            ops.push(`q ${num(p.width)} 0 0 ${num(p.height)} ${num(x)} ${num(baseline)} cm /Im${images.length} Do Q`);
          } catch (e) { /* a picture from elsewhere that the page may not copy is left out */ }
          x += p.width; continue;
        }
        if (p.bg) ops.push(`${rgb(p.bg)} rg ${num(x)} ${num(baseline - p.size * 0.22)} ${num(p.width + (p.space ? spread : 0))} ${num(p.size * 1.1)} re f`);
        if (!p.space) {
          ops.push(`BT /${fontId(p.face, p.b, p.i)} ${num(p.size)} Tf ${p.color ? rgb(p.color) : "0 0 0"} rg 1 0 0 1 ${num(x)} ${num(baseline)} Tm ${pdfText(p.text)} Tj ET`);
          const lineAt = (dy) => ops.push(`${p.color ? rgb(p.color) : "0 0 0"} RG ${num(Math.max(0.5, p.size / 16))} w ${num(x)} ${num(baseline + dy)} m ${num(x + p.width)} ${num(baseline + dy)} l S`);
          if (p.u) lineAt(-p.size * 0.12);
          if (p.s) lineAt(p.size * 0.3);
        }
        x += p.width + (p.space ? spread : 0);
      }
      y -= lead;
    }
    function paragraph(b, x0, width) {
      const heading = /^h[1-6]$/.test(b.type);
      const before = b.before || (heading ? 10 : 0);
      if (before && y < H - M - 0.5) y -= before;
      const left = (b.indent || 0) + (b.type === "li" ? 18 * ((b.level || 0) + 1) : 0);
      const all = lines(words(b.runs), width - left);
      const spacing = b.lineHeight || 1.15;
      all.forEach((line, n) => {
        if (n === 0 && b.type === "li") {
          room(Math.max(...line.pieces.map((p) => p.size || baseSize), baseSize) * spacing);
          const size = line.pieces[0] && line.pieces[0].size || baseSize;
          ops.push(`BT /${fontId(baseFace, false, false)} ${num(size)} Tf 0 0 0 rg 1 0 0 1 ${num(x0 + left - 14)} ${num(y - size * 0.8)} Tm ${pdfText(b.marker)} Tj ET`);
        }
        draw(line, x0 + left, width - left, b.align || "left", n === all.length - 1, spacing);
      });
      y -= b.after !== undefined && b.after !== 0 ? b.after : heading ? 4 : b.type === "li" ? 2 : 8;
    }
    function table(b, x0, width) {
      const cols = Math.max(1, ...b.rows.map((r) => r.length)), cw = width / cols, pad = 4;
      for (const row of b.rows) {
        const cells = row.map((cell) => cell.flatMap((cb) => lines(words(cb.runs), cw - 2 * pad).map((l) => ({ line: l, align: cb.align }))));
        const tall = Math.max(...cells.map((ls) => ls.reduce((n, l) => n + Math.max(...l.line.pieces.map((p) => p.size || baseSize), baseSize) * 1.2, 0)), baseSize * 1.2) + 2 * pad;
        room(tall);
        const top = y;
        cells.forEach((ls, c) => {
          ops.push(`0.6 0.62 0.65 RG 0.6 w ${num(x0 + c * cw)} ${num(top - tall)} ${num(cw)} ${num(tall)} re S`);
          y = top - pad;
          for (const l of ls) draw(l.line, x0 + c * cw + pad, cw - 2 * pad, l.align || "left", true, 1.2);
        });
        y = top - tall;
      }
      y -= 8;
    }
    const counters = [];
    for (let b of bs) {
      if (b.type === "pagebreak") { newPage(); continue; }
      if (b.type === "hr") { room(14); y -= 6; ops.push(`0.75 0.77 0.8 RG 0.75 w ${num(M)} ${num(y)} m ${num(W - M)} ${num(y)} l S`); y -= 8; continue; }
      if (b.type === "table") { table(b, M, W - 2 * M); continue; }
      if (b.type === "li") {
        const level = b.level || 0;
        counters.length = level + 1;
        counters[level] = b.list === "ol" ? (counters[level] || 0) + 1 : 0;
        b = { ...b, marker: b.list === "ol" ? `${counters[level]}.` : "•" };
      } else counters.length = 0;
      paragraph(b, M, W - 2 * M);
    }
    // The file: fonts, pictures, then each page and what is drawn on it.
    const objects = [];
    const add = (body) => { objects.push(body); return objects.length; };
    const catalog = add(""), tree = add("");
    const fontRefs = fonts.map((name) => add(`<< /Type /Font /Subtype /Type1 /BaseFont /${name} /Encoding /WinAnsiEncoding >>`));
    const imageRefs = images.map((im) => add(`<< /Type /XObject /Subtype /Image /Width ${im.w} /Height ${im.h} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter [/ASCIIHexDecode /DCTDecode] /Length ${im.data.length} >>\nstream\n${im.data}\nendstream`));
    const resources = `<< /Font << ${fontRefs.map((r, k) => `/F${k + 1} ${r} 0 R`).join(" ")} >>${imageRefs.length ? ` /XObject << ${imageRefs.map((r, k) => `/Im${k + 1} ${r} 0 R`).join(" ")} >>` : ""} >>`;
    const kids = pages.map((page) => {
      const content = page.join("\n");
      const stream = add(`<< /Length ${content.length} >>\nstream\n${content}\nendstream`);
      return add(`<< /Type /Page /Parent ${tree} 0 R /MediaBox [0 0 ${num(W)} ${num(H)}] /Resources ${resources} /Contents ${stream} 0 R >>`);
    });
    objects[catalog - 1] = `<< /Type /Catalog /Pages ${tree} 0 R >>`;
    objects[tree - 1] = `<< /Type /Pages /Kids [${kids.map((k) => `${k} 0 R`).join(" ")}] /Count ${kids.length} >>`;
    const when = new Date(), two = (n) => String(n).padStart(2, "0");
    const info = add(`<< /Title ${pdfText(app.name || "Untitled")} /Producer ${pdfText(document.title || "")} /CreationDate (D:${when.getFullYear()}${two(when.getMonth() + 1)}${two(when.getDate())}${two(when.getHours())}${two(when.getMinutes())}${two(when.getSeconds())}) >>`);
    let out = "%PDF-1.4\n";
    const offsets = objects.map((body, k) => { const at = out.length; out += `${k + 1} 0 obj\n${body}\nendobj\n`; return at; });
    const xref = out.length;
    out += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n${offsets.map((o) => `${String(o).padStart(10, "0")} 00000 n \n`).join("")}`;
    out += `trailer\n<< /Size ${objects.length + 1} /Root ${catalog} 0 R /Info ${info} 0 R >>\nstartxref\n${xref}\n%%EOF\n`;
    return new Blob([out], { type: "application/pdf" });
  }
  function write(kind, el) {
    const bs = blocks(el || documentElement());
    if (kind === "docx") return docx(bs);
    if (kind === "odt") return odt(bs);
    if (kind === "rtf") return rtf(bs);
    if (kind === "pdf") return pdf(bs);
    if (kind === "html") return new Blob([`<!doctype html><html><head><meta charset="utf-8"><title>${esc(app.name)}</title><style>@page { size: ${paper().w}pt ${paper().h}pt; margin: ${paper().m}pt; }</style></head><body>${htmlOf(bs)}</body></html>`], { type: KINDS.html.type });
    if (kind === "md") return new Blob([md(bs)], { type: KINDS.md.type });
    return new Blob([txt(bs)], { type: KINDS.txt.type });
  }

  // ── reading ─────────────────────────────────────────────────────────
  async function unzip(buffer) {
    const bytes = new Uint8Array(buffer), view = new DataView(buffer), files = {};
    let end = bytes.length - 22;
    while (end >= 0 && view.getUint32(end, true) !== 0x06054b50) end--;
    if (end < 0) throw new Error("not a zip");
    let at = view.getUint32(end + 16, true);
    const count = view.getUint16(end + 10, true), dec = new TextDecoder();
    for (let n = 0; n < count; n++) {
      const method = view.getUint16(at + 10, true), size = view.getUint32(at + 20, true), nameLen = view.getUint16(at + 28, true);
      const extra = view.getUint16(at + 30, true), comment = view.getUint16(at + 32, true), local = view.getUint32(at + 42, true);
      const name = dec.decode(bytes.subarray(at + 46, at + 46 + nameLen));
      const start = local + 30 + view.getUint16(local + 26, true) + view.getUint16(local + 28, true);
      const data = bytes.subarray(start, start + size);
      files[name] = method === 0 ? data : new Uint8Array(await new Response(new Blob([data]).stream().pipeThrough(new DecompressionStream("deflate-raw"))).arrayBuffer());
      at += 46 + nameLen + extra + comment;
    }
    return files;
  }
  const xml = (bytes) => new DOMParser().parseFromString(new TextDecoder().decode(bytes), "application/xml");
  const dataUrl = (bytes, name) => { let held = ""; for (let n = 0; n < bytes.length; n += 8192) held += String.fromCharCode(...bytes.subarray(n, n + 8192));
    return `data:image/${/\.jpe?g$/i.test(name) ? "jpeg" : /\.gif$/i.test(name) ? "gif" : /\.bmp$/i.test(name) ? "bmp" : "png"};base64,${btoa(held)}`; };
  // Each file is read as the same blocks a page is, and set as a page by the one writer of them (htmlOf).
  function fromDocx(files) {
    const W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main", at = (el, name) => (el ? [...el.getElementsByTagNameNS(W, name)] : []);
    const attr = (el, name) => (el ? el.getAttributeNS(W, name) ?? el.getAttribute(`w:${name}`) : null), child = (el, name) => (el ? [...el.children].find((c) => c.localName === name) : null);
    const val = (el, name) => { const x = child(el, name); return x ? attr(x, "val") ?? "" : null; }, part = (name) => (files[name] ? xml(files[name]) : null);
    const targets = {}; for (const r of part("word/_rels/document.xml.rels")?.getElementsByTagName("Relationship") || []) targets[r.getAttribute("Id")] = r.getAttribute("Target");
    const styles = {}; for (const st of at(part("word/styles.xml"), "style")) styles[attr(st, "styleId")] = st;
    const numbering = part("word/numbering.xml"), abstract = {}, numbers = {};
    for (const a of at(numbering, "abstractNum")) abstract[attr(a, "abstractNumId")] = Object.fromEntries(at(a, "lvl").map((l) => [attr(l, "ilvl"), val(l, "numFmt")]));
    for (const n of at(numbering, "num")) numbers[attr(n, "numId")] = abstract[val(n, "abstractNumId")] || {};
    const on = (rp, name) => { const said = val(rp, name); return said !== null && !/^(0|false|off|none)$/.test(said); };
    const wordsOf = (rp) => {
      if (!rp) return {};
      const color = val(rp, "color"), fill = attr(child(rp, "shd"), "fill"), v = val(rp, "vertAlign"), size = val(rp, "sz"), marked = val(rp, "highlight");
      return { b: on(rp, "b"), i: on(rp, "i"), u: on(rp, "u"), s: on(rp, "strike"), color: color && color !== "auto" ? color.toUpperCase() : "", size: size ? Number(size) / 2 : 0,
        font: attr(child(rp, "rFonts"), "ascii") || "", bg: marked && NAMED[marked] ? NAMED[marked] : fill && fill !== "auto" ? fill.toUpperCase() : "", v: v === "superscript" ? "sup" : v === "subscript" ? "sub" : "" };
    };
    const runs = (el, href = "") => [...el.children].flatMap((c) => {
      if (c.localName === "hyperlink") return runs(c, targets[c.getAttribute("r:id")] || (attr(c, "anchor") ? `#${attr(c, "anchor")}` : ""));
      if (c.localName !== "r") return /^(ins|smartTag|sdt|sdtContent|fldSimple)$/.test(c.localName) ? runs(c, href) : [];
      const style = { ...wordsOf(child(c, "rPr")), href };
      return [...c.children].flatMap((x) => {
        if (x.localName === "t") return [{ ...style, text: x.textContent }];
        if (x.localName === "tab") return [{ ...style, text: "\t" }];
        if (x.localName === "br" || x.localName === "cr") return attr(x, "type") === "page" ? [{ turned: true }] : [{ br: true, text: "" }];
        const blip = x.localName === "drawing" ? [...x.getElementsByTagName("*")].find((e) => e.localName === "blip") : null, name = blip && targets[blip.getAttribute("r:embed")];
        const bytes = name && (files[`word/${name}`] || files[name.replace(/^\//, "")]); if (!bytes) return [];
        const extent = [...x.getElementsByTagName("*")].find((e) => e.localName === "extent");
        return [{ img: { src: dataUrl(bytes, name) }, text: "", width: extent ? Number(extent.getAttribute("cx")) / 12700 : 0 }];
      });
    });
    const para = (p) => {
      const pp = child(p, "pPr"), id = val(pp, "pStyle") || "", style = styles[id], heading = (id.match(/^Heading(\d)$/i) || (val(style, "name") || "").match(/^heading (\d)$/i) || [])[1];
      const num = child(pp, "numPr") || child(child(style, "pPr"), "numPr"), numId = num && val(num, "numId"), level = num ? Number(val(num, "ilvl") || 0) : 0;
      const jc = val(pp, "jc"), ind = child(pp, "ind"), room = child(pp, "spacing"), points = (el, name) => (attr(el, name) !== null ? Number(attr(el, name)) / 20 : undefined);
      const block = { type: heading ? `h${Math.min(6, heading)}` : "p", align: { both: "justify", start: "left", end: "right" }[jc] || jc || "left", before: points(room, "before"), after: points(room, "after"),
        indent: points(ind, "left") ?? points(ind, "start") ?? 0, lineHeight: attr(room, "line") && (attr(room, "lineRule") || "auto") === "auto" ? Math.round((Number(attr(room, "line")) / 240) * 100) / 100 : 0, runs: runs(p) };
      if (numId && numId !== "0" && !heading) Object.assign(block, { type: "li", list: /^(bullet|none)$/.test((numbers[numId] || {})[level] || "bullet") ? "ul" : "ol", level, id: numId, indent: Math.max(0, block.indent - 36 * (level + 1)) });
      const turned = block.runs.some((r) => r.turned); block.runs = block.runs.filter((r) => !r.turned);
      if (!block.runs.length && at(pp, "pBdr").length) return [{ type: "hr", runs: [] }];
      return turned ? (block.runs.length ? [{ type: "pagebreak", runs: [] }, block] : [{ type: "pagebreak", runs: [] }]) : [block];
    };
    const inside = (el) => [...(el ? el.children : [])].flatMap((c) => c.localName === "p" ? para(c) : c.localName === "tbl" ? [{ type: "table", rows: [...c.children].filter((tr) => tr.localName === "tr")
      .map((tr) => [...tr.children].filter((tc) => tc.localName === "tc").map(inside)) }] : /^(sdt|sdtContent)$/.test(c.localName) ? inside(c) : []);
    return inside(at(part("word/document.xml"), "body")[0]);
  }
  function fromOdt(files) {
    const doc = xml(files["content.xml"]), styles = new Map(), kinds = {}; let lists = 0;
    for (const d of [files["styles.xml"] ? xml(files["styles.xml"]) : null, doc]) if (d) {
      for (const st of d.getElementsByTagName("style:style")) styles.set(`${st.getAttribute("style:family")} ${st.getAttribute("style:name")}`, st);
      for (const l of d.getElementsByTagName("text:list-style")) kinds[l.getAttribute("style:name")] = Object.fromEntries([...l.children].map((c) => [c.getAttribute("text:level"), /number$/.test(c.localName) ? "ol" : "ul"]));
    }
    const said = (family, name, of, key) => {
      for (let n = 0, st = styles.get(`${family} ${name}`); st && n < 9; n++, st = styles.get(`${family} ${st.getAttribute("style:parent-style-name")}`)) {
        const p = [...st.children].find((c) => c.localName === `${of}-properties`); if (p && p.hasAttribute(key)) return p.getAttribute(key);
      }
      return null;
    };
    const points = (length) => { const m = String(length || "").match(/^(-?[\d.]+)(pt|in|cm|mm|px|pc)$/); return m ? Math.round(Number(m[1]) * { pt: 1, in: 72, cm: 28.3465, mm: 2.83465, px: 0.75, pc: 12 }[m[2]] * 2) / 2 : undefined; };
    const wordsOf = (family, name) => {
      const p = (key) => said(family, name, "text", key), out = {}, hexed = (c) => (/^#[0-9a-f]{6}$/i.test(c) ? c.slice(1).toUpperCase() : ""), put = (key, value, how) => { if (value !== null) out[key] = how(value); };
      put("b", p("fo:font-weight"), (x) => x === "bold" || Number(x) >= 600); put("i", p("fo:font-style"), (x) => x === "italic" || x === "oblique"); put("u", p("style:text-underline-style"), (x) => x !== "none");
      put("s", p("style:text-line-through-style"), (x) => x !== "none"); put("color", p("fo:color"), hexed); put("bg", p("fo:background-color"), hexed); put("size", p("fo:font-size"), (x) => points(x) || 0);
      put("font", p("fo:font-family") ?? p("style:font-name"), (x) => x.replace(/['"]/g, "")); put("v", p("style:text-position"), (x) => (/^(super|[1-9])/.test(x) ? "sup" : /^(sub|-)/.test(x) ? "sub" : ""));
      return out;
    };
    const runs = (el, style) => [...el.childNodes].flatMap((c) => {
      if (c.nodeType === 3) { const text = c.textContent.replace(/\s+/g, " "); return text ? [{ ...style, text }] : []; }
      if (c.nodeName === "text:line-break") return [{ br: true, text: "" }];
      if (c.nodeName === "text:s") return [{ ...style, text: " ".repeat(Number(c.getAttribute("text:c")) || 1) }];
      if (c.nodeName === "text:tab") return [{ ...style, text: "\t" }];
      if (c.nodeName === "text:a") return runs(c, { ...style, href: c.getAttribute("xlink:href") || "" });
      if (c.nodeName === "text:span") return runs(c, { ...style, ...wordsOf("text", c.getAttribute("text:style-name")) });
      if (/^(text:note|office:annotation)$/.test(c.nodeName)) return [];
      if (c.nodeName === "draw:image") { const name = c.getAttribute("xlink:href") || "", bytes = files[name.replace(/^\.\//, "")];
        return bytes ? [{ img: { src: dataUrl(bytes, name) }, text: "", width: points(c.parentElement.getAttribute("svg:width")) || 0 }] : []; }
      return runs(c, style);
    });
    const para = (el, more = {}) => {
      const name = el.getAttribute("text:style-name"), p = (key) => said("paragraph", name, "paragraph", key), heading = el.nodeName === "text:h", tall = p("fo:line-height");
      const block = { type: heading ? `h${Math.min(6, Number(el.getAttribute("text:outline-level")) || 1)}` : "p", align: { end: "right", start: "left" }[p("fo:text-align")] || p("fo:text-align") || "left",
        indent: points(p("fo:margin-left")) || 0, before: points(p("fo:margin-top")), after: points(p("fo:margin-bottom")), lineHeight: /%$/.test(tall || "") ? parseFloat(tall) / 100 : 0, runs: runs(el, heading ? {} : wordsOf("paragraph", name)), ...more };
      const ruled = !block.runs.length && /solid/.test(p("fo:border-bottom") || ""), made = ruled ? { type: "hr", runs: [] } : block;
      return p("fo:break-before") === "page" ? (block.runs.length || ruled ? [{ type: "pagebreak", runs: [] }, made] : [{ type: "pagebreak", runs: [] }]) : [made];
    };
    const inside = (el, list = null) => [...el.children].flatMap((c) => {
      if (c.nodeName === "text:p" || c.nodeName === "text:h") return para(c, list ? { type: "li", list: (list.kinds || {})[list.level + 1] || "ul", level: list.level, id: list.id } : {});
      if (c.nodeName === "text:list") return inside(c, { level: list ? list.level + 1 : 0, id: list ? list.id : ++lists, kinds: kinds[c.getAttribute("text:style-name")] || (list && list.kinds) });
      if (c.nodeName === "table:table") return [{ type: "table", rows: [...c.getElementsByTagName("table:table-row")].map((tr) => [...tr.children].filter((td) => td.nodeName === "table:table-cell").map((td) => inside(td))) }];
      return /^(text:(list-item|list-header|section)|office:text)$/.test(c.nodeName) ? inside(c, list) : [];
    });
    return inside(doc.getElementsByTagName("office:body")[0]);
  }
  function fromRtf(text) {
    const colors = [], fonts = {}, out = [], stack = [], ansi = new TextDecoder("windows-1252");
    let now = { uc: 1 }, set = {}, runs = [], cell = [], row = [], table = null, picture = null, asked = "", color = [0, 0, 0], leave = 0, bullet = "", numbered = null;
    const listKinds = {}, listOf = {}; let levels = [], named = 0;
    const say = (piece) => {
      if (leave > 0) { leave--; return; }
      if (now.dest === "fonts") fonts[now.f] = ((fonts[now.f] || "") + piece).replace(/;$/, "");
      else if (now.dest === "colors") { if (piece === ";") { colors.push(color.map((n) => n.toString(16).padStart(2, "0")).join("").toUpperCase()); color = [0, 0, 0]; } }
      else if (now.dest === "asked") asked += piece; else if (now.dest === "bullet") bullet += piece; else if (now.dest === "picture") picture.hex += piece.trim();
      else if (!now.dest) {
        const style = { b: !!now.b, i: !!now.i, u: !!now.u, s: !!now.s, color: colors[now.cf || 0] === "000000" ? "" : colors[now.cf || 0] || "", bg: now.bg ? colors[now.bg] || "" : "", size: (now.fs || 0) / 2, font: fonts[now.f] || "", v: now.v || "", href: now.href || "" };
        const last = runs[runs.length - 1], key = JSON.stringify(style);
        if (last && last.key === key) last.text += piece; else runs.push({ ...style, key, text: piece });
      }
    };
    const end = () => {
      const block = { type: set.outline !== undefined ? `h${set.outline + 1}` : "p", align: set.align || "left", indent: Math.max(0, (set.li || 0) / 20), before: set.sb === undefined ? undefined : set.sb / 20,
        after: set.sa === undefined ? undefined : set.sa / 20, lineHeight: set.sl && set.slmult ? Math.round((set.sl / 240) * 100) / 100 : 0, runs };
      const said = numbered && (listKinds[listOf[set.ls]] || [])[set.ilvl || 0];
      const kind = set.kind || said || (numbered && bullet.trim() ? (/^[\s(]*[0-9a-z]+[.)]/i.test(bullet) ? "ol" : "ul") : "");
      if (kind) { const level = set.ilvl ?? Math.max(0, Math.round((set.li || 0) / 720) - 1), before = out[out.length - 1];
        Object.assign(block, { type: "li", list: kind, level, id: set.ls ?? (before && before.type === "li" ? before.id : out.length + 1), indent: Math.max(0, block.indent - 36 * (level + 1)) }); }
      const ruled = set.ruled && !runs.length; runs = []; bullet = ""; numbered = null; set.kind = "";
      return ruled ? { type: "hr", runs: [] } : block;
    };
    const place = (block) => { if (set.inside) cell.push(block); else { table = null; out.push(block); } };
    const words = {
      par: () => place(end()), line: () => runs.push({ br: true, text: "" }), tab: () => say("\t"), page: () => { if (runs.length) place(end()); out.push({ type: "pagebreak", runs: [] }); },
      cell: () => { cell.push(end()); row.push(cell); cell = []; }, row: () => { if (!table) { table = { type: "table", rows: [] }; out.push(table); } table.rows.push(row); row = []; cell = []; },
      pard: () => { set = {}; }, plain: () => { now = { uc: now.uc, dest: now.dest, href: now.href }; }, intbl: () => { set.inside = true; }, trowd: () => { row = []; cell = []; },
      qc: () => { set.align = "center"; }, qr: () => { set.align = "right"; }, qj: () => { set.align = "justify"; }, ql: () => { set.align = "left"; }, brdrb: () => { set.ruled = true; }, outlinelevel: (n) => { if (n < 6) set.outline = n; },
      li: (n) => { if (now.dest !== "lists") set.li = n; }, sb: (n) => { set.sb = n; }, sa: (n) => { set.sa = n; }, sl: (n) => { set.sl = Math.abs(n); }, slmult: (n) => { set.slmult = n; }, ls: (n) => { if (now.dest === "lists") listOf[n] = named; else { set.ls = n; numbered = true; } }, ilvl: (n) => { set.ilvl = n; },
      b: (n) => { now.b = n !== 0; }, i: (n) => { now.i = n !== 0; }, ul: (n) => { now.u = n !== 0; }, ulnone: () => { now.u = false; }, strike: (n) => { now.s = n !== 0; }, super: () => { now.v = "sup"; }, sub: () => { now.v = "sub"; }, nosupersub: () => { now.v = ""; },
      cf: (n) => { now.cf = n; }, cb: (n) => { now.bg = n; }, chcbpat: (n) => { now.bg = n; }, highlight: (n) => { now.bg = n; }, f: (n) => { now.f = n; }, fs: (n) => { now.fs = n; }, uc: (n) => { now.uc = n; },
      red: (n) => { color[0] = n; }, green: (n) => { color[1] = n; }, blue: (n) => { color[2] = n; }, u: (n) => { say(String.fromCharCode(((n % 65536) + 65536) % 65536)); leave = now.uc; },
      fonttbl: () => { now.dest = "fonts"; }, colortbl: () => { now.dest = "colors"; }, fldinst: () => { now.dest = "asked"; asked = ""; }, fldrslt: () => { now.dest = undefined; now.href = (asked.match(/HYPERLINK\s+"([^"]+)"/) || [])[1] || ""; },
      pict: () => { now.dest = "picture"; picture = { hex: "", type: "" }; }, pngblip: () => { picture.type = "png"; }, jpegblip: () => { picture.type = "jpg"; }, picwgoal: (n) => { picture.width = n / 20; }, shppict: () => { now.dest = undefined; },
      pntext: () => { now.dest = "bullet"; }, listtext: () => { now.dest = "bullet"; }, pn: () => { now.dest = "leave"; }, pnlvlblt: () => { set.kind = "ul"; }, pndec: () => { set.kind = "ol"; }, pnlcltr: () => { set.kind = "ol"; }, pnlcrm: () => { set.kind = "ol"; },
      listtable: () => { now.dest = "lists"; }, listoverridetable: () => { now.dest = "lists"; }, list: () => { levels = []; }, levelnfc: (n) => { levels.push(n === 23 || n === 255 ? "ul" : "ol"); },
      listid: (n) => { named = n; if (levels.length) listKinds[n] = levels; levels = []; },
      bullet: () => say("•"), emdash: () => say("—"), endash: () => say("–"), lquote: () => say("‘"), rquote: () => say("’"), ldblquote: () => say("“"), rdblquote: () => say("”"),
      ...Object.fromEntries(["stylesheet", "info", "header", "footer", "nonshppict", "generator", "leveltext", "levelnumbers", "listname", "pntxta", "pntxtb"].map((w) => [w, () => { now.dest = "leave"; }])),
    };
    for (let i = 0; i < text.length; i++) {
      const ch = text[i];
      if (ch === "{") { stack.push(now); now = { ...now }; continue; }
      if (ch === "}") {
        const was = now; now = stack.pop() || now; leave = 0;
        if (was.dest === "picture" && now.dest !== "picture" && picture && picture.type) { const bytes = Uint8Array.from(picture.hex.match(/../g) || [], (h) => parseInt(h, 16));
          runs.push({ img: { src: dataUrl(bytes, `.${picture.type}`) }, text: "", width: picture.width || 0 }); picture = null; }
        continue;
      }
      if (ch !== "\\") { if (ch !== "\r" && ch !== "\n") say(ch); continue; }
      const m = text.slice(i + 1, i + 60).match(/^([a-z]+)(-?\d+)? ?|^'([0-9a-f]{2})|^([\s\S])/i);
      if (!m) continue;
      i += m[0].length;
      if (m[3]) say(ansi.decode(Uint8Array.of(parseInt(m[3], 16))));
      else if (m[4]) { if (m[4] === "*") { const known = (text.slice(i + 1).match(/^\s*\\([a-z]+)/) || [])[1]; if (!/^(fldinst|shppict|pn|listtable|listoverridetable)$/.test(known)) now.dest = "leave"; }
        else if (m[4] === "\n" || m[4] === "\r") words.par(); else if (m[4] === "~") say("\u00a0"); else if (m[4] === "_") say("‑"); else if (/[\\{}]/.test(m[4])) say(m[4]); }
      else if (now.dest !== "leave" || /^pn(lvlblt|dec|lcltr|lcrm)$/.test(m[1])) { const does = Object.hasOwn(words, m[1]) ? words[m[1]] : null; if (does) does(m[2] === undefined ? undefined : Number(m[2])); }
    }
    if (runs.length) place(end());
    // The size most of the words are in is the document's own.
    const all = (some) => some.flatMap((b) => (b.type === "table" ? b.rows.flat().flatMap(all) : b.runs)), much = {};
    for (const r of all(out)) if (r.size) much[r.size] = (much[r.size] || 0) + r.text.length;
    const usual = Number(Object.keys(much).sort((a, b) => much[b] - much[a])[0] || 0);
    for (const r of all(out)) { delete r.key; if (r.size === usual) r.size = 0; }
    return out;
  }
  const fromText = (text) => String(text).replace(/\r\n?/g, "\n").split(/\n{2,}|\n/).map((p) => `<p>${esc(p) || "<br>"}</p>`).join("");
  function fromMd(text) {
    const inline = (s) => esc(s).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/\*(.+?)\*/g, "<em>$1</em>").replace(/~~(.+?)~~/g, "<s>$1</s>")
      .replace(/\[(.+?)\]\((.+?)\)/g, '<a href="$2">$1</a>');
    return String(text).replace(/\r\n?/g, "\n").split(/\n{2,}/).map((block) => {
      const h = block.match(/^(#{1,6})\s+(.*)/);
      if (h) return `<h${h[1].length}>${inline(h[2])}</h${h[1].length}>`;
      if (/^\s*([-*]|\d+\.)\s/.test(block)) { const ol = /^\s*\d+\./.test(block);
        return `<${ol ? "ol" : "ul"}>${block.split("\n").map((l) => `<li>${inline(l.replace(/^\s*([-*]|\d+\.)\s+/, ""))}</li>`).join("")}</${ol ? "ol" : "ul"}>`; }
      if (/^-{3,}$/.test(block.trim())) return "<hr>";
      return `<p>${inline(block).replace(/\n/g, "<br>")}</p>`;
    }).join("");
  }
  function clean(html) {
    const doc = new DOMParser().parseFromString(String(html), "text/html");
    doc.querySelectorAll("script, style, iframe, object, embed, link, meta").forEach((el) => el.remove());
    doc.querySelectorAll("*").forEach((el) => [...el.attributes].forEach((a) => { if (/^on/i.test(a.name) || /^javascript:/i.test(a.value)) el.removeAttribute(a.name); }));
    return doc.body.innerHTML;
  }
  // The page a file says it is written on, its width, height and margin in inches, or null where it says nothing of one.
  function pageIn(kind, files, text) {
    const inch = (said) => { const m = String(said || "").match(/^\s*([\d.]+)(pt|in|cm|mm|px|pc)?\s*$/); return m ? Number(m[1]) / { pt: 72, in: 1, cm: 2.54, mm: 25.4, px: 96, pc: 6 }[m[2] || "pt"] : 0; };
    const twips = (n) => (n ? `${Number(n) / 20}pt` : "");
    const first = (name, el) => { const all = files[name] ? xml(files[name]).getElementsByTagName(el) : []; return all[all.length - 1] || null; };
    let w, h, m;
    if (kind === "docx") { const size = first("word/document.xml", "w:pgSz"), room = first("word/document.xml", "w:pgMar"); [w, h, m] = [size?.getAttribute("w:w"), size?.getAttribute("w:h"), room?.getAttribute("w:left")].map(twips); }
    else if (kind === "odt") { const said = first("styles.xml", "style:page-layout-properties"); [w, h, m] = ["fo:page-width", "fo:page-height"].map((k) => said?.getAttribute(k)).concat(said?.getAttribute("fo:margin-left") || said?.getAttribute("fo:margin")); }
    else if (kind === "rtf") [w, h, m] = ["paperw", "paperh", "margl"].map((k) => twips((text.match(new RegExp(`\\\\${k}(\\d+)`)) || [])[1]));
    else if (kind === "html") { const rule = (text.match(/@page\s*\{([^}]*)\}/) || [])[1] || ""; [, w, h] = rule.match(/size:\s*([\d.]+\w+)\s+([\d.]+\w+)/) || []; [, m] = rule.match(/margin:\s*([\d.]+\w+)/) || []; }
    return inch(w) && inch(h) ? [inch(w), inch(h), inch(m) || 1].map((x) => Math.round(x * 100) / 100) : null;
  }
  function kindOf(name) { const ext = String(name || "").toLowerCase().split(".").pop(); return ext === "htm" ? "html" : ext === "markdown" ? "md" : KINDS[ext] ? ext : "txt"; }
  const read = async (file) => (await opened(file)).html;
  async function opened(file) {
    const kind = kindOf(file.name);
    if (KINDS[kind] && KINDS[kind].writeOnly) throw new Error(`a ${KINDS[kind].label} file is written here, not opened`);
    const buffer = file.file ? await file.file.arrayBuffer() : file.dataUrl ? await (await fetch(file.dataUrl)).arrayBuffer() : new TextEncoder().encode(file.text || "").buffer;
    const files = kind === "docx" || kind === "odt" ? await unzip(buffer) : null;
    const text = files ? "" : file.text != null ? file.text : new TextDecoder().decode(buffer);
    const html = kind === "docx" ? clean(htmlOf(fromDocx(files))) : kind === "odt" ? clean(htmlOf(fromOdt(files))) : kind === "rtf" ? clean(htmlOf(fromRtf(text)))
      : kind === "html" ? clean(text) : kind === "md" ? fromMd(text) : fromText(text);
    return { html, page: pageIn(kind, files, text) };
  }
  function save(kind = "docx", name) {
    const k = KINDS[kind] ? kind : "txt";
    const base = String(name || app.name || "Untitled").replace(/\.[a-z0-9]+$/i, "");
    app.download(`${base}.${KINDS[k].ext}`, write(k), KINDS[k].type);
    app.notify(`Saved ${base}.${KINDS[k].ext}`);
  }
  async function open(accept = Object.values(KINDS).filter((k) => !k.writeOnly).map((k) => "." + k.ext).join(",")) {
    const file = await app.pickFile(accept);
    if (!file) return null;
    const { html, page } = await opened(file);
    documentElement().innerHTML = html;
    if (app.pageSetup && app.pageSetup.fit) { if (page) app.pageSetup.fit(...page); else app.pageSetup.own(); }
    app.name = file.name.replace(/\.[a-z0-9]+$/i, "");
    app.changed(); app.saved = true;
    return file.name;
  }
  app.formats = { kinds: KINDS, document: documentElement, blocks, write, read, save, open, kindOf };
})(app);
