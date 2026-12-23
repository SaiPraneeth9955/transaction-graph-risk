const byId = (id) => document.getElementById(id);
const number = new Intl.NumberFormat("en-US");
const percent = (x) => x == null ? "—" : (100 * x).toFixed(1) + "%";
const probability = (x) => x > .9995 && x < 1 ? ">99.9%" : x > 0 && x < .0005 ? "<0.1%" : percent(x);
const metric = (x) => x == null ? "—" : x.toFixed(3);
let run, current, snapshot, replay, activeRequest = 0, queueRequest = 0;
let queue = [];
const svgNS = "http://www.w3.org/2000/svg";

function element(tag, value, attrs = {}) {
  const node = document.createElement(tag);
  if (value !== null) node.textContent = value;
  for (const [key, content] of Object.entries(attrs)) node.setAttribute(key, content);
  return node;
}

function svg(tag, attrs = {}, value = null) {
  const node = document.createElementNS(svgNS, tag);
  if (value !== null) node.textContent = value;
  for (const [key, content] of Object.entries(attrs)) node.setAttribute(key, content);
  return node;
}

async function api(path, init) {
  const response = await fetch("/api/" + path, init);
  const data = await response.json();
  if (!response.ok) throw Error(typeof data.detail === "string" ? data.detail : "Request failed.");
  return data;
}

function notice(message = "") {
  byId("notice").textContent = message;
  byId("notice").hidden = !message;
}

function idButton(tx, callback, pressed) {
  const attrs = {class: "id-button", type: "button"};
  if (pressed !== undefined) attrs["aria-pressed"] = String(pressed);
  const button = element("button", tx, attrs);
  button.addEventListener("click", callback);
  return button;
}

function paintQueue() {
  byId("queue-body").replaceChildren(...queue.map((item) => {
    const row = element("tr", null);
    const id = element("td", null);
    const button = idButton(item.tx, () => openTransaction(item.tx), item.tx === current);
    button.dataset.tx = item.tx;
    id.append(button);
    row.append(id, element("td", item.step), element("td", probability(item.score),
      {class: item.review ? "score" : ""}));
    return row;
  }));
}

async function loadQueue(selectFirst = false) {
  const request = ++queueRequest;
  const step = byId("step").value;
  const connected = byId("scope").value === "connected";
  const data = await api("queue?limit=24" + (step ? "&step=" + step : "") + (connected ? "&connected=true" : ""));
  if (queueRequest !== request) return;
  queue = data.transactions;
  byId("queue-count").textContent = queue.length + " shown · " + number.format(data.count)
    + (connected ? " connected reviews" : " scored");
  paintQueue();
  if ((!current || selectFirst) && queue.length) await openTransaction(queue[0].tx);
}

async function openTransaction(tx) {
  const request = ++activeRequest;
  notice();
  try {
    const graph = await api("transactions/" + tx + "/graph?depth=" + byId("depth").value);
    if (request !== activeRequest) return;
    current = tx;
    snapshot = graph;
    const root = graph.nodes[0];
    const active = document.activeElement?.dataset.tx;
    paintQueue();
    if (active) document.querySelector(".queue [data-tx='" + active + "']")?.focus({preventScroll:true});
    paintGraph(graph);
    inspect(root);
  } catch (error) {
    if (request === activeRequest) notice(error.message);
  }
}

function relationButton(tx) {
  return idButton(tx, () => {
    const node = snapshot.nodes.find((record) => record.tx === tx);
    if (node) inspect(node);
  });
}

function positions(graph) {
  const points = new Map([[graph.root, [300, 195]]]);
  const incoming = new Set(graph.edges.filter((link) => link.target === graph.root).map((link) => link.source));
  const outgoing = new Set(graph.edges.filter((link) => link.source === graph.root).map((link) => link.target));
  const groups = {left: [], right: [], outer: []};
  for (const node of graph.nodes.slice(1)) {
    const group = incoming.has(node.tx) ? "left" : outgoing.has(node.tx) ? "right" : "outer";
    groups[group].push(node.tx);
  }
  for (const [side, ids] of Object.entries(groups)) {
    ids.forEach((id, index) => {
      if (side === "outer") {
        const x = 65 + (index % 7) * 77;
        points.set(id, [x, index < 7 ? 35 : 352]);
        return;
      }
      const spread = 226;
      const zig = ids.length > 6 ? (index % 2 ? 32 : -24) : 0;
      points.set(id, [(side === "left" ? 130 : 470) + zig, 195 + spread * ((index + 1) /
        (ids.length + 1) - .5)]);
    });
  }
  return points;
}

function paintGraph(graph) {
  byId("graph-caption").textContent = graph.nodes.length + " transactions · " + graph.edges.length
    + " visible flows · as of step " + graph.as_of;
  const scene = svg("svg", {viewBox:"0 0 600 390", "aria-hidden":"true", focusable:"false"});
  const defs = svg("defs");
  const marker = svg("marker", {id:"arrow", viewBox:"0 0 10 10", refX:9, refY:5,
    markerWidth:6, markerHeight:6, orient:"auto-start-reverse"});
  marker.append(svg("path", {d:"M 0 0 L 10 5 L 0 10 z", fill:"#67779b"}));
  defs.append(marker);
  scene.append(defs);
  const points = positions(graph);
  for (const {source, target} of graph.edges) {
    const [x1, y1] = points.get(source);
    const [x2, y2] = points.get(target);
    const distance = Math.hypot(x2 - x1, y2 - y1);
    if (!distance) continue;
    const shorten = (target === graph.root ? 19 : 11) / distance;
    scene.append(svg("line", {x1, y1, x2: x2 - (x2 - x1) * shorten,
      y2: y2 - (y2 - y1) * shorten, stroke:"#67779b", "stroke-width":"1.2",
      "marker-end":"url(#arrow)"}));
  }
  for (const node of graph.nodes) {
    const [x, y] = points.get(node.tx);
    const root = node.tx === graph.root;
    const group = svg("g", {class:"node", transform:"translate(" + x + "," + y + ")"});
    group.dataset.tx = node.tx;
    group.append(svg("circle", {r:root ? 16 : 8, fill:root ? "#47498d" : node.review ? "#a7353b" : "#727eaa",
      stroke:"#fff", "stroke-width":"1.5"}));
    group.append(svg("text", {y:root ? 33 : 19, "text-anchor":"middle"}, root ? "TX " + node.tx : node.tx));
    group.addEventListener("click", () => inspect(node));
    scene.append(group);
  }
  if (graph.nodes.length === 1) {
    scene.append(svg("text", {x:300, y:260, "text-anchor":"middle"}, "No connections visible at this timestep"));
  }
  byId("graph").replaceChildren(scene);
  const lines = graph.edges.map((edge) => {
    const item = element("li", null);
    item.append(relationButton(edge.source), element("span", "→", {"aria-label":"sends money to"}),
      relationButton(edge.target));
    return item;
  });
  if (!lines.length) lines.push(element("li", "No visible relationships."));
  byId("relations").replaceChildren(...lines);
}

function inspect(record) {
  replay = record;
  byId("answer").replaceChildren();
  byId("ask-button").disabled = false;
  byId("evidence-src").textContent = record.provenance;
  const review = record.score == null ? "No replay score" : record.review ? "Analyst review" : "Below review threshold";
  const entries = [
    ["Risk probability", probability(record.score)],
    ["Review threshold", record.score == null ? "—" : percent(run.models.find((m) => m.key === run.selected_model).threshold)],
    ["Time step", record.step],
    ["Visible incoming edges", record.incoming],
    ["Model version", record.model_version?.split(":")[0] || "—"],
  ];
  const facts = element("dl", null);
  for (const [label, value] of entries) {
    const row = element("div", null);
    const datum = element("dd", value);
    if (label === "Model version" && record.model_version) datum.title = record.model_version;
    row.append(element("dt", label), datum);
    facts.append(row);
  }
  const parts = [element("p", "TX " + record.tx, {class:"record-id"}),
    element("p", review, {class:record.review ? "badge flagged" : "badge"}), facts,
    element("p", "Calibrated on labeled validation records. Individual error bounds are unavailable.", {class:"inspect-note"})];
  if (record.tx !== current) {
    parts.push(idButton("Center on this transaction", () => openTransaction(record.tx)));
  }
  byId("selected-record").replaceChildren(...parts);
  for (const node of document.querySelectorAll(".graph .node")) {
    node.firstElementChild.setAttribute("stroke", Number(node.dataset.tx) === record.tx ? "#161938" : "#fff");
    node.firstElementChild.setAttribute("stroke-width", Number(node.dataset.tx) === record.tx ? 2.5 : 1.5);
  }
}

function sourceLink(source) {
  const [kind, first, second] = source.split(":");
  const path = kind === "tx" ? "transactions/" + first : kind === "flow" ? "flows/" + first + "/" + second :
    "statistics?start=" + first + "&end=" + second;
  return element("a", source, {href:"/api/" + path, target:"_blank", rel:"noopener"});
}

async function answerQuestion(event) {
  event.preventDefault();
  if (!replay) return;
  const tx = replay.tx;
  byId("ask-button").disabled = true;
  byId("answer").textContent = "Retrieving evidence…";
  try {
    const answer = await api("evidence", {method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({tx, intent:byId("intent").value})});
    if (replay.tx !== tx) return;
    const list = element("ul", null);
    const detail = answer.mode === "ollama" ? answer.model + " · " + Math.round(answer.elapsed_ms) + " ms"
      : "Source evidence · local model unavailable or busy";
    for (const fact of answer.facts) {
      const item = element("li", fact.text + " ");
      for (const source of fact.sources) item.append(sourceLink(source), " ");
      list.append(item);
    }
    byId("answer").replaceChildren(element("p", detail), list);
  } catch (error) {
    if (replay.tx === tx) byId("answer").textContent = error.message;
  } finally {
    if (replay.tx === tx) byId("ask-button").disabled = false;
  }
}

function chart(title, description, data, labels, diagonal) {
  const layout = {left:38, right:504, top:15, bottom:190};
  const panel = element("section", null, {class:"panel"});
  const head = element("div", null, {class:"panel-head"});
  head.append(element("h2", title));
  const scene = svg("svg", {viewBox:"0 0 525 225", class:"chart", role:"img", "aria-label":description});
  function x(value) { return layout.left + value * (layout.right - layout.left); }
  function y(value) { return layout.bottom - value * (layout.bottom - layout.top); }
  for (const value of [0, .25, .5, .75, 1]) {
    scene.append(svg("line", {x1:x(0), y1:y(value), x2:x(1), y2:y(value), stroke:"#e0e3ee"}),
      svg("text", {x:1, y:y(value) + 4}, value));
  }
  if (diagonal) scene.append(svg("line", {x1:x(0), y1:y(0), x2:x(1), y2:y(1),
    stroke:"#7d8498", "stroke-dasharray":"5 4"}));
  for (const [label, value] of labels) {
    scene.append(svg("text", {x:x(value), y:213, "text-anchor":"middle"}, label));
  }
  let prev = null;
  for (const [a, b] of data) {
    if (b === null) { prev = null; continue; }
    if (prev) scene.append(svg("line", {x1:x(prev[0]), y1:y(prev[1]), x2:x(a), y2:y(b),
      stroke:"#47498d", "stroke-width":2}));
    const point = svg("circle", {cx:x(a), cy:y(b), r:4, fill:"#47498d"});
    point.append(svg("title", {}, a.toFixed(3) + ", " + b.toFixed(3)));
    scene.append(point);
    prev = [a, b];
  }
  panel.append(head, scene, element("p", description, {class:"chart-note"}));
  return panel;
}

function renderResearch() {
  const chosen = run.models.find((m) => m.key === run.selected_model);
  const panel = element("section", null, {class:"panel"});
  const head = element("div", null, {class:"panel-head"});
  const label = element("div", null);
  label.append(element("h2", "Held-out model comparison"),
    element("p", "Steps 35–49 · " + number.format(chosen.test.n) + " labeled transactions · "
      + chosen.test.positives + " illicit"));
  if (chosen.test_ap_block_interval) {
    label.append(element("p", "Selected-model AP block interval (95%) · "
      + chosen.test_ap_block_interval.map(metric).join("–")));
  }
  head.append(label);
  const scroller = element("div", null, {class:"table-scroll"});
  scroller.tabIndex = 0;
  const table = element("table", null, {class:"research-table", "aria-label":"Held-out model comparison"});
  const header = element("thead", null);
  const headings = element("tr", null);
  ["Model", "Seed", "AP", "ROC AUC", "Precision", "Recall", "F1", "Brier", "Recall @ 5%", "Fit seconds"]
    .forEach((item) => headings.append(element("th", item, {scope:"col"})));
  header.append(headings);
  const rows = element("tbody", null);
  for (const model of run.models) {
    const m = model.test;
    const row = element("tr", null, {class:model.key === chosen.key ? "selected" : ""});
    [model.name, model.seed, metric(m.ap), metric(m.roc_auc), percent(m.precision), percent(m.recall),
      metric(m.f1), metric(m.brier), percent(m.recall_at_budget["0.05"]), model.fit_seconds.toFixed(2)]
      .forEach((value) => row.append(element("td", value)));
    rows.append(row);
  }
  table.append(header, rows);
  scroller.append(table);
  panel.append(head, scroller);
  const grid = element("div", null, {class:"research-grid"});
  grid.append(
    chart("Calibration · " + chosen.name, "Mean score (x) vs. observed illicit share (y). Dashed line is ideal.",
      chosen.reliability.map((p) => [p.mean_score, p.observed]),
      [["0",0], [".25",.25], [".50",.5], [".75",.75], ["1",1]], true),
    chart("Temporal performance · " + chosen.name, "Timestep (x) vs. average precision (y). Single-class steps omitted.",
      Object.entries(chosen.chronology).map(([step, m]) => [(Number(step)-35)/14, m.ap]),
      [["35",0], ["39",4/14], ["43",8/14], ["47",12/14], ["49",1]], false));
  byId("research").replaceChildren(panel, grid);
}

function replayTable(title, caption, columns, values) {
  const panel = element("section", null, {class:"panel"});
  const heading = element("div", null, {class:"panel-head"});
  const label = element("div", null);
  label.append(element("h2", title), element("p", caption));
  heading.append(label);
  const scroll = element("div", null, {class:"table-scroll", tabindex:"0",
    role:"region", "aria-label":title});
  const table = element("table", null, {class:"research-table", "aria-label":title});
  const head = element("thead", null);
  const row = element("tr", null);
  columns.forEach((name) => row.append(element("th", name, {scope:"col"})));
  head.append(row);
  const body = element("tbody", null);
  values.forEach((values) => {
    const line = element("tr", null);
    values.forEach((value) => line.append(element("td", value)));
    body.append(line);
  });
  table.append(head, body);
  scroll.append(table);
  panel.append(heading, scroll);
  return panel;
}

async function renderReplayStudy() {
  const {stream, allocation} = await api("replay-study");
  const research = byId("research");
  if (allocation?.length) {
    const rows = ["q","random","threshold","greedy"].map((policy, index) => {
      const runs = allocation.map((r) => r.test[policy]);
      const avg = (key) => runs.reduce((sum,r) => sum+r[key],0)/runs.length;
      return [["Q-learning","Random","Fixed threshold","Greedy ranking"][index],
        avg("reward").toFixed(1), percent(avg("recall")), percent(avg("utilization")),
        avg("false_positives").toFixed(1)];
    });
    research.append(replayTable("Sequential review allocation",
      "Retrospective test · three-seed means · same 5% per-snapshot cap",
      ["Policy","Reward","Illicit recall","Utilization","False positives"], rows));
  }
  if (stream?.length) {
    research.append(replayTable("Streaming inference benchmark",
      "Local snapshot replay · enqueue-to-commit latency",
      ["Workload","Batch","Rows/s","p50 ms","p95 ms","p99 ms","Peak MiB","Backlog","Failures"],
      stream.map((r,i) => [i+1,r.batch_size,Math.round(r.throughput),
        ...r.latency_ms_p50_p95_p99.map(x => x.toFixed(1)),
        Math.round(r.peak_rss_bytes/1048576),r.backlog_max_batches,r.failure_count])));
    const monitoring = stream.at(-1).monitoring;
    research.append(replayTable("Distribution monitoring", "Population Stability Index vs. steps 1–28",
      ["Step","Risk score PSI","Local feature 0 PSI"],
      Object.entries(monitoring).filter(([step]) => Number(step)>=35)
        .map(([step, row]) => [step,...row.psi_score_feature0.map(metric)])));
  }
}

function route() {
  const research = location.hash === "#research";
  byId("research").hidden = !research;
  byId("investigate").hidden = research;
  byId("page-title").textContent = research ? "Research evaluation" : "Investigation desk";
  byId("page-context").textContent = research ? "MODEL EVIDENCE" : "TRANSACTION INTELLIGENCE";
  for (const link of document.querySelectorAll("nav a")) {
    if (link.dataset.view === (research ? "research" : "investigate")) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
}

byId("ask").addEventListener("submit", answerQuestion);
byId("depth").addEventListener("change", () => current && openTransaction(current));
for (const control of ["step", "scope"]) {
  byId(control).addEventListener("change", () => loadQueue(true).catch((error) => notice(error.message)));
}
byId("lookup").addEventListener("submit", (event) => {
  event.preventDefault();
  openTransaction(byId("tx").value);
});
window.addEventListener("hashchange", route);
for (let step = 35; step <= 49; step++) byId("step").append(element("option", step, {value:step}));
route();
try {
  run = await api("metrics");
  byId("page-meta").textContent = "TEST 35–49  /  " + run.models.find((m) => m.key === run.selected_model).name;
  renderResearch();
  void renderReplayStudy().catch(() => {});
  await loadQueue();
} catch (error) {
  notice(error.message);
  byId("page-meta").textContent = "Replay unavailable";
}
