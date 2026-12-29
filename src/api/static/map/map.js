// The living part of the map. All readings and verdicts come from the project's API.
import * as THREE from "./vendor/three.bundle.js";
import { OrbitControls, mergeGeometries } from "./vendor/three.bundle.js";
import { buildCampus, buildCity, CAMPUS_Z, EDGE, HALF, night, PITCH, random } from "./city.js";

const $ = (id) => document.getElementById(id);
const COLOR = { normal: "#35c58f", congestion: "#ff8a3d", interference: "#b98cff", hardware_failure: "#ff5a5f", unknown_issue: "#f2cc4b" };
const NAME = { normal: "Normal", congestion: "Congestion", interference: "Interference", hardware_failure: "Hardware failure", unknown_issue: "Unknown issue" };
const KPIS = [["load_pct", "Load", "%"], ["active_users", "Active users", ""], ["throughput_mbps", "Speed", " Mbps"],
  ["latency_ms", "Latency", " ms"], ["call_drop_rate_pct", "Call drops", "%"], ["sinr_db", "Signal quality", " dB"]];
const PEOPLE = 64, SMOKE = 26, PACKETS = 4, CARS = 90, FLOW = 12;
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
const rand = random(21);

let mode = "live", index = 0, playing = false, speed = 1, clock = 0;
let line = null, liveTowers = [], liveTime = null, trial = null, selected = null, actions = {};
const towers = new Map();

// ---------- Scene ----------
let renderer;
try {
  renderer = new THREE.WebGLRenderer({ canvas: $("scene"), antialias: true, alpha: true, powerPreference: "high-performance" });
} catch {
  say("This browser cannot show 3D. Turn on hardware acceleration in its settings.", 0);
  throw new Error("No WebGL");
}
renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
renderer.shadowMap.autoUpdate = false;  // only redrawn when the sun has moved
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(40, 1, 1, 1500);
camera.position.set(120, 215, 440);
const controls = new OrbitControls(camera, renderer.domElement);
Object.assign(controls, { enableDamping: true, dampingFactor: 0.08, minDistance: 45, maxDistance: 620, maxPolarAngle: 1.45 });
controls.target.set(-14, 0, 78);
const sky = new THREE.HemisphereLight("#dcefff", "#7d7a68", 1.5);
const sun = new THREE.DirectionalLight("#fff1d6", 2.4);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -215, right: 215, top: 215, bottom: -215, near: 10, far: 700 });
sun.shadow.bias = -0.0012; sun.shadow.normalBias = 0.6;
scene.add(sky, sun, sun.target);
sun.target.position.set(0, 0, 25);

// ---------- Towers ----------
const between = (a, b, r) => {
  const from = new THREE.Vector3(...a), to = new THREE.Vector3(...b), size = from.distanceTo(to);
  const geometry = new THREE.CylinderGeometry(r, r, size, 5);
  geometry.applyQuaternion(new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), to.clone().sub(from).normalize()));
  return geometry.translate(...from.add(to).multiplyScalar(0.5).toArray());
};
const paint = (geometry, color) => {
  const c = new THREE.Color(color), n = geometry.attributes.position.count, values = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) c.toArray(values, i * 3);
  geometry.setAttribute("color", new THREE.BufferAttribute(values, 3));
  return geometry.index ? geometry.toNonIndexed() : geometry;
};

function mastGeometry(height) {
  const parts = [], steps = 8, half = (t) => 2.7 * (1 - t) + 0.75 * t;
  const corner = (k, t) => { const h = half(t); return [[-h, -h], [h, -h], [h, h], [-h, h]][k % 4]; };
  for (let s = 0; s < steps; s++) {
    const a = s / steps, b = (s + 1) / steps, color = s % 2 ? "#f4f4f1" : "#d8483c";
    for (let k = 0; k < 4; k++) {
      const p = corner(k, a), q = corner(k, b), pn = corner(k + 1, a), qn = corner(k + 1, b);
      parts.push(paint(between([p[0], a * height, p[1]], [q[0], b * height, q[1]], 0.2), color));
      parts.push(paint(between([p[0], a * height, p[1]], [qn[0], b * height, qn[1]], 0.1), color));
      parts.push(paint(between([pn[0], a * height, pn[1]], [q[0], b * height, q[1]], 0.1), color));
      parts.push(paint(between([q[0], b * height, q[1]], [qn[0], b * height, qn[1]], 0.13), color));
    }
  }
  parts.push(paint(new THREE.CylinderGeometry(2.1, 2.1, 0.3, 20).translate(0, height - 5, 0), "#8b979e"));
  for (let k = 0; k < 3; k++) for (const side of [-0.75, 0.75]) {  // three sectors of antennas
    const panel = new THREE.BoxGeometry(0.85, 4.4, 0.4).translate(side, height - 2.6, 2.3).rotateY((k * Math.PI * 2) / 3);
    parts.push(paint(panel, "#f7f8f8"));
  }
  parts.push(paint(new THREE.CylinderGeometry(1.15, 1.15, 0.6, 20).rotateX(Math.PI / 2).translate(0, height * 0.7, 1.9), "#e4e9eb"));
  parts.push(paint(new THREE.CylinderGeometry(0.09, 0.09, 4, 6).translate(0, height + 2, 0), "#c9d0d4"));
  parts.push(paint(new THREE.BoxGeometry(3, 2.4, 2).translate(-5.4, 1.5, -4), "#dfe4e6"));  // equipment cabinet
  parts.push(paint(new THREE.CylinderGeometry(4.6, 5, 0.6, 28).translate(0, 0.5, 0), "#838e94"));
  return mergeGeometries(parts);
}

const domeMaterial = () => new THREE.ShaderMaterial({
  transparent: true, depthWrite: false, side: THREE.DoubleSide,
  uniforms: { color: { value: new THREE.Color() }, strength: { value: 0.2 } },
  vertexShader: `varying vec3 vN; varying vec3 vE; varying float vH;
    void main() { vec4 e = modelViewMatrix * vec4(position, 1.0); vN = normalize(normalMatrix * normal); vE = normalize(-e.xyz);
      vH = position.y; gl_Position = projectionMatrix * e; }`,
  fragmentShader: `uniform vec3 color; uniform float strength; varying vec3 vN; varying vec3 vE; varying float vH;
    void main() { float rim = pow(1.0 - abs(dot(vN, vE)), 2.4);
      gl_FragColor = vec4(color, (rim * 0.9 + 0.07) * strength * smoothstep(1.02, 0.25, vH)); }`,
});
const domeShape = new THREE.SphereGeometry(1, 40, 16, 0, Math.PI * 2, 0, Math.PI / 2);
const waveShape = new THREE.TorusGeometry(1, 0.012, 6, 64).rotateX(Math.PI / 2);
const glow = (color, opacity = 0.6) => new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthWrite: false });

function addTower(info) {
  const height = info.area === "office" ? 42 : 30, x = info.x * PITCH, z = info.z * PITCH;
  const group = new THREE.Group(); group.position.set(x, 0, z); scene.add(group);
  const add = (geometry, material, y = 0) => { const m = new THREE.Mesh(geometry, material); m.position.y = y; group.add(m); return m; };
  const mast = add(mastGeometry(height), new THREE.MeshLambertMaterial({ vertexColors: true }));
  mast.castShadow = true;
  const beacon = add(new THREE.SphereGeometry(0.75, 14, 10), new THREE.MeshBasicMaterial(), height + 4.2);
  const ring = add(new THREE.RingGeometry(6, 7.6, 56).rotateX(-Math.PI / 2), glow("#fff", 0.95), 0.42);
  const dome = add(domeShape, domeMaterial(), 0.4);
  const waves = [0, 1, 2].map(() => add(waveShape, glow("#fff"), height - 2));
  // Load gauge: a glass tube that fills up. The white band is the forecast for one hour later.
  const gauge = new THREE.Group(); gauge.position.set(7.6, 0.4, 4); group.add(gauge);
  const tube = new THREE.Mesh(new THREE.CylinderGeometry(1.05, 1.05, 16, 20).translate(0, 8, 0), new THREE.MeshLambertMaterial({ color: "#dff3ff", transparent: true, opacity: 0.28, depthWrite: false }));
  const fill = new THREE.Mesh(new THREE.CylinderGeometry(0.8, 0.8, 16, 20).translate(0, 8, 0), new THREE.MeshLambertMaterial());
  const mark = new THREE.Mesh(new THREE.TorusGeometry(1.25, 0.2, 8, 24).rotateX(Math.PI / 2), new THREE.MeshBasicMaterial({ color: "#fff" }));
  gauge.add(tube, fill, mark);
  // A van with a jammer appears next to the tower when there is interference.
  const jammer = new THREE.Group(); jammer.position.set(-15, 0, 12.5); jammer.visible = false; group.add(jammer);
  const van = new THREE.Mesh(mergeGeometries([paint(new THREE.BoxGeometry(5, 2.3, 2.4).translate(0, 1.7, 0), "#5a4a78"), paint(new THREE.BoxGeometry(1.5, 1.5, 2.2).translate(3.1, 1.3, 0), "#7c69a3"),
    paint(new THREE.CylinderGeometry(0.12, 0.12, 5, 6).translate(-1, 5.2, 0), "#dcd2f2"), paint(new THREE.ConeGeometry(1, 1.4, 12, 1, true).rotateZ(Math.PI / 2).translate(-0.4, 7.4, 0), "#dcd2f2")]), new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide }));
  jammer.add(van);
  const noise = [0, 1, 2].map(() => { const m = new THREE.Mesh(jagged, glow(COLOR.interference)); m.position.y = 7; jammer.add(m); return m; });
  const pick = add(new THREE.CylinderGeometry(9, 9, height + 8, 10).translate(0, height / 2, 0), new THREE.MeshBasicMaterial({ visible: false }));
  pick.userData.tower = info.tower_id;

  const label = document.createElement("div"); label.className = "label"; $("labels").append(label);
  const row = document.createElement("button");
  row.innerHTML = `<i class="dot"></i><span>${info.tower_id}</span><i class="bar"><i></i></i><span></span>`;
  row.onclick = () => select(info.tower_id, true);
  $("towers").append(row);

  // People stand on the streets around the tower.
  const people = Array.from({ length: PEOPLE }, () => {
    const along = (rand() - 0.5) * 2.3 * PITCH, side = (Math.floor(rand() * 2) - 0.5) * PITCH + (rand() - 0.5) * 5.4;
    const turn = rand() < 0.5;
    const limit = (v) => Math.max(-EDGE + 1, Math.min(EDGE - 1, v));
    return { x: limit(x + (turn ? side : along)), z: limit(z + (turn ? along : side)), turn, phase: rand() * 6.28, pace: 0.5 + rand() };
  });
  const curve = new THREE.QuadraticBezierCurve3(new THREE.Vector3(x, height * 0.7, z), new THREE.Vector3(x * 0.55 - 25, 52, (z + CAMPUS_Z) * 0.55), new THREE.Vector3(-64, 19.6, CAMPUS_Z));
  const cable = new THREE.Mesh(new THREE.TubeGeometry(curve, 44, 0.16, 5), glow("#8fdcf2", 0.35)); scene.add(cable);
  towers.set(info.tower_id, { ...info, x, z, height, beacon, ring, dome, waves, fill, mark, jammer, noise, pick, label, row, people, curve, cable,
    color: new THREE.Color(COLOR.normal), now: null, view: { load: 30, users: 60, quality: 1, drops: 0.3, forecast: 30 } });
}
const jagged = (() => {  // a broken wave, for radio noise
  const points = Array.from({ length: 49 }, (_, i) => { const a = (i / 48) * Math.PI * 2, r = 1 + (i % 2 ? 0.09 : -0.09); return new THREE.Vector3(Math.cos(a) * r, (i % 2 ? 0.05 : -0.05), Math.sin(a) * r); });
  return new THREE.TubeGeometry(new THREE.CatmullRomCurve3(points.slice(0, 48), true, "catmullrom", 0), 144, 0.022, 4);
})();

// ---------- People, phone links, cars, smoke and data packets ----------
const body = new THREE.CapsuleGeometry(0.42, 1.0, 3, 8).translate(0, 0.95, 0);
const helper = new THREE.Object3D(), tint = new THREE.Color();
let crowd, links, cars, packets, flow, smoke, campus, carList;

function addMovers() {
  const total = towers.size * PEOPLE;
  crowd = new THREE.InstancedMesh(body, new THREE.MeshLambertMaterial(), total);
  const shirts = ["#e6554f", "#3f87c4", "#f0b83f", "#4aa77a", "#ece7dc", "#8a65b5", "#2f3f4c"];
  for (let i = 0; i < total; i++) crowd.setColorAt(i, tint.set(shirts[Math.floor(rand() * shirts.length)]));
  links = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.32, depthWrite: false }));
  links.geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(total * 6), 3));
  links.geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(total * 6), 3));
  carList = Array.from({ length: CARS }, () => {
    const lane = rand() < 0.5 ? 1 : -1;
    return { road: (Math.floor(rand() * HALF * 2) - HALF + 0.5) * PITCH + lane * 1.6, lane, turn: rand() < 0.5, at: (rand() - 0.5) * 2 * EDGE, pace: 9 + rand() * 9 };
  });
  cars = new THREE.InstancedMesh(mergeGeometries([paint(new THREE.BoxGeometry(3.6, 0.9, 1.6).translate(0, 0.75, 0), "#ffffff"), paint(new THREE.BoxGeometry(1.9, 0.7, 1.4).translate(-0.2, 1.5, 0), "#53636f")]), new THREE.MeshLambertMaterial({ vertexColors: true }), CARS);
  for (let i = 0; i < CARS; i++) cars.setColorAt(i, tint.set(["#d9483b", "#f5f5f2", "#38669a", "#e4ad38", "#7c8a93"][i % 5]));
  const ball = new THREE.SphereGeometry(0.85, 12, 9);
  packets = new THREE.InstancedMesh(ball, new THREE.MeshBasicMaterial(), towers.size * PACKETS);
  flow = new THREE.InstancedMesh(ball, new THREE.MeshBasicMaterial(), FLOW);
  const dot = document.createElement("canvas"); dot.width = dot.height = 64;
  const pen = dot.getContext("2d"), fade = pen.createRadialGradient(32, 32, 2, 32, 32, 32);
  fade.addColorStop(0, "rgba(255,255,255,.9)"); fade.addColorStop(1, "rgba(255,255,255,0)"); pen.fillStyle = fade; pen.fillRect(0, 0, 64, 64);
  smoke = new THREE.Points(new THREE.BufferGeometry(), new THREE.PointsMaterial({ map: new THREE.CanvasTexture(dot), color: "#4c4c50", size: 8, transparent: true, opacity: 0.55, depthWrite: false }));
  smoke.geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(towers.size * SMOKE * 3).fill(-999), 3));
  for (const m of [crowd, links, cars, packets, flow, smoke]) { m.frustumCulled = false; scene.add(m); }
  for (const [key, text, height] of [["database", "Database", 26], ["ai", "AI models", 29], ["engineer", "Engineers", 28]]) {
    const label = document.createElement("div"); label.className = "label place"; label.textContent = text; $("labels").append(label);
    placeLabels.push({ label, at: campus.places[key].clone().setY(height) });
  }
}
const placeLabels = [];

// ---------- Data ----------
async function api(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(response.status);
  return response.json();
}
const fromLive = (t) => ({ verdict: t.verdict, confidence: t.classifier.confidence, confirmed: t.confirmed, forecast: t.forecast_load_in_1h, evidence: t.verdict === "normal" ? "" : t.evidence, usual: t.usual, ...t.readings });
const fromLine = (t, i) => { const out = {}; for (const key in t) out[key] = t[key][i]; return out; };

let lastChange = performance.now(), asking = false, lineAt = 0;
async function poll() {
  if (!asking) {
    asking = true;
    try {
      const list = await api("/towers");
      if (failed) { failed = false; say(""); }
      if (list.length && list[0].time !== liveTime) { liveTime = list[0].time; lastChange = performance.now(); }
      liveTowers = list;
      if (performance.now() - lineAt > 12000 && mode === "live") { line = await api("/map/timeline?hours=24"); actions = line.actions; lineAt = performance.now(); drawHeat(); }
      if (mode === "live") show();
    } catch { failed = true; say("The API is not answering. Start the project with .\\run.ps1 start", 0); }
    asking = false;
  }
  setTimeout(poll, 3000);
}
let failed = false;

// Put the right moment on the map: live, a replayed moment, or a fault you caused.
function show() {
  const time = mode === "live" ? liveTime : line?.times[index];
  if (!time) return;
  for (const [id, tower] of towers) {
    const live = liveTowers.find((t) => t.tower_id === id);
    if (trial?.id === id) tower.now = fromLine(trial.data, trial.step);
    else if (mode === "live") { if (live) tower.now = fromLive(live); }
    else if (line.towers[id]) tower.now = fromLine(line.towers[id], index);
  }
  const moment = new Date(trial ? trial.times[trial.step] : time);
  $("time").textContent = moment.toISOString().slice(11, 16);
  $("date").textContent = moment.toLocaleDateString("en-GB", { weekday: "long", day: "numeric", month: "short", timeZone: "UTC" });
  hourTarget = moment.getUTCHours() + moment.getUTCMinutes() / 60;
  $("live").setAttribute("aria-pressed", mode === "live"); $("replay").setAttribute("aria-pressed", mode === "replay");
  $("play").innerHTML = playing ? "&#10074;&#10074;" : "&#9654;";
  $("play").setAttribute("aria-label", playing ? "Pause" : "Play the last 24 hours");
  if (line) $("cursor").style.left = `${mode === "live" ? 100 : (index / (line.times.length - 1)) * 100}%`;
  for (const tower of towers.values()) if (tower.now) {
    const n = tower.now, bad = n.verdict !== "normal";
    tower.label.textContent = bad ? `${tower.tower_id}  ${NAME[n.verdict]}` : tower.tower_id;
    tower.label.style.setProperty("--c", COLOR[n.verdict]); tower.row.style.setProperty("--c", COLOR[n.verdict]);
    tower.row.querySelector(".bar i").style.width = `${n.load_pct}%`;
    tower.row.lastElementChild.textContent = `${Math.round(n.load_pct)}%`;
    tower.row.title = NAME[n.verdict]; tower.row.setAttribute("aria-current", tower.tower_id === selected);
  }
  drawScreen(); drawDetail();
}

function drawHeat() {
  const canvas = $("heat"), pen = canvas.getContext("2d"), ids = [...towers.keys()], n = line.times.length;
  canvas.width = canvas.clientWidth * 2; canvas.height = 108;
  const w = canvas.width / n, h = canvas.height / ids.length;
  pen.fillStyle = "rgba(255,255,255,.07)"; pen.fillRect(0, 0, canvas.width, canvas.height);
  ids.forEach((id, r) => line.towers[id]?.verdict.forEach((v, i) => { if (v !== "normal") { pen.fillStyle = COLOR[v]; pen.fillRect(i * w, r * h + 1, w + 0.6, h - 2); } }));
}

function drawScreen() {
  const { canvas, texture } = campus, pen = canvas.getContext("2d");
  const bad = [...towers.values()].filter((t) => t.now && t.now.verdict !== "normal");
  pen.fillStyle = "#081a24"; pen.fillRect(0, 0, 1024, 512);
  pen.font = "600 60px Segoe UI, sans-serif"; pen.fillStyle = "#eaf6fb";
  pen.fillText(bad.length ? `${bad.length} tower${bad.length > 1 ? "s" : ""} need${bad.length > 1 ? "" : "s"} attention` : "All towers normal", 44, 92);
  bad.slice(0, 5).forEach((t, i) => {
    pen.fillStyle = COLOR[t.now.verdict]; pen.fillRect(44, 142 + i * 70, 14, 46);
    pen.font = "600 46px Segoe UI, sans-serif"; pen.fillText(`${t.tower_id}  ${NAME[t.now.verdict]}`, 80, 182 + i * 70);
    pen.fillStyle = "#a9c2ce"; pen.font = "36px Segoe UI, sans-serif"; pen.fillText(t.now.confirmed ? "confirmed" : "checking", 800, 180 + i * 70);
  });
  if (!bad.length) { pen.fillStyle = COLOR.normal; pen.beginPath(); pen.arc(512, 300, 90, 0, 7); pen.fill(); pen.strokeStyle = "#081a24"; pen.lineWidth = 20; pen.beginPath(); pen.moveTo(468, 302); pen.lineTo(500, 336); pen.lineTo(560, 266); pen.stroke(); }
  texture.needsUpdate = true;
}

function drawDetail() {
  const tower = towers.get(selected); $("detail").hidden = !tower;
  if (!tower?.now) return;
  const n = tower.now, sure = Math.round(n.confidence * 100);
  $("detail").style.setProperty("--c", COLOR[n.verdict]);
  $("name").textContent = `${tower.tower_id}, ${tower.area} area`;
  $("status").textContent = n.verdict === "unknown_issue" ? "Unknown issue: unusual readings" : `${NAME[n.verdict]}, ${sure}% sure`;
  $("kpis").innerHTML = KPIS.map(([key, name, unit]) => `<div class="kpi"><span>${name}${n.usual ? ` <small>usually ${n.usual[key].toFixed(1)}</small>` : ""}</span><b>${n[key].toFixed(key === "active_users" ? 0 : 1)}${unit}</b></div>`).join("")
    + `<div class="kpi"><span>Load in one hour</span><b>${Math.round(n.forecast)}%</b></div>`;
  $("evidence").textContent = n.evidence ? `Why: ${n.evidence}.` : "";
  $("action").textContent = n.verdict === "normal" ? "" : `Suggested fix: ${actions[n.verdict] ?? ""}`;
  $("cause").hidden = !!trial; $("repair").hidden = trial?.id !== selected;
}

let messageTimer;
function say(text, seconds = 5) {
  $("message").hidden = !text; $("message").textContent = text; clearTimeout(messageTimer);
  if (text && seconds) messageTimer = setTimeout(() => ($("message").hidden = true), seconds * 1000);
}

// ---------- Cause a fault ----------
async function cause(fault) {
  const id = selected, at = mode === "live" ? liveTime : line.times[index];
  playing = false;
  try {
    const result = await api(`/map/what-if?tower_id=${id}&fault=${fault}&at=${encodeURIComponent(at)}`);
    trial = { id, fault, times: result.times, data: result.towers[id], start: result.fault_starts_at, step: 0, wait: 0, seen: false, sure: false };
    show(); say(`${id} is healthy. ${NAME[fault]} is about to begin.`, 0);
  } catch { say("The fault could not be tried at this moment. Pick a later time."); }
}
function stepTrial(dt) {
  if (!trial || trial.step >= trial.times.length - 1) return;
  if ((trial.wait += dt) < 1.5) return;
  trial.wait = 0; trial.step++;
  const { step, data, start, id } = trial, minutes = (step - start) * 15, verdict = data.verdict[step];
  if (step === start) say(`${NAME[trial.fault]} starts at ${id}. It grows slowly, so at first it looks almost normal.`, 0);
  if (!trial.seen && step >= start && verdict !== "normal") { trial.seen = true; say(`${minutes ? `After ${minutes} minutes` : "At the first bad reading"} the AI notices something. First guess: ${NAME[verdict]}, ${Math.round(data.confidence[step] * 100)}% sure. It waits for a second reading.`, 0); }
  else if (!trial.sure && step >= start && data.confirmed[step]) { trial.sure = true; say(`Confirmed after ${minutes} minutes: ${NAME[verdict]}. In live use, a ticket for an engineer opens now.`, 0); }
  if (step === trial.times.length - 1 && !trial.sure) say("The AI did not confirm this fault. No system catches everything.", 0);
  show();
}
function repair() { trial = null; say("Repaired. The tower shows its real readings again."); show(); }

// ---------- Movement ----------
let hour = 12, hourTarget = 12, shadowHour = -99, noon = 0;
const dayColors = [["#0b1626", "#1c3047"], ["#e79a6b", "#6f86ab"], ["#cfe5ef", "#6fa9cf"]].map((c) => c.map((x) => new THREE.Color(x)));
const mixA = new THREE.Color(), mixB = new THREE.Color(), up = new THREE.Vector3();

function daylight(dt) {
  let gap = hourTarget - hour; if (gap > 12) gap -= 24; if (gap < -12) gap += 24;
  hour = (hour + gap * Math.min(1, dt * 2.2) + 24) % 24;
  const height = Math.sin(((hour - 6) / 12) * Math.PI);
  const day = THREE.MathUtils.smoothstep(height, -0.12, 0.35), dusk = Math.max(0, 1 - Math.abs(height - 0.03) / 0.3);
  night.value = 1 - day;
  mixA.lerpColors(dayColors[0][0], dayColors[2][0], day).lerp(dayColors[1][0], dusk * 0.75);
  mixB.lerpColors(dayColors[0][1], dayColors[2][1], day).lerp(dayColors[1][1], dusk * 0.4);
  document.body.style.background = `linear-gradient(#${mixB.getHexString()}, #${mixA.getHexString()})`;
  sky.intensity = 0.95 + day * 0.92; sky.color.set("#8fb0dc").lerp(tint.set("#e6f3ff"), day);
  sun.intensity = 0.5 + day * 2.3; sun.color.set("#9db9e8").lerp(tint.set("#fff0d2"), day).lerp(tint.set("#ffb27a"), dusk * 0.6);
  if (Math.abs(hour - shadowHour) > 0.12) {  // the moon takes over at night
    const angle = day > 0.02 ? ((hour - 12) / 12) * Math.PI * 0.8 : 0.5;
    sun.position.set(Math.sin(angle) * 250, Math.max(110, Math.cos(angle) * 300), 175);
    shadowHour = hour; renderer.shadowMap.needsUpdate = true;
  }
}

function moveTowers(t, dt) {
  const ease = Math.min(1, dt * 3), link = links.geometry.attributes.position.array, shade = links.geometry.attributes.color.array, puff = smoke.geometry.attributes.position.array;
  let p = 0, k = 0, s = 0, q = 0;
  for (const tower of towers.values()) {
    const n = tower.now, v = tower.view; if (!n) { p += PEOPLE; k += PACKETS; s += SMOKE; continue; }
    const bad = n.verdict !== "normal", noisy = n.verdict === "interference", broken = n.verdict === "hardware_failure";
    v.load += (n.load_pct - v.load) * ease; v.users += (n.active_users - v.users) * ease; v.forecast += (n.forecast - v.forecast) * ease;
    v.quality += (THREE.MathUtils.clamp(n.throughput_mbps / 45, 0.12, 1.15) - v.quality) * ease; v.drops += (n.call_drop_rate_pct - v.drops) * ease;
    tower.color.lerp(tint.set(COLOR[n.verdict]), ease);
    const pulse = bad ? 0.6 + 0.4 * Math.sin(t * 5) : 1;
    tower.beacon.material.color.copy(tower.color).multiplyScalar(broken ? (Math.sin(t * 13) > 0.3 ? 1 : 0.15) : pulse);
    tower.ring.material.color.copy(tower.color); tower.ring.material.opacity = 0.95 * pulse;
    tower.ring.scale.setScalar(tower.tower_id === selected ? 1.25 : 1);
    const reach = 11 + v.quality * 20;  // the dome shrinks when the service gets worse
    tower.dome.scale.set(reach, reach * 0.75, reach); tower.dome.material.uniforms.color.value.copy(tower.color);
    tower.dome.material.uniforms.strength.value = (bad ? 0.75 : 0.4) * (0.75 + 0.25 * pulse);
    tower.waves.forEach((wave, i) => {
      const f = (t * (0.18 + v.quality * 0.22) + i / 3) % 1; wave.scale.setScalar(2 + f * reach);
      wave.material.color.copy(tower.color); wave.material.opacity = (1 - f) * 0.7 * (broken && Math.sin(t * 9 + i) > -0.2 ? 0.1 : 1);
    });
    tower.fill.scale.y = Math.max(0.02, v.load / 100); tower.fill.material.color.set("#35c58f").lerp(tint.set("#ff8a3d"), THREE.MathUtils.smoothstep(v.load, 55, 90));
    tower.mark.position.y = (v.forecast / 100) * 16;
    tower.jammer.visible = noisy;
    if (noisy) tower.noise.forEach((ring, i) => { const f = (t * 0.45 + i / 3) % 1; ring.scale.setScalar(1.5 + f * 24); ring.rotation.y = t + i; ring.material.opacity = (1 - f) * 0.95; });
    tower.cable.material.color.copy(tower.color).lerp(tint.set("#bfeaf7"), bad ? 0 : 0.6); tower.cable.material.opacity = bad ? 0.75 : 0.28;

    const visible = Math.round((v.users / 235) * PEOPLE), top = tower.height - 2;
    tower.people.forEach((person, i) => {
      const on = i < visible, walk = Math.sin(t * 0.22 * person.pace + person.phase) * 4;
      const px = person.x + (person.turn ? 0 : walk), pz = person.z + (person.turn ? walk : 0);
      helper.position.set(px, on ? 0.05 : -50, pz); helper.rotation.y = 0; helper.scale.setScalar(on ? 1.15 : 0.001); helper.updateMatrix();
      crowd.setMatrixAt(p, helper.matrix);
      const lost = Math.sin(t * 3 * person.pace + person.phase * 9) < -1 + Math.min(1.5, v.drops * 0.45) || (noisy && Math.sin(t * 17 + person.phase * 5) > 0.5);
      const a = p * 6, shown = on && !lost;
      link[a] = px; link[a + 1] = shown ? 2 : -50; link[a + 2] = pz; link[a + 3] = shown ? tower.x : px; link[a + 4] = shown ? top : -50; link[a + 5] = shown ? tower.z : pz;
      for (let c = 0; c < 6; c += 3) tower.color.toArray(shade, a + c);
      p++;
    });
    for (let i = 0; i < PACKETS; i++, k++) {
      const f = (t * 0.13 + i / PACKETS + tower.x * 0.013) % 1; tower.curve.getPoint(f, helper.position);
      helper.rotation.set(0, 0, 0); helper.scale.setScalar(bad ? 1.45 : 0.95); helper.updateMatrix();
      packets.setMatrixAt(k, helper.matrix); packets.setColorAt(k, tower.color);
    }
    for (let i = 0; i < SMOKE; i++, s++) {
      const f = (t * 0.2 + i / SMOKE) % 1;
      puff[s * 3] = tower.x + Math.sin(i * 7) * (0.6 + f * 5) + f * 9; puff[s * 3 + 1] = broken ? tower.height - 6 + f * 26 : -999; puff[s * 3 + 2] = tower.z + Math.cos(i * 5) * (0.6 + f * 5);
    }
  }
  const alarms = [...towers.values()].filter((x) => x.now && x.now.verdict !== "normal");
  for (; q < FLOW; q++) {  // database, AI, engineers. Only problems travel on to the engineers.
    const f = (t * 0.12 + q / FLOW) % 1, alarm = alarms[q % Math.max(1, alarms.length)], second = f > 0.5;
    const from = second ? 16 : -54, to = second ? 48 : -15, g = (second ? f - 0.5 : f) * 2;
    helper.position.set(from + (to - from) * g, 12 + Math.sin(g * Math.PI) * 4, CAMPUS_Z); helper.scale.setScalar(second && !alarm ? 0.001 : 1.2); helper.updateMatrix();
    flow.setMatrixAt(q, helper.matrix); flow.setColorAt(q, second && alarm ? tint.copy(alarm.color) : tint.set("#8fe3f7"));
  }
  campus.nodes.forEach((node, i) => (node.material.emissiveIntensity = 0.35 + 0.75 * Math.max(0, Math.sin(t * 3 - node.userData.layer * 1.3 + i * 0.4))));
  carList.forEach((car, i) => {
    car.at += car.pace * car.lane * dt; if (Math.abs(car.at) > EDGE - 2) car.at = -Math.sign(car.at) * (EDGE - 2);
    helper.position.set(car.turn ? car.road : car.at, 0, car.turn ? car.at : -car.road);
    helper.rotation.set(0, car.turn ? -Math.PI / 2 * car.lane : car.lane > 0 ? 0 : Math.PI, 0); helper.scale.setScalar(1); helper.updateMatrix(); cars.setMatrixAt(i, helper.matrix);
  });
  for (const m of [crowd, cars, packets, flow]) m.instanceMatrix.needsUpdate = true;
  packets.instanceColor.needsUpdate = flow.instanceColor.needsUpdate = true;
  links.geometry.attributes.position.needsUpdate = links.geometry.attributes.color.needsUpdate = smoke.geometry.attributes.position.needsUpdate = true;
}

function placeLabel(label, x, y, z) {
  up.set(x, y, z).project(camera);
  const hidden = up.z > 1 || Math.abs(up.x) > 1.05 || Math.abs(up.y) > 1.05;
  label.style.display = hidden ? "none" : "";
  if (!hidden) label.style.transform = `translate(${((up.x + 1) / 2) * innerWidth}px, ${((1 - up.y) / 2) * innerHeight}px) translate(-50%, -100%)`;
}

// ---------- Camera and tour ----------
let flight = null;
function fly(target, position) {
  flight = { from: camera.position.clone(), to: position, aim: controls.target.clone(), end: target, t: calm ? 0.99 : 0 };
}
function flyHome() { fly(new THREE.Vector3(-14, 0, 78), new THREE.Vector3(120, 215, 440)); }
function flyTo(tower, distance = 92) { fly(new THREE.Vector3(tower.x, tower.height * 0.45, tower.z), new THREE.Vector3(tower.x + distance * 0.55, tower.height + distance * 0.45, tower.z + distance * 0.85)); }
function select(id, move) { selected = id; if (move && id) flyTo(towers.get(id)); show(); }

const place = (key, back = 72) => () => fly(campus.places[key].clone().setY(3), campus.places[key].clone().add(new THREE.Vector3(18, 34, back)));
const TOUR = [
  ["A city and its network", "Ten towers serve this city. The colour of a tower is the verdict of your AI: green is normal, orange is congestion, purple is interference, red is a hardware failure.", flyHome],
  ["A tower at work", "The people are active users and the lines are their connections. The dome is the quality of the service: it shrinks when speed falls. The tube shows the load, and its white ring shows the load forecast for one hour later.", () => flyTo(towers.get("TWR001"), 84)],
  ["Readings go to the database", "Every tower sends six readings every 15 minutes. TimescaleDB stores them, and the dashboard, the models and this map all read from there.", place("database")],
  ["The AI models judge them", "One model names the fault, one notices anything unusual, and one forecasts the load. Only problems travel on to the engineers.", place("ai")],
  ["An engineer decides", "The screen shows the towers with a problem right now. The assistant explains the cause with the runbooks, and an engineer approves or rejects the fix.", place("engineer", 60)],
  ["Try it yourself", "Click a tower and cause a fault. You will see how long your own models need to notice it.", () => select("TWR006", true)],
];
let step = -1;
function tour(next) {
  step = next; $("tour").hidden = step < 0; if (step < 0) return;
  if (step >= TOUR.length) { step = -1; $("tour").hidden = true; return; }
  const [title, text, go] = TOUR[step]; selected = null; $("detail").hidden = true;
  $("tour-title").textContent = title; $("tour-text").textContent = text; $("tour-step").textContent = `${step + 1} of ${TOUR.length}`;
  $("tour-back").disabled = step === 0; $("tour-next").textContent = step === TOUR.length - 1 ? "Finish" : "Next"; go();
}

// ---------- Controls ----------
function setMode(next, at) {
  if (!line) return;
  mode = next; playing = next === "replay" && at === undefined; trial = null; say("");
  if (next === "replay") index = at ?? 0;
  show();
}
$("live").onclick = () => setMode("live");
$("replay").onclick = () => setMode("replay");
$("play").onclick = () => { if (mode === "live") return setMode("replay"); if (index >= line.times.length - 1) index = 0; trial = null; say(""); playing = !playing; show(); };
$("speed").onclick = () => { speed = { 1: 2, 2: 4, 4: 1 }[speed]; $("speed").textContent = `${speed}x`; };
const scrub = (event) => { if (!line) return; const r = $("strip").getBoundingClientRect(); setMode("replay", Math.round(THREE.MathUtils.clamp((event.clientX - r.left) / r.width, 0, 1) * (line.times.length - 1))); };
$("strip").onpointerdown = (event) => { $("strip").setPointerCapture(event.pointerId); scrub(event); };
$("strip").onpointermove = (event) => { if (event.buttons) scrub(event); };
$("close").onclick = () => { if (trial) repair(); select(null); };
$("repair").onclick = repair;
document.querySelectorAll("[data-fault]").forEach((b) => (b.onclick = () => cause(b.dataset.fault)));
$("start-tour").onclick = () => tour(0); $("tour-next").onclick = () => tour(step + 1); $("tour-back").onclick = () => tour(step - 1);
addEventListener("keydown", (e) => { if (e.key === "Escape") { tour(-1); if (trial) repair(); select(null); flyHome(); } });
const ray = new THREE.Raycaster(), mouse = new THREE.Vector2(); let down = null;
const hit = (e) => { mouse.set((e.clientX / innerWidth) * 2 - 1, 1 - (e.clientY / innerHeight) * 2); ray.setFromCamera(mouse, camera); return ray.intersectObjects([...towers.values()].map((t) => t.pick))[0]?.object.userData.tower; };
$("scene").addEventListener("pointerdown", (e) => { down = [e.clientX, e.clientY]; flight = null; });
$("scene").addEventListener("pointerup", (e) => { if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 5) { const id = hit(e); if (id) { if (trial && trial.id !== id) repair(); select(id, true); } } });
$("scene").addEventListener("pointermove", (e) => { if (!e.buttons) $("scene").style.cursor = hit(e) ? "pointer" : "grab"; });
$("scene").addEventListener("wheel", () => (flight = null), { passive: true });
function resize() { renderer.setSize(innerWidth, innerHeight, false); camera.aspect = innerWidth / innerHeight; camera.fov = camera.aspect < 1.2 ? 50 : 40;
  // On a narrow page, move the city to the right of the tower list.
  if (innerWidth > 760 && innerWidth < 1250) camera.setViewOffset(innerWidth, innerHeight, -innerWidth * 0.11, 0, innerWidth, innerHeight); else camera.clearViewOffset();
  camera.updateProjectionMatrix(); if (line) drawHeat(); }
addEventListener("resize", resize);

const timer = { last: performance.now() };
function frame(now) {
  const dt = Math.min(0.1, (now - timer.last) / 1000); timer.last = now; clock += calm ? dt * 0.25 : dt;
  if (playing && line && (noon += dt * speed) > 0.45) {
    noon = 0; if (index < line.times.length - 1) index++; else playing = false;
    show();
  }
  stepTrial(dt); daylight(dt); moveTowers(clock, dt);
  if (flight) {
    flight.t = Math.min(1, flight.t + dt / 1.6); const e = flight.t * flight.t * (3 - 2 * flight.t);
    camera.position.lerpVectors(flight.from, flight.to, e); controls.target.lerpVectors(flight.aim, flight.end, e); if (flight.t === 1) flight = null;
  }
  controls.update();
  for (const tower of towers.values()) placeLabel(tower.label, tower.x, tower.height + 9, tower.z);
  for (const { label, at } of placeLabels) placeLabel(label, at.x, at.y, at.z);
  renderer.render(scene, camera);
}

async function start() {
  resize();
  try {
    const list = await api("/map/city");
    list.forEach(addTower); buildCity(scene, list); campus = buildCampus(scene); addMovers();
    line = await api("/map/timeline?hours=24"); actions = line.actions; lineAt = performance.now(); drawHeat();
  } catch (error) { console.error(error); say("The map could not load its data. Is the project set up and running?", 0); return; }
  await poll(); hour = hourTarget; daylight(0);
  setTimeout(() => { if (mode === "live" && performance.now() - lastChange > 11000) say("No new readings are arriving. Press play to watch the last 24 hours.", 8); }, 12000);
  renderer.setAnimationLoop(frame);
  window.map3d = { towers, renderer, select, cause, tour, setMode, frame };  // handy in the browser console
}
start();
