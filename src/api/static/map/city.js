// Everything that stands still: land, roads, buildings, trees and the control centre.
import * as THREE from "./vendor/three.bundle.js";

export const PITCH = 27, BLOCK = 20, HALF = 5;
export const EDGE = (HALF + 0.5) * PITCH;
export const CAMPUS_Z = EDGE + 48;

export function random(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const night = { value: 0 };  // 0 = day, 1 = night. Shared with the window shader.

// Draws windows from the position in the city, so one box can become any building.
function windowMaterial() {
  const material = new THREE.MeshLambertMaterial();
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uNight = night;
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", "#include <common>\nvarying vec3 vPlace; varying vec3 vSide; varying float vSeed;")
      .replace("#include <begin_vertex>", `#include <begin_vertex>
        vPlace = (modelMatrix * instanceMatrix * vec4(position, 1.0)).xyz;
        vSide = normal; vSeed = instanceMatrix[3].x * 1.7 + instanceMatrix[3].z * 3.1;`);
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", `#include <common>
        uniform float uNight; varying vec3 vPlace; varying vec3 vSide; varying float vSeed;
        float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }`)
      .replace("#include <emissivemap_fragment>", `
        if (abs(vSide.y) < 0.5) {
          vec2 wall = (abs(vSide.x) > 0.5 ? vPlace.zy : vPlace.xy) / vec2(1.35, 1.9);
          vec2 cell = floor(wall), at = fract(wall);
          float pane = step(0.2, at.x) * step(at.x, 0.8) * step(0.28, at.y) * step(at.y, 0.82);
          float lit = step(hash(cell + vSeed), 0.42);
          diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.20, 0.30, 0.38), pane * 0.75);
          totalEmissiveRadiance += vec3(1.0, 0.74, 0.40) * pane * lit * uNight * 0.95;
        }`);
  };
  return material;
}

function instanced(scene, geometry, material, items, cast = true) {
  const mesh = new THREE.InstancedMesh(geometry, material, items.length);
  const helper = new THREE.Object3D(), color = new THREE.Color();
  items.forEach((item, i) => {
    helper.position.set(item.x, item.y ?? 0, item.z);
    helper.scale.set(item.w, item.h, item.d);
    helper.rotation.y = item.turn ?? 0;
    helper.updateMatrix();
    mesh.setMatrixAt(i, helper.matrix);
    mesh.setColorAt(i, color.set(item.color));
  });
  mesh.castShadow = cast; mesh.receiveShadow = true;
  scene.add(mesh);
  return mesh;
}

function slab(scene, width, depth, z, top) {
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(width, 9, depth),
    ["#5b5149", "#5b5149", top, "#463e38", "#6a5e54", "#5b5149"].map((c) => new THREE.MeshLambertMaterial({ color: c })));
  mesh.position.set(0, -4.5, z); mesh.receiveShadow = true;
  scene.add(mesh);
}

export function buildCity(scene, towers) {
  const rand = random(7);
  const taken = new Set(towers.map((t) => `${t.x},${t.z}`));
  const pads = [], blocks = [], houses = [], roofs = [], trees = [], trunks = [], marks = [];
  slab(scene, EDGE * 2 + 8, EDGE * 2 + 8, 0, "#39434a");

  const tree = (x, z) => {
    const size = 1.3 + rand() * 1.1;
    trunks.push({ x, z, y: 0.7, w: 0.3, h: 1.4, d: 0.3, color: "#6b4f3a" });
    trees.push({ x, z, y: 1.2 + size, w: size, h: size * 1.25, d: size, color: ["#4f8a55", "#5d9a5b", "#417a50"][Math.floor(rand() * 3)] });
  };

  for (let i = -HALF; i <= HALF; i++) for (let j = -HALF; j <= HALF; j++) {
    const x = i * PITCH, z = j * PITCH, far = Math.hypot(i, j);
    const tower = taken.has(`${i},${j}`);
    const park = !tower && far > 1.5 && rand() < 0.13;
    const home = far > 2.9;
    pads.push({ x, z, y: 0.15, w: BLOCK, h: 0.3, d: BLOCK, color: park ? "#6da35f" : home ? "#8fae78" : tower ? "#a9aca6" : "#b4b4ac" });
    if (park) { for (let n = 0; n < 16; n++) tree(x + (rand() - 0.5) * 17, z + (rand() - 0.5) * 17); continue; }
    for (const [sx, sz] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
      if (tower) { tree(x + sx * 8, z + sz * 8); continue; }  // open square around a tower
      const px = x + sx * 5, pz = z + sz * 5;
      if (home) {
        const w = 4.6 + rand() * 1.6, d = 4.6 + rand() * 1.6, h = 2.6 + rand() * 1.6;
        houses.push({ x: px, z: pz, y: 0.3 + h / 2, w, h, d, color: ["#e8dcc6", "#d9c3a5", "#e9e6df", "#cfd8d6", "#e2c9b4"][Math.floor(rand() * 5)] });
        roofs.push({ x: px, z: pz, y: 0.3 + h + 1.1, w: w * 0.8, h: 2.2, d: d * 0.8, turn: Math.PI / 4, color: ["#a5523f", "#8b4a3c", "#6d5a55", "#94604a"][Math.floor(rand() * 4)] });
        if (rand() < 0.7) tree(px + sx * 4, pz - sz * 3.8);
      } else {
        const h = (far < 1.6 ? 11 + rand() * 12 : 6 + rand() * 11);
        const w = 6.6 + rand() * 2.2, d = 6.6 + rand() * 2.2;
        const color = ["#c9d3d8", "#aebcc6", "#d8d2c6", "#93a7b5", "#c2b8aa"][Math.floor(rand() * 5)];
        blocks.push({ x: px, z: pz, y: 0.3 + h / 2, w, h, d, color });
        if (rand() < 0.5) blocks.push({ x: px, z: pz, y: 0.3 + h + 1.5, w: w * 0.55, h: 3, d: d * 0.55, color });
      }
    }
  }
  for (let i = -HALF - 1; i <= HALF; i++) for (let n = -EDGE + 3; n < EDGE; n += 7) {  // road markings
    const line = (i + 0.5) * PITCH;
    if (Math.abs(line) > EDGE - 2) continue;
    marks.push({ x: line, z: n, y: 0.03, w: 0.22, h: 0.04, d: 2.4, color: "#c9ced1" }, { x: n, z: line, y: 0.03, w: 2.4, h: 0.04, d: 0.22, color: "#c9ced1" });
  }
  const box = new THREE.BoxGeometry(1, 1, 1), plain = new THREE.MeshLambertMaterial();
  instanced(scene, box, plain, pads, false);
  instanced(scene, box, plain, marks, false);
  instanced(scene, box, windowMaterial(), blocks);
  instanced(scene, box, windowMaterial(), houses);
  instanced(scene, new THREE.ConeGeometry(1, 1, 4), plain, roofs);
  instanced(scene, new THREE.IcosahedronGeometry(1, 0), plain, trees);
  instanced(scene, box, plain, trunks);
}

// The control centre: database, AI models and the engineers' screen wall.
export function buildCampus(scene) {
  slab(scene, 190, 44, CAMPUS_Z, "#55636c");
  const lambert = (color, extra = {}) => new THREE.MeshLambertMaterial({ color, ...extra });
  const add = (geometry, material, x, y, z) => {
    const mesh = new THREE.Mesh(geometry, material);
    mesh.position.set(x, y, z); mesh.castShadow = mesh.receiveShadow = true;
    scene.add(mesh); return mesh;
  };
  const places = {
    database: new THREE.Vector3(-64, 0, CAMPUS_Z), ai: new THREE.Vector3(0, 0, CAMPUS_Z),
    engineer: new THREE.Vector3(64, 0, CAMPUS_Z),
  };
  for (const p of Object.values(places)) add(new THREE.CylinderGeometry(17, 18, 1, 48), lambert("#7d8d97"), p.x, 0.5, p.z);

  // Database: three drums
  for (let i = 0; i < 3; i++) {
    add(new THREE.CylinderGeometry(9, 9, 5, 40), lambert("#4aa3b8"), -64, 4 + i * 6.4, CAMPUS_Z);
    add(new THREE.CylinderGeometry(9.15, 9.15, 0.7, 40), lambert("#0d3b47", { emissive: "#7fe6ff", emissiveIntensity: 0.8 }), -64, 4 + i * 6.4, CAMPUS_Z);
  }
  // AI: a small neural network
  const nodes = [], net = [4, 6, 6, 5], points = [];
  const nodeMaterial = lambert("#ffd98a", { emissive: "#ffb638", emissiveIntensity: 0.55 });
  net.forEach((count, layer) => {
    for (let n = 0; n < count; n++) {
      const node = add(new THREE.SphereGeometry(1.15, 18, 14), nodeMaterial.clone(), (layer - 1.5) * 8.4, 13 + (n - (count - 1) / 2) * 3.8, CAMPUS_Z);
      node.userData.layer = layer; nodes.push(node);
    }
  });
  for (const a of nodes) for (const b of nodes) if (b.userData.layer === a.userData.layer + 1) points.push(a.position, b.position);
  scene.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(points),
    new THREE.LineBasicMaterial({ color: "#ffe2a6", transparent: true, opacity: 0.4 })));

  // Engineers in front of a screen wall that shows the real alerts
  const canvas = document.createElement("canvas"); canvas.width = 1024; canvas.height = 512;
  const texture = new THREE.CanvasTexture(canvas); texture.colorSpace = THREE.SRGBColorSpace; texture.anisotropy = 4;
  add(new THREE.BoxGeometry(31, 16.5, 1), lambert("#1d2a33"), 64, 11.5, CAMPUS_Z - 8);
  const screen = new THREE.Mesh(new THREE.PlaneGeometry(29.4, 14.7), new THREE.MeshBasicMaterial({ map: texture }));
  screen.position.set(64, 11.5, CAMPUS_Z - 7.4); scene.add(screen);
  for (const dx of [-8, 0, 8]) {
    add(new THREE.BoxGeometry(6, 0.4, 2.6), lambert("#c8a57a"), 64 + dx, 3.4, CAMPUS_Z + 2);
    add(new THREE.BoxGeometry(5, 2.4, 0.3), lambert("#c8a57a"), 64 + dx, 2.2, CAMPUS_Z + 1);
    add(new THREE.BoxGeometry(2.6, 1.6, 0.2), lambert("#0f2530", { emissive: "#4fb7e0", emissiveIntensity: 0.5 }), 64 + dx, 4.6, CAMPUS_Z + 1.4);
    add(new THREE.CapsuleGeometry(0.85, 1.7, 4, 12), lambert(["#2f6f9f", "#b5533c", "#3e8a68"][(dx + 8) / 8]), 64 + dx, 3.4, CAMPUS_Z + 5);
    add(new THREE.SphereGeometry(0.72, 16, 12), lambert("#d9a583"), 64 + dx, 5.9, CAMPUS_Z + 5);
  }
  return { places, nodes, canvas, texture };
}
