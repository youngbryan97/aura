//# side: a whole game seen from the side, of a figure going along land: running, rolling, riding, flying low. The program says what is in it; how it moves, feels, looks and is placed is this piece's
//  needs: scene, particles, ease, figures
//  The program's own functions, each a line: initial() { return side.begin(this.course()); }  update(s, e) { side.step(s, e, this); }  draw(s, g) { side.draw(s, g, this); }  score(s) { return s.score; }  over(s) { return side.over(s); }  hud(s) { return side.hud(s); }
//  course() returns what it is: { length (how far, in pixels), ground: {tilt (how far down for each across: 0 flat, 0.15 downhill), hills (how tall its rolls are), seed}, backdrop: "a painted backdrop's name, painted from the side" | {sky: "day|dawn|dusk|night|snow|desert", far: "#colour"} (hills far off, fading into the sky as they go), land: {top: "#grass", soil: "#earth"}, player: {picture, size, speed, most, gain, jump (how high, or 0 for none), brake, spin (true only for a ball: it turns over as it goes; anything else bobs as it walks)}, things: [{name, picture, size, every (pixels apart), at: "ground"|"air", worth (score for taking it), hurts (true where it harms), slows (0..1 of its speed left), lift (how high up "air" is, 0..1 of a jump)}], lives }
//  Each thing is placed where the player can reach it: on the land, or no higher than it can jump. Space or ArrowUp jumps (a little before landing, or just after leaving the land, still counts); ArrowLeft or ArrowDown brakes.
//  Where it happens the program's own collected(s, thing) and touched(s, thing) are called, if it has them: what else that does is the program's.
//  side.groundAt(s, x) -> how far down the land is there; side.angleAt(s, x) -> its slope; side.reach(s) -> how high the player can jump
const side = {
  G: 2200,
  _land: (c) => { const g = c.ground || {}, seed = g.seed || 1, tall = g.hills == null ? 50 : g.hills;
    return [0, 1, 2].map((i) => ({ a: tall * [0.6, 0.3, 0.12][i], f: [0.0021, 0.0053, 0.0117][i] * (0.8 + 0.4 * scene.chance(i, seed)), p: scene.chance(i + 9, seed) * 6.283 })); },
  groundAt: (s, x) => s.land.base + s.land.tilt * x + s.land.waves.reduce((n, w) => n + w.a * Math.sin(x * w.f + w.p), 0),
  angleAt: (s, x) => Math.atan(s.land.tilt + s.land.waves.reduce((n, w) => n + w.a * w.f * Math.cos(x * w.f + w.p), 0)),
  reach: (s) => s.player.jump || 0,
  mix: (a, b, t) => { const n = (c) => { const m = /^#?([0-9a-f]{6})$/i.exec(String(c).trim()); return m ? [0, 2, 4].map((i) => parseInt(m[1].slice(i, i + 2), 16)) : [128, 128, 128]; }, x = n(a), y = n(b);
    return "#" + x.map((v, i) => Math.round(v + (y[i] - v) * t).toString(16).padStart(2, "0")).join(""); },
  // What is far off: hills in layers, each further one nearer the colour of the sky, mist between, moving slower the further it is.
  far: (s, g, o) => { const kind = o.sky || "day", sky = (scene.kinds[kind] || scene.kinds.day)[2], near = o.far || scene.shade((s.course.land || {}).top || "#6dbb4a", -0.3);
    scene.sky(g, { kind, scroll: s.cam.x * 0.03 });
    g.screen((d) => { const x = d.ctx;
      for (let i = 0; i < 4; i++) { const colour = side.mix(sky, near, (i + 1) / 5), y0 = H * (0.42 + i * 0.075), tall = 70 - i * 9, k = 0.05 + i * 0.12, seed = 11 + i * 7;
        x.fillStyle = colour; x.beginPath(); x.moveTo(-4, H + 4);
        for (let a = -4; a <= W + 8; a += 8) { const u = (a + s.cam.x * k) / (260 - i * 35); x.lineTo(a, y0 - tall * (0.55 + 0.3 * Math.sin(u + seed) + 0.15 * Math.sin(u * 2.7 + seed * 3))); }
        x.lineTo(W + 8, H + 4); x.closePath(); x.fill();
        const mist = x.createLinearGradient(0, y0 - 10, 0, y0 + 70); mist.addColorStop(0, "rgba(255,255,255,0)"); mist.addColorStop(1, "rgba(255,255,255,0.10)"); x.fillStyle = mist; x.fillRect(0, y0 - 10, W, 80); } }); },
  begin: (c) => {
    const p = c.player || {}, seed = (c.ground && c.ground.seed) || 1;
    const s = { course: c, land: { base: H * 0.62, tilt: (c.ground && c.ground.tilt) || 0, waves: side._land(c) }, score: 0, lives: c.lives || 0, ended: null, t: 0, got: {},
      player: { x: 120, y: 0, vy: 0, speed: p.speed || 220, size: p.size || 56, jump: p.jump == null ? 140 : p.jump, grounded: true, coyote: 0, buffer: 0, squash: 1, turn: 0, spin: 0, hurt: 0 },
      things: [], sparks: [], texts: [], cam: { x: 120, y: 0, shake: 0 }, stop: 0 };
    s.player.y = side.groundAt(s, s.player.x);
    s.cam.y = s.player.y;
    let id = 0;
    (c.things || []).forEach((k, kind) => {
      const every = Math.max(60, k.every || 300), size = k.size || 32;
      for (let x = 520 + every * scene.chance(kind, seed); x < (c.length || 4000) - 160; x += every * (0.75 + 0.5 * scene.chance(id + 31 * kind, seed))) {
        if (s.things.some((o) => Math.abs(o.x - x) < (o.size + size) * 0.75)) continue;
        const air = k.at === "air" && s.player.jump > 0, up = air ? s.player.jump * (k.lift || 0.5) + s.player.size * 0.5 : size * 0.48;
        s.things.push({ id: id++, name: k.name, x, y: side.groundAt(s, x) - up, size, air, gone: false });
      }
    });
    return s;
  },
  kind: (s, name) => (s.course.things || []).find((k) => k.name === name) || {},
  step: (s, e, program) => {
    const p = s.player, c = s.course, pc = c.player || {};
    if (e.type === "key" && e.down && (e.key === "Space" || e.key === "ArrowUp")) p.buffer = 0.13;
    if (e.type !== "tick" || s.ended) return;
    let dt = e.dt;
    if (s.stop > 0) { s.stop -= dt; dt *= 0.08; }
    s.t += dt;
    const held = e.held || {}, braking = (pc.brake !== false) && (held.ArrowLeft || held.ArrowDown);
    const slope = side.angleAt(s, p.x);
    p.speed += ((pc.gain == null ? 8 : pc.gain) + 420 * Math.sin(slope) * (p.grounded ? 1 : 0)) * dt;
    if (braking) p.speed -= 520 * dt;
    p.speed = Math.max(pc.least || 80, Math.min(pc.most || 520, p.speed));
    p.x += p.speed * dt;
    p.buffer = Math.max(0, p.buffer - dt);
    p.coyote = p.grounded ? 0.1 : Math.max(0, p.coyote - dt);
    if (p.buffer > 0 && p.jump > 0 && (p.grounded || p.coyote > 0)) {
      p.vy = -Math.sqrt(2 * side.G * p.jump); p.grounded = false; p.coyote = 0; p.buffer = 0; p.squash = 1.3; play("blip");
    }
    const floor = side.groundAt(s, p.x);
    if (!p.grounded) {
      p.vy += side.G * dt; p.y += p.vy * dt;
      if (p.y >= floor) { p.y = floor; p.grounded = true; p.squash = Math.min(p.squash, 0.72); p.vy = 0; particles.burst(s.sparks, p.x, floor, { n: 7, speed: 90, life: 0.35, color: (c.land && c.land.soil) || "#7a5a3f", size: 3, angle: -Math.PI / 2, spread: 2.2, gravity: 400 }); play("step"); }
    } else { p.y = floor; p.vy = 0; }
    p.turn += ((p.grounded ? slope : Math.max(-0.5, Math.min(0.5, p.vy / 1400))) - p.turn) * Math.min(1, 10 * dt);
    if (pc.spin) p.spin += (p.speed * dt) / (p.size * 0.5);
    p.squash += (1 - p.squash) * Math.min(1, 9 * dt);
    p.hurt = Math.max(0, p.hurt - dt);
    const r = p.size * 0.36, px = p.x, py = p.y - p.size * 0.5;
    for (const o of s.things) {
      if (o.gone || Math.abs(o.x - px) > o.size + p.size) continue;
      if (Math.hypot(o.x - px, o.y - py) > r + o.size * 0.36) continue;
      const k = side.kind(s, o.name);
      o.gone = true;
      if (k.hurts) {
        if (s.lives) s.lives -= 1;
        p.speed *= k.slows == null ? 0.5 : k.slows; p.hurt = 0.6; s.cam.shake = 9; s.stop = 0.09; play("hit");
        particles.burst(s.sparks, o.x, o.y, { n: 14, speed: 160, life: 0.5, color: "#bfe6ff", size: 3, gravity: 500 });
        if (program && program.touched) program.touched(s, o);
        if (c.lives && s.lives <= 0) { s.ended = { won: false, say: `${o.name} at ${Math.round((100 * p.x) / (c.length || 4000))}%` }; play("lose"); }
      } else {
        s.score += k.worth || 0; s.got[o.name] = (s.got[o.name] || 0) + 1; play("pick");
        particles.burst(s.sparks, o.x, o.y, { n: 12, speed: 130, life: 0.45, color: "#ffe08a", size: 3, gravity: 200 });
        if (k.worth) s.texts.push({ x: o.x, y: o.y - o.size * 0.4, words: `+${k.worth}`, life: 0.8 });
        if (program && program.collected) program.collected(s, o);
      }
    }
    s.sparks = particles.step(s.sparks, dt);
    s.texts = s.texts.filter((t) => (t.life -= dt) > 0);
    const aheadX = p.x + W * 0.17 + Math.min(120, p.speed * 0.15), k = 1 - Math.exp(-5 * dt);
    s.cam.x += (aheadX - s.cam.x) * k; s.cam.y += (p.y - H * 0.08 - s.cam.y) * (1 - Math.exp(-3 * dt));
    s.cam.shake = Math.max(0, s.cam.shake - 40 * dt);
    if (!s.ended && p.x >= (c.length || 4000)) { s.ended = { won: true, say: `${s.score} scored` }; play("win"); }
  },
  over: (s) => s.ended,
  hud: (s) => [{ label: "Score", value: s.score }, ...(s.course.things || []).filter((k) => !k.hurts && k.worth).map((k) => ({ label: k.name, value: s.got[k.name] || 0 })),
    ...(s.course.lives ? [{ label: "Lives", value: s.lives }] : []), { label: "Distance", value: `${Math.min(100, Math.round((100 * s.player.x) / (s.course.length || 4000)))}%` }],
  draw: (s, g) => {
    const c = s.course, p = s.player, land = c.land || {}, top = land.top || "#6dbb4a", soil = land.soil || "#7a5a3f", left = s.cam.x - W / 2 - 40, right = s.cam.x + W / 2 + 40;
    if (typeof c.backdrop === "string") {
      // A painting is far off: it moves slowly, and fades into the land rather than meeting it at a line.
      g.backdrop(c.backdrop, { scroll: s.cam.x * 0.06 });
      g.screen((d) => { const f = d.ctx.createLinearGradient(0, H * 0.45, 0, H); f.addColorStop(0, "rgba(255,255,255,0)"); f.addColorStop(1, "rgba(255,255,255,0.22)"); d.ctx.fillStyle = f; d.ctx.fillRect(0, H * 0.45, W, H * 0.55); });
    } else side.far(s, g, c.backdrop || {});
    const sx = s.cam.shake ? Math.sin(s.t * 91) * s.cam.shake : 0, sy = s.cam.shake ? Math.cos(s.t * 77) * s.cam.shake : 0;
    g.ctx.save(); g.ctx.translate(W / 2 - s.cam.x + sx, H / 2 - s.cam.y + sy);
    const edge = []; for (let x = left; x <= right; x += 10) edge.push([x, side.groundAt(s, x)]);
    const deep = Math.max(...edge.map((e) => e[1])) + H;
    const f = g.ctx.createLinearGradient(0, s.cam.y - H * 0.2, 0, s.cam.y + H * 0.6); f.addColorStop(0, scene.shade(soil, 0.08)); f.addColorStop(1, scene.shade(soil, -0.45));
    g.ctx.fillStyle = f; g.ctx.beginPath(); g.ctx.moveTo(left, deep); edge.forEach(([x, y]) => g.ctx.lineTo(x, y)); g.ctx.lineTo(right, deep); g.ctx.closePath(); g.ctx.fill();
    g.ctx.lineJoin = "round"; g.ctx.lineCap = "round";
    [[18, scene.shade(top, -0.22)], [12, top], [3, scene.shade(top, 0.28)]].forEach(([wide, colour], i) => { g.ctx.strokeStyle = colour; g.ctx.lineWidth = wide; g.ctx.beginPath(); edge.forEach(([x, y], j) => (j ? g.ctx.lineTo(x, y + (i === 2 ? -4 : 3)) : g.ctx.moveTo(x, y + (i === 2 ? -4 : 3)))); g.ctx.stroke(); });
    for (let x = Math.floor(left / 23) * 23; x <= right; x += 23) { const r = scene.chance(Math.round(x / 23), 3), y = side.groundAt(s, x);
      if (r > 0.55) { g.line(x, y, x - 3, y - 6 - 5 * r, scene.shade(top, 0.15), 2); g.line(x + 3, y, x + 5, y - 5 - 4 * r, scene.shade(top, 0.05), 2); }
      if (r > 0.93) g.circle(x + 6, y - 3, 2.4, ["#fff3a6", "#ffc2d6", "#ffffff"][Math.floor(r * 100) % 3]);
      if (r < 0.06) g.ellipse(x, y + 14, 6, 3.5, scene.shade(soil, -0.25)); }
    for (const o of s.things) {
      if (o.gone || o.x < left - o.size || o.x > right + o.size) continue;
      const k = side.kind(s, o.name), floor = side.groundAt(s, o.x), bob = k.hurts ? 0 : Math.sin(s.t * 3 + o.id) * 3;
      g.ellipse(o.x, floor + 2, o.size * (o.air ? 0.22 : 0.4), o.size * 0.08, "#000", { alpha: o.air ? 0.12 : 0.2 });
      g.picture(k.picture || o.name, o.x, o.y + bob, { size: o.size });
    }
    const floor = side.groundAt(s, p.x), high = Math.max(0, floor - p.y);
    g.ellipse(p.x, floor + 2, p.size * 0.38 * Math.max(0.4, 1 - high / 300), p.size * 0.07, "#000", { alpha: 0.22 * Math.max(0.3, 1 - high / 300) });
    const step = c.player && c.player.spin ? 0 : (p.grounded ? Math.abs(Math.sin(p.x / 22)) * Math.min(5, p.speed / 60) : 0);
    g.at(p.x, p.y - step, p.turn, (d) => { d.ctx.scale(1 / Math.sqrt(p.squash), p.squash); d.picture((c.player && c.player.picture) || "player", 0, -p.size / 2, { size: p.size, turn: c.player && c.player.spin ? p.spin % (2 * Math.PI) : 0, alpha: p.hurt > 0 && Math.floor(p.hurt * 20) % 2 ? 0.45 : 1 }); });
    particles.draw(s.sparks, g);
    for (const t of s.texts) g.text(t.words, t.x, t.y - (0.8 - t.life) * 60, { size: 20, weight: 800, color: "#fff7cf", align: "center", alpha: Math.min(1, t.life * 2.5), glow: 6, glowColor: "#000" });
    g.ctx.restore();
    if (p.hurt > 0.45) g.screen((d) => d.rect(0, 0, W, H, "#ff4040", { alpha: (p.hurt - 0.45) * 1.2 }));
  },
};
//? (() => { const s = side.begin({ length: 3000, ground: { tilt: 0.1, hills: 40, seed: 2 } }); return Math.abs(side.groundAt(s, 500) - side.groundAt(s, 501)) < 2 && side.groundAt(s, 2000) > side.groundAt(s, 0); })()
//? (() => { const s = side.begin({ length: 5000, player: { jump: 140, size: 50 }, things: [{ name: "apple", every: 200, at: "air", worth: 10 }, { name: "rock", every: 500, at: "ground", hurts: true }] }); return s.things.length > 20 && s.things.every((o) => side.groundAt(s, o.x) - o.y <= 140 + 50 && o.y < side.groundAt(s, o.x)); })()
//? (() => { const s = side.begin({ length: 2000 }); for (let i = 0; i < 600; i++) side.step(s, { type: "tick", dt: 1 / 60, held: {} }); return s.player.x > 500 && Math.abs(s.player.y - side.groundAt(s, s.player.x)) < 1e-6 && s.player.grounded; })()
//? (() => { const s = side.begin({ length: 2000, player: { jump: 120 } }); side.step(s, { type: "key", key: "Space", down: true }); side.step(s, { type: "tick", dt: 1 / 60, held: {} }); for (let i = 0; i < 10; i++) side.step(s, { type: "tick", dt: 1 / 60, held: {} }); return !s.player.grounded && s.player.y < side.groundAt(s, s.player.x) - 40; })()
//? (() => { const s = side.begin({ length: 3000, things: [{ name: "apple", every: 150, at: "ground", worth: 5 }] }); let got = 0; const p = { collected: () => got++ }; for (let i = 0; i < 900; i++) side.step(s, { type: "tick", dt: 1 / 60, held: {} }, p); return s.score > 0 && got === s.got.apple && s.score === 5 * got; })()
//? (() => { const s = side.begin({ length: 900 }); for (let i = 0; i < 900 && !s.ended; i++) side.step(s, { type: "tick", dt: 1 / 60, held: {} }); return s.ended && s.ended.won === true; })()
//? (() => { const s = side.begin({ length: 3000, lives: 1, things: [{ name: "puddle", every: 120, at: "ground", hurts: true }] }); for (let i = 0; i < 900 && !s.ended; i++) side.step(s, { type: "tick", dt: 1 / 60, held: {} }); return s.ended && s.ended.won === false && s.lives === 0; })()
//? painted((g) => side.draw(side.begin({ length: 2000, backdrop: { sky: "dusk" } }), g)).bare === 0
//? painted((g) => side.draw(side.begin({ length: 2000, backdrop: { sky: "day" } }), g)).colours > 30
//? side.mix("#000000", "#ffffff", 0.5) === "#808080"
