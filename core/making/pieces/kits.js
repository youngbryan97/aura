//# side: a whole game seen from the side, of a figure going along land: running, rolling, riding, flying low. The program says what is in it; how it moves, feels, looks and is placed is this piece's
//  needs: scene, particles, ease, figures
//  The program's own functions, each a line: initial() { return side.begin(this.course()); }  update(s, e) { side.step(s, e, this); }  draw(s, g) { side.draw(s, g, this); }  score(s) { return s.score; }  over(s) { return side.over(s); }  hud(s) { return side.hud(s); }
//  course() returns what it is: { length (how far, in pixels), ground: {tilt (how far down for each across: 0 flat, 0.15 downhill), hills (how tall its rolls are), seed}, backdrop: "a painted backdrop's name, painted from the side" | {sky: "day|dawn|dusk|night|snow|desert", far: "#colour"} (hills far off, fading into the sky as they go), land: {top: "#grass", soil: "#earth"}, player: {picture, size, speed, most, gain, jump (how high, or 0 for none), brake, spin (true only for a ball: it turns over as it goes; anything else bobs as it walks)}, things: [{name, picture, size, every (pixels apart), at: "ground"|"air", worth (score for taking it), hurts (true where it harms), slows (0..1 of its speed left), lift (how high up "air" is, 0..1 of a jump)}], lives }
//  Each thing is placed where the player can reach it: on the land, or no higher than it can jump; what harms is no wider than a jump clears at the speed it comes, and what is to be had is laid along the arc of a jump over it. Space or ArrowUp jumps (a little before landing, or just after leaving the land, still counts); ArrowLeft or ArrowDown brakes.
//  It runs as it goes (a stride that bobs, leans and puffs dust as it lands each foot), what harms is drawn dark at its rim to stand out from anything behind it, what is to be had glows and glints, each taking chimes higher as a streak runs, and every fifth in a row adds to what each is worth.
//  A thing may also have moves (pixels a second it rolls toward the player), and backdrop.scenery "forest" stands trees between the far hills and the land.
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
    const s = { course: c, land: { base: H * 0.62, tilt: (c.ground && c.ground.tilt) || 0, waves: side._land(c) }, score: 0, lives: c.lives || 0, ended: null, t: 0, got: {}, streak: 0,
      player: { x: 120, y: 0, vy: 0, speed: p.speed || 220, size: p.size || 56, jump: p.jump == null ? 140 : p.jump, grounded: true, coyote: 0, buffer: 0, squash: 1, turn: 0, spin: 0, hurt: 0, stride: 0 },
      things: [], sparks: [], texts: [], cam: { x: 120, y: 0, shake: 0 }, stop: 0 };
    // How far one jump carries at the least speed it goes: what harms is no wider than most of that, so every one can be cleared.
    const carries = s.player.jump > 0 ? (p.speed || 220) * 2 * Math.sqrt((2 * s.player.jump) / side.G) : 0;
    s.player.y = side.groundAt(s, s.player.x);
    s.cam.y = s.player.y;
    let id = 0;
    (c.things || []).forEach((k, kind) => {
      const every = Math.max(60, k.every || 300), size = k.hurts && carries ? Math.min(k.size || 32, Math.max(16, carries * 0.55)) : k.size || 32;
      for (let x = 520 + every * scene.chance(kind, seed); x < (c.length || 4000) - 160; x += every * (0.75 + 0.5 * scene.chance(id + 31 * kind, seed))) {
        if (s.things.some((o) => Math.abs(o.x - x) < (o.size + size) * 0.75)) continue;
        const air = k.at === "air" && s.player.jump > 0, up = air ? s.player.jump * (k.lift || 0.5) + s.player.size * 0.5 : size * 0.48;
        s.things.push({ id: id++, name: k.name, x, y: side.groundAt(s, x) - up, size, air, gone: false, spin: 0 });
      }
    });
    // What is to be had laid along the arc of a jump over each thing that harms: the jump is worth making, and each is where it passes.
    const coin = (c.things || []).find((k) => !k.hurts && k.worth);
    if (coin && carries) for (const o of s.things.filter((t) => side.kind(s, t.name).hurts)) {
      for (const j of [-1, 0, 1]) { const dx = j * carries * 0.3, x = o.x + dx, high = s.player.jump * 0.85 * (1 - (dx / (carries / 2)) ** 2), size = coin.size || 32;
        if (s.things.some((t) => !side.kind(s, t.name).hurts && Math.abs(t.x - x) < (t.size + size) * 0.6)) continue;
        s.things.push({ id: id++, name: coin.name, x, y: side.groundAt(s, x) - s.player.size * 0.5 - high, size, air: true, gone: false, spin: 0 }); }
    }
    s.things.sort((a, b) => a.x - b.x);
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
      p.vy = -Math.sqrt(2 * side.G * p.jump); p.grounded = false; p.coyote = 0; p.buffer = 0; p.squash = 1.3; play("jump");
    }
    const floor = side.groundAt(s, p.x);
    if (!p.grounded) {
      p.vy += side.G * dt; p.y += p.vy * dt;
      if (p.y >= floor) { p.y = floor; p.grounded = true; p.squash = Math.min(p.squash, 0.72); p.vy = 0; particles.burst(s.sparks, p.x, floor, { n: 7, speed: 90, life: 0.35, color: (c.land && c.land.soil) || "#7a5a3f", size: 3, angle: -Math.PI / 2, spread: 2.2, gravity: 400 }); play("step"); }
    } else { p.y = floor; p.vy = 0; }
    p.turn += ((p.grounded ? slope : Math.max(-0.5, Math.min(0.5, p.vy / 1400))) - p.turn) * Math.min(1, 10 * dt);
    if (pc.spin) p.spin += (p.speed * dt) / (p.size * 0.5);
    // A stride: each foot that lands puffs a little dust and gives a little.
    const was = Math.floor(p.stride / Math.PI); p.stride += (p.speed * dt) / (p.size * 0.42);
    if (p.grounded && !pc.spin && Math.floor(p.stride / Math.PI) !== was) { p.squash = Math.min(p.squash, 0.94); particles.burst(s.sparks, p.x - p.size * 0.2, floor, { n: 2, speed: 40, life: 0.3, color: scene.shade((c.land && c.land.soil) || "#7a5a3f", 0.25), size: 2.5, angle: Math.PI, spread: 1.2, gravity: -20 }); }
    for (const o of s.things) { const k = side.kind(s, o.name); if (!o.gone && k.moves && o.x - p.x < W * 1.2 && o.x > p.x - W * 0.5) { o.x -= k.moves * dt; o.y = side.groundAt(s, o.x) - o.size * 0.48; o.spin -= (k.moves * dt) / (o.size * 0.5); } }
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
        p.speed *= k.slows == null ? 0.5 : k.slows; p.hurt = 0.6; s.cam.shake = 9; s.stop = 0.09; s.streak = 0; play("hit");
        particles.burst(s.sparks, o.x, o.y, { n: 14, speed: 160, life: 0.5, color: "#bfe6ff", size: 3, gravity: 500 });
        if (program && program.touched) program.touched(s, o);
        if (c.lives && s.lives <= 0) { s.ended = { won: false, say: `${o.name} at ${Math.round((100 * p.x) / (c.length || 4000))}%` }; play("lose"); }
      } else {
        s.streak += 1; const times = side.times(s), worth = (k.worth || 0) * times;
        s.score += worth; s.got[o.name] = (s.got[o.name] || 0) + 1; play("chime", 1 + 0.05 * Math.min(s.streak, 12));
        particles.burst(s.sparks, o.x, o.y, { n: 12, speed: 130, life: 0.45, color: "#ffe08a", size: 3, gravity: 200 });
        if (worth) s.texts.push({ x: o.x, y: o.y - o.size * 0.4, words: `+${worth}${times > 1 ? `  ×${times}` : ""}`, life: 0.8 });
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
  // What each thing taken is worth, times: one more for every fifth in a row, to four.
  times: (s) => 1 + Math.min(3, Math.floor((s.streak || 0) / 5)),
  over: (s) => s.ended,
  hud: (s) => [{ label: "Score", value: s.score }, ...(s.course.things || []).filter((k) => !k.hurts && k.worth).map((k) => ({ label: k.name, value: s.got[k.name] || 0 })),
    ...(s.course.lives ? [{ label: "Lives", value: s.lives }] : []), ...(side.times(s) > 1 ? [{ label: "Streak", value: `×${side.times(s)}` }] : []), { label: "Distance", value: `${Math.min(100, Math.round((100 * s.player.x) / (s.course.length || 4000)))}%` }],
  draw: (s, g) => {
    const c = s.course, p = s.player, land = c.land || {}, top = land.top || "#6dbb4a", soil = land.soil || "#7a5a3f", left = s.cam.x - W / 2 - 40, right = s.cam.x + W / 2 + 40;
    if (typeof c.backdrop === "string") {
      // A painting is far off: it moves slowly, and fades into the land rather than meeting it at a line.
      g.backdrop(c.backdrop, { scroll: s.cam.x * 0.06 });
      g.screen((d) => { const f = d.ctx.createLinearGradient(0, H * 0.45, 0, H); f.addColorStop(0, "rgba(255,255,255,0)"); f.addColorStop(1, "rgba(255,255,255,0.22)"); d.ctx.fillStyle = f; d.ctx.fillRect(0, H * 0.45, W, H * 0.55); });
    } else side.far(s, g, c.backdrop || {});
    if (c.backdrop && c.backdrop.scenery === "forest") scene.trees(g, { y: H * 0.7, size: 120, color: side.mix(scene.shade(top, -0.45), "#3a4a3a", 0.3), seed: 5, scroll: s.cam.x * 0.55 });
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
      // What harms is dark at its rim, to stand out from whatever is behind it; what is to be had glows, and now and then glints.
      g.ctx.save(); g.ctx.shadowColor = k.hurts ? "rgba(30,12,0,0.85)" : "rgba(255,236,160,0.95)"; g.ctx.shadowBlur = k.hurts ? 10 : 16;
      g.picture(k.picture || o.name, o.x, o.y + bob, { size: o.size, turn: o.spin || 0, otherwise: k.hurts ? "rock" : "gem" }); g.ctx.restore();
      const glint = (s.t * 0.6 + o.id * 0.37) % 1;
      if (!k.hurts && glint < 0.14) { const r = o.size * 0.28 * Math.sin((glint / 0.14) * Math.PI), gx = o.x + o.size * 0.22, gy = o.y + bob - o.size * 0.22;
        g.line(gx - r, gy, gx + r, gy, "#ffffff", 2, { alpha: 0.9 }); g.line(gx, gy - r, gx, gy + r, "#ffffff", 2, { alpha: 0.9 }); }
    }
    const floor = side.groundAt(s, p.x), high = Math.max(0, floor - p.y);
    g.ellipse(p.x, floor + 2, p.size * 0.38 * Math.max(0.4, 1 - high / 300), p.size * 0.07, "#000", { alpha: 0.22 * Math.max(0.3, 1 - high / 300) });
    // It runs: up on each stride, leaning into its speed; a figure drawn with its parts moves them with the stride.
    const runs = !(c.player && c.player.spin) && p.grounded, rise = runs ? Math.abs(Math.sin(p.stride)) * p.size * 0.07 : 0, lean = runs ? Math.min(0.22, p.speed / 2600) : 0;
    g.at(p.x, p.y - rise, p.turn + lean, (d) => { d.ctx.scale(1 / Math.sqrt(p.squash), p.squash); d.picture((c.player && c.player.picture) || "player", 0, -p.size / 2, { size: p.size, t: p.stride / (2 * Math.PI), turn: c.player && c.player.spin ? p.spin % (2 * Math.PI) : 0, alpha: p.hurt > 0 && Math.floor(p.hurt * 20) % 2 ? 0.45 : 1, otherwise: c.player && c.player.spin ? "ball" : "walker" }); });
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
//? (() => { const s = side.begin({ length: 3000, things: [{ name: "apple", every: 150, at: "ground", worth: 5 }] }); let got = 0; const p = { collected: () => got++ }; for (let i = 0; i < 900; i++) side.step(s, { type: "tick", dt: 1 / 60, held: {} }, p); return got > 5 && got === s.got.apple && s.score > 5 * got; })()
//? (() => { const s = side.begin({ length: 6000, player: { speed: 200, jump: 140, size: 50 }, things: [{ name: "acorn", every: 400, at: "ground", worth: 10 }, { name: "log", size: 300, every: 700, hurts: true }] }); const carries = 200 * 2 * Math.sqrt(2 * 140 / side.G), logs = s.things.filter((o) => o.name === "log"); return logs.length > 3 && logs.every((o) => o.size <= carries * 0.55 + 1e-9) && logs.every((o) => s.things.some((a) => a.name === "acorn" && Math.abs(a.x - o.x) < 1 && side.groundAt(s, a.x) - a.y > 140 * 0.85)); })()
//? (() => { const s = side.begin({ length: 3000, things: [{ name: "log", every: 400, hurts: true, moves: 120 }] }); const x0 = s.things[0].x; for (let i = 0; i < 60; i++) side.step(s, { type: "tick", dt: 1 / 60, held: {} }); return s.things[0].x < x0 && Math.abs(s.things[0].y - (side.groundAt(s, s.things[0].x) - s.things[0].size * 0.48)) < 1e-6; })()
//? (() => { const s = side.begin({ length: 900 }); for (let i = 0; i < 900 && !s.ended; i++) side.step(s, { type: "tick", dt: 1 / 60, held: {} }); return s.ended && s.ended.won === true; })()
//? (() => { const s = side.begin({ length: 3000, lives: 1, things: [{ name: "puddle", every: 120, at: "ground", hurts: true }] }); for (let i = 0; i < 900 && !s.ended; i++) side.step(s, { type: "tick", dt: 1 / 60, held: {} }); return s.ended && s.ended.won === false && s.lives === 0; })()
//? painted((g) => side.draw(side.begin({ length: 2000, backdrop: { sky: "dusk" } }), g)).bare === 0
//? painted((g) => side.draw(side.begin({ length: 2000, backdrop: { sky: "day" } }), g)).colours > 30
//? side.mix("#000000", "#ffffff", 0.5) === "#808080"

//# above: a whole game seen from above, of a figure moving about a space: walking a garden, steering a boat, flying a ship among stars. The program says what is in it; how it moves, feels, looks and is placed is this piece's
//  needs: scene, particles, ease, figures, light, grid, path, angles
//  The program's own functions, each a line: initial() { return above.begin(this.course()); }  update(s, e) { above.step(s, e, this); }  draw(s, g) { above.draw(s, g, this); }  score(s) { return s.score; }  over(s) { return above.over(s); }  hud(s) { return above.hud(s); }
//  course() returns what it is: { size: {w, h} (the world, larger than the view, which follows the player), floor: "grass|stone|wood|sand|snow|metal|tiles|water|dirt|space", scenery: {kind: "tree|bush|rock|flower|crate|barrel", many: 0..0.3 of the land it stands on}, player: {picture, size, speed, steer (true where it turns and goes forward, as a boat or a ship does; else it walks any way it is pressed)}, things: [{name, picture, size, count (how many there are at once), worth, hurts, moves: "stays|wanders|chases|flees", speed, back (another comes where one is taken)}], lives, time (seconds it lasts; 0 where it does not), goal (the score that wins it; 0 for none) }
//  Everything is placed where the player can reach it, by the ways between what stands in the land; what chases goes round what stands in its way, and is slower than the player, so it can always be outrun. Arrow keys or WASD move it (with steer, left and right turn it and up goes); a finger or the pointer held down leads it.
//  It walks as it goes (a step that bobs and faces the way it goes), what harms is dark at its rim and says "!" as it sets after the player, what is to be had glows and glints, each taking chimes higher as a streak runs, and every fifth in a row adds to what each is worth. Where nothing is to be had in view, an arrow at the edge points to the nearest.
//  Where it happens the program's own collected(s, thing) and touched(s, thing) are called, if it has them: what else that does is the program's.
//  above.cellAt(s, x, y) -> {x, y} of the map; above.open(s, x, y) -> whether one can stand there; above.reach(s, x, y) -> whether it can be walked to from where the player began
const above = {
  // The world as squares, each as wide as the player is tall and no less than 64: what stands in one is narrow enough at its foot
  // that the player passes between two that have one free square between them.
  cell: (c) => Math.max(64, Math.ceil(((c.player || {}).size || 52) * 1.1)),
  cellAt: (s, x, y) => ({ x: Math.floor(x / s.cell), y: Math.floor(y / s.cell) }),
  open: (s, x, y) => { const k = above.cellAt(s, x, y); return grid.get(s.map, k.x, k.y, 1) === 0; },
  reach: (s, x, y) => { const k = above.cellAt(s, x, y); return grid.get(s.from, k.x, k.y, above.FAR) < above.FAR; },
  // How far a square is that cannot be reached at all: a number, as everything in a state is.
  FAR: 1e9,
  // The ways round what stands, as squares counted from one: what cannot be reached is FAR.
  ways: (s, from) => path.map(s.map, from, (v) => (v ? Infinity : 1)).map((row) => row.map((d) => (Number.isFinite(d) ? d : above.FAR))),
  kind: (s, name) => (s.course.things || []).find((k) => k.name === name) || {},
  // A place that can be walked to, away from where the player is: chosen by chance among the squares that can be reached.
  place: (s, away, salt) => {
    const free = []; grid.each(s.from, (d, x, y) => { if (d < above.FAR && grid.get(s.map, x, y) === 0) free.push({ x, y }); });
    const p = s.player, far = free.filter((k) => Math.hypot((k.x + 0.5) * s.cell - p.x, (k.y + 0.5) * s.cell - p.y) >= away && !s.things.some((o) => !o.gone && above.cellAt(s, o.x, o.y).x === k.x && above.cellAt(s, o.x, o.y).y === k.y));
    const from = far.length ? far : free, k = from[Math.floor(scene.chance(salt, s.seed) * from.length) % from.length];
    return { x: (k.x + 0.5) * s.cell, y: (k.y + 0.5) * s.cell };
  },
  begin: (c) => {
    const size = c.size || {}, w = Math.max(W, size.w || 2400), h = Math.max(H, size.h || 1600), seed = c.seed || 1, cell = above.cell(c), pc = c.player || {};
    const cols = Math.ceil(w / cell), rows = Math.ceil(h / cell), start = { x: Math.floor(cols / 2), y: Math.floor(rows / 2) };
    const many = Math.max(0, Math.min(0.3, (c.scenery && c.scenery.many) || 0)), kind = (c.scenery && c.scenery.kind) || "";
    // What stands in the land, by chance, never on the edge, nor within two squares of where the player begins.
    const map = grid.make(cols, rows, (x, y) => (kind && x > 0 && y > 0 && x < cols - 1 && y < rows - 1 && Math.hypot(x - start.x, y - start.y) > 2.5 && scene.chance(x * 7919 + y, seed) < many ? 1 : 0));
    const s = { course: c, seed, cell, map, w, h, score: 0, lives: c.lives || 0, ended: null, t: 0, left: c.time || 0, got: {}, streak: 0, gotAll: 0,
      player: { x: (start.x + 0.5) * cell, y: (start.y + 0.5) * cell, vx: 0, vy: 0, size: pc.size || 52, speed: pc.speed || 260, face: 1, turn: -Math.PI / 2, stride: 0, squash: 1, hurt: 0, safe: 0 },
      things: [], sparks: [], texts: [], cam: { x: 0, y: 0, shake: 0 }, stop: 0, chase: [], chaseAt: 0, ids: 0 };
    s.from = above.ways(s, start);
    s.stands = []; grid.each(map, (v, x, y) => { if (v) s.stands.push({ x: (x + 0.5) * cell + (scene.chance(x + 3 * y, seed + 1) - 0.5) * cell * 0.3, y: (y + 0.5) * cell + (scene.chance(x * 5 + y, seed + 2) - 0.5) * cell * 0.3, r: cell * 0.3, size: cell * (0.95 + 0.35 * scene.chance(x + y * 13, seed)) }); });
    s.cam.x = Math.max(W / 2, Math.min(w - W / 2, s.player.x)); s.cam.y = Math.max(H / 2, Math.min(h - H / 2, s.player.y));
    // What harms begins out of view, so that the first seconds are the player's to look about; what is to be had begins anywhere.
    (c.things || []).forEach((k, kind) => { for (let i = 0; i < Math.max(1, k.count || 6); i++) above.add(s, k, k.hurts ? Math.hypot(W, H) * 0.5 : 2 * cell, kind * 101 + i, 0); });
    return s;
  },
  add: (s, k, away, salt, grow) => {
    const at = above.place(s, away, salt + s.ids * 17);
    const o = { id: s.ids++, name: k.name, x: at.x, y: at.y, vx: 0, vy: 0, size: k.size || 32, gone: false, grow, aim: null, after: false, alert: 0, face: 1, stride: 0 };
    // What chases is slower than the player by enough that it can be outrun round what stands in the way, and quick enough
    // that it has to be.
    o.speed = Math.min(k.speed || (k.moves === "chases" ? 150 : 90), (s.player.speed || 260) * 0.7); o.rest = 0;
    s.things.push(o); return o;
  },
  step: (s, e, program) => {
    const c = s.course, p = s.player, pc = c.player || {};
    if (e.type !== "tick" || s.ended) return;
    let dt = e.dt;
    if (s.stop > 0) { s.stop -= dt; dt *= 0.08; }
    s.t += dt;
    const held = e.held || {}, up = held.ArrowUp || held.KeyW, down = held.ArrowDown || held.KeyS, left = held.ArrowLeft || held.KeyA, right = held.ArrowRight || held.KeyD;
    let ax = (right ? 1 : 0) - (left ? 1 : 0), ay = (down ? 1 : 0) - (up ? 1 : 0);
    const pointer = e.pointer || {};
    if (pointer.down && Number.isFinite(pointer.x)) { const wx = s.cam.x - W / 2 + pointer.x - p.x, wy = s.cam.y - H / 2 + pointer.y - p.y, d = Math.hypot(wx, wy); if (d > p.size * 0.4) { ax = wx / d; ay = wy / d; } }
    if (pc.steer) {
      // A boat or a ship: left and right turn it, up drives it on, and it drifts as it slows.
      p.turn += ((right ? 1 : 0) - (left ? 1 : 0)) * 3.1 * dt;
      if (pointer.down && (ax || ay)) p.turn = angles.toward(p.turn, Math.atan2(ay, ax), 4 * dt);
      const go = up || (pointer.down && (ax || ay)) ? 1 : down ? -0.4 : 0;
      p.vx += Math.cos(p.turn) * go * p.speed * 2.2 * dt; p.vy += Math.sin(p.turn) * go * p.speed * 2.2 * dt;
      const drag = Math.exp(-1.6 * dt); p.vx *= drag; p.vy *= drag;
    } else {
      // On foot: it goes the way it is pressed at once, and stops soon after it is let go.
      const n = Math.hypot(ax, ay) || 1, k = 1 - Math.exp(-14 * dt);
      p.vx += ((ax / n) * p.speed - p.vx) * k; p.vy += ((ay / n) * p.speed - p.vy) * k;
    }
    const v = Math.hypot(p.vx, p.vy); if (v > p.speed) { p.vx *= p.speed / v; p.vy *= p.speed / v; }
    above.move(s, p, p.vx * dt, p.vy * dt, p.size * 0.32);
    if (Math.abs(p.vx) > 8) p.face = p.vx > 0 ? 1 : -1;
    const was = Math.floor(p.stride / Math.PI); p.stride += (Math.hypot(p.vx, p.vy) * dt) / (p.size * 0.42);
    if (!pc.steer && Math.floor(p.stride / Math.PI) !== was && Math.hypot(p.vx, p.vy) > 40) { p.squash = Math.min(p.squash, 0.94); particles.burst(s.sparks, p.x, p.y + p.size * 0.1, { n: 2, speed: 30, life: 0.3, color: "rgba(255,255,255,0.55)", size: 2.5, spread: 3, gravity: -10 }); }
    p.squash += (1 - p.squash) * Math.min(1, 9 * dt);
    p.hurt = Math.max(0, p.hurt - dt); p.safe = Math.max(0, p.safe - dt);
    // Where the player is, as the ways round what stands are walked: worked out again a few times a second, for what chases.
    s.chaseAt -= dt; if (s.chaseAt <= 0) { s.chaseAt = 0.3; s.chase = above.ways(s, above.cellAt(s, p.x, p.y)); }
    for (const o of s.things) {
      if (o.gone) continue;
      const k = above.kind(s, o.name), how = k.moves || "stays";
      o.grow = Math.min(1, o.grow + dt * 3); o.alert = Math.max(0, o.alert - dt);
      // It sees the player across most of the view, and gives up once the player is well past that; once it has caught the
      // player it backs off for a moment, so that one catch is not three.
      const d = Math.hypot(p.x - o.x, p.y - o.y), sight = Math.hypot(W, H) * 0.4, sees = d < (o.after ? sight * 1.4 : sight);
      o.rest = Math.max(0, (o.rest || 0) - dt);
      let tx = 0, ty = 0;
      if (how === "chases" && o.rest > 0) { tx = (o.x - p.x) / (d || 1); ty = (o.y - p.y) / (d || 1); }
      else if (how === "chases" && sees) {
        if (!o.after) { o.after = true; o.alert = 0.7; play("tick"); }
        const at = above.cellAt(s, o.x, o.y), here = grid.get(s.chase, at.x, at.y, above.FAR), next = here < above.FAR ? path.step(s.chase, at.x, at.y) : null;
        const goal = d < s.cell * 1.2 || !next ? p : { x: (next.x + 0.5) * s.cell, y: (next.y + 0.5) * s.cell };
        const gd = Math.hypot(goal.x - o.x, goal.y - o.y) || 1; tx = (goal.x - o.x) / gd; ty = (goal.y - o.y) / gd;
      } else if (how === "flees" && d < s.cell * 4) { tx = (o.x - p.x) / (d || 1); ty = (o.y - p.y) / (d || 1); }
      else if (how !== "stays") {
        o.after = false;
        if (!o.aim || Math.hypot(o.aim.x - o.x, o.aim.y - o.y) < s.cell * 0.4 || scene.chance(o.id + Math.floor(s.t), s.seed + 5) < dt * 0.4) o.aim = above.place(s, 0, o.id * 31 + Math.floor(s.t * 10));
        const ad = Math.hypot(o.aim.x - o.x, o.aim.y - o.y) || 1; tx = (o.aim.x - o.x) / ad; ty = (o.aim.y - o.y) / ad;
      }
      const sp = how === "wanders" ? o.speed * 0.6 : o.speed, kk = 1 - Math.exp(-6 * dt);
      o.vx += (tx * sp - o.vx) * kk; o.vy += (ty * sp - o.vy) * kk;
      if (how !== "stays") { above.move(s, o, o.vx * dt, o.vy * dt, o.size * 0.3); if (Math.abs(o.vx) > 6) o.face = o.vx > 0 ? 1 : -1; o.stride += (Math.hypot(o.vx, o.vy) * dt) / (o.size * 0.42); }
      if (o.grow < 0.6 || d > (p.size * 0.36 + o.size * 0.36)) continue;
      if (k.hurts) {
        if (p.safe > 0) continue;
        if (s.lives) s.lives -= 1;
        p.hurt = 0.6; p.safe = 1.2; s.cam.shake = 9; s.stop = 0.09; s.streak = 0; o.rest = 1.5; o.after = false; play("hit");
        const push = 380 / (d || 1); p.vx = (p.x - o.x) * push; p.vy = (p.y - o.y) * push;
        particles.burst(s.sparks, p.x, p.y, { n: 14, speed: 160, life: 0.5, color: "#ffd0c0", size: 3, gravity: 0 });
        if (program && program.touched) program.touched(s, o);
        if (c.lives && s.lives <= 0) { s.ended = { won: false, say: `caught by ${o.name}` }; play("lose"); }
      } else {
        o.gone = true; s.streak += 1; const times = above.times(s), worth = (k.worth || 0) * times;
        s.score += worth; s.got[o.name] = (s.got[o.name] || 0) + 1; play("chime", 1 + 0.05 * Math.min(s.streak, 12));
        particles.burst(s.sparks, o.x, o.y, { n: 12, speed: 130, life: 0.45, color: "#ffe08a", size: 3, gravity: 0 });
        if (worth) s.texts.push({ x: o.x, y: o.y - o.size * 0.4, words: `+${worth}${times > 1 ? `  ×${times}` : ""}`, life: 0.8 });
        if (k.back) above.add(s, k, Math.max(W, H) * 0.4, o.id * 13 + 7, -0.8);
        if (program && program.collected) program.collected(s, o);
      }
    }
    s.things = s.things.filter((o) => !o.gone);
    s.sparks = particles.step(s.sparks, dt);
    s.texts = s.texts.filter((t) => (t.life -= dt) > 0);
    // The view looks a little ahead of the way the player goes, and never past the edge of the world.
    const kx = 1 - Math.exp(-5 * dt), ahead = 0.18;
    s.cam.x += (Math.max(W / 2, Math.min(s.w - W / 2, p.x + p.vx * ahead)) - s.cam.x) * kx;
    s.cam.y += (Math.max(H / 2, Math.min(s.h - H / 2, p.y + p.vy * ahead)) - s.cam.y) * kx;
    s.cam.shake = Math.max(0, s.cam.shake - 40 * dt);
    if (s.ended) return;
    const goal = c.goal || 0, toTake = (c.things || []).filter((k) => !k.hurts && k.worth);
    if (goal && s.score >= goal) { s.ended = { won: true, say: `${s.score} scored` }; play("win"); return; }
    if (toTake.length && toTake.every((k) => !k.back) && !s.things.some((o) => !above.kind(s, o.name).hurts)) { s.ended = { won: true, say: "everything was taken" }; play("win"); return; }
    if (c.time) { s.left = Math.max(0, c.time - s.t); if (s.left <= 0) { const won = !goal; s.ended = { won, say: won ? `${s.score} scored` : `${s.score} of ${goal}` }; play(won ? "win" : "lose"); } }
  },
  // Moves something by dx, dy, kept inside the world and out of what stands in it.
  move: (s, o, dx, dy, r) => {
    o.x = Math.max(r, Math.min(s.w - r, o.x + dx)); o.y = Math.max(r, Math.min(s.h - r, o.y + dy));
    const at = above.cellAt(s, o.x, o.y);
    for (let j = at.y - 1; j <= at.y + 1; j++) for (let i = at.x - 1; i <= at.x + 1; i++) {
      if (grid.get(s.map, i, j, 0) !== 1) continue;
      const t = s.stands.find((q) => Math.floor(q.x / s.cell) === i && Math.floor(q.y / s.cell) === j) || { x: (i + 0.5) * s.cell, y: (j + 0.5) * s.cell, r: s.cell * 0.3 };
      const ddx = o.x - t.x, ddy = o.y - t.y, d = Math.hypot(ddx, ddy), m = r + t.r;
      if (d < m && d > 1e-6) { o.x = t.x + (ddx / d) * m; o.y = t.y + (ddy / d) * m; const n = (o.vx * ddx + o.vy * ddy) / d; if (n < 0) { o.vx -= (n * ddx) / d; o.vy -= (n * ddy) / d; } }
    }
  },
  times: (s) => 1 + Math.min(3, Math.floor((s.streak || 0) / 5)),
  over: (s) => s.ended,
  hud: (s) => [{ label: "Score", value: s.score }, ...(s.course.things || []).filter((k) => !k.hurts && k.worth).map((k) => ({ label: k.name, value: s.got[k.name] || 0 })),
    ...(s.course.lives ? [{ label: "Lives", value: s.lives }] : []), ...(s.course.goal ? [{ label: "Goal", value: s.course.goal }] : []),
    ...(above.times(s) > 1 ? [{ label: "Streak", value: `×${above.times(s)}` }] : []), ...(s.course.time ? [{ label: "Time", value: `${Math.ceil(s.left)}s` }] : [])],
  draw: (s, g) => {
    const c = s.course, p = s.player, floor = c.floor || "grass", space = floor === "space";
    if (space) { scene.sky(g, { kind: "space" }); scene.stars(g, { n: 140, seed: s.seed, scroll: { x: s.cam.x * 0.15, y: s.cam.y * 0.15 } }); scene.stars(g, { n: 60, seed: s.seed + 3, scroll: { x: s.cam.x * 0.4, y: s.cam.y * 0.4 } }); }
    else scene.floor(g, { kind: floor, scroll: { x: s.cam.x - W / 2, y: s.cam.y - H / 2 }, seed: s.seed });
    const sx = s.cam.shake ? Math.sin(s.t * 91) * s.cam.shake : 0, sy = s.cam.shake ? Math.cos(s.t * 77) * s.cam.shake : 0;
    const x0 = s.cam.x - W / 2 - 80, x1 = s.cam.x + W / 2 + 80, y0 = s.cam.y - H / 2 - 80, y1 = s.cam.y + H / 2 + 80;
    g.ctx.save(); g.ctx.translate(W / 2 - s.cam.x + sx, H / 2 - s.cam.y + sy);
    // Small things that grow or lie on the floor, by chance, under everything: the floor is somewhere and not a colour.
    if (!space) for (let j = Math.floor(y0 / 37); j <= y1 / 37; j++) for (let i = Math.floor(x0 / 37); i <= x1 / 37; i++) {
      const r = scene.chance(i * 7919 + j, s.seed + 9), x = i * 37 + 18 * scene.chance(i + j * 3, s.seed), y = j * 37 + 18 * scene.chance(i * 3 + j, s.seed);
      if (floor === "grass" && r > 0.8) { g.line(x, y, x - 2, y - 7, "rgba(20,60,20,0.35)", 2); g.line(x + 3, y, x + 5, y - 6, "rgba(20,60,20,0.3)", 2); if (r > 0.985) g.circle(x + 4, y - 4, 2.6, ["#fff3a6", "#ffc2d6", "#ffffff"][Math.floor(r * 1000) % 3]); }
      else if (r > 0.93) g.ellipse(x, y, 3 + 3 * r, 2 + 2 * r, "rgba(0,0,0,0.12)");
    }
    // The edge of the world: beyond it darker, and a rim along it.
    g.ctx.fillStyle = space ? "rgba(0,0,0,0.5)" : "rgba(10,14,20,0.45)"; g.ctx.beginPath(); g.ctx.rect(x0 - 200, y0 - 200, x1 - x0 + 400, y1 - y0 + 400); g.ctx.rect(0, 0, s.w, s.h); g.ctx.fill("evenodd");
    g.ctx.strokeStyle = "rgba(0,0,0,0.35)"; g.ctx.lineWidth = 6; g.ctx.strokeRect(-3, -3, s.w + 6, s.h + 6);
    // Everything that stands, in order down the view, so what is nearer the bottom is in front.
    const all = [];
    for (const t of s.stands) if (t.x > x0 - t.size && t.x < x1 + t.size && t.y > y0 - t.size && t.y < y1 + t.size * 2) all.push({ y: t.y, draw: () => { light.shadow(g, t.x, t.y + t.r * 0.4, t.r * 2.2, t.r * 0.8, 0.28); figures.draw(g, (c.scenery && c.scenery.kind) || "rock", t.x, t.y - t.size * 0.38, { size: t.size }); } });
    for (const o of s.things) {
      if (o.x < x0 - o.size || o.x > x1 + o.size || o.y < y0 - o.size || o.y > y1 + o.size) continue;
      const k = above.kind(s, o.name), grow = ease.out(Math.max(0, o.grow)), bob = k.hurts ? 0 : Math.sin(s.t * 3 + o.id) * 3, size = o.size * grow;
      if (size <= 0.5) continue;
      all.push({ y: o.y, draw: () => {
        light.shadow(g, o.x, o.y + size * 0.42, size * 0.8, size * 0.22, 0.22);
        g.ctx.save(); g.ctx.shadowColor = k.hurts ? "rgba(30,12,0,0.85)" : "rgba(255,236,160,0.95)"; g.ctx.shadowBlur = k.hurts ? 10 : 16;
        g.picture(k.picture || o.name, o.x, o.y + bob - (k.moves && k.moves !== "stays" ? Math.abs(Math.sin(o.stride)) * size * 0.06 : 0), { size, flip: o.face < 0, t: o.stride / (2 * Math.PI), otherwise: k.hurts ? (k.moves && k.moves !== "stays" ? "dog" : "rock") : "gem" }); g.ctx.restore();
        const glint = (s.t * 0.6 + o.id * 0.37) % 1;
        if (!k.hurts && glint < 0.14) { const r = size * 0.28 * Math.sin((glint / 0.14) * Math.PI), gx = o.x + size * 0.22, gy = o.y + bob - size * 0.22; g.line(gx - r, gy, gx + r, gy, "#ffffff", 2, { alpha: 0.9 }); g.line(gx, gy - r, gx, gy + r, "#ffffff", 2, { alpha: 0.9 }); }
        if (o.alert > 0) g.text("!", o.x, o.y - size * 0.75 - (0.7 - o.alert) * 14, { size: 26, weight: 900, color: "#ffdf5a", align: "center", glow: 6, glowColor: "#000", alpha: Math.min(1, o.alert * 3) });
      } });
    }
    const moving = Math.hypot(p.vx, p.vy) > 30, steer = c.player && c.player.steer;
    all.push({ y: p.y, draw: () => {
      light.shadow(g, p.x, p.y + p.size * 0.42, p.size * 0.8, p.size * 0.22, 0.25);
      const rise = moving && !steer ? Math.abs(Math.sin(p.stride)) * p.size * 0.07 : 0;
      g.at(p.x, p.y - rise, steer ? p.turn : 0, (d) => { d.ctx.scale(1 / Math.sqrt(p.squash), p.squash); d.picture((c.player && c.player.picture) || "player", 0, 0, { size: p.size, flip: !steer && p.face < 0, t: p.stride / (2 * Math.PI), alpha: p.hurt > 0 || (p.safe > 0 && Math.floor(p.safe * 12) % 2) ? 0.5 : 1, otherwise: steer ? "boat" : "walker" }); });
    } });
    all.sort((a, b) => a.y - b.y).forEach((d) => d.draw());
    particles.draw(s.sparks, g);
    for (const t of s.texts) g.text(t.words, t.x, t.y - (0.8 - t.life) * 60, { size: 20, weight: 800, color: "#fff7cf", align: "center", alpha: Math.min(1, t.life * 2.5), glow: 6, glowColor: "#000" });
    g.ctx.restore();
    // Where nothing is to be had in view, an arrow at the edge of it points to the nearest.
    const take = s.things.filter((o) => !above.kind(s, o.name).hurts), seen = take.some((o) => Math.abs(o.x - s.cam.x) < W / 2 && Math.abs(o.y - s.cam.y) < H / 2);
    if (take.length && !seen) { const o = take.reduce((a, b) => (Math.hypot(a.x - p.x, a.y - p.y) < Math.hypot(b.x - p.x, b.y - p.y) ? a : b)), a = Math.atan2(o.y - s.cam.y, o.x - s.cam.x);
      const k = Math.min((W / 2 - 34) / Math.abs(Math.cos(a) || 1e-6), (H / 2 - 34) / Math.abs(Math.sin(a) || 1e-6)), ax = W / 2 + Math.cos(a) * k, ay = H / 2 + Math.sin(a) * k, pulse = 1 + 0.12 * Math.sin(s.t * 6);
      g.at(ax, ay, a, (d) => { d.ctx.scale(pulse, pulse); d.ctx.fillStyle = "#ffe08a"; d.ctx.strokeStyle = "rgba(0,0,0,0.6)"; d.ctx.lineWidth = 3; d.ctx.beginPath(); d.ctx.moveTo(14, 0); d.ctx.lineTo(-9, -11); d.ctx.lineTo(-4, 0); d.ctx.lineTo(-9, 11); d.ctx.closePath(); d.ctx.stroke(); d.ctx.fill(); }); }
    light.edges(g, space ? 0.4 : 0.22);
    if (p.hurt > 0.45) g.screen((d) => d.rect(0, 0, W, H, "#ff4040", { alpha: (p.hurt - 0.45) * 1.2 }));
  },
};
//? (() => { const s = above.begin({ size: { w: 2400, h: 1600 }, scenery: { kind: "tree", many: 0.25 }, player: { size: 52 }, things: [{ name: "fish", count: 12, worth: 10 }, { name: "dog", count: 3, hurts: true, moves: "chases" }] }); return s.things.length === 15 && s.things.every((o) => above.open(s, o.x, o.y) && above.reach(s, o.x, o.y)); })()
//? (() => { const s = above.begin({ size: { w: 2000, h: 1400 }, player: { speed: 300 }, things: [{ name: "dog", count: 2, hurts: true, moves: "chases", speed: 900 }] }); return s.things.every((o) => o.speed <= 300 * 0.7); })()
//? (() => { const s = above.begin({ size: { w: 2000, h: 1400 } }); const x0 = s.player.x; for (let i = 0; i < 60; i++) above.step(s, { type: "tick", dt: 1 / 60, held: { ArrowRight: true } }); return s.player.x > x0 + 150 && s.player.face === 1; })()
//? (() => { const s = above.begin({ size: { w: 2000, h: 1400 }, scenery: { kind: "rock", many: 0.3 } }); for (let i = 0; i < 600; i++) above.step(s, { type: "tick", dt: 1 / 60, held: { ArrowRight: true, ArrowDown: i % 120 < 60 } }); return above.open(s, s.player.x, s.player.y) || s.stands.every((t) => Math.hypot(t.x - s.player.x, t.y - s.player.y) >= t.r + s.player.size * 0.32 - 1e-6); })()
//? (() => { const s = above.begin({ size: { w: 1000, h: 700 }, things: [{ name: "gem", count: 1, worth: 5, back: true }] }); const o = s.things[0]; s.player.x = o.x; s.player.y = o.y; o.grow = 1; above.step(s, { type: "tick", dt: 1 / 60, held: {} }); return s.score === 5 && s.things.length === 1 && s.things[0].id !== o.id; })()
//? (() => { const s = above.begin({ size: { w: 1200, h: 800 }, lives: 1, things: [{ name: "wasp", count: 1, hurts: true, moves: "chases", speed: 200 }] }); for (let i = 0; i < 60 * 30 && !s.ended; i++) above.step(s, { type: "tick", dt: 1 / 60, held: {} }); return s.ended && s.ended.won === false; })()
//? (() => { const s = above.begin({ size: { w: 1200, h: 800 }, time: 2 }); for (let i = 0; i < 200 && !s.ended; i++) above.step(s, { type: "tick", dt: 1 / 60, held: {} }); return s.ended && s.ended.won === true; })()
//? painted((g) => above.draw(above.begin({ size: { w: 2000, h: 1400 }, floor: "grass", scenery: { kind: "tree", many: 0.15 } }), g)).colours > 30
//? painted((g) => above.draw(above.begin({ size: { w: 2000, h: 1400 }, floor: "space" }), g)).bare === 0

//# platforms: a whole game seen from the side, of a figure jumping from one platform to the next to reach the end: ledges over water, branches up a tree, clouds over a town. The program says what is in it; how it moves, feels, looks and is placed is this piece's
//  needs: side, scene, particles, ease, figures, light
//  The program's own functions, each a line: initial() { return platforms.begin(this.course()); }  update(s, e) { platforms.step(s, e, this); }  draw(s, g) { platforms.draw(s, g, this); }  score(s) { return s.score; }  over(s) { return platforms.over(s); }  hud(s) { return platforms.hud(s); }
//  course() returns what it is: { length (how far to the end, in pixels), climb (how far up the end is: 0 level, up to most of a jump for each platform), sky: "day|dawn|dusk|night|snow|desert|storm", scenery: "hills|forest|town", ledge: {top: "#grass", side: "#earth"}, below: "water|lava|clouds|pit" (what a fall goes into), player: {picture, size, speed, jump}, things: [{name, picture, size, worth, hurts, moves: "stays|walks|flies", every (about how many platforms apart)}], lives }
//  Every platform is no further from the last than a jump carries at the speed it runs, and no higher than most of a jump: each can be reached. What is to be had lies on platforms and along the arc of the jump between them; what walks keeps to its own platform and turns at its edge; what flies goes up and down in a gap, above the way a jump goes. Landing on one that harms from above beats it and bounces; touching it any other way harms. A fall goes back to the last platform stood on.
//  Arrow keys run (A and D too), Space or ArrowUp jumps, higher the longer it is held (a little before landing, or just after leaving a ledge, still counts).
//  Where it happens the program's own collected(s, thing) and touched(s, thing) are called, if it has them.
//  platforms.carries(s, up) -> how far a jump carries to land up higher (negative for lower); platforms.under(s, x) -> the platform at x or null
const platforms = {
  G: 2300,
  // How far a jump at full speed carries, landing `up` pixels higher than it left.
  carries: (s, up) => { const p = s.player, v = Math.sqrt(2 * platforms.G * p.jump), d = v * v - 2 * platforms.G * up; return d < 0 ? 0 : p.speed * ((v + Math.sqrt(d)) / platforms.G); },
  under: (s, x) => s.ledges.find((l) => x >= l.x && x <= l.x + l.w) || null,
  kind: (s, name) => (s.course.things || []).find((k) => k.name === name) || {},
  begin: (c) => {
    const pc = c.player || {}, seed = c.seed || 1, length = Math.max(1600, c.length || 5000);
    const s = { course: c, seed, score: 0, lives: c.lives || 0, ended: null, t: 0, got: {}, streak: 0,
      player: { x: 120, y: 0, vx: 0, vy: 0, size: pc.size || 50, speed: pc.speed || 300, jump: pc.jump || 150, grounded: true, coyote: 0, buffer: 0, held: false, squash: 1, face: 1, stride: 0, hurt: 0, safe: 0, last: null },
      ledges: [], things: [], sparks: [], texts: [], cam: { x: 0, y: 0, shake: 0 }, stop: 0, ids: 0, length };
    // How far up each platform is from the last, on the whole: the climb shared among the platforms there will be.
    const base = H * 0.7, per = (c.climb || 0) / Math.max(1, length / 420);
    // Platforms, each reachable from the last: the gap is at most two thirds of what a jump carries for the step up it makes.
    let x = 0, y = base, i = 0;
    s.ledges.push({ id: i++, x: -200, y, w: 560 });
    x = 360;
    while (x < length) {
      const r1 = scene.chance(i, seed), r2 = scene.chance(i + 97, seed), r3 = scene.chance(i + 193, seed);
      const up = Math.max(-0.8 * s.player.jump, Math.min(0.75 * s.player.jump, per + (r1 - 0.5) * s.player.jump * 0.5)), top = Math.min(base + 40, y - up), step = y - top;
      const gap = Math.max(s.player.size * 1.2, platforms.carries(s, step) * (0.35 + 0.3 * r2));
      const w = Math.max(s.player.size * 2.2, 140 + 260 * r3);
      x += gap; y = top;
      s.ledges.push({ id: i++, x, y, w: x + w > length ? Math.max(w, 400) : w });
      x += w;
    }
    const end = s.ledges[s.ledges.length - 1]; s.goal = { x: end.x + end.w - 60, y: end.y };
    s.player.y = base; s.player.last = s.ledges[0];
    (c.things || []).forEach((k, kind) => {
      const every = Math.max(1, k.every || 2);
      // What is to be had begins on the first ledge, and leads on from it; what harms begins further on, where the player has
      // learned to jump.
      for (let j = k.hurts ? 1 + (kind % every) : 0; j < s.ledges.length - 1; j += every) {
        const l = s.ledges[j], next = s.ledges[j + 1], size = k.size || 32;
        if (k.hurts && k.moves === "flies") { const gx = (l.x + l.w + next.x) / 2, high = Math.min(l.y, next.y) - s.player.jump - size * 0.8; s.things.push({ id: s.ids++, name: k.name, x: gx, y: high, home: high, size, gone: false, phase: scene.chance(j, seed) * 6.28, vx: 0, face: -1, stride: 0 }); continue; }
        if (k.hurts) { if (l.w < s.player.size * 3) continue; s.things.push({ id: s.ids++, name: k.name, x: l.x + l.w * 0.6, y: l.y - size * 0.5, size, gone: false, on: l, vx: k.moves === "walks" ? -(k.speed || 60) : 0, face: -1, stride: 0 }); continue; }
        if (!k.worth) continue;
        // On the platform, and along the jump to the next: the jump is worth making, and each is where it passes.
        for (const u of j === 0 ? [0.62, 0.74, 0.86] : [0.35]) s.things.push({ id: s.ids++, name: k.name, x: l.x + l.w * u, y: l.y - s.player.size * 0.5, size, gone: false, stride: 0 });
        const from = { x: l.x + l.w, y: l.y }, to = { x: next.x, y: next.y }, gap = to.x - from.x;
        if (gap > size * 1.5) for (const u of [0.3, 0.5, 0.7]) { const v = Math.sqrt(2 * platforms.G * s.player.jump), t = (u * gap) / s.player.speed, high = v * t - 0.5 * platforms.G * t * t;
          s.things.push({ id: s.ids++, name: k.name, x: from.x + u * gap, y: from.y - Math.max(s.player.size * 0.5, high * 0.85) - s.player.size * 0.4, size, gone: false, stride: 0 }); }
      }
    });
    s.cam.x = W / 2; s.cam.y = base - H * 0.15;
    return s;
  },
  step: (s, e, program) => {
    const c = s.course, p = s.player;
    if (e.type === "key" && (e.key === "Space" || e.key === "ArrowUp" || e.key === "KeyW")) { if (e.down) p.buffer = 0.13; p.held = !!e.down; }
    if (e.type !== "tick" || s.ended) return;
    let dt = e.dt;
    if (s.stop > 0) { s.stop -= dt; dt *= 0.08; }
    s.t += dt;
    const held = e.held || {}, dir = (held.ArrowRight || held.KeyD ? 1 : 0) - (held.ArrowLeft || held.KeyA ? 1 : 0);
    // On the ground it goes the way it is pressed at once; in the air it is steered more slowly, and where nothing is pressed it
    // keeps the way it jumped, so a run and a jump carry across a gap.
    const k = 1 - Math.exp(-(p.grounded ? 16 : dir ? 7 : 0.5) * dt); p.vx += (dir * p.speed - p.vx) * k;
    if (dir) p.face = dir;
    p.buffer = Math.max(0, p.buffer - dt);
    p.coyote = p.grounded ? 0.1 : Math.max(0, p.coyote - dt);
    if (p.buffer > 0 && (p.grounded || p.coyote > 0)) { p.vy = -Math.sqrt(2 * platforms.G * p.jump); p.grounded = false; p.coyote = 0; p.buffer = 0; p.squash = 1.3; play("jump"); }
    // Let go early, and the jump is cut short: how high is the player's.
    const g = platforms.G * (!p.grounded && p.vy < 0 && !p.held && !(held.Space || held.ArrowUp || held.KeyW) ? 2.4 : 1);
    const was = p.y;
    p.x += p.vx * dt; p.x = Math.max(0, Math.min(s.length + 400, p.x));
    if (!p.grounded) { p.vy += g * dt; p.y += p.vy * dt; }
    const on = platforms.under(s, p.x);
    if (p.grounded && !on) { p.grounded = false; p.coyote = 0.1; }
    if (!p.grounded && on && p.vy >= 0 && was <= on.y + 1 && p.y >= on.y) {
      p.y = on.y; p.vy = 0; p.grounded = true; p.squash = 0.72; p.last = on; play("step");
      particles.burst(s.sparks, p.x, on.y, { n: 7, speed: 90, life: 0.35, color: (c.ledge && c.ledge.side) || "#7a5a3f", size: 3, angle: -Math.PI / 2, spread: 2.2, gravity: 400 });
    }
    if (p.grounded && on) p.y = on.y;
    const stridden = Math.floor(p.stride / Math.PI); p.stride += (Math.abs(p.vx) * dt) / (p.size * 0.42);
    if (p.grounded && Math.abs(p.vx) > 40 && Math.floor(p.stride / Math.PI) !== stridden) { p.squash = Math.min(p.squash, 0.94); particles.burst(s.sparks, p.x - p.face * p.size * 0.2, p.y, { n: 2, speed: 40, life: 0.3, color: "rgba(255,255,255,0.5)", size: 2.5, angle: Math.PI, spread: 1.2, gravity: -20 }); }
    p.squash += (1 - p.squash) * Math.min(1, 9 * dt); p.hurt = Math.max(0, p.hurt - dt); p.safe = Math.max(0, p.safe - dt);
    // A fall goes back to the last platform stood on, and costs a life where there are lives.
    if (p.y > H * 1.6) {
      if (s.lives) s.lives -= 1; s.streak = 0; play("hit"); s.cam.shake = 8;
      if (c.lives && s.lives <= 0) { s.ended = { won: false, say: "fell" }; play("lose"); return; }
      const l = p.last || s.ledges[0]; p.x = l.x + Math.min(l.w * 0.3, 60); p.y = l.y; p.vx = 0; p.vy = 0; p.grounded = true; p.safe = 1.2;
    }
    const pr = p.size * 0.34, py = p.y - p.size * 0.5;
    for (const o of s.things) {
      if (o.gone) continue;
      const kk = platforms.kind(s, o.name);
      if (kk.moves === "walks" && o.on) { o.x += o.vx * dt; if (o.x < o.on.x + o.size * 0.5 || o.x > o.on.x + o.on.w - o.size * 0.5) { o.vx = -o.vx; o.x = Math.max(o.on.x + o.size * 0.5, Math.min(o.on.x + o.on.w - o.size * 0.5, o.x)); } o.face = o.vx > 0 ? 1 : -1; o.stride += (Math.abs(o.vx) * dt) / (o.size * 0.42); }
      if (kk.moves === "flies") { o.y = o.home + Math.sin(s.t * 1.6 + o.phase) * p.size * 0.6; o.stride += dt * 2; }
      if (Math.abs(o.x - p.x) > o.size + p.size || Math.hypot(o.x - p.x, o.y - py) > pr + o.size * 0.4) continue;
      if (kk.hurts) {
        if (p.vy > 0 && py < o.y - o.size * 0.15) {
          // Landed on from above: it is beaten, and the player bounces.
          o.gone = true; p.vy = -Math.sqrt(2 * platforms.G * p.jump * 0.55); s.streak += 1; const worth = (kk.worth || 10) * platforms.times(s); s.score += worth; play("pick");
          particles.burst(s.sparks, o.x, o.y, { n: 14, speed: 170, life: 0.5, color: "#ffffff", size: 3, gravity: 500 }); s.texts.push({ x: o.x, y: o.y - o.size * 0.5, words: `+${worth}`, life: 0.8 }); s.stop = 0.05;
          if (program && program.collected) program.collected(s, o);
          continue;
        }
        if (p.safe > 0) continue;
        if (s.lives) s.lives -= 1; s.streak = 0; p.hurt = 0.6; p.safe = 1.2; s.cam.shake = 9; s.stop = 0.09; p.vx = (p.x < o.x ? -1 : 1) * p.speed * 0.9; p.vy = -420; p.grounded = false; play("hit");
        if (program && program.touched) program.touched(s, o);
        if (c.lives && s.lives <= 0) { s.ended = { won: false, say: `${o.name}` }; play("lose"); return; }
      } else {
        o.gone = true; s.streak += 1; const times = platforms.times(s), worth = (kk.worth || 0) * times;
        s.score += worth; s.got[o.name] = (s.got[o.name] || 0) + 1; play("chime", 1 + 0.05 * Math.min(s.streak, 12));
        particles.burst(s.sparks, o.x, o.y, { n: 12, speed: 130, life: 0.45, color: "#ffe08a", size: 3, gravity: 200 });
        if (worth) s.texts.push({ x: o.x, y: o.y - o.size * 0.4, words: `+${worth}${times > 1 ? `  ×${times}` : ""}`, life: 0.8 });
        if (program && program.collected) program.collected(s, o);
      }
    }
    s.sparks = particles.step(s.sparks, dt); s.texts = s.texts.filter((t) => (t.life -= dt) > 0);
    const kx = 1 - Math.exp(-5 * dt); s.cam.x += (p.x + W * 0.15 * p.face - s.cam.x) * kx;
    const ground = p.last ? p.last.y : p.y; s.cam.y += (ground - H * 0.12 - s.cam.y) * (1 - Math.exp(-3 * dt)); s.cam.shake = Math.max(0, s.cam.shake - 40 * dt);
    if (!s.ended && p.grounded && p.x >= s.goal.x) { s.ended = { won: true, say: `${s.score} scored` }; play("win"); particles.burst(s.sparks, s.goal.x, s.goal.y - 80, { n: 40, speed: 260, life: 1, color: "#ffe08a", size: 4, gravity: 300 }); }
  },
  times: (s) => 1 + Math.min(3, Math.floor((s.streak || 0) / 5)),
  over: (s) => s.ended,
  hud: (s) => [{ label: "Score", value: s.score }, ...(s.course.things || []).filter((k) => !k.hurts && k.worth).map((k) => ({ label: k.name, value: s.got[k.name] || 0 })),
    ...(s.course.lives ? [{ label: "Lives", value: s.lives }] : []), ...(platforms.times(s) > 1 ? [{ label: "Streak", value: `×${platforms.times(s)}` }] : []), { label: "Distance", value: `${Math.min(100, Math.round((100 * s.player.x) / s.goal.x))}%` }],
  draw: (s, g) => {
    const c = s.course, p = s.player, ledge = c.ledge || {}, top = ledge.top || "#6dbb4a", side_ = ledge.side || "#7a5a3f", below = c.below || "water";
    side.far({ ...s, course: { ...c, land: { top } } }, g, { sky: c.sky || "day" });
    if (c.scenery === "forest") scene.trees(g, { y: H * 0.72, size: 120, color: side.mix(scene.shade(top, -0.45), "#3a4a3a", 0.3), seed: 5, scroll: s.cam.x * 0.55 });
    if (c.scenery === "town") scene.skyline(g, { y: H * 0.74, tall: 150, color: side.mix(scene.shade(top, -0.5), "#38405a", 0.5), seed: 4, scroll: s.cam.x * 0.45 });
    const sx = s.cam.shake ? Math.sin(s.t * 91) * s.cam.shake : 0, sy = s.cam.shake ? Math.cos(s.t * 77) * s.cam.shake : 0, left = s.cam.x - W / 2 - 60, right = s.cam.x + W / 2 + 60;
    g.ctx.save(); g.ctx.translate(W / 2 - s.cam.x + sx, H / 2 - s.cam.y + sy);
    // What a fall goes into, across the bottom of the view.
    const deep = Math.max(...s.ledges.map((l) => l.y)) + 160, colours = { water: ["#3b8fd0", "#1d4f86"], lava: ["#ff7a2e", "#9e1f0a"], clouds: ["#f4f7fb", "#c9d6e6"], pit: ["#2a2230", "#0c0a10"] }[below] || ["#3b8fd0", "#1d4f86"];
    const f = g.ctx.createLinearGradient(0, deep, 0, deep + H); f.addColorStop(0, colours[0]); f.addColorStop(1, colours[1]); g.ctx.fillStyle = f; g.ctx.fillRect(left, deep, right - left, H * 2);
    g.ctx.strokeStyle = "rgba(255,255,255,0.35)"; g.ctx.lineWidth = 3; g.ctx.beginPath(); for (let x = left; x <= right; x += 12) { const y = deep + Math.sin(x * 0.03 + s.t * 2) * 4; x === left ? g.ctx.moveTo(x, y) : g.ctx.lineTo(x, y); } g.ctx.stroke();
    // The platforms: a body of what they are made of under a top of what grows on them, rounded, with a shadow under the lip.
    for (const l of s.ledges) {
      if (l.x > right || l.x + l.w < left) continue;
      const body = g.ctx.createLinearGradient(0, l.y, 0, l.y + 90); body.addColorStop(0, scene.shade(side_, 0.05)); body.addColorStop(1, scene.shade(side_, -0.4));
      g.ctx.fillStyle = body; g.ctx.beginPath(); g.ctx.moveTo(l.x + 6, l.y); g.ctx.lineTo(l.x + l.w - 6, l.y); g.ctx.quadraticCurveTo(l.x + l.w + 4, l.y + 40, l.x + l.w - 24, l.y + 86); g.ctx.lineTo(l.x + 24, l.y + 86); g.ctx.quadraticCurveTo(l.x - 4, l.y + 40, l.x + 6, l.y); g.ctx.fill();
      g.rect(l.x, l.y - 6, l.w, 16, scene.shade(top, -0.2), { r: 8 }); g.rect(l.x, l.y - 8, l.w, 12, top, { r: 7 }); g.rect(l.x + 6, l.y - 7, l.w - 12, 3, scene.shade(top, 0.3), { r: 2 });
      g.rect(l.x + 8, l.y + 10, l.w - 16, 6, "rgba(0,0,0,0.18)", { r: 3 });
      for (let x = l.x + 14; x < l.x + l.w - 14; x += 23) { const r = scene.chance(Math.round(x), 7); if (r > 0.6) { g.line(x, l.y - 8, x - 3, l.y - 14 - 5 * r, scene.shade(top, 0.15), 2); g.line(x + 3, l.y - 8, x + 5, l.y - 13 - 4 * r, scene.shade(top, 0.05), 2); } if (r > 0.95) g.circle(x + 6, l.y - 11, 2.4, ["#fff3a6", "#ffc2d6", "#ffffff"][Math.floor(r * 100) % 3]); }
    }
    // The end: a flag that waves.
    const fx = s.goal.x, fy = s.goal.y; g.line(fx, fy - 8, fx, fy - 120, "#e8e8e8", 5); g.ctx.fillStyle = "#ff5a5f"; g.ctx.beginPath(); g.ctx.moveTo(fx, fy - 120); for (let i = 0; i <= 10; i++) g.ctx.lineTo(fx + i * 6, fy - 120 + Math.sin(s.t * 6 + i * 0.6) * 4 + i * 1.5); for (let i = 10; i >= 0; i--) g.ctx.lineTo(fx + i * 6, fy - 84 + Math.sin(s.t * 6 + i * 0.6) * 4 - i * 1.5); g.ctx.closePath(); g.ctx.fill();
    for (const o of s.things) {
      if (o.gone || o.x < left - o.size || o.x > right + o.size) continue;
      const k = platforms.kind(s, o.name), bob = k.hurts ? 0 : Math.sin(s.t * 3 + o.id) * 3;
      if (o.on) g.ellipse(o.x, o.on.y + 2, o.size * 0.4, o.size * 0.08, "#000", { alpha: 0.2 });
      g.ctx.save(); g.ctx.shadowColor = k.hurts ? "rgba(30,12,0,0.85)" : "rgba(255,236,160,0.95)"; g.ctx.shadowBlur = k.hurts ? 10 : 16;
      g.picture(k.picture || o.name, o.x, o.y + bob, { size: o.size, flip: o.face > 0 ? false : !!k.moves, t: o.stride / (2 * Math.PI), otherwise: k.hurts ? (k.moves === "flies" ? "bee" : "spider") : "gem" }); g.ctx.restore();
      const glint = (s.t * 0.6 + o.id * 0.37) % 1;
      if (!k.hurts && glint < 0.14) { const r = o.size * 0.28 * Math.sin((glint / 0.14) * Math.PI), gx = o.x + o.size * 0.22, gy = o.y + bob - o.size * 0.22; g.line(gx - r, gy, gx + r, gy, "#ffffff", 2, { alpha: 0.9 }); g.line(gx, gy - r, gx, gy + r, "#ffffff", 2, { alpha: 0.9 }); }
    }
    const under = platforms.under(s, p.x);
    if (under && under.y >= p.y) { const high = under.y - p.y; g.ellipse(p.x, under.y + 2, p.size * 0.36 * Math.max(0.4, 1 - high / 300), p.size * 0.07, "#000", { alpha: 0.22 * Math.max(0.3, 1 - high / 300) }); }
    const runs = p.grounded && Math.abs(p.vx) > 30, rise = runs ? Math.abs(Math.sin(p.stride)) * p.size * 0.07 : 0, lean = runs ? (p.vx / p.speed) * 0.12 : 0;
    g.at(p.x, p.y - rise, lean, (d) => { d.ctx.scale(1 / Math.sqrt(p.squash), p.squash); d.picture((c.player && c.player.picture) || "player", 0, -p.size / 2, { size: p.size, flip: p.face < 0, t: p.stride / (2 * Math.PI), alpha: p.hurt > 0 || (p.safe > 0 && Math.floor(p.safe * 12) % 2) ? 0.5 : 1, otherwise: "walker" }); });
    particles.draw(s.sparks, g);
    for (const t of s.texts) g.text(t.words, t.x, t.y - (0.8 - t.life) * 60, { size: 20, weight: 800, color: "#fff7cf", align: "center", alpha: Math.min(1, t.life * 2.5), glow: 6, glowColor: "#000" });
    g.ctx.restore();
    if (p.hurt > 0.45) g.screen((d) => d.rect(0, 0, W, H, "#ff4040", { alpha: (p.hurt - 0.45) * 1.2 }));
  },
};
//? (() => { const s = platforms.begin({ length: 6000, climb: 300, player: { speed: 300, jump: 150, size: 50 } }); return s.ledges.length > 8 && s.ledges.every((l, i) => i === 0 || (l.x - (s.ledges[i - 1].x + s.ledges[i - 1].w) <= platforms.carries(s, s.ledges[i - 1].y - l.y) * 0.66 + 1e-6 && s.ledges[i - 1].y - l.y <= 150 * 0.75 + 1e-6)); })()
//? (() => { const s = platforms.begin({ length: 3000 }); for (let i = 0; i < 40; i++) platforms.step(s, { type: "tick", dt: 1 / 60, held: { ArrowRight: true } }); return s.player.x > 250 && s.player.grounded && s.player.face === 1; })()
//? (() => { const s = platforms.begin({ length: 3000 }); for (let i = 0; i < 240; i++) platforms.step(s, { type: "tick", dt: 1 / 60, held: { ArrowRight: true } }); return s.player.x < 360 && s.player.grounded; })()
//? (() => { const s = platforms.begin({ length: 3000, player: { jump: 140 } }); platforms.step(s, { type: "key", key: "Space", down: true }); for (let i = 0; i < 12; i++) platforms.step(s, { type: "tick", dt: 1 / 60, held: { Space: true } }); return !s.player.grounded && s.player.y < s.ledges[0].y - 60; })()
//? (() => { const s = platforms.begin({ length: 3000, lives: 3 }); s.player.x = s.ledges[0].x + s.ledges[0].w + 5; s.player.grounded = false; for (let i = 0; i < 240; i++) platforms.step(s, { type: "tick", dt: 1 / 60, held: {} }); return s.lives === 2 && s.player.grounded && !s.ended; })()
//? (() => { const s = platforms.begin({ length: 5000, things: [{ name: "gem", worth: 5, every: 1 }] }); return s.things.length > 10 && s.things.every((o) => o.y < Math.max(...s.ledges.map((l) => l.y))); })()
//? painted((g) => platforms.draw(platforms.begin({ length: 3000, sky: "dusk" }), g)).bare === 0
//? painted((g) => platforms.draw(platforms.begin({ length: 3000, sky: "day", scenery: "forest" }), g)).colours > 30

//# records: a whole app for keeping things and what is so of each: plants and when each was last watered, films and whether each was seen, runs and how far each went. The program says what is kept; how it is added, changed, found, sorted, counted and shown is this piece's
//  needs: store, dates, search
//  The program's own functions, each a line: initial() { return records.begin(this.kept()); }  update(s, e) { records.step(s, e, this); }  view(s, ui) { return records.view(s, ui, this); }  derived(s) { return records.derived(s, this); }
//  kept() returns what is kept: { kinds: [{ name: "Plant", many: "Plants", icon, fields: [{ name: "Name", kind: "words|long words|number|money|date|choice|yes or no|stars|link", choices, needed, unit }], done: "the yes-or-no field that marks one finished", again: { field: "the date field it is done on", every: days, says: "Watered" } }], figures: [{ label, how: "how many|how many done|total|average|most|least|latest|due", of: "Plants", field }] }
//  Each kind is a list of its own in the state, by its many name ("plants"), each record with an id never had before and its fields by their names ("last_watered"). What each is called is its first words field, and it is needed. Adding and changing is in a form over everything: Cancel leaves it as it was, Enter in its first field saves, and what is wrong is said beside it. A record's row shows what it is called, the rest of it in a line under that, its choices as badges, a tick for done, when it is next due and a button to do it again, and Edit and Remove. Find, sort and the chips of its first choice are there once there are two to find among. Figures stand above the lists. Where there is nothing yet, it says so, with the button that adds one.
//  Where it happens the program's own noted(s, kind, record) -> [[words, "good|bad|warm"]] adds badges to a row; more(s, ui) -> parts shown above the lists; checked(s, kind, values) -> words saying why it cannot be kept, or "".
//  What is kept is read from the program each time, and never kept in the state: a program changed is not used as it was.
//  records.key(name) -> the name a field or a list goes by in the state; records.all(s, c, kind) -> the records of a kind, found, chosen and sorted as shown, c being what is kept; records.due(kind, record) -> the day it is next due, or ""
const records = {
  key: (name) => String(name || "").trim().toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "") || "it",
  kinds: (c) => (c && c.kinds) || [],
  kind: (c, name) => records.kinds(c).find((k) => k.name === name || k.many === name || records.key(k.many) === records.key(name)) || records.kinds(c)[0],
  // What each is called: its first words field.
  title: (k) => (k.fields || []).find((f) => f.kind === "words") || (k.fields || [])[0] || { name: "Name", kind: "words" },
  begin: (c) => {
    const s = { next: 1, open: null, find: "", order: {}, only: {}, tab: ((c.kinds || [])[0] || {}).many || "", said: "" };
    for (const k of c.kinds || []) s[records.key(k.many)] = [];
    return s;
  },
  due: (k, r) => { const a = k.again; if (!a || !r) return ""; const last = r[records.key(a.field)]; return last && dates.valid(last) ? dates.add(last, Math.max(1, a.every || 7)) : ""; },
  // What a field holds, as it is shown in a row.
  shown: (f, v) => {
    if (v === "" || v == null || v === false) return "";
    if (f.kind === "date") return dates.valid(v) ? dates.name(v, { short: true }) : String(v);
    if (f.kind === "money") return `${f.unit || "$"}${Number(v).toFixed(2)}`;
    if (f.kind === "number") return `${Math.round(Number(v) * 100) / 100}${f.unit ? " " + f.unit : ""}`;
    if (f.kind === "stars") return `${Number(v)} of 5 stars`;
    if (f.kind === "yes or no") return f.name;
    return String(v);
  },
  all: (s, c, kind) => {
    const k = records.kind(c, kind), list = s[records.key(k.many)] || [], title = records.key(records.title(k).name), words = String(s.find || "").trim();
    const choice = (k.fields || []).find((f) => f.kind === "choice" && (f.choices || []).length), only = (s.only || {})[k.many];
    let out = list.filter((r) => !only || !choice || r[records.key(choice.name)] === only);
    if (words) out = out.filter((r) => (k.fields || []).some((f) => ["words", "long words", "choice", "link"].includes(f.kind) && search.score(words, String(r[records.key(f.name)] || "")) > 0));
    const by = (s.order || {})[k.many] || (k.again ? "due" : "newest");
    const key = (r) => (by === "due" ? records.due(k, r) || "9999" : by === "newest" ? -r.id : r[records.key(by)]);
    return out.slice().sort((a, b) => { const x = key(a), y = key(b); return typeof x === "number" && typeof y === "number" ? x - y : String(x ?? "").localeCompare(String(y ?? ""), undefined, { numeric: true }); });
  },
  // What is wrong with what is filled in, or "": what is needed is there, a number is a number, a day is a day.
  wrong: (s, k, values, program) => {
    for (const f of k.fields || []) {
      const v = values[records.key(f.name)], empty = v === undefined || v === null || String(v).trim() === "";
      if ((f.needed || f === records.title(k)) && empty && f.kind !== "yes or no") return `${f.name} is needed.`;
      if (!empty && ["number", "money", "stars"].includes(f.kind) && !Number.isFinite(Number(v))) return `${f.name} is a number.`;
      if (!empty && f.kind === "date" && !dates.valid(String(v))) return `${f.name} is a day, as 2026-11-23.`;
    }
    const said = program && program.checked ? program.checked(s, k.many, values) : "";
    return said ? String(said) : "";
  },
  step: (s, e, program) => {
    if (e.type !== "do" && e.type !== "input") return;
    const c = program.kept();
    const [name, rest] = String(e.name || "").split(/:(.*)/s), value = e.value;
    const at = (v) => { const [kind, id] = String(v || "").split(/:(.*)/s), k = records.kind(c, kind), list = s[records.key(k.many)] || []; return { k, list, r: list.find((r) => String(r.id) === id) }; };
    s.said = "";
    if (e.type === "input") {
      if (name === "field" && s.open) { const k = records.kind(c, s.open.kind), f = (k.fields || []).find((x) => records.key(x.name) === rest); s.open.values[rest] = f && ["number", "money", "stars"].includes(f.kind) && value !== "" ? Number(value) : value; s.open.wrong = ""; }
      else if (name === "find") s.find = String(value || "");
      else if (name === "order") s.order = { ...s.order, [rest]: String(value || "") };
      return;
    }
    if (name === "tab") { s.tab = String(value); s.find = ""; return; }
    if (name === "only") { const [kind, choice] = String(value || "").split(/:(.*)/s); s.only = { ...s.only, [kind]: choice || "" }; return; }
    if (name === "add") { const k = records.kind(c, value), values = {}; for (const f of k.fields || []) values[records.key(f.name)] = f.kind === "yes or no" ? false : f.kind === "date" && k.again && f.name === k.again.field ? dates.today() : ""; s.open = { kind: k.many, id: null, values, wrong: "" }; return; }
    if (name === "edit") { const { k, r } = at(value); if (r) s.open = { kind: k.many, id: r.id, values: { ...r }, wrong: "" }; return; }
    if (name === "cancel") { s.open = null; return; }
    if (name === "save" && s.open) {
      const k = records.kind(c, s.open.kind), list = s[records.key(k.many)], values = {};
      for (const f of k.fields || []) { const v = s.open.values[records.key(f.name)]; values[records.key(f.name)] = typeof v === "string" ? v.trim() : v ?? ""; }
      const wrong = records.wrong(s, k, values, program);
      if (wrong) { s.open.wrong = wrong; return; }
      const called = values[records.key(records.title(k).name)];
      if (s.open.id == null) { list.push({ id: s.next, ...values }); s.next += 1; s.said = `Added ${called}`; }
      else { const r = list.find((x) => x.id === s.open.id); if (r) Object.assign(r, values); s.said = `Saved ${called}`; }
      s.open = null; return;
    }
    if (name === "remove") { const { k, list, r } = at(value); if (r) { store.remove(list, r.id); s.said = `Removed ${r[records.key(records.title(k).name)]}`; } return; }
    if (name === "done") { const { k, r } = at(value); if (r && k.done) { const f = records.key(k.done); r[f] = !r[f]; } return; }
    if (name === "again") { const { k, r } = at(value); if (r && k.again) { r[records.key(k.again.field)] = dates.today(); s.said = `${k.again.says || "Done"}: ${r[records.key(records.title(k).name)]}`; } return; }
  },
  derived: (s, program) => {
    const out = {}, c = program.kept();
    for (const f of c.figures || []) {
      const k = records.kind(c, f.of), list = s[records.key(k.many)] || [], vals = list.map((r) => Number(r[records.key(f.field)])).filter(Number.isFinite);
      const how = f.how || "how many";
      out[f.label] = how === "how many" ? list.length : how === "how many done" ? list.filter((r) => k.done && r[records.key(k.done)]).length
        : how === "total" ? Math.round(vals.reduce((a, b) => a + b, 0) * 100) / 100 : how === "average" ? (vals.length ? Math.round((vals.reduce((a, b) => a + b, 0) / vals.length) * 10) / 10 : 0)
        : how === "most" ? (vals.length ? Math.max(...vals) : 0) : how === "least" ? (vals.length ? Math.min(...vals) : 0)
        : how === "due" ? list.filter((r) => { const d = records.due(k, r); return d && d <= dates.today(); }).length
        : how === "latest" ? (list.map((r) => r[records.key(f.field)]).filter((d) => dates.valid(String(d))).sort().pop() || "") : 0;
    }
    return out;
  },
  row: (s, ui, k, r, program) => {
    const key = `${k.many}:${r.id}`, title = records.title(k), called = r[records.key(title.name)];
    const rest = (k.fields || []).filter((f) => f !== title && !["long words", "choice", "yes or no"].includes(f.kind) && !(k.again && f.name === k.again.field)).map((f) => { const v = records.shown(f, r[records.key(f.name)]); return v ? `${f.name}: ${v}` : ""; }).filter(Boolean);
    const badges = (k.fields || []).filter((f) => (f.kind === "choice" && r[records.key(f.name)]) || (f.kind === "yes or no" && f.name !== k.done && r[records.key(f.name)])).map((f) => ui.badge(records.shown(f, r[records.key(f.name)])));
    const due = records.due(k, r), late = due ? dates.between(due, dates.today()) : 0;
    if (due) badges.push(ui.badge(late > 0 ? `${late} ${late === 1 ? "day" : "days"} late` : late === 0 ? "due today" : `due ${dates.ago(due)}`, late > 0 ? "bad" : late === 0 ? "warm" : ""));
    for (const [words, tone] of (program && program.noted ? program.noted(s, k.many, r) || [] : [])) badges.push(ui.badge(String(words), tone));
    const note = (k.fields || []).find((f) => f.kind === "long words" && r[records.key(f.name)]);
    return ui.row(
      ...(k.done ? [ui.toggle(k.done, "done", key, !!r[records.key(k.done)])] : []),
      ui.column(ui.heading(String(called)), ...(rest.length ? [ui.note(rest.join(" · "))] : []), ...(note ? [ui.note(String(r[records.key(note.name)]))] : [])),
      ...badges,
      // Done today already, it says so and is not pressed again.
      ...(k.again ? [ui.button(`${k.again.says || "Done"} today`, "again", key, { icon: "check", hint: `${k.again.says || "Done"} ${called} today`, disabled: r[records.key(k.again.field)] === dates.today() })] : []),
      ui.button("Edit", "edit", key, { icon: "edit", hint: `Edit ${called}` }),
      ui.button("Remove", "remove", key, { tone: "danger", icon: "trash", hint: `Remove ${called}` }));
  },
  form: (s, c, ui) => {
    const k = records.kind(c, s.open.kind), v = s.open.values, title = records.title(k), adding = s.open.id == null;
    const field = (f) => { const n = `field:${records.key(f.name)}`, x = v[records.key(f.name)], label = f.needed || f === title ? f.name : `${f.name} (if you like)`;
      if (f.kind === "long words") return ui.area(label, n, x, { rows: 3 });
      if (f.kind === "number" || f.kind === "money") return ui.number(f.unit ? `${label}, in ${f.unit}` : label, n, x, { min: 0, step: f.kind === "money" ? 0.01 : "any" });
      if (f.kind === "stars") return ui.select(label, n, x === "" ? "" : String(x), [["", "None yet"], ...[1, 2, 3, 4, 5].map((i) => [String(i), `${i} of 5 stars`])]);
      if (f.kind === "date") return ui.date(label, n, x);
      if (f.kind === "choice") return ui.select(label, n, x, [["", "Choose…"], ...(f.choices || [])]);
      if (f.kind === "yes or no") return ui.check(f.name, n, !!x);
      return ui.input(label, n, x, { placeholder: f === title ? `What the ${k.name.toLowerCase()} is called` : "", enter: f === title ? "save" : null, type: f.kind === "link" ? "url" : "text" }); };
    return ui.dialog(adding ? `Add a ${k.name.toLowerCase()}` : `Change ${v[records.key(title.name)] || k.name.toLowerCase()}`,
      ...(k.fields || []).map(field), ...(s.open.wrong ? [ui.badge(s.open.wrong, "bad")] : []),
      ui.row(ui.button("Cancel", "cancel"), ui.button(adding ? `Add ${k.name.toLowerCase()}` : "Save changes", "save", null, { tone: "primary", icon: adding ? "plus" : "check" })));
  },
  view: (s, ui, program) => {
    const c = program.kept(), kinds = records.kinds(c), shown = kinds.find((k) => k.many === s.tab) || kinds[0], figures = records.derived(s, program);
    const stats = (c.figures || []).map((f) => ui.stat(f.label, f.how === "latest" && figures[f.label] ? dates.ago(figures[f.label]) : figures[f.label]));
    const part = (k) => {
      const list = s[records.key(k.many)] || [], all = records.all(s, c, k.many), choice = (k.fields || []).find((f) => f.kind === "choice" && (f.choices || []).length), only = (s.only || {})[k.many] || "";
      const sorts = [...(k.again ? [["due", "When it is due"]] : []), ["newest", "Newest first"], ...(k.fields || []).filter((f) => !["long words", "yes or no"].includes(f.kind)).map((f) => [f.name, f.name])];
      return ui.card(
        ui.row(ui.heading(k.many), ui.badge(String(list.length)), ui.spacer(), ui.button(`Add ${k.name.toLowerCase()}`, "add", k.many, { tone: "primary", icon: "plus" })),
        ...(list.length >= 2 ? [ui.row(ui.input("Find", "find", s.find, { placeholder: `Find a ${k.name.toLowerCase()}` }), ui.select("Sort by", `order:${k.many}`, (s.order || {})[k.many] || sorts[0][0], sorts))] : []),
        ...(list.length >= 2 && choice ? [ui.row(ui.chip("All", "only", `${k.many}:`, !only), ...(choice.choices || []).map((c) => ui.chip(c, "only", `${k.many}:${c}`, only === c)))] : []),
        !list.length ? ui.empty(`No ${k.many.toLowerCase()} yet`, `Add your first with Add ${k.name.toLowerCase()}.`, k.icon || "list")
          : !all.length ? ui.empty("Nothing matches", "Clear what you are looking for to see them all.", "search")
          : ui.list(all, (r) => records.row(s, ui, k, r, program)));
    };
    return ui.column(
      ...(stats.length ? [ui.grid(...stats)] : []),
      ...(program && program.more ? [].concat(program.more(s, ui) || []) : []),
      ...(kinds.length > 1 ? [ui.tabs(kinds.map((k) => k.many), shown.many, "tab")] : []),
      ...(shown ? [part(shown)] : []),
      ...(s.open ? [records.form(s, c, ui)] : []),
      ui.toast(s.said, "good"));
  },
};
//? (() => { const c = { kinds: [{ name: "Plant", many: "Plants", fields: [{ name: "Name", kind: "words" }, { name: "Last watered", kind: "date" }], again: { field: "Last watered", every: 7, says: "Watered" } }] }, P = { kept: () => c }, s = records.begin(c); records.step(s, { type: "do", name: "add", value: "Plants" }, P); records.step(s, { type: "input", name: "field:name", value: "Fern" }, P); records.step(s, { type: "do", name: "save" }, P); return s.plants.length === 1 && s.plants[0].name === "Fern" && s.plants[0].id === 1 && s.plants[0].last_watered === dates.today() && records.due(records.kind(c, "Plants"), s.plants[0]) === dates.add(dates.today(), 7) && s.open === null; })()
//? (() => { const c = { kinds: [{ name: "Plant", many: "Plants", fields: [{ name: "Name", kind: "words" }] }] }, P = { kept: () => c }, s = records.begin(c); records.step(s, { type: "do", name: "add", value: "Plants" }, P); records.step(s, { type: "do", name: "save" }, P); return s.plants.length === 0 && s.open && s.open.wrong === "Name is needed."; })()
//? (() => { const c = { kinds: [{ name: "Film", many: "Films", fields: [{ name: "Title", kind: "words" }, { name: "Seen", kind: "yes or no" }], done: "Seen" }] }, P = { kept: () => c }, s = records.begin(c); for (const t of ["Alien", "Brazil"]) { records.step(s, { type: "do", name: "add", value: "Films" }, P); records.step(s, { type: "input", name: "field:title", value: t }, P); records.step(s, { type: "do", name: "save" }, P); } records.step(s, { type: "do", name: "remove", value: "Films:1" }, P); records.step(s, { type: "do", name: "add", value: "Films" }, P); records.step(s, { type: "input", name: "field:title", value: "Cube" }, P); records.step(s, { type: "do", name: "save" }, P); records.step(s, { type: "do", name: "done", value: "Films:3" }, P); return s.films.map((f) => f.id).join() === "2,3" && s.films[1].seen === true; })()
//? (() => { const c = { kinds: [{ name: "Run", many: "Runs", fields: [{ name: "Where", kind: "words" }, { name: "Distance", kind: "number", unit: "km" }] }], figures: [{ label: "Total", how: "total", of: "Runs", field: "Distance" }, { label: "Runs", how: "how many", of: "Runs" }] }, P = { kept: () => c }, s = records.begin(c); s.runs.push({ id: 1, where: "Park", distance: 5 }, { id: 2, where: "Hill", distance: 7.5 }); const d = records.derived(s, P); return d.Total === 12.5 && d.Runs === 2; })()
//? (() => { const c = { kinds: [{ name: "Book", many: "Books", fields: [{ name: "Title", kind: "words" }, { name: "Shelf", kind: "choice", choices: ["Reading", "Read"] }] }] }, P = { kept: () => c }, s = records.begin(c); s.books.push({ id: 1, title: "Dune", shelf: "Read" }, { id: 2, title: "Emma", shelf: "Reading" }, { id: 3, title: "Ulysses", shelf: "Read" }); records.step(s, { type: "do", name: "only", value: "Books:Read" }, P); const a = records.all(s, c, "Books").map((b) => b.title).join(); records.step(s, { type: "input", name: "find", value: "uly" }, P); return a === "Ulysses,Dune" && records.all(s, c, "Books").map((b) => b.title).join() === "Ulysses"; })()
