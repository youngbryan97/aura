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
  // How high what is far off stands at u (across, in its own lengths), as a share of how tall its layer is: rolling hills, long
  // dunes, peaks capped white, crags in steps, a low rim of craters, or mounds of rock and coral under water.
  FAR: { hills: (u, k) => 0.55 + 0.3 * Math.sin(u + k) + 0.15 * Math.sin(u * 2.7 + k * 3),
    dunes: (u, k) => { const v = u * 0.55 + k; return 0.42 + 0.3 * Math.sin(v + 0.35 * Math.sin(v)) + 0.06 * Math.sin(v * 2.3); },
    peaks: (u, k) => { const f = u * 1.25 + k, n = Math.floor(f), r = f - n, tall = 0.7 + 0.9 * scene.chance(n, k); return 0.15 + tall * 1.45 * (1 - Math.abs(2 * r - 1)) + 0.05 * Math.sin(u * 21 + k); },
    crags: (u, k) => { const f = u * 2 + k, n = Math.floor(f), r = f - n, a = 0.35 + 0.85 * scene.chance(n, k), b = 0.35 + 0.85 * scene.chance(n + 1, k), up = Math.max(0, Math.min(1, (r - 0.78) * 5)); return a + (b - a) * up * up * (3 - 2 * up) + 0.04 * Math.sin(u * 17 + k); },
    craters: (u, k) => 0.3 + 0.07 * Math.sin(u * 0.8 + k) + 0.3 * Math.max(0, Math.sin(u * 2.1 + k)) ** 9,
    reef: (u, k) => 0.3 + 0.55 * Math.abs(Math.sin(u * 1.05 + k)) ** 0.7 * (0.65 + 0.35 * Math.sin(u * 0.41 + k)) + 0.06 * Math.sin(u * 9 + k) },
  far: (s, g, o) => { const at = o.sky && typeof o.sky === "object" ? o.sky : scene.at(o.sky || "day"), sky = at.bottom, near = o.far || scene.shade((s.course.land || {}).top || "#6dbb4a", -0.3), shape = side.FAR[o.shape] ? o.shape : "hills", high = side.FAR[shape];
    scene.sky(g, { ...at, scroll: s.cam.x * 0.03 });
    g.screen((d) => { const x = d.ctx;
      for (let i = 0; i < 4; i++) { const colour = side.mix(sky, near, (i + 1) / 5), y0 = H * (0.42 + i * 0.075), tall = 70 - i * 9, k = 0.05 + i * 0.12, seed = 11 + i * 7;
        x.fillStyle = colour; x.beginPath(); x.moveTo(-4, H + 4);
        for (let a = -4; a <= W + 8; a += 6) { const u = (a + s.cam.x * k) / (260 - i * 35); x.lineTo(a, y0 - tall * high(u, seed)); }
        x.lineTo(W + 8, H + 4); x.closePath(); x.fill();
        // Peaks keep snow above a line; each nearer range a little less of it, and greyer for the air before it.
        if (shape === "peaks") { x.save(); x.clip(); x.fillStyle = side.mix(side.mix(colour, "#ffffff", 0.8), sky, 0.25 - i * 0.05); x.fillRect(0, 0, W, y0 - tall * (0.95 + i * 0.12)); x.restore(); }
        // The face of each peak or crag away from the light falls into shade, down every slope that faces away.
        if (shape === "peaks" || shape === "crags") { x.save(); x.clip(); x.globalAlpha = 0.18; x.fillStyle = scene.shade(colour, -0.5);
          for (let a = -4; a <= W + 8; a += 6) { const u = (a + s.cam.x * k) / (260 - i * 35), here = high(u, seed), next = high(u + 6 / (260 - i * 35), seed); if (next < here) x.fillRect(a, y0 - tall * here, 6, tall * here + 4); } x.restore(); x.globalAlpha = 1; }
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
    const held = e.held || {}, up = held.ArrowUp || held.w, down = held.ArrowDown || held.s, left = held.ArrowLeft || held.a, right = held.ArrowRight || held.d;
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
      const k = above.kind(s, o.name), d = above.stepOne(s, o, dt);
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
  // How one thing that moves about moves this moment: it chases round what stands, flees, or wanders; its distance from the player.
  stepOne: (s, o, dt) => {
    const p = s.player, k = above.kind(s, o.name), how = k.moves || "stays";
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
    return d;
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
    if (e.type === "key" && (e.key === "Space" || e.key === "ArrowUp" || e.key === "w")) { if (e.down) p.buffer = 0.13; p.held = !!e.down; }
    if (e.type !== "tick" || s.ended) return;
    let dt = e.dt;
    if (s.stop > 0) { s.stop -= dt; dt *= 0.08; }
    s.t += dt;
    const held = e.held || {}, dir = (held.ArrowRight || held.d ? 1 : 0) - (held.ArrowLeft || held.a ? 1 : 0);
    // On the ground it goes the way it is pressed at once; in the air it is steered more slowly, and where nothing is pressed it
    // keeps the way it jumped, so a run and a jump carry across a gap.
    const k = 1 - Math.exp(-(p.grounded ? 16 : dir ? 7 : 0.5) * dt); p.vx += (dir * p.speed - p.vx) * k;
    if (dir) p.face = dir;
    p.buffer = Math.max(0, p.buffer - dt);
    p.coyote = p.grounded ? 0.1 : Math.max(0, p.coyote - dt);
    if (p.buffer > 0 && (p.grounded || p.coyote > 0)) { p.vy = -Math.sqrt(2 * platforms.G * p.jump); p.grounded = false; p.coyote = 0; p.buffer = 0; p.squash = 1.3; play("jump"); }
    // Let go early, and the jump is cut short: how high is the player's.
    const g = platforms.G * (!p.grounded && p.vy < 0 && !p.held && !(held.Space || held.ArrowUp || held.w) ? 2.4 : 1);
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
//  needs: store, dates, search, quiz
//  The program's own functions, each a line: initial() { return records.begin(this.kept()); }  update(s, e) { records.step(s, e, this); }  view(s, ui) { return records.view(s, ui, this); }  derived(s) { return records.derived(s, this); }
//  kept() returns what is kept: { kinds: [{ name: "Plant", many: "Plants", icon, fields: [{ name: "Name", kind: "words|long words|number|money|date|choice|yes or no|stars|link", choices, needed, unit }], done: "the yes-or-no field that marks one finished", again: { field: "the date field it is done on", every: days, or the number field that holds each one's pace, days_each: how many days one of that pace is (7 for weeks), says: "Watered" }, practise: { ask: "the field shown", answer: "the field to be given" } }], figures: [{ label, how: "how many|how many done|total|average|most|least|latest|due", of: "Plants", field }] }
//  Each kind is a list of its own in the state, by its many name ("plants"), each record with an id never had before and its fields by their names ("last_watered"). What each is called is its first words field, and it is needed. Adding and changing is in a form over everything: Cancel leaves it as it was, Enter in its first field saves, and what is wrong is said beside it. A record's row shows what it is called, the rest of it in a line under that, its choices as badges, a tick for done, when it is next due and a button to do it again, and Edit and Remove. Find, sort and the chips of its first choice are there once there are two to find among. Figures stand above the lists. Where there is nothing yet, it says so, with the button that adds one.
//  A kind with practise is practised: what is due first (spaced as each was known: again tomorrow where it was missed, further off each time it was known), the field asked shown large, the answer typed, Enter or Check to mark it (case, accents and stops aside), Next, and how many were right and missed.
//  Where it happens the program's own noted(s, many, record) -> [[words, "good|bad|warm"]] adds badges to a row; more(s, ui) -> parts shown above the lists; checked(s, many, values) -> words saying why it cannot be kept, or "". many is the many name of the record's kind: "Plants".
//  What is kept is read from the program each time, and never kept in the state: a program changed is not used as it was.
//  records.key(name) -> the name a field or a list goes by in the state; records.all(s, c, kind) -> the records of a kind, found, chosen and sorted as shown, c being what is kept; records.due(kind, record) -> the day it is next due, or ""
const records = {
  key: (name) => String(name || "").trim().toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "") || "it",
  kinds: (c) => (c && c.kinds) || [],
  kind: (c, name) => records.kinds(c).find((k) => k.name === name || k.many === name || records.key(k.many) === records.key(name)) || records.kinds(c)[0],
  // What each is called: its first words field.
  title: (k) => (k.fields || []).find((f) => f.kind === "words") || (k.fields || [])[0] || { name: "Name", kind: "words" },
  // The least a field holds, where there is one: what its form says, and what saving it holds to.
  least: (f) => (f.kind === "number" || f.kind === "money" ? 0 : null),
  // What of its state is only where the person is looking: Undo never steps back through it.
  looking: ["open", "find", "order", "only", "tab", "said"],
  begin: (c) => {
    const s = { next: 1, open: null, find: "", order: {}, only: {}, tab: ((c.kinds || [])[0] || {}).many || "", said: "" };
    for (const k of c.kinds || []) s[records.key(k.many)] = [];
    return s;
  },
  due: (k, r) => { const a = k.again; if (!a || !r) return ""; const last = r[records.key(a.field)], every = typeof a.every === "string" ? Number(r[records.key(a.every)]) * (a.days_each || 1) : a.every || 7;
    return last && dates.valid(last) && Number.isFinite(every) && every > 0 ? dates.add(last, Math.max(1, Math.round(every))) : ""; },
  // A field that points at other things kept: "one Guest" or "many Guests", the kind it points at, and whether one or many.
  points: (c, f) => { const m = /^(one|many) (.+)$/.exec(String((f && f.kind) || "")); if (!m || m[2] === "words") return null; const k = records.kinds(c).find((x) => x.name === m[2] || x.many === m[2]); return k ? { k, many: m[1] === "many" } : null; },
  // What a field holds where it points at other things: what each is called, in place of its id.
  named: (s, c, f, v) => { const p = records.points(c, f); if (!p) return v; const list = s[records.key(p.k.many)] || [], title = records.key(records.title(p.k).name), name = (id) => { const r = list.find((x) => String(x.id) === String(id)); return r ? r[title] : ""; };
    return p.many ? [].concat(v ?? []).map(name).filter(Boolean) : name(v); },
  // What a field holds, as it is shown in a row.
  shown: (f, v) => {
    if (Array.isArray(v)) return v.filter((x) => x !== "" && x != null).join(", ");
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
      if (!empty && records.least(f) !== null && Number(v) < records.least(f)) return `${f.name} is no less than ${records.least(f)}.`;
      if (!empty && f.kind === "date" && !dates.valid(String(v))) return `${f.name} is a day, as 2026-11-23.`;
    }
    const said = program && program.checked ? program.checked(s, k.many, values) : "";
    return said ? String(said) : "";
  },
  // practise: whether a record is due to be practised today, and the one to practise next: what is due, soonest first, then
  // what was never practised; with all, every one by how long ago it was.
  owed: (r) => !r._practice || !r._practice.due || r._practice.due <= dates.today(),
  nextUp: (s, k, all) => { const list = (s[records.key(k.many)] || []).filter((r) => all || records.owed(r)), had = s.practise && s.practise.id;
    const order = list.slice().sort((a, b) => String((a._practice || {}).due || "").localeCompare(String((b._practice || {}).due || "")) || a.id - b.id);
    return order.find((r) => r.id !== had) || order[0] || null; },
  step: (s, e, program) => {
    if (e.type !== "do" && e.type !== "input") return;
    const c = program.kept();
    s.said = "";
    if (e.type === "input" && e.name === "said" && s.practise) { s.practise.said = String(e.value ?? ""); return; }
    if (e.type === "do" && ["practise", "check", "next", "stop"].includes(e.name)) {
      if (e.name === "stop") { s.practise = null; return; }
      if (e.name === "practise") { const [kind, how] = String(e.value || "").split(":"), k = records.kind(c, kind), r = records.nextUp({ ...s, practise: null }, k, how === "all");
        s.practise = { kind: k.many, id: r ? r.id : null, said: "", checked: null, right: 0, wrong: 0, all: how === "all" }; s.open = null; return; }
      const p = s.practise; if (!p) return;
      const k = records.kind(c, p.kind), r = (s[records.key(k.many)] || []).find((x) => x.id === p.id), how = k.practise || {};
      if (e.name === "check" && r && p.checked == null) {
        const right = quiz.same(p.said, r[records.key(how.answer)] ?? ""), next = quiz.due(r._practice || {}, right ? 5 : 1, 0);
        r._practice = { ease: next.ease, n: next.n, every: next.every, due: dates.add(dates.today(), next.every) };
        p.checked = right; if (right) { p.right += 1; play("chime", 1 + 0.05 * Math.min(p.right, 12)); } else { p.wrong += 1; play("hit"); }
        return;
      }
      // What was answered is no longer due today, so what comes next is the next that is; with none, practising says so.
      if (e.name === "next") { const n = records.nextUp(s, k, p.all); p.id = n ? n.id : null; p.said = ""; p.checked = null; }
      return;
    }
    const [name, rest] = String(e.name || "").split(/:(.*)/s), value = e.value;
    const at = (v) => { const [kind, id] = String(v || "").split(/:(.*)/s), k = records.kind(c, kind), list = s[records.key(k.many)] || []; return { k, list, r: list.find((r) => String(r.id) === id) }; };
    s.said = "";
    if (e.type === "input") {
      if (name === "field" && s.open && /:/.test(rest)) { const [fk, id] = rest.split(":"), held = [].concat(s.open.values[fk] ?? []).filter((x) => x !== "").map(Number); s.open.values[fk] = value ? [...new Set([...held, Number(id)])] : held.filter((x) => x !== Number(id)); s.open.wrong = ""; return; }
      if (name === "field" && s.open) { const k = records.kind(c, s.open.kind), f = (k.fields || []).find((x) => records.key(x.name) === rest); s.open.values[rest] = f && ["number", "money", "stars"].includes(f.kind) && value !== "" ? Number(value) : value; s.open.wrong = ""; }
      else if (name === "find") s.find = String(value || "");
      else if (name === "order") s.order = { ...s.order, [rest]: String(value || "") };
      return;
    }
    if (name === "tab") { s.tab = String(value); s.find = ""; return; }
    if (name === "only") { const [kind, choice] = String(value || "").split(/:(.*)/s); s.only = { ...s.only, [kind]: choice || "" }; return; }
    if (name === "add") { const k = records.kind(c, value), values = {}; for (const f of k.fields || []) values[records.key(f.name)] = f.kind === "yes or no" ? false : f.kind === "many words" || (records.points(c, f) || {}).many ? [] : f.kind === "date" && k.again && f.name === k.again.field ? dates.today() : ""; s.open = { kind: k.many, id: null, values, wrong: "" }; return; }
    if (name === "edit") { const { k, r } = at(value); if (r) s.open = { kind: k.many, id: r.id, values: { ...r }, wrong: "" }; return; }
    if (name === "cancel") { s.open = null; return; }
    if (name === "save" && s.open) {
      const k = records.kind(c, s.open.kind), list = s[records.key(k.many)], values = {};
      for (const f of k.fields || []) { const v = s.open.values[records.key(f.name)], p = records.points(c, f);
        values[records.key(f.name)] = f.kind === "many words" ? (Array.isArray(v) ? v : String(v ?? "").split(",").map((x) => x.trim()).filter(Boolean))
          : p && p.many ? [].concat(v ?? []).filter((x) => x !== "").map(Number) : p ? (v === "" || v == null ? "" : Number(v)) : typeof v === "string" ? v.trim() : v ?? ""; }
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
    const rest = (k.fields || []).filter((f) => f !== title && !["long words", "choice", "yes or no"].includes(f.kind) && !(k.again && f.name === k.again.field)).map((f) => { const v = records.shown(f, records.named(s, program ? program.kept() : {}, f, r[records.key(f.name)])); return v ? `${f.name}: ${v}` : ""; }).filter(Boolean);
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
      if (f.kind === "number" || f.kind === "money") return ui.number(f.unit ? `${label}, in ${f.unit}` : label, n, x, { min: records.least(f), step: f.kind === "money" ? 0.01 : "any" });
      if (f.kind === "stars") return ui.select(label, n, x === "" ? "" : String(x), [["", "None yet"], ...[1, 2, 3, 4, 5].map((i) => [String(i), `${i} of 5 stars`])]);
      if (f.kind === "date") return ui.date(label, n, x);
      if (f.kind === "choice") return ui.select(label, n, x, [["", "Choose…"], ...(f.choices || [])]);
      if (f.kind === "yes or no") return ui.check(f.name, n, !!x);
      const p = records.points(c, f);
      if (p) { const them = s[records.key(p.k.many)] || [], t = records.key(records.title(p.k).name);
        if (!p.many) return ui.select(label, n, x === "" || x == null ? "" : String(x), [["", "Choose…"], ...them.map((r) => [String(r.id), String(r[t])])]);
        return ui.column(ui.note(label), ...(them.length ? them.map((r) => ui.check(String(r[t]), `${n}:${r.id}`, [].concat(x ?? []).map(String).includes(String(r.id)))) : [ui.note(`No ${p.k.many.toLowerCase()} yet`)])); }
      if (f.kind === "many words") return ui.input(`${label}, with commas between`, n, Array.isArray(x) ? x.join(", ") : x);
      return ui.input(label, n, x, { placeholder: f === title ? `What the ${k.name.toLowerCase()} is called` : "", enter: f === title ? "save" : null, type: f.kind === "link" ? "url" : "text" }); };
    return ui.dialog(adding ? `Add a ${k.name.toLowerCase()}` : `Change ${v[records.key(title.name)] || k.name.toLowerCase()}`,
      ...(k.fields || []).map(field), ...(s.open.wrong ? [ui.badge(s.open.wrong, "bad")] : []),
      ui.row(ui.button("Cancel", "cancel"), ui.button(adding ? `Add ${k.name.toLowerCase()}` : "Save changes", "save", null, { tone: "primary", icon: adding ? "plus" : "check" })));
  },
  practising: (s, c, ui) => {
    const p = s.practise, k = records.kind(c, p.kind), how = k.practise || {}, r = (s[records.key(k.many)] || []).find((x) => x.id === p.id);
    const owed = (s[records.key(k.many)] || []).filter(records.owed).length, said = `${p.right} right \u00b7 ${p.wrong} missed \u00b7 ${owed} due`;
    if (!r) return ui.card(ui.row(ui.heading(`Practise ${k.many.toLowerCase()}`), ui.spacer(), ui.button("Stop", "stop", null, { icon: "close" })), ui.note(said),
      ui.empty(p.all ? `No ${k.many.toLowerCase()} to practise` : "Nothing is due to practise", p.all ? `Add some with Add ${k.name.toLowerCase()}.` : "Practise them all again, or come back when some are due.", "check"),
      ...(p.all ? [] : [ui.row(ui.button("Practise all", "practise", `${k.many}:all`, { tone: "primary", icon: "play" }))]));
    const answer = r[records.key(how.answer)];
    return ui.card(
      ui.row(ui.heading(`Practise ${k.many.toLowerCase()}`), ui.spacer(), ui.button("Stop", "stop", null, { icon: "close" })), ui.note(said),
      ui.note(how.ask), ui.big(String(r[records.key(how.ask)] ?? "")),
      ui.input(how.answer, "said", p.said, { placeholder: `The ${String(how.answer).toLowerCase()}`, enter: p.checked == null ? "check" : "next" }),
      ...(p.checked == null ? [] : [ui.badge(p.checked ? "Right" : `Not quite: ${answer}`, p.checked ? "good" : "bad")]),
      ui.row(p.checked == null ? ui.button("Check", "check", null, { tone: "primary", icon: "check" }) : ui.button("Next", "next", null, { tone: "primary", icon: "arrow-right" })));
  },
  view: (s, ui, program) => {
    const c = program.kept(), kinds = records.kinds(c), shown = kinds.find((k) => k.many === s.tab) || kinds[0], figures = records.derived(s, program);
    const stats = (c.figures || []).map((f) => ui.stat(f.label, f.how === "latest" && figures[f.label] ? dates.ago(figures[f.label]) : figures[f.label]));
    const part = (k) => {
      const list = s[records.key(k.many)] || [], all = records.all(s, c, k.many), choice = (k.fields || []).find((f) => f.kind === "choice" && (f.choices || []).length), only = (s.only || {})[k.many] || "";
      const sorts = [...(k.again ? [["due", "When it is due"]] : []), ["newest", "Newest first"], ...(k.fields || []).filter((f) => !["long words", "yes or no"].includes(f.kind)).map((f) => [f.name, f.name])];
      return ui.card(
        ui.row(ui.heading(k.many), ui.badge(String(list.length)), ui.spacer(), ...(k.practise && list.length ? [ui.button("Practise", "practise", k.many, { icon: "play" })] : []),
          ui.button(`Add ${k.name.toLowerCase()}`, "add", k.many, { tone: "primary", icon: "plus" })),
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
      ...(s.practise ? [records.practising(s, c, ui)] : shown ? [part(shown)] : []),
      ...(s.open ? [records.form(s, c, ui)] : []),
      ui.toast(s.said, "good"));
  },
};
//? (() => { const c = { kinds: [{ name: "Plant", many: "Plants", fields: [{ name: "Name", kind: "words" }, { name: "Last watered", kind: "date" }], again: { field: "Last watered", every: 7, says: "Watered" } }] }, P = { kept: () => c }, s = records.begin(c); records.step(s, { type: "do", name: "add", value: "Plants" }, P); records.step(s, { type: "input", name: "field:name", value: "Fern" }, P); records.step(s, { type: "do", name: "save" }, P); return s.plants.length === 1 && s.plants[0].name === "Fern" && s.plants[0].id === 1 && s.plants[0].last_watered === dates.today() && records.due(records.kind(c, "Plants"), s.plants[0]) === dates.add(dates.today(), 7) && s.open === null; })()
//? (() => { const k = { name: "Plant", many: "Plants", fields: [{ name: "Name", kind: "words" }, { name: "Last watered", kind: "date" }, { name: "Every", kind: "number" }], again: { field: "Last watered", every: "Every", says: "Watered" } }; return records.due(k, { last_watered: "2026-12-01", every: 3 }) === "2026-12-04" && records.due(k, { last_watered: "2026-12-01", every: "" }) === "" && records.due({ ...k, again: { ...k.again, days_each: 7 } }, { last_watered: "2026-12-01", every: 2 }) === "2026-12-15"; })()
//? (() => { const c = { kinds: [{ name: "Plant", many: "Plants", fields: [{ name: "Name", kind: "words" }] }] }, P = { kept: () => c }, s = records.begin(c); records.step(s, { type: "do", name: "add", value: "Plants" }, P); records.step(s, { type: "do", name: "save" }, P); return s.plants.length === 0 && s.open && s.open.wrong === "Name is needed."; })()
//? (() => { const c = { kinds: [{ name: "Film", many: "Films", fields: [{ name: "Title", kind: "words" }, { name: "Seen", kind: "yes or no" }], done: "Seen" }] }, P = { kept: () => c }, s = records.begin(c); for (const t of ["Alien", "Brazil"]) { records.step(s, { type: "do", name: "add", value: "Films" }, P); records.step(s, { type: "input", name: "field:title", value: t }, P); records.step(s, { type: "do", name: "save" }, P); } records.step(s, { type: "do", name: "remove", value: "Films:1" }, P); records.step(s, { type: "do", name: "add", value: "Films" }, P); records.step(s, { type: "input", name: "field:title", value: "Cube" }, P); records.step(s, { type: "do", name: "save" }, P); records.step(s, { type: "do", name: "done", value: "Films:3" }, P); return s.films.map((f) => f.id).join() === "2,3" && s.films[1].seen === true; })()
//? (() => { const c = { kinds: [{ name: "Run", many: "Runs", fields: [{ name: "Where", kind: "words" }, { name: "Distance", kind: "number", unit: "km" }] }], figures: [{ label: "Total", how: "total", of: "Runs", field: "Distance" }, { label: "Runs", how: "how many", of: "Runs" }] }, P = { kept: () => c }, s = records.begin(c); s.runs.push({ id: 1, where: "Park", distance: 5 }, { id: 2, where: "Hill", distance: 7.5 }); const d = records.derived(s, P); return d.Total === 12.5 && d.Runs === 2; })()
//? (() => { const c = { kinds: [{ name: "Word", many: "Words", fields: [{ name: "Spanish", kind: "words" }, { name: "English", kind: "words" }], practise: { ask: "Spanish", answer: "English" } }] }, P = { kept: () => c }, s = records.begin(c); s.words.push({ id: 1, spanish: "gato", english: "cat" }, { id: 2, spanish: "perro", english: "dog" }); records.step(s, { type: "do", name: "practise", value: "Words" }, P); const first = s.practise.id; records.step(s, { type: "input", name: "said", value: "Cat!" }, P); records.step(s, { type: "do", name: "check" }, P); const ok = s.practise.checked === true && s.words[0]._practice.due === dates.add(dates.today(), 1); records.step(s, { type: "do", name: "next" }, P); records.step(s, { type: "input", name: "said", value: "cow" }, P); records.step(s, { type: "do", name: "check" }, P); return first === 1 && ok && s.practise.id === 2 && s.practise.checked === false && s.practise.right === 1 && s.practise.wrong === 1; })()
//? (() => { const c = { kinds: [{ name: "Book", many: "Books", fields: [{ name: "Title", kind: "words" }, { name: "Shelf", kind: "choice", choices: ["Reading", "Read"] }] }] }, P = { kept: () => c }, s = records.begin(c); s.books.push({ id: 1, title: "Dune", shelf: "Read" }, { id: 2, title: "Emma", shelf: "Reading" }, { id: 3, title: "Ulysses", shelf: "Read" }); records.step(s, { type: "do", name: "only", value: "Books:Read" }, P); const a = records.all(s, c, "Books").map((b) => b.title).join(); records.step(s, { type: "input", name: "find", value: "uly" }, P); return a === "Ulysses,Dune" && records.all(s, c, "Books").map((b) => b.title).join() === "Ulysses"; })()

//# board: a whole game on a board of squares: turning over cards to find pairs, sliding tiles to join equal ones, swapping to line up three, or lining up against a rival. The program says which and what is on it; how it is laid out, moves, sounds, is won and is drawn is this piece's
//  needs: scene, particles, ease, figures, light, rival
//  The program's own functions, each a line: initial() { return board.begin(this.course()); }  update(s, e) { board.step(s, e, this); }  draw(s, g) { board.draw(s, g, this); }  score(s) { return s.score; }  over(s) { return board.over(s); }  hud(s) { return board.hud(s); }
//  course() returns what it is: { game: "pairs|merge|three|line", columns, rows, faces: ["picture or figure names", ...] (what is on the cards or tiles), worth, moves (how many it may take; 0 for no end), time (seconds; 0 for none), goal (the score that wins; for merge, the tile that wins), line (for line: how many in a row win), drop (for line: a counter falls to the lowest free square), table: "#rrggbb" (what the board stands on) }
//  pairs: every face is on two cards, face down; two turned that are alike stay found, two that are not turn back. merge: arrow keys (or a swipe) slide every tile, and two equal that meet become one of both. three: a square chosen and then one beside it change places, kept only where that lines up three or more alike, which go, and what is above falls. line: the player and a rival who looks ahead take turns, and the first with a line wins.
//  Each square is pressed with the pointer; what moves is eased there, what goes pops, a find or a line chimes higher as a run goes on, and a run of finds counts for more.
//  Where it happens the program's own collected(s, what) is called, if it has it.
//  The program also says where pressing does something: targets(s) { return board.targets(s); }
//  board.at(s, x, y) -> {c, r} the square under a point on the view, or null; board.free(s) -> the squares a move can be made on; board.targets(s) -> [{x, y}] where pressing does something now
const board = {
  // The kit's own faces, each still and unlike the rest.
  FACES: ["gem", "heart", "star", "apple", "key", "bell", "flower", "mushroom", "shell", "crown", "potion", "egg", "book", "cup", "bread", "moon"],
  layout: (s) => { const c = s.cols, r = s.rows, cell = Math.floor(Math.min((W - 80) / c, (H - 90) / r)); return { cell, x0: (W - cell * c) / 2, y0: (H - cell * r) / 2 + 12 }; },
  at: (s, x, y) => { const L = board.layout(s), c = Math.floor((x - L.x0) / L.cell), r = Math.floor((y - L.y0) / L.cell); return c >= 0 && r >= 0 && c < s.cols && r < s.rows ? { c, r } : null; },
  centre: (s, c, r) => { const L = board.layout(s); return { x: L.x0 + (c + 0.5) * L.cell, y: L.y0 + (r + 0.5) * L.cell }; },
  begin: (o) => {
    const game = o.game || "pairs", faces = (o.faces && o.faces.length ? o.faces : board.FACES).slice(0, 16);
    // Cards may stand two rows deep; a board slid, lined up or played on has room for a line of three at least.
    const least = game === "pairs" ? 2 : 3;
    let cols = Math.max(least, Math.min(10, o.columns || (game === "merge" ? 4 : game === "line" ? 3 : game === "three" ? 7 : 4)));
    let rows = Math.max(least, Math.min(8, o.rows || (game === "merge" ? 4 : game === "line" ? 3 : game === "three" ? 7 : 4)));
    if (game === "pairs") { while (cols * rows > 32) rows > 2 ? rows-- : cols--; if ((cols * rows) % 2) rows += rows < 8 ? 1 : -1; }
    if (game === "merge") rows = cols;
    // As many faces as there are to tell apart: where fewer are named, the rest are the kit's own figures, so no two kinds look alike.
    const enough = (n) => [...faces, ...board.FACES.filter((f) => !faces.includes(f))].slice(0, Math.max(n, faces.length));
    const s = { course: o, game, cols, rows, faces: game === "pairs" ? enough((cols * rows) / 2) : game === "three" ? enough(Math.max(4, Math.min(7, faces.length))) : faces, score: 0, moves: 0, ended: null, t: 0, streak: 0, ids: 0, sparks: [], texts: [], pick: null, wait: 0, shake: 0, turn: "you", last: null };
    if (game === "pairs") {
      const need = (cols * rows) / 2, deck = []; for (let i = 0; i < need; i++) deck.push(s.faces[i % s.faces.length], s.faces[i % s.faces.length]);
      s.cards = shuffle(deck).map((face, i) => ({ id: s.ids++, face, c: i % cols, r: Math.floor(i / cols), up: 0, open: false, found: false }));
      s.found = 0;
    } else if (game === "merge") { s.tiles = []; board.spawn(s); board.spawn(s); }
    else if (game === "three") { s.kinds = Math.max(4, Math.min(7, s.faces.length)); s.tiles = []; board.fill(s); }
    else { s.cells = Array.from({ length: rows }, () => Array(cols).fill(0)); s.line = Math.max(3, Math.min(Math.max(cols, rows), o.line || 3));
      // The rival is as strong as it can be while the game can still be won: worked out exactly where the board is small enough.
      s.depth = o.depth || board.strongestBeatable(s); }
    return s;
  },
  // merge: a new tile in a free square, mostly the least there is.
  spawn: (s) => { const free = []; for (let r = 0; r < s.rows; r++) for (let c = 0; c < s.cols; c++) if (!s.tiles.some((t) => t.c === c && t.r === r)) free.push({ c, r }); if (!free.length) return; const at = pick(free); s.tiles.push({ id: s.ids++, c: at.c, r: at.r, v: rnd() < 0.9 ? 2 : 4, fc: at.c, fr: at.r, moved: 0, born: 0 }); },
  // three: the board filled so that nothing lines up yet.
  fill: (s) => { for (let r = 0; r < s.rows; r++) for (let c = 0; c < s.cols; c++) { let k, tries = 0; do { k = int(0, s.kinds - 1); tries++; } while (tries < 20 && ((c > 1 && board.kindAt(s, c - 1, r) === k && board.kindAt(s, c - 2, r) === k) || (r > 1 && board.kindAt(s, c, r - 1) === k && board.kindAt(s, c, r - 2) === k))); s.tiles.push({ id: s.ids++, c, r, k, fr: r - s.rows, moved: 0, born: 1 }); } },
  // three: the board as rows of kinds (-1 where nothing is), and whether a square is in a line of three or more there.
  grid: (s) => { const g = Array.from({ length: s.rows }, () => Array(s.cols).fill(-1)); for (const t of s.tiles) if (t.r >= 0 && t.r < s.rows && t.c >= 0 && t.c < s.cols) g[t.r][t.c] = t.k; return g; },
  inLine: (g, c, r) => { const k = (g[r] || [])[c]; if (k == null || k < 0) return false; for (const [dc, dr] of [[1, 0], [0, 1]]) { let n = 1; for (let i = 1; (g[r + dr * i] || [])[c + dc * i] === k; i++) n++; for (let i = 1; (g[r - dr * i] || [])[c - dc * i] === k; i++) n++; if (n >= 3) return true; } return false; },
  // three: every swap of two squares side by side that lines up three or more, as [[a, b]]; each is tried where it changes.
  swaps: (s) => { const g = board.grid(s), at = new Map(s.tiles.map((t) => [`${t.c},${t.r}`, t])), out = [];
    for (const t of s.tiles) for (const [dc, dr] of [[1, 0], [0, 1]]) { const o = at.get(`${t.c + dc},${t.r + dr}`); if (!o || o.k === t.k) continue; g[t.r][t.c] = o.k; g[o.r][o.c] = t.k; if (board.inLine(g, t.c, t.r) || board.inLine(g, o.c, o.r)) out.push([t, o]); g[t.r][t.c] = t.k; g[o.r][o.c] = o.k; }
    return out; },
  kindAt: (s, c, r) => { const t = s.tiles.find((x) => x.c === c && x.r === r); return t ? t.k : -1; },
  lined: (s) => { const out = new Set(), g = board.grid(s); for (let r = 0; r < s.rows; r++) for (let c = 0; c < s.cols; c++) { const k = g[r][c]; if (k < 0) continue; for (const [dc, dr] of [[1, 0], [0, 1]]) { let n = 1; while ((g[r + dr * n] || [])[c + dc * n] === k) n++; if (n >= 3) for (let i = 0; i < n; i++) out.add(`${c + dc * i},${r + dr * i}`); } } return out; },
  // three: what lines up goes, what is above falls, and the top is filled; again while anything lines up.
  settle: (s, program) => {
    let runs = 0;
    for (;;) {
      const gone = board.lined(s); if (!gone.size) break; runs++;
      s.streak += 1; const worth = gone.size * (s.course.worth || 10) * Math.min(4, runs); s.score += worth; play("chime", 1 + 0.06 * Math.min(runs + s.streak, 12));
      for (const key of gone) { const [c, r] = key.split(",").map(Number), at = board.centre(s, c, r); particles.burst(s.sparks, at.x, at.y, { n: 6, speed: 140, life: 0.45, color: "#ffe08a", size: 3, gravity: 300 }); }
      const first = [...gone][0].split(",").map(Number), at = board.centre(s, first[0], first[1]); s.texts.push({ x: at.x, y: at.y, words: `+${worth}${runs > 1 ? `  ×${runs}` : ""}`, life: 0.9 });
      s.tiles = s.tiles.filter((t) => !gone.has(`${t.c},${t.r}`));
      for (let c = 0; c < s.cols; c++) { const col = s.tiles.filter((t) => t.c === c).sort((a, b) => b.r - a.r); let r = s.rows - 1; for (const t of col) { if (t.r !== r) { t.fr = t.r; t.r = r; t.moved = 0; } r--; } for (let n = 0; r >= 0; r--, n++) s.tiles.push({ id: s.ids++, c, r, k: int(0, s.kinds - 1), fr: -1 - n, moved: 0, born: 1 }); }
      if (program && program.collected) program.collected(s, { name: "line", n: gone.size });
    }
    return runs;
  },
  // merge: every tile slid one way as far as it goes, two equal that meet made one.
  slide: (s, dc, dr, program) => {
    let moved = false, got = 0; const order = s.tiles.slice().sort((a, b) => (dc ? (b.c - a.c) * dc : (b.r - a.r) * dr)), joined = new Set();
    for (const t of order) { t.fc = t.c; t.fr = t.r; t.moved = 0; }
    for (const t of order) {
      if (t.gone) continue;
      let c = t.c, r = t.r;
      for (;;) { const nc = c + dc, nr = r + dr; if (nc < 0 || nr < 0 || nc >= s.cols || nr >= s.rows) break; const o = s.tiles.find((x) => !x.gone && x !== t && x.c === nc && x.r === nr); if (o) { if (o.v === t.v && !joined.has(o.id)) { t.gone = true; o.v *= 2; o.born = 0.01; joined.add(o.id); got += o.v; c = nc; r = nr; moved = true; } break; } c = nc; r = nr; }
      if (!t.gone && (c !== t.c || r !== t.r)) { t.c = c; t.r = r; moved = true; }
      if (t.gone) { t.c = c; t.r = r; }
    }
    if (!moved) return false;
    s.tiles = s.tiles.filter((t) => !t.gone);
    if (got) { s.streak += 1; s.score += got; play("chime", 1 + 0.05 * Math.min(Math.log2(got), 12)); const top = s.tiles.reduce((a, b) => (b.v > a.v ? b : a)), at = board.centre(s, top.c, top.r); particles.burst(s.sparks, at.x, at.y, { n: 10, speed: 150, life: 0.45, color: "#ffe08a", size: 3, gravity: 0 }); if (program && program.collected) program.collected(s, { name: "joined", worth: got }); }
    else { s.streak = 0; play("step"); }
    board.spawn(s); s.moves += 1;
    return true;
  },
  stuck: (s) => s.tiles.length >= s.cols * s.rows && !s.tiles.some((t) => s.tiles.some((o) => o !== t && o.v === t.v && Math.abs(o.c - t.c) + Math.abs(o.r - t.r) === 1)),
  // line: the rules the rival plays by, which change nothing they are given.
  rules: (s) => ({ side: (x) => x.turn, over: (x) => !!board.won(x) || board.free(x).length === 0, moves: (x) => board.free(x),
    play: (x, m) => { const y = { ...x, cells: x.cells.map((row) => row.slice()), turn: x.turn === "you" ? "rival" : "you" }; y.cells[m.r][m.c] = x.turn === "you" ? 1 : 2; return y; },
    worth: (x, side) => { const w = board.won(x); return w ? (w === side ? 1000 : -1000) : 0; } }),
  // Whether the player, to move, has a way of playing that wins against the rival looking ``depth`` moves ahead: every move of
  // the player's tried, the rival's reply its own, worked out exactly. A position worked out is kept by what is on the board,
  // so another way to it is not worked out again; null where more positions than ``most`` would have to be worked out.
  beatable: (s, depth, most = 20000) => {
    const known = new Map(); let looked = 0;
    const win = (x) => { const key = x.cells.map((r) => r.join("")).join("/"); if (known.has(key)) return known.get(key); if (++looked > most) throw new Error("too many");
      let found = false;
      for (const m of board.free(x)) { const after = board.rules(x).play(x, m);
        if (board.won(after) === "you") { found = true; break; }
        if (!board.free(after).length || board.won(after)) continue;
        const reply = rival.best(after, board.rules(after), depth); if (!reply) continue;
        const next = board.rules(after).play(after, reply);
        if (board.won(next) === "rival" || !board.free(next).length) continue;
        if (win(next)) { found = true; break; } }
      known.set(key, found); return found; };
    try { return win({ ...s, turn: "you", cells: s.cells.map((r) => r.slice()) }); } catch (e) { return null; }
  },
  // The most the rival looks ahead while the game can still be won, and while a move of its takes no longer than a frame
  // (a move longer than that holds the whole picture still while it is thought); where that cannot be worked out, four moves.
  strongestBeatable: (s) => {
    if (s.cols * s.rows > 16) return 4;
    const opening = { ...s, turn: "rival", cells: s.cells.map((r) => r.slice()) }, mid = board.free(opening)[Math.floor(board.free(opening).length / 2)];
    if (mid) opening.cells[mid.r][mid.c] = 1;
    let best = 1;
    for (let d = 1; d <= s.cols * s.rows; d++) {
      const at = performance.now(); rival.best(opening, board.rules(opening), d);
      if (d > 1 && performance.now() - at > 1000 / 60) break;
      const can = board.beatable(s, d); if (can === null) return best; if (can) best = d; else break;
    }
    return best;
  },
  free: (s) => { const out = []; for (let c = 0; c < s.cols; c++) for (let r = s.rows - 1; r >= 0; r--) { if (s.cells[r][c]) continue; out.push({ c, r }); if (s.course.drop) break; } return s.course.drop ? out : out; },
  won: (s) => { for (let r = 0; r < s.rows; r++) for (let c = 0; c < s.cols; c++) { const v = s.cells[r][c]; if (!v) continue; for (const [dc, dr] of [[1, 0], [0, 1], [1, 1], [1, -1]]) { let n = 1; while (n < s.line && (s.cells[r + dr * n] || [])[c + dc * n] === v) n++; if (n >= s.line) return v === 1 ? "you" : "rival"; } } return null; },
  put: (s, m) => { s.cells[m.r][m.c] = s.turn === "you" ? 1 : 2; s.last = { c: m.c, r: m.r, born: 0 }; s.turn = s.turn === "you" ? "rival" : "you"; play("step"); },
  step: (s, e, program) => {
    if (s.ended) return;
    if (e.type === "tick") {
      s.t += e.dt; s.sparks = particles.step(s.sparks, e.dt); s.texts = s.texts.filter((t) => (t.life -= e.dt) > 0); s.shake = Math.max(0, s.shake - 30 * e.dt);
      for (const c of s.cards || []) c.up += ((c.open || c.found ? 1 : 0) - c.up) * Math.min(1, 14 * e.dt);
      for (const t of s.tiles || []) { t.moved = Math.min(1, t.moved + e.dt * 7); t.born = Math.min(1, (t.born || 0) + e.dt * 5); }
      if (s.last) s.last.born = Math.min(1, s.last.born + e.dt * 5);
      if (s.wait > 0 && (s.wait -= e.dt) <= 0) { for (const c of s.cards) if (c.open && !c.found) c.open = false; s.pick = null; play("tick"); }
      if (s.game === "line" && s.turn === "rival" && !board.won(s) && board.free(s).length && (s.think = (s.think || 0) + e.dt) > 0.45) { s.think = 0; const m = rival.best(s, board.rules(s), s.depth || 4) || board.free(s)[0]; board.put(s, m); }
      if (s.course.time && s.t >= s.course.time) s.ended = { won: !!(s.course.goal && s.score >= s.course.goal), say: `${s.score} scored` };
      board.ends(s);
      return;
    }
    let tap = null;
    if (e.type === "pointer" && e.down) tap = board.at(s, e.x, e.y);
    if (s.game === "merge" && e.type === "key" && e.down) { const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1], a: [-1, 0], d: [1, 0], w: [0, -1], s: [0, 1] }[e.key]; if (d) board.slide(s, d[0], d[1], program); }
    if (s.game === "merge" && e.type === "pointer" && !e.down && s.press) { const dx = e.x - s.press.x, dy = e.y - s.press.y; if (Math.hypot(dx, dy) > 30) board.slide(s, Math.abs(dx) > Math.abs(dy) ? Math.sign(dx) : 0, Math.abs(dx) > Math.abs(dy) ? 0 : Math.sign(dy), program); s.press = null; }
    if (s.game === "merge" && e.type === "pointer" && e.down) s.press = { x: e.x, y: e.y };
    if (!tap) { board.ends(s); return; }
    if (s.game === "pairs") {
      const card = s.cards.find((c) => c.c === tap.c && c.r === tap.r);
      if (!card || card.found || card.open || s.wait > 0) return;
      card.open = true; play("blip");
      if (s.pick == null) { s.pick = card.id; return; }
      const first = s.cards.find((c) => c.id === s.pick); s.moves += 1;
      if (first.face === card.face) {
        first.found = card.found = true; s.found += 1; s.streak += 1; s.pick = null;
        const worth = (s.course.worth || 10) * Math.min(4, s.streak); s.score += worth; play("chime", 1 + 0.06 * Math.min(s.streak, 12));
        for (const c of [first, card]) { const at = board.centre(s, c.c, c.r); particles.burst(s.sparks, at.x, at.y, { n: 12, speed: 150, life: 0.5, color: "#ffe08a", size: 3, gravity: 0 }); }
        const at = board.centre(s, card.c, card.r); s.texts.push({ x: at.x, y: at.y, words: `+${worth}${s.streak > 1 ? `  ×${Math.min(4, s.streak)}` : ""}`, life: 0.9 });
        if (program && program.collected) program.collected(s, { name: card.face, worth });
      } else { s.streak = 0; s.wait = 0.9; }
    } else if (s.game === "three") {
      if (s.pick == null) { s.pick = `${tap.c},${tap.r}`; play("blip"); return; }
      const [pc, pr] = s.pick.split(",").map(Number); s.pick = null;
      if (Math.abs(pc - tap.c) + Math.abs(pr - tap.r) !== 1) { s.pick = `${tap.c},${tap.r}`; play("blip"); return; }
      const a = s.tiles.find((t) => t.c === pc && t.r === pr), b = s.tiles.find((t) => t.c === tap.c && t.r === tap.r);
      const swap = () => { [a.c, b.c] = [b.c, a.c]; [a.r, b.r] = [b.r, a.r]; };
      swap(); s.moves += 1;
      if (!board.lined(s).size) { swap(); s.streak = 0; s.shake = 6; play("hit"); s.moves -= 1; return; }
      s.streak = 0; for (const t of [a, b]) { t.fr = t === a ? pr : tap.r; t.moved = 0; } board.settle(s, program);
      // Where no swap is left that lines up three, the board is laid anew, as such games do, rather than left with nothing to do.
      if (!board.swaps(s).length) { s.tiles = []; board.fill(s); s.texts.push({ x: W / 2, y: H / 2, words: "No moves left: a new board", life: 1.4 }); }
    } else if (s.game === "line" && s.turn === "you") {
      const ok = board.free(s).find((m) => m.c === tap.c && (s.course.drop || m.r === tap.r));
      if (ok) { board.put(s, ok); s.moves += 1; }
    }
    board.ends(s);
  },
  ends: (s) => {
    if (s.ended) return;
    const o = s.course, done = (won, say) => { s.ended = { won, say }; play(won ? "win" : "lose"); if (won) for (let i = 0; i < 3; i++) particles.burst(s.sparks, W * (0.3 + 0.2 * i), H * 0.4, { n: 30, speed: 260, life: 1, color: ["#ffe08a", "#ff8fb1", "#8fe3ff"][i], size: 4, gravity: 300 }); };
    if (s.game === "pairs" && s.found === s.cards.length / 2) { const bonus = Math.max(0, s.cards.length - s.moves) * (o.worth || 10); s.score += bonus; return done(true, `all found in ${s.moves} turns`); }
    if (s.game === "merge" && s.tiles.some((t) => t.v >= (o.goal || 2048))) return done(true, `made ${o.goal || 2048}`);
    if (s.game === "merge" && board.stuck(s)) return done(false, `no move left at ${s.score}`);
    if (s.game === "three" && o.goal && s.score >= o.goal) return done(true, `${s.score} scored`);
    if (s.game === "line") { const w = board.won(s); if (w) { s.score += w === "you" ? (o.worth || 100) : 0; return done(w === "you", w === "you" ? "a line of yours" : "the rival's line"); } if (!board.free(s).length) return done(false, "no square left"); }
    if (o.moves && s.moves >= o.moves && !(s.wait > 0)) return done(!!(o.goal && s.score >= o.goal) || (!o.goal && s.game !== "line"), `${s.score} in ${s.moves} moves`);
  },
  // Where pressing does something now: a card still face down, any square to swap, a square that can be played; none to slide.
  // To swap, the squares that line up three when swapped, and once one is chosen, those it lines up three with.
  targets: (s) => (s.ended || s.game === "merge" ? [] : s.game === "pairs" ? (s.wait > 0 ? [] : s.cards.filter((c) => !c.found && !c.open))
    : s.game === "three" ? (() => { const all = board.swaps(s); if (s.pick == null) return [...new Set(all.flat())]; return all.filter(([a, b]) => `${a.c},${a.r}` === s.pick || `${b.c},${b.r}` === s.pick).map(([a, b]) => (`${a.c},${a.r}` === s.pick ? b : a)); })()
    : s.turn === "you" ? board.free(s) : []).map((m) => board.centre(s, m.c, m.r)),
  over: (s) => s.ended,
  hud: (s) => [{ label: "Score", value: s.score }, ...(s.game === "pairs" ? [{ label: "Found", value: `${s.found} of ${s.cards.length / 2}` }] : []), { label: "Moves", value: s.course.moves ? `${s.moves} of ${s.course.moves}` : s.moves },
    ...(s.game === "line" ? [{ label: "Turn", value: s.turn === "you" ? "Yours" : "Rival's" }] : []), ...(s.course.goal && s.game !== "merge" ? [{ label: "Goal", value: s.course.goal }] : []),
    ...(s.course.time ? [{ label: "Time", value: `${Math.max(0, Math.ceil(s.course.time - s.t))}s` }] : [])],
  // A face: her picture of that name, or the figure of it, or a mark drawn in a colour of its own.
  // A face not painted and with no figure of its name stands as a figure none of the other faces is: two kinds never look alike.
  stands: (s, name) => { const own = (f) => typeof figures !== "undefined" && figures.all[f]; if (own(name)) return name; const used = new Set(s.faces.filter(own)); const spare = board.FACES.filter((f) => !used.has(f) && own(f)); const i = s.faces.filter((f) => !own(f)).indexOf(name); return spare[Math.max(0, i) % Math.max(1, spare.length)] || "gem"; },
  face: (g, s, name, x, y, size) => g.picture(name, x, y, { size, t: 0, otherwise: board.stands(s, name) }),
  tone: (v) => ["#eee4da", "#ede0c8", "#f2b179", "#f59563", "#f67c5f", "#f65e3b", "#edcf72", "#edcc61", "#edc850", "#edc53f", "#edc22e", "#3c3a32"][Math.max(0, Math.min(11, Math.log2(v) - 1))],
  draw: (s, g) => {
    const o = s.course, L = board.layout(s), table = o.table || "#2f6f5e", sx = s.shake ? Math.sin(s.t * 80) * s.shake : 0;
    const f = g.ctx.createRadialGradient(W / 2, H * 0.45, 40, W / 2, H / 2, W * 0.7); f.addColorStop(0, scene.shade(table, 0.18)); f.addColorStop(1, scene.shade(table, -0.35)); g.ctx.fillStyle = f; g.ctx.fillRect(0, 0, W, H);
    g.ctx.save(); g.ctx.translate(sx, 0);
    // The board: raised a little from the table, with a shadow under it.
    g.ctx.save(); g.ctx.shadowColor = "rgba(0,0,0,0.45)"; g.ctx.shadowBlur = 24; g.ctx.shadowOffsetY = 8; g.rect(L.x0 - 12, L.y0 - 12, L.cell * s.cols + 24, L.cell * s.rows + 24, scene.shade(table, -0.5), { r: 18 }); g.ctx.restore();
    for (let r = 0; r < s.rows; r++) for (let c = 0; c < s.cols; c++) g.rect(L.x0 + c * L.cell + 4, L.y0 + r * L.cell + 4, L.cell - 8, L.cell - 8, "rgba(255,255,255,0.07)", { r: 10 });
    const pad = L.cell * 0.08, size = L.cell - 2 * pad;
    if (s.game === "pairs") for (const card of s.cards) {
      const at = board.centre(s, card.c, card.r), turn = Math.cos(card.up * Math.PI), wide = Math.abs(turn), faceUp = turn < 0;
      if (card.found && card.up > 0.98) g.ctx.globalAlpha = 0.55;
      g.at(at.x, at.y, 0, (d) => { d.ctx.scale(Math.max(0.04, wide), 1); d.rect(-size / 2, -size / 2, size, size, faceUp ? "#fdfaf3" : "#3f5fa8", { r: 12 });
        if (faceUp) board.face(d, s, card.face, 0, 0, size * 0.66); else { d.rect(-size / 2 + 7, -size / 2 + 7, size - 14, size - 14, "#4f72c4", { r: 8 }); d.circle(0, 0, size * 0.14, "#6f8fd8"); } });
      g.ctx.globalAlpha = 1;
    }
    if (s.game === "merge") for (const t of s.tiles) {
      const k = ease.out(t.moved == null ? 1 : t.moved), from = board.centre(s, t.fc ?? t.c, t.fr ?? t.r), to = board.centre(s, t.c, t.r), x = from.x + (to.x - from.x) * k, y = from.y + (to.y - from.y) * k, pop = t.born < 1 ? 0.6 + 0.4 * ease.bounce(Math.min(1, t.born)) : 1;
      g.at(x, y, 0, (d) => { d.ctx.scale(pop, pop); d.rect(-size / 2, -size / 2, size, size, board.tone(t.v), { r: 12 }); d.text(String(t.v), 0, 2, { size: size * (t.v >= 1024 ? 0.3 : t.v >= 128 ? 0.36 : 0.44), weight: 800, color: t.v <= 4 ? "#6b5e52" : "#ffffff", align: "center" }); });
    }
    if (s.game === "three") for (const t of s.tiles) {
      const k = ease.out(t.moved == null ? 1 : t.moved), to = board.centre(s, t.c, t.r), from = board.centre(s, t.c, t.fr ?? t.r), y = from.y + (to.y - from.y) * k, chosen = s.pick === `${t.c},${t.r}`;
      if (chosen) g.rect(to.x - size / 2 - 3, to.y - size / 2 - 3, size + 6, size + 6, "rgba(255,240,170,0.55)", { r: 12 });
      board.face(g, s, s.faces[t.k % s.faces.length], to.x, y + (chosen ? Math.sin(s.t * 8) * 3 : 0), size * 0.82);
    }
    if (s.game === "line") for (let r = 0; r < s.rows; r++) for (let c = 0; c < s.cols; c++) {
      const v = s.cells[r][c]; if (!v) continue; const at = board.centre(s, c, r), last = s.last && s.last.c === c && s.last.r === r, pop = last ? 0.6 + 0.4 * ease.bounce(s.last.born) : 1;
      g.at(at.x, at.y, 0, (d) => { d.ctx.scale(pop, pop); d.circle(0, 3, size * 0.4, "rgba(0,0,0,0.3)"); d.circle(0, 0, size * 0.4, v === 1 ? "#ffcf4a" : "#ff6b6b"); d.circle(-size * 0.12, -size * 0.12, size * 0.1, "rgba(255,255,255,0.45)");
        board.face(d, s, s.faces[v === 1 ? 0 : 1] || "star", 0, 0, size * 0.5); });
    }
    particles.draw(s.sparks, g);
    for (const t of s.texts) g.text(t.words, t.x, t.y - (0.9 - t.life) * 50, { size: 22, weight: 800, color: "#fff7cf", align: "center", alpha: Math.min(1, t.life * 2.5), glow: 6, glowColor: "#000" });
    g.ctx.restore();
    if (s.game === "line" && s.turn === "rival" && !s.ended) g.text("The rival is thinking…", W / 2, H - 18, { size: 16, weight: 600, color: "rgba(255,255,255,0.8)", align: "center" });
  },
};
//? (() => { seed = 3; const s = board.begin({ game: "pairs", columns: 4, rows: 3, faces: ["a", "b", "c", "d", "e", "f"] }); const by = {}; for (const c of s.cards) (by[c.face] = by[c.face] || []).push(c); return s.cards.length === 12 && Object.values(by).every((l) => l.length === 2); })()
//? (() => { seed = 3; const s = board.begin({ game: "pairs", columns: 4, rows: 2, faces: ["a", "b", "c", "d"] }); const tap = (c) => { const at = board.centre(s, c.c, c.r); board.step(s, { type: "pointer", down: true, x: at.x, y: at.y }); }; for (const f of ["a", "b", "c", "d"]) { const two = s.cards.filter((c) => c.face === f); tap(two[0]); tap(two[1]); } return s.ended && s.ended.won && s.found === 4 && s.moves === 4; })()
//? (() => { seed = 1; const s = board.begin({ game: "merge" }); s.tiles = [{ id: 90, c: 0, r: 0, v: 2 }, { id: 91, c: 1, r: 0, v: 2 }, { id: 92, c: 3, r: 0, v: 4 }]; board.step(s, { type: "key", key: "ArrowLeft", down: true }); const row = s.tiles.filter((t) => t.r === 0).sort((a, b) => a.c - b.c).map((t) => t.v); return row[0] === 4 && row[1] === 4 && s.score === 4 && s.tiles.length === 3; })()
//? (() => { seed = 2; const s = board.begin({ game: "three", columns: 6, rows: 6, faces: ["a", "b", "c", "d", "e"] }); return s.tiles.length === 36 && board.lined(s).size === 0; })()
//? (() => { seed = 2; const s = board.begin({ game: "three", columns: 6, rows: 6, faces: ["a", "b", "c", "d", "e"] }); const [a, b] = board.swaps(s)[0]; const p = board.centre(s, a.c, a.r), q = board.centre(s, b.c, b.r); board.step(s, { type: "pointer", down: true, x: p.x, y: p.y }); board.step(s, { type: "pointer", down: true, x: q.x, y: q.y }); return s.score > 0 && s.moves === 1 && board.lined(s).size === 0 && s.tiles.length === 36; })()
//? (() => { seed = 5; const s = board.begin({ game: "line", columns: 3, rows: 3, line: 3 }); s.cells = [[1, 1, 0], [2, 2, 0], [0, 0, 0]]; s.turn = "rival"; const m = rival.best(s, board.rules(s), 3); s.cells = [[1, 1, 0], [2, 0, 0], [2, 0, 0]]; const block = rival.best(s, board.rules(s), 3); return m && m.r === 1 && m.c === 2 && block && block.r === 0 && block.c === 2; })()
//? (() => { seed = 5; const s = board.begin({ game: "line", columns: 3, rows: 3, line: 3 }); return s.depth >= 1 && board.beatable(s, s.depth) === true && (s.depth >= 5 || board.beatable(s, s.depth + 1) === false); })()
//? (() => { seed = 5; const s = board.begin({ game: "line", columns: 7, rows: 6, line: 4, drop: true }); const at = board.centre(s, 3, 0); board.step(s, { type: "pointer", down: true, x: at.x, y: at.y }); return s.cells[5][3] === 1 && s.turn === "rival"; })()
//? painted((g) => board.draw(board.begin({ game: "pairs" }), g)).bare === 0
//? painted((g) => board.draw(board.begin({ game: "merge" }), g)).colours > 10

//# reckon: a whole app that works something out from what is put in: a tip and what each pays, a loan's payment, a recipe for more people, a measure in other units. The program says what is put in and how each result is worked out; how it is laid out, checked and shown is this piece's
//  needs: formula, ranges
//  reckon.proved(c) -> for each result {name, holds, share}: whether it is worked out to a number for every value that may be put in, all at once and none tried one at a time; reckon.mended(c) -> {sums, moved, proved}: where nothing can be worked out for any value of the rest, the edge of what may be put in is moved to where something can, reaching out from where it begins
//  The program's own functions, each a line: initial() { return reckon.begin(this.sums()); }  update(s, e) { reckon.step(s, e, this); }  view(s, ui) { return reckon.view(s, ui, this); }  derived(s) { return reckon.derived(s, this); }
//  sums() returns: { given: [{ name: "Bill", kind: "number|money|percent|whole number|choice", unit, least, most, step, start, choices: [{ name, value }] }], found: [{ name: "Each pays", sum: "bill * (1 + tip / 100) / people", kind: "number|money|percent|whole number", unit, says }] }
//  A sum names what is put in by its name in lower case, words joined by _ ("people", "tip_percent"), with + - * / ^ ( ) and round min max if sqrt abs. What is put in begins at its start and is kept between openings; each result is worked out as it changes, the first largest, and where it cannot be (something not filled in, a division by nothing, beyond what is allowed) it says why, never a wrong figure. The window's own Start over puts everything back to its start.
//  reckon.key(name) -> the name a given goes by in a sum; reckon.found(s, c) -> {name: value or null}
const reckon = {
  key: (name) => String(name || "").trim().toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "") || "it",
  begin: (c) => ({ values: Object.fromEntries((c.given || []).map((g) => [reckon.key(g.name), g.kind === "choice" ? ((g.choices || [])[0] || {}).name ?? "" : g.start ?? ""])), said: "" }),
  // What each given is worth in a sum, and why not where it is not: empty, not a number, or outside what is allowed.
  worth: (c, s) => { const out = {}, why = {}; for (const g of c.given || []) { const k = reckon.key(g.name), v = s.values[k];
    if (g.kind === "choice") { const ch = (g.choices || []).find((x) => x.name === v); if (ch) out[k] = Number(ch.value); else why[k] = `Choose ${g.name.toLowerCase()}.`; continue; }
    if (v === "" || v == null || !Number.isFinite(Number(v))) { why[k] = `Fill in ${g.name.toLowerCase()}.`; continue; }
    const n = Number(v); if (g.least != null && n < g.least) { why[k] = `${g.name} is at least ${g.least}.`; continue; } if (g.most != null && n > g.most) { why[k] = `${g.name} is at most ${g.most}.`; continue; }
    if (g.kind === "whole number" && !Number.isInteger(n)) { why[k] = `${g.name} is a whole number.`; continue; } out[k] = n; } return { out, why }; },
  found: (s, c) => { const { out, why } = reckon.worth(c, s), got = {}, because = {};
    for (const f of c.found || []) { const needs = Object.keys(why).find((k) => new RegExp(`\\b${k}\\b`).test(f.sum)); if (needs) { got[f.name] = null; because[f.name] = why[needs]; continue; }
      try { const v = formula.value(f.sum, out); if (typeof v === "number" && Number.isFinite(v)) got[f.name] = v; else { got[f.name] = null; because[f.name] = "It cannot be worked out from these."; } }
      catch (e) { got[f.name] = null; because[f.name] = /division by zero/.test(String(e && e.message)) ? "It would be divided by nothing." : "It cannot be worked out from these."; } }
    return { got, because }; },
  derived: (s, program) => reckon.found(s, program.sums()).got,
  // What a result's sum may be given: each number between the least and most it may be, a whole number on whole numbers, and each choice in turn (the span of them, where there are too many to take in turn).
  allowed: (c, sum) => { const named = new Set(String(sum).match(/[A-Za-z_][A-Za-z0-9_]*/g) || []), box = {}, whole = [], choices = [];
    for (const g of c.given || []) { const k = reckon.key(g.name); if (!named.has(k)) continue;
      if (g.kind === "choice") { const v = [...new Set((g.choices || []).map((x) => Number(x.value)))]; if (v.length) choices.push([k, v]); continue; }
      box[k] = [g.least ?? -Infinity, g.most ?? Infinity]; if (g.kind === "whole number") { whole.push(k); box[k] = [Math.ceil(box[k][0]), Math.floor(box[k][1])]; } }
    if (choices.reduce((n, [, v]) => n * v.length, 1) > 64) return { boxes: [{ ...box, ...Object.fromEntries(choices.map(([k, v]) => [k, [Math.min(...v), Math.max(...v)]])) }], whole };
    let boxes = [box]; for (const [k, vs] of choices) boxes = boxes.flatMap((b) => vs.map((v) => ({ ...b, [k]: [v, v] }))); return { boxes, whole }; },
  runs: (c, f, most = 600) => { const { boxes, whole } = reckon.allowed(c, f.sum); return { boxes, whole, runs: boxes.map((b) => ranges.worked(f.sum, b, { whole, most })) }; },
  proved: (c) => (c.found || []).map((f) => { const { runs } = reckon.runs(c, f);
    return { name: f.name, holds: runs.every((r) => r.holds === true) ? true : runs.some((r) => r.holds === false) ? false : null, share: runs.reduce((n, r) => n + r.share, 0) / runs.length }; }),
  // Where a result cannot be worked out for any value of what else is put in, nobody can put that in and be told anything: the edge of what may be put in is moved past it, from where it begins outward as far as it reaches.
  mended: (c) => { const out = JSON.parse(JSON.stringify(c)), moved = [];
    for (let again = 0; again <= (out.given || []).length; again++) { let changed = false;
      for (const f of out.found || []) { const { boxes, whole, runs } = reckon.runs(out, f);
        for (const g of out.given || []) { const k = reckon.key(g.name); if (g.kind === "choice" || !(k in boxes[0])) continue;
          const w = whole.includes(k) ? 1 : 0, [lo0, hi0] = boxes[0][k], start = Math.min(Math.max(Number(g.start) || 0, lo0), hi0), spans = [];
          for (const [lo, hi] of runs.flatMap((r) => r.refuted.map((b) => b[k])).sort((a, b) => a[0] - b[0])) { const last = spans[spans.length - 1]; if (last && lo <= last[1] + w) last[1] = Math.max(last[1], hi); else spans.push([lo, hi]); }
          for (const [lo, hi] of spans.slice(0, 16)) { if (lo <= start && start <= hi) continue;
            const slab = boxes.map((b) => ranges.worked(f.sum, { ...b, [k]: [lo, hi] }, { whole, most: 200 }));
            if (!slab.every((r) => r.holds === false && !r.proved.length && !r.open.length)) continue;
            // A number with no whole step stops at the plainest number between what is ruled out and the first it proved, so nothing proved is lost.
            const proved = runs.flatMap((r) => r.proved.map((b) => b[k])), up = Math.min(...proved.map((r) => r[0]).filter((v) => v >= hi)), down = Math.max(...proved.map((r) => r[1]).filter((v) => v <= lo));
            const least = w ? hi + 1 : Number.isFinite(up) ? ranges.plainest(hi, up) : hi, most = w ? lo - 1 : Number.isFinite(down) ? -ranges.plainest(-lo, -down) : lo;
            if (hi < start && least <= start && (g.least == null || least > g.least)) { g.least = least; moved.push({ given: g.name, least, found: f.name }); changed = true; }
            if (lo > start && most >= start && (g.most == null || most < g.most)) { g.most = most; moved.push({ given: g.name, most, found: f.name }); changed = true; } } } }
      if (!changed) break; }
    return { sums: out, moved, proved: reckon.proved(out) }; },
  shown: (f, v) => { if (v == null) return "—"; const unit = f.unit ? ` ${f.unit}` : "";
    if (f.kind === "money") return `${f.unit || "$"}${v.toLocaleString("en", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
    if (f.kind === "percent") return `${Math.round(v * 10) / 10}%`; if (f.kind === "whole number") return `${Math.round(v).toLocaleString("en")}${unit}`;
    return `${(Math.round(v * 100) / 100).toLocaleString("en")}${unit}`; },
  step: (s, e, program) => {
    const c = program.sums(); s.said = "";
    if (e.type === "input" && String(e.name || "").startsWith("given:")) { const k = String(e.name).slice(6), g = (c.given || []).find((x) => reckon.key(x.name) === k); if (!g) return;
      s.values[k] = g.kind === "choice" ? String(e.value ?? "") : e.value === "" || e.value == null ? "" : Number(e.value); }
  },
  view: (s, ui, program) => {
    const c = program.sums(), { got, because } = reckon.found(s, c), [first, ...rest] = c.found || [];
    const field = (g) => { const k = reckon.key(g.name), v = s.values[k], label = g.unit && g.kind !== "money" ? `${g.name}, in ${g.unit}` : g.kind === "money" ? `${g.name}${g.unit ? `, in ${g.unit}` : ""}` : g.kind === "percent" ? `${g.name}, %` : g.name;
      if (g.kind === "choice") return ui.select(g.name, `given:${k}`, v, (g.choices || []).map((x) => x.name));
      return ui.number(label, `given:${k}`, v, { min: g.least, max: g.most, step: g.step || (g.kind === "whole number" ? 1 : g.kind === "money" ? 0.01 : "any") }); };
    const result = (f) => ui.column(ui.stat(f.name, reckon.shown(f, got[f.name]), because[f.name] ? { sub: because[f.name] } : f.says ? { sub: f.says } : {}));
    return ui.column(
      ui.row(
        ui.card(ui.heading("What you put in"), ...(c.given || []).map(field)),
        ui.card(...(first ? [ui.heading(first.name), ui.big(reckon.shown(first, got[first.name])), ui.note(because[first.name] || first.says || "")] : []),
          ...(rest.length ? [ui.divider(), ui.grid(...rest.map((f) => result(f)))] : []))),
      ui.toast(s.said, "good"));
  },
};
//? (() => { const c = { given: [{ name: "Bill", kind: "money", start: 60 }, { name: "Tip", kind: "percent", start: 15 }, { name: "People", kind: "whole number", start: 2, least: 1 }], found: [{ name: "Each pays", sum: "bill * (1 + tip / 100) / people", kind: "money" }, { name: "Tip in all", sum: "bill * tip / 100", kind: "money" }] }, P = { sums: () => c }, s = reckon.begin(c); const a = reckon.derived(s, P); reckon.step(s, { type: "input", name: "given:people", value: 3 }, P); const b = reckon.derived(s, P); return a["Each pays"] === 34.5 && a["Tip in all"] === 9 && b["Each pays"] === 23; })()
//? (() => { const c = { given: [{ name: "Bill", kind: "money", start: 60 }, { name: "People", kind: "whole number", start: 2, least: 1 }], found: [{ name: "Each pays", sum: "bill / people", kind: "money" }] }, P = { sums: () => c }, s = reckon.begin(c); reckon.step(s, { type: "input", name: "given:people", value: 0 }, P); const r = reckon.found(s, c); reckon.step(s, { type: "input", name: "given:bill", value: "" }, P); const q = reckon.found(s, c); return r.got["Each pays"] === null && r.because["Each pays"] === "People is at least 1." && q.because["Each pays"] === "Fill in bill."; })()
//? (() => { const c = { given: [{ name: "Length", kind: "number", start: 10 }, { name: "From", kind: "choice", choices: [{ name: "metres", value: 1 }, { name: "feet", value: 0.3048 }] }], found: [{ name: "In metres", sum: "length * from", kind: "number", unit: "m" }] }, P = { sums: () => c }, s = reckon.begin(c); reckon.step(s, { type: "input", name: "given:from", value: "feet" }, P); return Math.abs(reckon.derived(s, P)["In metres"] - 3.048) < 1e-9 && reckon.shown(c.found[0], 3.048) === "3.05 m"; })()
//? (() => { const c = { given: [{ name: "Bill", kind: "money", start: 60 }], found: [{ name: "Half", sum: "bill / 2", kind: "money" }] }, P = { sums: () => c }, s = reckon.begin(c); reckon.step(s, { type: "input", name: "given:bill", value: 10 }, P); return s.values.bill === 10 && reckon.derived(s, P).Half === 5 && reckon.begin(c).values.bill === 60; })()
//? (() => { const c = { given: [{ name: "Bill", kind: "money", start: 60, least: 0 }, { name: "Tip", kind: "percent", start: 15 }, { name: "People", kind: "whole number", start: 2 }], found: [{ name: "Each pays", sum: "bill * (1 + tip / 100) / people" }, { name: "Tip in all", sum: "bill * tip / 100" }] }, m = reckon.mended(c); return m.sums.given[2].least === 1 && m.moved.length === 1 && m.proved.every((p) => p.holds === true && p.share === 1) && c.given[2].least === undefined; })()
//? (() => { const m = reckon.mended({ given: [{ name: "Rate", kind: "percent", start: 5 }], found: [{ name: "Years to double", sum: "ln(2) / ln(1 + rate / 100)" }] }); return m.sums.given[0].least === -100 && m.proved[0].holds === null && m.proved[0].share > 0.9; })()
//? (() => { const m = reckon.mended({ given: [{ name: "Total", kind: "number", start: 10 }, { name: "Per", kind: "choice", choices: [{ name: "none", value: 0 }, { name: "one", value: 1 }] }], found: [{ name: "Each", sum: "total / per" }] }); return m.proved[0].holds === false && !m.moved.length && m.sums.given[1].choices.length === 2; })()
//? (() => { const m = reckon.mended({ given: [{ name: "People", kind: "whole number", start: 0, least: 0, most: 20 }, { name: "Bill", kind: "money", start: 50 }], found: [{ name: "Each", sum: "if(people > 0, bill / people, 0)" }] }); return m.proved[0].holds === true && !m.moved.length; })()

//# world: a whole game of figures and things, made of how the player moves, where things come from, how each moves, and what each is: to be had, harmful, or beaten. Any game of figures moving is these put together; the side, above and platforms pieces build the world it is played in
//  needs: side, above, platforms, scene, particles, ease, figures, light, weather, ranges, grid, path, angles
//  The program's own functions, each a line: initial() { return world.begin(this.course()); }  update(s, e) { world.step(s, e, this); }  draw(s, g) { world.draw(s, g, this); }  score(s) { return s.score; }  over(s) { return world.over(s); }  hud(s) { return world.hud(s); }
//  course() returns: { seen: "from the side|from above", world: { length (side: how far to the far end, 0 for one screen), width, height (above), sky, scenery: "hills|forest|town|none", weather: "none|rain|snow|leaves|fog|embers", passes (a run onward goes from its sky toward the next part of the day; false where it stays), land: {top, soil}, ground: "rolling|flat|platforms", tilt, hills, climb, below, floor (above: grass|stone|wood|sand|snow|metal|tiles|water|dirt|space), stands: {kind, many} (above) },
//    player: { picture, size, moves: "runs onward|runs and jumps|left and right|follows the pointer|any way|steers|flies onward", speed, jump, shoots },
//    things: [{ name, picture, size, worth, harms, slows, comes: "placed|from above|from ahead|from every side", count, every (seconds between, for what comes), moves: "stays|falls|comes at the player|wanders|chases|flees|rolls|walks|flies to and fro", speed, beaten: "never|by landing on it|by a shot", at: "ground|air" }],
//    lives, time, goal }
//  What each promises: what is placed is where the way the player moves reaches it (along the arc of a jump, on a ledge, by the ways between what stands); what falls falls no faster than the player can cross the view under it; what comes at the player leaves room to get by; what chases is slower than the player and finds its way round; seen from above, what walks or rolls goes about as what wanders does; what harms is dark at its rim, what is to be had glows; every taking chimes higher as a run goes on and counts for more, every harm is heard, shakes and flashes, and there is a moment after a harm before another.
//  Keys: arrows or WASD move, Space or ArrowUp jumps or flaps, Space shoots where it does not jump and F where it does; the pointer leads where the player follows it.
//  The program also says where pressing does something, for a game played with the pointer: targets(s) { return world.targets(s); }
//  Where it happens the program's own collected(s, thing), touched(s, thing) and beaten(s, thing) are called, if it has them; and a way of moving the engine was not built with is the program's own: ways() { return { "zigzags as it falls": (s, o, k, dt) => {...} }; } (core/making/her_ways.py).
const world = {
  // The ways a thing moves that the engine was built with; any other is one of the program's own ways.
  BUILT: ["stays", "falls", "comes at the player", "wanders", "chases", "flees", "rolls", "walks", "flies to and fro"],
  G: 2200,
  kind: (s, name) => (s.game.things || []).find((k) => k.name === name) || {},
  // How a thing placed in a world seen from above goes about in it: what walks or rolls goes about as what wanders does.
  about: (k) => ["chases", "flees", "wanders"].includes(k.moves) ? k.moves : ["walks", "rolls"].includes(k.moves) ? "wanders" : "stays",
  // The sky as the run goes: on a run onward the day goes on with the player, from its own sky toward the next of the day, as far as
  // the player has gone. Seen from above, a day's light, or space's.
  NEXT: { dawn: "day", day: "dusk", dusk: "night", night: "dawn", desert: "dusk", snow: "dusk" },
  sky: (s) => { const w = s.game.world || {}, kind = w.sky || "day", then = world.NEXT[kind];
    if (s.seen === "above") return scene.at(w.floor === "space" ? "space" : "day");
    if (s.view !== "onward" || !then || w.passes === false) return scene.at(kind);
    return scene.toward(scene.at(kind), scene.at(then), Math.max(0, Math.min(1, s.player.x / s.length)) ** 1.4); },
  // What the land is made of, seen from the side, by what it is all on: its top, what is under it, the shape of what is far off,
  // and what lies along it. A program's own land colours stand over these.
  GROUNDS: { grass: { top: "#6dbb4a", soil: "#7a5a3f", far: "hills", lies: "blades" }, dirt: { top: "#8a6a48", soil: "#5e4330", far: "hills", lies: "stones" },
    sand: { top: "#e6c98a", soil: "#c49a5c", far: "dunes", lies: "ripples" }, snow: { top: "#f3f7fb", soil: "#b9cadc", far: "peaks", lies: "glints" },
    stone: { top: "#8e939b", soil: "#5b6068", far: "crags", lies: "stones" }, space: { top: "#a19fae", soil: "#4a4856", far: "craters", lies: "craters" },
    water: { top: "#e0cc96", soil: "#b0925c", far: "reef", lies: "weed" }, wood: { top: "#b07f4e", soil: "#6e4c2e", far: "hills", lies: "planks" },
    metal: { top: "#8a95a3", soil: "#4a535f", far: "crags", lies: "rivets" }, tiles: { top: "#dfe3e8", soil: "#9aa1ab", far: "hills", lies: "planks" } },
  ground: (s) => { const w = s.game.world || {}; return { ...(world.GROUNDS[w.floor] || world.GROUNDS.grass), ...(w.land || {}) }; },
  // What lies along the top of the land and what is in it below, by what it is made of; each the same wherever it is passed again.
  lies: (s, g, land, L, R) => { const top = land.top, soil = land.soil, at = (x) => side.groundAt(s, x), x0 = (n) => Math.floor(L / n) * n;
    // Under the top: two seams that follow the land down, and stones set in it.
    for (const [deep, k] of [[34, -0.16], [78, -0.26]]) { g.ctx.strokeStyle = scene.shade(soil, k); g.ctx.lineWidth = 3; g.ctx.globalAlpha = 0.5; g.ctx.beginPath(); for (let x = x0(10); x <= R; x += 10) { const y = at(x) + deep + 5 * Math.sin(x * 0.013 + deep); x === x0(10) ? g.ctx.moveTo(x, y) : g.ctx.lineTo(x, y); } g.ctx.stroke(); g.ctx.globalAlpha = 1; }
    for (let x = x0(37); x <= R; x += 37) { const r = scene.chance(Math.round(x / 37), 7); if (r < 0.45) continue; const y = at(x) + 18 + 120 * scene.chance(Math.round(x / 37), 8), wide = 4 + 7 * r; g.ellipse(x, y, wide, wide * 0.62, scene.shade(soil, -0.22)); g.ellipse(x - wide * 0.25, y - wide * 0.22, wide * 0.45, wide * 0.2, scene.shade(soil, 0.12)); }
    const each = { blades: 23, stones: 29, ripples: 31, glints: 19, craters: 61, weed: 41, planks: 48, rivets: 48 }[land.lies] || 23;
    for (let x = x0(each); x <= R; x += each) { const n = Math.round(x / each), r = scene.chance(n, 3), y = at(x);
      if (land.lies === "blades") { if (r > 0.55) { g.line(x, y, x - 3, y - 6 - 5 * r, scene.shade(top, 0.15), 2); g.line(x + 3, y, x + 5, y - 5 - 4 * r, scene.shade(top, 0.05), 2); } if (r > 0.93) g.circle(x + 6, y - 3, 2.4, ["#fff3a6", "#ffc2d6", "#ffffff"][Math.floor(r * 100) % 3]); }
      else if (land.lies === "stones") { if (r > 0.5) { const wide = 3 + 6 * r; g.ellipse(x, y - wide * 0.3, wide, wide * 0.6, scene.shade(top, -0.18)); g.ellipse(x - wide * 0.3, y - wide * 0.55, wide * 0.45, wide * 0.2, scene.shade(top, 0.25)); } }
      else if (land.lies === "ripples") { g.ctx.strokeStyle = scene.shade(top, -0.12); g.ctx.lineWidth = 2; g.ctx.beginPath(); g.ctx.moveTo(x - 9, y + 6 + 4 * r); g.ctx.quadraticCurveTo(x, y + 2 + 4 * r, x + 9, y + 6 + 4 * r); g.ctx.stroke(); if (r > 0.92) g.ellipse(x + 5, y - 2, 4, 3, "#f6e9d4"); }
      else if (land.lies === "glints") { if (r > 0.6) { const k = 0.5 + 0.5 * Math.sin(s.t * 3 + n); g.circle(x, y + 3 + 6 * r, 1.6 + k, scene.rgba("#ffffff", 0.5 + 0.5 * k)); } if (r < 0.2) g.ellipse(x, y + 10, 14, 3, scene.rgba("#9fb8d6", 0.35)); }
      else if (land.lies === "craters") { if (r > 0.45) { const wide = 8 + 14 * r; g.ellipse(x, y + 5, wide, wide * 0.28, scene.shade(top, -0.3)); g.ctx.strokeStyle = scene.shade(top, 0.2); g.ctx.lineWidth = 1.5; g.ctx.beginPath(); g.ctx.ellipse(x, y + 4, wide, wide * 0.28, 0, Math.PI, 2 * Math.PI); g.ctx.stroke(); } }
      else if (land.lies === "weed") { if (r > 0.35) { const tall = 22 + 46 * r, sway = Math.sin(s.t * 1.3 + n) * 7, c = ["#2f7d5b", "#3c9a6a", "#7a4f8f"][n % 3]; g.ctx.strokeStyle = c; g.ctx.lineWidth = 4; g.ctx.lineCap = "round"; g.ctx.beginPath(); g.ctx.moveTo(x, y + 2); g.ctx.bezierCurveTo(x + sway, y - tall * 0.35, x - sway, y - tall * 0.7, x + sway * 1.4, y - tall); g.ctx.stroke(); } if (r < 0.08) g.ellipse(x + 8, y - 1, 6, 4, "#f2c6b4"); }
      else if (land.lies === "planks") { g.line(x, y + 2, x, y + 26, scene.shade(top, -0.28), 2); if (r > 0.6) g.circle(x + 12, y + 10, 1.8, scene.shade(top, -0.35)); }
      else if (land.lies === "rivets") { g.line(x, y + 2, x, y + 40, scene.shade(top, -0.3), 2); g.circle(x - 6, y + 8, 2, scene.shade(top, 0.25)); g.circle(x + 6, y + 8, 2, scene.shade(top, 0.25)); } } },
  // How long a person takes to see what comes and begin to move: simple reaction to what is seen is about a quarter of a second.
  SEE: 0.3,
  // Whether a harmful thing that comes at the player from ahead on a run onward may come now. The player may be going at any speed
  // between the least and the most a run allows, and for every one of them at once (numbers.js ranges, none tried one at a time)
  // it must reach the player so long after the last that a jump over that one has landed and this one has been seen, and pass
  // before the jump over it comes down. Where that is not proved it waits, so what comes sooner as the run goes on never comes
  // too soon to be got by.
  roomFor: (s, k) => { const last = s.lastHarm, p = s.player, pc = s.game.player || {};
    if (!k.harms || k.comes !== "from ahead" || s.seen !== "side" || s.view !== "onward" || !last) return true;
    const size = k.size || 34, sp = Math.min(k.speed || 200, p.speed * 1.2), air = s.moves === "runs onward" && p.jump > 0 ? (2 * Math.sqrt(2 * world.G * p.jump)) / world.G : 0;
    return ranges.prove("waited + far / (speed + going) - before / (was + going) - air - see - (size + body) / (speed + going)",
      { waited: s.t - last.t, far: s.cam.x + W / 2 + size - p.x, speed: sp, before: last.d, was: last.sp, air, see: world.SEE, size, body: p.size, going: [pc.least || 80, pc.most || 520] },
      (r) => (r[0] >= 0 ? "yes" : r[1] < 0 ? "no" : ""), { most: 24 }).holds === true; },
  // How a thing moves, where its kind does not say: what comes from above falls, what comes from elsewhere comes at the player.
  how: (k) => k.moves || (k.comes === "from above" ? "falls" : k.comes && k.comes !== "placed" ? "comes at the player" : "stays"),
  seen: (c) => (["any way", "steers"].includes((c.player || {}).moves) || c.seen === "from above" ? "above" : "side"),
  // How the view goes: onward with a player who goes onward, after one who goes about, and still on a game of one screen.
  view: (c) => { const m = (c.player || {}).moves, w = c.world || {}; if (["runs onward", "flies onward"].includes(m)) return "onward"; if (["left and right", "follows the pointer"].includes(m) && world.seen(c) === "side") return "still"; if (world.seen(c) === "above" && !(w.width > W || w.height > H)) return "still"; return "follow"; },
  begin: (c) => {
    const w = c.world || {}, p = c.player || {}, moves = p.moves || "runs onward", seen = world.seen(c), view = world.view(c), size = p.size || 52, seed = w.seed || 1;
    // What is placed, as the pieces that build each world take it: what harms is what hurts there.
    const placed = (c.things || []).filter((k) => (k.comes || "placed") === "placed").map((k) => ({ ...k, hurts: !!k.harms }));
    const s = { game: c, seen, view, moves, t: 0, score: 0, lives: c.lives || 0, ended: null, got: {}, streak: 0, ids: 0, things: [], shots: [], sparks: [], texts: [], stop: 0, due: {},
      player: { x: 120, y: 0, vx: 0, vy: 0, size, speed: p.speed || 260, jump: p.jump == null ? 140 : p.jump, grounded: true, coyote: 0, buffer: 0, held: false, squash: 1, face: 1, stride: 0, hurt: 0, safe: 0, turn: 0, spin: 0, cool: 0, last: null },
      cam: { x: W / 2, y: H / 2, shake: 0 }, w: W, h: H, seed, length: seen === "side" && view !== "still" ? Math.max(1500, w.length || 6000) : W };
    // The world it is played in, built by the piece that builds that kind, with what is placed placed where the player can reach it.
    if (seen === "above") {
      const a = above.begin({ size: { w: view === "still" ? W : w.width || 2400, h: view === "still" ? H : w.height || 1600 }, scenery: w.stands || { kind: "", many: 0 }, seed, player: { size, speed: s.player.speed, steer: moves === "steers" }, things: placed.map((k) => ({ ...k, count: k.count || 8, moves: world.about(k) })) });
      Object.assign(s, { map: a.map, from: a.from, stands: a.stands, cell: a.cell, w: a.w, h: a.h, chase: a.from, chaseAt: 0 });
      s.player = { ...s.player, x: a.player.x, y: a.player.y, turn: a.player.turn };
      s.things = a.things.map((o) => ({ ...o, id: s.ids++ }));
    } else if (moves === "runs and jumps" && (w.ground || "platforms") === "platforms") {
      const a = platforms.begin({ length: s.length, climb: w.climb || 0, player: { size, speed: s.player.speed, jump: s.player.jump || 150 }, things: placed.map((k) => ({ ...k, every: k.count ? Math.max(1, Math.round(8 / k.count)) : 2, moves: k.moves === "walks" || k.moves === "flies to and fro" ? (k.moves === "walks" ? "walks" : "flies") : "stays" })) });
      Object.assign(s, { ledges: a.ledges, goal: a.goal });
      s.player = { ...s.player, jump: s.player.jump || 150, x: a.player.x, y: a.player.y, last: a.ledges[0] };
      s.things = a.things.map((o) => ({ ...o, id: s.ids++, vy: 0 }));
    } else {
      const flat = view === "still" || w.ground === "flat";
      const a = side.begin({ length: s.length, ground: flat ? { tilt: 0, hills: 0, seed } : { tilt: w.tilt || 0, hills: w.hills == null ? 50 : w.hills, seed }, player: { size, speed: s.player.speed, jump: s.player.jump }, things: view === "still" ? [] : placed.map((k) => ({ ...k, every: k.every > 50 ? k.every : Math.max(120, (s.length - 700) / Math.max(1, k.count || 8)) })) });
      s.land = a.land; s.land.base = view === "still" ? H * 0.82 : a.land.base;
      s.player = { ...s.player, x: view === "still" ? W / 2 : a.player.x, y: side.groundAt(s, view === "still" ? W / 2 : a.player.x) - (moves === "flies onward" ? H * 0.35 : 0), grounded: moves !== "flies onward" };
      s.things = a.things.map((o) => ({ ...o, id: s.ids++, vx: 0, vy: 0, face: -1, stride: 0 }));
      if (view === "still") for (const k of placed) for (let i = 0; i < (k.count || 6); i++) { const x = 60 + (W - 120) * ((i + 0.5) / (k.count || 6)), up = k.at === "air" && s.player.jump ? s.player.jump * 0.6 : (k.size || 32) * 0.5; s.things.push({ id: s.ids++, name: k.name, x, y: side.groundAt(s, x) - up, size: k.size || 32, vx: 0, vy: 0, face: -1, stride: 0, gone: false }); }
    }
    for (const o of s.things) { o.home = o.y; o.phase = scene.chance(o.id, 7) * 6.28; }
    s.cam.x = view === "still" ? W / 2 : Math.max(W / 2, s.player.x + (view === "onward" ? W * 0.17 : 0)); s.cam.y = view === "still" ? H / 2 : moves === "flies onward" && s.land ? side.groundAt(s, s.cam.x) - H * 0.3 : s.player.y - (seen === "side" ? H * 0.08 : 0);
    if (seen === "above" && view !== "still") { s.cam.x = Math.max(W / 2, Math.min(s.w - W / 2, s.player.x)); s.cam.y = Math.max(H / 2, Math.min(s.h - H / 2, s.player.y)); }
    return s;
  },
  // Where the ground is under x: the land, the ledge, or none.
  floor: (s, x) => (s.ledges ? ((platforms.under(s, x) || {}).y ?? Infinity) : s.land ? side.groundAt(s, x) : Infinity),
  // What falls falls no faster than the player can cross the view under it.
  fall: (s, k) => { const drop = (s.land ? side.groundAt(s, s.cam.x) - (s.cam.y - H / 2) : H) || H, most = s.player.speed * (drop / W) * 0.9; return Math.max(30, Math.min(k.speed || 160, most)); },
  // Somewhere just outside the view: above it, ahead of it, or on any side.
  edge: (s, comes, size) => { const L = s.cam.x - W / 2, T = s.cam.y - H / 2, m = size;
    if (comes === "from above") return { x: L + m + rnd() * (W - 2 * m), y: T - m };
    if (comes === "from ahead") { const x = L + W + m; if (s.seen === "side") { const g = s.land ? side.groundAt(s, x) : H * 0.8;
        // For a flyer, anywhere in the air it flies in: on the ground it could never be reached, for the ground harms it.
        if (s.moves === "flies onward") return { x, y: T + m + rnd() * Math.max(m, g - T - 3 * m - s.player.size * 0.5) };
        return { x, y: rnd() < 0.5 || !s.player.jump ? g - m * 0.5 : g - s.player.size * 0.5 - s.player.jump * 0.6 }; } return { x, y: T + m + rnd() * (H - 2 * m) }; }
    const side_ = int(0, 3); return side_ === 0 ? { x: L - m, y: T + rnd() * H } : side_ === 1 ? { x: L + W + m, y: T + rnd() * H } : side_ === 2 ? { x: L + rnd() * W, y: T - m } : { x: L + rnd() * W, y: T + H + m }; },
  spawn: (s, k) => {
    const at = world.edge(s, k.comes, k.size || 34), p = s.player, o = { id: s.ids++, name: k.name, x: at.x, y: at.y, size: k.size || 34, vx: 0, vy: 0, face: -1, stride: 0, gone: false, grow: 1, spin: 0 };
    o.home = o.y; o.phase = rnd() * 6.28;
    const how = world.how(k);
    o.speed = Math.min(k.speed || (how === "chases" ? 150 : 90), (p.speed || 260) * 0.7); o.rest = 0; o.alert = 0;
    if (how === "falls") o.vy = world.fall(s, k);
    if (how === "comes at the player") { const sp = Math.min(k.speed || 200, p.speed * 1.2), d = Math.hypot(p.x - o.x, p.y - o.y) || 1; if (k.comes === "from ahead") o.vx = -sp; else { o.vx = ((p.x - o.x) / d) * sp; o.vy = s.seen === "side" ? 0 : ((p.y - o.y) / d) * sp; } }
    if (k.harms && k.comes === "from ahead" && s.seen === "side") s.lastHarm = { t: s.t, d: o.x - p.x, sp: Math.abs(o.vx) || Math.min(k.speed || 200, p.speed * 1.2) };
    s.things.push(o);
  },
  // How a thing moves by itself, as its kind says.
  move: (s, o, k, dt, program) => {
    const p = s.player, how = world.how(k), sp = k.speed || (how === "chases" ? 150 : 90);
    if (!world.BUILT.includes(how)) { const own = program && typeof program.ways === "function" ? program.ways()[how] : null; if (typeof own === "function") own(s, o, k, dt); return; }
    if (how === "falls" || how === "comes at the player") { o.x += o.vx * dt; o.y += o.vy * dt; if (o.vx) o.face = o.vx > 0 ? 1 : -1; o.spin += (o.vx * dt) / (o.size * 0.5);
      const g = world.floor(s, o.x); if (how === "falls" && g < Infinity && o.y > g - o.size * 0.3) { o.gone = true; particles.burst(s.sparks, o.x, g, { n: 6, speed: 70, life: 0.3, color: "rgba(255,255,255,0.6)", size: 2.5, angle: -Math.PI / 2, spread: 2, gravity: 300 }); } return; }
    if (how === "flies to and fro") { o.y = o.home + Math.sin(s.t * 1.6 + o.phase) * p.size * 0.6; o.x += Math.sin(s.t * 0.7 + o.phase) * 30 * dt; o.stride += dt * 2; return; }
    if (how === "rolls" && s.seen === "side") { if (o.x - p.x < W * 1.2 && o.x > p.x - W * 0.5) { o.x -= sp * dt; o.y = world.floor(s, o.x) - o.size * 0.48; o.spin -= (sp * dt) / (o.size * 0.5); } return; }
    if (how === "walks" && s.seen === "side") { if (o.on) { o.x += o.vx * dt; if (o.x < o.on.x + o.size * 0.5 || o.x > o.on.x + o.on.w - o.size * 0.5) { o.vx = -o.vx; o.x = Math.max(o.on.x + o.size * 0.5, Math.min(o.on.x + o.on.w - o.size * 0.5, o.x)); } }
      else { o.vx = o.vx || -sp * 0.6; o.x += o.vx * dt; if (Math.abs(o.x - (o.start ?? (o.start = o.x))) > 160) o.vx = -o.vx; o.y = world.floor(s, o.x) - o.size * 0.48; } o.face = o.vx > 0 ? 1 : -1; o.stride += (Math.abs(o.vx) * dt) / (o.size * 0.42); return; }
    if (s.seen === "above") { o.speed = Math.min(o.speed || sp, p.speed * 0.7); return; } // what moves about above is moved by the above piece's ways, below
    if (how === "chases" || how === "flees" || how === "wanders") { const dir = how === "wanders" ? Math.sign(Math.sin(s.t * 0.5 + o.phase)) : Math.sign((how === "chases" ? p.x - o.x : o.x - p.x) || 1), v = Math.min(sp, p.speed * 0.7) * (how === "wanders" ? 0.5 : 1);
      o.x += dir * v * dt; o.face = dir; o.stride += (v * dt) / (o.size * 0.42); if (s.land && !o.air) o.y = world.floor(s, o.x) - o.size * 0.48; }
  },
  step: (s, e, program) => {
    const c = s.game, p = s.player, pc = c.player || {}, moves = s.moves;
    if (e.type === "key" && ["Space", "ArrowUp", "w"].includes(e.key)) { if (e.down) p.buffer = 0.13; p.held = !!e.down; }
    if (e.type !== "tick" || s.ended) return;
    let dt = e.dt;
    if (s.stop > 0) { s.stop -= dt; dt *= 0.08; }
    s.t += dt;
    const held = e.held || {}, L = held.ArrowLeft || held.a, R = held.ArrowRight || held.d, U = held.ArrowUp || held.w, D = held.ArrowDown || held.s, pointer = e.pointer || {};
    const jumps = p.jump > 0 && ["runs onward", "runs and jumps", "left and right"].includes(moves), shoots = pc.shoots;
    p.buffer = Math.max(0, p.buffer - dt); p.cool = Math.max(0, p.cool - dt); p.hurt = Math.max(0, p.hurt - dt); p.safe = Math.max(0, p.safe - dt);
    // ── how the player moves ──
    if (s.seen === "above") {
      const sub = { ...s, player: p, things: [] };
      let ax = (R ? 1 : 0) - (L ? 1 : 0), ay = (D ? 1 : 0) - (U ? 1 : 0);
      if (pointer.down && Number.isFinite(pointer.x)) { const wx = s.cam.x - W / 2 + pointer.x - p.x, wy = s.cam.y - H / 2 + pointer.y - p.y, d = Math.hypot(wx, wy); if (d > p.size * 0.4) { ax = wx / d; ay = wy / d; } }
      if (moves === "steers") { p.turn += ((R ? 1 : 0) - (L ? 1 : 0)) * 3.1 * dt; const go = U ? 1 : D ? -0.4 : 0; p.vx += Math.cos(p.turn) * go * p.speed * 2.2 * dt; p.vy += Math.sin(p.turn) * go * p.speed * 2.2 * dt; const drag = Math.exp(-1.6 * dt); p.vx *= drag; p.vy *= drag; }
      else { const n = Math.hypot(ax, ay) || 1, k = 1 - Math.exp(-14 * dt); p.vx += ((ax / n) * p.speed - p.vx) * k; p.vy += ((ay / n) * p.speed - p.vy) * k; }
      const v = Math.hypot(p.vx, p.vy); if (v > p.speed) { p.vx *= p.speed / v; p.vy *= p.speed / v; }
      above.move(sub, p, p.vx * dt, p.vy * dt, p.size * 0.32); if (Math.abs(p.vx) > 8) p.face = p.vx > 0 ? 1 : -1;
      p.stride += (Math.hypot(p.vx, p.vy) * dt) / (p.size * 0.42);
      s.chaseAt -= dt; if (s.chaseAt <= 0) { s.chaseAt = 0.3; s.chase = above.ways(s, above.cellAt(s, p.x, p.y)); }
    } else if (moves === "flies onward") {
      p.vx = p.speed; p.x += p.vx * dt; if (p.buffer > 0) { p.vy = -Math.sqrt(2 * world.G * Math.max(60, p.jump || 90)) * 0.75; p.buffer = 0; p.squash = 1.25; play("jump"); }
      p.vy += world.G * 0.7 * dt; p.y += p.vy * dt; p.turn = Math.max(-0.5, Math.min(0.6, p.vy / 900)); p.stride += dt * 6;
      const g = world.floor(s, p.x), top = s.cam.y - H / 2 + p.size * 0.5; if (p.y > g - p.size * 0.4) { p.y = g - p.size * 0.4; p.vy = -380; world.harm(s, null, program); } if (p.y < top) { p.y = top; p.vy = Math.max(0, p.vy); }
    } else {
      const onward = moves === "runs onward";
      if (onward) { const slope = s.land ? side.angleAt(s, p.x) : 0; p.vx = p.speed = Math.max(pc.least || 80, Math.min(pc.most || 520, p.speed + ((pc.gain == null ? 8 : pc.gain) + 420 * Math.sin(slope) * (p.grounded ? 1 : 0)) * dt - (L || D ? 520 * dt : 0))); }
      else if (moves === "follows the pointer") { if (Number.isFinite(pointer.x) && pointer.x >= 0) { const tx = s.cam.x - W / 2 + pointer.x; p.vx = Math.max(-p.speed, Math.min(p.speed, (tx - p.x) * 10)); } else p.vx *= Math.exp(-8 * dt); }
      else { const dir = (R ? 1 : 0) - (L ? 1 : 0), k = 1 - Math.exp(-(p.grounded ? 16 : dir ? 7 : 0.5) * dt); p.vx += (dir * p.speed - p.vx) * k; if (dir) p.face = dir; }
      p.x += p.vx * dt; if (s.view === "still") p.x = Math.max(p.size * 0.5, Math.min(W - p.size * 0.5, p.x));
      p.coyote = p.grounded ? 0.1 : Math.max(0, p.coyote - dt);
      if (jumps && p.buffer > 0 && (p.grounded || p.coyote > 0)) { p.vy = -Math.sqrt(2 * world.G * p.jump); p.grounded = false; p.coyote = 0; p.buffer = 0; p.squash = 1.3; play("jump"); }
      const was = p.y, g = world.floor(s, p.x), cut = moves === "runs and jumps" && !p.grounded && p.vy < 0 && !p.held && !(held.Space || held.ArrowUp || held.w) ? 2.4 : 1;
      if (!p.grounded) { p.vy += world.G * cut * dt; p.y += p.vy * dt; if (p.vy >= 0 && was <= g + 1 && p.y >= g) { p.y = g; p.vy = 0; p.grounded = true; p.squash = 0.72; if (s.ledges) p.last = platforms.under(s, p.x); play("step"); particles.burst(s.sparks, p.x, g, { n: 7, speed: 90, life: 0.35, color: ((c.world || {}).land || {}).soil || "#7a5a3f", size: 3, angle: -Math.PI / 2, spread: 2.2, gravity: 400 }); } }
      else if (g === Infinity || g > p.y + 2) { p.grounded = false; p.coyote = 0.1; } else p.y = g;
      const stridden = Math.floor(p.stride / Math.PI); p.stride += (Math.abs(p.vx) * dt) / (p.size * 0.42);
      if (p.grounded && Math.abs(p.vx) > 40 && Math.floor(p.stride / Math.PI) !== stridden) { p.squash = Math.min(p.squash, 0.94); particles.burst(s.sparks, p.x - p.face * p.size * 0.2, p.y, { n: 2, speed: 40, life: 0.3, color: "rgba(255,255,255,0.5)", size: 2.5, angle: Math.PI, spread: 1.2, gravity: -20 }); }
      if (onward) p.face = 1; else if (Math.abs(p.vx) > 20) p.face = p.vx > 0 ? 1 : -1;
      // A fall goes back to the last ledge stood on.
      if (p.y > (s.cam.y + H * 1.1)) { world.harm(s, null, program); const l = p.last || (s.ledges || [])[0]; if (l) { p.x = l.x + Math.min(l.w * 0.3, 60); p.y = l.y; p.vx = 0; p.vy = 0; p.grounded = true; } }
    }
    p.squash += (1 - p.squash) * Math.min(1, 9 * dt);
    // ── shots ──
    if (shoots && p.cool <= 0 && (jumps ? held.f : held.Space || p.buffer > 0)) { p.cool = 0.28; if (!jumps) p.buffer = 0; const up = moves === "left and right" || moves === "follows the pointer"; s.shots.push({ x: p.x, y: p.y - (s.seen === "side" ? p.size * 0.5 : 0), vx: up ? 0 : (s.seen === "above" ? Math.cos(p.turn || (p.face > 0 ? 0 : Math.PI)) : p.face) * 720, vy: up ? -720 : s.seen === "above" && moves === "steers" ? Math.sin(p.turn) * 720 : 0, life: 1.2 }); play("shoot"); }
    for (const b of s.shots) { b.x += b.vx * dt; b.y += b.vy * dt; b.life -= dt; }
    // ── what comes ──
    // What comes comes sooner as the run goes on (as time goes, where it goes nowhere), and never so soon it cannot be got by.
    const on = s.view === "onward" ? Math.min(1, s.player.x / s.length) : Math.min(1, s.t / 240);
    for (const k of c.things || []) { if (!k.comes || k.comes === "placed") continue; const gap = Math.max(0.25, k.every || 1.5) * (1 - 0.45 * on); s.due[k.name] = (s.due[k.name] ?? gap * 0.6) - dt; const now = s.things.filter((o) => o.name === k.name && !o.gone).length; if (s.due[k.name] <= 0 && now < (k.count || 8) && world.roomFor(s, k)) { s.due[k.name] = gap; world.spawn(s, k); } }
    // ── how each thing moves, and what touches what ──
    if (s.seen === "above") { const moving = s.things.filter((o) => { const k = world.kind(s, o.name); return world.about(k) !== "stays" && (k.comes || "placed") === "placed"; });
      const sub = { ...s, things: moving, course: { ...c, things: (c.things || []).map((k) => ({ ...k, moves: world.about(k) })) } };
      for (const o of moving) { const was = o.gone; above.stepOne(sub, o, dt); o.gone = was; } }
    for (const o of s.things) if (!o.gone) { const k = world.kind(s, o.name); if (!(s.seen === "above" && world.about(k) !== "stays" && (k.comes || "placed") === "placed")) world.move(s, o, k, dt, program); o.grow = Math.min(1, (o.grow ?? 1) + dt * 3); }
    const pr = p.size * 0.36, py = p.y - (s.seen === "side" ? p.size * 0.5 : 0);
    for (const o of s.things) {
      if (o.gone) continue;
      const k = world.kind(s, o.name);
      for (const b of s.shots) if (b.life > 0 && k.beaten === "by a shot" && Math.hypot(b.x - o.x, b.y - o.y) < o.size * 0.5 + 6) { b.life = 0; world.beat(s, o, k, program); break; }
      if (o.gone || (o.grow ?? 1) < 0.6 || Math.abs(o.x - p.x) > o.size + p.size || Math.hypot(o.x - p.x, o.y - py) > pr + o.size * 0.36) continue;
      if (k.harms) {
        if (k.beaten === "by landing on it" && s.seen === "side" && p.vy > 0 && py < o.y - o.size * 0.15) { world.beat(s, o, k, program); p.vy = -Math.sqrt(2 * world.G * Math.max(60, p.jump || 100) * 0.55); continue; }
        if (p.safe > 0) continue;
        world.harm(s, o, program, k);
        if (s.seen === "above") { const d = Math.hypot(p.x - o.x, p.y - o.y) || 1; p.vx = ((p.x - o.x) / d) * 380; p.vy = ((p.y - o.y) / d) * 380; o.rest = 1.5; o.after = false; }
        else if (moves === "runs onward") { p.speed *= k.slows == null ? 0.5 : k.slows; o.gone = true; }
        else { p.vx = (p.x < o.x ? -1 : 1) * p.speed * 0.9; if (s.seen === "side" && moves !== "flies onward") { p.vy = -420; p.grounded = false; } if (["falls", "comes at the player"].includes(k.moves || "")) o.gone = true; }
      } else if (k.worth || !k.harms) {
        o.gone = true; s.streak += 1; const times = 1 + Math.min(3, Math.floor(s.streak / 5)), worth = (k.worth || 0) * times;
        s.score += worth; s.got[o.name] = (s.got[o.name] || 0) + 1; play("chime", 1 + 0.05 * Math.min(s.streak, 12));
        particles.burst(s.sparks, o.x, o.y, { n: 12, speed: 130, life: 0.45, color: "#ffe08a", size: 3, gravity: s.seen === "side" ? 200 : 0 });
        if (worth) s.texts.push({ x: o.x, y: o.y - o.size * 0.4, words: `+${worth}${times > 1 ? `  ×${times}` : ""}`, life: 0.8 });
        if (s.seen === "above" && k.back !== false && (k.comes || "placed") === "placed") above.add(s, { ...k }, Math.max(W, H) * 0.4, o.id * 13 + 7, -0.8);
        if (program && program.collected) program.collected(s, o);
      }
    }
    // What has gone by, fallen past the ground or left the view behind it, is gone.
    const left = s.cam.x - W / 2 - 200, right = s.cam.x + W / 2 + 400, bottom = s.cam.y + H / 2 + 200, top = s.cam.y - H / 2 - 400;
    s.things = s.things.filter((o) => !o.gone && !((world.kind(s, o.name).comes || "placed") !== "placed" && (o.x < left || o.x > right || o.y > bottom || o.y < top)) && !(s.view === "onward" && o.x < s.cam.x - W));
    for (const o of s.things) if (s.seen === "above" && o.id >= s.ids) s.ids = o.id + 1;
    s.shots = s.shots.filter((b) => b.life > 0);
    s.sparks = particles.step(s.sparks, dt); s.texts = s.texts.filter((t) => (t.life -= dt) > 0);
    // ── the view ──
    const kx = 1 - Math.exp(-5 * dt);
    if (s.view === "onward") { s.cam.x += (p.x + W * 0.17 + Math.min(120, Math.abs(p.vx) * 0.15) - s.cam.x) * kx; s.cam.y += ((s.moves === "flies onward" && s.land ? side.groundAt(s, s.cam.x) - H * 0.3 : p.y - H * 0.08) - s.cam.y) * (1 - Math.exp(-3 * dt)); }
    else if (s.view === "follow" && s.seen === "side") { s.cam.x += (p.x + W * 0.15 * p.face - s.cam.x) * kx; const ground = p.last ? p.last.y : p.grounded ? p.y : s.cam.y + H * 0.12; s.cam.y += (ground - H * 0.12 - s.cam.y) * (1 - Math.exp(-3 * dt)); }
    else if (s.view === "follow") { s.cam.x += (Math.max(W / 2, Math.min(s.w - W / 2, p.x + p.vx * 0.18)) - s.cam.x) * kx; s.cam.y += (Math.max(H / 2, Math.min(s.h - H / 2, p.y + p.vy * 0.18)) - s.cam.y) * kx; }
    s.cam.shake = Math.max(0, s.cam.shake - 40 * dt);
    world.ends(s);
  },
  harm: (s, o, program, k = {}) => {
    const p = s.player; if (p.safe > 0) return;
    if (s.lives) s.lives -= 1; s.streak = 0; p.hurt = 0.6; p.safe = 1.2; s.cam.shake = 9; s.stop = 0.09; play("hit");
    particles.burst(s.sparks, p.x, p.y - (s.seen === "side" ? p.size * 0.5 : 0), { n: 14, speed: 160, life: 0.5, color: "#ffd0c0", size: 3, gravity: s.seen === "side" ? 500 : 0 });
    if (o && program && program.touched) program.touched(s, o);
    if (s.game.lives && s.lives <= 0) { s.ended = { won: false, say: o ? `caught by ${o.name}` : "fell" }; play("lose"); }
  },
  beat: (s, o, k, program) => { o.gone = true; s.streak += 1; const worth = (k.worth || 10) * (1 + Math.min(3, Math.floor(s.streak / 5))); s.score += worth; play("pick"); s.stop = 0.05;
    particles.burst(s.sparks, o.x, o.y, { n: 14, speed: 170, life: 0.5, color: "#ffffff", size: 3, gravity: s.seen === "side" ? 500 : 0 }); s.texts.push({ x: o.x, y: o.y - o.size * 0.5, words: `+${worth}`, life: 0.8 });
    if (program && program.beaten) program.beaten(s, o); },
  ends: (s) => {
    if (s.ended) return;
    const e = world.conditions(s).find((x) => x.holds && x.ends);
    if (e) { s.ended = { won: e.then === "wins", say: e.say }; play(e.then === "wins" ? "win" : "lose"); }
  },
  // Each way the world says it ends, as it stands: what it is, whether it holds now, how it ends, and what is said where it
  // does. The world ends by the first that holds, so what is checked of how it ends is what ends it. The last life lost is
  // ended where the life is lost, and is here so that it is said with the rest.
  conditions: (s) => {
    const c = s.game, scored = `${s.score} scored`, out = [];
    if (c.goal) out.push({ said: `the score reaches ${c.goal}: wins`, holds: s.score >= c.goal, then: "wins", say: scored, ends: true });
    if (s.goal) out.push({ said: "the goal is reached: wins", holds: !!(s.player.grounded && s.player.x >= s.goal.x), then: "wins", say: scored, ends: true });
    if (s.view === "onward") out.push({ said: "the far end is reached: wins", holds: s.player.x >= s.length, then: "wins", say: scored, ends: true });
    const placed = (c.things || []).filter((k) => !k.harms && k.worth && (k.comes || "placed") === "placed" && k.back === false);
    if (placed.length && placed.length === (c.things || []).filter((k) => !k.harms && k.worth).length) out.push({ said: "everything to be had is taken: wins", holds: !s.things.some((o) => !o.gone && !world.kind(s, o.name).harms), then: "wins", say: "everything was taken", ends: true });
    if (c.time) out.push({ said: `time runs out after ${c.time} seconds: ${c.goal ? "loses" : "wins"}`, holds: s.t >= c.time, then: c.goal ? "loses" : "wins", say: c.goal ? `${s.score} of ${c.goal}` : scored, ends: true });
    if (c.lives) out.push({ said: "the last life is lost: loses", holds: s.lives <= 0, then: "loses", say: "the last life lost", ends: false });
    return out;
  },
  // Where pressing the pointer does something, for a player who follows it: toward each thing to be had, on the view.
  targets: (s) => (s.ended || s.moves !== "follows the pointer" && !(s.seen === "above" && s.moves === "any way") ? [] : s.things.filter((o) => !o.gone && !world.kind(s, o.name).harms)
    .map((o) => ({ x: Math.max(0, Math.min(W, o.x - s.cam.x + W / 2)), y: Math.max(0, Math.min(H, o.y - s.cam.y + H / 2)) }))),
  over: (s) => s.ended,
  hud: (s) => { const c = s.game; return [{ label: "Score", value: s.score }, ...(c.things || []).filter((k) => !k.harms && k.worth).map((k) => ({ label: k.name, value: s.got[k.name] || 0 })),
    ...(c.lives ? [{ label: "Lives", value: s.lives }] : []), ...(s.streak >= 5 ? [{ label: "Streak", value: `×${1 + Math.min(3, Math.floor(s.streak / 5))}` }] : []),
    ...(c.time ? [{ label: "Time", value: `${Math.max(0, Math.ceil(c.time - s.t))}s` }] : []), ...(c.goal ? [{ label: "Goal", value: c.goal }] : []),
    ...(s.view === "onward" || s.goal ? [{ label: "Distance", value: `${Math.min(100, Math.round((100 * s.player.x) / (s.goal ? s.goal.x : s.length)))}%` }] : [])]; },
  draw: (s, g) => {
    const c = s.game, w = c.world || {}, p = s.player, land = world.ground(s), top = land.top, soil = land.soil, sky = world.sky(s), lit = light.of(sky), under = sky.kind === "sea";
    // What is behind it.
    if (s.seen === "above") { if ((w.floor || "grass") === "space") { scene.sky(g, { kind: "space" }); scene.stars(g, { n: 140, seed: 1, scroll: { x: s.cam.x * 0.15, y: s.cam.y * 0.15 } }); } else scene.floor(g, { kind: w.floor || "grass", scroll: { x: s.cam.x - W / 2, y: s.cam.y - H / 2 }, seed: 1 }); }
    else { side.far({ ...s, course: { land: { top } } }, g, { sky, shape: under ? "reef" : land.far === "reef" ? "hills" : land.far, far: under ? side.mix(scene.shade(sky.mid, -0.35), "#2a5f5a", 0.4) : undefined });
      // What stands between the far hills and the land takes on the colour of the air between, and the air is thicker low down.
      // Under the water and in space nothing grows or is built there.
      if (w.scenery === "forest" && !under && w.floor !== "space") scene.trees(g, { y: H * 0.72, size: 120, color: side.mix(side.mix(scene.shade(top, -0.45), "#3a4a3a", 0.3), sky.mid, 0.2), seed: 5, scroll: s.cam.x * 0.55 });
      if (w.scenery === "town" && !under && w.floor !== "space") scene.skyline(g, { y: H * 0.74, tall: 150, color: side.mix(side.mix(scene.shade(top, -0.5), "#38405a", 0.5), sky.mid, 0.2), seed: 4, scroll: s.cam.x * 0.45 });
      if (w.scenery === "forest" || w.scenery === "town") g.screen((d) => { const f = d.ctx.createLinearGradient(0, H * 0.5, 0, H * 0.76); f.addColorStop(0, scene.rgba(sky.bottom, 0)); f.addColorStop(1, scene.rgba(sky.bottom, 0.28)); d.ctx.globalAlpha = 1; d.ctx.fillStyle = f; d.ctx.fillRect(0, H * 0.5, W, H * 0.26); }); }
    const sx = s.cam.shake ? Math.sin(s.t * 91) * s.cam.shake : 0, sy = s.cam.shake ? Math.cos(s.t * 77) * s.cam.shake : 0, L = s.cam.x - W / 2 - 60, R = s.cam.x + W / 2 + 60;
    g.ctx.save(); g.ctx.translate(W / 2 - s.cam.x + sx, H / 2 - s.cam.y + sy);
    // The ground: the land, the ledges, or nothing.
    if (s.land) { const edge = []; for (let x = L; x <= R; x += 10) edge.push([x, side.groundAt(s, x)]); const deep = Math.max(...edge.map((e) => e[1])) + H, f = g.ctx.createLinearGradient(0, s.cam.y - H * 0.2, 0, s.cam.y + H * 0.6); f.addColorStop(0, scene.shade(soil, 0.08)); f.addColorStop(1, scene.shade(soil, -0.45));
      g.ctx.fillStyle = f; g.ctx.beginPath(); g.ctx.moveTo(L, deep); edge.forEach(([x, y]) => g.ctx.lineTo(x, y)); g.ctx.lineTo(R, deep); g.ctx.closePath(); g.ctx.fill(); g.ctx.lineJoin = "round"; g.ctx.lineCap = "round";
      [[18, scene.shade(top, -0.22)], [12, top], [3, scene.shade(top, 0.28)]].forEach(([wide, colour], i) => { g.ctx.strokeStyle = colour; g.ctx.lineWidth = wide; g.ctx.beginPath(); edge.forEach(([x, y], j) => (j ? g.ctx.lineTo(x, y + (i === 2 ? -4 : 3)) : g.ctx.moveTo(x, y + (i === 2 ? -4 : 3)))); g.ctx.stroke(); });
      world.lies(s, g, land, L, R); }
    if (s.ledges) { const deep = Math.max(...s.ledges.map((l) => l.y)) + 160; g.ctx.fillStyle = { water: "#2f7fc0", lava: "#d0461c", clouds: "#e9eef6", pit: "#1c1720" }[w.below || "water"] || "#2f7fc0"; g.ctx.fillRect(L, deep, R - L, H * 2);
      for (const l of s.ledges) { if (l.x > R || l.x + l.w < L) continue; const body = g.ctx.createLinearGradient(0, l.y, 0, l.y + 90); body.addColorStop(0, scene.shade(soil, 0.05)); body.addColorStop(1, scene.shade(soil, -0.4)); g.ctx.fillStyle = body; g.ctx.beginPath(); g.ctx.moveTo(l.x + 6, l.y); g.ctx.lineTo(l.x + l.w - 6, l.y); g.ctx.quadraticCurveTo(l.x + l.w + 4, l.y + 40, l.x + l.w - 24, l.y + 86); g.ctx.lineTo(l.x + 24, l.y + 86); g.ctx.quadraticCurveTo(l.x - 4, l.y + 40, l.x + 6, l.y); g.ctx.fill();
        g.rect(l.x, l.y - 6, l.w, 16, scene.shade(top, -0.2), { r: 8 }); g.rect(l.x, l.y - 8, l.w, 12, top, { r: 7 }); g.rect(l.x + 6, l.y - 7, l.w - 12, 3, scene.shade(top, 0.3), { r: 2 }); }
      if (s.goal) { const fx = s.goal.x, fy = s.goal.y; g.line(fx, fy - 8, fx, fy - 120, "#e8e8e8", 5); g.ctx.fillStyle = "#ff5a5f"; g.ctx.beginPath(); g.ctx.moveTo(fx, fy - 120); for (let i = 0; i <= 10; i++) g.ctx.lineTo(fx + i * 6, fy - 120 + Math.sin(s.t * 6 + i * 0.6) * 4 + i * 1.5); for (let i = 10; i >= 0; i--) g.ctx.lineTo(fx + i * 6, fy - 84 + Math.sin(s.t * 6 + i * 0.6) * 4 - i * 1.5); g.ctx.closePath(); g.ctx.fill(); } }
    // Where a run onward ends: two posts and a chequered banner across the land.
    if (s.view === "onward" && s.land && s.length > L - 200 && s.length < R + 200) { const fx = s.length, fy = side.groundAt(s, fx), tall = 170;
      for (const dx of [-72, 72]) { g.rect(fx + dx - 5, fy - tall, 10, tall + 4, "#e9e4da", { r: 3 }); g.rect(fx + dx - 5, fy - tall, 3, tall, "#ffffff", { alpha: 0.6 }); }
      for (let i = 0; i < 14; i++) for (let j = 0; j < 2; j++) g.rect(fx - 70 + i * 10, fy - tall + 4 + j * 10 + Math.sin(s.t * 4 + i * 0.5) * 2, 10.5, 10.5, (i + j) % 2 ? "#1c1f26" : "#ffffff"); }
    // Everything that stands, in order down the view where it is seen from above.
    const all = [];
    for (const t of s.stands || []) if (t.x > L - t.size && t.x < R + t.size) all.push({ y: t.y, draw: () => { light.shadow(g, t.x, t.y + t.r * 0.4, t.r * 2.2, t.r * 0.8, 0.28); g.lit(t.x, t.y - t.size * 0.38, t.size, (d) => figures.draw(d, ((w.stands || {}).kind) || "rock", 0, 0, { size: t.size, t: 0 }), { ...lit, key: ((w.stands || {}).kind) || "rock" }); } });
    for (const o of s.things) {
      if (o.gone || o.x < L - o.size || o.x > R + o.size) continue;
      const k = world.kind(s, o.name), how = world.how(k), grow = ease.out(Math.max(0, Math.min(1, o.grow ?? 1))), size = o.size * grow, bob = k.harms ? 0 : Math.sin(s.t * 3 + o.id) * 3, onGround = s.seen === "side" && s.land && !o.air && !["falls", "flies to and fro", "comes at the player"].includes(how) && Math.abs(world.floor(s, o.x) - o.y) < o.size;
      if (size <= 0.5) continue;
      all.push({ y: s.seen === "above" ? o.y : 0, draw: () => {
        if (s.seen === "above") light.shadow(g, o.x, o.y + size * 0.42, size * 0.8, size * 0.22, 0.22); else if (onGround) g.ellipse(o.x, world.floor(s, o.x) + 2, size * 0.4, size * 0.08, "#000", { alpha: 0.2 });
        g.ctx.save(); g.ctx.shadowColor = k.harms ? "rgba(30,12,0,0.85)" : "rgba(255,236,160,0.95)"; g.ctx.shadowBlur = k.harms ? 10 : 16;
        g.litPicture(k.picture || o.name, o.x, o.y + bob, {
          size, turn: how === "rolls" ? o.spin : 0, flip: (o.face || -1) < 0 && how !== "stays" && how !== "falls",
          t: (o.stride || 0) / (2 * Math.PI),
          otherwise: k.harms ? (how === "falls" ? "rock" : how !== "stays" ? (s.seen === "above" ? "dog" : "bird") : "rock") : "gem",
        }, lit); g.ctx.restore();
        const glint = (s.t * 0.6 + o.id * 0.37) % 1; if (!k.harms && glint < 0.14) { const r = size * 0.28 * Math.sin((glint / 0.14) * Math.PI), gx = o.x + size * 0.22, gy = o.y + bob - size * 0.22; g.line(gx - r, gy, gx + r, gy, "#ffffff", 2, { alpha: 0.9 }); g.line(gx, gy - r, gx, gy + r, "#ffffff", 2, { alpha: 0.9 }); }
        if (o.alert > 0) g.text("!", o.x, o.y - size * 0.75, { size: 26, weight: 900, color: "#ffdf5a", align: "center", glow: 6, glowColor: "#000", alpha: Math.min(1, o.alert * 3) });
      } });
    }
    const steer = s.moves === "steers", runs = s.seen === "side" && p.grounded && Math.abs(p.vx) > 30;
    all.push({ y: s.seen === "above" ? p.y : 1, draw: () => {
      if (s.seen === "above") light.shadow(g, p.x, p.y + p.size * 0.42, p.size * 0.8, p.size * 0.22, 0.25);
      else { const fl = world.floor(s, p.x); if (fl < Infinity && fl >= p.y) { const high = fl - p.y; g.ellipse(p.x, fl + 2, p.size * 0.38 * Math.max(0.4, 1 - high / 300), p.size * 0.07, "#000", { alpha: 0.22 * Math.max(0.3, 1 - high / 300) }); } }
      const rise = (runs || (s.seen === "above" && Math.hypot(p.vx, p.vy) > 30 && !steer)) ? Math.abs(Math.sin(p.stride)) * p.size * 0.07 : 0, lean = runs ? (p.vx / Math.max(1, p.speed)) * 0.12 * (s.moves === "runs onward" ? 1.8 : 1) : 0;
      g.at(p.x, p.y - rise, steer ? p.turn : s.moves === "flies onward" ? p.turn : lean, (d) => { d.ctx.scale(1 / Math.sqrt(p.squash), p.squash); d.lit(0, s.seen === "side" ? -p.size / 2 : 0, p.size, (q) => q.picture((c.player && c.player.picture) || "player", 0, 0, { size: p.size, flip: !steer && p.face < 0, t: p.stride / (2 * Math.PI), alpha: p.hurt > 0 || (p.safe > 0 && Math.floor(p.safe * 12) % 2) ? 0.5 : 1, otherwise: steer ? "boat" : s.moves === "flies onward" ? "bird" : "walker" }), lit); });
    } });
    (s.seen === "above" ? all.sort((a, b) => a.y - b.y) : all).forEach((d) => d.draw());
    for (const b of s.shots) { g.line(b.x, b.y, b.x - Math.sign(b.vx || 0) * 16, b.y - Math.sign(b.vy || 0) * 16, "#fff3b0", 4, { glow: 8, glowColor: "#ffd24a" }); }
    particles.draw(s.sparks, g);
    for (const t of s.texts) g.text(t.words, t.x, t.y - (0.8 - t.life) * 60, { size: 20, weight: 800, color: "#fff7cf", align: "center", alpha: Math.min(1, t.life * 2.5), glow: 6, glowColor: "#000" });
    g.ctx.restore();
    // What is nearest passes in front, faster than the land; then the weather, and everything in the colours of the one light.
    if (s.view === "onward" && s.land && w.scenery !== "none") scene.near(g, { kind: w.scenery === "town" && !under ? "posts" : ["blades", "weed"].includes(land.lies) ? "grass" : "stones", color: scene.mix(scene.shade(soil, -0.62), sky.top, 0.25), scroll: s.cam.x * 1.3, tall: 84, many: 0.3 });
    // Under the water what breathes there rises: bubbles, each its own size and speed, wobbling as they go.
    if (under && s.seen === "side") g.screen((d) => { for (let i = 0; i < 26; i++) { const r = scene.chance(i, 17), q = scene.chance(i + 40, 17), size = 2 + 5 * q, y = H + 20 - (((s.t * (30 + 50 * r) + r * 900) % (H + 40))), x = ((r * W * 1.7 - s.cam.x * (0.2 + 0.5 * q)) % W + W) % W + Math.sin(s.t * 2 + i) * 6;
      d.circle(x, y, size, "rgba(220,245,255,0.14)", { line: "rgba(230,250,255,0.55)", width: 1.2 }); d.circle(x - size * 0.35, y - size * 0.35, size * 0.28, "rgba(255,255,255,0.7)"); } });
    const falls = w.weather && w.weather !== "none" ? w.weather : ({ storm: "rain", snow: "snow" })[w.sky] || ""; if (s.seen === "side" && weather[falls]) weather[falls](g, { wind: 0.25 });
    if (w.sky === "storm" && s.seen === "side" && s.t % 7.3 < 0.14) { weather.lightning(g, W * (0.2 + 0.6 * scene.chance(Math.floor(s.t / 7.3), 4)), Math.floor(s.t / 7.3)); light.flash(g, "#dfe8ff", 0.3); }
    if (s.seen === "side" || w.floor === "space") light.grade(g, sky, 0.14);
    // Where nothing to be had is in view in a world bigger than the view, an arrow at the edge points to the nearest.
    if (s.view === "follow" && s.seen === "above") { const take = s.things.filter((o) => !o.gone && !world.kind(s, o.name).harms), seen = take.some((o) => Math.abs(o.x - s.cam.x) < W / 2 && Math.abs(o.y - s.cam.y) < H / 2);
      if (take.length && !seen) { const o = take.reduce((a, b) => (Math.hypot(a.x - p.x, a.y - p.y) < Math.hypot(b.x - p.x, b.y - p.y) ? a : b)), a = Math.atan2(o.y - s.cam.y, o.x - s.cam.x), k = Math.min((W / 2 - 34) / Math.abs(Math.cos(a) || 1e-6), (H / 2 - 34) / Math.abs(Math.sin(a) || 1e-6));
        g.at(W / 2 + Math.cos(a) * k, H / 2 + Math.sin(a) * k, a, (d) => { d.ctx.fillStyle = "#ffe08a"; d.ctx.strokeStyle = "rgba(0,0,0,0.6)"; d.ctx.lineWidth = 3; d.ctx.beginPath(); d.ctx.moveTo(14, 0); d.ctx.lineTo(-9, -11); d.ctx.lineTo(-4, 0); d.ctx.lineTo(-9, 11); d.ctx.closePath(); d.ctx.stroke(); d.ctx.fill(); }); } }
    if (s.seen === "above") light.edges(g, (w.floor === "space") ? 0.4 : 0.22);
    if (p.hurt > 0.45) g.screen((d) => d.rect(0, 0, W, H, "#ff4040", { alpha: (p.hurt - 0.45) * 1.2 }));
  },
};
//? (() => { seed = 4; const P = {}, s = world.begin({ player: { moves: "left and right", speed: 300, jump: 0 }, things: [{ name: "Stars", worth: 10, comes: "from above", every: 0.8, count: 4, speed: 900 }], time: 60 }); for (let i = 0; i < 60 * 30 && !s.ended; i++) { const t = s.things.filter((o) => !o.gone).sort((a, b) => b.y - a.y)[0]; const held = t ? (t.x > s.player.x + 8 ? { ArrowRight: true } : t.x < s.player.x - 8 ? { ArrowLeft: true } : {}) : {}; world.step(s, { type: "tick", dt: 1 / 60, held, pointer: { x: -1, y: -1, down: false } }, P); } const drop = side.groundAt(s, W / 2) - (s.cam.y - H / 2); return s.score >= 100 && s.view === "still" && world.fall(s, { speed: 900 }) <= 300 * (drop / W) * 0.9 + 1e-9; })()
//? (() => { seed = 2; const s = world.begin({ player: { moves: "left and right", jump: 0, shoots: true }, things: [{ name: "Rocks", harms: true, comes: "from above", every: 0.5, count: 6, beaten: "by a shot", worth: 5 }], lives: 9, time: 60 }); for (let i = 0; i < 60 * 20 && !s.ended; i++) { const t = s.things.filter((o) => !o.gone)[0]; world.step(s, { type: "tick", dt: 1 / 60, held: { Space: true, ...(t ? (t.x > s.player.x + 6 ? { ArrowRight: true } : t.x < s.player.x - 6 ? { ArrowLeft: true } : {}) : {}) }, pointer: { x: -1, y: -1, down: false } }, {}); } return s.score > 0; })()
//? (() => { const run = (gate) => { seed = 7; const keep = world.roomFor; if (!gate) world.roomFor = () => true; const s = world.begin({ world: { length: 9000 }, player: { moves: "runs onward", jump: 150 }, things: [{ name: "Logs", harms: true, comes: "from ahead", every: 0.6, count: 9, size: 40 }, { name: "Rocks", harms: true, comes: "from ahead", every: 0.9, count: 9, size: 30 }], lives: 99 }); const reached = new Set(), arrive = []; for (let i = 0; i < 60 * 40 && !s.ended; i++) { world.step(s, { type: "tick", dt: 1 / 60, held: {} }, {}); for (const o of s.things) if (!reached.has(o.id) && world.kind(s, o.name).harms && o.x - o.size / 2 <= s.player.x + s.player.size / 2) { reached.add(o.id); arrive.push(s.t); } } world.roomFor = keep; const air = (2 * Math.sqrt(2 * world.G * 150)) / world.G; return { n: arrive.length, under: arrive.slice(1).filter((t, i) => t - arrive[i] < air + world.SEE).length }; }, proved = run(true), not = run(false); return proved.n > 15 && proved.under === 0 && not.under > 10; })()
//? (() => { const s = world.begin({ world: { length: 6000, sky: "day" }, player: { moves: "runs onward" } }), first = world.sky(s); s.player.x = 6000; const last = world.sky(s); s.game.world.passes = false; return first.kind === "day" && last.kind === "dusk" && world.sky(s).kind === "day" && last.sun.y > first.sun.y; })()
//? (() => { seed = 5; const s = world.begin({ world: { length: 6000 }, player: { moves: "flies onward", jump: 90 }, things: [{ name: "Seeds", worth: 5, comes: "from ahead", every: 0.3, count: 8 }], lives: 3 }); for (let i = 0; i < 60 * 4; i++) { if (i % 20 === 0) world.step(s, { type: "key", key: "Space", down: true }, {}); world.step(s, { type: "tick", dt: 1 / 60, held: {} }, {}); } return s.things.length > 3 && s.things.every((o) => o.y < world.floor(s, o.x) - o.size); })()
//? (() => { seed = 3; const s = world.begin({ world: { length: 4000 }, player: { moves: "flies onward", jump: 90 }, things: [], lives: 3 }); for (let i = 0; i < 60 * 3; i++) { if (i % 20 === 0) world.step(s, { type: "key", key: "Space", down: true }, {}); world.step(s, { type: "tick", dt: 1 / 60, held: {} }, {}); } const flew = s.lives === 3 && s.player.x > 600; for (let i = 0; i < 60 * 4; i++) world.step(s, { type: "tick", dt: 1 / 60, held: {} }, {}); return flew && s.lives < 3; })()
//? (() => { seed = 1; const s = world.begin({ seen: "from above", world: { width: 2400, height: 1600, stands: { kind: "tree", many: 0.2 } }, player: { moves: "any way", size: 52 }, things: [{ name: "Fish", worth: 10, count: 10 }, { name: "Dogs", harms: true, moves: "chases", count: 3 }], lives: 3, time: 90 }); return s.seen === "above" && s.view === "follow" && s.things.length === 13 && s.things.every((o) => above.open(s, o.x, o.y) && above.reach(s, o.x, o.y)); })()
//? (() => { seed = 1; const s = world.begin({ world: { length: 5000 }, player: { moves: "runs onward", jump: 140, size: 50 }, things: [{ name: "Acorns", worth: 10, count: 12, at: "air" }, { name: "Logs", harms: true, count: 6 }], lives: 3 }); for (let i = 0; i < 60 * 3; i++) world.step(s, { type: "tick", dt: 1 / 60, held: {} }, {}); return s.view === "onward" && s.things.filter((o) => o.name === "Acorns").length >= 10 && s.player.x > 600 && Math.abs(s.player.y - side.groundAt(s, s.player.x)) < 1; })()
//? (() => { seed = 1; const s = world.begin({ world: { length: 5000, ground: "platforms" }, player: { moves: "runs and jumps", jump: 150 }, things: [{ name: "Gems", worth: 5, count: 8 }], lives: 3 }); for (let i = 0; i < 40; i++) world.step(s, { type: "tick", dt: 1 / 60, held: { ArrowRight: true } }, {}); return s.ledges.length > 6 && s.player.grounded && s.player.x > 200 && !!s.goal; })()
//? (() => { seed = 2; const zig = (s, o, k, dt) => { o.y += 120 * dt; o.x += Math.sin(s.t * 4 + o.phase) * 200 * dt; }, s = world.begin({ world: { length: 0, ground: "flat" }, player: { moves: "left and right", jump: 0 }, things: [{ name: "Leaves", worth: 5, comes: "from above", every: 0.5, count: 4, moves: "zigzags" }], time: 30 }); const xs = []; for (let i = 0; i < 180; i++) { world.step(s, { type: "tick", dt: 1 / 60, held: {} }, { ways: () => ({ zigzags: zig }) }); if (s.things[0]) xs.push(s.things[0].x); } return s.things.length > 0 && Math.max(...xs) - Math.min(...xs) > 5; })()
//? painted((g) => world.draw(world.begin({ world: { length: 3000, sky: "dusk" }, player: { moves: "runs onward" } }), g)).bare === 0
//? painted((g) => world.draw(world.begin({ seen: "from above", world: { width: 1600, height: 1200, floor: "sand" }, player: { moves: "any way" } }), g)).colours > 20
