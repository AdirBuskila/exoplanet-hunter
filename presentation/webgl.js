// AI-assisted (Claude), 13 Dec 2026: WebGL visuals for the proposal deck, raw WebGL 1 (no libraries, works offline).
//  - DeckGL.starfield(): a fixed canvas behind every slide: twinkling stars in 3 depth layers and a faint nebula,
//    panning a little on each slide change (parallax).
//  - DeckGL.star(canvas, opts): a shaded M dwarf for the hero slides: animated granulation, starspots, the same
//    quadratic limb darkening as the light-curve maths (u1 0.35, u2 0.25), a flickering corona and the planet
//    silhouette with a thin lit atmosphere. Returns a draw(ms, planet) function, or null without WebGL (the caller
//    then keeps the old 2D drawing).
// In print mode (?print-pdf) everything is drawn once, as a still frame.
(function () {
  "use strict";

  const NOISE = `
    precision highp float;
    float hash(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
    float noise(vec3 x) {
      vec3 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
      return mix(mix(mix(hash(i), hash(i + vec3(1,0,0)), f.x), mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
                 mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x), mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y), f.z);
    }
    float fbm(vec3 p) { float a = 0.5, s = 0.0; for (int k = 0; k < 5; k++) { s += a * noise(p); p *= 2.03; a *= 0.5; } return s; }
  `;
  const VERT = `attribute vec2 a; void main() { gl_Position = vec4(a, 0.0, 1.0); }`;

  function program(gl, frag) {
    const sh = (type, src) => {
      const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    const p = gl.createProgram();
    gl.attachShader(p, sh(gl.VERTEX_SHADER, VERT)); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, frag));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    gl.useProgram(p);
    const buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(p, "a"); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    const u = {}; const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let k = 0; k < n; k++) { const name = gl.getActiveUniform(p, k).name; u[name] = gl.getUniformLocation(p, name); }
    return u;
  }

  function context(cv) {
    const opts = { premultipliedAlpha: true, alpha: true, antialias: false, preserveDrawingBuffer: PRINT };
    try { return cv.getContext("webgl", opts) || cv.getContext("experimental-webgl", opts); } catch (e) { return null; }
  }

  const PRINT = /print-pdf/.test(location.search);

  // ---------------------------------------------------------------- starfield behind every slide
  const STARFIELD = NOISE + `
    uniform vec2 uRes; uniform float uTime; uniform vec2 uPan;
    vec3 layer(vec2 uv, float scale, float t, float seed) {
      vec2 g = uv * scale, id = floor(g), f = fract(g) - 0.5;
      float h = hash(vec3(id, seed));
      if (h < 0.86) return vec3(0.0);                                   // most cells are empty
      vec2 off = vec2(hash(vec3(id, seed + 1.0)), hash(vec3(id, seed + 2.0))) - 0.5;
      float d = length(f - off * 0.7);
      float tw = 0.65 + 0.35 * sin(t * (0.6 + 2.2 * hash(vec3(id, seed + 3.0))) + 6.28 * h);
      float b = smoothstep(0.09, 0.0, d) * tw * (h - 0.86) / 0.14;
      float warm = hash(vec3(id, seed + 4.0));
      vec3 c = warm > 0.8 ? vec3(1.0, 0.78, 0.55) : (warm < 0.25 ? vec3(0.7, 0.85, 1.0) : vec3(0.95));
      return c * b;
    }
    void main() {
      vec2 uv = (gl_FragCoord.xy - 0.5 * uRes) / uRes.y;
      float t = uTime;
      vec3 col = vec3(0.0);
      col += layer(uv + uPan * 0.25 + vec2(t * 0.0015, 0.0), 70.0, t, 1.0) * 0.55;   // far: small, slow
      col += layer(uv + uPan * 0.55 + vec2(t * 0.003, 0.0), 38.0, t, 7.0) * 0.8;
      col += layer(uv + uPan * 1.00 + vec2(t * 0.006, 0.0), 19.0, t, 13.0) * 1.0;   // near: big, fast
      vec3 q = vec3(uv * 1.6 + uPan * 0.15, t * 0.01);
      float n = fbm(q + fbm(q * 1.7) * 0.8);
      vec3 neb = mix(vec3(0.16, 0.32, 0.62), vec3(0.75, 0.42, 0.22), smoothstep(0.35, 0.75, fbm(q * 0.7 + 3.0)));
      col += neb * pow(smoothstep(0.42, 0.85, n), 1.6) * 0.16;
      float a = clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0);
      gl_FragColor = vec4(col, a);                                       // premultiplied
    }`;

  function starfield() {
    const cv = document.createElement("canvas");
    cv.className = "gl-starfield";
    document.body.prepend(cv);
    const gl = context(cv);
    if (!gl) { cv.remove(); return; }
    let u;
    try { u = program(gl, STARFIELD); } catch (e) { console.warn("starfield shader:", e); cv.remove(); return; }
    let pan = [0, 0], goal = [0, 0];
    if (window.Reveal) Reveal.on("slidechanged", e => { goal = [e.indexh * 0.06, (e.indexv || 0) * 0.04]; });
    function size() {
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      cv.width = Math.round(innerWidth * dpr); cv.height = Math.round(innerHeight * dpr);
      gl.viewport(0, 0, cv.width, cv.height);
    }
    size(); addEventListener("resize", size);
    const t0 = performance.now();
    function frame(now) {
      pan = pan.map((p, k) => p + (goal[k] - p) * 0.04);
      gl.uniform2f(u.uRes, cv.width, cv.height);
      gl.uniform1f(u.uTime, PRINT ? 40.0 : (now - t0) / 1000);
      gl.uniform2f(u.uPan, pan[0], pan[1]);
      gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      if (!PRINT) requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
  }

  // ---------------------------------------------------------------- the M dwarf
  const STAR = NOISE + `
    uniform vec2 uC; uniform float uR; uniform float uTime; uniform vec3 uPlanet; uniform float uSeed;
    const float U1 = 0.35, U2 = 0.25;
    void main() {
      vec2 p = (gl_FragCoord.xy - uC) / uR;
      float r = length(p), t = uTime;
      vec3 col = vec3(0.0); float a = 0.0;
      if (r < 1.0) {
        float mu = sqrt(1.0 - r * r);
        vec3 n = vec3(p, mu);
        float ang = t * 0.02;                                            // slow spin
        n = vec3(n.x * cos(ang) + n.z * sin(ang), n.y, -n.x * sin(ang) + n.z * cos(ang));
        float g = fbm(n * 9.0 + vec3(0.0, 0.0, t * 0.12) + uSeed);       // granulation, boiling
        float fine = noise(n * 38.0 + vec3(t * 0.35));
        float cells = 1.0 - abs(noise(n * 16.0 + vec3(t * 0.2)) * 2.0 - 1.0);
        float spot = smoothstep(0.66, 0.76, fbm(n * 1.6 + uSeed * 1.7));    // starspots (M dwarfs are spotty)
        float I = 1.0 - U1 * (1.0 - mu) - U2 * (1.0 - mu) * (1.0 - mu);
        float b = I * (0.78 + 0.26 * g + 0.08 * cells + 0.05 * fine) * (1.0 - 0.32 * spot);
        col = mix(vec3(0.42, 0.06, 0.02), vec3(1.0, 0.38, 0.1), smoothstep(0.2, 0.75, b));
        col = mix(col, vec3(1.0, 0.8, 0.52), smoothstep(0.78, 1.05, b));
        a = smoothstep(1.0, 1.0 - 2.5 / uR, r);
        col *= a;
      }
      // corona: two glows plus streamers that flicker with angle and time
      float e = max(r - 1.0, 0.0);
      float streak = fbm(vec3(normalize(p) * 2.5, t * 0.08 + uSeed));
      float glow = exp(-e * 7.0) * 0.55 + exp(-e * 1.7) * 0.18 * (0.6 + 0.8 * streak);
      vec3 gcol = vec3(1.0, 0.36, 0.12) * glow * (1.0 - a);
      col += gcol; a = a + (1.0 - a) * clamp(glow, 0.0, 1.0);
      // planet: a black disc; where it sits on the star, a thin ring of lit atmosphere
      if (uPlanet.z > 0.0) {
        float d = length(gl_FragCoord.xy - uPlanet.xy) / uPlanet.z;
        float body = smoothstep(1.0, 1.0 - 2.0 / uPlanet.z, d);
        float onStar = smoothstep(1.02, 0.98, r);
        float ring = smoothstep(0.9, 1.0, d) * smoothstep(1.12, 1.0, d) * onStar;
        col = mix(col, vec3(0.012, 0.016, 0.025), body);
        a = mix(a, 1.0, body);
        col += vec3(1.0, 0.62, 0.35) * ring * 0.55;
      }
      gl_FragColor = vec4(col, a);
    }`;

  function star(under, opts) {
    // under = the 2D canvas of the hero slide; the WebGL canvas goes right below it, same size and place
    const cv = document.createElement("canvas");
    cv.width = under.width; cv.height = under.height; cv.className = under.className + " gl-star";
    under.parentNode.insertBefore(cv, under);
    const gl = context(cv);
    if (!gl) { cv.remove(); return null; }
    let u;
    try { u = program(gl, STAR); } catch (e) { console.warn("star shader:", e); cv.remove(); return null; }
    const H = cv.height, pad = opts.R * 2.4;
    // only the square around the star is drawn (the corona fades out well inside it)
    const x0 = Math.max(0, Math.floor(opts.cx - pad)), y0 = Math.max(0, Math.floor(H - opts.cy - pad));
    const w = Math.min(cv.width - x0, Math.ceil(2 * pad)), h = Math.min(H - y0, Math.ceil(2 * pad));
    gl.enable(gl.SCISSOR_TEST); gl.scissor(x0, y0, w, h); gl.viewport(0, 0, cv.width, cv.height);
    return function draw(ms, planet) {
      gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      gl.uniform2f(u.uC, opts.cx, H - opts.cy);
      gl.uniform1f(u.uR, opts.R);
      gl.uniform1f(u.uTime, ms / 1000);
      gl.uniform1f(u.uSeed, opts.seed || 0);
      gl.uniform3f(u.uPlanet, planet ? planet[0] : 0, planet ? H - planet[1] : 0, planet ? planet[2] : 0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    };
  }

  window.DeckGL = { starfield, star, PRINT };
})();
