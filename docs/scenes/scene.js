// Runs a scene: a pure function of time that draws one frame.
//
// Opened as a page, a scene loops. With `?t=1.5` it draws that instant once and stops, which is
// how render.sh takes the frames of a GIF.
const Scene = (() => {
  const clamp = (x, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, x));
  const lerp = (a, b, x) => a + (b - a) * x;
  // Progress from 0 to 1 while t goes from a to b.
  const seg = (t, a, b) => clamp((t - a) / (b - a));
  const ease = (x) => x * x * (3 - 2 * x);
  // 1 between a and b, fading in and out over `fade` seconds around them.
  const window_ = (t, a, b, fade = 0.3) => ease(seg(t, a - fade, a)) * (1 - ease(seg(t, b, b + fade)));
  const el = (id) => document.getElementById(id);
  const svgNS = "http://www.w3.org/2000/svg";
  const make = (tag, attrs = {}, parent = null) => {
    const node = document.createElementNS(svgNS, tag);
    for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, value);
    if (parent) parent.appendChild(node);
    return node;
  };

  const run = (duration, draw) => {
    const at = new URLSearchParams(location.search).get("t");
    if (at !== null) {
      draw(parseFloat(at));
      document.documentElement.dataset.ready = "1";
      return;
    }
    let paused = false;
    let origin = performance.now();
    let frozen = 0;
    document.addEventListener("click", () => {
      paused = !paused;
      if (paused) frozen = performance.now() - origin;
      else origin = performance.now() - frozen;
    });
    const frame = (now) => {
      if (!paused) draw(((now - origin) / 1000) % duration);
      requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
  };

  return { run, clamp, lerp, seg, ease, window_, el, make };
})();
