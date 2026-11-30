// Camera math for the page: the pinhole model with OpenCV distortion of
// pix2geo.camera, and small WGS84 helpers. The server does all the ray casts.
// The page needs this math to draw the camera view and its overlays.

// A camera is {width, height, fx, fy, cx, cy, skew, dist: [k1, k2, p1, p2, k3, k4, k5, k6]}.

export const hasDistortion = (cam) => cam.dist.some((d) => d !== 0);

// Undistorted to distorted normalized coordinates, and the symmetric Jacobian.
function distortJ(cam, x, y) {
  const [k1, k2, p1, p2, k3, k4, k5, k6] = cam.dist;
  const r2 = x * x + y * y;
  const num = 1 + r2 * (k1 + r2 * (k2 + r2 * k3));
  const den = 1 + r2 * (k4 + r2 * (k5 + r2 * k6));
  const radial = num / den;
  const dNum = k1 + r2 * (2 * k2 + 3 * k3 * r2);
  const dDen = k4 + r2 * (2 * k5 + 3 * k6 * r2);
  const dRadial = (dNum - radial * dDen) / den;
  const xy = x * y;
  return {
    xd: x * radial + 2 * p1 * xy + p2 * (r2 + 2 * x * x),
    yd: y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * xy,
    j11: radial + 2 * x * x * dRadial + 2 * p1 * y + 6 * p2 * x,
    j12: 2 * xy * dRadial + 2 * p1 * x + 2 * p2 * y,
    j22: radial + 2 * y * y * dRadial + 6 * p1 * y + 2 * p2 * x,
  };
}

// Polynomials are lists of coefficients, from the constant term up.
const polyAt = (c, s) => c.reduceRight((sum, k) => sum * s + k, 0);
const polySlope = (c) => c.slice(1).map((k, i) => (i + 1) * k);
const polyAdd = (a, b) => Array.from({ length: Math.max(a.length, b.length) }, (_, i) => (a[i] ?? 0) + (b[i] ?? 0));

function polyMul(a, b) {
  const out = new Array(a.length + b.length - 1).fill(0);
  a.forEach((p, i) => b.forEach((q, j) => { out[i + j] += p * q; }));
  return out;
}

// The positive roots where a polynomial changes its sign, in increasing order.
function positiveRoots(c) {
  const n = c.findLastIndex((k) => k !== 0);
  if (n < 1) return [];

  // The polynomial is monotonic between two roots of its derivative, so each
  // interval has at most one root. No root is larger than the last bound.
  const last = 1 + Math.max(...c.slice(0, n).map((k) => Math.abs(k / c[n])));
  const bounds = [0, ...positiveRoots(polySlope(c.slice(0, n + 1))), last];
  const roots = [];
  for (let i = 0; i + 1 < bounds.length; i++) {
    let a = bounds[i];
    let b = bounds[i + 1];
    const sign = Math.sign(polyAt(c, a));
    if (sign * polyAt(c, b) >= 0) continue;
    for (let mid = (a + b) / 2; mid > a && mid < b; mid = (a + b) / 2) {
      if (sign * polyAt(c, mid) > 0) a = mid;
      else b = mid;
    }
    roots.push(b);
  }
  return roots;
}

// The squared undistorted radius where the radial distortion folds back, as
// _fold_r2 of pix2geo.camera. The model is not valid past it, and puts points
// far outside the view back into the image. Infinity when there is no fold.
const folds = new WeakMap();
export function foldR2(cam) {
  if (!folds.has(cam.dist)) {
    const [k1, k2, , , k3, k4, k5, k6] = cam.dist;
    const num = [1, k1, k2, k3];
    const den = [1, k4, k5, k6];
    const wronskian = polyAdd(polyMul(polySlope(num), den), polyMul(num, polySlope(den)).map((k) => -k));
    const slope = polyAdd(polyMul(num, den), polyMul([0, 2], wronskian));
    folds.set(cam.dist, Math.min(...positiveRoots(slope), ...positiveRoots(den)));
  }
  return folds.get(cam.dist);
}

// The largest undistorted radius of the lens area: the fold, or almost 90 degrees.
const lensEnd = (cam) => Math.min(Math.sqrt(foldR2(cam)) * (1 - 1e-9), 1e6);

// Where the tangential terms fold the image inside the radial fold, as _hidden_folds
// of pix2geo.camera, which explains the math. {scale, limit} has the largest c0 up to
// each radius r, at the index atan(r) * scale. Null for a lens with no such fold.
const hidden = new WeakMap();
export function hiddenFolds(cam) {
  if (!hidden.has(cam.dist)) hidden.set(cam.dist, findHiddenFolds(cam));
  return hidden.get(cam.dist);
}

function findHiddenFolds(cam) {
  const [k1, k2, p1, p2, k3, k4, k5, k6] = cam.dist;
  const p = Math.hypot(p1, p2);
  if (p === 0) return null;

  const n = 2048;
  const scale = (n - 1) / Math.atan(lensEnd(cam));
  const limit = new Float64Array(n).fill(-2 * p);
  let hides = false;
  for (let i = 1; i < n; i++) {
    const r = Math.tan(i / scale);
    const s = r * r;
    const den = 1 + s * (k4 + s * (k5 + s * k6));
    const radial = (1 + s * (k1 + s * (k2 + s * k3))) / den;
    const dNum = k1 + s * (2 * k2 + 3 * k3 * s);
    const dDen = k4 + s * (2 * k5 + 3 * k6 * s);
    const g = radial + 2 * s * (dNum - radial * dDen) / den;
    const b = g + 3 * radial;
    const disc = b * b - 16 * (g * radial - 4 * p * p * s);
    const c0 = disc >= 0 ? (4 * p * p * s - g * radial) / (r * (b + Math.sqrt(disc))) : -2 * p;
    limit[i] = c0 > limit[i - 1] ? c0 : limit[i - 1];
    hides ||= limit[i] > -p && Math.max(c0, -p) < limit[i];
  }
  return hides ? { scale, limit } : null;
}

// True where the lens model is valid: from the center to the first fold. `d` is the
// result of distortJ at (x, y).
function inLens(cam, x, y, d) {
  if (!(x * x + y * y < foldR2(cam) && d.j11 * d.j22 - d.j12 * d.j12 > 0)) return false;
  const folds = hiddenFolds(cam);
  if (!folds) return true;
  const r = Math.hypot(x, y);
  const k = Math.min(Math.floor(Math.atan(r) * folds.scale), folds.limit.length - 1);
  return cam.dist[3] * x + cam.dist[2] * y >= r * folds.limit[k];
}

// Points outside the valid area of the lens model give NaN.
export function distort(cam, x, y) {
  const d = distortJ(cam, x, y);
  return inLens(cam, x, y, d) ? [d.xd, d.yd] : [NaN, NaN];
}

// The undistorted radius where the inverse of a point at the distorted radius rd
// starts. The distorted radius always grows up to the fold, so bisection finds it.
// The tangential terms move a point by at most 3 |p| r^2. With this in the sum, the
// start is not farther out than the solution. NaN when there is no solution.
function startRadius(cam, rd) {
  const [k1, k2, p1, p2, k3, k4, k5, k6] = cam.dist;
  const p = 3 * Math.hypot(p1, p2);
  const distorted = (r) => {
    const s = r * r;
    return r * (1 + s * (k1 + s * (k2 + s * k3))) / (1 + s * (k4 + s * (k5 + s * k6))) + p * s;
  };
  let a = 0;
  let b = lensEnd(cam);
  if (!(distorted(b) >= rd)) return NaN;
  for (let i = 0; i < 40; i++) {
    const mid = (a + b) / 2;
    if (distorted(mid) < rd) a = mid;
    else b = mid;
  }
  return a;
}

// Invert the distortion with Newton steps, as _undistort of pix2geo.camera. Points
// with no inverse in the valid area of the lens model give NaN.
export function undistort(cam, xd, yd) {
  const rd = Math.hypot(xd, yd);
  const scale = rd > 0 ? startRadius(cam, rd) / rd : 1;
  if (!Number.isFinite(scale)) return [NaN, NaN];

  // The best point so far, its error, and the step from it to the next point.
  let x = xd * scale;
  let y = yd * scale;
  let err = Infinity;
  let sx = 0;
  let sy = 0;
  const steps = hiddenFolds(cam) ? 40 : 20;
  for (let i = 0; i <= steps && err > 1e-14; i++) {
    const xt = x - sx;
    const yt = y - sy;
    const d = distortJ(cam, xt, yt);
    const ex = d.xd - xd;
    const ey = d.yd - yd;
    const e = Math.hypot(ex, ey);
    if (e < err && inLens(cam, xt, yt, d)) {
      const det = d.j11 * d.j22 - d.j12 * d.j12;
      x = xt;
      y = yt;
      err = e;
      sx = (d.j22 * ex - d.j12 * ey) / det;
      sy = (d.j11 * ey - d.j12 * ex) / det;
    } else {
      // The step went too far.
      sx *= 0.5;
      sy *= 0.5;
    }
  }
  return err <= 1e-9 * Math.max(rd, 1) ? [x, y] : [NaN, NaN];
}

// Pixel to undistorted normalized image coordinates.
export function pixelToNormalized(cam, u, v) {
  const yn = (v - cam.cy) / cam.fy;
  const xn = (u - cam.cx - cam.skew * yn) / cam.fx;
  return hasDistortion(cam) ? undistort(cam, xn, yn) : [xn, yn];
}

// Undistorted normalized image coordinates to a pixel.
export function normalizedToPixel(cam, x, y) {
  const [xd, yd] = hasDistortion(cam) ? distort(cam, x, y) : [x, y];
  return [cam.fx * xd + cam.skew * yd + cam.cx, cam.fy * yd + cam.cy];
}

// The last pixel in the lens area on the line from the pixel (ua, va) in the area to
// the pixel (ub, vb) outside it, as [u, v, x, y] with its normalized coordinates.
function lensEdge(cam, ua, va, ub, vb) {
  let inside = [ua, va, ...pixelToNormalized(cam, ua, va)];
  let a = 0;
  let b = 1;
  for (let i = 0; i < 20; i++) {
    const t = (a + b) / 2;
    const u = ua + t * (ub - ua);
    const v = va + t * (vb - va);
    const p = pixelToNormalized(cam, u, v);
    if (Number.isFinite(p[0])) {
      a = t;
      inside = [u, v, ...p];
    } else {
      b = t;
    }
  }
  return inside;
}

// A pixel [u, v] and its normalized coordinates [x, y], as [u, v, x, y]. A pixel
// outside the lens area moves toward the principal point, to the edge of the area.
export function clampToLens(cam, u, v) {
  const n = pixelToNormalized(cam, u, v);
  return Number.isFinite(n[0]) ? [u, v, ...n] : lensEdge(cam, cam.cx, cam.cy, u, v);
}

// A direction in the scene frame to a pixel. `axes` holds the camera x, y and
// z axes in the scene frame. Null for a direction behind the camera or outside
// the lens area.
export function directionToPixel(cam, axes, d) {
  const dot = (a) => a[0] * d[0] + a[1] * d[1] + a[2] * d[2];
  const z = dot(axes[2]);
  if (z <= 1e-9) return null;
  const px = normalizedToPixel(cam, dot(axes[0]) / z, dot(axes[1]) / z);
  return Number.isFinite(px[0]) ? px : null;
}

// The box of normalized coordinates that holds a rectangle of pixel edges
// [u0, u1] x [v0, v1], with a small margin. Distortion bends the edges, so
// the box comes from points along all four edges. Where the lens area ends
// inside the rectangle, its edge takes the place of the rectangle edge.
export function normalizedBox(cam, u0, v0, u1, v1, n = 32) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  const add = ([, , x, y]) => {
    x0 = Math.min(x0, x); x1 = Math.max(x1, x);
    y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  };
  const side = (ua, va, ub, vb) => {
    let last = null;
    for (let i = 0; i <= n; i++) {
      const u = ua + (ub - ua) * i / n;
      const v = va + (vb - va) * i / n;
      const p = clampToLens(cam, u, v);
      const pixel = [u, v];
      const inside = p[0] === u && p[1] === v;
      add(p);

      // The corner where the edge of the lens area crosses this side.
      if (last && last.inside !== inside) {
        add(inside ? lensEdge(cam, ...pixel, ...last.pixel) : lensEdge(cam, ...last.pixel, ...pixel));
      }
      last = { pixel, inside };
    }
  };
  side(u0, v0, u1, v0);
  side(u0, v1, u1, v1);
  side(u0, v0, u0, v1);
  side(u1, v0, u1, v1);
  if (!Number.isFinite(x0)) return null;
  const mx = 0.01 * (x1 - x0) + 1e-6;
  const my = 0.01 * (y1 - y0) + 1e-6;
  return [x0 - mx, y0 - my, x1 + mx, y1 + my];
}

// The row-major projection matrix that maps the normalized box [x0, x1] x
// [y0, y1] onto the clip square. The view space is the three.js camera space:
// x right, y up, and the camera looks down -z. The image y axis points down.
export function boxProjection(box, near, far) {
  const [x0, y0, x1, y1] = box;
  const dx = x1 - x0;
  const dy = y1 - y0;
  return [
    2 / dx, 0, 2 * x0 / dx + 1, 0,
    0, 2 / dy, -(1 + 2 * y0 / dy), 0,
    0, 0, -(far + near) / (far - near), -2 * far * near / (far - near),
    0, 0, -1, 0,
  ];
}

export const hfov = (cam) => 2 * Math.atan2(cam.width / 2, cam.fx) * 180 / Math.PI;

// The camera with a new horizontal field of view. The pixel aspect stays.
export function withHfov(cam, degrees) {
  const fx = cam.width / 2 / Math.tan(degrees * Math.PI / 360);
  return { ...cam, fx, fy: cam.fy * fx / cam.fx };
}

// The camera with a new image size. The horizontal field of view and the
// pixel aspect stay. The principal point keeps its place in the image.
export function withSize(cam, width, height) {
  const s = width / cam.width;
  return {
    ...cam,
    width,
    height,
    fx: cam.fx * s,
    fy: cam.fy * s,
    cx: (cam.cx + 0.5) * width / cam.width - 0.5,
    cy: (cam.cy + 0.5) * height / cam.height - 0.5,
  };
}

// ---- WGS84 ------------------------------------------------------------------

const A = 6378137.0;
const E2 = 6.69437999014e-3;

// Degrees of latitude and of longitude for one meter north and one meter east.
export function degreesPerMeter(lat) {
  const s = Math.sin(lat * Math.PI / 180);
  const w = Math.sqrt(1 - E2 * s * s);
  const meridian = A * (1 - E2) / (w * w * w);
  const normal = A / w;
  const r2d = 180 / Math.PI;
  return [r2d / meridian, r2d / (normal * Math.max(Math.cos(lat * Math.PI / 180), 1e-6))];
}
