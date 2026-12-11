/**
 * Pure ES-module 3D collision-aware motion planner for ATLAS-6R.
 *
 * Zero Node-only imports so it runs identically in headless CLI, browser dashboard,
 * and evaluation harnesses. Uses only documented `tools` planning primitives:
 * `solveIK`, `computeFK`, and `checkCollision`.
 */

const DEFAULT_JOINT_WEIGHTS = [1.4, 1.2, 1.0, 0.7, 0.7, 0.5];

const JOINT_LIMITS = [
  [-2.9671, 2.9671],
  [-1.7453, 2.0944],
  [-2.2689, 2.0944],
  [-3.1416, 3.1416],
  [-2.0944, 2.0944],
  [-3.1416, 3.1416],
];

function createSeededRng(seed = 1337) {
  let a = (seed >>> 0) || 1;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function jointDistance(qA, qB) {
  let sum = 0;
  for (let i = 0; i < 6; i++) {
    const d = qA[i] - qB[i];
    sum += DEFAULT_JOINT_WEIGHTS[i] * d * d;
  }
  return Math.sqrt(sum);
}

export function maxJointDelta(qA, qB) {
  let m = 0;
  for (let i = 0; i < 6; i++) {
    const d = Math.abs(qA[i] - qB[i]);
    if (d > m) m = d;
  }
  return m;
}

export function pathJointCost(path) {
  let cost = 0;
  for (let i = 1; i < path.length; i++) {
    cost += jointDistance(path[i - 1], path[i]);
  }
  return cost;
}

/**
 * Check whether a single joint-space configuration is collision-free.
 */
export function isConfigSafe(tools, joints, safetyMargin = 0) {
  const res = tools.checkCollision(joints, { safetyMargin });
  return Boolean(res.ok && !res.data.colliding);
}

/**
 * Check whether a joint-space segment fromJoints -> toJoints is collision-free.
 * Returns `{ safe, minClearance }`.
 */
export function checkSegment(tools, fromJoints, toJoints, safetyMargin = 0) {
  const res = tools.checkCollision({ fromJoints, toJoints }, { safetyMargin });
  if (!res.ok || res.data.colliding) {
    return { safe: false, minClearance: res.ok ? res.data.minClearance : -1 };
  }
  return { safe: true, minClearance: res.data.minClearance };
}

/**
 * Pre-verify a Cartesian linear move from `fromJoints` to `targetPose`
 * using the exact 15 mm step granularity of the engine so it never triggers
 * an unexpected collision or IK error during execution.
 */
export function isLinearMoveSafe(tools, fromJoints, targetPose, safetyMargin = 0) {
  const fkStart = tools.computeFK(fromJoints);
  if (!fkStart.ok) return { safe: false, targetJoints: null };

  const pStart = fkStart.data.tcp.position;
  const pEnd = targetPose.position;
  const dist = Math.hypot(pEnd[0] - pStart[0], pEnd[1] - pStart[1], pEnd[2] - pStart[2]);
  const steps = Math.max(2, Math.ceil(dist / 0.015));

  let curQ = [...fromJoints];
  for (let k = 1; k <= steps; k++) {
    const u = k / steps;
    const p = [
      pStart[0] + (pEnd[0] - pStart[0]) * u,
      pStart[1] + (pEnd[1] - pStart[1]) * u,
      pStart[2] + (pEnd[2] - pStart[2]) * u,
    ];
    const pose = targetPose.orientation
      ? { position: p, orientation: targetPose.orientation }
      : { position: p, yaw: targetPose.yaw ?? 0 };
    const ik = tools.solveIK(pose, { seedJoints: curQ });
    if (!ik.ok) return { safe: false, targetJoints: null };
    const seg = checkSegment(tools, curQ, ik.data.joints, safetyMargin);
    if (!seg.safe) return { safe: false, targetJoints: null };
    curQ = ik.data.joints;
  }
  return { safe: true, targetJoints: curQ };
}

/**
 * Solve IK for a top-down pose and return all valid, collision-free joint solutions
 * sorted closest to `seedJoints`.
 */
export function resolveSafeIKSolutions(tools, position, yaw, seedJoints, safetyMargin = 0) {
  const pose = tools.createTopDownPose(position, yaw);
  const ik = tools.solveIK(pose, { seedJoints });
  if (!ik.ok) return [];
  const valid = [];
  for (const sol of ik.data.allSolutions) {
    if (isConfigSafe(tools, sol.joints, safetyMargin)) {
      valid.push(sol.joints);
    }
  }
  return valid;
}

function clampToWorkspace(pos, workspace, margin = 0.05) {
  return [
    Math.max(workspace.xMin + margin, Math.min(workspace.xMax - margin, pos[0])),
    Math.max(workspace.yMin + margin, Math.min(workspace.yMax - margin, pos[1])),
    Math.max(workspace.zMin + 0.08, Math.min(workspace.zMax - margin, pos[2])),
  ];
}

function insideWorkspace(pos, workspace, margin = 0.04) {
  return (
    pos[0] >= workspace.xMin + margin &&
    pos[0] <= workspace.xMax - margin &&
    pos[1] >= workspace.yMin + margin &&
    pos[1] <= workspace.yMax - margin &&
    pos[2] >= workspace.zMin + 0.06 &&
    pos[2] <= workspace.zMax - margin
  );
}

/**
 * Dynamically generate candidate 3D Cartesian via-points from environment geometry
 * (workspace bounds, obstacle bounding volumes, start/goal positions) without hardcoding.
 */
function generateCandidateViaPoints(pStart, pGoal, env) {
  const ws = env.workspace;
  const obstacles = env.obstacles || [];
  const mid = [
    0.5 * (pStart[0] + pGoal[0]),
    0.5 * (pStart[1] + pGoal[1]),
    0.5 * (pStart[2] + pGoal[2]),
  ];

  const thetaStart = Math.atan2(pStart[1], pStart[0]);
  const thetaGoal = Math.atan2(pGoal[1], pGoal[0]);
  let dTheta = ((thetaGoal - thetaStart + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
  if (dTheta <= -Math.PI) dTheta += 2 * Math.PI;
  const thetaMid = thetaStart + 0.5 * dTheta;
  const thetaAlt = thetaMid + Math.PI;

  const candidates = [];
  const seen = new Set();
  const addPt = (p) => {
    const c = clampToWorkspace(p, ws, 0.045);
    if (!insideWorkspace(c, ws, 0.04)) return;
    const key = `${c[0].toFixed(2)},${c[1].toFixed(2)},${c[2].toFixed(2)}`;
    if (!seen.has(key)) {
      seen.add(key);
      candidates.push(c);
    }
  };

  // 1. Dynamic overhead clearance heights based on detected obstacle tops
  let maxObsTop = 0.25;
  for (const obs of obstacles) {
    const h = obs.type === 'cylinder' ? obs.height : (obs.size?.[2] ?? 0.2);
    const top = obs.position[2] + 0.5 * h;
    if (top > maxObsTop) maxObsTop = top;
  }

  const zLevels = new Set([0.16, 0.24, 0.32, 0.38, 0.44, 0.50, 0.58, 0.68, 0.80]);
  if (maxObsTop + 0.14 <= ws.zMax - 0.06) zLevels.add(Number((maxObsTop + 0.14).toFixed(2)));
  if (maxObsTop + 0.22 <= ws.zMax - 0.06) zLevels.add(Number((maxObsTop + 0.22).toFixed(2)));
  for (const obs of obstacles) {
    const h = obs.type === 'cylinder' ? obs.height : (obs.size?.[2] ?? 0.2);
    const top = obs.position[2] + 0.5 * h;
    for (const dz of [0.14, 0.20]) {
      if (top + dz <= ws.zMax - 0.06) zLevels.add(Number((top + dz).toFixed(2)));
    }
  }

  // Midpoint XY overhead sweep
  for (const z of zLevels) {
    addPt([mid[0], mid[1], z]);
    addPt([pStart[0], pStart[1], z]);
    addPt([pGoal[0], pGoal[1], z]);
  }

  // 2. Radial inner/outer corridor sweeps along mid-angle and start/goal angles
  const radii = [0.22, 0.28, 0.34, 0.40, 0.48, 0.56, 0.64];
  const angles = [thetaMid, thetaStart + 0.25 * dTheta, thetaStart + 0.75 * dTheta, thetaAlt];
  for (const r of radii) {
    for (const ang of angles) {
      const x = r * Math.cos(ang);
      const y = r * Math.sin(ang);
      for (const z of [0.22, 0.32, 0.40, 0.48, 0.58, 0.72]) {
        addPt([x, y, z]);
      }
    }
  }

  // 3. Obstacle-hugging lateral and overhead detours derived from each obstacle's geometry
  for (const obs of obstacles) {
    const [ox, oy, oz] = obs.position;
    let hx, hy, hz;
    if (obs.type === 'cylinder') {
      hx = obs.radius;
      hy = obs.radius;
      hz = 0.5 * obs.height;
    } else {
      const sz = obs.size || [0.1, 0.1, 0.1];
      hx = 0.5 * sz[0];
      hy = 0.5 * sz[1];
      hz = 0.5 * sz[2];
    }
    const pad = 0.13;
    const obsTop = oz + hz;
    for (const z of [0.26, 0.40, Math.min(ws.zMax - 0.08, obsTop + 0.16)]) {
      addPt([ox - hx - pad, oy, z]);
      addPt([ox + hx + pad, oy, z]);
      addPt([ox, oy - hy - pad, z]);
      addPt([ox, oy + hy + pad, z]);
      addPt([ox - hx - pad, oy - hy - pad, z]);
      addPt([ox + hx + pad, oy + hy + pad, z]);
      addPt([ox - hx - pad, oy + hy + pad, z]);
      addPt([ox + hx + pad, oy - hy + pad, z]);
    }
    if (obsTop + 0.15 <= ws.zMax - 0.06) {
      addPt([ox, oy, obsTop + 0.15]);
    }
  }

  return candidates;
}

/**
 * Pull an intermediate joint waypoint toward the chord midpoint between its neighbors
 * while maintaining `safetyMargin` clearance, reducing joint travel and cycle time.
 */
export function tightenPath(tools, path, safetyMargin = 0.005) {
  if (path.length <= 2) return path;
  const out = path.map((q) => [...q]);
  for (let pass = 0; pass < 2; pass++) {
    for (let i = 1; i < out.length - 1; i++) {
      const prev = out[i - 1];
      const next = out[i + 1];
      const mid = prev.map((v, k) => 0.5 * (v + next[k]));
      let lo = 0;
      let hi = 1;
      let best = out[i];
      for (let iter = 0; iter < 6; iter++) {
        const alpha = 0.5 * (lo + hi);
        const cand = out[i].map((v, k) => v + (mid[k] - v) * alpha);
        if (
          isConfigSafe(tools, cand, safetyMargin) &&
          checkSegment(tools, prev, cand, safetyMargin).safe &&
          checkSegment(tools, cand, next, safetyMargin).safe
        ) {
          best = cand;
          lo = alpha;
        } else {
          hi = alpha;
        }
      }
      out[i] = best;
    }
  }
  return out;
}

/**
 * Greedy path shortcutting to minimize joint travel and move count while preserving collision freedom.
 */
export function shortcutPath(tools, path, safetyMargin = 0) {
  if (path.length <= 2) return path;
  let current = [...path];
  let improved = true;
  while (improved && current.length > 2) {
    improved = false;
    for (let i = 0; i < current.length - 2; i++) {
      for (let j = current.length - 1; j >= i + 2; j--) {
        if (checkSegment(tools, current[i], current[j], safetyMargin).safe) {
          current = [...current.slice(0, i + 1), ...current.slice(j)];
          improved = true;
          break;
        }
      }
      if (improved) break;
    }
  }
  return current;
}

/**
 * Deterministic Bi-directional RRT-Connect in 6-DOF joint space for complex obstacle layouts.
 */
function planRrtConnect(tools, startJoints, goalJoints, safetyMargin = 0, maxIters = 350) {
  const rng = createSeededRng(2026);
  const stepSize = 0.42;

  const treeA = [{ q: startJoints, parent: -1 }];
  const treeB = [{ q: goalJoints, parent: -1 }];

  const sampleJoints = () => {
    // 25% goal/start bias or mid-interpolation bias, 75% uniform in active workspace ranges
    const r = rng();
    if (r < 0.15) return [...goalJoints];
    if (r < 0.25) return [...startJoints];
    const q = new Array(6);
    for (let i = 0; i < 6; i++) {
      const [lo, hi] = JOINT_LIMITS[i];
      // Focus sampling slightly closer to useful shoulder/elbow/wrist ranges
      q[i] = lo + rng() * (hi - lo);
    }
    // Bias J5 toward downward wrist angles half the time
    if (rng() < 0.65) {
      q[4] = 0.6 + rng() * 1.3;
    }
    return q;
  };

  const nearestIdx = (tree, qTarget) => {
    let bestIdx = 0;
    let bestD = Infinity;
    for (let i = 0; i < tree.length; i++) {
      const d = jointDistance(tree[i].q, qTarget);
      if (d < bestD) {
        bestD = d;
        bestIdx = i;
      }
    }
    return bestIdx;
  };

  const steer = (qFrom, qTo, maxStep) => {
    const d = jointDistance(qFrom, qTo);
    if (d <= maxStep) return [...qTo];
    const alpha = maxStep / d;
    return qFrom.map((v, i) => v + (qTo[i] - v) * alpha);
  };

  const extend = (tree, qTarget) => {
    const idx = nearestIdx(tree, qTarget);
    const qNew = steer(tree[idx].q, qTarget, stepSize);
    if (!isConfigSafe(tools, qNew, safetyMargin)) return { status: 'trapped', idx: -1 };
    if (!checkSegment(tools, tree[idx].q, qNew, safetyMargin).safe) {
      return { status: 'trapped', idx: -1 };
    }
    const newIdx = tree.length;
    tree.push({ q: qNew, parent: idx });
    const reached = jointDistance(qNew, qTarget) < 1e-3;
    return { status: reached ? 'reached' : 'advanced', idx: newIdx };
  };

  const connect = (tree, qTarget) => {
    let lastIdx = -1;
    for (let k = 0; k < 12; k++) {
      const res = extend(tree, qTarget);
      if (res.status === 'trapped') return { status: 'trapped', idx: lastIdx };
      lastIdx = res.idx;
      if (res.status === 'reached') return { status: 'reached', idx: lastIdx };
    }
    return { status: 'advanced', idx: lastIdx };
  };

  const extractPath = (tree, idx) => {
    const out = [];
    let cur = idx;
    while (cur !== -1) {
      out.push(tree[cur].q);
      cur = tree[cur].parent;
    }
    return out.reverse();
  };

  for (let iter = 0; iter < maxIters; iter++) {
    const swap = iter % 2 === 1;
    const tFirst = swap ? treeB : treeA;
    const tSecond = swap ? treeA : treeB;

    const qRand = sampleJoints();
    const ext = extend(tFirst, qRand);
    if (ext.status !== 'trapped') {
      const qConn = tFirst[ext.idx].q;
      const conn = connect(tSecond, qConn);
      if (conn.status === 'reached') {
        const pFirst = extractPath(tFirst, ext.idx);
        const pSecond = extractPath(tSecond, conn.idx).reverse();
        const combined = swap
          ? [...pSecond.reverse(), ...pFirst.slice(1).reverse()]
          : [...pFirst, ...pSecond.slice(1)];
        return shortcutPath(tools, combined, safetyMargin);
      }
    }
  }
  return null;
}

/**
 * Plan a collision-free joint-space trajectory from `startJoints` to `goalJoints`.
 * Guarantees every returned segment passes `tools.checkCollision`.
 */
export function planJointPath(tools, startJoints, goalJoints, env, options = {}) {
  const safetyMargin = options.safetyMargin ?? 0;
  const preferredYaw = options.yaw ?? 0;

  // 1. Direct path
  const direct = checkSegment(tools, startJoints, goalJoints, safetyMargin);
  if (direct.safe) {
    return [startJoints, goalJoints];
  }

  const fkStart = tools.computeFK(startJoints).data;
  const fkGoal = tools.computeFK(goalJoints).data;
  const pStart = fkStart.tcp.position;
  const pGoal = fkGoal.tcp.position;

  // 2. Generate dynamic workspace/obstacle-aware via-point IK nodes
  const viaCartPts = generateCandidateViaPoints(pStart, pGoal, env);
  const viaConfigs = [];

  for (const pt of viaCartPts) {
    const midJoints = startJoints.map((v, i) => 0.5 * (v + goalJoints[i]));
    const sols = resolveSafeIKSolutions(tools, pt, preferredYaw, midJoints, safetyMargin);
    // Keep up to top 2 distinct IK branches per candidate point
    for (let k = 0; k < Math.min(2, sols.length); k++) {
      viaConfigs.push(sols[k]);
    }
  }

  // 3. Evaluate 1-via paths
  let best1Via = null;
  let best1Cost = Infinity;
  const startReachable = [];
  const goalReachable = [];

  for (const qVia of viaConfigs) {
    const s1 = checkSegment(tools, startJoints, qVia, safetyMargin);
    const s2 = checkSegment(tools, qVia, goalJoints, safetyMargin);
    if (s1.safe) startReachable.push(qVia);
    if (s2.safe) goalReachable.push(qVia);
    if (s1.safe && s2.safe) {
      const path = [startJoints, qVia, goalJoints];
      const cost = pathJointCost(path);
      if (cost < best1Cost) {
        best1Cost = cost;
        best1Via = path;
      }
    }
  }

  if (best1Via) {
    return tightenPath(tools, best1Via, Math.max(safetyMargin, 0.005));
  }

  // 4. Evaluate 2-via paths (start -> qA -> qB -> goal)
  startReachable.sort((a, b) => jointDistance(startJoints, a) - jointDistance(startJoints, b));
  goalReachable.sort((a, b) => jointDistance(a, goalJoints) - jointDistance(b, goalJoints));

  const maxBranchCheck = 28;
  let best2Via = null;
  let best2Cost = Infinity;
  for (let i = 0; i < Math.min(maxBranchCheck, startReachable.length); i++) {
    const qA = startReachable[i];
    for (let j = 0; j < Math.min(maxBranchCheck, goalReachable.length); j++) {
      const qB = goalReachable[j];
      const path = [startJoints, qA, qB, goalJoints];
      const cost = pathJointCost(path);
      if (cost >= best2Cost) continue;
      if (checkSegment(tools, qA, qB, safetyMargin).safe) {
        best2Cost = cost;
        best2Via = path;
      }
    }
  }

  if (best2Via) {
    return tightenPath(tools, shortcutPath(tools, best2Via, safetyMargin), Math.max(safetyMargin, 0.005));
  }

  // 5. Fallback: Deterministic Joint-Space RRT-Connect
  const rrtPath = planRrtConnect(tools, startJoints, goalJoints, safetyMargin, 400);
  if (rrtPath) {
    return tightenPath(tools, rrtPath, Math.max(safetyMargin, 0.005));
  }

  return null;
}

/**
 * Execute a verified joint-space path `[q0, q1, ..., qK]`.
 */
export function executeJointPath(tools, path, speedScale = 0.85, tcpTrace = null) {
  for (let i = 1; i < path.length; i++) {
    const res = tools.moveJoints(path[i], { speedScale });
    if (!res.ok) {
      return res;
    }
    if (tcpTrace) {
      tcpTrace.push(res.data.tcpPosition);
    }
  }
  return { ok: true, code: 'OK' };
}
