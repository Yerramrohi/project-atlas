# ATLAS-6R Engineering Black Box — Shift Handover

**Workcell:** `ATLAS-6R` Cell 04 | **Controller:** `candidate/controller/missionController.js` + `candidate/strategies/motionPlanner.js`

Use this handover to get full context in seconds without re-reading raw shift logs.

---

## 1. Verified Facts & Physical Limits

- **Speed Limit (`packages/robot-model/index.js`, `packages/simulation-engine/index.js`):** Valid `speedScale` is **`[0.05, 1.0]`** (default `0.7`). Every move command adds a fixed **`0.15 s`** dispatch/settle overhead (`moveCommandOverhead`).
- **Module & Clearance Geometry (`01_shift_alpha_log.md`, `packages/collision-engine/index.js`):** `EM-01` is `0.07 × 0.07 × 0.08 m` (half-height `0.04 m`). Once grasped, `checkCollision()` includes the carried module OBB, so TCP must clear obstacle tops by `>= 0.04 m + margin`.
- **Grasp & Release Limits (`packages/robot-model/index.js`, `packages/simulation-engine/index.js`):**
  - `closeGripper()` succeeds when top-down (`cos >= 0.94`) and within **`<= 32 mm XY`**, **`<= 28 mm Z`** of `EM-01` center.
  - `openGripper()` fails with `UNSAFE_DROP_HEIGHT` if released **`> 45 mm`** above the supporting surface. Platforms are trimmed `4 mm` below `surfaceZ` in collision checks.
- **IK Continuity (`REC-03`, `packages/kinematics/index.js`):** Always pass current/previous joints as `seedJoints` to `solveIK()`; omitting it defaults to `homeJoints` and can trigger ~180° J4/J6 wrist flips.
- **Workcell Changes (`MC-412`, `soak_test_fault.json`):**
  - Central barrier upgraded from `0.28 m` to **`0.42 m`**.
  - Processing Station B shifted `+40 mm Y` in `soak_test_fault`.
  - Bounded sensor noise (`<= 10 mm` XY in `soak_test_fault.json`, `<= 12 mm` noted in `MC-412`) applies only when `obj.held === false`; held object queries return true position.
- **Gripper Slip Recovery (`REC-06` / `06_raw_fault_trace.json`, `MC-412`):** `GRIPPER_SLIP_FAULT` is a deterministic transient fault on initial grasp attempts. Check `closeGripper()` / `inspectGripper()`, call `openGripper()`, and retry `closeGripper()`.

---

## 2. Outdated, Contradicted & False Claims (Do NOT Repeat)

| Status | Claim & Source | Verified Truth & Citation |
|---|---|---|
| **OUTDATED** | "`baffle_main` is `0.28 m` tall, so `z = 0.36 m` clears barriers." (`01_shift_alpha_log.md`) | **False:** `MC-412` upgraded it to `0.42 m`; other scenarios have `0.88 m` pillars (`obstacle_pillar_shifted.json`) or `0.68 m` overhead ducts (`efficiency_corridor.json`). Always route dynamically. |
| **CONTRADICTED** | "Never set `speedScale` above `0.80`." (`REC-02`, `05_shift_beta_contradiction.md`) | **False:** `REC-02` only tested `1.2`, which returned `must be within [0.05, 1]`. `ROBOT_MODEL.timing.maxSpeedScale` is **`1.0`** (`packages/robot-model/index.js`). |
| **FALSE DIAGNOSIS** | "Station A grasp failed due to IK inaccuracy; rewrite `packages/kinematics/index.js`." (`05_shift_beta_contradiction.md`) | **False:** `06_raw_fault_trace.json` (`REC-06`) shows IK achieved `dXY = 9.4 mm` (`<= 32 mm`); the real fault was `GRIPPER_SLIP_FAULT`. Also `packages/` is protected core. |
| **RESOLVED** | "`missionController.js` lacks `GRIPPER_SLIP_FAULT` recovery." (`MC-412`, `07_open_questions.md`) | **Resolved:** Implemented and Level-1 validated in `candidate/controller/missionController.js` (`assessment/results.json`). |

---

## 3. What Changed, Key Files & Next Actions

- **Key Files:** `candidate/controller/missionController.js`, `candidate/strategies/motionPlanner.js`, `packages/robot-model/index.js`, `packages/simulation-engine/index.js`, `scenarios/public/efficiency_corridor.json`.
- **Next Actions:**
  1. Leverage full legal `speedScale = 1.0` where verified safe (removing the debunked `0.80` cap myth) and reduce command count (`0.15 s` overhead each) and joint travel through mid-height corridors in `efficiency_corridor`.
  2. Verify zero collisions/violations across all 6 scenarios via `npm run benchmark -- --compare-baseline` and `npm run validate -- --level 2`.
