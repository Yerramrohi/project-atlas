/**
 * PROJECT ATLAS — Optimized & Fault-Resilient Mission Controller (Level 2)
 *
 * Pure ES module with zero Node-only filesystem imports so it runs identically
 * in headless CLI (`npm run sim`, `npm run benchmark`, `npm run validate`),
 * browser 3D dashboard (`npm run dev`), and official evaluation harnesses.
 */

import {
  checkSegment,
  executeJointPath,
  planJointPath,
  resolveSafeIKSolutions,
} from '../strategies/motionPlanner.js';

const TRANSIT_SPEED = 1.0; // Legal max speedScale per packages/robot-model/index.js
const MAX_GRASP_ATTEMPTS = 5;
const SAFETY_MARGIN = 0.005;

function rotateXYByDeltaYaw(dx, dy, dYaw) {
  if (Math.abs(dYaw) < 1e-9) return [dx, dy];
  const c = Math.cos(dYaw);
  const s = Math.sin(dYaw);
  return [c * dx - s * dy, s * dx + c * dy];
}

function planToBestGoalBranch(tools, startJoints, goalSolutions, env, yaw, safetyMargin) {
  let best = null;
  let bestCost = Infinity;
  // Evaluate up to top 2 valid branches to pick the minimum-travel trajectory
  for (let i = 0; i < Math.min(2, goalSolutions.length); i++) {
    const qGoal = goalSolutions[i];
    const path = planJointPath(tools, startJoints, qGoal, env, { yaw, safetyMargin });
    if (path) {
      let cost = 0;
      for (let k = 1; k < path.length; k++) {
        for (let j = 0; j < 6; j++) cost += Math.abs(path[k][j] - path[k - 1][j]);
      }
      if (cost < bestCost) {
        bestCost = cost;
        best = { path, qGoal };
      }
    }
  }
  return best;
}

/**
 * @param {ReturnType<import('../../packages/robot-tools/index.js').createRobotTools>} tools
 * @param {{ scenarioId?: string, seed?: number }} [context]
 */
export async function runMission(tools, context = {}) {
  const env = tools.scanEnvironment().data;
  const targetId = env.destination.targetObjectId;
  const objRes = tools.getObjectPose(targetId);
  if (!objRes.ok) {
    return {
      controller: 'atlas-optimized-v2',
      ok: false,
      error: objRes,
      missionStatus: tools.getMissionStatus().data,
    };
  }

  let obj = objRes.data;
  const dest = env.destination;
  const startJoints = tools.getJointPositions().data;
  const startTcp = tools.computeFK(startJoints).data.tcp.position;
  const tcpTrace = [startTcp];

  // 1. Solve IK for pick pose directly and plan shortest collision-free approach
  const pickYaw = obj.yaw || 0;
  const pickSols = resolveSafeIKSolutions(tools, obj.position, pickYaw, startJoints, SAFETY_MARGIN);
  const pickFallbackSols = pickSols.length > 0
    ? pickSols
    : resolveSafeIKSolutions(tools, obj.position, pickYaw, startJoints, 0);

  if (pickFallbackSols.length === 0) {
    return {
      controller: 'atlas-optimized-v2',
      ok: false,
      stage: 'solve_pick',
      missionStatus: tools.getMissionStatus().data,
    };
  }

  let approach = planToBestGoalBranch(tools, startJoints, pickFallbackSols, env, pickYaw, SAFETY_MARGIN);
  if (!approach) {
    approach = planToBestGoalBranch(tools, startJoints, pickFallbackSols, env, pickYaw, 0);
  }
  if (!approach) {
    return {
      controller: 'atlas-optimized-v2',
      ok: false,
      stage: 'plan_to_pick',
      missionStatus: tools.getMissionStatus().data,
    };
  }

  const execPickMove = executeJointPath(tools, approach.path, TRANSIT_SPEED, tcpTrace);
  if (!execPickMove.ok) {
    return { controller: 'atlas-optimized-v2', ok: false, stage: 'move_to_pick', error: execPickMove };
  }

  // 2. Fault-resilient grasp loop (handles GRIPPER_SLIP_FAULT cleanly)
  let grasped = false;
  let lastGraspError = null;
  for (let attempt = 1; attempt <= MAX_GRASP_ATTEMPTS; attempt++) {
    const closeRes = tools.closeGripper();
    const grip = tools.inspectGripper().data;

    if (closeRes.ok && grip.holdingObjectId === targetId) {
      grasped = true;
      break;
    }

    lastGraspError = closeRes;
    tools.openGripper();

    if (closeRes.code === 'OBJECT_NOT_IN_RANGE') {
      const fresh = tools.getObjectPose(targetId);
      if (fresh.ok) {
        obj = fresh.data;
        const curJ = tools.getJointPositions().data;
        const nudgeSols = resolveSafeIKSolutions(tools, obj.position, obj.yaw || 0, curJ, 0);
        if (nudgeSols.length > 0 && checkSegment(tools, curJ, nudgeSols[0], 0).safe) {
          const nudgeRes = tools.moveJoints(nudgeSols[0], { speedScale: TRANSIT_SPEED });
          if (nudgeRes.ok) tcpTrace.push(nudgeRes.data.tcpPosition);
        }
      }
    }
  }

  if (!grasped) {
    return {
      controller: 'atlas-optimized-v2',
      ok: false,
      stage: 'grasp',
      error: lastGraspError,
      missionStatus: tools.getMissionStatus().data,
    };
  }

  // 3. Read true held object pose right after grasp (zero noise when held!) to compensate pick offset
  const postPickJoints = tools.getJointPositions().data;
  const postPickTcp = tools.computeFK(postPickJoints).data.tcp.position;
  const heldObjRes = tools.getObjectPose(targetId);
  const placeYaw = dest.yawTolerance != null ? (dest.yaw || 0) : pickYaw;

  const releaseBaseZ = dest.position[2] + 0.003; // 3 mm above resting center (< 45 mm drop limit)
  let targetReleaseTcp = [dest.position[0], dest.position[1], releaseBaseZ];

  if (heldObjRes.ok && heldObjRes.data.held) {
    const heldPos = heldObjRes.data.position;
    const offX = heldPos[0] - postPickTcp[0];
    const offY = heldPos[1] - postPickTcp[1];
    const offZ = heldPos[2] - postPickTcp[2];
    const [rotOffX, rotOffY] = rotateXYByDeltaYaw(offX, offY, placeYaw - pickYaw);
    if (Math.hypot(rotOffX, rotOffY) <= 0.025 && Math.abs(offZ) <= 0.025) {
      targetReleaseTcp = [
        dest.position[0] - rotOffX,
        dest.position[1] - rotOffY,
        releaseBaseZ - offZ,
      ];
    }
  }

  // 4. Plan shortest collision-free carry trajectory directly to release pose (carried OBB checked!)
  let releaseSols = resolveSafeIKSolutions(tools, targetReleaseTcp, placeYaw, postPickJoints, SAFETY_MARGIN);
  if (releaseSols.length === 0) {
    releaseSols = resolveSafeIKSolutions(tools, targetReleaseTcp, placeYaw, postPickJoints, 0);
  }
  if (releaseSols.length === 0) {
    return {
      controller: 'atlas-optimized-v2',
      ok: false,
      stage: 'solve_release',
      missionStatus: tools.getMissionStatus().data,
    };
  }

  let carry = planToBestGoalBranch(tools, postPickJoints, releaseSols, env, placeYaw, SAFETY_MARGIN);
  if (!carry) {
    carry = planToBestGoalBranch(tools, postPickJoints, releaseSols, env, placeYaw, 0);
  }
  if (!carry) {
    return {
      controller: 'atlas-optimized-v2',
      ok: false,
      stage: 'plan_carry_to_release',
      missionStatus: tools.getMissionStatus().data,
    };
  }

  // Publish planned Cartesian trajectory preview for 3D viewer
  const previewPts = [...tcpTrace];
  for (let i = 1; i < carry.path.length; i++) {
    previewPts.push(tools.computeFK(carry.path[i]).data.tcp.position);
  }
  tools.setPlannedPath(previewPts);

  const execCarry = executeJointPath(tools, carry.path, TRANSIT_SPEED, tcpTrace);
  if (!execCarry.ok) {
    return { controller: 'atlas-optimized-v2', ok: false, stage: 'execute_carry', error: execCarry };
  }

  // 5. Release cleanly and verify mission completion
  const openRes = tools.openGripper();
  if (!openRes.ok) {
    return {
      controller: 'atlas-optimized-v2',
      ok: false,
      stage: 'release_gripper',
      error: openRes,
      missionStatus: tools.getMissionStatus().data,
    };
  }

  const missionStatus = tools.getMissionStatus().data;
  return {
    controller: 'atlas-optimized-v2',
    scenarioId: env.scenarioId,
    seed: context.seed ?? env.seed,
    ok: missionStatus.success,
    missionStatus,
  };
}

export default runMission;
