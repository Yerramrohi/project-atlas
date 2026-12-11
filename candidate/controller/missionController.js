/**
 * PROJECT ATLAS — Dynamic & Fault-Resilient Mission Controller (Level 1+)
 *
 * Pure ES module with zero Node-only filesystem dependencies so it runs identically
 * in headless CLI (`npm run sim`, `npm run validate`), browser 3D dashboard (`npm run dev`),
 * and official evaluation harnesses.
 */

import {
  checkSegment,
  executeJointPath,
  isLinearMoveSafe,
  planJointPath,
  resolveSafeIKSolutions,
} from '../strategies/motionPlanner.js';

const DEFAULT_SPEED = 0.85;
const PRECISION_SPEED = 0.70;
const MAX_GRASP_ATTEMPTS = 5;

function chooseHoverAndTarget(tools, targetPos, yaw, seedJoints, env, safetyMargin = 0) {
  const hoverOffsets = [0.12, 0.10, 0.15, 0.08];
  const targetSols = resolveSafeIKSolutions(tools, targetPos, yaw, seedJoints, safetyMargin);
  if (targetSols.length === 0) return null;

  for (const dz of hoverOffsets) {
    const hoverPos = [
      targetPos[0],
      targetPos[1],
      Math.min(env.workspace.zMax - 0.06, targetPos[2] + dz),
    ];
    const hoverSols = resolveSafeIKSolutions(tools, hoverPos, yaw, seedJoints, safetyMargin);
    for (const qHover of hoverSols) {
      // Prefer a target IK branch reachable by a clean linear vertical move or safe joint move
      const targetPose = tools.createTopDownPose(targetPos, yaw);
      const lin = isLinearMoveSafe(tools, qHover, targetPose, safetyMargin);
      if (lin.safe) {
        return { hoverPos, qHover, qTarget: lin.targetJoints, useLinear: true };
      }
      for (const qTarget of targetSols) {
        if (checkSegment(tools, qHover, qTarget, safetyMargin).safe) {
          return { hoverPos, qHover, qTarget, useLinear: false };
        }
      }
    }
  }
  return null;
}

function planToAnyGoalBranch(tools, startJoints, goalSolutions, env, yaw) {
  for (const qGoal of goalSolutions) {
    const path = planJointPath(tools, startJoints, qGoal, env, { yaw, safetyMargin: 0 });
    if (path) {
      return { path, qGoal };
    }
  }
  return null;
}

function moveSafe(tools, startJoints, targetPose, fallbackJoints, speedScale, tcpTrace) {
  const lin = isLinearMoveSafe(tools, startJoints, targetPose, 0);
  if (lin.safe) {
    const res = tools.moveToPose(targetPose, { mode: 'linear', speedScale });
    if (res.ok && tcpTrace) tcpTrace.push(res.data.tcpPosition);
    return res;
  }
  if (fallbackJoints && checkSegment(tools, startJoints, fallbackJoints, 0).safe) {
    const res = tools.moveJoints(fallbackJoints, { speedScale });
    if (res.ok && tcpTrace) tcpTrace.push(res.data.tcpPosition);
    return res;
  }
  return { ok: false, code: 'NO_SAFE_LOCAL_MOVE', message: 'Pre-check rejected local move.' };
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
      controller: 'atlas-dynamic-v1',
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

  // 1. Resolve pre-pick hover and pick poses (dynamic from sensed object pose)
  const pickYaw = obj.yaw || 0;
  let pickPlan = chooseHoverAndTarget(tools, obj.position, pickYaw, startJoints, env, 0);
  if (!pickPlan) {
    return {
      controller: 'atlas-dynamic-v1',
      ok: false,
      stage: 'solve_pick',
      missionStatus: tools.getMissionStatus().data,
    };
  }

  // 2. Plan & execute collision-free transit from Home -> Pre-Pick Hover
  const prePickSols = resolveSafeIKSolutions(tools, pickPlan.hoverPos, pickYaw, startJoints, 0);
  const transitToPrePick = planToAnyGoalBranch(
    tools,
    startJoints,
    [pickPlan.qHover, ...prePickSols],
    env,
    pickYaw
  );
  if (!transitToPrePick) {
    return {
      controller: 'atlas-dynamic-v1',
      ok: false,
      stage: 'plan_to_pre_pick',
      missionStatus: tools.getMissionStatus().data,
    };
  }

  const execPrePick = executeJointPath(tools, transitToPrePick.path, DEFAULT_SPEED, tcpTrace);
  if (!execPrePick.ok) {
    return { controller: 'atlas-dynamic-v1', ok: false, stage: 'move_to_pre_pick', error: execPrePick };
  }

  // 3. Descend from Pre-Pick Hover -> Pick Pose (straight vertical approach)
  const pickPose = tools.createTopDownPose(obj.position, pickYaw);
  const execPick = moveSafe(
    tools,
    tools.getJointPositions().data,
    pickPose,
    pickPlan.qTarget,
    PRECISION_SPEED,
    tcpTrace
  );
  if (!execPick.ok) {
    return { controller: 'atlas-dynamic-v1', ok: false, stage: 'descend_to_pick', error: execPick };
  }

  // 4. Fault-resilient grasp loop (handles GRIPPER_SLIP_FAULT and transient alignment/range issues)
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
    // Always open jaws before retrying after slip fault or empty close
    tools.openGripper();

    if (closeRes.code === 'OBJECT_NOT_IN_RANGE') {
      const fresh = tools.getObjectPose(targetId);
      if (fresh.ok) {
        obj = fresh.data;
        const nudgePose = tools.createTopDownPose(obj.position, obj.yaw || 0);
        const curJ = tools.getJointPositions().data;
        const nudgeSols = resolveSafeIKSolutions(tools, obj.position, obj.yaw || 0, curJ, 0);
        if (nudgeSols.length > 0) {
          moveSafe(tools, curJ, nudgePose, nudgeSols[0], PRECISION_SPEED, tcpTrace);
        }
      }
    }
  }

  if (!grasped) {
    return {
      controller: 'atlas-dynamic-v1',
      ok: false,
      stage: 'grasp',
      error: lastGraspError,
      missionStatus: tools.getMissionStatus().data,
    };
  }

  // 5. Lift vertically while holding module (checkCollision now includes carried box!)
  const curJointsAfterPick = tools.getJointPositions().data;
  const curTcp = tools.computeFK(curJointsAfterPick).data.tcp.position;
  const liftYaw = dest.yawTolerance != null ? (dest.yaw || 0) : pickYaw;

  let liftDone = false;
  for (const dz of [0.13, 0.10, 0.16, 0.08]) {
    const liftPos = [curTcp[0], curTcp[1], Math.min(env.workspace.zMax - 0.06, curTcp[2] + dz)];
    const liftPose = tools.createTopDownPose(liftPos, pickYaw);
    const liftSols = resolveSafeIKSolutions(tools, liftPos, pickYaw, curJointsAfterPick, 0);
    if (liftSols.length === 0) continue;
    const res = moveSafe(tools, curJointsAfterPick, liftPose, liftSols[0], PRECISION_SPEED, tcpTrace);
    if (res.ok) {
      liftDone = true;
      break;
    }
  }
  if (!liftDone) {
    // Fallback: stay at curJointsAfterPick and let full planner route out
  }

  // 6. Plan & execute collision-free carry path to Pre-Place Hover above Destination
  const postLiftJoints = tools.getJointPositions().data;
  // Release slightly above resting center (within 45 mm safe drop limit) for zero platform contact
  const releaseBaseZ = dest.position[2] + 0.003;
  const placeHoverPos = [
    dest.position[0],
    dest.position[1],
    Math.min(env.workspace.zMax - 0.06, releaseBaseZ + 0.12),
  ];
  const placeHoverSols = resolveSafeIKSolutions(tools, placeHoverPos, liftYaw, postLiftJoints, 0);
  if (placeHoverSols.length === 0) {
    return {
      controller: 'atlas-dynamic-v1',
      ok: false,
      stage: 'solve_pre_place',
      missionStatus: tools.getMissionStatus().data,
    };
  }

  const carryTransit = planToAnyGoalBranch(tools, postLiftJoints, placeHoverSols, env, liftYaw);
  if (!carryTransit) {
    return {
      controller: 'atlas-dynamic-v1',
      ok: false,
      stage: 'plan_carry_to_pre_place',
      missionStatus: tools.getMissionStatus().data,
    };
  }

  // Publish planned Cartesian trajectory preview for 3D viewer
  const previewPts = [...tcpTrace];
  for (let i = 1; i < carryTransit.path.length; i++) {
    previewPts.push(tools.computeFK(carryTransit.path[i]).data.tcp.position);
  }
  previewPts.push([dest.position[0], dest.position[1], releaseBaseZ]);
  tools.setPlannedPath(previewPts);

  const execCarry = executeJointPath(tools, carryTransit.path, DEFAULT_SPEED, tcpTrace);
  if (!execCarry.ok) {
    return { controller: 'atlas-dynamic-v1', ok: false, stage: 'execute_carry', error: execCarry };
  }

  // 7. Compensate any bounded sensor pick offset using true held object pose before lowering
  const prePlaceJoints = tools.getJointPositions().data;
  const prePlaceTcp = tools.computeFK(prePlaceJoints).data.tcp.position;
  const heldObjRes = tools.getObjectPose(targetId);

  let targetReleaseTcp = [dest.position[0], dest.position[1], releaseBaseZ];
  if (heldObjRes.ok && heldObjRes.data.held) {
    const heldPos = heldObjRes.data.position;
    const dx = dest.position[0] - heldPos[0];
    const dy = dest.position[1] - heldPos[1];
    const dzFromDesired = heldPos[2] - prePlaceTcp[2];
    if (Math.hypot(dx, dy) <= 0.025 && Math.abs(dzFromDesired) <= 0.025) {
      targetReleaseTcp = [
        prePlaceTcp[0] + dx,
        prePlaceTcp[1] + dy,
        releaseBaseZ - dzFromDesired,
      ];
    }
  }

  // 8. Descend cleanly to Release Pose and open gripper
  const releasePose = tools.createTopDownPose(targetReleaseTcp, liftYaw);
  const releaseSols = resolveSafeIKSolutions(tools, targetReleaseTcp, liftYaw, prePlaceJoints, 0);
  const releasePath = isLinearMoveSafe(tools, prePlaceJoints, releasePose, 0).safe
    ? null
    : planToAnyGoalBranch(tools, prePlaceJoints, releaseSols, env, liftYaw);

  let execRelease;
  if (!releasePath) {
    execRelease = moveSafe(
      tools,
      prePlaceJoints,
      releasePose,
      releaseSols[0] || null,
      PRECISION_SPEED,
      tcpTrace
    );
  } else {
    execRelease = executeJointPath(tools, releasePath.path, PRECISION_SPEED, tcpTrace);
  }

  if (!execRelease.ok) {
    return { controller: 'atlas-dynamic-v1', ok: false, stage: 'descend_to_release', error: execRelease };
  }

  const openRes = tools.openGripper();
  if (!openRes.ok) {
    return {
      controller: 'atlas-dynamic-v1',
      ok: false,
      stage: 'release_gripper',
      error: openRes,
      missionStatus: tools.getMissionStatus().data,
    };
  }

  const missionStatus = tools.getMissionStatus().data;
  return {
    controller: 'atlas-dynamic-v1',
    scenarioId: env.scenarioId,
    seed: context.seed ?? env.seed,
    ok: missionStatus.success,
    missionStatus,
  };
}

export default runMission;
